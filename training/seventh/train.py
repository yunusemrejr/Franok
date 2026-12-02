"""Franok 0.7 Plan training: only plan.* learns, the 0.6 network stays frozen (work/v7/spec.md).

python -m training.seventh.train --data DATA --init RUN --out OUT --minutes 45
Heads only (no blocks above plan_layer, no LM loss, runs on a CPU):  add --heads-only

DATA holds tokens.bin (uint16 [rows, seq]), mask.bin (uint8 [rows, seq]), plan.bin (uint8 [rows, seq, 5]: intent, decision,
format, length, tone; 255 = no label), pick.bin (uint8 [rows, seq]; 255 = ignore) and manifest.json {"rows", "seq"}.
The last --val-rows rows are never trained on; they feed OUT/plan-eval.json.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from franok.echo import ASSISTANT, NO_LABEL, PLAN_CLASSES, PLAN_HEADS, PICK_CLASSES, Config, Model
from training.sixth import optim
from training.sixth.train import IGNORE, fail, lr_factor, prefetch, save_checkpoint, snapshot

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
CHECK_ROWS = 1024


class Rows:
    """Fixed chat rows in shuffled epochs over the training part; the last val_rows rows are held out."""

    def __init__(self, folder, config, batch_tokens, seed, val_rows):
        folder = Path(folder)
        manifest = json.loads((folder / "manifest.json").read_text())
        n, seq = int(manifest["rows"]), int(manifest["seq"])
        shapes = {"tokens.bin": ("<u2", (n, seq)), "mask.bin": ("u1", (n, seq)), "plan.bin": ("u1", (n, seq, len(PLAN_HEADS))), "pick.bin": ("u1", (n, seq))}
        maps = []
        for name, (dtype, shape) in shapes.items():
            if (folder / name).stat().st_size != int(np.prod(shape)) * np.dtype(dtype).itemsize:
                raise ValueError(f"{folder / name} is not {shape} {dtype} values")
            maps.append(np.memmap(folder / name, dtype=dtype, mode="r", shape=shape))
        self.tokens, self.mask, self.plan, self.pick = maps
        if not 1 <= val_rows < n:
            raise ValueError(f"--val-rows {val_rows} must be in 1..{n - 1} for {n} rows")
        self.n, self.total, self.seq, self.rows, self.seed = n - val_rows, n, seq, batch_tokens // seq, seed
        self.check(config)

    def check(self, config):
        """Labels inside their classes, plan labels only at ASSISTANT tokens, at least one supervised target."""
        limits = np.array(config.plan_heads)
        supervised = 0
        for first in range(0, self.total, CHECK_ROWS):
            part = slice(first, first + CHECK_ROWS)
            plan, pick = np.asarray(self.plan[part]), np.asarray(self.pick[part])
            labelled = plan != NO_LABEL
            if (np.where(labelled, plan, 0) >= limits).any() or (np.where(pick != NO_LABEL, pick, 0) >= max(config.plan_pick, 1)).any():
                raise ValueError(f"rows {first}..: a label is outside its head's classes {config.plan_heads} / pick {config.plan_pick}")
            if (labelled.any(-1) & (np.asarray(self.tokens[part]) != ASSISTANT)).any():
                raise ValueError(f"rows {first}..: plan.bin labels a token that is not ASSISTANT")
            supervised += int(np.asarray(self.mask[part])[:, 1:].sum())
        if not supervised:
            raise ValueError("mask.bin supervises no token")

    def take(self, index):
        """tokens [r, seq] and, for the model input tokens[:, :-1]: mask [r, seq-1] of targets, plan labels [r, seq-1, 5], pick [r, seq-1]."""
        index = np.sort(index)
        return (
            torch.from_numpy(self.tokens[index].astype(np.int64)),
            torch.from_numpy(self.mask[index][:, 1:].astype(bool)),
            torch.from_numpy(self.plan[index][:, :-1].astype(np.int64)),
            torch.from_numpy(self.pick[index][:, :-1].astype(np.int64)),
        )

    def batch(self, step):
        position = np.arange(step * self.rows, (step + 1) * self.rows)
        epoch, within = position // self.n, position % self.n
        index = np.empty(self.rows, np.int64)
        for e in np.unique(epoch):
            chosen = epoch == e
            index[chosen] = np.random.default_rng([self.seed, e]).permutation(self.n)[within[chosen]]
        return self.take(index)

    def validation(self, micro):
        for first in range(self.n, self.total, micro):
            yield self.take(np.arange(first, min(first + micro, self.total)))


def head_targets(plan, pick):
    """[(name, labels [B, T])]: the five plan heads and the pick head."""
    return [(name, plan[..., k]) for k, name in enumerate(PLAN_HEADS)] + ([("pick", pick)] if pick is not None else [])


PRECISION = "auto"  # set from --precision


def amp():
    """(autocast dtype or None, gradient scale): bfloat16 where the GPU has it natively, else float16 with scaled gradients.

    Cards such as the T4 only emulate bfloat16, which is several times slower. float16 gradients of a loss divided by
    tens of thousands of tokens fall under its smallest number, so the loss is scaled up and the gradients back down.
    """
    choice = PRECISION
    if choice == "auto":
        choice = "bf16" if not torch.cuda.is_available() or torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    return {"bf16": (torch.bfloat16, 1.0), "fp16": (torch.float16, 8192.0), "fp32": (None, 1.0)}[choice]


def cast(device):
    dtype = amp()[0]
    return torch.autocast(device, dtype or torch.bfloat16, enabled=device == "cuda" and dtype is not None)


def micro_loss(model, fns, batch, counts, lm_count, gold_mix, device, heads_only):
    """One micro-batch of the step loss, each part already divided by the full batch's count: (total, {part: value})."""
    tokens, mask, plan, pick = (t.to(device) for t in batch)
    x, y = tokens[:, :-1], tokens[:, 1:].masked_fill(~mask, IGNORE)
    lower, upper = fns
    with cast(device):
        with torch.no_grad():
            hidden, matches, fast = lower(x)
        if heads_only:
            heads = model.plan(hidden, x)[0]
            parts = {}
        else:
            logits, heads = upper(hidden, x, matches, fast, plan, gold_mix, True)
            parts = {"lm": F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE, reduction="sum") / lm_count}
    for name, labels in head_targets(plan, pick if model.c.plan_pick else None):
        chosen = labels != NO_LABEL
        if counts[name]:
            parts[name] = F.cross_entropy(heads[name][chosen], labels[chosen], reduction="sum") / counts[name]
    return sum(parts.values()), {k: v.detach() for k, v in parts.items()}


def train_step(model, fns, batch, micro, gold_mix, device, heads_only, params, clip):
    tokens, mask, plan, pick = batch
    counts = {name: int((labels != NO_LABEL).sum()) for name, labels in head_targets(plan, pick if model.c.plan_pick else None)}
    lm_count = int(mask.sum())
    if not heads_only and not lm_count:
        raise ValueError("a step has no supervised tokens")
    totals, scale = {}, amp()[1] if device == "cuda" else 1.0
    for i in range(0, tokens.shape[0], micro):
        loss, parts = micro_loss(model, fns, tuple(t[i : i + micro] for t in batch), counts, lm_count, gold_mix, device, heads_only)
        (loss * scale).backward()
        for k, v in parts.items():
            totals[k] = totals.get(k, 0) + v
    if scale != 1:
        for p in params:
            if p.grad is not None:
                p.grad.div_(scale)
    return totals, torch.nn.utils.clip_grad_norm_(params, clip)


def head_report(pred, labels, names):
    """Accuracy, per-class recall and the confusion matrix (rows true, columns predicted) of one head."""
    K = len(names)
    confusion = np.zeros((K, K), np.int64)
    np.add.at(confusion, (labels, pred), 1)
    count = confusion.sum(1)
    n = int(count.sum())
    ratio = lambda a, b: round(float(a) / float(b), 4) if b else None
    return {
        "labelled": n,
        "accuracy": ratio(np.trace(confusion), n),
        "classes": {name: {"recall": ratio(confusion[i, i], count[i]), "count": int(count[i])} for i, name in enumerate(names)},
        "confusion": confusion.tolist(),
    }


def threshold_report(probs, labels, cls):
    """Precision and recall of 'class cls when its probability reaches the threshold', per threshold."""
    ratio = lambda a, b: round(a / b, 4) if b else None
    out = {}
    for threshold in THRESHOLDS:
        predicted, truth = probs[:, cls] >= threshold, labels == cls
        tp, fp, fn = int((predicted & truth).sum()), int((predicted & ~truth).sum()), int((~predicted & truth).sum())
        out[str(threshold)] = {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn), "predicted": tp + fp, "tp": tp, "fp": fp, "fn": fn}
    return out


@torch.no_grad()
def evaluate(model, fns, rows, micro, device, heads_only, step):
    """The plan-eval.json record: per-head and pick metrics, decision thresholds, LM loss with steering on and off."""
    model.eval()
    lower, upper = fns
    probs = {name: [] for name in PLAN_HEADS}
    gold = {name: [] for name in PLAN_HEADS}
    pick_pred, pick_gold = [], []
    lm = {"on": 0.0, "off": 0.0, "tokens": 0}
    for tokens, mask, plan, pick in rows.validation(micro):
        tokens, mask, plan, pick = (t.to(device) for t in (tokens, mask, plan, pick))
        x, y = tokens[:, :-1], tokens[:, 1:].masked_fill(~mask, IGNORE)
        with cast(device):
            hidden, matches, fast = lower(x)
            if heads_only:
                heads = model.plan(hidden, x)[0]
            else:
                logits, heads = upper(hidden, x, matches, fast, None, 0.0, True)
                lm["on"] += F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE, reduction="sum").item()
                logits = upper(hidden, x, matches, fast, steering=False)
                lm["off"] += F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE, reduction="sum").item()
                lm["tokens"] += int(mask.sum())
        for k, name in enumerate(PLAN_HEADS):
            chosen = plan[..., k] != NO_LABEL
            probs[name].append(heads[name][chosen].float().softmax(-1).cpu())
            gold[name].append(plan[..., k][chosen].cpu())
        if model.c.plan_pick:
            chosen = pick != NO_LABEL
            pick_pred.append(heads["pick"][chosen].argmax(-1).cpu())
            pick_gold.append(pick[chosen].cpu())
    model.train()
    report = {"step": step, "val_rows": rows.total - rows.n, "heads_only": heads_only, "heads": {}, "thresholds": {}}
    score = 0.0
    for (name, names), K in zip(PLAN_CLASSES.items(), model.c.plan_heads):
        names = names[:K]  # a smaller test config keeps the first K names
        p, g = torch.cat(probs[name]).numpy(), torch.cat(gold[name]).numpy()
        report["heads"][name] = head_report(p.argmax(1), g, names)
        loss = float(-np.log(np.clip(p[np.arange(len(g)), g], 1e-12, 1)).mean()) if len(g) else 0.0
        report["heads"][name]["loss"] = round(loss, 4)
        score += loss
        if name == "decision":
            report["thresholds"] = {c: threshold_report(p, g, i) for i, c in enumerate(names) if c != "answer"}
    if model.c.plan_pick:
        pred, true = torch.cat(pick_pred).numpy(), torch.cat(pick_gold).numpy()
        report["pick"] = head_report(pred, true, PICK_CLASSES[: model.c.plan_pick])
    report["lm_val_loss"] = (
        {"steering_on": None, "steering_off": None, "tokens": 0}
        if heads_only
        else {"steering_on": round(lm["on"] / lm["tokens"], 4), "steering_off": round(lm["off"] / lm["tokens"], 4), "tokens": lm["tokens"]}
    )
    report["score"] = round(score + (lm["on"] / lm["tokens"] if lm["tokens"] else 0.0), 4)
    return report


def write_json(path, record):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2))
    os.replace(tmp, path)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with tokens.bin, mask.bin, plan.bin, pick.bin, manifest.json")
    p.add_argument("--init", help="0.7 checkpoint folder from training.seventh.convert: weights, fresh optimizer and schedule")
    p.add_argument("--resume", help="OUT/latest of an earlier run: weights, optimizer, data position and elapsed time")
    p.add_argument("--out", default="run")
    p.add_argument("--minutes", type=float, required=True, help="wall-clock budget of the whole run, resumed time included")
    p.add_argument("--max-steps", type=int, help="stop after this many optimizer steps, if the budget lasts that long")
    p.add_argument("--heads-only", action="store_true", help="run blocks only up to plan_layer and train trunk, heads, norms and pick on their own losses; steering stays zero")
    p.add_argument("--gold-mix", type=float, default=0.2, help="probability per reply that format and length of the register are the gold labels")
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW peak learning rate: the new matrices are small and start from scratch")
    p.add_argument("--wd", type=float, default=0.01, help="decay of the matrices (norms and biases are never decayed)")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--decay-frac", type=float, default=0.2, help="the last share of the budget decays the learning rate to zero")
    p.add_argument("--batch-tokens", type=int, default=65536)
    p.add_argument("--micro-rows", type=int, default=8)
    p.add_argument("--val-rows", type=int, default=512)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-minutes", type=float, default=10)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto", help="auto: bfloat16 where native, else float16")
    p.add_argument("--seed", type=int, default=1842)
    args = p.parse_args()
    global PRECISION
    PRECISION = args.precision
    if bool(args.init) == bool(args.resume):
        p.error("give exactly one of --init and --resume")
    if not 0 <= args.gold_mix <= 1 or not 0 < args.decay_frac <= 1 or args.minutes <= 0:
        p.error("--gold-mix must be in [0, 1], --decay-frac in (0, 1], --minutes positive")
    return args


def main():
    args = parse()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    out = Path(args.out)

    checkpoint = Path(args.resume or args.init)
    saved = torch.load(checkpoint / "train_state.pt", map_location=device) if args.resume else None
    seed = saved["seed"] if saved else args.seed
    config = Config.from_dict(json.loads((checkpoint / "config.json").read_text()))
    if config.plan_layer < 0:
        fail(f"{checkpoint} has no Plan circuit; build it with python -m training.seventh.convert")
    try:
        rows = Rows(args.data, config, args.batch_tokens, seed, args.val_rows)
    except (KeyError, ValueError, OSError) as error:
        fail(f"data: {error}")
    step_rows = rows.rows
    micro = min(args.micro_rows, step_rows)
    if step_rows < 1 or step_rows % micro:
        fail(f"--batch-tokens {args.batch_tokens} gives {step_rows} rows of {rows.seq}, not a multiple of --micro-rows {micro}")

    model = Model(config).to(device)
    model.load_state_dict(load_file(str(checkpoint / "model.safetensors"), device=device))
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = [p for n, p in model.plan.named_parameters() if not (args.heads_only and n.startswith("steer."))]
    for p in trainable:
        p.requires_grad_(True)
    optimizers = optim.build(model, "adamw", 0.0, args.lr, args.wd)
    step, elapsed0, best = 0, 0.0, float("inf")
    if saved:
        for optimizer, state in zip(optimizers, saved["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        step, elapsed0, best = saved["step"], saved["elapsed"], saved["best"]
    fns = (model.lower, model.upper)
    if args.compile:
        fns = tuple(torch.compile(fn, dynamic=False) for fn in fns)
    model.train()
    ready = prefetch(rows, step)

    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "log.jsonl").open("a")

    def log(**record):
        line = json.dumps(record)
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    total = sum(p.numel() for p in model.parameters())
    log(
        event="start", params=total, trainable=sum(p.numel() for p in trainable), plan=sum(p.numel() for p in model.plan.parameters()),
        device=device, torch=torch.__version__, config=config.to_dict(), args=vars(args), step=step, rows=rows.n, val_rows=rows.total - rows.n,
    )
    budget = args.minutes * 60
    start = time.monotonic() - elapsed0
    last_log = last_checkpoint = time.monotonic()
    window, window_steps = {}, 0

    evaluated = -1

    def evaluate_and_save():
        nonlocal best, evaluated
        if evaluated == step:
            return
        evaluated = step
        report = evaluate(model, fns, rows, micro, device, args.heads_only, step)
        write_json(out / "plan-eval.json", report)
        log(event="eval", step=step, score=report["score"], accuracy={k: v["accuracy"] for k, v in report["heads"].items()}, lm=report["lm_val_loss"])
        if report["score"] < best:
            best = report["score"]
            save_checkpoint(out / "best", model)

    while True:
        elapsed = time.monotonic() - start
        if elapsed >= budget or (args.max_steps is not None and step >= args.max_steps):
            break
        optim.scale_lr(optimizers, lr_factor(step, elapsed, budget, args.warmup_steps, args.decay_frac))
        item = ready.get()
        if isinstance(item, Exception):
            fail(f"data: {item}")
        parts, norm = train_step(model, fns, item, micro, args.gold_mix, device, args.heads_only, trainable, args.clip)
        parts = {k: v.item() for k, v in parts.items()}
        if not (all(np.isfinite(v) for v in parts.values()) and np.isfinite(norm.item())):
            fail(f"loss {parts} and gradient norm {norm.item()} at step {step + 1}; checkpoints left as they were")
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        step += 1
        for k, v in parts.items():
            window[k] = window.get(k, 0.0) + v
        window_steps += 1
        if step % args.log_every == 0:
            now = time.monotonic()
            log(
                step=step, tokens=step * step_rows * rows.seq, **{f"loss_{k}": round(v / window_steps, 4) for k, v in window.items()},
                grad_norm=round(norm.item(), 3), tokens_per_s=round(window_steps * step_rows * rows.seq / (now - last_log)),
                lr=optimizers[0].param_groups[0]["lr"], minutes=round((now - start) / 60, 2),
            )
            window, window_steps, last_log = {}, 0, time.monotonic()
        if step % args.eval_every == 0:
            evaluate_and_save()
        if time.monotonic() - last_checkpoint >= args.ckpt_minutes * 60:
            save_checkpoint(out / "latest", model, snapshot(optimizers, step, start, seed, best))
            last_checkpoint = time.monotonic()

    evaluate_and_save()
    save_checkpoint(out / "latest", model, snapshot(optimizers, step, start, seed, best))
    log(event="done", step=step, tokens=step * step_rows * rows.seq, minutes=round((time.monotonic() - start) / 60, 2))


if __name__ == "__main__":
    main()
