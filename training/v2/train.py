"""Franok 2 training on one GPU (a CPU runs the tests): continued pretraining and SFT with Helm share one loop.

CPT: python -m training.v2.train --cpt MANIFEST.json --init RUN --out OUT --minutes 180
SFT: python -m training.v2.train --sft ROWS_DIR --init OUT/best --out OUT2 --epochs 2 [--gold-mix 0.3] [--no-steer]

MANIFEST is the training.sixth manifest {"train": [{"path", "weight"}], "val": [{"name", "path"}]}.
ROWS_DIR holds tokens.u16 [N, seq] (uint16), mask.u8 [N, seq] (1 = a scored reply token or its END) and labels.u8 [N, seq, 9]: the seven
turn heads at the ASSISTANT positions, the mode of the next token inside replies, and the pick class; 255 = no label. The last
--val-rows rows are held out. Loss = reply LM + --aux-weight * (the sum of the nine head cross entropies, each a mean over its labelled
positions). --gold-mix falls linearly to zero at 70% of the run, so the end trains on the register the model itself writes at inference.
--no-steer runs the control: the register never reaches the blocks. RUN and OUT/best are checkpoint folders (see training.v2.convert).
The first validation runs before any update; OUT/best starts as the initial weights and is replaced whenever validation improves.
"""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

from franok.echo import NO_LABEL, Config, Model
from franok.helm import MODE_LABEL, TURN_HEADS, check_labels
from training.seventh.train import amp, cast
from training.sixth import optim
from training.sixth import train as base
from training.sixth.train import IGNORE, fail

GOLD_ANNEAL = 0.7  # fraction of the run by which --gold-mix has fallen to zero
LABELS = MODE_LABEL + 2  # seven turn heads, mode, pick
PICK_LABEL = MODE_LABEL + 1
HEADS = (*TURN_HEADS, "mode", "pick")


class Pretraining(base.Windows):
    """Continued pretraining windows: (input, target, no labels)."""

    def batch(self, step):
        tokens, _ = super().batch(step)
        return tokens[:, :-1], tokens[:, 1:], None


class Rows:
    """Fixed SFT rows in shuffled epochs over the training part; the last val_rows rows are held out."""

    def __init__(self, folder, config, seq, rows, seed, val_rows):
        folder = Path(folder)
        files = {"tokens.u16": ("<u2", 2, ()), "mask.u8": ("u1", 1, ()), "labels.u8": ("u1", 1, (LABELS,))}
        counts = {}
        for name, (_, width, extra) in files.items():
            try:
                counts[name] = (folder / name).stat().st_size / (width * seq * math.prod(extra))
            except OSError as error:
                raise ValueError(f"cannot read {folder / name}: {error}") from error
        if len(set(counts.values())) != 1 or counts["tokens.u16"] % 1 or not counts["tokens.u16"]:
            raise ValueError(f"{folder}: files must hold the same whole number of rows of {seq} tokens, found {counts}")
        total = int(counts["tokens.u16"])
        if not 0 <= val_rows < total:
            raise ValueError(f"--val-rows {val_rows} must leave training rows of the {total} in {folder}")
        self.maps = [np.memmap(folder / name, dtype=dtype, mode="r", shape=(total, seq, *extra)) for name, (dtype, _, extra) in files.items()]
        self.n, self.rows, self.seed, self.config = total - val_rows, rows, seed, config
        self.order = (None, None)  # (epoch, its permutation of the training rows)

    def read(self, index):
        """(input [R, T], target [R, T] with IGNORE where unscored, labels [R, T, 9]) of rows `index`, checked."""
        tokens, mask, labels = (torch.from_numpy(m[index].astype(np.int64)) for m in self.maps)
        if tokens.max() >= self.config.vocab:
            raise ValueError(f"rows hold a token id outside the vocabulary of {self.config.vocab}")
        if mask.max() > 1:
            raise ValueError("mask.u8 holds values other than 0 and 1")
        check_labels(labels, self.config)
        if ((labels[..., PICK_LABEL] >= self.config.plan_pick) & (labels[..., PICK_LABEL] != NO_LABEL)).any():
            raise ValueError(f"labels hold a pick class outside 0..{self.config.plan_pick - 1}")
        # position j predicts token j+1, scored where that token's mask is 1; the last position has no target
        target = torch.cat((tokens[:, 1:].masked_fill(mask[:, 1:] == 0, IGNORE), torch.full_like(tokens[:, :1], IGNORE)), 1)
        return tokens, target, labels

    def permutation(self, epoch):
        if self.order[0] != epoch:
            self.order = (epoch, np.random.default_rng([self.seed, epoch]).permutation(self.n))
        return self.order[1]

    def batch(self, step):
        position = np.arange(step * self.rows, (step + 1) * self.rows)
        epoch, within = position // self.n, position % self.n
        index = np.empty(self.rows, np.int64)
        for e in np.unique(epoch):
            chosen = epoch == e
            index[chosen] = self.permutation(e)[within[chosen]]
        return self.read(index)

    def validation(self):
        return self.read(np.arange(self.n, len(self.maps[0])))


def head_names(config):
    return HEADS if config.plan_pick else HEADS[:-1]


def summed_ce(logits, y, chunk=128):
    """Sum of the cross entropies of logits [B, T, V] against y [B, T] (IGNORE skipped), float32 over `chunk` positions at a time;
    with gradients each chunk is recomputed in the backward pass, so no full-size float32 copy is kept."""
    def part(a, b):
        return F.cross_entropy(a.flatten(0, 1), b.flatten(), ignore_index=IGNORE, reduction="sum")

    total = 0.0
    for i in range(0, logits.shape[1], chunk):
        a, b = logits[:, i : i + chunk], y[:, i : i + chunk]
        total = total + (recompute(part, a, b, use_reentrant=False) if logits.requires_grad else part(a, b))
    return total


def micro_loss(run, names, x, y, labels, counts, steer, gold_mix, aux_weight, device):
    """One micro-batch of the step loss, each part already divided by the full batch's count: (total, {part: value})."""
    x, y = x.to(device), y.to(device)
    with cast(device):
        if labels is None:
            logits, heads = run(x, steering=steer), None
        else:
            labels = labels.to(device)
            logits, heads = run(x, plan_labels=labels[..., : MODE_LABEL + 1], gold_mix=gold_mix.to(device), return_plan=True, steering=steer)
        parts = {"lm": summed_ce(logits, y) / counts["lm"]}
    if heads is not None:
        for k, name in enumerate(names):
            target = labels[..., k]
            chosen = target != NO_LABEL
            if counts[name]:
                parts[name] = F.cross_entropy(heads[name][chosen], target[chosen], reduction="sum") / counts[name]
    aux = sum((value for name, value in parts.items() if name != "lm"), parts["lm"].new_zeros(()))
    if heads is not None:
        parts["aux"] = aux
    return parts["lm"] + aux_weight * aux, {name: value.detach() for name, value in parts.items()}


def train_step(run, names, params, batch, micro, steer, gold_mix, aux_weight, device, clip):
    """gold_mix: 0-dim tensor (a changing Python float would recompile the compiled model at every step)."""
    x, y, labels = batch
    counts = {"lm": int((y != IGNORE).sum())}
    if not counts["lm"]:
        raise ValueError("a step has no supervised tokens")
    if labels is not None:
        counts.update({name: int((labels[..., k] != NO_LABEL).sum()) for k, name in enumerate(names)})
    scale = amp()[1] if device == "cuda" else 1.0  # float16 needs the loss scaled up; see training.seventh.train
    totals = {}
    for i in range(0, x.shape[0], micro):
        part = slice(i, i + micro)
        loss, parts = micro_loss(
            run, names, x[part], y[part], None if labels is None else labels[part], counts, steer, gold_mix, aux_weight, device
        )
        (loss * scale).backward()
        for name, value in parts.items():
            totals[name] = totals.get(name, 0) + value
    if scale != 1:
        for p in params:
            if p.grad is not None:
                p.grad.div_(scale)
    return totals, torch.nn.utils.clip_grad_norm_(params, clip)


@torch.no_grad()
def evaluate_windows(model, samples, micro, steer, device):
    """Mean next-token loss per validation source of the pretraining manifest."""
    model.eval()
    scores = {}
    for name, tokens in samples.items():
        total = 0.0
        for i in range(0, len(tokens), micro):
            chunk = tokens[i : i + micro].to(device)
            with cast(device):
                logits = model(chunk[:, :-1], steering=steer)
            total += F.cross_entropy(logits.flatten(0, 1), chunk[:, 1:].flatten(), reduction="sum").item()
        scores[name] = total / (tokens.shape[0] * (tokens.shape[1] - 1))
    model.train()
    return scores


@torch.no_grad()
def evaluate_rows(model, names, rows, micro, device):
    """Held-out SFT rows: reply loss with steering on and off, and per-head accuracy over the labelled positions."""
    x, y, labels = rows
    count = int((y != IGNORE).sum())
    if not count:
        raise ValueError("the held-out rows have no supervised tokens")
    model.eval()
    loss = {"on": 0.0, "off": 0.0}
    hits, seen = dict.fromkeys(names, 0), dict.fromkeys(names, 0)
    for i in range(0, len(x), micro):
        xi, yi, li = (t[i : i + micro].to(device) for t in (x, y, labels))
        with cast(device):
            on, heads = model(xi, return_plan=True)
            loss["on"] += summed_ce(on, yi).item()
            del on
            off = model(xi, steering=False)
            loss["off"] += summed_ce(off, yi).item()
            del off
        for k, name in enumerate(names):
            chosen = li[..., k] != NO_LABEL
            hits[name] += (heads[name][chosen].argmax(-1) == li[..., k][chosen]).sum().item()
            seen[name] += chosen.sum().item()
    model.train()
    return {
        "reply_loss": loss["on"] / count, "reply_loss_off": loss["off"] / count,
        "accuracy": {name: hits[name] / seen[name] if seen[name] else None for name in names},
    }


def coupling_norms(model):
    """Frobenius norm of each layer's steer and gate map: how far Helm has moved the blocks it feeds."""
    gate = model.helm.gate
    return {
        layer: {"steer": round(steer.weight.norm().item(), 4), "gate": round(gate[layer].weight.norm().item(), 4) if layer in gate else None}
        for layer, steer in model.helm.steer.items()
    }


def validate(model, names, samples, held_out, micro, steer, device):
    """The validation record of either mode, with `val_mean` (lower is better) for choosing the best checkpoint."""
    if held_out is not None:
        record = evaluate_rows(model, names, held_out, micro, device)
        record["norms"] = coupling_norms(model)
        record["val_mean"] = record["reply_loss" if steer else "reply_loss_off"]
        return record
    scores = evaluate_windows(model, samples, micro, steer, device)
    return {"val": scores, "val_mean": float(np.mean(list(scores.values()))), "norms": coupling_norms(model)}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpt", metavar="MANIFEST", help="continued pretraining on a training.sixth manifest")
    mode.add_argument("--sft", metavar="ROWS_DIR", help="SFT rows: tokens.u16, mask.u8, labels.u8")
    p.add_argument("--out", required=True, help="output folder: best/, latest/, log.jsonl")
    p.add_argument("--init", help="checkpoint folder: its weights, a fresh optimizer and schedule")
    p.add_argument("--resume", help="checkpoint folder with train_state.pt: weights, optimizer, data position and elapsed time")
    p.add_argument("--config", help="JSON object overriding Config.v2 fields, for a model started from scratch (tests)")
    p.add_argument("--minutes", type=float, help="wall-clock budget of the whole run, resumed time included")
    p.add_argument("--epochs", type=float, help="SFT passes over the training rows; the run ends at --minutes or --epochs, whichever comes first")
    p.add_argument("--gold-mix", type=float, default=0.3, help="SFT: probability per reply that the register holds the gold classes, annealed to zero by 70%% of the run")
    p.add_argument("--no-steer", action="store_true", help="control run: the register never reaches the blocks")
    p.add_argument("--aux-weight", type=float, default=0.1, help="weight of the summed head losses against the LM loss (SFT)")
    p.add_argument("--seq", type=int, default=2048, help="CPT window and SFT row length")
    p.add_argument("--batch-tokens", type=int, help="default 524288 for --cpt, 131072 for --sft")
    p.add_argument("--micro-rows", type=int, default=16)
    p.add_argument("--opt", choices=("muon", "adamw"), default="muon")
    p.add_argument("--lr-muon", type=float, default=0.01)
    p.add_argument("--lr-adam", type=float, default=0.0015)
    p.add_argument("--lr-scale", type=float, help="multiplies both learning rates; default 0.5 for --cpt, 0.3 for --sft (a warm start)")
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, help="default 300 for --cpt, 100 for --sft")
    p.add_argument("--decay-frac", type=float, default=0.25, help="final fraction of the run over which the learning rate decays to zero")
    p.add_argument("--eval-every", type=int, help="steps between validations; default 250 for --cpt, 100 for --sft")
    p.add_argument("--eval-rows", type=int, default=32, help="CPT: validation windows per source")
    p.add_argument("--val-rows", type=int, default=256, help="SFT: rows held out from the end of the file")
    p.add_argument("--expected-tokens", type=float, default=2.4e9, help="CPT: tokens the run is expected to see, for the epoch cap")
    p.add_argument("--max-epochs", type=float, default=4, help="CPT: no train source is sampled for more than this many passes")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-minutes", type=float, default=10)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=1842)
    args = p.parse_args(argv)
    if args.init and args.resume:
        p.error("--init and --resume are exclusive")
    if (args.init or args.resume) and args.config:
        p.error("a checkpoint fixes the architecture: drop --config")
    if args.cpt and (args.epochs or not args.minutes):
        p.error("--cpt needs --minutes and has no --epochs")
    if args.sft and not (args.minutes or args.epochs):
        p.error("--sft needs --epochs or --minutes")
    for name, cpt, sft in (("batch_tokens", 524288, 131072), ("lr_scale", 0.5, 0.3), ("warmup_steps", 300, 100), ("eval_every", 250, 100)):
        if getattr(args, name) is None:
            setattr(args, name, cpt if args.cpt else sft)
    if not 0 <= args.gold_mix <= 1 or not 0 < args.decay_frac <= 1 or args.lr_scale <= 0 or args.aux_weight < 0:
        p.error("--gold-mix must be in [0, 1], --decay-frac in (0, 1], --lr-scale positive and --aux-weight not negative")
    return args


def main(argv=None):
    args = parse(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    out = Path(args.out)

    checkpoint = args.resume or args.init
    saved = torch.load(Path(args.resume) / "train_state.pt", map_location=device) if args.resume else None
    seed = saved["seed"] if saved else args.seed
    if checkpoint:
        config = Config.from_dict(json.loads((Path(checkpoint) / "config.json").read_text()))
    else:
        config = Config.v2(**json.loads(args.config or "{}"))
    if not config.helm or config.vault_layers or config.lora_adapters:
        fail("the model must be a Franok 2 network with Helm and no Vault or LoRA: run training.v2.convert first")

    rows = args.batch_tokens // args.seq
    micro = min(args.micro_rows, rows)
    if rows < 1 or rows % micro:
        fail(f"--batch-tokens {args.batch_tokens} gives {rows} rows of {args.seq}, not a multiple of --micro-rows {micro}")
    names = head_names(config)
    samples, held_out = {}, None
    try:
        if args.cpt:
            manifest = base.load_manifest(args.cpt)
            source = Pretraining(manifest["train"], rows, args.seq, seed, args.expected_tokens, args.max_epochs)
            samples = base.validation_samples(manifest.get("val", []), args.seq, args.eval_rows)
        else:
            source = Rows(args.sft, config, args.seq, rows, seed, args.val_rows)
            held_out = source.validation() if args.val_rows else None
    except KeyError as error:
        fail(f"manifest has no {error} entry")
    except (ValueError, OSError) as error:
        fail(f"data: {error}")

    model = Model(config).to(device)
    step, elapsed0, best = 0, 0.0, float("inf")
    if checkpoint:
        model.load_state_dict(load_file(str(Path(checkpoint) / "model.safetensors"), device=device))
    optimizers = optim.build(model, args.opt, args.lr_muon * args.lr_scale, args.lr_adam * args.lr_scale, args.wd)
    if saved:
        for optimizer, state in zip(optimizers, saved["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        step, elapsed0, best = saved["step"], saved["elapsed"], saved["best"]
    run = torch.compile(model, dynamic=False) if args.compile else model
    params = list(model.parameters())
    ready = base.prefetch(source, step)
    steer = not args.no_steer
    tokenizer = Path(checkpoint) / "tokenizer.json" if checkpoint and (Path(checkpoint) / "tokenizer.json").is_file() else None

    def save(path, state=None):
        base.save_checkpoint(path, model, state)
        if tokenizer:
            shutil.copyfile(tokenizer, path / "tokenizer.json")

    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "log.jsonl").open("a")

    def log(**record):
        line = json.dumps(record)
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    total_steps = math.ceil(args.epochs * source.n / rows) if args.epochs else None
    budget = args.minutes * 60 if args.minutes else None
    log(
        event="start", params=sum(p.numel() for p in params), device=device, torch=torch.__version__,
        config=config.to_dict(), args=vars(args), step=step, total_steps=total_steps, steering=steer,
    )
    if isinstance(source, Pretraining):
        log(event="sources", sources=source.summary)
    start = time.monotonic() - elapsed0
    if step == 0 and (samples or held_out):
        record = validate(model, names, samples, held_out, micro, steer, device)
        log(event="val", step=0, **record)
        best = record["val_mean"]
        save(out / "best")
    last_log = last_checkpoint = time.monotonic()
    window, window_steps = {}, 0
    while True:
        elapsed = time.monotonic() - start
        progress = max(elapsed / budget if budget else 0.0, step / total_steps if total_steps else 0.0)
        if progress >= 1:
            break
        optim.scale_lr(optimizers, base.lr_factor(step, progress, 1.0, args.warmup_steps, args.decay_frac))
        item = ready.get()
        if isinstance(item, Exception):
            fail(f"data: {item}")
        gold_mix = args.gold_mix * max(0.0, 1 - progress / GOLD_ANNEAL)
        parts, norm = train_step(run, names, params, item, micro, steer, torch.tensor(gold_mix), args.aux_weight, device, args.clip)
        parts = {name: value.item() for name, value in parts.items()}
        norm = norm.item()
        if not (all(np.isfinite(v) for v in parts.values()) and np.isfinite(norm)):
            fail(f"loss {parts} and gradient norm {norm} at step {step + 1}; checkpoints left as they were")
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        step += 1
        window_steps += 1
        window = {name: window.get(name, 0.0) + value for name, value in parts.items()}
        evaluating = bool(samples or held_out) and step % args.eval_every == 0
        if step % args.log_every == 0 or evaluating:
            now = time.monotonic()
            record = dict(
                step=step, tokens=step * rows * args.seq, loss={name: round(v / window_steps, 4) for name, v in window.items()},
                gold_mix=round(gold_mix, 4) if item[2] is not None else None, grad_norm=round(norm, 3), tokens_per_s=round(window_steps * rows * args.seq / (now - last_log)),
                lr=optimizers[0].param_groups[0]["lr"], minutes=round((now - start) / 60, 2),
            )
            window, window_steps = {}, 0
            if evaluating:
                record.update(validate(model, names, samples, held_out, micro, steer, device))
            log(**record)
            last_log = time.monotonic()
            if evaluating and record["val_mean"] < best:
                best = record["val_mean"]
                save(out / "best")
        if time.monotonic() - last_checkpoint >= args.ckpt_minutes * 60:
            save(out / "latest", base.snapshot(optimizers, step, start, seed, best))
            last_checkpoint = time.monotonic()

    if samples or held_out:
        record = validate(model, names, samples, held_out, micro, steer, device)
        log(event="final_val", step=step, **record)
        if record["val_mean"] < best:
            save(out / "best")
    save(out / "latest", base.snapshot(optimizers, step, start, seed, best))
    log(event="done", step=step, tokens=step * rows * args.seq, minutes=round((time.monotonic() - start) / 60, 2))


if __name__ == "__main__":
    main()
