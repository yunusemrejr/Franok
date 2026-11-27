"""Franok 0.6 pretraining and SFT on one GPU: wall-clock schedule, atomic checkpoints.

Pretraining: python -m training.sixth.train --manifest MANIFEST.json --minutes 120 --out run
SFT:         python -m training.sixth.train --sft tokens.bin mask.bin --rows N --seq T --init run/best ...
Throughput:  python -m training.sixth.train --smoke [--no-echo] [--no-compile]
"""

import argparse
import json
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from franok.echo import Config, Model
from training.sixth import optim

IGNORE = -100
SMOKE_STEPS = 30
SMOKE_WARMUP = 5


def fail(message):
    sys.exit(f"error: {message}")


def open_tokens(path, minimum):
    try:
        data = np.memmap(path, dtype="<u2", mode="r")
    except OSError as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if len(data) < minimum:
        raise ValueError(f"{path} holds {len(data)} tokens, fewer than the {minimum} one row needs")
    return data


def sampling_probabilities(weights, sizes, expected_tokens, max_epochs):
    """p_i proportional to min(w_i, max_epochs * size_i / expected_tokens), so no source repeats more than max_epochs times."""
    weights, sizes = np.asarray(weights, dtype=float), np.asarray(sizes, dtype=float)
    if not len(weights) or (weights <= 0).any():
        raise ValueError("every train source needs a positive weight")
    capped = np.minimum(weights, max_epochs * sizes / expected_tokens)
    return capped / capped.sum()


class Windows:
    """Random windows of seq+1 tokens from token files picked by capped weight."""

    def __init__(self, sources, rows, seq, seed, expected_tokens, max_epochs):
        self.data = [open_tokens(s["path"], seq + 1) for s in sources]
        sizes = [len(d) for d in self.data]
        self.p = sampling_probabilities([s["weight"] for s in sources], sizes, expected_tokens, max_epochs)
        self.rows, self.seq, self.seed = rows, seq, seed
        self.summary = [
            dict(name=s.get("name", s["path"]), tokens=n, p=round(float(p), 5), epochs=round(float(p * expected_tokens / n), 2))
            for s, n, p in zip(sources, sizes, self.p)
        ]

    def batch(self, step):
        rng = np.random.default_rng([self.seed, step])
        out = np.empty((self.rows, self.seq + 1), np.int64)
        for i, source in enumerate(rng.choice(len(self.data), self.rows, p=self.p)):
            start = rng.integers(len(self.data[source]) - self.seq)
            out[i] = self.data[source][start : start + self.seq + 1]
        return torch.from_numpy(out), None


class Dialogues:
    """Fixed SFT rows [n, seq] in shuffled epochs; loss only where the mask is 1 on the target token."""

    def __init__(self, tokens, mask, n, seq, rows, seed):
        shape = (n, seq)
        for path, width in ((tokens, 2), (mask, 1)):
            if Path(path).stat().st_size != n * seq * width:
                raise ValueError(f"{path} is not {n} rows of {seq} values")
        self.tokens = np.memmap(tokens, dtype="<u2", mode="r", shape=shape)
        self.mask = np.memmap(mask, dtype="u1", mode="r", shape=shape)
        self.n, self.rows, self.seed = n, rows, seed

    def batch(self, step):
        position = np.arange(step * self.rows, (step + 1) * self.rows)
        epoch, within = position // self.n, position % self.n
        index = np.empty(self.rows, np.int64)
        for e in np.unique(epoch):
            chosen = epoch == e
            index[chosen] = np.random.default_rng([self.seed, e]).permutation(self.n)[within[chosen]]
        mask = torch.from_numpy(self.mask[index][:, 1:].astype(bool))
        if not mask.any():
            raise ValueError(f"step {step} has no supervised tokens")
        return torch.from_numpy(self.tokens[index].astype(np.int64)), mask


class Noise:
    def __init__(self, rows, seq, vocab):
        self.shape, self.vocab = (rows, seq + 1), vocab

    def batch(self, step):
        generator = torch.Generator().manual_seed(step)
        return torch.randint(16, self.vocab, self.shape, generator=generator), None


def prefetch(source, first, depth=3):
    ready = queue.Queue(depth)

    def run():
        step = first
        try:
            while True:
                ready.put(source.batch(step))
                step += 1
        except Exception as error:
            ready.put(error)

    threading.Thread(target=run, daemon=True).start()
    return ready


def validation_samples(sources, seq, rows):
    samples = {}
    for source in sources:
        data = open_tokens(source["path"], seq + 1)
        starts = np.random.default_rng(1234).integers(len(data) - seq, size=rows)
        samples[source["name"]] = torch.from_numpy(np.stack([data[s : s + seq + 1] for s in starts]).astype(np.int64))
    return samples


def summed_loss(model, tokens, mask, device):
    x, y = tokens[:, :-1].to(device), tokens[:, 1:].to(device)
    if mask is not None:
        y = y.masked_fill(~mask.to(device), IGNORE)
    with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        logits = model(x)
        return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE, reduction="sum")


def train_step(run, params, tokens, mask, micro, device, clip):
    rows = tokens.shape[0]
    count = rows * (tokens.shape[1] - 1) if mask is None else int(mask.sum())
    total = torch.zeros((), device=device)
    for i in range(0, rows, micro):
        loss = summed_loss(run, tokens[i : i + micro], None if mask is None else mask[i : i + micro], device) / count
        loss.backward()
        total += loss.detach()
    return total, torch.nn.utils.clip_grad_norm_(params, clip)


@torch.no_grad()
def evaluate(model, samples, micro, device):
    model.eval()
    scores = {}
    for name, tokens in samples.items():
        total = sum(summed_loss(model, tokens[i : i + micro], None, device).item() for i in range(0, len(tokens), micro))
        scores[name] = total / (tokens.shape[0] * (tokens.shape[1] - 1))
    model.train()
    return scores


def publish(tmp, final):
    old = final.with_name(final.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    shutil.rmtree(old, ignore_errors=True)


def save_checkpoint(path, model, train_state=None):
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp / "model.safetensors"))
    (tmp / "config.json").write_text(json.dumps(model.c.to_dict(), indent=2))
    if train_state is not None:
        torch.save(train_state, tmp / "train_state.pt")
    publish(tmp, path)


def snapshot(optimizers, step, start, seed, best):
    return {
        "optimizers": [o.state_dict() for o in optimizers], "step": step,
        "elapsed": time.monotonic() - start, "seed": seed, "best": best,
    }


def lr_factor(step, elapsed, budget, warmup, decay_frac):
    return min(1.0, (step + 1) / warmup) * min(1.0, (1 - elapsed / budget) / decay_frac)


def load_manifest(path):
    """Read the manifest; relative token-file paths are relative to its folder."""
    manifest = json.loads(Path(path).read_text())
    for entry in manifest.get("train", []) + manifest.get("val", []):
        entry["path"] = str(Path(path).parent / entry["path"])
    return manifest


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", help='JSON {"train": [{"path", "weight"}], "val": [{"name", "path"}]}; relative paths are taken from the manifest folder')
    p.add_argument("--sft", nargs=2, metavar=("TOKENS", "MASK"), help="fixed uint16 rows [rows, seq] and a uint8 mask of the same shape")
    p.add_argument("--rows", type=int, help="number of SFT rows in the files")
    p.add_argument("--expected-tokens", type=float, default=5e9, help="tokens the run is expected to see, for the epoch cap")
    p.add_argument("--max-epochs", type=float, default=4, help="no train source is sampled for more than this many passes")
    p.add_argument("--smoke", action="store_true", help=f"{SMOKE_STEPS} steps on random tokens, print tokens/s")
    p.add_argument("--out", default="run")
    p.add_argument("--minutes", type=float, help="wall-clock budget of the whole run, resumed time included")
    p.add_argument("--seq", type=int, default=2048, help="model input length; SFT rows are seq long and the model reads seq-1")
    p.add_argument("--batch-tokens", type=int, default=524288)
    p.add_argument("--micro-rows", type=int, default=32)
    p.add_argument("--opt", choices=("muon", "adamw"), default="muon")
    p.add_argument("--lr-muon", type=float, default=0.02)
    p.add_argument("--lr-adam", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-rows", type=int, default=32)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-minutes", type=float, default=10)
    p.add_argument("--no-echo", action="store_true")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--config", help='JSON object overriding Config fields, e.g. \'{"layers": 6, "kinds": "GGSGGS"}\'')
    p.add_argument("--init", help="checkpoint folder: load its weights, fresh optimizer and schedule")
    p.add_argument("--resume", help="checkpoint folder: weights, optimizer, data position and elapsed time")
    p.add_argument("--seed", type=int, default=1842)
    args = p.parse_args()
    if args.init and args.resume:
        p.error("--init and --resume are exclusive")
    if (args.init or args.resume) and (args.config or args.no_echo):
        p.error("a checkpoint fixes the architecture: drop --config and --no-echo")
    if not (args.manifest or args.sft or args.smoke):
        p.error("give --manifest, --sft or --smoke")
    if args.sft and not args.rows:
        p.error("--sft needs --rows")
    if not args.smoke and not args.minutes:
        p.error("--minutes is required")
    if not 0 < args.decay_frac <= 1:
        p.error("--decay-frac must be in (0, 1]")
    return args


def main():
    args = parse()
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
        config = json.loads(args.config) if args.config else {}
        config = Config.from_dict({**config, **({"echo_layers": ()} if args.no_echo else {})})
    manifest = load_manifest(args.manifest) if args.manifest else {}

    rows = args.batch_tokens // args.seq
    micro = min(args.micro_rows, rows)
    if rows < 1 or rows % micro:
        fail(f"--batch-tokens {args.batch_tokens} gives {rows} rows of {args.seq}, not a multiple of --micro-rows {micro}")
    try:
        if args.smoke:
            source = Noise(rows, args.seq, config.vocab)
        elif args.sft:
            source = Dialogues(*args.sft, args.rows, args.seq, rows, seed)
        else:
            source = Windows(manifest["train"], rows, args.seq, seed, args.expected_tokens, args.max_epochs)
        samples = validation_samples(manifest.get("val", []), args.seq, args.eval_rows)
    except KeyError as error:
        fail(f"manifest has no {error} entry")
    except (ValueError, OSError) as error:
        fail(f"data: {error}")

    model = Model(config).to(device)
    step, elapsed0, best = 0, 0.0, float("inf")
    if checkpoint:
        model.load_state_dict(load_file(str(Path(checkpoint) / "model.safetensors"), device=device))
    optimizers = optim.build(model, args.opt, args.lr_muon, args.lr_adam, args.wd)
    if saved:
        for optimizer, state in zip(optimizers, saved["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        step, elapsed0, best = saved["step"], saved["elapsed"], saved["best"]
    run = torch.compile(model, dynamic=False) if args.compile else model
    params = list(model.parameters())
    ready = prefetch(source, step)

    log_file = None
    if not args.smoke:
        out.mkdir(parents=True, exist_ok=True)
        log_file = (out / "log.jsonl").open("a")

    def log(**record):
        line = json.dumps(record)
        print(line, flush=True)
        if log_file:
            log_file.write(line + "\n")
            log_file.flush()

    log(
        event="start", params=sum(p.numel() for p in params), device=device, torch=torch.__version__,
        config=config.to_dict(), args=vars(args), step=step,
    )
    if isinstance(source, Windows):
        log(event="sources", sources=source.summary)
    budget = float("inf") if args.smoke else args.minutes * 60
    start = time.monotonic() - elapsed0
    last_log = last_checkpoint = time.monotonic()
    window_loss, window_steps = 0.0, 0
    smoke_start = None
    while True:
        elapsed = time.monotonic() - start
        if step >= SMOKE_STEPS if args.smoke else elapsed >= budget:
            break
        factor = lr_factor(step, elapsed, budget, args.warmup_steps, args.decay_frac)
        optim.scale_lr(optimizers, factor)
        item = ready.get()
        if isinstance(item, Exception):
            fail(f"data: {item}")
        tokens, mask = item
        loss, norm = train_step(run, params, tokens, mask, micro, device, args.clip)
        loss, norm = loss.item(), norm.item()
        if not (np.isfinite(loss) and np.isfinite(norm)):
            fail(f"loss {loss} and gradient norm {norm} at step {step + 1}; checkpoints left as they were")
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        step += 1
        window_loss, window_steps = window_loss + loss, window_steps + 1
        if args.smoke and step == 1:
            first_step = time.monotonic() - start
        if args.smoke and step == SMOKE_WARMUP:
            smoke_start = time.monotonic()
        evaluating = bool(samples) and (step % args.eval_every == 0)
        if step % args.log_every == 0 or evaluating:
            now = time.monotonic()
            record = dict(
                step=step, tokens=step * rows * args.seq, train_loss=round(window_loss / window_steps, 4),
                grad_norm=round(norm, 3), tokens_per_s=round(window_steps * rows * args.seq / (now - last_log)),
                lr=optimizers[0].param_groups[0]["lr"], minutes=round((now - start) / 60, 2),
            )
            window_loss, window_steps = 0.0, 0
            if evaluating:
                record["val"] = evaluate(model, samples, micro, device)
                record["val_mean"] = float(np.mean(list(record["val"].values())))
            log(**record)
            last_log = time.monotonic()
            if evaluating and record["val_mean"] < best:
                best = record["val_mean"]
                save_checkpoint(out / "best", model)
        if not args.smoke and time.monotonic() - last_checkpoint >= args.ckpt_minutes * 60:
            save_checkpoint(out / "latest", model, snapshot(optimizers, step, start, seed, best))
            last_checkpoint = time.monotonic()

    if args.smoke:
        seconds = time.monotonic() - smoke_start
        tokens_per_s = round((step - SMOKE_WARMUP) * rows * args.seq / seconds)
        peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
        log(
            event="smoke", tokens_per_s=tokens_per_s, first_step_s=round(first_step, 1), peak_gib=peak and round(peak, 2), echo=bool(config.echo_layers),
            compile=args.compile, seq=args.seq, batch_tokens=rows * args.seq, micro_rows=micro, opt=args.opt,
        )
        return
    if samples:
        scores = evaluate(model, samples, micro, device)
        mean = float(np.mean(list(scores.values())))
        log(event="final_val", step=step, val=scores, val_mean=mean)
        if mean < best:
            save_checkpoint(out / "best", model)
    save_checkpoint(out / "latest", model, snapshot(optimizers, step, start, seed, best))
    log(event="done", step=step, tokens=step * rows * args.seq, minutes=round((time.monotonic() - start) / 60, 2))


if __name__ == "__main__":
    main()
