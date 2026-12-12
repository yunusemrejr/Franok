"""Full-weight Franok-1 continuation on shuffled, packed token windows."""
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .adapters import merged_state
from .model import _mamba_chunk_scan_combined
from .polish import autocast, load_backbone, write_json


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(model, native, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(native / filename, dest / filename)
    tmp = dest / "model.tmp"
    save_file(merged_state(model), tmp)
    tmp.replace(dest / "model.safetensors")


def windows(root, manifest, split, seq, device):
    path = root / (split + ".bin")
    spec = manifest["files"][path.name]
    if path.stat().st_size != 2 * spec["tokens"] or digest(path) != spec["sha256"]:
        raise ValueError(f"Corrupt corpus file {path}")
    ids = np.fromfile(path, dtype="<u2")
    if len(ids) <= seq or ids.max() >= 16384:
        raise ValueError("Invalid corpus length or token")
    # Keep compact IDs resident and gather one extra label per sequence.
    return torch.from_numpy(ids.view(np.int16)).to(device).unfold(0, seq + 1, seq)


def schedule(step, total, warm, peak):
    if step < warm:
        return peak * (step + 1) / warm
    phase = (step - warm) / max(1, total - 1 - warm)
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * phase)))


def objective(model, batch, mtp_stride=0):
    """Subsample prediction positions, preserving all three chained MTP losses."""
    ids, targets = batch[:, :-1], batch[:, 1:]
    h, aux, _ = model.forward_backbone(ids)
    logits = model.project_lm_head(h)
    ce = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
    loss = ce + model.config.moe_aux_loss_coef * aux
    if mtp_stride and len(model.mtp_heads):
        start = torch.arange(0, ids.size(1) - len(model.mtp_heads), mtp_stride, device=ids.device)
        state = h.index_select(1, start)
        extra = []
        for k, head in enumerate(model.mtp_heads, 1):
            positions = start + k
            state, out = head(state, model.embed_tokens(ids.index_select(1, positions)))
            scores = model.project_lm_head(out).flatten(0, 1)
            extra.append(F.cross_entropy(scores.float(), targets.index_select(1, positions).flatten()))
        loss = loss + model.config.mtp_loss_weight * torch.stack(extra).mean()
    return loss, ce.detach()


@torch.no_grad()
def validate(model, dev, batch, device):
    model.eval()
    scores = []
    for rows in dev.split(batch):
        with autocast(device):
            scores.append(objective(model, rows.long())[1] * len(rows))
    model.train()
    return float(torch.stack(scores).sum() / len(dev))


def update(opt, scaler, params, backward, on_retry):
    """Retry the same data on overflow. Advance only after a finite optimizer step."""
    params = list(params)
    while True:
        opt.zero_grad(set_to_none=True)
        value = backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=not scaler.is_enabled())
        if scaler.is_enabled() and not torch.isfinite(norm):
            # clip_grad_norm_ can also overflow the norm of otherwise finite elements.
            # Explicitly skip step() even in that case.
            scale = scaler.get_scale() * .5
            if scale < 1e-4:
                raise FloatingPointError("Persistent FP16 gradient overflow")
            scaler.update(new_scale=scale)
            on_retry(scale)
            continue
        scaler.step(opt)
        scaler.update()
        return value, norm


def check_resume(old, new, migrate=False):
    """Allow a hardware move without changing sample order or optimizer steps."""
    if old == new:
        return
    if migrate:
        def invariant(spec):
            args = spec['args']
            return (spec['native'], spec['config'], spec['corpus'], spec['torch'], spec['steps'],
                    args['batch'] * args['accum'],
                    {k: v for k, v in args.items()
                     if k not in ('device', 'batch', 'accum', 'native', 'corpus', 'out')})
        if invariant(old) == invariant(new):
            return
    raise ValueError('Resume settings or source mismatch')


def train(args):
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    fp16 = device.type == 'cuda' and not torch.cuda.is_bf16_supported(including_emulation=False)
    scaler = torch.amp.GradScaler('cuda', enabled=fp16, init_scale=1024)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    model = load_backbone(args.native, device).requires_grad_(True).train()
    if args.seq > model.config.max_position_embeddings or args.seq <= len(model.mtp_heads):
        raise ValueError('Bad sequence length')
    manifest = json.loads((args.corpus / 'manifest.json').read_text())
    if manifest['tokenizer_sha256'] != digest(args.native / 'tokenizer.json'):
        raise ValueError('Corpus tokenizer mismatch')
    train = windows(args.corpus, manifest, 'train', args.seq, device)
    dev = windows(args.corpus, manifest, 'dev', args.seq, device)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed)).to(device)
    samples = args.batch * args.accum
    total = min(args.steps or len(train) // samples, len(train) // samples)
    if not total:
        raise ValueError("Insufficient training windows")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.1, betas=(.9, .95),
                            fused=device.type == 'cuda')
    spec = dict(fp16=fp16, args={k: v for k, v in vars(args).items() if k not in ('resume', 'migrate')} | {k: str(v) for k, v in vars(args).items() if isinstance(v, Path)},
                native=digest(args.native / 'model.safetensors'), config=digest(args.native / 'config.json'),
                corpus=digest(args.corpus / 'manifest.json'),
                torch=str(torch.__version__), device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
                fused_scan=device.type == 'cuda' and _mamba_chunk_scan_combined is not None, steps=total)
    args.out.mkdir(parents=True, exist_ok=True)
    resume = args.out / 'resume.pt'
    start, elapsed, best = 0, 0., float('inf')
    if args.resume:
        state = torch.load(resume, map_location='cpu', weights_only=True)
        check_resume(state['spec'], spec, getattr(args, 'migrate', False))
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        if state['spec']['fp16'] == fp16:
            scaler.load_state_dict(state['scaler'])
        start, elapsed, best = state['step'], state['elapsed'], state['best']
        if state['spec'] != spec:
            write_json(args.out / 'migration.json', dict(step=start, source=state['spec'], target=spec))
        del state
    elif (args.out / 'run.json').exists():
        raise FileExistsError("Choose a fresh output directory or use --resume")
    write_json(args.out / 'run.json', spec)
    print(json.dumps(spec), flush=True)

    def record(**metrics):
        line = json.dumps(metrics, allow_nan=False)
        with (args.out / 'events.jsonl').open('a') as f:
            print(line, file=f)
        print(line, flush=True)

    if start == 0:
        best = validate(model, dev, args.batch, device)
        record(step=0, dev_ce=best)
    t0 = time.perf_counter()
    for i in range(start, total):
        lr = schedule(i, total, min(100, max(1, total // 20)), args.lr)
        opt.param_groups[0]['lr'] = lr
        def backward():
            ce_sum = 0
            for idx in order[i*samples:(i+1)*samples].split(args.batch):
                rows = train.index_select(0, idx).long()
                with autocast(device):
                    loss, ce = objective(model, rows, args.mtp_stride)
                scaler.scale(loss / args.accum).backward()
                ce_sum = ce_sum + ce / args.accum
            return ce_sum

        step = i + 1
        ce_sum, norm = update(opt, scaler, model.parameters(), backward,
                              lambda scale: record(step=step, retry=True, scale=scale))
        check = step % args.validate_every == 0 or step == total
        if check or step <= 3 or step % 20 == 0:
            ce = float(ce_sum)
            seconds = elapsed + time.perf_counter() - t0
            tokens = step * samples * args.seq
            record(step=step, train_ce=ce, grad_norm=float(norm), lr=lr, tokens=tokens,
                   training_s=seconds, tok_s=tokens / seconds,
                   peak_allocated=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0)
        if check:
            elapsed = seconds
            metric = validate(model, dev, args.batch, device)
            record(step=step, dev_ce=metric, improved=metric < best)
            if metric < best:
                best = metric
                export(model, args.native, args.out / 'best')
            if not args.benchmark:
                tmp = resume.with_suffix('.tmp')
                torch.save(dict(spec=spec, scaler=scaler.state_dict(), model=model.state_dict(), opt=opt.state_dict(),
                                step=step, elapsed=elapsed, best=best), tmp)
                tmp.replace(resume)
            t0 = time.perf_counter()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('native', 'corpus', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seq', type=int, default=1024)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=20261212)
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--validate-every', type=int, default=400)
    p.add_argument('--mtp-stride', type=int, default=8)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--migrate', action='store_true',
                   help='Allow --resume on a different accelerator with the same effective batch')
    p.add_argument('--benchmark', action='store_true')
    args = p.parse_args()
    if args.migrate and not args.resume:
        p.error('--migrate requires --resume')
    if min(args.seq, args.batch, args.accum, args.validate_every, args.lr) <= 0 or min(args.steps, args.mtp_stride) < 0:
        p.error('Invalid training dimensions')
    train(args)


if __name__ == "__main__":
    main()
