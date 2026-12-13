"""Instruction tuning for a continued Franok-1 checkpoint.

Run with --native <continued> --data <dialogue directory> --out <new directory>.
All loss positions are causal. Only the final response predicts tokens, while
the decision head sees the last assistant marker, before any answer text.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from .adapters import attach
from .continue_lm import digest, export, schedule, update
from .data import ASSISTANT, BOS, EOS, USER
from .polish import autocast, load_backbone, write_json
from .tokenizer import SPECIAL_TOKENS, load_tokenizer


@dataclass
class Sample:
    tokens: np.ndarray
    boundary: int
    missing: bool

    @property
    def length(self):
        return len(self.tokens) - 1


def encode(rows, tokenizer):
    texts = []
    for row in rows:
        messages = row['messages']
        if not messages or len(messages) % 2 or type(row['abstain']) is not bool:
            raise ValueError('Expected completed conversation and a boolean decision')
        for i, turn in enumerate(messages):
            if turn['role'] != ('assistant' if i % 2 else 'user') or not turn['content'].strip():
                raise ValueError('Invalid conversation')
            texts.append(turn['content'])
    encodings = iter(tokenizer.encode_batch(texts, add_special_tokens=False))
    for row in rows:
        ids = [BOS]
        for i, _ in enumerate(row['messages']):
            content = next(encodings).ids
            if not content or min(content) < len(SPECIAL_TOKENS):
                raise ValueError('Special token in raw dialogue')
            boundary = len(ids)
            ids.extend([ASSISTANT if i % 2 else USER, *content, EOS])
        yield Sample(np.asarray(ids, dtype=np.int16), boundary, row['abstain'])


def read(path, tokenizer, max_length):
    samples, batch, dropped = [], [], 0
    with path.open() as f:
        for line in f:
            batch.append(json.loads(line))
            if len(batch) == 128:
                samples.extend(encode(batch, tokenizer))
                batch.clear()
    samples.extend(encode(batch, tokenizer))
    usable = [row for row in samples if row.length <= max_length]
    dropped = len(samples) - len(usable)
    if not usable:
        raise ValueError(f'No usable examples in {path}')
    print(path.name, 'kept', len(usable), 'over limit', dropped,
          'tokens', sum(row.length for row in usable), 'longest', max(row.length for row in usable),
          'missing', sum(row.missing for row in usable), flush=True)
    return usable


def batches(rows, budget, seed):
    """Right-pad within similar lengths. A long conversation can run alone."""
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    order.sort(key=lambda i: rows[i].length)
    groups, group = [], []
    for i in order:
        if group and (len(group) + 1) * rows[i].length > budget:
            groups.append(group)
            group = []
        group.append(i)
    if group:
        groups.append(group)
    rng.shuffle(groups)
    return groups


def pack(rows, device):
    width = max(r.length for r in rows)
    data = np.zeros((len(rows), width), np.int16)
    positions, targets, owners = [], [], []
    for i, row in enumerate(rows):
        data[i, :row.length] = row.tokens[:-1]
        positions.extend(range(i * width + row.boundary, i * width + row.length))
        targets.extend(row.tokens[row.boundary + 1:])
        owners.extend([i] * (row.length - row.boundary))
    arrays = [data, positions, np.asarray(targets), owners, [r.boundary for r in rows]]
    return [torch.as_tensor(a, dtype=torch.long, device=device) for a in arrays] + [
        torch.tensor([r.missing for r in rows], dtype=torch.float32, device=device)]


def objective(model, rows, device, lm_weight=1., decision_weight=1.):
    ids, positions, targets, owners, boundaries, missing = pack(rows, device)
    hidden = model.forward_backbone(ids)[0]
    state = hidden[torch.arange(len(rows), device=device), boundaries]
    decision = model.uncertainty_head(state).squeeze(-1).float()
    scores = model.project_lm_head(hidden.flatten(0, 1).index_select(0, positions))
    losses = F.cross_entropy(scores.float(), targets, reduction='none')
    counts = torch.tensor([r.length - r.boundary for r in rows], dtype=torch.float32, device=device)
    # Square-root weighting keeps short, factual answers useful alongside long ones.
    weights = counts.rsqrt().index_select(0, owners)
    lm = (losses * weights).sum() / weights.sum()
    bce = F.binary_cross_entropy_with_logits(decision, missing)
    return lm_weight * lm + .1 * decision_weight * bce, losses.detach(), decision.detach(), missing


@torch.no_grad()
def validate(model, rows, groups, device):
    model.eval()
    nll, n, predictions, expected = 0, 0, [], []
    for group in groups:
        with autocast(device):
            _, losses, logits, missing = objective(model, [rows[i] for i in group], device)
        nll += losses.sum()
        n += len(losses)
        predictions.append(logits.sigmoid())
        expected.append(missing)
    model.train()
    probs, gold = torch.cat(predictions), torch.cat(expected)
    return dict(dev_ce=float(nll / n), brier=float(((probs - gold) ** 2).mean()),
                decisions=len(probs), missing=int(gold.sum()),
                false_refusals=int(((probs >= .5) & (gold == 0)).sum()),
                missed_abstentions=int(((probs < .5) & (gold == 1)).sum()))


def save_adapter(model, directory):
    weights = {k: p.detach().cpu().contiguous() for k, p in model.named_parameters() if p.requires_grad}
    tmp = directory / 'adapter.tmp'
    save_file(weights, tmp)
    tmp.replace(directory / 'adapter.safetensors')


def train(args):
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    fp16 = device.type == 'cuda' and not torch.cuda.is_bf16_supported(including_emulation=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    tokenizer = load_tokenizer(args.native / 'tokenizer.json')
    model = load_backbone(args.native, device)
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError('Dialogue limit exceeds model context')
    layers = attach(model, args.rank, args.alpha, args.dropout)
    if args.checkpoint_above:
        from .train import enable_checkpointing
        enable_checkpointing(model, min_length=args.checkpoint_above)
    rows = read(args.data / 'train.jsonl', tokenizer, args.max_length)
    dev = read(args.data / 'dev.jsonl', tokenizer, args.max_length)
    groups = batches(rows, args.tokens, args.seed)
    validation = batches(dev, args.tokens, args.seed)
    steps = math.ceil(len(groups) / args.accum)
    if args.steps:
        steps = min(steps, args.steps)
    params = [p for p in model.parameters() if p.requires_grad]
    spec = dict(config_sha256=digest(args.native / 'config.json'), fp16=fp16,
                device=torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
                torch=str(torch.__version__), checkpoint_above=args.checkpoint_above,
                base_sha256=digest(args.native / 'model.safetensors'),
                tokenizer_sha256=digest(args.native / 'tokenizer.json'),
                data={k: digest(args.data / (k + '.jsonl')) for k in ('train', 'dev')},
                rank=args.rank, alpha=args.alpha, dropout=args.dropout, layers=list(layers),
                steps=steps, trainable=sum(p.numel() for p in params), seed=args.seed,
                tokens=args.tokens, accum=args.accum, lr=args.lr, max_length=args.max_length)
    args.out.mkdir(exist_ok=True, parents=True)
    opt = torch.optim.AdamW([{'params': [m.a for m in layers.values()]},
                             {'params': [m.b for m in layers.values()]},
                             {'params': model.uncertainty_head.parameters()}],
                            lr=args.lr, betas=(.9, .95), weight_decay=.01, fused=device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=fp16, init_scale=1024)
    start, tokens, supervised, best = 0, 0, 0, math.inf
    resume = args.out / 'resume.pt'
    if args.resume:
        state = torch.load(resume, weights_only=True, map_location='cpu')
        if spec != state['spec']:
            raise ValueError('Incompatible checkpoint')
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(state['trainable'][name])
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        start, best = state['step'], state['best']
        tokens, supervised = state['tokens'], state['supervised']
        torch.set_rng_state(state['cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], device)
    elif (args.out / 'adapter.json').exists():
        raise FileExistsError('Use --resume or a fresh output directory')
    write_json(args.out / 'adapter.json', spec)

    def record(**metrics):
        line = json.dumps(metrics, allow_nan=False)
        print(line, flush=True)
        with (args.out / 'events.jsonl').open('a') as log:
            print(line, file=log)

    if not start:
        metrics = validate(model, dev, validation, device)
        record(step=0, **metrics)
        best = metrics['dev_ce']
    model.train()
    since, initial = time.monotonic(), tokens
    for i in range(start, steps):
        lr = schedule(i, steps, min(100, max(1, steps // 20)), args.lr)
        for group, ratio in zip(opt.param_groups, (.25, 1., 1.)):
            group['lr'] = lr * ratio
        chunk = groups[i * args.accum:(i + 1) * args.accum]
        total_weight = sum(sum(math.sqrt(rows[j].length - rows[j].boundary) for j in g) for g in chunk)
        count = sum(map(len, chunk))

        def backward():
            batch_loss = 0
            for group in chunk:
                batch = [rows[j] for j in group]
                weight = sum(math.sqrt(r.length - r.boundary) for r in batch) / total_weight
                with autocast(device):
                    loss = objective(model, batch, device, weight, len(batch) / count)[0]
                scaler.scale(loss).backward()
                batch_loss = batch_loss + loss.detach()
            return batch_loss

        step = i + 1
        batch_loss, _ = update(opt, scaler, params, backward,
                               lambda scale: record(step=step, retry=True, scale=scale))
        tokens += sum(rows[j].length for g in chunk for j in g)
        supervised += sum(rows[j].length - rows[j].boundary for g in chunk for j in g)
        if step <= 3 or step % 20 == 0 or step == steps:
            record(step=step, loss=float(batch_loss), lr=lr, tokens=tokens, supervised=supervised,
                   tok_s=(tokens - initial) / (time.monotonic() - since))
        validating = step % args.validate_every == 0 or step == steps
        if validating:
            metrics = validate(model, dev, validation, device)
            improved = metrics['dev_ce'] < best
            record(step=step, improved=improved, **metrics)
            if improved:
                best = metrics['dev_ce']
                save_adapter(model, args.out)
                export(model, args.native, args.out / 'best')
        # Persist the optimizer and RNG between expensive full validation runs.
        # A recovery snapshot must never promote an unvalidated adapter.
        if validating or step % 120 == 0:
            tmp = resume.with_suffix('.tmp')
            torch.save(dict(spec=spec, step=step, best=best, tokens=tokens, supervised=supervised,
                            trainable={k: p.detach() for k, p in model.named_parameters() if p.requires_grad},
                            optimizer=opt.state_dict(), scaler=scaler.state_dict(), cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None), tmp)
            tmp.replace(resume)
        if validating:
            since, initial = time.monotonic(), tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('native', 'data', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--device', default='cuda')
    for name, default in dict(rank=32, alpha=8., dropout=.05, lr=.0006, tokens=3072, accum=4,
                              max_length=8192, checkpoint_above=3072, validate_every=500,
                              seed=20261212, steps=0).items():
        p.add_argument('--' + name.replace('_', '-'), type=type(default), default=default)
    args = p.parse_args()
    if min(args.rank, args.alpha, args.lr, args.tokens, args.accum, args.max_length, args.validate_every) <= 0 or args.steps < 0:
        p.error('Invalid training parameters')
    train(args)


if __name__ == '__main__':
    main()
