"""Shared, bounded operations for eighth-generation training."""
import json
import math
import os
from pathlib import Path
import random
import types

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from franok.echo import Config, Model


def load_model(path, config=None, device='cpu'):
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    weights = path / 'model.safetensors' if path.is_dir() else path
    cfg = config or Config.from_dict(json.loads((folder / 'config.json').read_text()))
    model = Model(cfg)
    model.load_state_dict(load_file(str(weights)), strict=True)
    return model.to(device)


def save_weights(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    # Sense shares the embedding with the language model; safetensors needs independent storage.
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}, str(tmp))
    os.replace(tmp, path)


def save_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def checkpoint_blocks(model):
    """Recompute each block in backward; preserve the model's Plan split and call contract."""
    for block in model.blocks:
        if getattr(block, '_v8_checkpointed', False):
            continue
        forward = block.forward
        def wrapped(self, x, matches, fast, lora_weights=None, _forward=forward):
            if self.training and torch.is_grad_enabled():
                return checkpoint(_forward, x, matches, fast, lora_weights, use_reentrant=False)
            return _forward(x, matches, fast, lora_weights)
        block.forward = types.MethodType(wrapped, block)
        block._v8_checkpointed = True


def amp_dtype(device=None):
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def loss_for(model, ids, mask, weights=None, lora_weights=None):
    ids = ids.to(next(model.parameters()).device)
    mask = mask.to(ids.device)
    if ids.ndim != 2 or ids.shape != mask.shape or ids.shape[1] < 2:
        raise ValueError('ids and mask must have equal [batch, time] shape with at least two tokens')
    targets = ids[:, 1:].masked_fill(~mask[:, 1:].bool(), -100)
    count = int((targets != -100).sum())
    if count == 0:
        raise ValueError('batch has no supervised targets')
    dtype = amp_dtype(ids.device)
    with torch.autocast('cuda', dtype=dtype, enabled=ids.is_cuda):
        logits = model(ids[:, :-1], lora_weights=lora_weights)
        losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=-100, reduction='none')
        if weights is not None:
            w = weights[:, 1:].to(ids.device).reshape(-1) * (targets.reshape(-1) != -100)
            loss = (losses * w).sum() / w.sum().clamp_min(1)
        else:
            loss = losses.sum() / count
    return loss, count


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    return .5 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, total - warmup))))


def write_log(path, row):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def save_state(path, model, optimizer, step, best, extra=None):
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    state = dict(step=step, best=best, model=model.state_dict(), optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 python_rng=random.getstate(), extra=extra or {})
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore_state(path, model, optimizer, device):
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if state['cuda_rng'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    random.setstate(state['python_rng'])
    return state


def batch_from_examples(examples, device):
    """Pad on the right; never supervise padding or silently truncate a reply."""
    n = max(len(row[0]) for row in examples)
    ids = torch.zeros((len(examples), n), dtype=torch.long, device=device)
    mask = torch.zeros((len(examples), n), dtype=torch.bool, device=device)
    weight = torch.ones((len(examples), n), dtype=torch.float32, device=device)
    for i, (tokens, learn, w) in enumerate(examples):
        if not (len(tokens) == len(learn) == len(w)) or not tokens:
            raise ValueError('invalid example: lengths disagree or empty')
        ids[i, :len(tokens)] = torch.tensor(tokens, device=device)
        mask[i, :len(tokens)] = torch.tensor(learn, dtype=torch.bool, device=device)
        weight[i, :len(tokens)] = torch.tensor(w, dtype=torch.float32, device=device)
    return ids, mask, weight


@torch.no_grad()
def validate(model, tokenizer, stage, seq, device, domain=None, count=4):
    from training.eighth.data import example
    model.eval()
    total, tokens = 0., 0
    for i in range(count):
        batch = batch_from_examples([example(tokenizer, stage, i, seq, split='val_sft', domain=domain)], device)
        loss, n = loss_for(model, *batch[:2], weights=batch[2])
        total += loss.item() * n
        tokens += n
    model.train()
    return total / tokens


@torch.no_grad()
def needle_accuracy(model, tokenizer, seq, device, count=2):
    """Exact autoregressive match on the last answer of independent held-out recall examples."""
    from training.eighth.data import example
    from franok.echo import ASSISTANT, END
    model.eval()
    hits = 0
    for i in range(count):
        ids, _, _ = example(tokenizer, 'B', i, seq, split='val_needle', domain='memory')
        start = max(j for j, token in enumerate(ids) if token == ASSISTANT)
        answer = ids[start + 1:]
        state = model.init_state(1)
        for token in ids[:start + 1]:
            logits, state = model.step(torch.tensor([token], device=device), state)
        pred = []
        for _ in range(len(answer)):
            token = int(logits[0].argmax())
            pred.append(token)
            if token == END:
                break
            logits, state = model.step(torch.tensor([token], device=device), state)
        hits += pred == answer
    model.train()
    return hits / count
