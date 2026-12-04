"""Long-context continual pretraining for Franok 0.8."""
import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from franok.echo import Config, upgrade_v7_to_v8
from training.eighth.common import (amp_dtype, batch_from_examples, checkpoint_blocks, loss_for, lr_factor,
                                    needle_accuracy, restore_state, save_json, save_state, save_weights,
                                    validate, write_log)


def train(model, tokenizer, out, curriculum, stage='A', resume=False, eval_every=150,
          tokens_per_step=32768, seed=17):
    """Curriculum is [(steps, maximum sequence length), ...]; data is indexed by optimizer step."""
    from training.eighth.data import example
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(n < 0 or seq < 2 for n, seq in curriculum) or not sum(n for n, _ in curriculum):
        raise ValueError('curriculum must have positive total steps and sequence lengths >= 2')
    if eval_every <= 0 or tokens_per_step <= 0:
        raise ValueError('eval interval and token budget must be positive')
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    for name, param in model.named_parameters():
        param.requires_grad_('.lora.' not in name and not name.startswith('sense.'))
    vault = [p for n, p in model.named_parameters() if p.requires_grad and ('.vault.' in n or '.vault_norm.' in n)]
    base = [p for n, p in model.named_parameters() if p.requires_grad and not ('.vault.' in n or '.vault_norm.' in n)]
    groups = [{'params': base, 'lr': 3e-5 if stage == 'A' else 2.5e-5}]
    if vault:
        groups.append({'params': vault, 'lr': 1.5e-4 if stage == 'A' else 4e-5})
    optimizer = torch.optim.AdamW(groups, weight_decay=.1)
    rates = [g['lr'] for g in optimizer.param_groups]
    checkpoint_blocks(model)
    total_steps = sum(n for n, _ in curriculum)
    first, best = 0, float('inf')
    if resume:
        state = restore_state(out / 'train_state.pt', model, optimizer, device)
        if state['extra'] != {'curriculum': [list(x) for x in curriculum], 'stage': stage, 'tokens_per_step': tokens_per_step, 'seed': seed}:
            raise ValueError('resume settings do not match saved training state')
        first, best = state['step'], state['best']
    settings = {'curriculum': [list(x) for x in curriculum], 'stage': stage, 'tokens_per_step': tokens_per_step, 'seed': seed}
    save_json(out / 'config.json', model.c.to_dict())
    model.train()
    use_scaler = torch.cuda.is_available() and amp_dtype(device) == torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    for step in range(first, total_steps):
        at = step
        for length, seq in curriculum:
            if at < length:
                break
            at -= length
        is_cuda = getattr(device, 'type', str(device)) == 'cuda'
        micro_bs = 4 if (seq <= 2048 and is_cuda) else (2 if (seq <= 4096 and is_cuda) else 1)
        accum = max(1, math.ceil(tokens_per_step / (seq * micro_bs)))
        optimizer.zero_grad(set_to_none=True)
        measured, targets = 0., 0
        for micro in range(accum):
            rows = []
            for b_idx in range(micro_bs):
                packed = ([], [], [])
                for part in range(10000):
                    index = seed + step * 100003 + (micro * micro_bs + b_idx) * 1009 + part
                    record = example(tokenizer, stage, index, seq + 1, split='train')
                    for dest, values in zip(packed, record):
                        dest.extend(values)
                    if len(packed[0]) >= seq + 1:
                        break
                else:
                    raise RuntimeError('could not fill a training microbatch')
                rows.append(tuple(values[:seq + 1] for values in packed))
            batch = batch_from_examples(rows, device)
            loss, n = loss_for(model, batch[0], batch[1], batch[2])
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite loss; previous checkpoint retained')
            scaler.scale(loss / accum).backward()
            measured += loss.item() / accum
            targets += n
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
        for group, rate in zip(optimizer.param_groups, rates):
            group['lr'] = rate * lr_factor(step, total_steps, max(1, total_steps // 20))
        scaler.step(optimizer)
        scaler.update()
        row = {'step': step + 1, 'stage': stage, 'seq': seq, 'loss': measured, 'target_tokens': targets,
               'lr': [g['lr'] for g in optimizer.param_groups]}
        if (step + 1) % eval_every == 0 or step + 1 == total_steps:
            row['val_loss'] = validate(model, tokenizer, stage, seq, device)
            row['needle_accuracy'] = needle_accuracy(model, tokenizer, min(seq, 2048), device)
            if row['val_loss'] < best:
                best = row['val_loss']
                save_weights(model, out / 'best.safetensors')
            save_weights(model, out / 'latest.safetensors')
            save_state(out / 'train_state.pt', model, optimizer, step + 1, best, settings)
        write_log(out / 'log.jsonl', row)
        print(json.dumps(row), flush=True)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True); p.add_argument('--out', required=True)
    p.add_argument('--steps-a1', type=int, default=600); p.add_argument('--steps-a2', type=int, default=1600)
    p.add_argument('--steps-a3', type=int, default=500); p.add_argument('--tokens-per-step', type=int, default=32768)
    p.add_argument('--eval-every', type=int, default=150); p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    source, out = Path(args.base), Path(args.out)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = upgrade_v7_to_v8(load_file(str(source / 'model.safetensors')), Config.v8()).to(device)
    tok = Tokenizer.from_file(str(source / 'tokenizer.json'))
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / 'tokenizer.json', out / 'tokenizer.json')
    train(model, tok, out, [(args.steps_a1, 2048), (args.steps_a2, 4096), (args.steps_a3, 8192)],
          resume=args.resume, eval_every=args.eval_every, tokens_per_step=args.tokens_per_step)


if __name__ == '__main__':
    main()
