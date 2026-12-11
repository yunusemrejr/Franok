"""Compare native Franok-1 generation and answer loss without routing."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F

from training.franok1 import guards
from training.franok1.guards import (ABSTAIN_ID, DISALLOWED_SPECIAL_IDS, STOP_IDS, TEMPERATURE, TOP_P,
                                    apply_guards, empty, looped)
from training.franok1.model import Franok1Cache
from training.franok1.polish import (MountedPolish, autocast, encode_pair, load_backbone, load_polish,
                                    pack, write_json)
from training.franok1.tokenizer import load_tokenizer
from .score import is_correct, load_benchmark, table

SETUPS = (('base raw', False, False), ('base + guards', False, True),
          ('polish + guards', True, True), ('polish raw', True, False))


def seed_for(seed, row):
    data = '{}:{}:{}'.format(seed, row['id'], row['lang']).encode()
    return int.from_bytes(sha256(data).digest()[:8], 'little')


def nucleus(logits, draws):
    logit, index = logits.sort(dim=-1, descending=True, stable=True)
    probs = (logit / TEMPERATURE).softmax(dim=-1)
    prefix = probs.cumsum(dim=-1)
    retained = (prefix - probs < TOP_P).sum(dim=-1, keepdim=True).clamp(min=1)
    mass = prefix.gather(1, retained - 1)
    ranks = (prefix < draws * mass).sum(dim=-1, keepdim=True)
    return index.gather(1, ranks).squeeze(-1).tolist()


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def reply_group(model, items, tokenizer, setups, args, seed, device):
    n = len(items)
    ids = torch.tensor([prompt for _, prompt, _ in items], device=device).repeat(len(setups), 1)
    cache = Franok1Cache()
    replies = [[] for _ in range(len(ids))]
    done = [False for _ in replies]
    stopped = ['limit' for _ in replies]
    # Paired uniform draws, independent of batch packing.
    draws = torch.stack([torch.rand(args.max_tokens, generator=torch.Generator().manual_seed(seed_for(seed, row)))
                         for row, _, _ in items], dim=1).repeat(1, len(setups)).to(device)
    for step in range(args.max_tokens):
        h = model.hidden(ids, cache=cache)[:, -1]
        logits = torch.cat([model.project(h[i*n:(i+1)*n], polish)
                            for i, (_, polish, _) in enumerate(setups)]).float()
        if step == 0:
            uncertainty = model.backbone.uncertainty_head(h).float().sigmoid().flatten().tolist()
        logits[:, DISALLOWED_SPECIAL_IDS] = -torch.inf
        for i, reply in enumerate(replies):
            if not done[i] and setups[i // n][2]:
                apply_guards(logits[i], reply, uncertainty[i])
        sampled = nucleus(logits, draws[step, :, None])
        for i, tok in enumerate(sampled):
            if done[i]:
                continue
            if tok in STOP_IDS:
                stopped[i], done[i] = 'end', True
            else:
                replies[i].append(tok)
                if setups[i // n][2] and looped(replies[i]):
                    stopped[i], done[i] = 'loop', True
        if all(done):
            break
        ids = torch.tensor([2 if done[i] else tok for i, tok in enumerate(sampled)], device=device).unsqueeze(1)
    for i, reply in enumerate(replies):
        row = items[i % n][0]
        was_loop = any(looped(reply[:t]) for t in range(24, len(reply) + 1))
        text = tokenizer.decode(reply, skip_special_tokens=True).strip()
        abstained = bool(reply and reply[0] == ABSTAIN_ID)
        unusable = was_loop or empty(text)
        yield setups[i // n][0], dict(id=row['id'], tag=row['tag'], lang=row['lang'], seed=seed, text=text,
                                     uncertainty=round(uncertainty[i], 4),
                                     length=len(reply), abstained=abstained, loop=was_loop,
                                     empty=empty(text), unusable=unusable, stop=stopped[i],
                                     correct=is_correct(row, text, abstained, unusable))


def read_gate(spec):
    """The abstain gate to evaluate with: 'off', a calibrated JSON file, or None for the constants in guards.py."""
    if spec is None:
        return dict(threshold=guards.ABSTAIN_THRESHOLD, bias_scale=guards.ABSTAIN_BIAS_SCALE, source='guards.py defaults')
    if spec == 'off':
        return dict(threshold=1.0, bias_scale=guards.ABSTAIN_BIAS_SCALE, source='off')
    gate = json.loads(Path(spec).read_text(encoding='utf-8'))
    if not (0 <= gate['threshold'] <= 1 and gate['bias_scale'] >= 0):
        raise ValueError(f'{spec}: invalid gate {gate}')
    return dict(threshold=gate['threshold'], bias_scale=gate['bias_scale'], source=str(spec))


def evaluate_set(model, path, tokenizer, setups, args, device, started):
    _, rows = load_benchmark(path, minimum=100)
    if args.limit:
        rows = rows[:args.limit]
    items = [(r, *encode_pair(tokenizer, r['question'], r['answer'])) for r in rows]
    loss, grouped = {}, defaultdict(list)
    for item in items:
        grouped[len(item[1])].append(item)
    results = {name: [] for name, _, _ in setups}
    for batch in chunks(sorted(items, key=lambda i: len(i[1]) + len(i[2])), args.batch):
        ids, targets = pack([(p, a) for _, p, a in batch], device)
        h = model.hidden(ids)
        for polished in sorted({s[1] for s in setups}):
            ce = F.cross_entropy(model.project(h, polished).float().transpose(1, 2), targets, reduction='none')
            for (row, _, answer), total in zip(batch, ce.sum(dim=-1).tolist()):
                loss[polished, row['id'], row['lang']] = (total, len(answer))
    polish_by_name = {name: polished for name, polished, _ in setups}
    for seed in range(args.seed, args.seed + args.seeds):
        for group in grouped.values():
            for batch in chunks(group, args.batch):
                for name, record in reply_group(model, batch, tokenizer, setups, args, seed, device):
                    record['nll'], record['target_tokens'] = loss[polish_by_name[name], record['id'], record['lang']]
                    results[name].append(record)
        print(f'{path.stem} seed={seed} prompts={len(items)} seconds={time.monotonic() - started:.1f}', flush=True)
    return results


@torch.inference_mode()
def evaluate(args):
    if min(args.batch, args.max_tokens, args.seeds) < 1 or args.limit < 0:
        raise ValueError('Batch, token and seed counts must be positive, and the limit zero or positive')
    device = torch.device(args.device)
    torch.set_num_threads(4)
    tokenizer = load_tokenizer(args.model / 'tokenizer.json')
    polish = load_polish(args.polish) if args.polish else None
    model = MountedPolish(load_backbone(args.model, device), polish).to(device).eval()
    setups = [s for s in SETUPS if (polish is not None or not s[1]) and (not args.setup or s[0] in args.setup)]
    if not setups:
        raise ValueError('No requested evaluation configs are available')
    gate = read_gate(args.gate)
    print(f'abstain gate: {gate}', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    sets = {}
    with autocast(device), patch.multiple(guards, ABSTAIN_THRESHOLD=gate['threshold'], ABSTAIN_BIAS_SCALE=gate['bias_scale']):
        for path in args.benchmark:
            sets[path.stem] = dict(setups=evaluate_set(model, path, tokenizer, setups, args, device, start))
    write_json(args.out, dict(seeds=list(range(args.seed, args.seed + args.seeds)), max_tokens=args.max_tokens,
                             temperature=TEMPERATURE, top_p=TOP_P, gate=gate, sets=sets))
    for name, result in sets.items():
        print(f'\n## {name}\n' + table(result['setups']), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--polish', type=Path)
    parser.add_argument('--benchmark', type=Path, action='append', default=[], help='evaluation TSV; repeat for several sets (default: heldout.tsv)')
    parser.add_argument('--gate', help="'off' or a calibrated abstain_gate.json; default: the constants in guards.py")
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--setup', choices=[s[0] for s in SETUPS], action='append')
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--max-tokens', type=int, default=48)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--seeds', type=int, default=1, help='decoding seeds, starting at --seed')
    args = parser.parse_args()
    args.benchmark = args.benchmark or [Path('eval/franok1/heldout.tsv')]
    evaluate(args)
