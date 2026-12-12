"""Audit whether frozen Franok-1 uses its question, independently of lookup.

Run from the repository root with python -m eval.franok1.conditioning.
Each answer is teacher-forced under its own question, a different same-language,
same-task question, and an empty user turn. Only development data select scale.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from training.franok1.data import BOS, USER, EOS, ASSISTANT
from training.franok1.polish import (MountedPolish, encode_pair, load_backbone,
                                    load_polish, pack)
from training.franok1.tokenizer import load_tokenizer
from .score import load_benchmark

EMPTY = [BOS, USER, EOS, ASSISTANT]
SCALES = (0.0, 0.25, 0.5, 1.0, 2.0)


def controls(rows):
    """A fixed derangement. Do not swap identical abstention references."""
    groups = {}
    for row in rows:
        if row['tag'] != 'unanswerable':
            groups.setdefault((row['lang'], row['tag']), []).append(row)
    for group in groups.values():
        if len(group) < 2:
            raise ValueError('Need two or more topics per language and task')
        for i, row in enumerate(group):
            other = group[(i + 1) % len(group)]
            if row['id'] == other['id'] or row['question'] == other['question']:
                raise ValueError('Swapped question must differ from original')
            yield row, other


def measure(logits, targets, scales):
    actual, swapped, empty = logits
    def nll(x):
        return F.cross_entropy(x.float(), targets, reduction='none')
    result = {'matched': nll(actual), 'swapped': nll(swapped), 'empty': nll(empty)}
    for alpha in scales:
        if alpha:
            result[str(alpha)] = nll(actual + alpha * (actual - empty))
    return result


@torch.inference_mode()
def evaluate(model, tokenizer, rows, batch, scales):
    cases = []
    for row, other in controls(rows):
        prompt, answer = encode_pair(tokenizer, row['question'], row['answer'])
        swap, _ = encode_pair(tokenizer, other['question'], row['answer'])
        cases.append((row, prompt, swap, answer))
    cases.sort(key=lambda c: max(len(c[1]), len(c[2])) + len(c[3]))
    result = []
    for start in range(0, len(cases), batch):
        group = cases[start:start + batch]
        views = []
        for idx in (1, 2, None):
            pairs = [(c[idx] if idx else EMPTY, c[3]) for c in group]
            ids, targets = pack(pairs, torch.device('cpu'))
            valid = targets != -100
            h = model.hidden(ids)[valid]
            views.append((h, targets[valid]))
        labels = views[0][1]
        if any(not torch.equal(target, labels) for _, target in views[1:]):
            raise ValueError('Unaligned answer tokens')
        sizes = [len(c[-1]) for c in group]
        for applied in (False, True):
            logits = [model.project(x, applied) for x, _ in views]
            losses = measure(logits, labels, scales)
            split = {k: values.split(sizes) for k, values in losses.items()}
            for i, (row, *_) in enumerate(group):
                result.append(dict(topic=row['id'], lang=row['lang'], tag=row['tag'],
                                   head='polish' if applied else 'base', tokens=sizes[i],
                                   loss={k: float(v[i].double().sum()) for k, v in split.items()}))
        print(f'{min(start+batch, len(cases))}/{len(cases)}', flush=True)
    return result


def summary(records):
    tokens = sum(r['tokens'] for r in records)
    loss = {k: sum(r['loss'][k] for r in records) / tokens for k in records[0]['loss']}
    wins = sum(r['loss']['matched'] < r['loss']['swapped'] for r in records)
    return dict(n=len(records), tokens=tokens, preferred= wins, ce=loss)


def select(dev):
    # Minimize natural-log loss per answer token, with ties favoring no guidance.
    return min(SCALES, key=lambda a: dev['ce'][str(a) if a else 'matched'])


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native', type=Path, default=Path('work/franok1/out/native_hf'))
    p.add_argument('--polish', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--threads', type=int, default=5)
    p.add_argument('--batch', type=int, default=12)
    args = p.parse_args()
    if min(args.threads, args.batch) <= 0:
        p.error('Positive batch and thread counts required')
    torch.set_num_threads(args.threads)
    torch.manual_seed(1729)
    tokenizer = load_tokenizer(args.native / 'tokenizer.json')
    model = MountedPolish(load_backbone(args.native, torch.device('cpu')), load_polish(args.polish)).eval()
    files = [args.native / 'model.safetensors', args.native / 'config.json', args.native / 'tokenizer.json',
             args.polish / 'polish.safetensors', args.polish / 'polish_config.json']
    report = dict(hashes={f.name: sha(f) for f in files}, scale={}, splits={})
    topics = set()
    for split in ('dev', 'heldout'):
        path = Path(__file__).with_name(split + '.tsv')
        current, rows = load_benchmark(path, minimum=100)
        if topics.intersection(current):
            raise ValueError('Evaluation and development topics overlap')
        topics.update(current)
        report['hashes'][path.name] = sha(path)
        records = evaluate(model, tokenizer, rows, args.batch,
                           SCALES if split == 'dev' else sorted(set(report['scale'].values())))
        stats = {}
        for head in ('base', 'polish'):
            group = [r for r in records if r['head'] == head]
            stats[head] = {'all': summary(group), **{
                lang: summary([r for r in group if r['lang'] == lang]) for lang in ('en', 'tr')}}
            if split == 'dev':
                report['scale'][head] = select(stats[head]['all'])
            print(split, head, stats[head]['all'], 'scale:', report['scale'][head], flush=True)
        report['splits'][split] = dict(stats=stats, examples=records)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
