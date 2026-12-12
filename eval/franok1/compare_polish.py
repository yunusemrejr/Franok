"""Pair two Polish checkpoints with the same draws and the same frozen model."""

import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

from training.franok1.polish import (encode_pair, load_backbone, load_polish,
                                    write_json)
from training.franok1.tokenizer import load_tokenizer
from .conditioning import sha
from .run import chunks, reply_group
from .score import load_benchmark


def groups(path, tokenizer, largest):
    _, rows = load_benchmark(path, minimum=100)
    groups = defaultdict(list)
    for row in rows:
        prompt, answer = encode_pair(tokenizer, row['question'], row['answer'])
        groups[len(prompt)].append((row, prompt, answer))
    # A CPU smoke test may use only the largest equal-length batches. Never
    # select by answer, tag, probability or candidate performance.
    sizes = sorted(groups, key=lambda n: (-len(groups[n]), n))
    for length in sizes[:largest or None]:
        yield groups[length]


def totals(rows):
    answerable = [r for r in rows if r['tag'] != 'unanswerable']
    unknown = [r for r in rows if r['tag'] == 'unanswerable']
    return dict(answerable=len(answerable), hit=sum(r['correct'] for r in answerable),
                false_abstention=sum(r['abstained'] for r in answerable),
                unknown=len(unknown), correct_abstention=sum(r['correct'] for r in unknown),
                unusable=sum(r['unusable'] for r in rows))


@torch.inference_mode()
def compare(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tok = load_tokenizer(args.native / 'tokenizer.json')
    base = load_backbone(args.native, 'cpu')
    models = dict(released=load_polish(args.polish), candidate=load_polish(args.candidate))
    # reply_group shares uniform draws, never generated tokens, between setups.
    engine = SimpleNamespace(backbone=base,
                             hidden=lambda ids, cache: base.forward_backbone(ids, cache=cache)[0],
                             project=lambda h, name: base.project_lm_head(models[name](h)))
    setups = [(name, name, True) for name in models]
    output = dict(seed=args.seed, max_tokens=args.max_tokens, weights={
        'native': sha(args.native / 'model.safetensors'),
        'released': sha(args.polish / 'polish.safetensors'),
        'candidate': sha(args.candidate / 'polish.safetensors')}, sets={})
    for split, limit in [('heldout', args.largest), ('paraphrase', 1 if args.largest else 0)]:
        path = Path(__file__).with_name(split + '.tsv')
        output['sets'][split] = stats = dict(sha256=sha(path), lengths=[], rows={name: [] for name in models})
        for group in groups(path, tok, limit):
            stats['lengths'].append(len(group[0][1]))
            for batch in chunks(group, args.batch):
                for name, result in reply_group(engine, batch, tok, setups, args, args.seed, torch.device('cpu')):
                    stats['rows'][name].append(result)
            print(split, stats['lengths'][-1], len(group), flush=True)
        stats['totals'] = {name: totals(rows) for name, rows in stats['rows'].items()}
        print(stats['totals'], flush=True)
    write_json(args.output, output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native', type=Path, default=Path('work/franok1/out/native_hf'))
    for key in ('polish', 'candidate', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--seed', type=int, default=1729)
    p.add_argument('--threads', type=int, default=5)
    p.add_argument('--largest', type=int, default=0, help='Use N largest held-out length groups and one paraphrase group')
    p.add_argument('--batch', type=int, default=20)
    p.add_argument('--max-tokens', type=int, default=48)
    args = p.parse_args()
    if args.largest < 0 or min(args.threads, args.batch, args.max_tokens) < 1:
        p.error('Expected nonnegative group count and positive batch, token and thread counts')
    compare(args)
