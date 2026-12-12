"""Fit a mergeable low-rank update to the last Polish block on CPU.

Compare each reference with an unrelated prompt in its own language. Cache
only frozen activations, then optimize the paired loss without rerunning the
backbone. The candidate is experimental and must pass a generation check.
"""

import argparse
import copy
import math
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from eval.franok1.conditioning import controls, summary
from eval.franok1.score import load_benchmark, normalize
from .fact_head import examples
from .polish import (MountedPolish, encode_pair, load_backbone, load_polish,
                     pack, save_polish, write_json)
from .tokenizer import load_tokenizer


class LowRank(nn.Module):
    def __init__(self, block, rank):
        super().__init__()
        self.a = nn.Linear(block.down.in_features, rank, bias=False)
        self.b = nn.Linear(rank, block.down.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, activation):
        return self.b(self.a(activation))

    @torch.no_grad()
    def merge(self, block):
        block.down.weight.add_(self.b.weight @ self.a.weight)


def train_rows(tokenizer, per_language, seed):
    # examples() excludes the benchmark prompts and reserved topic phrases.
    rows = list(examples())
    random.Random(seed).shuffle(rows)
    selected = []
    for lang in ('en', 'tr'):
        used, answers = set(), set()
        for topic, language, q, a in rows:
            if language != lang or topic in used or normalize(a) in answers:
                continue
            p, y = encode_pair(tokenizer, q, a)
            if len(p) > 28 or len(y) > 14:
                continue
            used.add(topic)
            answers.add(normalize(a))
            selected.append(dict(id=topic, lang=lang, question=q, answer=a, tag='fact'))
            if len(used) == per_language:
                break
        if len(used) != per_language:
            raise ValueError(f'Only {len(used)} eligible {lang} examples')
    return selected


@torch.no_grad()
def frozen_features(polish, hidden):
    for block in polish.blocks[:-1]:
        hidden = block(hidden)
    last = polish.blocks[-1]
    u = last.norm(hidden)
    x = F.silu(last.gate(u)) * last.up(u)
    return hidden + last.alpha * last.down(x), last.alpha * x


@torch.no_grad()
def cache(model, tokenizer, rows, batch):
    cases = []
    for row, other in controls(rows):
        prompt, answer = encode_pair(tokenizer, row['question'], row['answer'])
        swapped, _ = encode_pair(tokenizer, other['question'], row['answer'])
        cases.append((row, prompt, swapped, answer))
    cases.sort(key=lambda c: max(len(c[1]), len(c[2])) + len(c[3]))
    result = []
    for i in range(0, len(cases), batch):
        group = cases[i:i+batch]
        pairs = [(case[j], case[3]) for j in (1, 2) for case in group]
        ids, y = pack(pairs, torch.device('cpu'))
        valid = y != -100
        h, x = frozen_features(model.polish, model.hidden(ids)[valid])
        sizes = [len(case[3]) for case in group]
        h, x = (t.reshape(2, sum(sizes), -1).split(sizes, dim=1) for t in (h, x))
        for case, base, features in zip(group, h, x):
            result.append((case[0], base, features, torch.tensor(case[3])))
        print(f'cached {len(result)}/{len(cases)}', flush=True)
    return result


def paired_nll(model, update, group):
    _, hs, xs, ys = zip(*group)
    hidden = torch.cat(hs, dim=1) + update(torch.cat(xs, dim=1))
    logits = model.backbone.project_lm_head(hidden)
    labels = torch.cat(ys).repeat(2)
    loss = F.cross_entropy(logits.flatten(0, 1), labels, reduction='none')
    return loss.view(2, -1).split([len(y) for y in ys], dim=1)


def objective(losses, weight):
    # Each prompt contributes equally to the margin term, regardless of length.
    matched, swapped = torch.stack([loss.mean(dim=1) for loss in losses], dim=1)
    return torch.cat(losses, dim=1)[0].mean() + weight * F.softplus(matched - swapped).mean()


@torch.no_grad()
def score(model, update, rows, batch):
    records = []
    for start in range(0, len(rows), batch):
        group = rows[start:start+batch]
        for loss in paired_nll(model, update, group):
            a, b = loss.double().sum(dim=1).tolist()
            records.append(dict(tokens=loss.shape[1], loss={'matched': a, 'swapped': b}))
    return summary(records)


def fit(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.out.exists():
        raise FileExistsError('Use a new output path to keep the original checkpoint intact')
    tok = load_tokenizer(args.native / 'tokenizer.json')
    train = train_rows(tok, args.per_language, args.seed)
    _, dev = load_benchmark(Path('eval/franok1/dev.tsv'), minimum=100)
    model = MountedPolish(load_backbone(args.native, 'cpu'), load_polish(args.polish)).eval().requires_grad_(False)
    update = LowRank(model.polish.blocks[-1], args.rank)
    print('Trainable parameters:', sum(p.numel() for p in update.parameters()), flush=True)
    optimizer = torch.optim.AdamW(update.parameters(), lr=args.lr)
    data = cache(model, tok, train, args.batch)
    validation = cache(model, tok, dev, args.batch)
    best = score(model, update, validation, args.batch)
    results = [best]
    state = copy.deepcopy(update.state_dict())
    epoch = 0
    print('initial', best, flush=True)
    for step in range(1, args.epochs+1):
        for indices in torch.randperm(len(data)).split(args.batch):
            group = [data[i] for i in indices.tolist()]
            loss = objective(paired_nll(model, update, group), args.weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(update.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        metrics = score(model, update, validation, args.batch)
        print('epoch', step, metrics, flush=True)
        results.append(metrics)
        if metrics['ce']['matched'] < best['ce']['matched'] and metrics['preferred'] >= results[0]['preferred']:
            best, epoch = metrics, step
            state = copy.deepcopy(update.state_dict())
    if args.keep_last:
        # Label the unselected checkpoint explicitly for a paired diagnostic.
        last = copy.deepcopy(model.polish)
        update.merge(last.blocks[-1])
        save_polish(last, args.out / 'last-experimental')
    update.load_state_dict(state)
    update.merge(model.polish.blocks[-1])
    save_polish(model.polish, args.out)
    reloaded = load_polish(args.out)
    torch.testing.assert_close(model.polish.state_dict(), reloaded.state_dict(), atol=0, rtol=0)
    write_json(args.out / 'contrast.json', dict(epoch=epoch, metrics=results,
               settings={k:v for k,v in vars(args).items() if not isinstance(v, Path)}))
    print('Selected epoch:', epoch, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=Path('work/franok1/out/native_hf'))
    parser.add_argument('--polish', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--keep-last', action='store_true', help='Save the unselected final step separately for diagnostics')
    parser.add_argument('--per-language', type=int, default=112)
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--weight', type=float, default=2.0)
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--seed', type=int, default=1729)
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.batch, args.rank) < 1 or args.per_language < 2:
        parser.error('Positive sizes and at least two topics per language required')
    if not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.weight) and args.weight >= 0):
        parser.error('Expected a positive learning rate and nonnegative contrast weight')
    fit(args)
