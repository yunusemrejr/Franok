"""Paired zero-shot ARC-Easy test. Never uses chat routing, tools or generation."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from training.franok1.polish import load_backbone, load_polish, pack
from .conditioning import sha

DATA_SHA = '4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177'


def subset(rows, size):
    eligible = [row for row in rows if len(row['choices']['text']) == 4]
    if len({r['id'] for r in eligible}) != len(eligible) or not 0 < size <= len(eligible):
        raise ValueError('Expected unique IDs and a valid subset size')
    return sorted(eligible, key=lambda row: hashlib.sha256(row['id'].encode()).digest())[:size]


def inputs(tokenizer, bos, rows):
    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids
    for row in rows:
        question = 'Question: ' + row['question'] + '\nAnswer:'
        for view, prompt in [('full', question), ('empty', 'Question: \nAnswer:')]:
            prefix = encode(prompt)
            for index, choice in enumerate(row['choices']['text']):
                suffix = encode(' ' + choice)
                if not choice or not suffix or prefix + suffix != encode(prompt + ' ' + choice):
                    raise ValueError(f"Invalid answer boundary for {row['id']}")
                yield (row['id'], view, index), ([bos] + prefix, suffix)


@torch.inference_mode()
def score(tokenizer, bos, rows, batch_size, project):
    ordered = sorted(inputs(tokenizer, bos, rows), key=lambda item: sum(map(len, item[1])))
    scores = defaultdict(dict)
    for i in range(0, len(ordered), batch_size):
        keys, pairs = zip(*ordered[i:i + batch_size])
        ids, y = pack(pairs, torch.device('cpu'))
        valid = y != -100
        sizes = [len(a) for _, a in pairs]
        for name, logits in project(ids, valid):
            losses = F.cross_entropy(logits.float(), y[valid], reduction='none')
            if not torch.isfinite(losses).all():
                raise ValueError('Nonfinite scores')
            for key, loss in zip(keys, losses.split(sizes)):
                scores[name][key] = -loss.double().sum().item()
        if not i or i % (batch_size * 10) == 0:
            print(','.join(scores), i+len(keys), '/', len(ordered), flush=True)
    return scores


def summarize(rows, scores):
    result = {}
    for model, values in scores.items():
        hits = defaultdict(list)
        for r in rows:
            gold = r['choices']['label'].index(r['answerKey'])
            full = [values[r['id'], 'full', j] for j in range(4)]
            empty = [values[r['id'], 'empty', j] for j in range(4)]
            norms = [len(s) for s in r['choices']['text']]
            for metric, scores4 in [('sum', full), ('per_character', [s/n for s,n in zip(full,norms)]),
                                    ('question_lift', [s-u for s,u in zip(full,empty)]),
                                    ('empty_per_character', [s/n for s,n in zip(empty,norms)])]:
                hits[metric].append(max(range(4), key=scores4.__getitem__) == gold)
        result[model] = dict(hits)
    return result


def paired(a, b):
    """Counts and two-sided exact sign test conditional on discordant pairs."""
    if len(a) != len(b):
        raise ValueError('Unequal test sizes')
    left = sum(x and not y for x, y in zip(a, b))
    right = sum(y and not x for x, y in zip(a, b))
    n = left + right
    p = 2 * sum(math.comb(n, i) for i in range(min(left, right)+1)) / 2**n
    return dict(left_only=left, right_only=right, p=min(1., p))


def run(args):
    import pyarrow.parquet as pq
    torch.set_num_threads(args.threads)
    if sha(args.data) != DATA_SHA:
        raise ValueError('Expected the pinned ARC-Easy test file')
    rows = subset(pq.read_table(args.data).to_pylist(), args.size)
    native = load_backbone(args.native, 'cpu')
    polish = load_polish(args.polish) if args.polish else None
    tokenizer = Tokenizer.from_file(str(args.native / 'tokenizer.json'))

    def franok(ids, valid):
        h = native.forward_backbone(ids)[0][valid]
        yield 'base', native.project_lm_head(h)
        if polish is not None:
            yield 'polish', native.project_lm_head(polish(h))

    scores = score(tokenizer, 1, rows, args.batch, franok)
    native = polish = None  # Free the first model before loading the comparator.
    files = [args.native/'model.safetensors']
    if args.polish:
        files.append(args.polish/'polish.safetensors')
    if args.baseline:
        from transformers import AutoModelForCausalLM
        baseline = AutoModelForCausalLM.from_pretrained(
            args.baseline, local_files_only=True, use_safetensors=True,
            trust_remote_code=False, dtype=torch.float32).eval()
        tok = Tokenizer.from_file(str(args.baseline / 'tokenizer.json'))

        def compare(ids, valid):
            h = baseline.model(ids, use_cache=False).last_hidden_state[valid]
            yield 'smollm2_135m', baseline.get_output_embeddings()(h)

        scores.update(score(tok, baseline.config.bos_token_id, rows, args.batch, compare))
        files.append(args.baseline/'model.safetensors')
    hits = summarize(rows, scores)
    counts = {m: {k: sum(v) for k,v in stats.items()} for m, stats in hits.items()}
    tests = {m: paired(stats['per_character'], hits['smollm2_135m']['per_character'])
             for m, stats in hits.items() if m != 'smollm2_135m' and args.baseline}
    print(counts, tests, flush=True)
    result = dict(n=len(rows), data_sha256=DATA_SHA, weights=dict(zip(scores, map(sha, files))),
                  ids_sha256=hashlib.sha256('\n'.join(r['id'] for r in rows).encode()).hexdigest(),
                  counts=counts, paired_against_smollm2=tests)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native', type=Path, default=Path('work/franok1/out/native_hf'))
    p.add_argument('--polish', type=Path, help='Optional adapter for the original Franok-1 checkpoint')
    for arg in ('data','output'):
        p.add_argument('--'+arg, type=Path, required=True)
    p.add_argument('--baseline', type=Path, help='Local SmolLM2-135M directory')
    p.add_argument('--size', type=int, default=96)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--threads', type=int, default=5)
    args = p.parse_args()
    if min(args.batch,args.threads) < 1:
        p.error('Expected a positive thread and batch count')
    run(args)
