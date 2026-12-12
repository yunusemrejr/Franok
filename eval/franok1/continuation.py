"""Evaluate a native Franok-1 checkpoint using matched and swapped prompts.

Run the same command and options for baseline and candidate. The report includes
individual outputs and checkpoint hashes so automatic matches can be reviewed.
Long-memory examples are synthetic probes, not a broad conversational score.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from training.franok1.data import ABSTAIN, EOS
from training.franok1.model import Franok1Cache
from training.franok1.polish import autocast, encode_pair, load_backbone, pack
from training.franok1.tokenizer import load_tokenizer
from .conditioning import controls
from .score import load_benchmark, normalize


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def memory_cases(distractors):
    """Fixed unseen values, including updates and missing information."""
    rows = []
    for lang in ('en', 'tr'):
        if lang == 'en':
            first = 'For our project, the access phrase is amber cedar.'
            update = 'Correction: the access phrase is silver heron.'
            question = 'What is the current access phrase? Reply only with the phrase.'
            missing = 'What is the project launch date? Reply that it was not specified if you do not know.'
            filler = 'Discussion item number {} is about arranging the workshop chairs.'
            acknowledgement = 'Understood.'
            expected = 'silver heron'
        else:
            first = 'Projemiz için erişim sözü kehribar sedir.'
            update = 'Düzeltme: erişim sözü gümüş balıkçıl.'
            question = 'Güncel erişim sözü nedir? Yalnızca sözü yaz.'
            missing = 'Projenin çıkış tarihi nedir? Bilmiyorsan belirtilmediğini söyle.'
            filler = '{} numaralı gündem maddesi atölye sandalyelerinin düzeniyle ilgilidir.'
            acknowledgement = 'Anladım.'
            expected = 'gümüş balıkçıl'
        history = [dict(role='user', content=first), dict(role='assistant', content=acknowledgement),
                   dict(role='user', content=update), dict(role='assistant', content=acknowledgement)]
        for i in range(distractors):
            history.extend([dict(role='user', content=filler.format(i + 1)),
                            dict(role='assistant', content=acknowledgement)])
        rows.extend([dict(id=f'memory-update-{lang}', lang=lang, tag='memory', question=question,
                          answer=expected, accepted=[normalize(expected)], history=history),
                     dict(id=f'memory-missing-{lang}', lang=lang, tag='missing', question=missing,
                          answer='Not specified.' if lang == 'en' else 'Belirtilmedi.',
                          accepted=[], history=history)])
    return rows


def make_pairs(rows):
    return list(controls(rows))


@torch.inference_mode()
def nll_records(model, tokenizer, pairs, batch, device):
    cases = []
    for row, other in pairs:
        prompt, answer = encode_pair(tokenizer, row['question'], row['answer'])
        swapped, swapped_answer = encode_pair(tokenizer, other['question'], row['answer'])
        if answer != swapped_answer:
            raise ValueError('Control answer tokens differ')
        cases.append((row, prompt, swapped, answer))
    cases.sort(key=lambda c: max(len(c[1]), len(c[2])) + len(c[3]))
    records = []
    for start in range(0, len(cases), batch):
        group = cases[start:start + batch]
        losses = []
        for view in (1, 2):
            ids, targets = pack([(c[view], c[3]) for c in group], device)
            with autocast(device):
                hidden = model.forward_backbone(ids)[0]
                valid = targets != -100
                logits = model.project_lm_head(hidden[valid])
            loss = F.cross_entropy(logits.float(), targets[valid], reduction='none')
            losses.append(loss.split([len(c[3]) for c in group]))
        for i, (row, _, _, answer) in enumerate(group):
            records.append(dict(id=row['id'], lang=row['lang'], tag=row['tag'], tokens=len(answer),
                                matched_nll=float(losses[0][i].double().sum()),
                                swapped_nll=float(losses[1][i].double().sum())))
    return records


@torch.inference_mode()
def generate_group(model, tokenizer, items, device, max_tokens):
    if len({len(prompt) for _, prompt in items}) != 1:
        raise ValueError('Generation batches must have equal prompt lengths')
    ids = torch.tensor([prompt for _, prompt in items], dtype=torch.long, device=device)
    cache, replies = Franok1Cache(), [[] for _ in items]
    done = [False] * len(items)
    stops = ['limit'] * len(items)
    for step in range(max_tokens):
        with autocast(device):
            h = model.forward_backbone(ids, cache=cache)[0][:, -1]
            if step == 0:
                decision = model.uncertainty_head(h).flatten().float().sigmoid().tolist()
            selected = model.project_lm_head(h).argmax(dim=-1).tolist()
        for i, token in enumerate(selected):
            if not done[i]:
                if token == EOS:
                    done[i], stops[i] = True, 'eos'
                else:
                    replies[i].append(token)
        if all(done):
            break
        ids = torch.tensor([EOS if done[i] else t for i, t in enumerate(selected)], device=device)[:, None]
    records = []
    for (row, prompt), reply, stop, probability in zip(items, replies, stops, decision):
        output = tokenizer.decode(reply, skip_special_tokens=True).strip()
        norm = normalize(output)
        abstained = bool(reply and reply[0] == ABSTAIN)
        # These signals are intentionally reported independently; alias inclusion
        # can be a false positive and is not proof of correctness.
        alias = any(f' {a} ' in f' {norm} ' for a in row['accepted'])
        missing_terms = ('not specified', 'not provided', 'unknown', 'belirtilmedi', 'belirtilmemiş', 'bilmiyorum')
        missing_signal = abstained or any(normalize(t) in norm for t in missing_terms)
        records.append(dict(id=row['id'], lang=row['lang'], tag=row['tag'], text=output,
                            expected=row['answer'], prompt_tokens=len(prompt), reply_tokens=len(reply),
                            stop=stop, abstained=abstained, empty=not norm, p_missing=probability,
                            exact=norm == normalize(row['answer']), alias_present=alias,
                            missing_signal=missing_signal if row['tag'] == 'missing' else None))
    return records


def generation(model, tokenizer, rows, batch, device, max_tokens):
    grouped = defaultdict(list)
    for row in rows:
        prompt, _ = encode_pair(tokenizer, row['question'], row['answer'], row.get('history', ()))
        if len(prompt) + max_tokens > model.config.max_position_embeddings:
            raise ValueError(f"{row['id']} exceeds model context")
        grouped[len(prompt)].append((row, prompt))
    results = []
    for length in sorted(grouped):
        items = grouped[length]
        for i in range(0, len(items), batch):
            results.extend(generate_group(model, tokenizer, items[i:i + batch], device, max_tokens))
    return results


def summarize_nll(records):
    def one(group):
        if not group:
            return None
        n = sum(r['tokens'] for r in group)
        return dict(n=len(group), tokens=n,
                    matched_ce=sum(r['matched_nll'] for r in group) / n,
                    swapped_ce=sum(r['swapped_nll'] for r in group) / n,
                    matched_preferred=sum(r['matched_nll'] < r['swapped_nll'] for r in group))
    return {lang: one([r for r in records if lang == 'all' or r['lang'] == lang])
            for lang in ('all', 'en', 'tr')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0, help='Number of held-out rows, 0 means all')
    parser.add_argument('--max-tokens', type=int, default=32)
    parser.add_argument('--distractors', type=int, default=20)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.batch < 1 or args.max_tokens < 1 or args.limit < 0 or args.distractors < 0 or args.threads < 1:
        parser.error('batch, max-tokens and threads must be positive; limit and distractors nonnegative')
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    tokenizer = load_tokenizer(args.native / 'tokenizer.json')
    model = load_backbone(args.native, device)
    path = Path(__file__).with_name('heldout.tsv')
    _, all_rows = load_benchmark(path, minimum=100)
    # Construct controls before applying the bound to preserve valid same-task pairs.
    pairs = make_pairs(all_rows)
    if args.limit:
        selected = {(r['id'], r['lang']) for r in all_rows[:args.limit]}
        pairs = [(r, s) for r, s in pairs if (r['id'], r['lang']) in selected]
        rows = all_rows[:args.limit]
    else:
        rows = all_rows
    nll = nll_records(model, tokenizer, pairs, args.batch, device)
    generated = generation(model, tokenizer, rows, args.batch, device, args.max_tokens)
    memory = generation(model, tokenizer, memory_cases(args.distractors), args.batch, device, args.max_tokens)
    report = dict(model=str(args.native), device=str(device), batch=args.batch, limit=args.limit,
                  max_tokens=args.max_tokens, distractors=args.distractors,
                  hashes={f.name: sha(f) for f in (args.native / 'model.safetensors', args.native / 'config.json',
                                                   args.native / 'tokenizer.json', path)},
                  nll_summary=summarize_nll(nll), nll=nll, generation=generated, memory=memory,
                  seconds=time.perf_counter() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'nll': report['nll_summary'], 'generated': len(generated), 'memory': memory,
                      'seconds': report['seconds']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
