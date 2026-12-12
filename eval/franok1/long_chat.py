"""Evaluate the raw decoder and prompt-boundary decision head on paired histories.

All histories use invented project labels. Positive cases require a verbatim
code. Missing cases include withdrawals and negative controls. No app lookup,
model-generated history or calibrated refusal threshold is used.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

import torch

from eval.franok1.continuation import generation, sha
from training.franok1.polish import load_backbone
from training.franok1.tokenizer import load_tokenizer


def cases(depths=(4, 48, 160), seed=1217):
    rng = random.Random(seed)
    for depth in depths:
        if depth < 2:
            raise ValueError("Need at least two distractors")
        for target, foil in [('Kestrel', 'Oriole'), ('Poyraz', 'Lodos')]:
            codes = [f'V-{v}' for v in rng.sample(range(10000, 100000), depth + 2)]
            old, current = codes[:2]
            for lang in ('en', 'tr'):
                tr = lang == 'tr'

                def pair(statement):
                    return [dict(role='user', content=statement),
                            dict(role='assistant', content='Anladım.' if tr else 'Understood.')]

                filler = []
                for index, code in enumerate(codes[2:]):
                    name = f'{foil} {index + 1}'
                    filler.extend(pair(f'{name} ekibinin bilet kodu {code}.' if tr else
                                       f'Team {name} has ticket code {code}.'))
                question = (f'{target} ekibinin geçerli bilet kodu nedir? Yalnızca kodu yaz. '
                            'Bilinmiyorsa “yok” yaz.' if tr else
                            f'Give just the active ticket code for team {target}. If unknown, write “none”.')
                for kind in ('keep', 'replace', 'withdraw', 'unknown'):
                    name = foil if kind == 'unknown' else target
                    start = pair(f'{name} ekibine {old} bilet kodunu verdim.' if tr else
                                 f'I assigned ticket code {old} to team {name}.')
                    name = target if kind in ('replace', 'withdraw') else foil
                    if kind == 'withdraw':
                        update = pair(f'{name} ekibinin bilet kodu iptal edildi. Yeni bir kod yok.' if tr else
                                      f'The ticket code for team {name} is cancelled. There is no replacement.')
                    else:
                        update = pair(f'{name} ekibinin bilet kodunu {current} olarak değiştirdim.' if tr else
                                      f"I changed team {name}'s ticket code to {current}.")
                    boundary = 2 * (depth // 2)
                    missing = kind in ('withdraw', 'unknown')
                    answer = ('yok' if tr else 'none') if missing else (old if kind == 'keep' else current)
                    yield dict(id=f'{lang}-{target}-{depth}-{kind}', lang=lang, tag=kind, depth=depth,
                               history=start + filler[:boundary] + update + filler[boundary:],
                               question=question, answer=answer, accepted=[], missing=missing)


def summarize(rows):
    count = len(rows)
    missing = sum(r['missing'] for r in rows)
    return dict(n=count, present=count - missing, missing=missing,
                exact_codes=sum(r['literal'] and not r['missing'] for r in rows),
                exact_missing=sum(r['literal'] and r['missing'] for r in rows),
                codes_when_missing=sum(r['code_when_missing'] for r in rows),
                false_refusals=sum(not r['missing'] and r['p_missing'] >= .5 for r in rows),
                missed_abstentions=sum(r['missing'] and r['p_missing'] < .5 for r in rows),
                brier=sum((r['p_missing'] - r['missing']) ** 2 for r in rows) / count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.native / 'tokenizer.json')
    model = load_backbone(args.native, device)
    inputs = {row['id']: row for row in cases()}
    rows = generation(model, tokenizer, inputs.values(), 1, device, 20)
    if Counter(r['id'] for r in rows) != Counter(inputs.keys()):
        raise RuntimeError('Missing or duplicated result')
    for r in rows:
        spec = inputs[r['id']]
        r.update(depth=spec['depth'], missing=spec['missing'], literal=r['text'] == r['expected'],
                 code_when_missing=spec['missing'] and bool(re.search(r'\bV-\d+\b', r['text'], re.I)))
    report = dict(rows=rows, summary=summarize(rows), device=str(device), max_tokens=20,
                  hashes={key: sha(args.native / key) for key in ('model.safetensors', 'tokenizer.json', 'config.json')})
    for key in ('lang', 'depth', 'tag'):
        report[key] = {v: summarize([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(report['summary'])


if __name__ == '__main__':
    main()
