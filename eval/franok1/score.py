"""Read the bilingual benchmark and aggregate token and generation scores."""

import csv
import math
from pathlib import Path
import re
import statistics
import unicodedata

TAGS = ('fact', 'explain', 'unanswerable')
LANGS = ('en', 'tr')


def normalize(text):
    text = unicodedata.normalize('NFKD', text.casefold().replace('ı', 'i'))
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return ' '.join(re.findall(r'[^\W_]+', text))


def load_benchmark(path, minimum=150):
    topics, rows = {}, []
    with Path(path).open(encoding='utf-8', newline='') as handle:
        for topic, tag, terms, en, en_ref, en_acc, tr, tr_ref, tr_acc in list(csv.reader(handle, delimiter='	'))[1:]:
            if topic in topics or tag not in TAGS or not terms:
                raise ValueError(f'Invalid or duplicate benchmark topic: {topic}')
            topics[topic] = {normalize(term) for term in terms.split('|')}
            for lang, question, ref, accepted in (('en', en, en_ref, en_acc), ('tr', tr, tr_ref, tr_acc)):
                if not question or not ref or (accepted == '-') != (tag == 'unanswerable'):
                    raise ValueError(f'Incomplete reference for {topic}/{lang}')
                if tag == 'unanswerable':
                    ref = '<|abstain|> ' + ref
                aliases = [] if accepted == '-' else [normalize(a) for a in accepted.split('|')]
                if aliases and not any(f' {a} ' in f' {normalize(ref)} ' for a in aliases):
                    raise ValueError(f'Reference fails its accepted aliases: {topic}/{lang}')
                rows.append(dict(id=topic, tag=tag, lang=lang, question=question, answer=ref, accepted=aliases))
    if len(rows) < minimum or '' in set().union(*topics.values()):
        raise ValueError(f'Benchmark needs at least {minimum} prompts and nonempty topic phrases')
    return topics, rows


def is_correct(row, text, abstained, unusable):
    if unusable:
        return False
    if row['tag'] == 'unanswerable':
        return abstained
    text = f' {normalize(text)} '
    return not abstained and any(f' {alias} ' in text for alias in row['accepted'])


def wilson_half_width(hits, n, z=1.96):
    """Half-width of the 95% Wilson interval for hits out of n independent prompts."""
    p = hits / n
    return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def seeds_of(rows):
    return sorted({r.get('seed', 0) for r in rows})


def rate_cell(group, key):
    """Pooled rate over decoding seeds with the prompt-sampling interval and, for several seeds, the seed spread."""
    if not group:
        return '—'
    seeds = seeds_of(group)
    per_seed = [[bool(r[key]) for r in group if r.get('seed', 0) == s] for s in seeds]
    n = len(per_seed[0])
    rates = [sum(flags) / n for flags in per_seed]
    mean = statistics.fmean(rates)
    cell = f'{sum(map(sum, per_seed))}/{n * len(seeds)} ({mean:.1%} ±{wilson_half_width(mean * n, n):.1%}'
    if len(seeds) > 1:
        cell += f', seed sd {statistics.stdev(rates):.1%}'
    return cell + ')'


def table(results):
    lines = ['| Slice | Setup | N | Automatic hits | False abstain | Looped or empty | Mean reply tokens | Answer CE |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for tag in (None, *TAGS):
        for lang in (None, *LANGS):
            for setup, rows in results.items():
                group = [r for r in rows if (not tag or r['tag'] == tag) and (not lang or r['lang'] == lang)]
                if not group:
                    continue
                seeds = seeds_of(group)
                n = len(group) // len(seeds)
                answerable = [r for r in group if r['tag'] != 'unanswerable']
                first = [r for r in group if r.get('seed', 0) == seeds[0]]
                loss = sum(r['nll'] for r in first) / sum(r['target_tokens'] for r in first)
                mean = sum(r['length'] for r in group) / len(group)
                lines.append(f'| {tag or "All"}/{lang or "all"} | {setup} | {n} | {rate_cell(group, "correct")} | '
                             f'{rate_cell(answerable, "abstained")} | {rate_cell(group, "unusable")} | {mean:.1f} | {loss:.3f} |')
    return '\n'.join(lines) + '\n'
