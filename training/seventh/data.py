"""Build the rows that train Franok 0.7's Plan and Pick circuits.

python -m training.seventh.data --out DIR [--per-lang 20000] [--seq 2048] [--makers 4000] [--negatives 3000]

Public chat conversations get weak labels from their own replies (training.seventh.labels). Synthetic messages add
what public chat lacks: exact arithmetic, unsupported output languages, recall inside a session, and requests to make
a chart, a design, a conversion or a timer, with the words to copy tagged for the Pick head.
"""
import argparse
import json
import random
import re
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from franok.echo import PICK_CLASSES, PLAN_CLASSES, PLAN_HEADS
from training.fifth.filter import load_tests
from training.sixth.prepare import ASSISTANT, BOS, DEFAULT, END, LANG_ID, SYSTEM, USER, text_hash
from training.sixth.sft import HeldoutIndex, concise, rejection
from training.sixth.sources import CATALOG, messages, pin, stream_rows
from training.sixth.tokenizer import PAD

from . import labels, makers, synth

NONE = 255
INDEX = {head: {name: i for i, name in enumerate(PLAN_CLASSES[head])} for head in PLAN_HEADS}
PICK = {name: i for i, name in enumerate(PICK_CLASSES)}
# Synthetic families the builder sizes itself; the generators' own defaults are larger than the public share allows.
SYNTH = dict(arithmetic=2500, language=1500, recall=2500, chart=3000, design=2500, convert=2000, timer=1200, negative=1500)
MADE = dict(chart='transform', design='write', convert='math', timer='other')
ARTICLE = re.compile(r'(?:a|an|the|my|our|bir|benim|bizim)\s+', re.I)
NO_SYSTEM = .15  # share of conversations without a system prompt, so the heads do not lean on it
ATTACH = .4  # share of synthetic turns placed at the end of a public conversation instead of standing alone


def named(intent, decision, form, length, tone):
    """Class names (or None) to the five indices in head order."""
    return tuple(NONE if name is None else INDEX[head][name] for head, name in zip(PLAN_HEADS, (intent, decision, form, length, tone)))


def trimmed(text, spans):
    """Topic spans lose a leading article so every source tags the bare subject."""
    out = []
    for start, end, kind in spans:
        if kind == 'topic' and (lead := ARTICLE.match(text, start, end)):
            start = lead.end()
        out.append((start, end, kind))
    return out


def tags(tok, text, spans):
    """Token ids of a message and the Pick class of each; None when a span cannot be cut on token edges."""
    enc = tok.encode(text, add_special_tokens=False)
    spans, got, out = trimmed(text, spans), Counter(), []
    for start, end in enc.offsets:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        hit = next((i for i, (a, b, _) in enumerate(spans) if a <= start and end <= b), None) if start < end else None
        out.append(PICK[spans[hit][2]] if hit is not None else 0)
        if hit is not None:
            got[hit] += end - start
    for i, (a, b, _) in enumerate(spans):
        if got[i] != sum(not c.isspace() for c in text[a:b]):
            return None
    return enc.ids, out


class Example:
    """One conversation as parallel token, mask, plan and pick lists."""

    def __init__(self, lang, system):
        self.ids = [BOS, LANG_ID[lang]]
        if system is not None:
            self.ids += [SYSTEM, *system, END]
        self.mask = [0] * len(self.ids)
        self.plan = [(NONE,) * len(PLAN_HEADS)] * len(self.ids)
        self.pick = [NONE] * len(self.ids)
        self.open = False

    def turn(self, user, picks, plan, reply, learn):
        if self.open:
            raise ValueError('a turn without a reply must be the last one')
        blank = (NONE,) * len(PLAN_HEADS)
        self.ids += [USER, *user, END, ASSISTANT]
        self.pick += [NONE, *picks, NONE, NONE]
        self.plan += [blank] * (len(user) + 2) + [plan]
        self.mask += [0] * (len(user) + 3)
        if reply is None:
            self.open = True
            return
        self.ids += [*reply, END]
        self.mask += [int(learn)] * (len(reply) + 1)
        self.plan += [blank] * (len(reply) + 1)
        self.pick += [NONE] * (len(reply) + 1)


def public(per_lang, tests, tok, seq, cache, counts):
    """Accepted public conversations per language: small sources give what they have, the rest share the remainder."""
    specs = [s for entry in CATALOG for s in (entry if isinstance(entry, tuple) else (entry,)) if s.kind == 'chat']
    order = ('everyday-en', 'everyday-tr')
    specs.sort(key=lambda s: (s.lang, s.name not in order))
    kept, seen = dict(en=[], tr=[]), set()
    for lang in kept:
        own = [s for s in specs if s.lang == lang]
        for n, raw in enumerate(own):
            spec, notes = pin(raw)
            if spec is None:
                print(f'unavailable: {raw.name}: {notes}', flush=True)
                continue
            quota = (per_lang - len(kept[lang])) // (len(own) - n)
            took, started = 0, time.time()
            with closing(stream_rows(spec, cache)) as rows:
                for _, row in rows:
                    if took >= quota:
                        break
                    turns = messages(row, spec)
                    category = str(row.get('kategori') or row.get('task_type') or row.get('source') or row.get('category') or 'all')
                    counts[spec.name, 'input'] += 1
                    if not turns or len(turns) % 2 or not all(concise(reply, lang) for reply in turns[1::2]):
                        counts[spec.name, 'reply_rules'] += 1
                        continue
                    if rejection(turns, lang, tests):
                        counts[spec.name, 'rejected'] += 1
                        continue
                    key = text_hash(turns)
                    if key in seen or sum(len(e.ids) + 2 for e in tok.encode_batch_fast(list(turns), add_special_tokens=False)) > seq - 400:
                        counts[spec.name, 'duplicate_or_long'] += 1
                        continue
                    seen.add(key)
                    kept[lang].append((spec.name, category, tuple(turns)))
                    took += 1
            counts[spec.name, 'kept'] = took
            print(f'{spec.name}: kept {took:,} of {counts[spec.name, "input"]:,} in {time.time() - started:.0f}s', flush=True)
    return kept


def synthetic(rng, lang, scale, n_makers, n_negatives):
    """Synthetic final turns: (user, reply or None, spans, five label names with None where the reply decides, learn)."""
    out = []
    counts = {kind: max(1, round(n * scale)) for kind, n in SYNTH.items()}
    for kind, turns, spans in synth.conversations(rng, lang, counts):
        if kind in MADE:
            topic = next((turns[0][a:b] for a, b, k in spans if k == 'topic'), '')
            tone = synth.design_tone(topic, lang) if kind == 'design' else None
            out.append((kind, turns, list(spans), (MADE[kind], kind, 'value', None, tone), False))
        else:
            out.append((kind, turns, [], ('negative' if kind == 'negative' else None), kind == 'recall'))
    for e in makers.examples(rng, lang, n_makers):
        out.append(('made', (e['user'], e['reply']), e['spans'], (e['intent'], e['decision'], e['format'], None, e['tone']), False))
    for e in makers.negatives(rng, lang, n_negatives):
        out.append(('plain', (e['user'], None), [], (e['intent'], 'answer', None, None, None), False))
    return out


def build(tok, kept, rng, seq, scale, n_makers, n_negatives, stats):
    systems = {lang: tok.encode(text, add_special_tokens=False).ids for lang, text in DEFAULT.items()}
    examples = []

    def ordinary(example, lang, turns, category):
        history = []
        for user, reply in zip(turns[::2], turns[1::2]):
            ids, picks = tags(tok, user, [])
            r = tok.encode(reply, add_special_tokens=False).ids
            plan = labels.plan_labels(user, reply, history, lang, len(r), category)
            example.turn(ids, picks, tuple(int(x) for x in plan), r, True)
            history.append((user, reply))
        return history

    def final(example, lang, item, history):
        kind, turns, spans, names, learn = item
        if len(turns) > 2:  # recall sessions bring their own earlier turns
            history = history + ordinary(example, lang, turns[:-2], None)
        user, reply = turns[-2], turns[-1]
        cut = tags(tok, user, spans)
        if cut is None:
            stats['misaligned', kind] += 1
            return False
        r = None if reply is None else tok.encode(reply, add_special_tokens=False).ids
        if names is None or names == 'negative':
            plan = [int(x) for x in labels.plan_labels(user, reply, history, lang, len(r), None)]
            if names == 'negative':
                plan[1] = INDEX['decision']['answer']
        else:
            intent, decision, form, _, tone = names
            plan = named(intent, decision, form, None if r is None else PLAN_CLASSES['length'][labels.reply_length(len(r))], tone)
        example.turn(*cut, tuple(plan), r, learn)
        stats['family', kind] += 1
        return True

    for lang, pool in kept.items():
        rng.shuffle(pool)
        items = synthetic(rng, lang, scale, n_makers, n_negatives)
        rng.shuffle(items)
        for item in items:
            example = Example(lang, None if rng.random() < NO_SYSTEM else systems[lang])
            history = []
            if pool and rng.random() < ATTACH:
                source, category, turns = pool.pop()
                history = ordinary(example, lang, turns, category)
                stats['conversations', source, lang] += 1
                stats['attached', lang] += 1
            if final(example, lang, item, history) and len(example.ids) <= seq:
                examples.append(example)
        for source, category, turns in pool:
            example = Example(lang, None if rng.random() < NO_SYSTEM else systems[lang])
            ordinary(example, lang, turns, category)
            stats['conversations', source, lang] += 1
            if len(example.ids) <= seq:
                examples.append(example)
    rng.shuffle(examples)
    return examples


def write(out, examples, seq, stats):
    """Pack whole conversations into rows of seq tokens; returns the row count."""
    out.mkdir(parents=True, exist_ok=True)
    files = {name: (out / name).open('wb') for name in ('tokens.bin', 'mask.bin', 'plan.bin', 'pick.bin')}
    blank = (NONE,) * len(PLAN_HEADS)
    rows, row = 0, Example.__new__(Example)
    row.ids, row.mask, row.plan, row.pick = [], [], [], []

    def flush():
        nonlocal rows
        pad = seq - len(row.ids)
        files['tokens.bin'].write(np.asarray(row.ids + [PAD] * pad, '<u2').tobytes())
        files['mask.bin'].write(np.asarray(row.mask + [0] * pad, 'u1').tobytes())
        plan = np.asarray(row.plan + [blank] * pad, 'u1')
        pick = np.asarray(row.pick + [NONE] * pad, 'u1')
        files['plan.bin'].write(plan.tobytes())
        files['pick.bin'].write(pick.tobytes())
        for h, head in enumerate(PLAN_HEADS):
            for c, n in zip(*np.unique(plan[:, h], return_counts=True)):
                if c != NONE:
                    stats['class', head, PLAN_CLASSES[head][c]] += int(n)
        for c, n in zip(*np.unique(pick, return_counts=True)):
            if c != NONE:
                stats['class', 'pick', PICK_CLASSES[c]] += int(n)
        rows += 1
        row.ids, row.mask, row.plan, row.pick = [], [], [], []

    for e in examples:
        if len(row.ids) + len(e.ids) > seq:
            flush()
        row.ids += e.ids
        row.mask += e.mask
        row.plan += e.plan
        row.pick += e.pick
    if row.ids:
        flush()
    for f in files.values():
        f.close()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, default=Path('web/tokenizer.json'))
    p.add_argument('--cache', type=Path, help='download folder of the public sources (default OUT/downloads)')
    p.add_argument('--per-lang', type=int, default=20000, help='public conversations kept per language')
    p.add_argument('--seq', type=int, default=2048)
    p.add_argument('--synth-scale', type=float, default=1.0, help='multiplies the synthetic family sizes')
    p.add_argument('--makers', type=int, default=4000, help='maker requests per language from training.seventh.makers')
    p.add_argument('--negatives', type=int, default=3000, help='look-alike ordinary messages per language')
    p.add_argument('--seed', type=int, default=1842)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(a.tokenizer))
    heldout, test_sha = load_tests()
    stats, counts, rng = Counter(), Counter(), random.Random(a.seed)
    cache = a.cache or a.out / 'downloads'
    cache.mkdir(parents=True, exist_ok=True)
    kept = public(a.per_lang, HeldoutIndex(heldout), tok, a.seq, cache, counts)
    examples = build(tok, kept, rng, a.seq, a.synth_scale, a.makers, a.negatives, stats)
    rows = write(a.out, examples, a.seq, stats)
    nested = {}
    for key, n in sorted(stats.items(), key=lambda kv: str(kv[0])):
        node = nested
        for part in key[:-1]:
            node = node.setdefault(part, {})
        node[key[-1]] = n
    manifest = dict(rows=rows, seq=a.seq, examples=len(examples), seed=a.seed, rules=labels.RULE_VERSION, tests=test_sha,
                    sources={f'{name}/{what}': n for (name, what), n in sorted(counts.items())}, **nested)
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({k: manifest[k] for k in ('rows', 'seq', 'examples')}), flush=True)
    print(json.dumps(nested.get('class', {}), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
