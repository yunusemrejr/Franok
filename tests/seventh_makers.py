"""Check the seeded maker dialogues against the Franok 0.7 data and app contracts.

nice -n 10 .venv/bin/python -m tests.seventh_makers

training/seventh/makers.py produces the chart, design, convert and timer messages and their Pick spans; web/make.mjs
draws them from those tags. This test generates both languages with seed 7 and checks the dict shape, every span,
the decision mix, determinism, duplicates, and that web/convert.mjs parses the conversion and timer wording
(one node subprocess, sample of 300 each) and rejects every negative.
"""

import json
import random
import re
import subprocess
import sys
from pathlib import Path

from training.seventh import makers

ROOT = Path(__file__).resolve().parents[1]
COUNT = 4000
NEGATIVE_COUNT = 2000
SEED = 7
SAMPLE = 300
TONES = ('warm', 'cool', 'earth', 'night', 'vivid', 'soft')
DECISIONS = ('chart', 'design', 'convert', 'timer')
SHAPES = {
    'chart': ('transform', 'value'),
    'design': ('write', 'value'),
    'convert': ('math', 'value'),
    'timer': ('other', 'value'),
}
KEYS = {'user', 'reply', 'spans', 'intent', 'decision', 'format', 'tone'}
OBJECT_EDGE = '.,;:!?)]}«»"\''


def parse_number(raw, lang):
    """The number grammar of web/convert.mjs parseNumber, for the value spans."""
    s = re.sub(r'[\s  ]', '', str(raw)).replace('−', '-').replace('–', '-')
    if not re.fullmatch(r'-?\d[\d.,]*', s):
        return None
    negative = s.startswith('-')
    if negative:
        s = s[1:]
    thousand = '.' if lang == 'tr' else ','
    if '.' in s and ',' in s:
        decimal = '.' if s.rfind('.') > s.rfind(',') else ','
        other = ',' if decimal == '.' else '.'
        out = s.replace(other, '').replace(decimal, '.')
    elif '.' in s or ',' in s:
        sep = '.' if '.' in s else ','
        parts = s.split(sep)
        groups = all(len(part) == 3 for part in parts[1:])
        if len(parts) > 2:
            if not groups:
                return None
            out = ''.join(parts)
        elif sep == thousand and groups:
            out = ''.join(parts)
        else:
            out = '.'.join(parts)
    else:
        out = s
    value = float(out)
    return -value if negative else value


def fail(where, message):
    raise AssertionError(f'{where}: {message}')


def check_item(item, lang, count):
    if not isinstance(item, dict):
        fail(lang, f'example {count} is {type(item).__name__}, not dict')
    missing = KEYS - set(item)
    if missing:
        fail(lang, f'example {count} misses {sorted(missing)}')
    user = item['user']
    if not isinstance(user, str) or not user:
        fail(lang, f'example {count} user is not a non-empty string')
    if not isinstance(item['reply'], str) or not item['reply'].strip():
        fail(lang, f'example {count} reply is not a non-empty string: {item["reply"]!r}')
    if not isinstance(item['intent'], str) or not item['intent']:
        fail(lang, f'example {count} intent is not a string')
    if not isinstance(item['format'], str) or not item['format']:
        fail(lang, f'example {count} format is not a string')
    if item['tone'] is not None and item['tone'] not in TONES:
        fail(lang, f'example {count} tone {item["tone"]!r} is not a tone')
    if item['decision'] not in DECISIONS:
        fail(lang, f'example {count} decision {item["decision"]!r} is not a maker')
    intent, reply_format = SHAPES[item['decision']]
    if item['intent'] != intent:
        fail(lang, f'example {count} {item["decision"]} intent is {item["intent"]!r}, expected {intent!r}')
    if item['format'] != reply_format:
        fail(lang, f'example {count} {item["decision"]} format is {item["format"]!r}, expected {reply_format!r}')
    if (item['tone'] is not None) != (item['decision'] == 'design'):
        fail(lang, f'example {count} {item["decision"]} tone is {item["tone"]!r}')
    spans = item['spans']
    if not isinstance(spans, (list, tuple)):
        fail(lang, f'example {count} spans is {type(spans).__name__}, not a list')
    previous_end = 0
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 3:
            fail(lang, f'example {count} span {span!r} is not (start, end, kind)')
        start, end, kind = span
        if not (isinstance(start, int) and isinstance(end, int)) or isinstance(start, bool) or isinstance(end, bool):
            fail(lang, f'example {count} span {span!r} has non-integer offsets')
        if not 0 <= start < end <= len(user):
            fail(lang, f'example {count} span {span!r} is outside {len(user)} characters: {user!r}')
        if start < previous_end:
            fail(lang, f'example {count} span {span!r} overlaps the previous one: {spans!r}')
        previous_end = end
        piece = user[start:end]
        if kind not in ('label', 'value', 'topic'):
            fail(lang, f'example {count} span kind {kind!r} is not a Pick class')
        if not piece or piece != piece.strip():
            fail(lang, f'example {count} span {span!r} is empty or has spaces at its edge: {piece!r}')
        if piece[0] in OBJECT_EDGE or piece[-1] in OBJECT_EDGE:
            fail(lang, f'example {count} span {span!r} carries punctuation at its edge: {piece!r}')
        if kind == 'value' and parse_number(piece, lang) is None:
            fail(lang, f'example {count} value span {piece!r} does not parse as a number')
    expected_reply = makers.reply_text(item, lang)
    if item['reply'] != expected_reply:
        fail(lang, f'example {count} reply differs from reply_text: {item["reply"]!r} != {expected_reply!r}')


def check_negatives(items, lang):
    for count, item in enumerate(items):
        if not isinstance(item, dict) or KEYS - set(item):
            fail(lang, f'negative {count} is not a maker dict')
        if item['reply'] is not None:
            fail(lang, f'negative {count} has a reply: {item["reply"]!r}')
        if item['spans'] not in ([], ()):
            fail(lang, f'negative {count} has spans: {item["spans"]!r}')
        if item['decision'] != 'answer' or item['format'] is not None:
            fail(lang, f'negative {count} is {item["decision"]!r}/{item["format"]!r}, expected answer/None')
        if item['intent'] not in ('fact', 'explain', 'howto', 'chat', 'advice', 'math'):
            fail(lang, f'negative {count} intent {item["intent"]!r} is not an answer intent')
        if item['tone'] is not None and item['tone'] not in TONES:
            fail(lang, f'negative {count} tone {item["tone"]!r} is not a tone')
        if not isinstance(item['user'], str) or not item['user'].strip():
            fail(lang, f'negative {count} user is not a non-empty string')


def sample(items, n):
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def node_checks(items):
    """One node call: parse() accepts every sampled conversion, parseDuration() every timer, parse() no negative."""
    code = """
import { pathToFileURL } from 'node:url';
const cv = await import(pathToFileURL(`${process.cwd()}/web/convert.mjs`).href);
let raw = '';
for await (const chunk of process.stdin) raw += chunk;
const data = JSON.parse(raw);
const bad = (rows, fn) => rows.flatMap(([text, lang], index) => (fn(text, lang) ? [] : [index]));
const result = {
  convert: bad(data.convert, (text, lang) => cv.parse(text, lang)),
  timer: bad(data.timer, (text, lang) => cv.parseDuration(text, lang)),
  negatives: bad(data.negatives, (text, lang) => !cv.parse(text, lang)),
};
process.stdout.write(JSON.stringify(result));
"""
    run = subprocess.run(
        ['nice', '-n', '10', 'node', '--input-type=module', '-e', code],
        cwd=ROOT, input=json.dumps(items), capture_output=True, text=True, timeout=180, check=False)
    if run.returncode:
        fail('node', f'web/convert.mjs check failed ({run.returncode}): {run.stderr.strip()[:2000]}')
    try:
        return json.loads(run.stdout)
    except json.JSONDecodeError as exc:
        fail('node', f'web/convert.mjs check printed no JSON: {run.stdout[:500]!r} ({exc})')


def main():
    examples = {}
    negatives = {}
    duplicate_rates = []
    for lang in ('en', 'tr'):
        first = makers.examples(random.Random(SEED), lang, COUNT)
        again = makers.examples(random.Random(SEED), lang, COUNT)
        if first != again:
            fail(lang, 'examples differ between two Random(7) runs')
        if len(first) != COUNT:
            fail(lang, f'examples returned {len(first)} rows, expected {COUNT}')
        for count, item in enumerate(first):
            check_item(item, lang, count)
        counts = {name: sum(item['decision'] == name for item in first) for name in DECISIONS}
        for name, value in counts.items():
            if not 0.20 <= value / COUNT <= 0.30:
                fail(lang, f'{name} is {value}/{COUNT} = {value / COUNT:.1%}, outside 20-30%')
        duplicate_sample = makers.examples(random.Random(SEED), lang, 5000)
        unique = len({item['user'] for item in duplicate_sample})
        duplicate_rates.append((len(duplicate_sample) - unique) / len(duplicate_sample))
        if unique < 0.98 * len(duplicate_sample):
            fail(lang, f'{(len(duplicate_sample) - unique) / len(duplicate_sample):.2%} duplicates among 5000 examples')
        examples[lang] = (first, counts)

        start = makers.negatives(random.Random(SEED), lang, NEGATIVE_COUNT)
        repeat = makers.negatives(random.Random(SEED), lang, NEGATIVE_COUNT)
        if start != repeat:
            fail(lang, 'negatives differ between two Random(7) runs')
        if len(start) != NEGATIVE_COUNT:
            fail(lang, f'negatives returned {len(start)} rows, expected {NEGATIVE_COUNT}')
        check_negatives(start, lang)
        negatives[lang] = start

    convert = []
    timer = []
    for lang in ('en', 'tr'):
        rows = examples[lang][0]
        convert += [(item['user'], lang) for item in sample([r for r in rows if r['decision'] == 'convert'], SAMPLE)]
        timer += [(item['user'], lang) for item in sample([r for r in rows if r['decision'] == 'timer'], SAMPLE)]
    if not convert or not timer:
        fail('node', 'no conversion or timer examples were generated')
    negative_rows = [(item['user'], lang) for lang in ('en', 'tr') for item in negatives[lang]]
    result = node_checks({'convert': convert, 'timer': timer, 'negatives': negative_rows})
    for name, rows in (('convert', convert), ('timer', timer)):
        if result[name]:
            index = result[name][0]
            fail(name, f'{len(result[name])}/{len(rows)} not accepted by web/convert.mjs, first: {rows[index]!r}')
    if result['negatives']:
        index = result['negatives'][0]
        fail('negatives', f'{len(result["negatives"])}/{len(negative_rows)} are read as conversions, first: {negative_rows[index]!r}')

    mixes = '; '.join(f'{lang} ' + '/'.join(f'{name} {value}' for name, value in examples[lang][1].items())
                      for lang in ('en', 'tr'))
    duplicates = max(duplicate_rates)
    print(f'ok: {COUNT} examples + {NEGATIVE_COUNT} negatives per language, seed {SEED}; '
          f'{mixes}; duplicates {duplicates:.2%}; {len(convert)} conversions and {len(timer)} timers parsed, '
          f'{len(negative_rows)} negatives rejected by web/convert.mjs')


if __name__ == '__main__':
    try:
        main()
    except AssertionError as exc:
        sys.exit(f'FAIL {exc}')
