"""Filter and pack bilingual supervised conversations."""

import argparse
import hashlib
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from contextlib import closing
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

from training.fifth.filter import EMOJI, SHORT_TURN, TEST_FILES, content, grams, load_tests, normal

from .prepare import DEFAULT, batches, chat_ids, clean, text_hash
from .sources import atomic_json, load_sources, messages, stream_rows
from .tokenizer import PAD

CLAIM = re.compile(
    r'\b(?:as an ai|yapay zek[aâ] olarak|(?:i am|i[’\']m|my name is)\s+(?:an?\s+(?:ai|[^.\n]{0,30}language model)|chatgpt|qwen|claude|gemini|copilot|llama|deepseek|mistral)|'
    r'(?:created|developed|made|trained) by (?:openai|anthropic|google|alibaba|meta|microsoft|deepseek|mistral)|'
    r'(?:openai|anthropic|google|alibaba|meta|microsoft)[^.!?\n]{0,80}tarafından (?:geliştir|eğit|yarat)|'
    r'(?:chatgpt|qwen|claude|gemini|copilot|llama|deepseek|mistral)[’\']?(?:im|ım|um|üm|yim|yım|yum|yüm))\b', re.I)
HEADER = re.compile(r'^ {0,3}#{1,6}(?:[ \t]|$)|^ {0,3}\S.*\n {0,3}(?:=+|-+)[ \t]*$', re.M)
TABLE = re.compile(r'^ {0,3}[^\n]*\|[^\n]*\n {0,3}\|?[ \t]*:?-+:?(?:[ \t]*\|[ \t]*:?-+:?)*[ \t]*\|?[ \t]*$', re.M)
FENCE = re.compile(r'^ {0,3}(?:`{3,}|~{3,})')
KEYCAP = re.compile(r'[0-9#*]️?⃣')
THINK = re.compile(r'</?(?:think|analysis)>', re.I)


def concise(reply, lang):
    if len(reply.split()) > (120 if lang == 'en' else 100) or EMOJI.search(reply) or KEYCAP.search(reply):
        return False
    prose, fence, lines = [], None, 0
    for line in reply.splitlines():
        if match := FENCE.match(line):
            marker, rest = match[0].strip(), line[match.end():]
            if fence is None and (marker[0] != '`' or '`' not in rest):
                fence, lines = marker, 0
                prose.append('')
                continue
            if fence and marker[0] == fence[0] and len(marker) >= len(fence) and not rest.strip():
                fence = None
                continue
        if fence is None:
            prose.append(line)
        else:
            lines += 1
            if lines > 12:
                return False
    text = '\n'.join(prose)
    return fence is None and not (HEADER.search(text) or TABLE.search(text))


class HeldoutIndex:
    def __init__(self, tests):
        self.exact = set()
        self.sizes = []
        self.by_word = defaultdict(list)
        self.first_gram = {}
        for index, (text, terms, ngrams) in enumerate(tests):
            self.exact.add(text)
            self.sizes.append(len(terms))
            for word in terms:
                self.by_word[word].append(index)
            for gram in ngrams:
                self.first_gram.setdefault(gram, index)

    def contaminated(self, user):
        terms = content(user)
        if len(terms) < SHORT_TURN:
            return 'test_exact' if normal(user) in self.exact else None
        # Preserve the fifth-round filter's first-matching-test precedence.
        absent = len(self.sizes)
        first_gram = min((self.first_gram.get(g, absent) for g in grams(user)), default=absent)
        overlap = Counter(i for word in terms for i in self.by_word.get(word, ()))
        if any(i < first_gram and common / (len(terms) + self.sizes[i] - common) >= 0.3
               for i, common in overlap.items()):
            return 'test_jaccard'
        return 'test_6gram' if first_gram < absent else None


def rejection(turns, lang, tests, trusted=False):
    if not clean(turns):
        return 'invalid'
    for reply in turns[1::2]:
        if THINK.search(reply) or (CLAIM.search(reply) and not (trusted and 'franok' in reply.casefold())):
            return 'identity_or_reasoning'
    return next((why for user in turns[::2] if (why := tests.contaminated(user))), None)


def legacy(archive):
    with tarfile.open(archive, 'r:gz') as tar:
        member = tar.getmember('data/conversations2.jsonl')
        if not member.isfile():
            raise ValueError('Expected the filtered dialogue archive member to be a file')
        with tar.extractfile(member) as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get('split') != 'train' or row.get('lang') not in DEFAULT:
                    continue
                parts = tuple(t[k] for t in row['turns'] for k in ('user', 'assistant'))
                yield row['lang'], 'v5', row.get('task') or row['source'], parts, row['source'] == 'identity'


def upstream(specs, cache):
    for spec in specs:
        if spec.kind != 'chat':
            continue
        with closing(stream_rows(spec, cache)) as rows:
            for _, row in rows:
                category = row.get('kategori') or row.get('task_type') or row.get('source') or row.get('category') or 'all'
                yield spec.lang, spec.name, str(category), messages(row, spec), False


def encode(tok, systems, lang, turns):
    pieces = [e.ids for e in tok.encode_batch_fast(list(turns), add_special_tokens=False)]
    return chat_ids(lang, pieces, systems[lang])


def pack(examples, width):
    ids, mask = [], bytearray()
    for tokens, loss in examples:
        if len(tokens) != len(loss) or len(tokens) > width:
            raise ValueError('Packed example exceeds its row or has an invalid mask')
        if len(ids) + len(tokens) > width:
            yield ids + [PAD] * (width - len(ids)), mask + bytes(width - len(mask))
            ids, mask = [], bytearray()
        ids.extend(tokens)
        mask.extend(loss)
    if ids:
        yield ids + [PAD] * (width - len(ids)), mask + bytes(width - len(mask))


def recall(lang, number):
    value = str(1000 + (number * 7919) % 9000)
    if lang == 'en':
        return (f'My locker number is {value}. Remember it for me.', 'I’ll remember it.', 'What was my locker number?', value)
    return (f'Dolabımın numarası {value}. Bunu hatırla.', 'Hatırlayacağım.', 'Dolabımın numarası kaçtı?', value)


def sessions(rows, tok, lang, system, counts):
    prefix, _ = chat_ids(lang, [], system)
    groups, size = [], len(prefix)
    index = 0

    def session(parts, number):
        ids, mask = list(prefix), bytearray(len(prefix))
        extra = recall(lang, number) if number % 5 == 0 else ()
        if extra:
            more = [x.ids for x in tok.encode_batch_fast(list(extra), add_special_tokens=False)]
            opening, end = chat_ids(lang, more[:2], None), chat_ids(lang, more[2:], None)
            ids.extend(opening[0][2:]); mask.extend(opening[1][2:])
            counts['recall'] += 1
        for seq, loss in parts:
            ids.extend(seq); mask.extend(loss)
        if extra:
            ids.extend(end[0][2:]); mask.extend(end[1][2:])
        counts['sessions'] += 1
        counts['conversations'] += len(parts)
        return ids, mask

    for ids, loss in rows:
        ids, loss = ids[len(prefix):], loss[len(prefix):]
        if len(ids) > 1320:
            counts['overlong'] += 1
            continue
        if len(groups) == 20 or size + len(ids) > 8000:
            yield session(groups, index)
            index += 1
            groups, size = [], len(prefix)
        groups.append((ids, loss)); size += len(ids)
    if len(groups) >= 6:
        yield session(groups, index)
    else:
        counts['unjoined'] += len(groups)


def write_rows(out, stem, rows, width, packed=True):
    tokens_path, mask_path = (out / f'{stem}-{suffix}.bin' for suffix in ('tokens', 'mask'))
    a, b = tokens_path.with_suffix('.part'), mask_path.with_suffix('.part')
    n = targets = used = 0
    with a.open('wb') as tokens, b.open('wb') as masks:
        examples = pack(rows, width) if packed else (row for example in rows for row in pack((example,), width))
        for ids, mask in examples:
            tokens.write(np.asarray(ids, dtype='<u2').tobytes()); masks.write(mask)
            n += 1; targets += mask.count(1); used += width - ids.count(PAD)
    if not n:
        raise ValueError(f'No usable {stem} rows')
    a.replace(tokens_path); b.replace(mask_path)
    return dict(rows=n, width=width, tokens=used, loss_tokens=targets, tokens_path=tokens_path.name, mask_path=mask_path.name)


def run(out, archive):
    tok = Tokenizer.from_file(str(out / 'tokenizer.json'))
    systems = {lang: tok.encode(text).ids for lang, text in DEFAULT.items()}
    missing = [file for file in TEST_FILES if not Path(file).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing contamination test files: {missing}')
    heldout, test_sha = load_tests()
    tests = HeldoutIndex(heldout)
    specs = load_sources(out / 'sources.json')
    seen, available, details = set(), Counter(), defaultdict(Counter)
    with TemporaryDirectory(prefix='sft-', dir=out) as directory:
        spool = {lang: Path(directory) / f'{lang}.jsonl' for lang in DEFAULT}
        with spool['en'].open('w') as en, spool['tr'].open('w') as tr:
            files = dict(en=en, tr=tr)
            records = chain(legacy(archive), upstream(specs, out / 'downloads'))
            for group in batches(records, 128):
                accepted, parts = [], []
                for lang, source, cat, turns, trusted in group:
                    count = details[source, lang, cat]
                    count['input'] += 1
                    if not turns or len(turns) % 2:
                        count['invalid'] += 1
                        continue
                    if not all(concise(reply, lang) for reply in turns[1::2]):
                        count['reply_rules'] += 1
                        continue
                    count['passes_reply_rules'] += 1
                    reason = rejection(turns, lang, tests, trusted)
                    if reason:
                        count[reason] += 1
                        continue
                    count['passes_contamination'] += 1
                    key = text_hash(turns)
                    if key in seen:
                        count['duplicate'] += 1
                        continue
                    seen.add(key)
                    accepted.append((lang, source, cat, len(turns)))
                    parts.extend(turns)
                encoded = iter(x.ids for x in tok.encode_batch_fast(parts, add_special_tokens=False))
                for lang, source, cat, n in accepted:
                    ids, loss = chat_ids(lang, [next(encoded) for _ in range(n)], systems[lang])
                    count = details[source, lang, cat]
                    if len(ids) > 2048:
                        count['overlong_tokens'] += 1
                        continue
                    key = 'legacy' if source == 'v5' else 'public'
                    count['eligible'] += 1
                    available[lang, key] += 1
                    files[lang].write(json.dumps([source, cat, key, ids, list(loss)], separators=(',', ':')) + '\n')

        totals = {lang: sum(available[lang, key] for key in ('legacy', 'public')) for lang in DEFAULT}
        target = min(totals.values())

        def balanced(lang, count_selected=False):
            rng = random.Random(6006)
            remaining = {key: available[lang, key] for key in ('legacy', 'public')}
            keep = {'legacy': min(target, remaining['legacy'])}
            keep['public'] = target - keep['legacy']
            with spool[lang].open() as file:
                for line in file:
                    source, cat, key, ids, mask = json.loads(line)
                    take = rng.randrange(remaining[key]) < keep[key]
                    remaining[key] -= 1
                    if take:
                        keep[key] -= 1
                        if count_selected:
                            details[source, lang, cat]['selected'] += 1
                        yield ids, bytearray(mask)

        short = write_rows(out, 'sft', (r for pair in zip(balanced('en', True), balanced('tr', True), strict=True) for r in pair), 2048)
        long_counts = {lang: Counter() for lang in DEFAULT}
        long = write_rows(out, 'sft-long', chain.from_iterable(sessions(balanced(lang), tok, lang, systems[lang], long_counts[lang]) for lang in DEFAULT), 8192, packed=False)
    by_source = defaultdict(lambda: defaultdict(Counter))
    for (source, lang, _), counts in details.items():
        by_source[source][lang].update(counts)
    report = dict(short=short, long=long, long_by_language=long_counts, available_by_language=totals,
                  selected_per_language=target, by_source_language=by_source,
                  by_source_category={'/'.join(key): value for key, value in details.items()},
                  test_sha256=test_sha, tokenizer_sha256=hashlib.sha256((out / 'tokenizer.json').read_bytes()).hexdigest())
    atomic_json(out / 'sft-manifest.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'by_source_category'}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.archive)


if __name__ == '__main__':
    main()
