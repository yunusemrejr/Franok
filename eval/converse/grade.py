#!/usr/bin/env python3
"""Grade replies to the held-out conversation turns."""
import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', text.lower().replace('ı', 'i'))
                   if not unicodedata.combining(c))


def words(text):
    result, current = [], []
    for char in normalize(text):
        if char.isalnum():
            current.append(char)
        elif current:
            result.append(''.join(current))
            current = []
    if current:
        result.append(''.join(current))
    return result


def matches(text, term):
    text, term = normalize(text), normalize(term)
    if not term:
        return False
    start = text.find(term)
    while start != -1:
        if start == 0 or not text[start - 1].isalnum():
            return True
        start = text.find(term, start + 1)
    return False


def check_reply(reply, previous, check):
    failed = []
    for group in check.get('any', []):
        if not any(matches(reply, alternative) for alternative in group):
            failed.append('any: ' + ', '.join(group))
    for term in check.get('none', []):
        if matches(reply, term):
            failed.append('none: ' + term)
    reply_words = words(reply)
    if 'min_words' in check and len(reply_words) < check['min_words']:
        failed.append('min_words')
    if 'max_words' in check and len(reply_words) > check['max_words']:
        failed.append('max_words')
    if check.get('differs_from_previous'):
        previous_words = words(previous)
        grams = list(zip(reply_words, reply_words[1:], reply_words[2:]))
        old_grams = set(zip(previous_words, previous_words[1:], previous_words[2:]))
        if (normalize(reply).strip() == normalize(previous).strip() or
                (grams and sum(g in old_grams for g in grams) / len(grams) >= 0.6)):
            failed.append('differs_from_previous')
    return failed


def load_conversations(path):
    checks = {}
    with open(path, encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            conversation = json.loads(line)
            for index, turn in enumerate(conversation['turns']):
                if turn['check'] is not None:
                    key = (conversation['id'], index)
                    if key in checks:
                        raise ValueError(f'duplicate graded turn: {key}')
                    checks[key] = (conversation, turn)
    return checks


def grade(path, checks):
    with open(path, encoding='utf-8') as stream:
        items = json.load(stream)['items']
    graded, seen = [], set()
    for item in items:
        key = (item['id'], item['turn'])
        if key in seen:
            raise ValueError(f'duplicate turn: {key}')
        if key not in checks:  # a context turn: replayed, never graded
            continue
        seen.add(key)
        conversation, turn = checks[key]
        if item['user'] != turn['user']:
            raise ValueError(f'user text does not match conversation: {key}')
        failed = check_reply(item['reply'], item['previous'], turn['check'])
        graded.append({**item, 'pass': not failed, 'failed_checks': failed})
    missing = checks.keys() - seen
    if missing:
        raise ValueError(f'missing {len(missing)} graded turns: {sorted(missing)[:5]}')
    return graded


def summarize(items, checks, field):
    totals, passed = Counter(), Counter()
    for item in items:
        category = checks[(item['id'], item['turn'])][0][field]
        totals[category] += 1
        passed[category] += item['pass']
    return {key: (passed[key], totals[key]) for key in sorted(totals)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--convs', required=True)
    parser.add_argument('--pred', required=True)
    parser.add_argument('--base')
    args = parser.parse_args()
    checks = load_conversations(args.convs)
    items = grade(args.pred, checks)
    base = grade(args.base, checks) if args.base else None
    print(f"PASS {sum(item['pass'] for item in items)}/{len(items)}")
    for field in ('category', 'lang'):
        print(field + ':')
        stats = summarize(items, checks, field)
        base_stats = summarize(base, checks, field) if base is not None else {}
        for name, (passed, total) in stats.items():
            suffix = ''
            if field == 'category' and base is not None:
                old_passed, old_total = base_stats[name]
                suffix = f' (base {old_passed}/{old_total})'
            print(f'  {name}: PASS {passed}/{total}{suffix}')
    if base is not None:
        old = {(item['id'], item['turn']): item['pass'] for item in base}
        gained = sorted({item['id'] for item in items if item['pass'] and not old[(item['id'], item['turn'])]})
        lost = sorted({item['id'] for item in items if not item['pass'] and old[(item['id'], item['turn'])]})
        print('gained ids: ' + (', '.join(gained) or '(none)'))
        print('lost ids: ' + (', '.join(lost) or '(none)'))
    output = Path(args.pred).with_suffix('.graded.json')
    with output.open('w', encoding='utf-8') as stream:
        json.dump({'items': items}, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
