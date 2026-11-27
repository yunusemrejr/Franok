"""Rebuild the bilingual QA suites; optionally merge the original saved-turn fixtures."""

import argparse
import json
from pathlib import Path

from tools.transfer import cases

ROOT = Path(__file__).resolve().parents[2]


def prepare(notes_archive):
    ids = json.loads((ROOT / 'tests/transfer_ids.json').read_text())
    items = {}
    for suite in ('xquad', 'belebele'):
        examples = list(cases(suite, ids[suite]))
        for lang in ('en', 'tr'):
            own = [r for r in examples if r['lang'] == lang]
            other = [r for r in examples if r['lang'] != lang]
            for label, rows in [('same', own), ('cross', other)]:
                assert [r['key'] for r in rows] == [r['key'] for r in own]
                assert len({r['passage'] for r in rows}) == len(rows)
                items[f'{suite}-{lang}-{label}'] = dict(
                    docs=[r['passage'] for r in rows],
                    queries=[[r['question'], j, lang] for j, r in enumerate(own)],
                )
    if notes_archive is not None:
        old = json.loads(notes_archive.read_text())
        for name in ('notes-same', 'notes-cross'):
            items[name] = old[name]
    return items


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--notes-archive', type=Path, help='Original sets.json with the 1,000-turn notes suites')
    args = parser.parse_args()
    sets = prepare(args.notes_archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sets, ensure_ascii=False), encoding='utf8')
    print({k: (len(v['docs']), len(v['queries'])) for k, v in sets.items()}, flush=True)
