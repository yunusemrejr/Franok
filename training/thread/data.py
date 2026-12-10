"""Conversation windows for the Thread layer, cut from open multi-turn datasets.

A window is the conversation up to one user message plus the reply that followed it:
  {"id", "src", "lang", "history": [{"role": "user"|"assistant", "text"}], "message", "reply", "rewrite"}
`rewrite` is a human-written standalone version of the message where the source has one (QReCC), else null.

Sources (licence): HuggingFaceTB/smol-smoltalk (Apache-2.0), HuggingFaceH4/ultrachat_200k (MIT),
QReCC from apple/ml-qrecc (CC BY-SA 3.0), CohereForAI/aya_dataset Turkish rows (Apache-2.0).

usage: python -m training.thread.data --out /content/thread/windows.jsonl [--per-source 12000] [--seed 7]
"""
import argparse
import io
import json
import random
import urllib.request
import zipfile
from pathlib import Path

ASSISTANT_CHARS = 700   # an earlier reply is cut here: the encoder reads at most ~80 tokens of it
USER_CHARS = 400
MESSAGE_CHARS = 400
REPLY_CHARS = 1200
QRECC_URL = 'https://github.com/apple/ml-qrecc/raw/main/dataset/qrecc_data.zip'


def clip(text, limit):
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(' ', 1)[0] + ' …'


def usable(text):
    return isinstance(text, str) and 2 <= len(text.strip()) and '```' not in text[:200]


def windows_from_messages(messages, src, key, rng, follow_share=0.85):
    """One window per conversation: a later user turn (a follow-up position) most of the time, else the first."""
    turns = [(m['role'], m['content']) for m in messages if m.get('role') in ('user', 'assistant') and usable(m.get('content'))]
    # strict alternation from a user turn, or the conversation is skipped
    if len(turns) < 2 or turns[0][0] != 'user' or any(turns[i][0] == turns[i - 1][0] for i in range(1, len(turns))):
        return None
    user_at = [i for i, (r, _) in enumerate(turns) if r == 'user' and i + 1 < len(turns)]
    later = [i for i in user_at if i > 0]
    if later and rng.random() < follow_share:
        k = rng.choice(later)
    else:
        k = user_at[0]
    history = [{'role': r, 'text': clip(t, ASSISTANT_CHARS if r == 'assistant' else USER_CHARS)} for r, t in turns[max(0, k - 6):k]]
    return {'id': f'{src}-{key}', 'src': src, 'lang': 'en', 'history': history, 'message': clip(turns[k][1], MESSAGE_CHARS),
            'reply': clip(turns[k + 1][1], REPLY_CHARS), 'rewrite': None}


def from_hf(name, split, src, count, rng, **kw):
    from datasets import load_dataset
    ds = load_dataset(name, split=split, **kw).shuffle(seed=rng.randrange(1 << 30))
    out = []
    for i, row in enumerate(ds):
        w = windows_from_messages(row['messages'], src, i, rng)
        if w:
            out.append(w)
        if len(out) >= count:
            break
    return out


def qrecc(count, rng):
    raw = urllib.request.urlopen(QRECC_URL, timeout=120).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    name = next(n for n in z.namelist() if n.endswith('qrecc_train.json'))
    rows = json.load(z.open(name))
    convs = {}
    for r in rows:
        convs.setdefault(r['Conversation_no'], []).append(r)
    out = []
    for no, turns in convs.items():
        turns.sort(key=lambda r: r['Turn_no'])
        k = rng.randrange(len(turns))
        t = turns[k]
        if not t.get('Answer') or not t.get('Rewrite'):
            continue
        history = []
        for prev in turns[max(0, k - 3):k]:
            history += [{'role': 'user', 'text': clip(prev['Question'], USER_CHARS)},
                        {'role': 'assistant', 'text': clip(prev['Answer'], ASSISTANT_CHARS)}]
        out.append({'id': f'qrecc-{no}-{t["Turn_no"]}', 'src': 'qrecc', 'lang': 'en', 'history': history,
                    'message': clip(t['Question'], MESSAGE_CHARS), 'reply': clip(t['Answer'], REPLY_CHARS),
                    'rewrite': clip(t['Rewrite'], MESSAGE_CHARS)})
    rng.shuffle(out)
    return out[:count]


def aya_turkish(count, rng):
    """Turkish first messages with their answers: windows with no history."""
    from datasets import load_dataset
    ds = load_dataset('CohereForAI/aya_dataset', split='train').filter(lambda r: r['language_code'] == 'tur')
    rows = [r for r in ds if usable(r['inputs']) and usable(r['targets'])]
    rng.shuffle(rows)
    return [{'id': f'aya-{i}', 'src': 'aya', 'lang': 'tr', 'history': [], 'message': clip(r['inputs'], MESSAGE_CHARS),
             'reply': clip(r['targets'], REPLY_CHARS), 'rewrite': None} for i, r in enumerate(rows[:count])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-source', type=int, default=12000)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    for label, make in (
        ('smoltalk', lambda: from_hf('HuggingFaceTB/smol-smoltalk', 'train', 'smoltalk', a.per_source, rng)),
        ('ultrachat', lambda: from_hf('HuggingFaceH4/ultrachat_200k', 'train_sft', 'ultrachat', a.per_source, rng)),
        ('qrecc', lambda: qrecc(a.per_source // 2, rng)),
        ('aya', lambda: aya_turkish(a.per_source // 4, rng)),
    ):
        try:
            got = make()
        except Exception as e:  # one missing source must not cost the others; the count line shows it
            print(f'{label}: FAILED {type(e).__name__}: {e}', flush=True)
            got = []
        print(f'{label}: {len(got)} windows', flush=True)
        rows += got
    rng.shuffle(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('WINDOWS', len(rows), a.out)


if __name__ == '__main__':
    main()
