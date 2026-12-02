"""Offline check of the 0.7 row builder: label and tag placement on a small in-memory set."""
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from training.seventh import data
from training.seventh.train import PLAN_HEADS

PUBLIC = dict(
    en=[('fixture', 'all', ('Why is the sky blue?', 'Air scatters blue light more than red light.')),
        ('fixture', 'all', ('How do I boil an egg?', '1. Boil water.\n2. Add the egg.\n3. Wait eight minutes.', 'Thanks!', 'You are welcome.'))] * 20,
    tr=[('fixture', 'all', ('Gökyüzü neden mavi?', 'Hava mavi ışığı kırmızıdan daha çok saçar.')),
        ('fixture', 'all', ('Çay nasıl demlenir?', '1. Suyu kaynat.\n2. Çayı ekle.\n3. On dakika bekle.'))] * 20)

tok = Tokenizer.from_file('web/tokenizer.json')
with tempfile.TemporaryDirectory() as folder:
    out, stats = Path(folder), Counter()
    kept = {lang: [(s, c, t + (f'Question {i}?', f'Answer number {i}.')) for i, (s, c, t) in enumerate(rows)] for lang, rows in PUBLIC.items()}
    examples = data.build(tok, kept, random.Random(3), 2048, .02, 80, 40, stats)
    rows = data.write(out, examples, 2048, stats)
    tokens = np.fromfile(out / 'tokens.bin', '<u2').reshape(rows, 2048)
    mask = np.fromfile(out / 'mask.bin', 'u1').reshape(rows, 2048)
    plan = np.fromfile(out / 'plan.bin', 'u1').reshape(rows, 2048, len(PLAN_HEADS))
    pick = np.fromfile(out / 'pick.bin', 'u1').reshape(rows, 2048)
    assert not stats.get(('misaligned', 'made')) and stats['family', 'made'] == 160, stats
    labelled = (plan != 255).any(-1)
    assert (tokens[labelled] == data.ASSISTANT).all(), 'a plan label sits off an ASSISTANT token'
    assert (plan[..., 1][tokens == data.ASSISTANT] != 255).all(), 'an ASSISTANT token has no decision'
    assert (pick[tokens < 16] == 255).all() and (mask[pick != 255] == 0).all()
    # Every tagged run decodes to words of its message, and tagged tokens only follow a maker decision.
    decision = data.INDEX['decision']
    for r in range(rows):
        starts = np.flatnonzero(tokens[r] == data.USER)
        for start in starts:
            end = start + 1 + int(np.argmax(tokens[r, start + 1:] == data.END))
            assert tokens[r, end + 1] == data.ASSISTANT and (pick[r, start + 1:end] != 255).all()
            made = plan[r, end + 1, 1] in (decision['chart'], decision['design'], decision['convert'], decision['timer'])
            assert made or not pick[r, start + 1:end].any(), tok.decode(tokens[r, start + 1:end].tolist())
            if plan[r, end + 1, 1] == decision['chart']:
                assert (pick[r, start + 1:end] == data.PICK['value']).any()
            if plan[r, end + 1, 1] == decision['design']:
                assert (pick[r, start + 1:end] == data.PICK['topic']).any()
    opened = sum(e.open for e in examples)
    assert opened == 80 + stats['family', 'plain'] - 80, opened
    from training.seventh import train
    (out / 'manifest.json').write_text(json.dumps(dict(rows=rows, seq=2048)))
    reader = getattr(train, 'Rows', None) or getattr(train, 'load', None)
    print(f'row builder ok: {len(examples)} conversations in {rows} rows, {int(labelled.sum())} labelled replies, '
          f'{int((pick == data.PICK["value"]).sum())} value tokens, {opened} open turns')
