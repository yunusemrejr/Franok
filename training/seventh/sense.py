"""Train the 0.7 Sense heads on the released 0.6 tied embedding."""

import argparse
from collections import Counter
from contextlib import nullcontext
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unicodedata
from urllib.request import Request, urlopen

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
VOCAB, WIDTH, MEANING, MAX_TOKENS = 16384, 512, 96, 160
SEED = 66033
MODES = ((0, 2), (1, 3), (0, 3), (1, 2), (0, 1), (2, 3))
PROBABILITIES = (0.20, 0.20, 0.19, 0.19, 0.16, 0.06)
SQUAD = {
    'en': (
        'https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json',
        '68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002',
    ),
    'tr': (
        'https://tulap.cmpe.bogazici.edu.tr/server/api/core/bitstreams/b261bb3c-6348-4b15-9ce4-7987419db1c9/content',
        '94670715bb17cc570fea34e8d730d4fdb0569100d7927e3edf78d1beb854f5d2',
    ),
}


def dataset_file(args, repo, name, revision):
    cached = try_to_load_from_cache(repo, name, revision=revision, repo_type='dataset')
    if isinstance(cached, str):
        return cached
    return hf_hub_download(repo, name, revision=revision, repo_type='dataset',
                           cache_dir=args.scratch / 'hub')


def read_squad(lang, local):
    url, checksum = SQUAD[lang]
    if local:
        data = local.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read(50_000_001)
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f'Unexpected upstream {lang} SQuAD checksum')
    articles = json.loads(gzip.decompress(data) if lang == 'tr' else data)['data']
    return {
        q['id']: (a['title'], p['context'], q['question'])
        for a in articles for p in a['paragraphs'] for q in p['qas']
        if not q['is_impossible'] and q['answers']
    }


def split_key(text):
    # Keep the original corpus deduplication and split keys, independent of tokenization.
    return unicodedata.normalize('NFKC', text).replace('İ', 'i').lower().strip()


def held_out(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little') % 40 == 0


def corpus(args):
    en, tr = read_squad('en', args.en), read_squad('tr', args.tr)
    for qid, (title, ep, eq) in en.items():
        if qid in tr:
            _, tp, tq = tr[qid]
            yield 'squad', held_out('squad:' + title.casefold()), eq, tq, ep, tp

    path = dataset_file(args, 'malhajar/OpenOrca-tr',
                        'data/train-00000-of-00018-78b414d81b28197c.parquet',
                        'e15f1876b52e85b229a3fedcd2091ce1e26ca787')
    cols = ['question', 'question-turkish', 'response', 'response-turkish']
    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=cols, use_threads=False):
        for record in batch.to_pylist():
            row = [record[k] for k in cols]
            if any(not s or not 8 <= len(s) <= 1100 for s in row):
                continue
            key = split_key(row[0])
            if key not in seen:
                seen.add(key)
                yield 'parallel', held_out('parallel:' + key), *row
            if len(seen) >= 45000:
                break
        if len(seen) >= 45000:
            break

    path = dataset_file(args, 'sentence-transformers/parallel-sentences',
                        'Tatoeba/Tatoeba-en-tr-train.tsv.gz', '767e169873643dc102321cbb83bf5798efdc7d0f')
    seen.clear()
    with gzip.open(path, 'rt', encoding='utf8') as parallel:
        for line in parallel:
            parts = line.rstrip().split('	')
            if len(parts) < 2:
                continue
            en, tr = parts[:2]
            if not all(8 <= len(x) <= 440 for x in (en, tr)):
                continue
            key = split_key(en)
            if key not in seen:
                seen.add(key)
                yield 'tatoeba', held_out('tatoeba:' + key), en, tr, en, tr
            if len(seen) >= 220000:
                break


# Use the browser implementation itself: Python and JS disagree on a few whitespace codepoints.
TOKENIZE = r'''
import fs from 'node:fs';
import readline from 'node:readline';
import { Tokenizer } from './web/tokenizer.mjs';
import { senseIds, normalizeSense } from './web/semantic.mjs';
const tokenizer = new Tokenizer(JSON.parse(fs.readFileSync(process.argv[1], 'utf8')));
for await (const line of readline.createInterface({input: process.stdin})) {
  const rows = JSON.parse(line).map(text => {
    const normalized = normalizeSense(text);
    return [senseIds(tokenizer, text), normalized.match(/[\p{L}\p{M}\p{N}]+/gu)?.length ?? 0];
  });
  process.stdout.write(JSON.stringify(rows) + String.fromCharCode(10));
}
'''


def tokenize(texts, tokenizer, table, words=None):
    with subprocess.Popen(['node', '--input-type=module', '-e', TOKENIZE, str(tokenizer.resolve())],
                          cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding='utf8') as proc:
        try:
            for offset in range(0, len(texts), 256):
                chunk = texts[offset:offset + 256]
                proc.stdin.write(json.dumps(chunk) + chr(10))
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError('Browser tokenizer exited before returning all rows')
                rows = json.loads(line)
                if len(rows) != len(chunk):
                    raise RuntimeError('Browser tokenizer returned the wrong row count')
                for j, (ids, count) in enumerate(rows, offset):
                    table[j, :len(ids)] = ids
                    if words is not None:
                        words[j] = min(count, 6)
            proc.stdin.close()
            if proc.wait(timeout=10) != 0:
                raise RuntimeError('Browser tokenizer failed')
        except BaseException:
            proc.kill()
            raise


def prepare(args):
    ids, texts, records = {}, [], []
    counts = Counter()

    def entry(text):
        # Match the JS cache key, including ECMAScript trim characters. The old
        # split hash above deliberately still uses the old Python normalization.
        key = unicodedata.normalize('NFKC', text).replace('İ', 'i').lower().strip(
            '\t\n\v\f\r           '
            '       　﻿')
        if key not in ids:
            ids[key] = len(texts)
            texts.append(text)
        return ids[key]

    for kind, val, *four in corpus(args):
        counts[f'{kind}-' + ('val' if val else 'train')] += 1
        records.append((val, *(entry(text) for text in four)))
    del ids
    table = np.lib.format.open_memmap(args.scratch / 'tokens.npy', mode='w+', dtype='<i2',
                                      shape=(len(texts), MAX_TOKENS))
    words = np.zeros(len(texts), np.uint8)
    print(f'Tokenizing {len(texts):,} distinct texts: {dict(counts)}', flush=True)
    tokenize(texts, args.tokenizer, table, words)
    table.flush()
    np.save(args.scratch / 'records.npy', np.asarray(records, dtype='<i4'))
    np.save(args.scratch / 'words.npy', words)
    return {'source_counts': dict(counts), 'distinct_texts': len(texts)}


class Sense(nn.Module):
    def __init__(self, embedding, meaning=MEANING):
        super().__init__()
        vocab, width = embedding.shape
        self.register_buffer('embedding', embedding.detach(), persistent=False)
        self.salience = nn.Parameter(torch.full((vocab,), 0.5413))
        self.project = nn.Linear(width, meaning, bias=False)
        self.lang = nn.Linear(width, 2)

    def _features(self, ids):
        valid = ids >= 16
        if ids.shape[1] > MAX_TOKENS:
            valid &= valid.cumsum(dim=1) <= MAX_TOKENS
        ids = ids.masked_fill(~valid, 0)
        if not ids.shape[1]:
            ids = F.pad(ids, (0, 1))
            valid = F.pad(valid, (0, 1))
        weights = F.softplus(self.salience[ids]) * valid
        weighted = F.embedding_bag(ids, self.embedding, mode='sum', per_sample_weights=weights, padding_idx=0)
        total = weights.sum(dim=1, keepdim=True)
        pooled = weighted / torch.where(total > 0, total, 1.0)
        count = valid.sum(dim=1, keepdim=True)
        mean = F.embedding_bag(ids, self.embedding, mode='sum', padding_idx=0) / count.clamp_min(1)
        z = self.project(pooled)
        return z * torch.rsqrt(z.square().sum(dim=1, keepdim=True) + 1e-6), self.lang(mean).masked_fill(count == 0, 0)

    def forward(self, ids):
        meaning, logits = self._features(ids)
        return meaning, logits.softmax(dim=-1)


def released_embedding(args):
    if args.embedding:
        path = args.embedding
    else:
        release = json.loads((ROOT / 'web/release.json').read_text())
        manifest = json.loads((ROOT / 'web/model-f32.json').read_text())
        if release['version'] != '0.6.0':
            def at_release(name):
                return json.loads(subprocess.check_output(['git', 'show', f'v0.6.0:web/{name}'], cwd=ROOT))
            release, manifest = at_release('release.json'), at_release('model-f32.json')
        source, tensor = release['formats']['f32'], manifest['tensors']['embed']
        size = VOCAB * WIDTH * 4
        if tensor['offset'] != 0 or tensor['bytes'] != size or manifest['embed'] != 'f32':
            raise ValueError('Released embedding layout does not match the expected first f32 tensor')
        request = Request(source['url'], headers={'Range': f'bytes=0-{size - 1}', 'Accept-Encoding': 'identity'})
        range_header = f"bytes 0-{size - 1}/{source['bytes']}"
        with tempfile.NamedTemporaryFile(dir=args.scratch, delete=False) as temp:
            path = Path(temp.name)
            try:
                with urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != range_header:
                        raise ValueError('Server did not return exactly the released embedding byte range')
                    shutil.copyfileobj(response, temp, length=1024 * 1024)
            except BaseException:
                path.unlink()
                raise
    try:
        if path.stat().st_size != VOCAB * WIDTH * 4:
            raise ValueError('Wrong f32 embedding byte length')
        weights = np.fromfile(path, dtype='<f4').reshape(VOCAB, WIDTH).astype(np.float32, copy=False)
        if not np.isfinite(weights).all():
            raise ValueError('Non-finite released embedding values')
        return torch.from_numpy(weights)
    finally:
        if not args.embedding:
            path.unlink()


def objective(a, b, same):
    score = a @ b.T / 0.07
    loss = (score.logsumexp(1) - score.masked_fill(~same, -1e4).logsumexp(1)).mean()
    return loss, same.gather(1, score.argmax(1, keepdim=True)).sum().item()


def benchmark(args, model):
    if args.cases:
        sets = json.loads(args.cases.read_text())
    else:
        from tools.transfer import cases
        split = json.loads((ROOT / 'tests/transfer_ids.json').read_text())
        sets = {}
        for suite in ('xquad', 'belebele'):
            examples = list(cases(suite, split[suite]))
            for lang in ('en', 'tr'):
                own = [r for r in examples if r['lang'] == lang]
                other = [r for r in examples if r['lang'] != lang]
                for label, rows in [('same', own), ('cross', other)]:
                    if [r['key'] for r in rows] != [r['key'] for r in own] or len({r['passage'] for r in rows}) != len(rows):
                        raise ValueError(f'Invalid paired benchmark: {suite}-{lang}-{label}')
                    sets[f'{suite}-{lang}-{label}'] = {
                        'docs': [r['passage'] for r in rows],
                        'queries': [[r['question'], j, lang] for j, r in enumerate(own)],
                    }
    texts = list(dict.fromkeys(text for s in sets.values() for text in [*s['docs'], *(q[0] for q in s['queries'])]))
    tokens = np.zeros((len(texts), MAX_TOKENS), np.int16)
    tokenize(texts, args.tokenizer, tokens)
    vectors = {}
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            pred, _ = model(torch.from_numpy(tokens[i:i + 128].astype(np.int64)))
            vectors.update(zip(texts[i:i + 128], pred.tolist()))
    receipt = subprocess.run(['node', str(ROOT / 'tests/sense.mjs'), '--benchmark'],
                             input=json.dumps({'sets': sets, 'vectors': vectors}),
                             encoding='utf8', stdout=subprocess.PIPE, check=True, timeout=180)
    return json.loads(receipt.stdout)


def train(args, embedding, sources):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    table = np.load(args.scratch / 'tokens.npy', mmap_mode='r')
    words = np.load(args.scratch / 'words.npy')
    rows = np.load(args.scratch / 'records.npy')
    train_rows, held = rows[rows[:, 0] == 0, 1:], rows[rows[:, 0] != 0, 1:]
    fixed = np.random.default_rng(66943)
    val = held[fixed.choice(len(held), min(1024, len(held)), replace=False)]
    model = Sense(embedding)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    lengths = np.count_nonzero(table, axis=1)

    def encode(indices):
        n = max(1, int(lengths[indices].max()))
        return model._features(torch.from_numpy(table[indices, :n].astype(np.int64)))

    def sample(rows, mode):
        a, b = mode
        left, right = rows[:, a], rows[:, b].copy()
        same = left == right
        right[same] = rows[same, 1 - a % 2]
        ids = np.concatenate((left, right))
        labels = np.concatenate((np.full(len(rows), a % 2), np.where(same, 1 - a % 2, b % 2)))
        meaning, lang = encode(ids)
        x, y = meaning.chunk(2)
        positives = torch.from_numpy(rows[:, None, 2] == rows[None, :, 2])
        return x, y, positives, F.cross_entropy(lang, torch.from_numpy(labels))

    @torch.no_grad()
    def validate():
        nll = hits = total = 0
        for mode in MODES[:5]:
            for i in range(0, len(val), 128):
                chunk = val[i:i + 128]
                a, b, positives, _ = sample(chunk, mode)
                loss, correct = objective(a, b, positives)
                nll += loss.item() * len(chunk)
                hits += correct
                total += len(chunk)
        return {'nll': nll / total, 'top1': hits, 'queries': total}

    @torch.no_grad()
    def language_scores():
        # A paragraph can recur across rows (or even across sources). Do not
        # count a text seen during training in held-out language accuracy.
        unseen = np.ones(len(table), dtype=bool)
        unseen[train_rows] = False
        result = {k: {'correct': 0, 'total': 0} for k in ('en', 'tr', 'overall', 'short_en', 'short_tr', 'short_overall')}
        for label, lang in enumerate(('en', 'tr')):
            ids = np.unique(held[:, label::2])
            ids = ids[unseen[ids]]
            for i in range(0, len(ids), 128):
                chunk = ids[i:i + 128]
                _, logits = encode(chunk)
                correct = logits.argmax(1).numpy() == label
                short = (words[chunk] >= 1) & (words[chunk] <= 5)
                for key, values in ((lang, correct), ('overall', correct),
                                    ('short_' + lang, correct[short]), ('short_overall', correct[short])):
                    result[key]['correct'] += int(values.sum())
                    result[key]['total'] += len(values)
        return result

    history, best, best_step, trained = [], None, None, None
    training_seconds = 0.0
    initial = None if args.timing else validate()
    if initial:
        print('initial', initial, flush=True)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        picks = train_rows[rng.integers(len(train_rows), size=args.batch)]
        mode = MODES[rng.choice(len(MODES), p=PROBABILITIES)]
        a, b, positives, lang_loss = sample(picks, mode)
        left, _ = objective(a, b, positives)
        right, _ = objective(b, a, positives)
        loss = (left + right) / 2 + lang_loss
        if not torch.isfinite(loss):
            raise ValueError(f'Non-finite training loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        opt.param_groups[0]['lr'] = 0.003 * (0.25 + 0.75 * (1 + np.cos(step / args.steps * np.pi)) / 2)
        if step == 20 or step == args.steps or (not args.timing and step % 300 == 0):
            training_seconds += time.monotonic() - start
            print(f'{step} steps: {training_seconds:.2f}s training, loss={loss.item():.4f}', flush=True)
            if not args.timing and (step % 300 == 0 or step == args.steps):
                score = validate()
                history.append(dict(step=step, **score))
                print(history[-1], flush=True)
                if best is None or score['nll'] < best:
                    best, best_step = score['nll'], step
                    trained = {k: v.detach().clone() for k, v in model.state_dict().items()}
            start = time.monotonic()
    if args.timing:
        return
    model.load_state_dict(trained)
    report = dict(**sources, seed=SEED, batch=args.batch, steps=args.steps, threads=args.threads,
                  training_seconds=training_seconds, best_step=best_step, initial=initial, history=history,
                  language=language_scores(), retrieval=benchmark(args, model))
    tensors = {'sense.' + k: v for k, v in trained.items()}
    save_atomic(args.out, tensors)
    args.out.with_suffix('.json').write_text(json.dumps(report, indent=2) + chr(10))
    print(json.dumps({k: report[k] for k in ('best_step', 'language', 'retrieval')}), flush=True)
    if args.into:
        score = report['retrieval']['total']
        if score['queries'] != 736 or score['hybrid_top1'] < 440:
            raise SystemExit('Sense candidate did not clear the 440/736 gate; checkpoint left unchanged.')
        merge_checkpoint(args.into, tensors)


def save_atomic(path, tensors, metadata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name, delete=False) as temp:
        pending = Path(temp.name)
    try:
        save_file(tensors, pending, metadata=metadata)
        if path.exists():
            shutil.copymode(path, pending)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def merge_checkpoint(run, trained):
    path = run / 'model.safetensors'
    with safe_open(path, framework='pt') as source:
        keys = set(source.keys())
        if 'plan.trunk.weight' not in keys or not trained.keys() <= keys:
            raise ValueError(f'{path} is not a converted 0.7 checkpoint')
        for k, value in trained.items():
            if tuple(source.get_slice(k).get_shape()) != tuple(value.shape):
                raise ValueError(f'Checkpoint shape mismatch for {k}')
        tensors = {k: source.get_tensor(k) for k in keys - trained.keys()}
        metadata = source.metadata()
    save_atomic(path, tensors | trained, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='Output .safetensors (report shares its stem)')
    parser.add_argument('--into', type=Path, help='Merge a passing head into a converted 0.7 checkpoint')
    parser.add_argument('--scratch', type=Path, help='Dedicated scratch directory; reuse prepared tokens for timing and training')
    parser.add_argument('--embedding', type=Path, help='Existing verified little-endian embedding range; otherwise download it')
    parser.add_argument('--tokenizer', default=ROOT / 'web/tokenizer.json', type=Path)
    parser.add_argument('--en', type=Path, help='Existing uncompressed EN SQuAD source')
    parser.add_argument('--tr', type=Path, help='Existing gzipped TR SQuAD source')
    parser.add_argument('--cases', type=Path, help='Existing eight-suite retrieval fixtures')
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--threads', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--timing', action='store_true', help='Time 20 steps, without validation or writing weights')
    args = parser.parse_args()
    if args.out.suffix != '.safetensors' or args.steps < 1 or args.batch < 2:
        parser.error('Expected a .safetensors output, positive steps and batch size of at least two')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.timing:
        args.steps = 20
    with nullcontext(str(args.scratch)) if args.scratch else tempfile.TemporaryDirectory(prefix='sense-', dir=ROOT) as scratch:
        args.scratch = Path(scratch)
        args.scratch.mkdir(parents=True, exist_ok=True)
        receipt = args.scratch / 'prepared.json'
        tokenizer_hash = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
        if receipt.exists():
            sources = json.loads(receipt.read_text())
            if sources['tokenizer_sha256'] != tokenizer_hash:
                parser.error('Scratch tokens use another tokenizer; choose a fresh --scratch directory')
        else:
            sources = prepare(args) | {'tokenizer_sha256': tokenizer_hash}
            receipt.write_text(json.dumps(sources) + chr(10))
        train(args, released_embedding(args), sources)


if __name__ == '__main__':
    main()
