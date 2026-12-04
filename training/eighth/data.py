"""Deterministic mixed datasets with bounded, optional Hugging Face streams."""
import hashlib
import itertools
import os
import random
import warnings
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from training.eighth import synth
from training.sixth.tokenizer import BOS, END, EN, TR

# (repository, configuration, split, language, kind)
SOURCES = (
    ('HuggingFaceFW/fineweb-edu', 'sample-10BT', 'train', 'en', 'prose'),
    ('HuggingFaceTB/smollm-corpus', 'cosmopedia-v2', 'train', 'en', 'prose'),
    ('wikimedia/wikipedia', '20231101.en', 'train', 'en', 'prose'),
    ('wikimedia/wikipedia', '20231101.tr', 'train', 'tr', 'prose'),
    ('HuggingFaceTB/finemath', 'finemath-4plus', 'train', 'en', 'prose'),
    ('HuggingFaceTB/smol-smoltalk', None, 'train', 'en', 'chat'),
    ('HuggingFaceTB/everyday-conversations-llama3.1-2k', None, 'train', 'en', 'chat'),
    ('SoAp9035/everyday-conversations-tur', None, 'train', 'tr', 'chat'),
    ('MarulAI/Marul-SFT-TR', None, 'train', 'tr', 'chat'),
    ('serhatkagans/turkish-chat-sft-v3', None, 'train', 'tr', 'chat'),
    ('cisimcik/turkish-chat-max-25k', None, 'train', 'tr', 'chat'),
    ('malhajar/OpenOrca-tr', None, 'train', 'tr', 'chat'),
    ('rajpurkar/squad', None, 'train', 'en', 'qa'),
    ('google/xquad', 'xquad.tr', 'validation', 'tr', 'qa'),
)


def _seed(stage, index, split, domain):
    if index < 0 or split not in ('train', 'val_sft', 'val_needle'):
        raise ValueError('invalid split or index')
    data = f'franok-v8:{stage}:{index}:{split}:{domain}'.encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), 'big')


def _pool(source):
    if os.environ.get('FRANOK_V8_OFFLINE') == '1':
        return ()
    return _online_pool(source)


@lru_cache(maxsize=32)
def _online_pool(source):
    """Read a bounded deterministic prefix; a failed source is cached as unavailable."""
    try:
        from datasets import load_dataset
        repo, config, split, _, _ = source
        stream = load_dataset(repo, config, split=split, streaming=True, token=False)
        return tuple(itertools.islice(stream, 128))
    except Exception as exc:
        warnings.warn(f'HF datasets unavailable ({source[0]}): {type(exc).__name__}; trying sixth-generation streamer', RuntimeWarning)
    try:
        from training.sixth.sources import CATALOG, Spec, pin, stream_rows
        repo, config, split, lang, kind = source
        candidates = [s for entry in CATALOG for s in (entry if isinstance(entry, tuple) else (entry,))
                      if s.repo == repo and s.lang == lang and (not config or config in s.pattern)]
        if not candidates:
            pattern = f'{config}/{split}*.parquet' if config else f'data/{split}*.parquet'
            candidates = [Spec('v8-source', repo, pattern, lang, 'chat' if kind in ('chat', 'qa') else 'web', 1., '')]
        spec, notes = pin(tuple(candidates))
        if spec is None:
            raise RuntimeError('; '.join(notes) or 'no source files')
        with TemporaryDirectory(prefix='franok-v8-stream-') as cache:
            rows = stream_rows(spec, Path(cache), prefetch=False)
            try:
                return tuple(row for _, row in itertools.islice(rows, 128))
            finally:
                rows.close()
    except Exception as exc:
        warnings.warn(f'HF source unavailable ({source[0]}): {type(exc).__name__}; using synthetic fallback', RuntimeWarning)
        return ()


def _real(tok, source, seed, seq):
    rows = _pool(source)
    if not rows:
        return None
    row = rows[seed % len(rows)]
    lang, kind = source[3:]
    if kind == 'prose':
        text = row.get('text') or row.get('content') or row.get('markdown')
        if isinstance(text, str) and text.strip():
            ids = [BOS, EN if lang == 'en' else TR, *synth.encode(tok, text)[:max(0, seq-3)], END]
            return ids, [True] * len(ids), [1.] * len(ids)
    elif kind == 'qa':
        context, question, answers = row.get('context'), row.get('question'), row.get('answers') or {}
        answers = answers.get('text', []) if isinstance(answers, dict) else []
        if context and question and answers:
            try:
                return synth.chat(tok, lang, [(context + '\n' + question, answers[0])], seq)
            except ValueError:
                return None
    else:
        raw = row.get('messages') or row.get('conversations') or []
        turns, pending = [], None
        for msg in raw if isinstance(raw, list) else []:
            if not isinstance(msg, dict):
                continue
            role = msg.get('role') or msg.get('from')
            content = msg.get('content') or msg.get('value')
            if role in ('user', 'human') and isinstance(content, str):
                pending = content
            elif role in ('assistant', 'gpt') and pending and isinstance(content, str):
                turns.append((pending, content)); pending = None
        if not turns:
            u, a = row.get('instruction') or row.get('question'), row.get('response') or row.get('output') or row.get('answer')
            if isinstance(u, str) and isinstance(a, str):
                turns = [(u, a)]
        if turns:
            try:
                return synth.chat(tok, lang, turns[:6], seq)
            except ValueError:
                return None
    return None


def example(tok, stage, index, seq, split='train', domain=None):
    if stage not in ('A', 'B', 'C') or seq < 64:
        raise ValueError('invalid stage or sequence length (minimum 64)')
    if stage == 'C' and domain not in ('general', 'reason', 'memory', 'turkish'):
        raise ValueError('stage C requires a valid domain')
    seed = _seed(stage, index, split, domain)
    rng = random.Random(seed)
    lang = 'tr' if (domain == 'turkish' and rng.random() < .9) or rng.random() < .45 else 'en'
    synth_split = 'train' if split == 'train' else 'val'
    # Validation remains synthetic and reproducible without mutable remote datasets.
    if split == 'val_needle':
        return synth.recall(tok, seed, lang, seq, split=synth_split)
    slot = (index + (20 if stage == 'C' and split != 'train' else 0)) % 100
    if stage == 'A':
        category = 'prose' if slot < 35 else 'recall' if slot < 70 else 'qa'
    elif stage == 'C':
        category = 'chat' if slot < 20 else {'general':'chat', 'reason':'reason', 'memory':'recall', 'turkish':'chat'}[domain]
    else:
        category = ('chat', 'qa', 'recall', 'reason', 'code')[index % 5]
    if category in ('prose', 'chat', 'qa') and split == 'train':
        eligible = [s for s in SOURCES if s[3] == lang and s[4] == category]
        if eligible:
            row = _real(tok, eligible[seed % len(eligible)], seed, seq)
            if row:
                if stage == 'A':
                    return row[0], [True] * len(row[0]), row[2]
                return row
    try:
        if category == 'recall':
            row = synth.recall(tok, seed, lang, seq, split=synth_split)
        elif category == 'qa':
            row = synth.reading(tok, seed, lang, split=synth_split)
        else:
            row = synth.reasoning(tok, seed, lang, 'code' if category == 'code' else None, split=synth_split)
    except ValueError:
        row = synth.reasoning(tok, seed, lang, 'clarify', split=synth_split)
    if len(row[0]) > seq:
        raise ValueError('sequence too short for example')
    if stage == 'A':
        ids, _, weights = row
        return ids, [True] * len(ids), weights
    return row
