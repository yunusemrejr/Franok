"""Build tokenizer samples and stream append-only pretraining files."""

import argparse
import fcntl
import hashlib
import json
import math
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from threading import Event, Lock

import numpy as np
from tokenizers import Tokenizer

from .sources import atomic_json, document, load_sources, stream_rows
from .tokenizer import ASSISTANT, BOS, END, LANG_ID, SYSTEM, USER, train_pair

DEFAULT = {
    "en": "You are Franok. Reply in English. Answer the latest message directly and use earlier turns when relevant.",
    "tr": "Sen Franok'sun. Türkçe yanıt ver. Son mesaja doğrudan cevap ver ve gerektiğinde önceki konuşmayı kullan.",
}
BATCH = 256
# Stratified by bytes, independently of the eventual training mixture.
SAMPLE = {
    "fineweb-edu": 155, "cosmopedia": 60, "finemath": 35, "fineweb-tr": 275,
    "wiki-en": 100, "wiki-tr": 115, "python-code": 90, "stories-en": 25,
    "stories-tr": 25, "smol-smoltalk": 25, "everyday-en": 2, "everyday-tr": 2,
    "marul": 25, "turkish-chat-v3": 8, "turkish-chat-max": 8, "openorca-tr": 50,
}


def batches(rows, size=BATCH):
    rows = iter(rows)
    while group := list(islice(rows, size)):
        yield group


def text_hash(doc):
    h = hashlib.blake2b(digest_size=16)
    if isinstance(doc, str):
        h.update(doc.encode("utf-8"))
    else:
        for text in doc:
            raw = text.encode("utf-8")
            h.update(len(raw).to_bytes(4, "little"))
            h.update(raw)
    return h.digest()


def clean(doc):
    if isinstance(doc, str):
        return 24 <= len(doc) <= 128_000
    return bool(doc) and len(doc) <= 80 and all(0 < len(x) <= 32_000 for x in doc) and sum(map(len, doc)) <= 128_000


def chat_ids(lang, turns, system):
    ids = [BOS, LANG_ID[lang]]
    if system is not None:
        ids.extend([SYSTEM, *system, END])
    mask = bytearray(len(ids))
    for user, reply in zip(turns[::2], turns[1::2], strict=True):
        ids.extend([USER, *user, END, ASSISTANT, *reply, END])
        mask.extend(bytes(len(user) + 3))
        mask.extend(b"\x01" * (len(reply) + 1))
    return ids, mask


def encode_documents(tok, docs, lang, system=()):
    texts = []
    for doc in docs:
        texts.extend((doc,) if isinstance(doc, str) else doc)
    encoded = iter(tok.encode_batch_fast(texts, add_special_tokens=False))
    for doc in docs:
        if isinstance(doc, str):
            yield [BOS, LANG_ID[lang], *next(encoded).ids, END], len(doc.encode("utf-8"))
        else:
            parts = [next(encoded).ids for _ in doc]
            yield chat_ids(lang, parts, system)[0], sum(len(t.encode("utf-8")) for t in doc) + len(DEFAULT[lang].encode("utf-8"))


def sample_source(spec, root, cache, budget):
    train = root / f"train-{spec.name}.jsonl"
    held = root / f"hold-{spec.name}.jsonl"
    receipt = root / f"sample-{spec.name}.json"
    key = [spec.revision, budget]
    if receipt.is_file() and train.is_file() and held.is_file():
        prior = json.loads(receipt.read_text())
        if prior["key"] == key:
            return held, prior["bytes"]
    a, b = train.with_suffix(".part"), held.with_suffix(".part")
    written = checks = 0
    seen = set()
    with a.open("w", encoding="utf-8") as training, b.open("w", encoding="utf-8") as holdout:
        for _, row in stream_rows(spec, cache, prefetch=False):
            doc = document(row, spec)
            if not clean(doc):
                continue
            digest = text_hash(doc)
            if digest in seen:
                continue
            seen.add(digest)
            texts = [doc] if isinstance(doc, str) else list(doc)
            size = sum(len(t.encode("utf-8")) for t in texts)
            if int.from_bytes(digest[:8], "little") % 10_000 < 100:
                handle = holdout if checks < 384_000 else None
                checks += size
            else:
                handle = training if written < budget else None
                if handle is not None:
                    written += size
            if handle is not None:
                handle.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in texts)
            if written >= budget and checks >= min(384_000, max(1_000, budget // 100)):
                break
    a.replace(train)
    b.replace(held)
    atomic_json(receipt, dict(key=key, bytes=written))
    print(f"Tokenizer sample {spec.name}: {written:,} UTF-8 training bytes", flush=True)
    return held, written


def collect_samples(specs, root, cache, sample_bytes, workers):
    root.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(sample_source, s, root, cache, max(1, sample_bytes * SAMPLE[s.name] // sum(SAMPLE[x.name] for x in specs))) for s in specs]
        held = {kind: [] for kind in ("en", "tr", "code", "chat")}
        size = 0
        for s, job in zip(specs, jobs, strict=True):
            path, written = job.result()
            held[s.kind if s.kind in ("code", "chat") else s.lang].append(path)
            size += written
    print(f"Tokenizer sample: {size:,}/{sample_bytes:,} UTF-8 training bytes", flush=True)
    for kind, paths in held.items():
        with (root / f"held-{kind}.jsonl").open("wb") as out:
            for path in paths:
                with path.open("rb") as source:
                    while block := source.read(1 << 20):
                        out.write(block)


def write_source(spec, tok, root, cache, goal, sha, publish, stop):
    target = math.ceil(1.2 * spec.share * goal)
    val_min = 2_000_000 if target >= 200_000_000 else 0
    threshold = max(100, math.ceil(val_min * 10_000 / target * 1.1))
    system = tok.encode(DEFAULT[spec.lang], add_special_tokens=False).ids
    paths = [root / f"{key}-{spec.name}.bin" for key in ("train", "val")]
    state_path = root / f"state-{spec.name}.json"
    digest_path = root / f"seen-{spec.name}.bin"
    key = [sha, spec.revision, target]
    state = dict(key=key, tokens=[0, 0], docs=[0, 0], val_bytes=0, hashes=0, cursor=[0, 0], done=False)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["key"] != key:
            raise ValueError(f"Existing {spec.name} progress does not match the tokenizer or target; use a new output directory")
    publish(spec, state)
    if state["done"]:
        return
    start_file, start_row = state["cursor"]
    seen = set()
    with digest_path.open("a+b") as digests, paths[0].open("a+b") as train, paths[1].open("a+b") as val:
        def recover(file, length):
            if file.tell() < length:
                raise ValueError(f"Missing published data in {file.name}")
            file.truncate(length)
            file.seek(0)
        recover(digests, state["hashes"] * 16)
        for block in iter(lambda: digests.read(1 << 20), b""):
            seen.update(block[i:i + 16] for i in range(0, len(block), 16))
        streams = [train, val]
        for f, n in zip(streams, state["tokens"], strict=True):
            recover(f, n * 2)
        pending = [array("H"), array("H")]
        pending_hashes = bytearray()
        next_publish = 1_000_000

        def commit(done=False):
            for split, ids in enumerate(pending):
                streams[split].write(np.asarray(ids, dtype="<u2").tobytes())
                streams[split].flush()
                state["tokens"][split] += len(ids)
                del ids[:]
            digests.write(pending_hashes)
            digests.flush()
            state["hashes"] += len(pending_hashes) // 16
            pending_hashes.clear()
            state["done"] = done
            atomic_json(state_path, state)
            publish(spec, state)

        def selected(rows):
            index, offset = start_file, 0
            for file, row in rows:
                if file != index:
                    index, offset = file, 0
                offset += 1
                if file == start_file and offset <= start_row:
                    continue
                yield (file, offset), document(row, spec)

        with closing(stream_rows(spec, cache, start_file=start_file)) as rows:
            for group in batches(selected(rows)):
                state["cursor"] = group[-1][0]
                docs, splits = [], []
                for _, doc in group:
                    if not clean(doc):
                        continue
                    digest = text_hash(doc)
                    if digest in seen:
                        continue
                    seen.add(digest)
                    pending_hashes.extend(digest)
                    split = int(int.from_bytes(digest[:8], "little") % 10_000 < threshold)
                    if split or state["tokens"][0] + len(pending[0]) < target:
                        docs.append(doc)
                        splits.append(split)
                for split, (ids, size) in zip(splits, encode_documents(tok, docs, spec.lang, system), strict=True):
                    if split == 0 and state["tokens"][0] + len(pending[0]) >= target:
                        continue
                    pending[split].extend(ids)
                    state["docs"][split] += 1
                    if split:
                        state["val_bytes"] += size
                limit = state["tokens"][0] + len(pending[0]) >= target and state["tokens"][1] + len(pending[1]) >= val_min
                if sum(map(len, pending)) >= next_publish or limit or stop.is_set():
                    commit(limit)
                    next_publish = 16_000_000
                if limit or stop.is_set():
                    break
            else:
                commit(True)
    if state["done"]:
        print(f"Finished {spec.name}: {state['tokens']} train/val tokens (train cap {target:,}, minimum val {val_min:,})", flush=True)



def pretrain(specs, tok, root, cache, goal, workers, unavailable):
    sha = hashlib.sha256((root / "tokenizer.json").read_bytes()).hexdigest()
    lock, stop, states = Lock(), Event(), {}

    def publish(spec, state):
        with lock:
            states[spec.name] = json.loads(json.dumps(state))
            train, val = [], []
            for s in specs:
                if s.name not in states:
                    continue
                row = states[s.name]
                a, b = row["tokens"]
                if a:
                    train.append(dict(name=s.name, path=f"train-{s.name}.bin", weight=s.share, tokens=a))
                if b:
                    val.append(dict(name=s.name, path=f"val-{s.name}.bin", tokens=b, bytes=row["val_bytes"]))
            ready = len(train) == len(specs) and all(x["tokens"] >= 2049 for x in train)
            total = sum(x["tokens"] for x in train)
            complete = len(states) == len(specs) and all(x["done"] for x in states.values())
            atomic_json(root / "manifest.json", dict(train=train, val=val, tokenizer_sha256=sha,
                sources=[asdict(s) for s in specs], unavailable=unavailable, train_tokens=total, ready=ready, complete=complete))
            print(f"Corpus: {total:,} train tokens across {len(train)}/{len(specs)} sources; {spec.name}={state['tokens']}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(write_source, s, tok, root, cache, goal, sha, publish, stop) for s in specs]
        try:
            for job in as_completed(jobs):
                job.result()
        except BaseException:
            stop.set()
            for job in jobs:
                job.cancel()
            raise
    if any(not row["tokens"][0] for row in states.values()):
        raise RuntimeError("A pinned source produced no usable training tokens; see the manifest and source log")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--goal", type=int, default=7_000_000_000)
    p.add_argument("--sample-bytes", type=int, default=1_000_000_000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--tokenizer-only", action="store_true")
    args = p.parse_args()
    if min(args.goal, args.sample_bytes, args.workers) < 1:
        p.error("goal, sample bytes and workers must be positive")
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = root / "sources.json"
        specs = load_sources(pins, min(args.workers, 8))
        cache = root / "downloads"
        if not (root / "tokenizer-metrics.json").is_file():
            samples = root / "tokenizer-samples"
            collect_samples(specs, samples, cache, args.sample_bytes, args.workers)
            atomic_json(root / "tokenizer-metrics.json", train_pair(samples, root))
        if not args.tokenizer_only:
            tok = Tokenizer.from_file(str(root / "tokenizer.json"))
            pretrain(specs, tok, root, cache, args.goal, args.workers, json.loads(pins.read_text())["unavailable"])


if __name__ == "__main__":
    main()
