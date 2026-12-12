"""Prepare a reproducible bilingual continuation corpus for the Franok-1 tokenizer.

Writes EOS-delimited, little-endian uint16 streams. The last document in each
source quota may be shortened to fit the exact token budget. Public inputs are
pinned by commit. A deterministic document hash reserves development examples.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import time
import unicodedata

from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
import numpy as np
import pyarrow.parquet as pq

from .tokenizer import SPECIAL_TOKENS, load_tokenizer


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    revision: str
    folder: str
    lang: str
    weight: int
    license: str
    min_quality: float | None = None


WIKI = "wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
WIKI_LICENSE = "CC-BY-SA-3.0 / GFDL (see source card)"
SOURCES = (
    Source("simple-wikipedia", *WIKI, "20231101.simple", "en", 18, WIKI_LICENSE),
    Source("english-wikipedia", *WIKI, "20231101.en", "en", 37, WIKI_LICENSE),
    Source("turkish-wikipedia", *WIKI, "20231101.tr", "tr", 20, WIKI_LICENSE),
    Source("turkish-fineweb2-hq", "epfml/FineWeb2-HQ", "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e",
           "tur_Latn", "tr", 25, "ODC-BY-1.0 (see source card and Common Crawl terms)", 0.5),
)
SPLITS = ("train", "dev")
MAX_DOC_CHARS = 32_768
CONTROL = re.compile("|".join(map(re.escape, SPECIAL_TOKENS)))


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def exclusion_filter(paths, arc_parquet=None, selection_version=2):
    """Index known prompts by one internal word for bounded lookup per document."""
    prompts = set()
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fields = ("English question", "Turkish question")
            if not set(fields).issubset(reader.fieldnames or ()):
                raise ValueError(f"Expected bilingual question columns in {path}")
            for row in reader:
                prompts.update(normalized(row[field]) for field in fields if row[field])
    if arc_parquet is not None:
        for batch in pq.ParquetFile(arc_parquet).iter_batches(columns=["question"]):
            prompts.update(normalized(text) for text in batch.column(0).to_pylist() if text)
    anchors = defaultdict(list)
    short = []
    for prompt in sorted(prompts):
        if selection_version == 1 and len(prompt) < 12:
            continue
        inside = prompt.split()[1:-1]
        if inside:
            anchors[max(inside, key=len)].append(prompt)
        elif prompt:
            short.append(prompt)
    short_pattern = (re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, short)) + r")(?!\w)")
                     if short and selection_version == 2 else None)

    def excluded(text):
        if selection_version == 1 and any(prompt in text for prompt in short):
            return True
        return bool(short_pattern and short_pattern.search(text)) or any(
            prompt in text for anchor in anchors.keys() & set(text.split()) for prompt in anchors[anchor])

    return excluded if anchors or short else None


def allocate(count, sources):
    """Apportion an exact token count by largest remainder."""
    total = sum(source.weight for source in sources)
    count_weight = [count * source.weight for source in sources]
    budgets = [product // total for product in count_weight]
    remainder = count - sum(budgets)
    order = sorted(range(len(sources)), key=lambda i: -(count_weight[i] % total))
    for index in order[:remainder]:
        budgets[index] += 1
    return budgets


def parquet_rows(source, seed, used_paths, download="none"):
    api = HfApi(token=False)
    candidates = sorted(
        entry.path for entry in api.list_repo_tree(source.repo, path_in_repo=source.folder,
                                                   repo_type="dataset", revision=source.revision)
        if entry.path.endswith(".parquet")
    )
    random.Random(f"{seed}/{source.name}").shuffle(candidates)
    columns = ["text", "quality_score"] if source.min_quality is not None else ["text", "title"]
    fs = HfFileSystem(token=False)
    for path in candidates:
        used_paths.append(path)
        if download == "all" or (download == "wiki" and source.repo == WIKI[0]):
            local = hf_hub_download(source.repo, path, repo_type="dataset", revision=source.revision, token=False)
            with pq.ParquetFile(local) as parquet:
                yield from shuffled_rows(parquet, seed, path, columns)
        else:
            uri = f"datasets/{source.repo}@{source.revision}/{path}"
            with fs.open(uri, "rb", block_size=256 << 10) as handle, pq.ParquetFile(handle) as parquet:
                yield from shuffled_rows(parquet, seed, path, columns)


def shuffled_rows(parquet, seed, path, columns):
    groups = list(range(parquet.num_row_groups))
    random.Random(f"{seed}/{path}").shuffle(groups)
    for batch in parquet.iter_batches(batch_size=128, row_groups=groups, columns=columns):
        yield from batch.to_pylist()


class SourceStream:
    def __init__(self, source, seed, rows):
        self.source = source
        self.paths = []
        self.rows = iter(rows(source, seed, self.paths))
        self.docs = dict.fromkeys(SPLITS, 0)
        self.tokens = dict.fromkeys(SPLITS, 0)
        self.filtered = dict(duplicate=0, excluded=0, low_quality=0, invalid_text=0)

    def close(self):
        if hasattr(self.rows, "close"):
            self.rows.close()

    def candidate(self, seed_key, seen, exclude):
        """Return the next unique document and its development assignment."""
        for row in self.rows:
            if self.source.min_quality is not None:
                score = row.get("quality_score")
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not self.source.min_quality <= score <= 1:
                    self.filtered["low_quality"] += 1
                    continue
            raw = row.get("text")
            text = unicodedata.normalize("NFC", raw.strip()[:MAX_DOC_CHARS]) if isinstance(raw, str) else ""
            title = row.get("title")
            title = title.strip() if isinstance(title, str) else ""
            if len(text) < 120 or CONTROL.search(text) or CONTROL.search(title):
                self.filtered["invalid_text"] += 1
                continue
            match_text = normalized(text)
            doc_hash = hashlib.blake2b(match_text.encode(), digest_size=16, key=seed_key).digest()
            if doc_hash in seen:
                self.filtered["duplicate"] += 1
                continue
            if exclude is not None and exclude(f"{normalized(title)} {match_text}" if title else match_text):
                self.filtered["excluded"] += 1
                continue
            split = "dev" if doc_hash[0] < 4 else "train"
            return (f"{title}\n\n{text}" if title else text), split, doc_hash
        return None


def prepare(tokenizer_path, out, train_tokens, dev_tokens, seed, exclude_paths=(), arc_parquet=None,
            sources=SOURCES, rows=parquet_rows, selection_version=2):
    if selection_version not in (1, 2):
        raise ValueError("Unsupported selection version")
    if train_tokens < 1 or dev_tokens < 1:
        raise ValueError("Both token budgets must be positive")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Choose a fresh corpus output directory: {out}")
    tokenizer = load_tokenizer(tokenizer_path)
    eos = tokenizer.token_to_id("<|end|>")
    if eos != 2 or tokenizer.get_vocab_size() > 16384:
        raise ValueError("Expected the Franok-1 vocabulary and EOS at token ID 2")
    exclude = exclusion_filter(exclude_paths, arc_parquet, selection_version)
    seed_key = hashlib.sha256(str(seed).encode()).digest()
    budgets = dict(train=allocate(train_tokens, sources), dev=allocate(dev_tokens, sources))
    streams = [SourceStream(source, seed, rows) for source in sources]
    counts = dict.fromkeys(SPLITS, 0)
    checksums = {split: hashlib.sha256() for split in SPLITS}
    seen = set()
    started = time.perf_counter()
    next_progress = 10_000_000

    def available(stream_index, split):
        return budgets[split][stream_index] - streams[stream_index].tokens[split]

    def work_left(stream_index):
        return any(available(stream_index, split) > 0 for split in SPLITS)

    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
            staging = Path(temp)
            with (staging / "train.bin").open("wb") as train, (staging / "dev.bin").open("wb") as dev:
                files = dict(train=train, dev=dev)
                while working := [i for i in range(len(streams)) if work_left(i)]:
                    # Interleave batches so sequential training reads both languages.
                    index = min(working, key=lambda i: streams[i].tokens["train"] / max(1, budgets["train"][i]))
                    stream = streams[index]
                    texts, entries = [], []
                    for _ in range(64):
                        row = stream.candidate(seed_key, seen, exclude)
                        if row is None:
                            break
                        text, split, doc_hash = row
                        if selection_version == 1:
                            # The original run deduplicated every examined document.
                            seen.add(doc_hash)
                        if available(index, split) > 0:
                            texts.append(text)
                            entries.append((split, doc_hash))
                            seen.add(doc_hash)
                    for encoded, (split, doc_hash) in zip(tokenizer.encode_batch(texts, add_special_tokens=False), entries):
                        left = available(index, split)
                        ids = encoded.ids
                        if left <= 0 or not ids:
                            if selection_version == 2:
                                seen.remove(doc_hash)
                            continue
                        payload = np.asarray(ids[:left - 1] + [eos], dtype="<u2").tobytes()
                        size = len(payload) // 2
                        files[split].write(payload)
                        checksums[split].update(payload)
                        counts[split] += size
                        stream.tokens[split] += size
                        stream.docs[split] += 1
                    if row is None and work_left(index):
                        raise RuntimeError(f"{stream.source.name} exhausted before meeting its source quota")
                    if counts["train"] >= next_progress:
                        seconds = time.perf_counter() - started
                        print(f"{counts['train']:,}/{train_tokens:,} train tokens, {counts['dev']:,} dev, "
                              f"{counts['train'] / seconds:,.0f} train tokens/s", flush=True)
                        next_progress += 10_000_000
            manifest = {
                "format": "franok1-uint16-le-v1", "eos_id": eos, "seed": seed,
                "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                "split": "blake2b over casefolded NFC text with normalized whitespace; first byte < 4 is dev",
                "excluded_inputs_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (*exclude_paths, *((arc_parquet,) if arc_parquet is not None else ()))
                },
                "max_document_chars": MAX_DOC_CHARS,
                "files": {
                    f"{split}.bin": {"tokens": counts[split], "sha256": checksums[split].hexdigest()}
                    for split in SPLITS
                },
                "sources": [
                    dict(asdict(stream.source), paths=stream.paths, docs=stream.docs, tokens=stream.tokens,
                         filtered=stream.filtered, card=f"https://huggingface.co/datasets/{stream.source.repo}")
                    for stream in streams
                ],
            }
            if selection_version == 2:
                manifest["selection_version"] = 2
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            # Atomically expose a complete corpus. A competing successful run
            # leaves a nonempty destination and prevents this rename.
            staging.rename(out)
    finally:
        for stream in streams:
            stream.close()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Franok-1 tokenizer.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=160_000_000, help="Training token count")
    parser.add_argument("--dev-tokens", type=int, help="Defaults to min(262144, max(32, tokens/128))")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--exclude-tsv", type=Path, action="append",
                        help="Bilingual evaluation questions to exclude. Defaults to the Franok-1 held-out TSV.")
    parser.add_argument("--arc-parquet", type=Path, help="Optional ARC test parquet for verbatim question filtering")
    parser.add_argument("--download", choices=("none", "wiki", "all"), default="none",
                        help="Cache complete pinned parquet files in the Hugging Face cache. The default uses range reads.")
    parser.add_argument("--selection-version", type=int, choices=(1, 2), default=2,
                        help="Use version 1 to replay the original 160M-token corpus. Defaults to 2.")
    args = parser.parse_args()
    repo_holdout = Path(__file__).resolve().parents[2] / "eval" / "franok1" / "heldout.tsv"
    excluded = args.exclude_tsv if args.exclude_tsv is not None else [repo_holdout]
    dev_tokens = args.dev_tokens if args.dev_tokens is not None else min(262144, max(32, args.tokens // 128))
    manifest = prepare(args.tokenizer, args.out, args.tokens, dev_tokens, args.seed, excluded, args.arc_parquet,
                       rows=partial(parquet_rows, download=args.download), selection_version=args.selection_version)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
