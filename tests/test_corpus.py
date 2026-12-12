import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers

from training.franok1.corpus import Source, SourceStream, allocate, exclusion_filter, normalized, prepare
from training.franok1.tokenizer import SPECIAL_TOKENS


SOURCES = (
    Source("english", "test/a", "rev", "data", "en", 55, "MIT"),
    Source("turkish", "test/b", "rev", "data", "tr", 45, "MIT"),
)


def fixture_rows(source, seed, paths):
    paths.append("fixture.parquet")
    for i in range(12_000):
        text = f"Sample article from {source.name} with index {i}. " * 7
        yield {"text": text}
        yield {"text": "   " + text.upper() + "\n"}


class CorpusTest(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        self.tokenizer = self.root / "tokenizer.json"
        words = SPECIAL_TOKENS + ["[UNK]", "Sample", "article", "from", "english", "turkish"]
        tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer.add_special_tokens(SPECIAL_TOKENS)
        tokenizer.save(str(self.tokenizer))

    def test_exact_and_reproducible_split(self):
        train, dev = 2_001, 149
        self.assertEqual(sum(allocate(dev, SOURCES)), dev)
        self.assertEqual(allocate(train, SOURCES), [1101, 900])
        destination = self.root / "out"
        destination.mkdir()
        kwargs = dict(train_tokens=train, dev_tokens=dev, seed=17, sources=SOURCES, rows=fixture_rows)
        manifest = prepare(self.tokenizer, destination, **kwargs)
        self.assertEqual(prepare(self.tokenizer, self.root / "repeat", **kwargs), manifest)
        for name, budget in (("train", train), ("dev", dev)):
            path = destination / f"{name}.bin"
            ids = np.fromfile(path, dtype="<u2")
            self.assertEqual(len(ids), budget)
            self.assertEqual(ids[-1], 2)
            self.assertTrue(np.all((ids == 2) | (ids >= 16)))
            self.assertEqual(manifest["files"][path.name]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(manifest["files"][path.name]["tokens"], budget)
        self.assertGreater(sum(source["filtered"]["duplicate"] for source in manifest["sources"]), 0)
        self.assertEqual(manifest["selection_version"], 2)
        with self.assertRaises(FileExistsError):
            prepare(self.tokenizer, destination, **kwargs)

    def test_overflow_document_remains_available_in_other_source(self):
        key = hashlib.sha256(b"5").digest()
        chosen = {"train": [], "dev": []}
        for n in range(1_000):
            if len(chosen["train"]) >= 2 and len(chosen["dev"]) >= 2:
                break
            text = f"Sample article with number {n}. " * 16
            prefix = hashlib.blake2b(normalized(text).encode(), key=key, digest_size=16).digest()[0]
            chosen["dev" if prefix < 4 else "train"].append(text)
        first, shared = chosen["train"][:2]
        dev_en, dev_tr = chosen["dev"][:2]

        def rows(source, seed, paths):
            examples = (first, dev_en, shared) if source.lang == "en" else (shared, dev_tr)
            for text in examples:
                yield {"text": text}

        manifest = prepare(self.tokenizer, self.root / "dedup", 40, 6, 5, sources=SOURCES, rows=rows)
        self.assertEqual([s["tokens"]["train"] for s in manifest["sources"]], [22, 18])
        self.assertEqual([s["docs"]["train"] for s in manifest["sources"]], [1, 1])
        with self.assertRaisesRegex(RuntimeError, "turkish exhausted"):
            prepare(self.tokenizer, self.root / "legacy", 40, 6, 5, sources=SOURCES, rows=rows,
                    selection_version=1)

    def test_missing_input_fails_without_publishing_shards(self):
        def empty(source, seed, paths):
            return iter(())

        destination = self.root / "empty"
        with self.assertRaisesRegex(RuntimeError, "exhausted before meeting its source quota"):
            prepare(self.tokenizer, destination, 10, 3, 1, sources=SOURCES, rows=empty)
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".empty-*")), [])

    def test_quality_control_and_exclusion(self):
        holdout = self.root / "test.tsv"
        holdout.write_text(
            "English question\tTurkish question\nHow does the signed rotation work?\tNasıl çalışır?\n"
            "Explain?\tNeden?\n",
            encoding="utf-8",
        )
        arc = self.root / "arc.parquet"
        pq.write_table(pa.table({"question": ["What rotates on its axis?"]}), arc)
        excluded = exclusion_filter([holdout], arc)
        self.assertTrue(excluded(normalized("Item: HOW DOES THE\nSIGNED ROTATION WORK? Answer:")))
        self.assertTrue(excluded(normalized("Subject. Nasıl çalışır? Answer:")))
        self.assertTrue(excluded(normalized("Question: What rotates on its axis? Answer:")))
        self.assertTrue(excluded(normalized("Question: Neden? Cevap.")))
        self.assertFalse(excluded(normalized("I want to overexplain?")))
        self.assertFalse(excluded(normalized("A signed rotation is an angle with a direction.")))
        legacy = exclusion_filter([holdout], arc, selection_version=1)
        self.assertFalse(legacy(normalized("Question: Neden? Cevap.")))
        self.assertTrue(legacy(normalized("Question: What rotates on its axis? Answer:")))

        source = Source("filter", "test/test", "rev", "data", "en", 1, "MIT", 0.5)
        base = "This article provides real prose on the analysis of angles. " * 5

        def rows(source, seed, paths):
            yield {"text": base, "quality_score": 0.3}
            yield {"text": base, "quality_score": "0.7"}
            yield {"text": base + "<|assistant|>", "quality_score": 1}
            yield {"text": base, "title": "What rotates on its axis?", "quality_score": 0.8}
            yield {"text": base + "Valid.", "quality_score": 0.6}
            yield {"text": base + "valid.  ", "quality_score": 0.9}

        stream = SourceStream(source, 1, rows)
        seen = set()
        text, split, doc_hash = stream.candidate(b"seed", seen, excluded)
        seen.add(doc_hash)
        self.assertTrue(text.endswith("Valid."))
        self.assertIn(split, ("train", "dev"))
        self.assertIsNone(stream.candidate(b"seed", seen, excluded))
        self.assertEqual(stream.filtered, dict(duplicate=1, excluded=1, low_quality=2, invalid_text=1))


if __name__ == "__main__":
    unittest.main()
