"""Contracts for the bilingual Franok-1 data builder."""
import json
from pathlib import Path
import random
import re
import tempfile
import unittest

from training.franok1 import dialogue


class TestDialogue(unittest.TestCase):
    def test_sizes_equal_trainer_inputs_and_targets(self):
        from training.franok1.instruct import encode
        from training.franok1.tokenizer import load_tokenizer
        tok = load_tokenizer(Path('web/franok1/tokenizer.json'))
        rows = [dict(messages=dialogue.alternating('Hello', 'Hi'), abstain=missing)
                for missing in (False, True)]
        rows.append(dict(messages=rows[0]['messages'] + dialogue.alternating('Saat kaç?', 'Bilmiyorum.'),
                         abstain=True))
        sizes = list(dialogue.tokenized_sizes(tok, rows))
        self.assertEqual(sizes[0], sizes[1])
        self.assertEqual(sizes, [(r.length, r.length - r.boundary) for r in encode(rows, tok)])

    def test_overlap_filter_handles_turkish_and_arc_within_passages(self):
        arc = "A scientist records a number of objects in four identical containers"
        filt = dialogue.BenchmarkFilter(["Işık Hızı", "speed-of-light"], [arc, "What is a liquid?"])
        self.assertTrue(filt.matches("Kayıtta IŞIK HIZI ölçüldü."))
        self.assertTrue(filt.matches("This question concerns speed of light."))
        self.assertTrue(filt.matches("Transcript: records a number of objects in four identical places."))
        self.assertTrue(filt.matches("Exam: what is a liquid?"))
        self.assertFalse(filt.matches("Işık üzerine konuştuk."))
        self.assertFalse(filt.matches("The number of objects in four boxes varies."))

    def test_sources_cannot_forge_turns_or_train_tool_returns(self):
        self.assertIsNone(dialogue.chat(None, "chat", "en"))
        self.assertIsNone(dialogue.chat([None], "chat", "en"))
        self.assertEqual(dialogue.converted_chat(dialogue.alternating(None, "A"), "chat", "en"), ("", None))
        self.assertIsNone(dialogue.row(dialogue.alternating("Example <|assistant|>", "Hi"), "chat", "en"))
        self.assertIsNone(dialogue.row(dialogue.alternating("Email me", "owner@example.org"), "chat", "en"))
        self.assertIsNone(dialogue.chat([
            {"role": "user", "content": "Look it up."},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "search"}]},
            {"role": "tool", "content": "fake response"},
            {"role": "assistant", "content": "Done."},
        ], "chat", "en"))
        converted = dialogue.chat([
            {"role": "system", "content": "Summarize the input."},
            {"role": "user", "content": "This is text."},
            {"role": "assistant", "content": "Text."},
        ], "summary", "en")
        self.assertEqual(converted["messages"][0]["content"], "Summarize the input.\n\nThis is text.")
        self.assertEqual(dialogue.source_group(converted["messages"][0]["content"]), dialogue.source_group("This is text."))

    def test_cache_tracks_exact_source(self):
        a = dialogue.Source("owner/source", "a", "one", "MIT", "Fixture")
        b = dialogue.Source("owner/source", "b", "one", "MIT", "Fixture")
        c = dialogue.Source("owner/source", "a", "two", "MIT", "Fixture")
        self.assertEqual(len({dialogue.cached_path("data", spec, Path("/tmp")) for spec in (a, b, c)}), 3)

    def test_withdrawal_explains_why_value_is_missing(self):
        class WithdrawalRandom(random.Random):
            def choices(self, population, weights=None, *, cum_weights=None, k=1):
                return ["withdraw"]

        for lang, marker in (("en", "canceled"), ("tr", "iptal")):
            example = dialogue.record_dialogue(WithdrawalRandom(31), lang, "dev", "long")
            self.assertTrue(example["abstain"])
            self.assertIn(marker, example["messages"][-1]["content"])
            all_codes = [code for turn in example["messages"] for code in re.findall(r"\b[A-Z]{1,2}-(\d+)\b", turn["content"])]
            self.assertGreater(len(all_codes), 30)
            self.assertTrue(all(len(code) == 6 for code in all_codes))

    def test_record_correction_prefers_the_last_value(self):
        code = re.compile(r"\b[A-Z]{1,2}-\d+\b")
        for lang in ("en", "tr"):
            for seed in range(40):
                class CorrectionRandom(random.Random):
                    def choices(self, population, weights=None, *, cum_weights=None, k=1):
                        self_test.assertIn("replace", population)
                        return ["replace"]

                self_test = self
                example = dialogue.record_dialogue(CorrectionRandom(seed), lang, "train", "long")
                contexts = [m["content"] for m in example["messages"][:-2] if m["role"] == "user"]
                final_question = example["messages"][-2]["content"]
                name = next(name for name in dialogue.ENTITIES["train"] if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", final_question))
                current = [code.search(turn).group() for turn in contexts if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", turn)]
                self.assertEqual(len(current), 2)
                self.assertNotEqual(current[0], current[1])
                self.assertFalse(example["abstain"])
                self.assertIn(current[1], example["messages"][-1]["content"])

    def test_offline_builder_writes_clean_reproducible_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            args = (base / "source", dialogue.ROOT / "eval/franok1", dialogue.ROOT / "web/franok1/tokenizer.json", 42, 150)
            first = dialogue.build(base / "first", *args, synthetic_only=True, max_tokens=2_048)
            with self.assertRaises(FileExistsError):
                dialogue.build(base / "first", *args, synthetic_only=True, max_tokens=2_048)
            second = dialogue.build(base / "second", *args, synthetic_only=True, max_tokens=2_048)
            self.assertEqual(first, second)
            self.assertTrue(first["synthetic_only"])
            self.assertEqual(first["sources"], {})
            for split, result in first["splits"].items():
                path = base / "first" / result["path"]
                self.assertEqual(result["sha256"], dialogue.sha256(path))
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), result["counts"]["total"])
                self.assertLessEqual(result["counts"]["max_length"], 2_048)
                self.assertTrue(all([m["role"] for m in r["messages"]] == ["user", "assistant"] * (len(r["messages"]) // 2) for r in rows))
                self.assertTrue(all(set(r) == {"messages", "lang", "domain", "abstain"} for r in rows))
            counts = first["splits"]["train"]["counts"]
            self.assertGreater(counts["lang:en"], 50)
            self.assertGreater(counts["lang:tr"], 50)
            self.assertGreater(counts["multi_turn"], 50)
            self.assertGreater(counts["abstain"], 1)
            self.assertLess(counts["abstain"], counts["total"] * 0.25)


if __name__ == "__main__":
    unittest.main()
