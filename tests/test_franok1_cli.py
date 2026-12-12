import unittest
from franok.franok1_cli import GgufBackend, pack_chat, parse_args


class CliTest(unittest.TestCase):
    def test_complete_exchanges(self):
        turns = [
            ("user", "old" * 100),
            ("assistant", "stale"),
            ("user", "new <|user|>"),
            ("assistant", "ok"),
            ("user", "last"),
        ]
        prompt = pack_chat(turns, 10, limit=115)
        self.assertNotIn("stale", prompt)
        self.assertIn("new", prompt)
        self.assertEqual(prompt.count("<|user|>"), 2)
        with self.assertRaises(ValueError):
            pack_chat(turns, 120, limit=115)
        self.assertEqual(parse_args([]).uncertainty_threshold, 1)

    def test_banner(self):
        prompt = pack_chat([("user", "a" * 550)], 10)
        stream = (
            "Loading model...\n> "
            + prompt[:500]
            + " ... (truncated)\nReply<|end|>\nExiting..."
        )
        self.assertEqual(GgufBackend._clean_output(stream, prompt), "Reply")
