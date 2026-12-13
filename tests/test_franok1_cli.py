import unittest
import shutil
from unittest.mock import patch, Mock
from franok.franok1_cli import GgufBackend, pack_chat, parse_args, lookup_history, run_repl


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

    @unittest.skipUnless(shutil.which("node"), "session search requires Node.js")
    def test_local_corrections(self):
        history = [("user", "My pass code is B2."), ("assistant", "My pass code is imagined."),
                   ("user", "Change my pass code to PQ-47.")]
        result = lookup_history(shutil.which("node"), history, "What is my pass code?")
        self.assertEqual(result, ("PQ-47", "[session search | user message 2]"))
        history.append(("user", "Forget my pass code."))
        self.assertIn("no source", lookup_history(shutil.which("node"), history, "What is my pass code?")[1])

    @unittest.skipUnless(shutil.which("node"), "local lookup requires Node.js")
    def test_passage_and_local_tools(self):
        node = shutil.which("node")
        history = [("user", "Source: The gallery opens at 10:30. The library opens at 09:00.")]
        ask = "According to the source, when does the gallery open?"
        self.assertEqual(lookup_history(node, history, ask),
                         ("“The gallery opens at 10:30.”", "[session search | user message 1]"))
        history.append(("user", "Forget the source."))
        self.assertIn("no source", lookup_history(node, history, ask)[1])
        self.assertIn("Tokyo", lookup_history(node, [], "What is the capital of Japan?")[0])
        self.assertEqual(lookup_history(node, [], "18 × 24 + 7")[0], "439")
        self.assertIsNone(lookup_history(node, [], "Write a friendly email."))

    def test_raw_override(self):
        runner = Mock(tokenizer=None)
        runner.generate.return_value = ("answer", {"backend": "gguf", "elapsed_s": 0.1})
        with patch("builtins.input", side_effect=["My name is Alba.", "/quit"]), \
                patch("builtins.print"), patch("franok.franok1_cli.lookup_history") as lookup:
            run_repl(runner, "gguf", 8, model_only=True)
        lookup.assert_not_called()
        runner.generate.assert_called_once()

    def test_cli_forwards_model_only_to_interactive_runner(self):
        from franok.franok1_cli import main
        for backend in ("native", "gguf"):
            with self.subTest(backend=backend), \
                    patch("franok.franok1_cli.resolve_backend", return_value=(backend, "model", "cli", "native")), \
                    patch("franok.franok1_cli.NativeBackend"), patch("franok.franok1_cli.GgufBackend"), \
                    patch("franok.franok1_cli.run_repl", return_value=0) as repl:
                self.assertEqual(main(["--backend", backend, "--model-only"]), 0)
                self.assertIs(repl.call_args.kwargs.get("model_only"), True)
