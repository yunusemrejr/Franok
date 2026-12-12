"""Regression coverage for Franok-1 supervision and Polish training data."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from tests.test_franok1 import _tiny_config
from training.franok1.data import _messages
from training.franok1.model import Franok1ForCausalLM
from training.franok1.polish import check_dev_pairs, encode_pair, pack, read_pairs
from training.franok1.tokenizer import SPECIAL_TOKENS


class TestFranok1Training(unittest.TestCase):
    def test_shard_uses_extra_target_without_extending_context(self):
        torch.manual_seed(1234)
        model = Franok1ForCausalLM(_tiny_config(vocab_size=64)).eval()
        window = torch.randint(16, 64, (1, 9))
        with torch.no_grad():
            short = model(window[:, :-1], labels=window)
            full = model(window, labels=window)
            truncated_targets = model(window[:, :-1], labels=window[:, :-1])
        self.assertEqual(short.logits.shape[1], 8)
        torch.testing.assert_close(short.main_loss, full.main_loss)
        torch.testing.assert_close(short.mtp_loss, full.mtp_loss)
        self.assertNotEqual(short.main_loss.item(), truncated_targets.main_loss.item())
        with self.assertRaisesRegex(ValueError, 'additional next token'):
            model(window[:, :-2], labels=window)

    def test_extract_chat_preserves_completed_question_and_reply_pair(self):
        row = {'conversations': [
            {'from': 'gpt', 'value': 'Earlier message'},
            {'from': 'human', 'value': 'What is the project code?'},
            {'from': 'gpt', 'value': 'Lime-192.'},
            {'from': 'human', 'value': 'What is its address?'},
        ]}
        self.assertEqual(_messages(row), ('What is the project code?', 'Lime-192.'))
        self.assertEqual(_messages({'messages': row['conversations'][:1]}), (None, None))

    def setUp(self):
        vocab = {word: i for i, word in enumerate(SPECIAL_TOKENS + [
            's', 'q', 'a', 'b', 'r', 'c', 'd', 'e', '[UNK]',
        ])}
        self.tokenizer = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
        self.tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        self.tokenizer.add_special_tokens(SPECIAL_TOKENS)
        self.history = [{'role': 'user', 'content': 's q'}, {'role': 'assistant', 'content': 'a b'}]

    def test_polish_only_supervises_final_reply_with_history(self):
        pair = encode_pair(self.tokenizer, 'r', 'c d', self.history)
        legacy = encode_pair(self.tokenizer, 'r', '<|abstain|> e')
        self.assertEqual(pair, ([1, 3, 16, 17, 2, 4, 18, 19, 2, 3, 20, 2, 4], [21, 22, 2]))
        ids, targets = pack([pair, legacy], 'cpu')
        self.assertEqual(ids[0].tolist(), pair[0] + [21, 22])
        self.assertEqual(targets[0].tolist(), [-100] * 12 + [21, 22, 2])
        self.assertEqual(targets[1, 4:7].tolist(), [10, 23, 2])
        self.assertEqual(targets[1, 7:].tolist(), [-100] * 8)

    def test_polish_training_rejects_unpaired_and_ambiguous_history(self):
        with self.assertRaisesRegex(ValueError, 'complete'):
            encode_pair(self.tokenizer, 'r', 'c d', self.history[:1])
        with self.assertRaisesRegex(ValueError, 'alternate'):
            encode_pair(self.tokenizer, 'r', 'c d', self.history[::-1])
        with self.assertRaisesRegex(ValueError, 'control token'):
            encode_pair(self.tokenizer, 'r <|assistant|>', 'c d', self.history)

    def test_polish_training_checks_full_context_budget_and_split_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'pairs.jsonl'
            path.write_text(json.dumps({'question': 'r', 'answer': 'c d', 'history': self.history}) + '\n')
            train = read_pairs(path, self.tokenizer, 15)
            with self.assertRaisesRegex(ValueError, 'token budget'):
                read_pairs(path, self.tokenizer, 14)
        check_dev_pairs(train, [encode_pair(self.tokenizer, 'r', 'c d')])
        with self.assertRaisesRegex(ValueError, 'share a tokenized prompt'):
            check_dev_pairs(train, [encode_pair(self.tokenizer, 'r', 'e', self.history)])


if __name__ == '__main__':
    unittest.main()
