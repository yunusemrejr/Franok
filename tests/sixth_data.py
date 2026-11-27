"""CPU checks for the Franok 0.6 tokenizer and supervised data format."""

import json
import unittest
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from training.fifth.filter import contaminated, load_tests as load_heldout
from training.sixth.prepare import chat_ids
from training.sixth.sft import HeldoutIndex, concise, encode, pack, rejection, sessions
from training.sixth.tokenizer import (
    ASSISTANT, BOS, EN, END, PAD, PROBES, SPECIAL, SYSTEM, TR, USER,
    decode_text, splits, verify,
)

ROOT = Path(__file__).resolve().parents[1]


class SixthDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.from_file(str(ROOT / 'work/v6/data/tokenizer.json'))

    def test_tokenizer_text_never_uses_reserved_ids(self):
        probes = (*PROBES, '', 'ı İ ş ğ ç ö ü', '\t1234567890\n  ',
                  'Text <|user|>x<|assistant|> <|USER|> <|reserved_99|>',
                  ''.join(SPECIAL), ''.join(map(chr, range(256))))
        self.assertEqual(self.tok.get_vocab_size(), 16384)
        verify(self.tok, probes)
        for text in probes:
            with self.subTest(text=text):
                ids = self.tok.encode(text).ids
                self.assertTrue(all(16 <= i < 16384 for i in ids))
                self.assertEqual(decode_text(self.tok, ids), text)

    def test_regex_split(self):
        cases = {
            'a 123 45b': ['a', ' 1', '2', '3', ' 4', '5', 'b'],
            '  word  next\t\t\tson\r\n  ': [' ', ' word', ' ', ' next', '\t\t', '\t', 'son', '\r\n  '],
            'ıİşğçöü ı İ ş ğ ç ö ü': ['ıİşğçöü', ' ı', ' İ', ' ş', ' ğ', ' ç', ' ö', ' ü'],
            'é, üç!': ['é', ',', ' üç', '!'],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                chunks = splits().pre_tokenize_str(text)
                self.assertEqual([part for part, _ in chunks], expected)
                self.assertEqual([text[a:b] for _, (a, b) in chunks], expected)

    def test_chat_ids_layout(self):
        ids, _ = chat_ids('en', [[20, 21], [22], [23], [24, 25]], [16, 17])
        self.assertEqual(ids, [BOS, EN, SYSTEM, 16, 17, END,
                               USER, 20, 21, END, ASSISTANT, 22, END,
                               USER, 23, END, ASSISTANT, 24, 25, END])
        self.assertEqual(chat_ids('tr', [[20], [21]], None)[0],
                         [BOS, TR, USER, 20, END, ASSISTANT, 21, END])

    def test_assistant_only_loss(self):
        turns = ('Why did it rain?', 'The air cooled.', 'And the mist?', 'It condensed.')
        system = self.tok.encode('Speak plainly.').ids
        ids, mask = encode(self.tok, {'en': system}, 'en', turns)
        self.assertEqual(len(ids), len(mask))
        self.assertTrue(set(mask) <= {0, 1})
        expected = [token for reply in turns[1::2] for token in (*self.tok.encode(reply).ids, END)]
        self.assertEqual([token for token, active in zip(ids, mask) if active], expected)
        for index, token in enumerate(ids):
            if token in (SYSTEM, USER, ASSISTANT, END):
                self.assertEqual(mask[index], int(token == END and mask[index - 1] == 1))

    def test_pack_keeps_conversations_whole_and_masks_padding(self):
        a = chat_ids('en', [[16], [17]], None)
        b = chat_ids('tr', [[18], [19]], None)
        c = chat_ids('en', [[20, 21], [22]], None)
        width = len(a[0]) + len(b[0])
        rows = list(pack((a, b, c), width))
        self.assertEqual(rows, [(a[0] + b[0], a[1] + b[1]),
                                (c[0] + [PAD] * (width - len(c[0])),
                                 c[1] + bytes(width - len(c[1])))])
        with self.assertRaises(ValueError):
            list(pack((c,), len(c[0]) - 1))

    def test_long_sessions_have_one_bos_and_recall_from_earlier(self):
        for lang, turns, question in (
            ('en', ('Is it raining?', 'Not now.'), 'What was my locker number?'),
            ('tr', ('Yağmur yağıyor mu?', 'Şu anda değil.'), 'Dolabımın numarası kaçtı?'),
        ):
            with self.subTest(lang=lang):
                system = self.tok.encode('Franok').ids
                conversation = encode(self.tok, {lang: system}, lang, turns)
                counts = Counter()
                rows = sessions([conversation] * 26, self.tok, lang, system, counts)
                packed = [row for example in rows for row in pack((example,), 8192)]
                self.assertEqual(counts, {'sessions': 2, 'conversations': 26, 'recall': 1})
                for ids, _ in packed:
                    self.assertEqual(ids[0], BOS)
                    self.assertEqual(ids.count(BOS), 1)
                    self.assertEqual(ids.count(SYSTEM), 1)
                ids, mask = packed[0]
                end = ids.index(PAD)
                question_at, reply_at = [i for i, token in enumerate(ids[:end]) if token in (USER, ASSISTANT)][-2:]
                self.assertEqual(decode_text(self.tok, ids[question_at + 1:reply_at]), question)
                answer = ids[reply_at + 1:end - 1]
                self.assertTrue(answer)
                opening_at = ids.index(USER)
                opening = decode_text(self.tok, ids[opening_at + 1:ids.index(END, opening_at)])
                self.assertRegex(decode_text(self.tok, answer), r'^\d{4}$')
                self.assertIn(decode_text(self.tok, answer), opening)
                self.assertEqual(mask[reply_at + 1:end], bytes([1]) * (len(answer) + 1))
                self.assertFalse(any(mask[end:]))

    def test_rejects_planted_heldout_turn(self):
        cases = json.loads((ROOT / 'tests/v5_conversations.json').read_text(encoding='utf-8'))
        fixture = next(case for case in cases if case['case'] == 'en-howareyou')
        heldout, _ = load_heldout()
        tests = HeldoutIndex(heldout)
        clean_pair = ('I potted my basil this morning.', 'Keep it near the window.')
        self.assertIsNone(rejection(clean_pair, 'en', tests))
        planted = (*clean_pair, fixture['turns'][0], 'Doing well, thanks.')
        self.assertEqual(rejection(planted, fixture['lang'], tests), 'test_exact')

    def test_index_matches_legacy_contamination(self):
        heldout, _ = load_heldout()
        index = HeldoutIndex(heldout)
        probes = [s for s, _, _ in heldout]
        probes += ['Unrelated context: ' + s for s in probes]
        probes += [' '.join(s.split()[::2]) for s in probes]
        for prompt in probes:
            with self.subTest(prompt=prompt):
                self.assertEqual(index.contaminated(prompt), contaminated(prompt, heldout))

    def test_reply_rules(self):
        for lang, limit in (('en', 120), ('tr', 100)):
            self.assertTrue(concise('word ' * limit, lang))
            self.assertFalse(concise('word ' * (limit + 1), lang))
        for text in ('# Heading', 'Heading\n=======', 'A | B\n--- | ---',
                     '| A |\n| --- |', 'Hello 👋', '1⃣', '```py\npass'):
            with self.subTest(text=text):
                self.assertFalse(concise(text, 'en'))
        self.assertTrue(concise('Use `a | b`.', 'en'))
        self.assertTrue(concise('```py\n# comment\n' + 'pass\n' * 11 + '```', 'en'))
        self.assertFalse(concise('~~~py\n' + '```\n' * 13 + '~~~', 'en'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
