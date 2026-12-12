"""Test ARC selection, answer-token masking and the paired comparison."""

import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from eval.franok1.arc import inputs, paired, score, subset, summarize


def row(identifier):
    return dict(id=identifier, question='Test?', answerKey='C',
                choices=dict(text=['apple', 'long answer', 'yes', 'no'], label=list('ABCD')))


class TestArc(unittest.TestCase):
    def test_selection_ignores_file_order_and_other_choice_counts(self):
        rows = [row(str(i)) for i in range(9)]
        other = row('other')
        other['choices']['text'].pop()
        self.assertEqual(subset([other] + rows, 5), subset(rows[::-1], 5))
        with self.assertRaises(ValueError):
            subset([rows[0], rows[0]], 1)

    def test_likelihood_only_includes_the_continuation(self):
        tokenizer = Tokenizer(models.WordLevel({'?': 0, 'apple': 1, 'yes': 2, 'no': 3,
                                                 'long': 4, 'answer': 5}, unk_token='?'))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        rows = [row('a'), row('b')]
        def project(ids, mask):
            logits = torch.zeros((*ids.shape, 6))
            logits[..., 2] = 3
            yield 'test', logits[mask]
        values = score(tokenizer, 1, rows, 3, project)['test']
        self.assertEqual(len(values), 16)
        self.assertAlmostEqual(values['a','full',1], 2*values['a','full',0])
        self.assertEqual(values['a','empty',2], values['a','full',2])
        self.assertEqual(len(list(inputs(tokenizer, 1, rows))), 16)
        self.assertEqual(summarize(rows, {'test': values})['test']['sum'], [True, True])

    def test_scoring_rules_and_label_order(self):
        r = row('a')
        r['choices']['label'] = list('CABD')
        values = {('a', 'full', i): v for i,v in enumerate([-2., -2.5, -3., -4.])}
        values.update({('a', 'empty', i): v for i,v in enumerate([-6., -1., -1., -1.])})
        self.assertEqual(summarize([r], {'test':values})['test'], {
            'sum':[True], 'per_character':[False], 'question_lift':[True], 'empty_per_character':[False]})

    def test_paired_result(self):
        self.assertEqual(paired([True]*6, [False]*6), dict(left_only=6,right_only=0,p=0.03125))
        self.assertEqual(paired([True,False],[True,False])['p'], 1.)
        with self.assertRaises(ValueError):
            paired([True], [])


if __name__ == '__main__':
    unittest.main()
