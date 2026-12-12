"""Check that the pairing diagnostic and the trained delta agree with full inference."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from eval.franok1.conditioning import controls, measure, select, summary
from eval.franok1.compare_polish import totals
from training.franok1.contrast import LowRank, frozen_features, objective, paired_nll
from training.franok1.polish import Polish


class TestConditioning(unittest.TestCase):
    def test_controls_are_within_language_and_task(self):
        rows = [dict(id=i, lang=lang, tag=tag, question=f'{i}{lang}{tag}')
                for lang in ('en', 'tr') for tag in ('fact', 'explain', 'unanswerable') for i in range(4)]
        pairs = list(controls(rows))
        self.assertEqual(len(pairs), 16)
        self.assertCountEqual([a['question'] for a, _ in pairs], [b['question'] for _, b in pairs])
        for a, b in pairs:
            self.assertEqual((a['lang'], a['tag']), (b['lang'], b['tag']))
            self.assertNotEqual(a['id'], b['id'])
            self.assertNotEqual(a['tag'], 'unanswerable')
        with self.assertRaises(ValueError):
            list(controls(rows[:1]))

    def test_scale_and_weighted_loss(self):
        a = torch.tensor([[0., 3.], [3., 0.]])
        labels = torch.tensor([1, 0])
        loss = measure((a, a.flip(0), a), labels, (0., 0.25, 0.5, 1., 2.))
        self.assertLess(loss['matched'].sum(), loss['swapped'].sum())
        self.assertEqual(select(dict(ce={k: v.mean().item() for k, v in loss.items()})), 0.)
        metrics = summary([dict(tokens=1, loss=dict(matched=1., swapped=2.)),
                           dict(tokens=3, loss=dict(matched=6., swapped=3.))])
        self.assertEqual(metrics['preferred'], 1)
        self.assertEqual(metrics['ce']['matched'], 1.75)

    def test_cached_features_and_merge_with_nonunit_gate(self):
        torch.manual_seed(721)
        polish = Polish(dict(blocks=2, d_model=12, hidden=24, eps=1e-5)).requires_grad_(False)
        for block in polish.blocks:
            block.down.weight.normal_(std=0.1)
            block.alpha.fill_(0.625)
        x = torch.randn(2, 7, 12)
        out, u = frozen_features(polish, x)
        torch.testing.assert_close(out, polish(x))
        low = LowRank(polish.blocks[-1], 4)
        torch.testing.assert_close(low(u), torch.zeros_like(out))
        with torch.no_grad():
            low.b.weight.normal_(std=0.05)
        expected = out + low(u)
        low.merge(polish.blocks[-1])
        torch.testing.assert_close(expected, polish(x))

    def test_ranking_and_alignment_for_variable_lengths(self):
        model = SimpleNamespace(backbone=SimpleNamespace(project_lm_head=nn.Identity()))
        update = nn.Identity()
        rows = [(None, torch.randn(2, n, 7), torch.zeros(2, n, 7), torch.arange(n)) for n in (1, 4)]
        losses = paired_nll(model, update, rows)
        for loss, (_, h, _, y) in zip(losses, rows):
            for i in range(2):
                torch.testing.assert_close(loss[i], F.cross_entropy(h[i], y, reduction='none'))
        original = torch.tensor([[1., 1.], [2., 2.]], requires_grad=True)
        objective([original], 2.).backward()
        self.assertTrue(torch.all(original.grad[0] > 0))
        self.assertTrue(torch.all(original.grad[1] < 0))

    def test_report_distinguishes_abstentions(self):
        metrics = totals([dict(tag='fact', correct=False, abstained=True, unusable=False),
                          dict(tag='unanswerable', correct=True, abstained=True, unusable=False)])
        self.assertEqual(metrics, dict(answerable=1, hit=0, false_abstention=1, unknown=1,
                                       correct_abstention=1, unusable=0))


if __name__ == '__main__':
    unittest.main()
