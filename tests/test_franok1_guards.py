import unittest
from unittest.mock import patch

from training.franok1 import guards
from training.franok1.guards import ABSTAIN_ID, repetition_ids


class RepetitionWindowTest(unittest.TestCase):
    def test_special_tokens_do_not_take_window_slots(self):
        history = [16, 17] + [18] * 127 + [ABSTAIN_ID]
        self.assertEqual(repetition_ids(history), [17, 18])

    def test_uncertainty_bias_defaults_to_off_and_can_be_replayed(self):
        self.assertEqual(guards.abstain_shift(0.99), 0)
        with patch.multiple(guards, ABSTAIN_THRESHOLD=0.5, ABSTAIN_BIAS_SCALE=10.0):
            self.assertEqual(guards.abstain_shift(0.75), 5.0)
        with patch.object(guards, 'ABSTAIN_BIAS_SCALE', 10.0):
            self.assertEqual(guards.abstain_shift(1.0), 0)
            self.assertEqual(guards.abstain_shift(float('inf')), 0)
