import unittest

from training.franok1.guards import ABSTAIN_ID, repetition_ids


class RepetitionWindowTest(unittest.TestCase):
    def test_special_tokens_do_not_take_window_slots(self):
        history = [16, 17] + [18] * 127 + [ABSTAIN_ID]
        self.assertEqual(repetition_ids(history), [17, 18])
