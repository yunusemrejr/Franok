"""Tests for the conversation reply grader."""
import unittest

from eval.converse.grade import check_reply, matches, words


class MatchingTests(unittest.TestCase):
    def test_stem_only_at_word_start(self):
        self.assertTrue(matches('Photosynthesis needs light.', 'photosynth'))
        self.assertFalse(matches('This is photosynthesis.', 'synth'))
        self.assertTrue(matches('A_photosynthesis', 'photosynth'))

    def test_accents_and_turkish_i(self):
        self.assertTrue(matches('IŞIK ve ÇİÇEK', 'isik'))
        self.assertTrue(matches('IŞIK ve ÇİÇEK', 'cicek'))
        self.assertEqual(words('İzmir, ışık 42!'), ['izmir', 'isik', '42'])

    def test_none_and_groups(self):
        check = {'any': [['Mars', 'planet']], 'none': ['Venus']}
        self.assertEqual(check_reply('Mars is a planet.', '', check), [])
        self.assertTrue(check_reply('Mars and Venus.', '', check))
        self.assertTrue(check_reply('The moon.', '', check))

    def test_different_reply_and_threshold(self):
        check = {'differs_from_previous': True}
        self.assertTrue(check_reply('one two three four five six seven',
                                    'one two three four five six seven', check))
        self.assertTrue(check_reply('one two three four five six seven',
                                    'one two three four five nine ten', check))
        self.assertFalse(check_reply('A new short answer', 'one two three four', check))
        self.assertTrue(check_reply('Yes', 'yes', check))
        self.assertFalse(check_reply('No', 'yes', check))

    def test_word_limits(self):
        self.assertTrue(check_reply('One two', '', {'min_words': 3}))
        self.assertTrue(check_reply('One two', '', {'max_words': 1}))
        self.assertFalse(check_reply('One two', '', {'min_words': 2, 'max_words': 2}))


if __name__ == '__main__':
    unittest.main()
