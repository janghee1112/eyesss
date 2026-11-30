import unittest

from live_eyes import binocular_state


class BinocularStateTests(unittest.TestCase):
    def test_each_eye_must_independently_reach_the_closed_threshold(self):
        for left, right, expected in [
            (0.980, 0.247, "mixed"),
            (0.247, 0.980, "mixed"),
            (0.500, 0.499, "mixed"),
            (0.500, 0.500, "closed"),
            (0.010, 0.100, "open"),
        ]:
            with self.subTest(left=left, right=right):
                self.assertEqual(binocular_state(left, right), expected)
