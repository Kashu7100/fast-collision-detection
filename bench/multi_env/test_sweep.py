import unittest
from itertools import product

from analyze_sweep import PATTERNS, REPS, SCENES, STEPS, summarize


class Sweep(unittest.TestCase):
    def setUp(self):
        self.rows = [(s, 64, p, g, r, t, 0 if t % 2 else 64, 128 if g else 256)
                     for s, p, g, r, t in product(SCENES, PATTERNS, (0, 1), REPS, STEPS)]

    def test_summary(self):
        rows = list(summarize(self.rows, 64))
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(row["saved_pct"] == 50 and row["identity_us"] == 4 for row in rows))

    def test_incomplete(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                list(summarize(rows, 64))

    def test_bad_pair(self):
        for even, us in ((1, 128), (0, float("nan")), (0, -1)):
            self.rows[-1] = self.rows[-1][:-2] + (even, us)
            with self.assertRaises(ValueError):
                list(summarize(self.rows, 64))
