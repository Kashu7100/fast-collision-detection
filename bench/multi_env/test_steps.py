"""Independent reset analyzer checks. No CUDA runtime needed."""
import itertools
import tempfile
import unittest
from pathlib import Path

from analyze_steps import AUDIT, MODES, PATHS, TIMING, audit, masked, timing


class Independent(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.p = Path(folder.name) / "raw.csv"
        self.rows = [",".join(AUDIT)]
        for r, w in itertools.product((0, 3), range(11)):
            k, tick = (r + w) % 11, 0
            for t in range(25):
                reset = int(masked(k, t))
                tick = 0 if reset else tick
                miss = int(k == 9 and not tick)
                for m in PATHS:
                    scores = f"3,3,{miss},0,{miss},0,2,1,{miss},3,3" if k else "0,0,0,0,0,0,0,0,0,0,0"
                    self.rows.append(f"{r},{t},{w},{k},{reset},{tick},{tick},{m},{scores}")
                tick += 1
        self.t = [",".join(TIMING)] + [
            f"{m},{r},{t},{4 if m.endswith('_reset') else 0},1,64"
            for m, r, t in itertools.product(MODES, range(1, 5), range(6, 30))
        ]

    def audit(self):
        self.p.write_text("\n".join(self.rows))
        return audit(self.p, 32, 25)

    def time(self):
        self.p.write_text("\n".join(self.t))
        return timing(self.p, 64)

    def test_complete(self):
        rows = self.audit()
        self.assertEqual([r["samples"] for r in rows], [550] * 3)
        self.assertEqual([r["known_miss"] for r in rows], [12] * 3)
        for key in ("consecutive", "odd_resets", "even_resets"):
            self.assertGreater(rows[0][key], 0)
        self.assertEqual([r["wall_us"] for r in self.time()], [1] * 5)

    def test_reset_positions(self):
        self.assertEqual([i for i in range(25) if masked(1, i)], [0, 23])
        self.assertEqual([i for i in range(10) if masked(2, i)], [0, 1, 2, 8, 9])

    def test_stale_counter(self):
        self.rows[-1] = self.rows[-1].replace(",0,1,1,replay", ",0,0,0,replay")
        self.assertRaises(ValueError, self.audit)

    def test_missing_sample(self):
        self.rows.pop()
        self.assertRaises(ValueError, self.audit)

    def test_invalid_duplicate(self):
        self.rows.append(self.rows[5])
        self.assertRaises(ValueError, self.audit)

    def test_critical_regression(self):
        self.rows[-1] = self.rows[-1].replace("3,3,0,0,0,0,2,1,0", "3,3,1,0,1,0,2,1,0")
        self.assertRaisesRegex(ValueError, "critical regression", self.audit)

    def test_unexpected_empty_event(self):
        self.rows[-1] = self.rows[-1].replace("3,3,0,0,0,0,2,1,0,3,3", "0,3,3,0,0,0,0,1,0,3,3")
        self.assertRaisesRegex(ValueError, "unexpected emptiness", self.audit)

    def test_replay_missing_resets(self):
        self.t[-1] = self.t[-1].replace(",4,1,64", ",0,1,64")
        self.assertRaises(ValueError, self.time)

    def test_bad_duration(self):
        self.t[-1] = self.t[-1].replace(",1,64", ",1,nan")
        self.assertRaises(ValueError, self.time)

    def test_incomplete_time(self):
        self.t.pop()
        self.assertRaises(ValueError, self.time)


if __name__ == "__main__":
    unittest.main()
