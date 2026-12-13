"""Exercise the world benchmark's audit and timing validation without CUDA."""
import itertools
import tempfile
import unittest
from pathlib import Path

from analyze_worlds import AUDIT, MODES, STEPS, check_audit, check_regressions, summarize


class Worlds(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.p = Path(folder.name) / "data.csv"
        self.t = [
            f"T,{mode},{rep},{t},1,2,3,4,10,135,1"
            for mode, rep, t in itertools.product(MODES, (1, 2), STEPS)
        ]
        self.q = [
            f"Q,{mode},{w},{t},6,5,4,5,5,5,2,2,1,1"
            for mode, w, t in itertools.product(MODES, (0, 33, 63), (6, 17, 24, 29))
        ]
        self.make_audit(2)

    def make_audit(self, length):
        self.length = length
        self.rows = [",".join(AUDIT)]
        for r, t, w, m in itertools.product((0, 3), range(length), range(11), ("direct", "graph", "native")):
            if t >= 24 and (m == "graph" or not (t % 17 == 0 or t == length - 1)):
                continue
            k = (r + w) % 11
            a = int(t % 2 == 0 or k >= 5)
            values = "4,2,1,0,0,0,1,1" if k else "0,0,0,0,0,0,0,0"
            self.rows.append(f"{r},{t},{w},{k},{a},{m},{values}")

    def parse(self):
        self.p.write_text("\n".join(["M,1,2,3,4,5,6,1,12288"] + self.t + self.q))
        return summarize(self.p, 64, 2)

    def audit(self):
        self.p.write_text("\n".join(self.rows))
        return check_audit(self.p, self.length)

    def test_valid(self):
        check_regressions(self.audit() + self.parse())
        self.assertEqual([a["samples"] for a in self.audit()], [44] * 3)
        self.assertEqual([r["wall_us"] for r in self.parse()], [4 / 64] * 6)

    def test_missing_late_sample(self):
        self.q.pop()
        self.assertRaises(ValueError, self.parse)

    def test_duplicate_step(self):
        self.t.append(self.t[-1])
        self.assertRaises(ValueError, self.parse)

    def test_missing_step(self):
        self.t.pop()
        self.assertRaises(ValueError, self.parse)

    def test_permutation_must_keep_reference(self):
        self.rows[-1] = self.rows[-1][:-1] + "2"
        self.assertRaises(ValueError, self.audit)

    def test_critical_cannot_exceed_total_misses(self):
        self.q[-1] = self.q[-1].replace(",1,1", ",0,1")
        self.assertRaises(ValueError, self.parse)

    def test_nonfinite(self):
        self.t[0] = self.t[0].replace(",4,10,", ",nan,10,")
        self.assertRaises(ValueError, self.parse)

    def test_inconsistent_cycle(self):
        self.t[1] = self.t[1].replace("135", "125")
        self.assertRaises(ValueError, self.parse)

    def test_cycle_too_short(self):
        self.t = [line.replace(",135,", ",129,") for line in self.t]
        self.assertRaises(ValueError, self.parse)

    def test_submission_plus_wait_exceeds_wall(self):
        self.t[0] = self.t[0].replace(",4,10,", ",2,10,")
        self.assertRaises(ValueError, self.parse)

    def test_duplicate_metadata(self):
        self.t.append("M,1,2,3,4,5,6,1,12288")
        self.assertRaises(ValueError, self.parse)

    def test_sparse_audit(self):
        self.make_audit(36)
        self.assertEqual([a["samples"] for a in self.audit()], [572, 528, 572])
        self.rows = [r for r in self.rows if not r.startswith("3,34,10,")]
        self.assertRaises(ValueError, self.audit)

    def test_changed_reference(self):
        self.q[-1] = self.q[-1][:-1] + "2"
        self.assertRaises(ValueError, self.parse)

    def test_misses_do_not_cancel(self):
        self.q[-1] = self.q[-1].replace(",2,2,1,1", ",1,2,1,1")
        self.q[0] = self.q[0].replace(",2,2,1,1", ",1,2,1,1")
        r = self.parse()[-1]
        self.assertRaisesRegex(ValueError, "additional critical", check_regressions, [r])
        self.assertEqual((r["critical_lost"], r["critical_gained"]), (1, 1))

    def test_invalid_hit_count(self):
        self.q[0] = self.q[0].replace(",6,5,4,", ",2,5,4,")
        self.assertRaises(ValueError, self.parse)

    def test_wrong_trajectory(self):
        self.rows[1] = self.rows[1].replace("0,0,0,0,", "0,0,0,1,", 1)
        self.assertRaises(ValueError, self.audit)

    def test_wrong_refresh(self):
        self.rows[1] = self.rows[1].replace("1,direct", "0,direct")
        self.assertRaises(ValueError, self.audit)

    def test_contaminated_empty_world(self):
        self.rows[1] = self.rows[1].replace("direct,0", "direct,1")
        self.assertRaises(ValueError, self.audit)

    def test_incomplete_permutation(self):
        self.rows.pop()
        self.assertRaises(ValueError, self.audit)


if __name__ == "__main__":
    unittest.main()
