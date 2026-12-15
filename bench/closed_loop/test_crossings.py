"""Run with python bench/closed_loop/test_crossings.py. No detector build required."""

import unittest
from types import SimpleNamespace

import warp as wp

from closed_loop import PenetrationCounter, _strict_crossing

# Fine crumple, 180 x 180, substep 3. The projections on (-1, 1, 1)
# separate this edge and triangle, yet float64 sign tests can report a hit.
FINE = [
    [-0.018435753881931305, 0.0008183724130503833, 0.3714308738708496],
    [-0.02178770862519741, 0.0005845517734996974, 0.3680870831012726],
    [-0.018435753881931305, 0.0003507311921566725, 0.36474329233169556],
    [-0.0150837991386652, 0.00035073122126050293, 0.36474329233169556],
    [-0.0150837991386652, 0.0005845518317073584, 0.3680870831012726],
]
# First frame of the sliver crumple. The separating axis is (-1, -1, 1).
SLIVER = [
    [0.45438718795776367, 0.002449315506964922, 0.7835286855697632],
    [0.45090529322624207, 0.0014695895370095968, 0.7695179581642151],
    [0.45438718795776367, 0.0004898637998849154, 0.755507230758667],
    [0.4578690826892853, 0.0004898639163002372, 0.755507230758667],
    [0.4578690826892853, 0.0014695897698402405, 0.7695179581642151],
]
TRI = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]


def counter(device, n):
    model = SimpleNamespace(
        device=device,
        edge_count=n,
        tri_count=1,
        edge_indices=wp.array([[-1, -1, 2 * i, 2 * i + 1] for i in range(n)], dtype=int, device=device),
        tri_indices=wp.array([[2 * n, 2 * n + 1, 2 * n + 2]], dtype=int, device=device),
    )
    return PenetrationCounter(model)


class CrossingTest(unittest.TestCase):
    def test_strict_signs(self):
        self.assertFalse(_strict_crossing(FINE))
        self.assertFalse(_strict_crossing(SLIVER))
        self.assertFalse(_strict_crossing([[0.25, 0.25, 0], [0.25, 0.25, 1]] + TRI))
        self.assertFalse(_strict_crossing([[0.5, 0.5, -1], [0.5, 0.5, 1]] + TRI))
        self.assertFalse(_strict_crossing([[0.75, 0.75, -1], [0.75, 0.75, 1]] + TRI))
        self.assertTrue(_strict_crossing([[0.25, 0.25, 1], [0.25, 0.25, -1]] + TRI[::-1]))

    def test_counter(self):
        for device in wp.get_devices():
            with self.subTest(device=str(device)):
                count = counter(device, 1)
                for witness in (FINE, SLIVER):
                    self.assertEqual(count(wp.array(witness, dtype=wp.vec3, device=device)), 0)
                # No distance tolerance. A shallow interior crossing still counts.
                h = 2.0**-60
                edge = [[0.15, 0.25, -h], [0.35, 0.25, h]]
                self.assertEqual(count(wp.array(edge + TRI, dtype=wp.vec3, device=device)), 1)

                count = counter(device, 65)
                self.assertEqual(count(wp.array(edge * 65 + TRI, dtype=wp.vec3, device=device)), 65)
                miss = [[0.75, 0.75, -1], [0.75, 0.75, 1]]
                self.assertEqual(count(wp.array(edge + miss * 64 + TRI, dtype=wp.vec3, device=device)), 1)
                self.assertEqual(count(wp.array(miss * 65 + TRI, dtype=wp.vec3, device=device)), 0)


if __name__ == "__main__":
    unittest.main()
