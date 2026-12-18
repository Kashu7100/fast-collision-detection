"""Run after building the CPU library in .build/cpu."""

import unittest
import warnings

import numpy as np

from fast_collision import CollisionDetector, _find_library


class SignedTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _find_library(cpu=True)
        except FileNotFoundError as error:
            raise unittest.SkipTest(str(error)) from error

    def setUp(self):
        self.pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                             [0.1, 0.1, 0.001], [0.5, 0, 0.001], [0.5, 1, 0.001]], dtype=np.float32)
        self.faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)

    def test_original_ids_and_motion(self):
        det = CollisionDetector(self.pos, self.faces, backend="signed-transport")
        self.addCleanup(det.close)
        vt, ee, device_ms = det.detect(self.pos)
        self.assertEqual(device_ms, 0.0)
        self.assertEqual(set(map(tuple, vt)), {(3, 0), (4, 0)})
        self.assertGreater(len(ee), 0)
        self.assertTrue((ee[:, 0] < ee[:, 1]).all())
        self.assertTrue((ee < det.edge_count).all())
        self.assertEqual(det.found_counts(), (len(vt), len(ee)))
        detached = self.pos.copy()
        detached[3:, 2] += 2
        det.detect(detached)
        self.assertEqual(det.found_counts(), (0, 0))
        np.testing.assert_array_equal(det.detect(self.pos)[0], vt)
        det.reset()
        self.assertEqual(det.found_counts(), (0, 0))
        with self.assertRaises(ValueError):
            det.set_backend("bvh8")

    def test_capacity_and_radius(self):
        det = CollisionDetector(self.pos, self.faces, backend="signed-transport", max_vt_pairs=1, max_ee_pairs=1)
        self.addCleanup(det.close)
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            vt, ee, _ = det.detect(self.pos)
            self.assertEqual((len(vt), len(ee)), (1, 1))
            self.assertTrue(all(n > 1 for n in det.found_counts()))
            self.assertTrue(any("capacity exceeded" in str(w.message) for w in log))
        det.detect(self.pos, query_radius=0.0001)
        self.assertEqual(det.found_counts(), (0, 0))


if __name__ == "__main__":
    unittest.main()
