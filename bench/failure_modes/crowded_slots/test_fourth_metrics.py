"""Run with python bench/failure_modes/crowded_slots/test_fourth_metrics.py. NumPy only."""

import unittest

import numpy as np

from fourth_metrics import boundary_vertices, exterior_coverage, sweep_counts
from verify import crossings


class BoundaryTests(unittest.TestCase):
    def test_fan_and_closed_component(self):
        # A four-triangle fan, a closed tetrahedron and an isolated vertex.
        faces = np.array([[0, 1, 2], [0, 3, 2], [0, 3, 4], [0, 4, 1],
                          [5, 6, 7], [5, 7, 8], [5, 8, 6], [6, 7, 8]])
        np.testing.assert_array_equal(boundary_vertices(faces, 10), [0, 1, 1, 1, 1, 0, 0, 0, 0, 0])


class FinalIntervalTests(unittest.TestCase):
    faces = np.arange(6).reshape(2, 3)
    edges = np.array([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]])
    outer = np.array([[-2., -1., 0.], [2., -1., 0.], [0., 2., 0.]])

    def through(self, moving):
        a = np.vstack((self.outer, moving - [0, 0, 1]))
        b = np.vstack((self.outer, moving + [0, 0, 1]))
        for pose in (a, b):
            self.assertFalse(crossings(pose, self.edges, self.faces))
        return a, b

    def test_final_only_and_query_only(self):
        a, b = self.through(self.outer / 4)
        self.assertEqual(sweep_counts([a, a], b, self.faces, self.edges, 3),
                         dict(swept_vt=0, swept_ee=0, final_swept_vt=3, final_swept_ee=0))
        self.assertEqual(sweep_counts([a, b], b, self.faces, self.edges, 3),
                         dict(swept_vt=3, swept_ee=0, final_swept_vt=0, final_swept_ee=0))

    def test_final_edge_crossings_without_vertex_crossings(self):
        a, b = self.through(-self.outer)
        self.assertEqual(sweep_counts([a, a], b, self.faces, self.edges, 3),
                         dict(swept_vt=0, swept_ee=0, final_swept_vt=0, final_swept_ee=6))


class CoverageTests(unittest.TestCase):
    # Vertex zero faces two parallel triangles on one other component.
    tri = np.array([[-.01, -.01, 0.], [.01, -.01, 0.], [0., .01, 0.]])
    faces = np.array([[1, 2, 3], [4, 5, 6]])
    edges = np.array([[1, 2], [2, 3], [3, 1], [3, 4], [4, 5], [5, 6], [6, 4]])

    def score(self, targets, near=.003, far=.006, before=None):
        q = np.vstack((np.zeros(3), self.tri + [0, 0, near], self.tri + [0, 0, far]))
        return exterior_coverage(q, q, self.faces, self.edges, .0075, np.zeros(len(targets), dtype=int),
                                 np.array(targets, dtype=int), before)

    def test_any_is_not_nearest(self):
        row = self.score([1])
        self.assertEqual(row["eligible_vertices"], 1)
        self.assertEqual(row["any_exterior"], 1)
        self.assertEqual(row["nearest_exterior"], 0)
        self.assertEqual(self.score([0, 1])["any_exterior"], 1)
        edited = self.score([0], before=np.array([1]))
        self.assertEqual(edited["nearest_exterior"], 1)
        self.assertEqual(edited["before_edit"], dict(any_exterior=1, nearest_exterior=0))

    def test_missing_row_and_strict_radii(self):
        empty = self.score([])
        self.assertEqual(empty["eligible_vertices"], 1)
        self.assertEqual(empty["any_exterior"], 0)
        self.assertEqual(self.score([1], far=.0075)["any_exterior"], 0)
        self.assertEqual(self.score([0], near=.00375)["eligible_vertices"], 0)

    def test_nearest_tolerance_is_in_metres(self):
        self.assertEqual(self.score([1], far=.003 + 9e-9)["nearest_exterior"], 1)
        self.assertEqual(self.score([1], far=.003 + 11e-9)["nearest_exterior"], 0)

    def test_same_component_rest_and_crease_filters(self):
        # Joining the vertex to one corner makes the triangle a one-ring neighbor.
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 1]])

        def check(rest_height, height):
            rest = np.vstack((np.zeros(3), self.tri + [0, 0, rest_height]))
            q = np.vstack((np.zeros(3), self.tri + [0, 0, height]))
            return exterior_coverage(q, rest, self.faces[:1], edges, .0075, np.array([0]), np.array([0]))

        self.assertEqual(check(.004, .002)["eligible_vertices"], 0)
        self.assertEqual(check(.010, .003)["eligible_vertices"], 0)
        self.assertEqual(check(.010, .002)["nearest_exterior"], 1)


if __name__ == "__main__":
    unittest.main()
