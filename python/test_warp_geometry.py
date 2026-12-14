"""Check GPU distance primitives against independent double-precision geometry."""

import numpy as np
import pytest
import warp as wp

from warp_geometry import edge_distance_squared, triangle_distance_squared
from meshlet_knn_warp import ms_near_edge_distance


@wp.kernel
def distance_kernel(points: wp.array2d[wp.vec3], triangle: wp.array[float], edge: wp.array[float]):
    index = wp.tid()
    p, q, a, b = points[index, 0], points[index, 1], points[index, 2], points[index, 3]
    triangle[index] = triangle_distance_squared(p, q, a, b)
    edge[index] = edge_distance_squared(p, q, a, b)


@wp.kernel
def near_edge_kernel(points: wp.array2d[wp.vec3], distances: wp.array[float]):
    index = wp.tid()
    distances[index] = ms_near_edge_distance(
        points[index, 0], points[index, 1], points[index, 2], points[index, 3]
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tight_edge_ranking(device):
    # Interior crossing, opposing overlapping edges, endpoint contact, and a
    # degenerate candidate. The first two pairs must retain their gap order.
    pairs = np.array([
        [[-.01, 0, 0], [.01, 0, 0], [0, -.01, .00002], [0, .01, .00002]],
        [[-.01, 0, 0], [.01, 0, 0], [0, -.01, .00003], [0, .01, .00003]],
        [[-.01, 0, 0], [.01, .001, 0], [.01, .001, .00002], [-.01, 0, .00002]],
        [[-.01, 0, 0], [.01, .001, 0], [.01, .001, .00003], [-.01, 0, .00003]],
        [[0, 0, 0], [.01, 0, 0], [.0101, 0, .00002], [.02, 0, .00002]],
        [[0, 0, 0], [.01, 0, 0], [0, 0, .00002], [0, 0, .00002]],
    ], dtype=np.float32)
    distances = wp.empty(len(pairs), dtype=float, device=device)
    wp.launch(near_edge_kernel, len(pairs),
              [wp.array(pairs, dtype=wp.vec3, device=device), distances], device=device)
    actual = distances.numpy()
    expected = np.array([edge_reference(*pair) for pair in pairs.astype(np.float64)])
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=2e-11)
    assert actual[0] < actual[1]
    assert actual[2] < actual[3]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_spatial_gap_near_second_endpoint(device):
    # Subtracting the far endpoint in the cross product loses the tiny
    # perpendicular separation that determines the last Top-K slot.
    pair = np.array([[1, 1, 0], [0, 0, 0], [1e-5, 1.01e-5, 1e-8], [1e-5, 1.01e-5, 1]], np.float32)
    variants = np.stack([pair, pair[[1, 0, 2, 3]], pair[[0, 1, 3, 2]]])
    distances = wp.empty(len(variants), dtype=float, device=device)
    wp.launch(near_edge_kernel, len(variants),
              [wp.array(variants, dtype=wp.vec3, device=device), distances], device=device)
    np.testing.assert_allclose(distances.numpy(), edge_reference(*pair.astype(np.float64)), rtol=1e-5, atol=0)


def point_segment(point, start, end):
    direction = end - start
    denominator = direction @ direction
    parameter = np.clip((point - start) @ direction / denominator, 0, 1) if denominator else 0
    return np.sum((point - start - parameter * direction) ** 2)


def triangle_reference(point, a, b, c):
    edges = np.column_stack((b - a, c - a))
    parameters, _, rank, _ = np.linalg.lstsq(edges, point - a, rcond=None)
    distances = [point_segment(point, a, b), point_segment(point, b, c), point_segment(point, c, a)]
    if rank == 2 and np.all(parameters >= 0) and parameters.sum() <= 1:
        distances.append(np.sum((point - a - edges @ parameters) ** 2))
    return min(distances)


def edge_reference(p, q, a, b):
    directions = np.column_stack((q - p, a - b))
    parameters, _, rank, _ = np.linalg.lstsq(directions, a - p, rcond=None)
    distances = [point_segment(p, a, b), point_segment(q, a, b), point_segment(a, p, q), point_segment(b, p, q)]
    if rank == 2 and np.all(parameters >= 0) and np.all(parameters <= 1):
        distances.append(np.sum((p - a + directions @ parameters) ** 2))
    return min(distances)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_distance_primitives(device):
    """Match independent references for random, parallel, and degenerate primitives."""
    random = np.random.default_rng(42)
    points = random.normal(size=(1024, 4, 3)).astype(np.float32)
    special = np.array([
        [[0, 0, 1], [0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [[0, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [0.2, 0.001, 0], [0.8, 0.001001, 0]],
    ], dtype=np.float32)
    points = np.concatenate((points, special))
    triangles = wp.empty(len(points), dtype=float, device=device)
    edges = wp.empty_like(triangles)
    wp.launch(distance_kernel, len(points), [wp.array(points, dtype=wp.vec3, device=device), triangles, edges], device=device)
    precise = points.astype(np.float64)
    expected_triangles = np.array([triangle_reference(*row) for row in precise])
    expected_edges = np.array([edge_reference(*row) for row in precise])
    np.testing.assert_allclose(triangles.numpy(), expected_triangles, rtol=3e-5, atol=2e-6)
    np.testing.assert_allclose(edges.numpy(), expected_edges, rtol=3e-5, atol=2e-6)
    np.testing.assert_allclose(triangles.numpy()[-len(special):], expected_triangles[-len(special):], rtol=3e-5, atol=1e-12)
    np.testing.assert_allclose(edges.numpy()[-len(special):], expected_edges[-len(special):], rtol=3e-5, atol=1e-12)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_edge_distance_under_translation(device):
    # Closest projection lies halfway between two representable world
    # coordinates, even though all four input endpoints are representable.
    shift = np.float32(1024)
    gap = np.spacing(shift)
    edges = np.array([[0, 0, 0], [1, 1, 0], [gap, 0, 0], [gap, 0, 1]], np.float32)
    points = wp.array(np.stack([edges, edges + shift]), dtype=wp.vec3, device=device)
    triangles = wp.empty(2, dtype=float, device=device)
    distances = wp.empty_like(triangles)
    wp.launch(distance_kernel, 2, [points, triangles, distances], device=device)
    np.testing.assert_allclose(distances.numpy(), gap * gap / 2, rtol=1e-6, atol=0)
