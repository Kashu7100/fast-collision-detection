"""Exercise both Warp implementations at both widths, including graph reuse."""

import numpy as np
import pytest
import warp as wp

from fast_collision_warp import WarpCollisionDetector
from meshlet_knn_warp import WarpMeshletCollisionDetector


def layers(n=12):
    points = np.tile(np.array([[0, 0, 0], [.003, 0, 0], [0, .003, 0]], np.float32), (n, 1))
    points[:, 2] = np.repeat(np.arange(n) * .0002, 3)
    return points, np.arange(3 * n, dtype=np.int32).reshape(-1, 3)


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
def test_invalid_k(detector):
    with pytest.raises(ValueError, match="top_k"):
        detector(*layers(), top_k=6)


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
@pytest.mark.parametrize("k", [4, 8])
def test_cache_width(detector, k):
    d = detector(*layers(), top_k=k)
    d.encode(d.positions)
    wp.synchronize()
    d.reset()
    with wp.ScopedCapture() as capture:
        d.encode(d.positions)
    peak = np.zeros(2, int)
    for _ in range(16):
        wp.capture_launch(capture.graph)
        for i, pairs in enumerate(d.pairs()):
            assert len(np.unique(pairs, axis=0)) == len(pairs)
            x, y = pairs.T
            if i:
                assert np.all(x < y)
            else:
                assert np.all(x // 3 != y)
            peak[i] = max(peak[i], np.bincount(x).max(initial=0))
    np.testing.assert_array_equal(peak, [k, k])


def test_meshlet_k8_discovery_block_equivalence():
    # Multiple full blocks and a partial tail. Many equal-distance candidates
    # make ordering differences in the saved rows visible on reuse.
    points, faces = layers(13)
    points[:, 2] = np.round(points[:, 2], 3)
    d = WarpMeshletCollisionDetector(points, faces, top_k=8, stride=3)
    results = []
    for width in (8, 32):
        d._vt_block = width
        d.reset()
        rows = []
        for _ in range(4):
            vt, ee = d.detect(points)
            # Block reservations may change the global compact output order.
            for pairs in (vt, ee):
                rows.append(pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))])
            rows.extend((d.vt_prev.numpy(), d.ee_prev.numpy(), d.ee_rev.numpy()))
        results.append(rows)
    for small, full in zip(*results):
        np.testing.assert_array_equal(small, full)


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
def test_stride_and_radius(detector):
    points, faces = layers(2)
    with pytest.raises(ValueError, match="stride"):
        detector(points, faces, stride=0)
    d = detector(points, faces, stride=3)
    for expected in (True, False, False, True):
        d.encode(d.positions)
        discovery = d.hash_counts.numpy().sum() if hasattr(d, "hash_counts") else d.state.numpy()[2]
        assert bool(discovery) == expected
    assert all(len(p) == 0 for p in d.detect(points, .0001))
    assert all(len(p) > 0 for p in d.detect(points))


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
@pytest.mark.parametrize("gap", [.001, .004])
def test_ninth_neighbor(detector, gap):
    # Vertex 9 is adjacent to 0, but outside its eight propagation probes.
    points = np.array([[0, 0, 0]] + [[.1, .01*i, 0] for i in range(1, 9)]
                      + [[0, 0, gap], [.01, 0, gap], [0, .01, gap]], np.float32)
    faces = np.array([[0, i, i+1] for i in range(1, 9)] + [[9, 10, 11]], np.int32)
    d = detector(points, faces)
    vt, _ = d.detect(points)
    assert bool(np.any((vt[:, 0] == 0) & (vt[:, 1] == 8))) == (gap < .0024)


@pytest.mark.parametrize("k", [4, 8])
def test_frontier(k):
    d = WarpCollisionDetector(*layers(), top_k=k, frontier=True)
    for _ in range(3):
        _, ee = d.detect(layers()[0])
        assert np.all(ee[:, 0] < ee[:, 1])
        assert np.bincount(ee[:, 0]).max() == k
        assert len(np.unique(ee, axis=0)) == len(ee)


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_spatial_recovery(k):
    # Two edges cross away from either endpoint in the current frame.
    p = np.array([[-1, 0, 0], [1, 0, 0], [-1, -.1, 0],
                  [0, -1, .001], [0, 1, .001], [.1, -1, .001]], np.float32)
    f = np.arange(6, dtype=np.int32).reshape(-1, 3)
    d = WarpMeshletCollisionDetector(p * .001, f, top_k=k, stride=3, high_recall=True)
    for expected in (1, 0, 0, 1):
        _, ee = d.detect(p)
        assert d.state.numpy()[2] == expected
        assert np.any((ee[:, 0] == 0) & (ee[:, 1] == 3))
        assert len(np.unique(ee, axis=0)) == len(ee)


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_direct_spatial_graph_reset(k):
    # Cold mid-edge crossing has no endpoint VT seed. Replaying the same
    # captured graph must retain canonical ownership after a reset.
    current = np.array([[-1, 0, 0], [1, 0, 0], [-1, -.1, 0],
                        [0, -1, .001], [0, 1, .001], [.1, -1, .001]], np.float32)
    faces = np.arange(6, dtype=np.int32).reshape(-1, 3)
    detector = WarpMeshletCollisionDetector(current * .001, faces, top_k=k,
                                            stride=3, spatial_discovery=True)
    assert detector.spatial_discovery and detector.high_recall
    frame = wp.array(current, dtype=wp.vec3, device=detector.device)
    detector.encode(frame)
    wp.synchronize()
    detector.reset()
    with wp.ScopedCapture() as capture:
        detector.encode(frame)
    for _ in range(2):
        detector.reset()
        for step in range(4):
            wp.capture_launch(capture.graph)
            _, ee = detector.pairs()
            assert detector.state.numpy()[2] == (1 if step in (0, 3) else 0)
            assert np.any((ee[:, 0] == 0) & (ee[:, 1] == 3))
            assert np.all(ee[:, 0] < ee[:, 1])
            assert len(np.unique(ee, axis=0)) == len(ee)


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_direct_spatial_closing_fold(k):
    # No endpoint VT seed. Each increment is below r/8 and the entire
    # approach finishes before the next scheduled discovery.
    points = np.array([[-1, 0, 0], [1, 0, 0], [-1, -.1, 0],
                       [0, -1, .013], [0, 1, .013], [.1, -1, .013]], np.float32)
    faces = np.arange(6, dtype=np.int32).reshape(-1, 3)
    detector = WarpMeshletCollisionDetector(points * .001, faces, top_k=k,
                                            stride=64, spatial_discovery=True)
    for step in range(31):
        points[3:, 2] = .013 - .0004 * step
        detector.detect(points)
        _, ee = detector.pairs()
        if step == 0:
            assert len(ee) == 0
        if step == 1:
            assert detector.state.numpy()[2] == 0
        if step == 3:
            assert detector.state.numpy()[2] == 1
        if step == 30:
            assert np.any((ee[:, 0] == 0) & (ee[:, 1] == 3))


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_direct_spatial_partial_block_refit(k):
    points, faces = layers(90)  # 270 edges: complete + partial 256-edge blocks.
    detector = WarpMeshletCollisionDetector(points, faces, top_k=k, spatial_discovery=True)
    moved = points.copy()
    moved[-3:, 0] += .04
    detector.detect(moved)
    boxes = detector.spatial_boxes
    order = boxes.order.numpy()
    endpoints = moved[detector.edges[order]]
    np.testing.assert_allclose(boxes.edge_lo.numpy(), endpoints.min(axis=1))
    np.testing.assert_allclose(boxes.edge_hi.numpy(), endpoints.max(axis=1))
    width = 8
    assert detector.spatial_leaf_width == width
    assert detector.spatial_leaf_count == (len(order) + width - 1) // width
    for leaf in range(detector.spatial_leaf_count):
        selected = slice(width * leaf, min(width * (leaf + 1), len(order)))
        np.testing.assert_allclose(boxes.leaf_lo.numpy()[leaf], endpoints[selected].min(axis=(0, 1)))
        np.testing.assert_allclose(boxes.leaf_hi.numpy()[leaf], endpoints[selected].max(axis=(0, 1)))
        assert boxes.leaf_max.numpy()[leaf] == order[selected].max()
    blocks = np.arange(0, len(order), 256)
    np.testing.assert_allclose(boxes.block_lo.numpy(), np.minimum.reduceat(endpoints.min(axis=1), blocks))
    np.testing.assert_allclose(boxes.block_hi.numpy(), np.maximum.reduceat(endpoints.max(axis=1), blocks))
    np.testing.assert_array_equal(boxes.block_max.numpy(), np.maximum.reduceat(order, blocks))
    # K=8 refits four 64-edge subgroups per full block and one tail here.
    assert detector.sub_count == (5 if k == 8 else 0)
    if k == 8:
        starts = np.arange(0, len(order), 64)
        np.testing.assert_allclose(boxes.group_lo.numpy(), np.minimum.reduceat(endpoints.min(axis=1), starts))
        np.testing.assert_allclose(boxes.group_hi.numpy(), np.maximum.reduceat(endpoints.max(axis=1), starts))
        np.testing.assert_array_equal(boxes.group_max.numpy(), np.maximum.reduceat(order, starts))


def test_meshlet_direct_spatial_relative_refresh():
    points, faces = layers(2)
    spatial = WarpMeshletCollisionDetector(points, faces, spatial_discovery=True)
    standard = WarpMeshletCollisionDetector(points, faces)
    spatial.detect(points)
    standard.detect(points)
    moved = points.copy()
    moved[3:, 2] += .001  # Above r/8, below the existing absolute CFL threshold.
    spatial.detect(moved)
    standard.detect(moved)
    assert spatial.state.numpy()[2] == 1
    assert standard.state.numpy()[2] == 0
    spatial.detect(moved)
    assert spatial.state.numpy()[2] == 0


@pytest.mark.parametrize("blockers", [4, 7])
def test_meshlet_upper_vt_seeds_ee(blockers):
    # As in #211, the closer faces all have edge IDs below the query.
    # The only eligible crossing edge is on the fifth or eighth face.
    points = [(x, y, .002 + .0005 * i) for i in range(blockers)
              for x, y in [(-.006, -.006), (.006, -.006), (0, .008)]]
    points += [(0, -.003, 0), (0, .003, 0), (0, 0, -.008),
               (-.0085, 0, .0065), (.0085, 0, .0065), (0, .008, .0135)]
    points = np.array(points, np.float32)
    faces = np.arange(len(points), dtype=np.int32).reshape(-1, 3)
    d = WarpMeshletCollisionDetector(points, faces, query_radius=.01, top_k=8)
    q = 3 * blockers
    for discovery in (1, 0):
        # Isolate VT seeding from all previous EE and reverse hints.
        d.ee_prev.fill_(-1)
        d.ee_rev.fill_(-1)
        vt, ee = d.detect(points)
        assert d.state.numpy()[2] == discovery
        assert vt[vt[:, 0] == q, 1].tolist()[-1] == blockers + 1
        assert np.count_nonzero((ee[:, 0] == q) & (ee[:, 1] == q + 3)) == 1


def test_meshlet_upper_vt_survivor_expansion():
    # Expanding the first seed inserts face 9 and evicts the eighth seed.
    # Its neighbor (face 10) must still be visited using the original snapshot.
    points, faces = layers(9)
    points = np.vstack((points, np.array([[0, 0, .0001], [0, 0, .00015]], np.float32)))
    faces = np.vstack((faces, np.array([[3, 4, 27], [24, 25, 28]], np.int32)))
    d = WarpMeshletCollisionDetector(points, faces, top_k=8)
    d.detect(points)
    old = np.full_like(d.vt_prev.numpy(), -1)
    to_slot = np.argsort(d.slot_faces.numpy()[:, 3])
    old[0, 0] = to_slot[1:9]
    d.vt_prev.assign(old)
    vt, _ = d.detect(points)
    assert d.state.numpy()[2] == 0
    assert set(vt[vt[:, 0] == 0, 1]) == {1, 2, 3, 4, 5, 6, 9, 10}


def test_retained_width():
    with pytest.raises(ValueError, match="top_k=8"):
        WarpCollisionDetector(*layers(), retain_vt_candidates=True)
    assert WarpCollisionDetector(*layers(), top_k=8)._retained_vt is None


@pytest.mark.parametrize("options", [{}, {"frontier": True}, {"merged_expansion": False}])
def test_retained_candidates(options):
    points, faces = layers()
    d = WarpCollisionDetector(points, faces, top_k=8, stride=8, retain_vt_candidates=True, **options)
    d.encode(d.positions)
    wp.synchronize()
    with wp.ScopedCapture() as capture:
        d.encode(d.positions)

    # Force a crowded row without relying on hash insertion order. Each lane
    # sees the eight common seeds and a closer private proposal.
    d.reset()
    d.encode(d.positions)
    d.vertex_reverse.fill_(-1)
    previous = np.full_like(d.previous_vt.numpy(), -1)
    previous[0, 0] = np.arange(4, 12)
    d.previous_vt.assign(previous)
    proposals = np.full_like(d._retained_vt.numpy(), -1)
    proposals[0, :4] = [1, 2, 3, 1]
    d._retained_vt.assign(proposals)
    wp.capture_launch(capture.graph)
    vt, ee = d.pairs()
    np.testing.assert_array_equal(np.sort(vt[vt[:, 0] == 0, 1]), np.arange(1, 9))
    assert set(d._retained_vt.numpy()[0]) == {9, 10}
    for pairs in (vt, ee):
        assert len(np.unique(pairs, axis=0)) == len(pairs)
        assert np.bincount(pairs[:, 0]).max(initial=0) <= 8

    # Remove all other paths to the saved targets. Moving layer 10 just
    # outside the new row's reach must leave only layer 9, once.
    d.vertex_reverse.fill_(-1)
    d.previous_vt.fill_(-1)
    points[30:33, 2] += .1
    d.positions.assign(points)
    d.last_positions.assign(points)  # Suppress a spatial rebuild for this isolated test.
    wp.capture_launch(capture.graph)
    vt, _ = d.pairs()
    assert d.hash_counts.numpy().sum() == 0
    assert vt[vt[:, 0] == 0, 1].tolist() == [9]
    assert np.all(d._retained_vt.numpy()[0] == -1)
    d._retained_vt.assign(proposals)
    d.reset()
    assert np.all(d._retained_vt.numpy() == -1)


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_mask_boundaries(k):
    # Keep the rest order fixed, then move the last face of the first
    # superbox and the only face of the next one into the query radius.
    points, faces = layers(1025)
    d = WarpMeshletCollisionDetector(points, faces, top_k=k, high_recall=True)
    order = d.slot_faces.numpy()[:, 3]
    query, last, tail = order[[0, 1023, 1024]]
    points[:, 2] = 1.0
    points[faces[query], 2] = 0.0
    points[faces[last], 2] = .001
    points[faces[tail], 2] = .003
    vt, ee = d.detect(points)
    for vertex in faces[query]:
        assert set(vt[vt[:, 0] == vertex, 1]) == {last, tail}
    assert len(np.unique(ee, axis=0)) == len(ee)


@pytest.mark.parametrize("k", [4, 8])
@pytest.mark.parametrize("n, blocks, groups", [
    (10837, 127, 0),   # 32511 edges, just below the group threshold.
    (10838, 128, 16),
    (10926, 129, 17),  # Only ten edges in the last group.
])
def test_meshlet_direct_spatial_group_graph_reset(k, n, blocks, groups):
    # Keep the grid sparse and put the last triangle at the end of Morton order.
    grid = np.arange(n)
    rest = np.tile(np.array([[0, 0, 0], [.003, 0, 0], [0, .003, 0]], np.float32), (n, 1))
    rest[:, 0] += np.repeat(grid % 128, 3) * .05
    rest[:, 1] += np.repeat(grid // 128, 3) * .05
    rest[-3:, 2] = 1.
    faces = np.arange(3 * n, dtype=np.int32).reshape(-1, 3)
    detector = WarpMeshletCollisionDetector(rest, faces, top_k=k, stride=3, spatial_discovery=True)
    assert detector.spatial_block_count == blocks
    assert detector.spatial_group_count == groups
    assert detector.sub_count == ((3 * n + 63) // 64 if k == 8 and not groups else 0)
    assert detector.spatial_leaf_width == (16 if groups else 8)
    boxes = detector.spatial_boxes
    order = boxes.order.numpy()
    tail = 3 * (n - 1)
    assert tail in order[-3:]

    # Cross the first and last triangles away from all other edges and VT seeds.
    crossed = rest.copy()
    crossed[:3] = [[-.12, 0, 0], [-.08, 0, 0], [-.12, -.003, 0]]
    crossed[-3:] = [[-.1, -.02, .001], [-.1, .02, .001], [-.097, -.02, .001]]
    frame = wp.array(rest, dtype=wp.vec3, device=detector.device)
    detector.encode(frame)
    wp.synchronize()
    detector.reset()
    with wp.ScopedCapture() as capture:
        detector.encode(frame)

    for points, hit in ((crossed, True), (rest, False), (crossed, True)):
        detector.reset()
        frame.assign(points)
        for step in range(4):
            wp.capture_launch(capture.graph)
            _, ee = detector.pairs()
            assert detector.state.numpy()[2] == (1 if step in (0, 3) else 0)
            assert np.count_nonzero((ee[:, 0] == 0) & (ee[:, 1] == tail)) == int(hit)
            assert np.all(ee[:, 0] < ee[:, 1])
            assert len(np.unique(ee, axis=0)) == len(ee)

            if groups and step == 0:
                starts = np.arange(0, len(order), 8 * 256)
                endpoints = points[detector.edges[order]]
                lo = np.minimum.reduceat(endpoints.min(axis=1), starts, axis=0)
                hi = np.maximum.reduceat(endpoints.max(axis=1), starts, axis=0)
                np.testing.assert_allclose(boxes.group_lo.numpy(), lo)
                np.testing.assert_allclose(boxes.group_hi.numpy(), hi)
                np.testing.assert_array_equal(boxes.group_max.numpy(), np.maximum.reduceat(order, starts))


@pytest.mark.parametrize("k", [4, 8])
def test_meshlet_direct_spatial_last_leaf_bit(k):
    # Pick the final Morton slot so the crossing requires the highest
    # mask bit even though the block has only 255 edges.
    rest, faces = layers(85)
    rest[:, 2] = np.repeat(np.arange(85, dtype=np.float32) * .04, 3)
    d = WarpMeshletCollisionDetector(rest, faces, top_k=k, spatial_discovery=True)
    assert d.spatial_leaf_count == 32
    tail = int(d.spatial_boxes.order.numpy()[-1])
    a, b = d.edges[tail]
    assert a // 3 == b // 3 and a // 3 != 0
    crossed = rest.copy()
    crossed[:3] = [[-.02, 0, 0], [.02, 0, 0], [-.02, -.003, 0]]
    third = next(v for v in faces[a // 3] if v != a and v != b)
    crossed[[a, b, third]] = [[0, -.02, .001], [0, .02, .001], [.003, -.02, .001]]
    _, ee = d.detect(crossed)
    assert np.count_nonzero((ee[:, 0] == 0) & (ee[:, 1] == tail)) == 1


def test_spatial_k8_compact_vt_rows():
    # The isolated triangle emits nothing. The other vertices can fill
    # their rows, including vertices in the last partial warp.
    points, faces = layers(13)
    points[:3, 2] = 1.0
    d = WarpMeshletCollisionDetector(points, faces, top_k=8, stride=3, spatial_discovery=True)
    face_ids = d.slot_faces.numpy()[:, 3]
    for phase in (0, 1):
        vt, _ = d.detect(points)
        history = d.vt_prev.numpy()[phase, :len(points)]
        owners, slots = np.nonzero(history >= 0)
        sizes = np.bincount(owners, minlength=len(points))
        assert sizes[:3].sum() == 0 and sizes[-1] == 8
        expected = np.column_stack((owners, face_ids[history[owners, slots]]))
        np.testing.assert_array_equal(vt[np.argsort(vt[:, 0], kind="stable")], expected)


def test_spatial_k8_compact_ee_rows():
    # 39 edges leave a partial warp. Empty and full queries share the
    # output buffer, and the reservation order between queries can vary.
    points, faces = layers(13)
    d = WarpMeshletCollisionDetector(points, faces, top_k=8, stride=1, spatial_discovery=True)
    for phase in (0, 1):
        _, ee = d.detect(points)
        history = d.ee_prev.numpy()[phase]
        owners, slots = np.nonzero(history >= 0)
        sizes = np.bincount(owners, minlength=d.edge_count)
        assert sizes.min() == 0 and sizes.max() == 8
        expected = np.column_stack((owners, history[owners, slots]))
        np.testing.assert_array_equal(ee[np.argsort(ee[:, 0], kind="stable")], expected)


def test_spatial_k8_mask_rechecks_tightened_cutoff():
    # All nine candidate faces pass the initial mask. The first seven
    # are closer, then two coplanar faces tie for the final slot.
    points, faces = layers(10)
    detector = WarpMeshletCollisionDetector(points, faces, top_k=8, spatial_discovery=True)
    order = detector.slot_faces.numpy()[:, 3]
    positions = points.copy()
    for slot, face in enumerate(order[:9]):
        # A power-of-two side gives an exact projection for slot 7.
        # For slot 8, FP32 can round the squared distance one ULP
        # below its box distance, which equals the tightened cutoff.
        side = 1.0 / 256 if slot == 7 else .003
        z = .00025 * (slot + 1) if slot < 7 else 0.0
        positions[faces[face]] = [[0, 0, z], [side, 0, z], [0, side, z]]
    query = faces[order[9], 0]
    positions[query] = [.00075, .00075, .003]
    vt, _ = detector.detect(positions)
    np.testing.assert_array_equal(np.sort(vt[vt[:, 0] == query, 1]), np.sort(order[:8]))


@pytest.mark.parametrize("n", [32, 33, 63, 64, 65])
def test_spatial_k8_vt_mask_boundaries(n):
    # Put the only nearby faces in the high bit of the first mask
    # and the final valid slot, including a one-face tail.
    rest, faces = layers(n)
    d = WarpMeshletCollisionDetector(rest, faces, top_k=8, spatial_discovery=True)
    assert d.sub_count and not d.virt_count
    order = d.slot_faces.numpy()[:, 3]
    query = faces[order[0], 0]
    selected = order[np.unique([31, n - 1])]
    points = rest.copy()
    points[:, 2] = 1.0
    points[faces[order[0]], 2] = 0.0
    points[faces[selected], 2] = .001
    for _ in range(2):
        vt, _ = d.detect(points)
        np.testing.assert_array_equal(np.sort(vt[vt[:, 0] == query, 1]), np.sort(selected))
