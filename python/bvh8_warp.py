"""Exhaustive FP32 Top-K search with two refitted, stackless eight-way trees."""
import numpy as np
import warp as wp

from fast_collision_warp import evaluate_edge, evaluate_edge8, evaluate_triangle, evaluate_triangle8
from warp_collision_base import CollisionMesh, Rings, box_distance_squared, load_ring, spatial_order
from warp_geometry import vec8f, vec8i

wp.set_module_options({"enable_backward": False, "fast_math": True})


@wp.struct
class Tree:
    order: wp.array[int]
    levels: wp.array[wp.vec2i]  # (base, width), starting at the primitives
    lower: wp.array[wp.vec3]
    upper: wp.array[wp.vec3]
    max_id: wp.array[int]


@wp.kernel
def refit_leaves(tree: Tree, positions: wp.array[wp.vec3], faces: wp.array[wp.vec3i],
                 edges: wp.array[wp.vec2i], ee: int):
    i = wp.tid()
    target = tree.order[i]
    if ee == 1:
        edge = edges[target]
        a, b = positions[edge[0]], positions[edge[1]]
        tree.lower[i] = wp.min(a, b)
        tree.upper[i] = wp.max(a, b)
    else:
        face = faces[target]
        p, q, r = positions[face[0]], positions[face[1]], positions[face[2]]
        tree.lower[i] = wp.min(p, wp.min(q, r))
        tree.upper[i] = wp.max(p, wp.max(q, r))


@wp.kernel
def refit_level(tree: Tree, base: int, parent: int):
    i = wp.tid()
    start = base + 8 * i
    lo, hi = wp.vec3(tree.lower[start]), wp.vec3(tree.upper[start])
    for child in range(start + 1, wp.min(start + 8, parent)):
        lo = wp.min(lo, tree.lower[child])
        hi = wp.max(hi, tree.upper[child])
    tree.lower[parent + i] = lo
    tree.upper[parent + i] = hi


def make_query(ee, k):
    prev_type = wp.vec4i if k == 4 else vec8i

    @wp.kernel
    def query(tree: Tree, order: wp.array[int], positions: wp.array[wp.vec3],
              faces: wp.array[wp.vec3i], edges: wp.array[wp.vec2i], rings: Rings,
              radius: float, counts: wp.array[int], queries: wp.array[int],
              targets: wp.array[int], unused: wp.array2d[int],
              prev_ids: wp.array[prev_type]):
        tid = wp.tid()
        source = order[tid]
        if wp.static(ee):
            edge = edges[source]
            p, q = positions[edge[0]], positions[edge[1]]
            first, second = load_ring(rings, edge[0]), load_ring(rings, edge[1])
            lo, hi = wp.min(p, q), wp.max(p, q)
        else:
            p = positions[source]
            first = load_ring(rings, source)
            lo, hi = p, p
        if wp.static(k == 4):
            ids, dists = wp.vec4i(-1), wp.vec4(radius * radius)
        else:
            ids, dists = vec8i(-1), vec8f(radius * radius)

        # Warm-start from previous frame's top-K to tighten dists[k - 1] before traversal.
        warm = prev_ids[tid]
        for j in range(wp.static(k)):
            cand = warm[j]
            if cand < 0:
                break
            if wp.static(ee):
                if wp.static(k == 4):
                    ids, dists = evaluate_edge(source, edge, p, q, first, second, cand,
                                               positions, edges, ids, dists, unused, 0, 0, False, 0)
                else:
                    ids, dists = evaluate_edge8(source, edge, p, q, first, second, cand,
                                                positions, edges, ids, dists, unused, 0, 0, False, 0)
            else:
                if wp.static(k == 4):
                    ids, dists = evaluate_triangle(source, p, first, cand, positions, faces, ids, dists)
                else:
                    ids, dists = evaluate_triangle8(source, p, first, cand, positions, faces, ids, dists)

        # Visit eight siblings together. A pending bit at depth d records
        # one intersecting child that has yet to be visited. Int32 capacity
        # bounds the tree to ten internal levels. Two words cover sixteen.
        level = tree.levels.shape[0] - 1
        index = int(0)
        pending = wp.uint64(0)
        high = wp.uint64(0)
        while True:
            if level > 0:
                level -= 1
                index *= 8
                base = tree.levels[level][0] + index
                mask = int(0)
                for lane in range(8):
                    child = base + lane
                    if index + lane < tree.levels[level][1]:
                        if wp.static(ee):
                            if tree.max_id[child] <= source:
                                continue
                        if box_distance_squared(tree.lower[child], tree.upper[child], lo, hi) < dists[k - 1]:
                            mask |= 1 << lane
                high = (high << wp.uint64(8)) | (pending >> wp.uint64(56))
                pending = (pending << wp.uint64(8)) | wp.uint64(mask)
            else:
                candidate = tree.order[index]
                if wp.static(ee):
                    # Canonical EE only. Exact searches need no reverse hints.
                    if wp.static(k == 4):
                        ids, dists = evaluate_edge(source, edge, p, q, first, second, candidate,
                                                   positions, edges, ids, dists, unused, 0, 0, False, 0)
                    else:
                        ids, dists = evaluate_edge8(source, edge, p, q, first, second, candidate,
                                                    positions, edges, ids, dists, unused, 0, 0, False, 0)
                else:
                    if wp.static(k == 4):
                        ids, dists = evaluate_triangle(source, p, first, candidate, positions, faces, ids, dists)
                    else:
                        ids, dists = evaluate_triangle8(source, p, first, candidate, positions, faces, ids, dists)
            if pending == wp.uint64(0) and high == wp.uint64(0):
                break
            while int(pending & wp.uint64(255)) == 0:
                pending = (pending >> wp.uint64(8)) | (high << wp.uint64(56))
                high = high >> wp.uint64(8)
                index = index // 8
                level += 1
            bits = int(pending & wp.uint64(255))
            lane_id = int(0)
            for bit in range(8):
                if bits & (1 << bit):
                    lane_id = bit
            index = (index // 8) * 8 + lane_id
            pending ^= wp.uint64(1 << lane_id)

        prev_ids[tid] = ids
        count = int(0)
        for j in range(wp.static(k)):
            count += int(ids[j] >= 0)
        if count:
            start = wp.atomic_add(counts, wp.static(int(ee)), count)
            for slot in range(count):
                queries[start + slot] = source
                targets[start + slot] = ids[slot]

    return query


class WarpBVH8CollisionDetector(CollisionMesh):
    """Refit every call. No temporal approximation, same ring and Top-K rules as Hash."""

    def __init__(self, rest_positions, faces, query_radius=0.0075, device="cuda", top_k=4):
        super().__init__(rest_positions, faces, query_radius, device, top_k)
        centers = np.asarray(rest_positions, np.float32)[np.asarray(faces)].mean(axis=1)
        face_order = wp.array(spatial_order(centers), dtype=int, device=self.device)
        self.trees = []
        self.unused = wp.empty((0, 0), dtype=int, device=self.device)
        prev_dtype = wp.vec4i if self.top_k == 4 else vec8i
        self.prev_ids = [
            wp.full(len(self.vertex_order), -1, dtype=prev_dtype, device=self.device),
            wp.full(len(self.edge_order), -1, dtype=prev_dtype, device=self.device),
        ]
        for ee, order in enumerate((face_order, self.edge_order)):
            levels = []
            size, width = 0, len(order)
            while True:
                levels.append((size, width))
                size += width
                if width == 1:
                    break
                width = (width + 7) // 8
            max_id_np = np.zeros(size if ee else 1, dtype=np.int32)
            if ee and len(order):
                max_id_np[:len(order)] = order.numpy()
                for i, (parent, w) in enumerate(levels[1:]):
                    base, child_w = levels[i]
                    for j in range(w):
                        s = base + 8 * j
                        e = min(s + 8, base + child_w)
                        max_id_np[parent + j] = max_id_np[s:e].max()
            tree = Tree()
            tree.order = order
            tree.levels = wp.array(levels, dtype=wp.vec2i, device=self.device)
            tree.lower = wp.empty(size, dtype=wp.vec3, device=self.device)
            tree.upper = wp.empty_like(tree.lower)
            tree.max_id = wp.array(max_id_np, dtype=int, device=self.device)
            self.trees.append((tree, levels, make_query(bool(ee), self.top_k)))

    def reset(self):
        self.counts.zero_()
        for prev in self.prev_ids:
            prev.fill_(-1)

    def encode(self, positions, query_radius=None):
        radius = self._validate_positions(positions, query_radius)
        self.counts.zero_()
        buffers = ((self.vertex_order, self.vt_query, self.vt_target),
                   (self.edge_order, self.ee_query, self.ee_target))
        for ee, (tree, levels, query) in enumerate(self.trees):
            wp.launch(refit_leaves, len(tree.order), [tree, positions, self.faces, self.edge_vertices, ee],
                      block_dim=128, device=self.device)
            for i, (parent, width) in enumerate(levels[1:]):
                wp.launch(refit_level, width, [tree, levels[i][0], parent], block_dim=128, device=self.device)
            order, queries, targets = buffers[ee]
            wp.launch(query, len(order), [tree, order, positions, self.faces, self.edge_vertices,
                      self.rings, radius, self.counts, queries, targets, self.unused, self.prev_ids[ee]],
                      block_dim=128, device=self.device)
        return self.counts
