"""Independent CPU diagnostics for the fourth-slot benchmark. No CUDA or Warp required."""

import numpy as np

from verify import swept


def sweep_counts(history, final, faces, edges, layer):
    """Preserve the query-to-query totals and account for the last solver update separately."""
    vt = ee = 0
    for a, b in zip(history, history[1:]):
        events = swept(a, b, faces, edges, layer)
        vt += len(events["vt"])
        ee += len(events["ee"])
    last = swept(history[-1], final, faces, edges, layer)
    return dict(swept_vt=vt, swept_ee=ee, final_swept_vt=len(last["vt"]), final_swept_ee=len(last["ee"]))


def boundary_vertices(faces, n):
    """Flag vertices on edges used by exactly one triangle, independent of winding."""
    edges = np.vstack([faces[:, pair] for pair in ([0, 1], [1, 2], [2, 0])])
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    flags = np.zeros(n, dtype=np.int32)
    flags[unique[counts == 1]] = 1
    return flags


def topology(edges, n):
    """Connected components define which pairs need a rest-distance check."""
    neighbors = [set() for _ in range(n)]
    for a, b in edges.tolist():
        neighbors[a].add(b)
        neighbors[b].add(a)
    adj = np.full((n, max(map(len, neighbors))), -1, dtype=np.int32)
    labels = np.full(n, -1, dtype=np.int32)
    for i, ring in enumerate(neighbors):
        adj[i, :len(ring)] = sorted(ring)
        if labels[i] >= 0:
            continue
        labels[i] = i
        stack = [i]
        while stack:
            for j in neighbors[stack.pop()]:
                if labels[j] < 0:
                    labels[j] = i
                    stack.append(j)
    return labels, adj


def _triangle_distance(p, triangles):
    """Point-to-triangle distances in float64, including segments for collapsed faces."""
    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    a, b, c = triangles.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    area2 = dot(n, n)
    inside = area2 > 0
    best = np.full(len(p), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        edge, delta = v - u, p - u
        inside &= dot(np.cross(edge, delta), n) >= 0
        length2 = dot(edge, edge)
        t = np.divide(dot(delta, edge), length2, out=np.zeros_like(length2), where=length2 > 0)
        diff = delta - np.clip(t, 0, 1)[:, None] * edge
        best = np.minimum(best, dot(diff, diff))
    best[inside] = dot(n, p - a)[inside] ** 2 / area2[inside]
    return np.sqrt(best)


def exterior_coverage(q, rest, faces, edges, radius, owners, targets, before=None):
    """Count critical vertices with any exterior hit and with a nearest hit, once per vertex."""
    q, rest = q.astype(np.float64), rest.astype(np.float64)
    labels, adj = topology(edges, len(q))
    critical = radius * 0.5
    atol = 1e-8  # 10 nm in distance, so tied face IDs receive equal credit.

    def eligible_distance(u, ids):
        tri = faces[ids]
        d = _triangle_distance(q[u], q[tri])
        same = labels[u] == labels[tri[:, 0]]
        exterior = ~same
        exterior[same] = _triangle_distance(rest[u[same]], rest[tri[same]]) >= radius
        adjacent = np.any(adj[u, :, None] == tri[:, None, :], axis=(1, 2))
        valid = exterior & (d < radius) & ~np.any(tri == u[:, None], axis=1)
        valid &= ~adjacent | (d < 0.0024)  # same one-ring crease exception as CUDA Hash
        return np.where(valid, d, np.inf)

    # Derive the denominator independently of emitted rows. A face closer than
    # r/2 must contain the query in its expanded AABB. Bound temporary storage.
    triangles = q[faces]
    lo, hi = triangles.min(axis=1) - critical, triangles.max(axis=1) + critical
    best = np.full(len(q), np.inf)
    for start in range(0, len(q), 128):
        points = q[start:start + 128, None, :]
        u, ids = np.nonzero(np.all((points >= lo) & (points <= hi), axis=2))
        u += start
        np.minimum.at(best, u, eligible_distance(u, ids))
    eligible = best < critical

    def coverage(ids):
        found = np.full(len(q), np.inf)
        np.minimum.at(found, owners, eligible_distance(owners, ids))
        any_hit = eligible & np.isfinite(found)
        nearest = any_hit & (found <= best + atol)
        return dict(any_exterior=int(any_hit.sum()), nearest_exterior=int(nearest.sum()))

    result = dict(eligible_vertices=int(eligible.sum()), radius_m=radius, critical_radius_m=critical,
                  nearest_tolerance_m=atol, **coverage(targets))
    if before is not None:
        result["before_edit"] = coverage(before)
    return result
