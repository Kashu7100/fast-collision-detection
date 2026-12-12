#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../src/collision_mesh.hpp"

namespace fcd_bench {

// Oracle Top-K entries whose distance ties (within float tolerance) with other in-radius hits.
// `slots` is how many Top-K entries the tie group holds; any `slots` of its `members` are equally correct.
struct TieGroup {
    int slots = 0;
    std::vector<uint64_t> members;
};

struct ExactOracleResult {
    std::unordered_set<uint64_t> vtTopK;
    std::unordered_set<uint64_t> vtCrit;
    std::unordered_set<uint64_t> eeTopK;
    std::unordered_set<uint64_t> eeCrit;
    std::vector<TieGroup> vtTopKGroups;
    std::vector<TieGroup> vtCritGroups;
    std::vector<TieGroup> eeTopKGroups;
    std::vector<TieGroup> eeCritGroups;
    int vtAllCount = 0;
    int eeAllCount = 0;
};

namespace oracle {

static constexpr float CREASE_R2 = 0.0024f * 0.0024f;

static inline uint64_t packKey(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

// Relative tolerance under which two squared distances count as a tie. Regular grids put many
// targets at exactly the same distance, and a detector's float arithmetic may order them
// differently from the oracle's sort.
static constexpr float TIE_REL_TOL = 1.0e-5f;

// Splits distance-sorted `hits` into runs of tied distances (neighbours within the tolerance)
// and makes one tie group per run that holds Top-K entries; groups never overlap.
static inline void appendTieGroups(
    uint32_t query,
    const std::vector<std::pair<float, uint32_t>>& hits,
    int lim,
    float critR2,
    std::vector<TieGroup>& topKGroups,
    std::vector<TieGroup>& critGroups
) {
    const int n = static_cast<int>(hits.size());
    int runStart = 0;
    while (runStart < lim) {
        int runEnd = runStart;
        while (runEnd + 1 < n && hits[runEnd + 1].first - hits[runEnd].first <= hits[runEnd].first * TIE_REL_TOL) ++runEnd;
        TieGroup top, crit;
        for (int j = runStart; j <= runEnd; ++j) {
            top.members.push_back(packKey(query, hits[j].second));
            if (j < lim) {
                ++top.slots;
                if (hits[j].first < critR2) ++crit.slots;
            }
        }
        if (crit.slots > 0) {
            crit.members = top.members;
            critGroups.push_back(std::move(crit));
        }
        topKGroups.push_back(std::move(top));
        runStart = runEnd + 1;
    }
}

template<class T> struct Vec3 { T x, y, z; };
using V3 = Vec3<float>;
using D3 = Vec3<double>;

template<class T> static inline Vec3<T> operator-(Vec3<T> a, Vec3<T> b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template<class T> static inline Vec3<T> operator*(T s, Vec3<T> a) {
    return {s * a.x, s * a.y, s * a.z};
}
template<class T> static inline Vec3<T> operator*(Vec3<T> a, T s) { return s * a; }
template<class T> static inline T dot(Vec3<T> a, Vec3<T> b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
template<class T> static inline T lenSq(Vec3<T> a) { return dot(a, a); }
static inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline bool operator==(V3 a, V3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
static inline D3 toDouble(V3 a) { return {a.x, a.y, a.z}; }
static inline D3 cross(D3 a, D3 b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
static inline double pointSegmentDistSq(D3 p, D3 a, D3 b) {
    const D3 edge = b - a, offset = p - a;
    const double lengthSq = lenSq(edge);
    if (lengthSq == 0) return lenSq(offset);
    const double t = std::clamp(dot(offset, edge) / lengthSq, 0.0, 1.0);
    return lenSq(offset - t * edge);
}
static inline V3 vmin(V3 a, V3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
static inline V3 vmax(V3 a, V3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

static inline V3 readV3(const std::vector<float>& pos, uint32_t i) {
    const size_t o = static_cast<size_t>(i) * 3;
    return {pos[o], pos[o + 1], pos[o + 2]};
}

static inline float triDistSq(V3 a, V3 b, V3 c, V3 p) {
    if (a == b || b == c || c == a) {
        return static_cast<float>(pointSegmentDistSq(toDouble(p), toDouble(a), toDouble(a == c ? b : c)));
    }
    const V3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return lenSq(ap);
    const V3 bp = p - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return lenSq(bp);
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        return lenSq(ap - (d1 / (d1 - d3)) * ab);
    }
    const V3 cp = p - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return lenSq(cp);
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        return lenSq(ap - (d2 / (d2 - d6)) * ac);
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return lenSq(bp - w * (c - b));
    }
    const float denom = 1.0f / (va + vb + vc);
    const V3 diff = ap - ab * (vb * denom) - ac * (vc * denom);
    return lenSq(diff);
}

static inline float edgeDistSq(V3 p1, V3 q1, V3 p2, V3 q2) {
    const D3 a = toDouble(p1), b = toDouble(q1), c = toDouble(p2), d = toDouble(q2);
    const D3 u = b - a, v = d - c, w = c - a;
    // Squaring the cross product avoids subtracting nearly equal squared dot products.
    const D3 normal = cross(u, v);
    const double normalSq = lenSq(normal);
    if (normalSq > 0) {
        const double s = dot(cross(w, v), normal), t = dot(cross(w, u), normal);
        if (s >= 0 && s <= normalSq && t >= 0 && t <= normalSq) {
            const double height = dot(w, normal);
            return static_cast<float>(height * height / normalSq);
        }
    }
    // Parallel segments and minima outside either segment attain the minimum at an endpoint.
    return static_cast<float>(std::min({pointSegmentDistSq(a, c, d), pointSegmentDistSq(b, c, d),
                                        pointSegmentDistSq(c, a, b), pointSegmentDistSq(d, a, b)}));
}

static inline int64_t cellKey(int32_t x, int32_t y, int32_t z) {
    return (static_cast<int64_t>(x & 0x1FFFFF) << 42)
         | (static_cast<int64_t>(y & 0x1FFFFF) << 21)
         | static_cast<int64_t>(z & 0x1FFFFF);
}

// Whether v and target share a mesh edge. Uses every neighbour: mesh.vertAdj8 keeps only the first 8.
static inline bool is1Ring(const std::vector<std::vector<uint32_t>>& ring, uint32_t v, uint32_t target) {
    return std::find(ring[v].begin(), ring[v].end(), target) != ring[v].end();
}

/// Exact CPU spatial-hash oracle (1:1 port of `Sources/fcd-bench/Oracle.swift`).
static inline ExactOracleResult evaluate(
    const fcd::CollisionMesh& mesh,
    const std::vector<float>& pos,
    float queryRadius,
    int topK = 4
) {
    const uint32_t vCount = mesh.vertexCount;
    const uint32_t fCount = mesh.faceCount;
    const uint32_t eCount = mesh.edgeCount;
    const float r = queryRadius;
    const float r2 = r * r;
    const float critR2 = (0.5f * r) * (0.5f * r);
    const float cell = std::max(r * 1.5f, mesh.avgEdgeLen * 1.5f);
    const float invCell = 1.0f / cell;

    ExactOracleResult res;

    std::vector<std::vector<uint32_t>> ring(vCount);
    for (uint32_t e = 0; e < eCount; ++e) {
        ring[mesh.edges[e * 2]].push_back(mesh.edges[e * 2 + 1]);
        ring[mesh.edges[e * 2 + 1]].push_back(mesh.edges[e * 2]);
    }

    // 1) Exact Face Hash
    std::unordered_map<int64_t, std::vector<uint32_t>> faceGrid;
    faceGrid.reserve(static_cast<size_t>(fCount) * 2);
    for (uint32_t f = 0; f < fCount; ++f) {
        const V3 a = readV3(pos, mesh.faces[f * 3 + 0]);
        const V3 b = readV3(pos, mesh.faces[f * 3 + 1]);
        const V3 c = readV3(pos, mesh.faces[f * 3 + 2]);
        const V3 lo = vmin(a, vmin(b, c));
        const V3 hi = vmax(a, vmax(b, c));
        const int32_t x0 = static_cast<int32_t>(std::floor(lo.x * invCell));
        const int32_t x1 = static_cast<int32_t>(std::floor(hi.x * invCell));
        const int32_t y0 = static_cast<int32_t>(std::floor(lo.y * invCell));
        const int32_t y1 = static_cast<int32_t>(std::floor(hi.y * invCell));
        const int32_t z0 = static_cast<int32_t>(std::floor(lo.z * invCell));
        const int32_t z1 = static_cast<int32_t>(std::floor(hi.z * invCell));
        for (int32_t gz = z0; gz <= z1; ++gz) {
            for (int32_t gy = y0; gy <= y1; ++gy) {
                for (int32_t gx = x0; gx <= x1; ++gx) {
                    faceGrid[cellKey(gx, gy, gz)].push_back(f);
                }
            }
        }
    }

    // Exact VT query
    std::vector<int32_t> seenStamp(fCount, -1);
    std::vector<std::pair<float, uint32_t>> hits;
    for (uint32_t v = 0; v < vCount; ++v) {
        const V3 p = readV3(pos, v);
        const int32_t x0 = static_cast<int32_t>(std::floor((p.x - r) * invCell));
        const int32_t x1 = static_cast<int32_t>(std::floor((p.x + r) * invCell));
        const int32_t y0 = static_cast<int32_t>(std::floor((p.y - r) * invCell));
        const int32_t y1 = static_cast<int32_t>(std::floor((p.y + r) * invCell));
        const int32_t z0 = static_cast<int32_t>(std::floor((p.z - r) * invCell));
        const int32_t z1 = static_cast<int32_t>(std::floor((p.z + r) * invCell));

        hits.clear();
        const int32_t stamp = static_cast<int32_t>(v);
        for (int32_t gz = z0; gz <= z1; ++gz) {
            for (int32_t gy = y0; gy <= y1; ++gy) {
                for (int32_t gx = x0; gx <= x1; ++gx) {
                    auto it = faceGrid.find(cellKey(gx, gy, gz));
                    if (it == faceGrid.end()) continue;
                    for (uint32_t f : it->second) {
                        if (seenStamp[f] == stamp) continue;
                        seenStamp[f] = stamp;
                        const uint32_t f0 = mesh.faces[f * 3 + 0];
                        const uint32_t f1 = mesh.faces[f * 3 + 1];
                        const uint32_t f2 = mesh.faces[f * 3 + 2];
                        if (f0 == v || f1 == v || f2 == v) continue;
                        const V3 a = readV3(pos, f0), b = readV3(pos, f1), c = readV3(pos, f2);
                        const float d2 = triDistSq(a, b, c, p);
                        if (d2 >= r2) continue;
                        const bool isAdj = is1Ring(ring, v, f0)
                                        || is1Ring(ring, v, f1)
                                        || is1Ring(ring, v, f2);
                        if (isAdj && d2 >= CREASE_R2) continue;
                        hits.emplace_back(d2, f);
                    }
                }
            }
        }
        if (hits.empty()) continue;
        res.vtAllCount += static_cast<int>(hits.size());
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const int lim = std::min<int>(topK, static_cast<int>(hits.size()));
        for (int i = 0; i < lim; ++i) {
            const uint64_t k = packKey(v, hits[i].second);
            res.vtTopK.insert(k);
            if (hits[i].first < critR2) res.vtCrit.insert(k);
        }
        appendTieGroups(v, hits, lim, critR2, res.vtTopKGroups, res.vtCritGroups);
    }

    // 2) Exact Edge Hash
    std::unordered_map<int64_t, std::vector<uint32_t>> edgeGrid;
    edgeGrid.reserve(static_cast<size_t>(eCount) * 2);
    for (uint32_t e = 0; e < eCount; ++e) {
        const V3 a = readV3(pos, mesh.edges[e * 2 + 0]);
        const V3 b = readV3(pos, mesh.edges[e * 2 + 1]);
        const V3 lo = vmin(a, b), hi = vmax(a, b);
        const int32_t x0 = static_cast<int32_t>(std::floor(lo.x * invCell));
        const int32_t x1 = static_cast<int32_t>(std::floor(hi.x * invCell));
        const int32_t y0 = static_cast<int32_t>(std::floor(lo.y * invCell));
        const int32_t y1 = static_cast<int32_t>(std::floor(hi.y * invCell));
        const int32_t z0 = static_cast<int32_t>(std::floor(lo.z * invCell));
        const int32_t z1 = static_cast<int32_t>(std::floor(hi.z * invCell));
        for (int32_t gz = z0; gz <= z1; ++gz) {
            for (int32_t gy = y0; gy <= y1; ++gy) {
                for (int32_t gx = x0; gx <= x1; ++gx) {
                    edgeGrid[cellKey(gx, gy, gz)].push_back(e);
                }
            }
        }
    }

    // Exact EE query (canonical e0 < e1)
    std::vector<int32_t> seenE(eCount, -1);
    for (uint32_t e = 0; e < eCount; ++e) {
        const uint32_t u0 = mesh.edges[e * 2 + 0];
        const uint32_t u1 = mesh.edges[e * 2 + 1];
        const V3 p0 = readV3(pos, u0), p1 = readV3(pos, u1);
        const V3 lo = vmin(p0, p1), hi = vmax(p0, p1);
        const int32_t x0 = static_cast<int32_t>(std::floor((lo.x - r) * invCell));
        const int32_t x1 = static_cast<int32_t>(std::floor((hi.x + r) * invCell));
        const int32_t y0 = static_cast<int32_t>(std::floor((lo.y - r) * invCell));
        const int32_t y1 = static_cast<int32_t>(std::floor((hi.y + r) * invCell));
        const int32_t z0 = static_cast<int32_t>(std::floor((lo.z - r) * invCell));
        const int32_t z1 = static_cast<int32_t>(std::floor((hi.z + r) * invCell));

        hits.clear();
        const int32_t stamp = static_cast<int32_t>(e);
        for (int32_t gz = z0; gz <= z1; ++gz) {
            for (int32_t gy = y0; gy <= y1; ++gy) {
                for (int32_t gx = x0; gx <= x1; ++gx) {
                    auto it = edgeGrid.find(cellKey(gx, gy, gz));
                    if (it == edgeGrid.end()) continue;
                    for (uint32_t o : it->second) {
                        if (o <= e || seenE[o] == stamp) continue;
                        seenE[o] = stamp;
                        const uint32_t v0 = mesh.edges[o * 2 + 0];
                        const uint32_t v1 = mesh.edges[o * 2 + 1];
                        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                        const V3 q0 = readV3(pos, v0), q1 = readV3(pos, v1);
                        const float d2 = edgeDistSq(p0, p1, q0, q1);
                        if (d2 >= r2) continue;
                        const bool isAdj = is1Ring(ring, u0, v0) || is1Ring(ring, u0, v1)
                                        || is1Ring(ring, u1, v0) || is1Ring(ring, u1, v1);
                        if (isAdj && d2 >= CREASE_R2) continue;
                        hits.emplace_back(d2, o);
                    }
                }
            }
        }
        if (hits.empty()) continue;
        res.eeAllCount += static_cast<int>(hits.size());
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const int lim = std::min<int>(topK, static_cast<int>(hits.size()));
        for (int i = 0; i < lim; ++i) {
            const uint64_t k = packKey(e, hits[i].second);
            res.eeTopK.insert(k);
            if (hits[i].first < critR2) res.eeCrit.insert(k);
        }
        appendTieGroups(e, hits, lim, critR2, res.eeTopKGroups, res.eeCritGroups);
    }

    return res;
}

} // namespace oracle
} // namespace fcd_bench
