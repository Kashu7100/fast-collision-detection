// Standalone within-body two-opposing-patches pinch benchmark for Issue #202.
//
// Single-body uniform-grid counterpart to the 3-body guided pinch in
// `bench/rigid_deformable/grasp.cpp`. Uses only portable C++17 and the frozen
// CPU oracle (`cuda/bench/oracle.hpp`) with zero modifications to library or
// scoring code.

#include "oracle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

namespace oracle = fcd_bench::oracle;
using oracle::D3;
using oracle::V3;

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr float kQueryRadius = 0.0075f;          // 7.50 mm (matches grasp.cpp)
constexpr float kCritRadius = 0.5f * kQueryRadius; // 3.75 mm critical contact band
constexpr double kPadHalf = 0.016;               // 32 mm x 32 mm flat patches
constexpr double kActiveHalf = 0.010;            // 20 mm x 20 mm central pinch zone

enum class Region : uint8_t {
    FlapMinus = 0,
    Bend1 = 1,
    Core = 2,
    Bend2 = 3,
    FlapPlus = 4,
};

enum class Role : uint8_t {
    OpposingMinusCrit = 0,
    OpposingPlusCrit = 1,
    CrossPatchNonCrit = 2,
    SameLayerLocal = 3,
};

struct Candidate {
    float d2 = 0.0f;      // Squared Euclidean distance in deformed pose
    uint32_t id = 0;      // Target face ID (VT) or canonical partner edge ID > e (EE)
    float restD2 = 0.0f;  // Squared Euclidean distance in flat rest pose
    V3 delta{0, 0, 0};    // Closest-point vector (target - query) in deformed pose
    Role role = Role::SameLayerLocal; // Post-selection audit label (do not read in label-blind selectors)
};

// -----------------------------------------------------------------------------
// Candidate ranking hook (keep isolated so offline K=8 variants can plug in)
// -----------------------------------------------------------------------------
inline std::vector<Candidate> selectNearestK(std::vector<Candidate> candidates, int k) {
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.d2 != b.d2 ? a.d2 < b.d2 : a.id < b.id;
    });
    if (k >= 0 && static_cast<size_t>(k) < candidates.size()) {
        candidates.resize(static_cast<size_t>(k));
    }
    return candidates;
}

struct PoseSpec {
    const char* name;
    double gMinus; // Gap between Flap- (x = -gMinus) and Core (x = 0), in meters
    double gPlus;  // Gap between Core (x = 0) and Flap+ (x = +gPlus), in meters
    double shearY; // Tangential y-offset of Core relative to outer flaps, in meters
    double shearZ; // Tangential z-offset of Core relative to outer flaps, in meters
};

constexpr PoseSpec kPoses[] = {
    // Symmetric closed gap matching grasp.cpp's 2.85 mm closed pinch gap.
    {"symmetric", 0.00285, 0.00285, 0.0, 0.0},
    // 0.30 mm transverse deflection of the middle web around 2.65 mm mean gap.
    {"offcenter", 0.00235, 0.00295, 0.0, 0.0},
    // Same off-center gap plus sub-cell tangential load shear (cf. grasp.cpp 0.37 mm patchTest offset),
    // ensuring each active Core vertex projects strictly inside a single unique triangle per side.
    {"offcenter_sheared", 0.00235, 0.00295, 0.00037, 0.00021},
};

struct RibbonScene {
    int n = 0;
    bool reversed = false;
    double pitch = 0.0;
    int flatRows = 0;
    int bendRows = 0;
    int totalRows = 0;

    std::vector<float> rest;
    std::vector<uint32_t> faces;
    std::vector<Region> vertexRegion;
    std::vector<Region> faceRegion;
    std::vector<int> vertexLobe; // -1: Flap- lobe, 0: Core lobe, +1: Flap+ lobe
    std::vector<bool> activeMinus;
    std::vector<bool> activeCore;
    std::vector<bool> activePlus;
    std::vector<int> rowOfVertex;
    std::vector<int> colOfVertex;
};

// Smooth C^1 3-arc bulb U-bend of fixed total arc length `bendLen` connecting
// two parallel vertical lines separated horizontally by `gap`:
//   u = 0       -> (xStart, yTurn) with tangent (0, dirY)
//   u = bendLen -> (xStart + gap, yTurn) with tangent (0, -dirY)
// Because arc length is preserved (`bendLen = n * pitch`), every quad in both
// U-bends keeps the exact same uniform edge length `pitch` as the flat patches.
struct SmoothBulbBend {
    double xStart = 0.0;
    double gap = 0.0;
    double yTurn = 0.0;
    double dirY = -1.0; // -1 for bottom U-bend (y <= yTurn), +1 for top U-bend (y >= yTurn)
    double bendLen = 0.0;
    double alpha = 0.0;
    double radius = 0.0;

    SmoothBulbBend(double x0, double g, double y0, double dir, double len)
        : xStart(x0), gap(g), yTurn(y0), dirY(dir), bendLen(len) {
        // Solve 2 * R * (2 * cos(alpha) - 1) = gap with R = bendLen / (pi + 4 * alpha).
        // At alpha = 0, rhs = 2 * bendLen / pi (~20.4 mm for bendLen = 32 mm).
        // At alpha = pi / 3, rhs = 0. Strictly decreasing on [0, pi / 3].
        const double maxGap = 2.0 * bendLen / kPi;
        if (!(gap > 0.0 && gap < maxGap)) {
            throw std::runtime_error("U-bend gap outside smooth isometric bulb range");
        }
        double lo = 0.0, hi = kPi / 3.0;
        for (int iter = 0; iter < 80; ++iter) {
            const double mid = 0.5 * (lo + hi);
            const double r = bendLen / (kPi + 4.0 * mid);
            const double f = 2.0 * r * (2.0 * std::cos(mid) - 1.0);
            if (f > gap) lo = mid;
            else hi = mid;
        }
        alpha = 0.5 * (lo + hi);
        radius = bendLen / (kPi + 4.0 * alpha);
    }

    std::pair<double, double> eval(double u) const {
        const double u1 = radius * alpha;
        const double u2 = radius * (kPi + 3.0 * alpha);
        double x = 0.0, dyOut = 0.0;
        if (u <= u1) {
            const double th = u / radius;
            x = xStart - radius * (1.0 - std::cos(th));
            dyOut = radius * std::sin(th);
        } else if (u <= u2) {
            const double psi = (kPi - alpha) + (u - u1) / radius;
            const double cx = xStart - radius + 2.0 * radius * std::cos(alpha);
            const double cyOut = 2.0 * radius * std::sin(alpha);
            x = cx + radius * std::cos(psi);
            dyOut = cyOut - radius * std::sin(psi);
        } else {
            const double th = std::max(0.0, (bendLen - u) / radius);
            const double xEnd = xStart + gap;
            x = xEnd + radius * (1.0 - std::cos(th));
            dyOut = radius * std::sin(th);
        }
        return {x, yTurn + dirY * dyOut};
    }
};

RibbonScene makeRibbonScene(int n, bool reversed) {
    if (n < 6 || n > 64 || (n % 2) != 0) {
        throw std::runtime_error("subdivisions n must be an even integer in [6, 64]");
    }
    RibbonScene sc;
    sc.n = n;
    sc.reversed = reversed;
    sc.pitch = (2.0 * kPadHalf) / static_cast<double>(n);
    // One uniform margin row beyond +-16 mm on each end of every flat patch sets
    // the bend turn line at |y| = 16 mm + pitch >= 18 mm (> 10 mm + 7.5 mm = 17.5 mm),
    // keeping curved U-bend triangles strictly outside r of the central [-10, +10] mm zone.
    sc.flatRows = n + 2;
    sc.bendRows = n;
    sc.totalRows = 3 * sc.flatRows + 2 * sc.bendRows;

    const int cols = n + 1;
    const int rows = sc.totalRows + 1;
    const uint32_t vCount = static_cast<uint32_t>(rows * cols);
    const double totalLen = sc.totalRows * sc.pitch;

    const int r1End = sc.flatRows;
    const int b1End = r1End + sc.bendRows;
    const int r2End = b1End + sc.flatRows;
    const int b2End = r2End + sc.bendRows;
    const int r3End = b2End + sc.flatRows;
    const int turn1Mid = r1End + sc.bendRows / 2;
    const int turn2Mid = r2End + sc.bendRows / 2;

    auto mapVid = [&](int r, int c) -> uint32_t {
        const uint32_t raw = static_cast<uint32_t>(r * cols + c);
        return reversed ? (vCount - 1u - raw) : raw;
    };

    sc.rest.assign(static_cast<size_t>(vCount) * 3, 0.0f);
    sc.vertexRegion.assign(vCount, Region::Core);
    sc.vertexLobe.assign(vCount, 0);
    sc.activeMinus.assign(vCount, false);
    sc.activeCore.assign(vCount, false);
    sc.activePlus.assign(vCount, false);
    sc.rowOfVertex.assign(vCount, 0);
    sc.colOfVertex.assign(vCount, 0);

    for (int r = 0; r <= sc.totalRows; ++r) {
        Region reg = Region::Core;
        if (r <= r1End) reg = Region::FlapMinus;
        else if (r < b1End) reg = Region::Bend1;
        else if (r <= r2End) reg = Region::Core;
        else if (r < b2End) reg = Region::Bend2;
        else reg = Region::FlapPlus;

        const int lobe = (r < turn1Mid) ? -1 : ((r > turn2Mid) ? +1 : 0);

        // Local y coordinate within each 32 mm flat patch (rows 1 .. n+1 span [-16, +16] mm).
        double yPatch = 1e9;
        if (reg == Region::FlapMinus) {
            yPatch = (kPadHalf + sc.pitch) - r * sc.pitch;
        } else if (reg == Region::Core) {
            yPatch = -(kPadHalf + sc.pitch) + (r - b1End) * sc.pitch;
        } else if (reg == Region::FlapPlus) {
            yPatch = (kPadHalf + sc.pitch) - (r - b2End) * sc.pitch;
        }
        const bool inActiveY = std::abs(yPatch) <= kActiveHalf + 1e-9;

        for (int c = 0; c <= n; ++c) {
            const uint32_t vid = mapVid(r, c);
            const double s = r * sc.pitch - 0.5 * totalLen;
            const double z = -kPadHalf + c * sc.pitch;
            sc.rest[static_cast<size_t>(vid) * 3 + 0] = 0.0f;
            sc.rest[static_cast<size_t>(vid) * 3 + 1] = static_cast<float>(s);
            sc.rest[static_cast<size_t>(vid) * 3 + 2] = static_cast<float>(z);

            sc.vertexRegion[vid] = reg;
            sc.vertexLobe[vid] = lobe;
            sc.rowOfVertex[vid] = r;
            sc.colOfVertex[vid] = c;

            const bool inActiveZ = std::abs(z) <= kActiveHalf + 1e-9;
            if (inActiveY && inActiveZ) {
                if (reg == Region::FlapMinus) sc.activeMinus[vid] = true;
                else if (reg == Region::Core) sc.activeCore[vid] = true;
                else if (reg == Region::FlapPlus) sc.activePlus[vid] = true;
            }
        }
    }

    struct FaceEntry {
        uint32_t a, b, c;
        Region reg;
    };
    std::vector<FaceEntry> rawFaces;
    rawFaces.reserve(static_cast<size_t>(sc.totalRows * n * 2));

    for (int r = 0; r < sc.totalRows; ++r) {
        Region qReg = Region::Core;
        if (r < r1End) qReg = Region::FlapMinus;
        else if (r < b1End) qReg = Region::Bend1;
        else if (r < r2End) qReg = Region::Core;
        else if (r < b2End) qReg = Region::Bend2;
        else if (r < r3End) qReg = Region::FlapPlus;

        for (int c = 0; c < n; ++c) {
            const uint32_t v00 = mapVid(r, c);
            const uint32_t v10 = mapVid(r + 1, c);
            const uint32_t v11 = mapVid(r + 1, c + 1);
            const uint32_t v01 = mapVid(r, c + 1);
            rawFaces.push_back({v00, v10, v11, qReg});
            rawFaces.push_back({v00, v11, v01, qReg});
        }
    }

    if (reversed) {
        std::reverse(rawFaces.begin(), rawFaces.end());
    }

    sc.faces.reserve(rawFaces.size() * 3);
    sc.faceRegion.reserve(rawFaces.size());
    for (const auto& f : rawFaces) {
        sc.faces.push_back(f.a);
        sc.faces.push_back(f.b);
        sc.faces.push_back(f.c);
        sc.faceRegion.push_back(f.reg);
    }
    return sc;
}

std::vector<float> evaluatePose(const RibbonScene& sc, const PoseSpec& pose) {
    const double yTurn = kPadHalf + sc.pitch;
    const double bendLen = sc.bendRows * sc.pitch;
    const SmoothBulbBend bend1(-pose.gMinus, pose.gMinus, -yTurn, -1.0, bendLen);
    const SmoothBulbBend bend2(0.0, pose.gPlus, +yTurn, +1.0, bendLen);

    const int r1End = sc.flatRows;
    const int b1End = r1End + sc.bendRows;
    const int r2End = b1End + sc.flatRows;
    const int b2End = r2End + sc.bendRows;

    auto hermite01 = [](double t) {
        t = std::clamp(t, 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    };

    const size_t vCount = sc.vertexRegion.size();
    std::vector<float> pos(vCount * 3, 0.0f);

    for (size_t vid = 0; vid < vCount; ++vid) {
        const int r = sc.rowOfVertex[vid];
        const int c = sc.colOfVertex[vid];
        const double zBase = -kPadHalf + c * sc.pitch;

        double x = 0.0, y = 0.0, ramp = 0.0;
        if (r <= r1End) {
            x = -pose.gMinus;
            y = +yTurn - r * sc.pitch;
            ramp = 0.0;
        } else if (r < b1End) {
            const double u = (r - r1End) * sc.pitch;
            std::tie(x, y) = bend1.eval(u);
            ramp = hermite01(u / bendLen);
        } else if (r <= r2End) {
            x = 0.0;
            y = -yTurn + (r - b1End) * sc.pitch;
            ramp = 1.0;
        } else if (r < b2End) {
            const double u = (r - r2End) * sc.pitch;
            std::tie(x, y) = bend2.eval(u);
            ramp = 1.0 - hermite01(u / bendLen);
        } else {
            x = +pose.gPlus;
            y = +yTurn - (r - b2End) * sc.pitch;
            ramp = 0.0;
        }

        pos[vid * 3 + 0] = static_cast<float>(x);
        pos[vid * 3 + 1] = static_cast<float>(y + ramp * pose.shearY);
        pos[vid * 3 + 2] = static_cast<float>(zBase + ramp * pose.shearZ);
    }
    return pos;
}

// Closest point on triangle (a, b, c) to p, mirroring `oracle::triDistSq` region by region.
V3 closestPointOnTri(V3 a, V3 b, V3 c, V3 p) {
    const V3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = oracle::dot(ab, ap), d2 = oracle::dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;
    const V3 bp = p - b;
    const float d3 = oracle::dot(ab, bp), d4 = oracle::dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        return a + (d1 / (d1 - d3)) * ab;
    }
    const V3 cp = p - c;
    const float d5 = oracle::dot(ab, cp), d6 = oracle::dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        return a + (d2 / (d2 - d6)) * ac;
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + w * (c - b);
    }
    const float denom = 1.0f / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

// Midpoint-to-midpoint direction fallback + exact closest-segment vector for EE candidates.
V3 closestDeltaEdgeEdge(V3 p0, V3 p1, V3 q0, V3 q1) {
    const D3 a = oracle::toDouble(p0), b = oracle::toDouble(p1);
    const D3 c = oracle::toDouble(q0), d = oracle::toDouble(q1);
    const D3 u = b - a, v = d - c, w = c - a;
    const D3 normal = oracle::cross(u, v);
    const double normalSq = oracle::lenSq(normal);
    if (normalSq > 0.0) {
        const double s = oracle::dot(oracle::cross(w, v), normal);
        const double t = oracle::dot(oracle::cross(w, u), normal);
        if (s >= 0.0 && s <= normalSq && t >= 0.0 && t <= normalSq) {
            const double su = s / normalSq, tv = t / normalSq;
            const D3 cp1{a.x + su * u.x, a.y + su * u.y, a.z + su * u.z};
            const D3 cp2{c.x + tv * v.x, c.y + tv * v.y, c.z + tv * v.z};
            return {static_cast<float>(cp2.x - cp1.x),
                    static_cast<float>(cp2.y - cp1.y),
                    static_cast<float>(cp2.z - cp1.z)};
        }
    }
    auto closestOnSeg = [](D3 p, D3 s0, D3 s1) -> D3 {
        const D3 e = s1 - s0, off = p - s0;
        const double l2 = oracle::lenSq(e);
        const double t = l2 > 0.0 ? std::clamp(oracle::dot(off, e) / l2, 0.0, 1.0) : 0.0;
        return {s0.x + t * e.x, s0.y + t * e.y, s0.z + t * e.z};
    };
    double best = 1e300;
    D3 bestDelta{0.0, 0.0, 0.0};
    auto tryPair = [&](D3 onP, D3 onQ) {
        const D3 diff = onQ - onP;
        const double d2 = oracle::lenSq(diff);
        if (d2 < best) {
            best = d2;
            bestDelta = diff;
        }
    };
    tryPair(a, closestOnSeg(a, c, d));
    tryPair(b, closestOnSeg(b, c, d));
    tryPair(closestOnSeg(c, a, b), c);
    tryPair(closestOnSeg(d, a, b), d);
    return {static_cast<float>(bestDelta.x),
            static_cast<float>(bestDelta.y),
            static_cast<float>(bestDelta.z)};
}

// Exact 2D transverse (yz) normal-projection test from `bench/rigid_deformable/grasp.cpp`.
bool covers(const fcd::CollisionMesh& mesh, const std::vector<float>& p, uint32_t v, uint32_t f) {
    const uint32_t a = mesh.faces[3 * f + 0];
    const uint32_t b = mesh.faces[3 * f + 1];
    const uint32_t c = mesh.faces[3 * f + 2];
    auto orient = [&](uint32_t i, uint32_t j) {
        return double(p[3 * i + 1] - p[3 * v + 1]) * double(p[3 * j + 2] - p[3 * v + 2]) -
               double(p[3 * i + 2] - p[3 * v + 2]) * double(p[3 * j + 1] - p[3 * v + 1]);
    };
    const double x = orient(a, b), y = orient(b, c), z = orient(c, a);
    return std::min({x, y, z}) >= -1e-12 || std::max({x, y, z}) <= 1e-12;
}

Role classifyRole(int lobeA, int lobeB, float d2, float restD2) {
    const float twoR = 2.0f * kQueryRadius;
    const float critR2 = kCritRadius * kCritRadius;
    // Pairs within 2*r in the flat rest pose belong to the same local sheet neighborhood
    // (either on the same flat patch or within 1-3 quads across a patch-to-bend seam).
    if (lobeA == lobeB || restD2 < twoR * twoR) {
        return Role::SameLayerLocal;
    }
    if (d2 < critR2) {
        if ((lobeA == -1 && lobeB == 0) || (lobeA == 0 && lobeB == -1)) {
            return Role::OpposingMinusCrit;
        }
        if ((lobeA == +1 && lobeB == 0) || (lobeA == 0 && lobeB == +1)) {
            return Role::OpposingPlusCrit;
        }
    }
    return Role::CrossPatchNonCrit;
}

void verifyMeshTopologyAndRestIsolation(const RibbonScene& sc, const fcd::CollisionMesh& mesh) {
    if (mesh.vertexCount == 0 || mesh.faceCount == 0 || mesh.edgeCount == 0) {
        throw std::runtime_error("empty collision mesh");
    }
    // 1) Verify single connected component via CollisionMesh::compIds AND face-adjacency BFS.
    for (uint32_t c : mesh.compIds) {
        if (c != 0u) throw std::runtime_error("CollisionMesh reported compCount != 1");
    }
    std::vector<std::vector<uint32_t>> adj(mesh.vertexCount);
    for (uint32_t f = 0; f < mesh.faceCount; ++f) {
        const uint32_t a = mesh.faces[3 * f + 0];
        const uint32_t b = mesh.faces[3 * f + 1];
        const uint32_t c = mesh.faces[3 * f + 2];
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }
    std::vector<int> dist(mesh.vertexCount, -1);
    std::queue<uint32_t> q;
    dist[0] = 0;
    q.push(0);
    uint32_t visited = 0;
    while (!q.empty()) {
        const uint32_t u = q.front();
        q.pop();
        ++visited;
        for (uint32_t w : adj[u]) {
            if (dist[w] < 0) {
                dist[w] = dist[u] + 1;
                q.push(w);
            }
        }
    }
    if (visited != mesh.vertexCount) {
        throw std::runtime_error("face graph is not a single connected component");
    }

    // 2) Verify uniform rest-pose grid resolution across the entire mesh (no variable-size rigging).
    const double diag = std::sqrt(2.0) * sc.pitch;
    for (uint32_t e = 0; e < mesh.edgeCount; ++e) {
        const V3 a = oracle::readV3(sc.rest, mesh.edges[2 * e + 0]);
        const V3 b = oracle::readV3(sc.rest, mesh.edges[2 * e + 1]);
        const double len = std::sqrt(static_cast<double>(oracle::lenSq(b - a)));
        const bool isAxis = std::abs(len - sc.pitch) <= 1e-5;
        const bool isDiag = std::abs(len - diag) <= 1e-5;
        if (!isAxis && !isDiag) {
            throw std::runtime_error("non-uniform rest edge length detected");
        }
    }

    // 3) Verify every cross-patch active-zone pair has rest distance > r and graph hop distance > 4.
    auto isFlatPatch = [](Region r) {
        return r == Region::FlapMinus || r == Region::Core || r == Region::FlapPlus;
    };
    for (uint32_t v = 0; v < mesh.vertexCount; ++v) {
        if (!(sc.activeMinus[v] || sc.activeCore[v] || sc.activePlus[v])) continue;
        std::fill(dist.begin(), dist.end(), -1);
        dist[v] = 0;
        q.push(v);
        while (!q.empty()) {
            const uint32_t u = q.front();
            q.pop();
            for (uint32_t w : adj[u]) {
                if (dist[w] < 0) {
                    dist[w] = dist[u] + 1;
                    q.push(w);
                }
            }
        }
        const V3 pv = oracle::readV3(sc.rest, v);
        for (uint32_t u = 0; u < mesh.vertexCount; ++u) {
            if (!isFlatPatch(sc.vertexRegion[u]) || sc.vertexRegion[u] == sc.vertexRegion[v]) continue;
            if (dist[u] <= 4) {
                throw std::runtime_error("cross-patch pair violates graph hop distance > 4");
            }
            const V3 pu = oracle::readV3(sc.rest, u);
            if (oracle::lenSq(pu - pv) <= kQueryRadius * kQueryRadius) {
                throw std::runtime_error("cross-patch pair violates rest-pose distance > r");
            }
        }
    }
}

struct ExhaustivePool {
    std::vector<std::vector<Candidate>> vt; // [vertexCount]
    std::vector<std::vector<Candidate>> ee; // [edgeCount], canonical e < partner
};

ExhaustivePool buildExhaustiveCandidates(
    const RibbonScene& sc,
    const fcd::CollisionMesh& mesh,
    const std::vector<float>& pos
) {
    const uint32_t vCount = mesh.vertexCount;
    const uint32_t fCount = mesh.faceCount;
    const uint32_t eCount = mesh.edgeCount;
    const float r2 = kQueryRadius * kQueryRadius;

    std::vector<std::vector<uint32_t>> ring(vCount);
    for (uint32_t e = 0; e < eCount; ++e) {
        const uint32_t u0 = mesh.edges[2 * e + 0];
        const uint32_t u1 = mesh.edges[2 * e + 1];
        ring[u0].push_back(u1);
        ring[u1].push_back(u0);
    }

    std::vector<int> edgeLobe(eCount, 0);
    for (uint32_t e = 0; e < eCount; ++e) {
        const int l0 = sc.vertexLobe[mesh.edges[2 * e + 0]];
        const int l1 = sc.vertexLobe[mesh.edges[2 * e + 1]];
        edgeLobe[e] = (l0 == l1) ? l0 : (l0 != 0 ? l0 : l1);
    }

    std::vector<int> faceLobe(fCount, 0);
    for (uint32_t f = 0; f < fCount; ++f) {
        faceLobe[f] = sc.vertexLobe[mesh.faces[3 * f + 0]];
    }

    ExhaustivePool pool;
    pool.vt.resize(vCount);
    pool.ee.resize(eCount);

    std::vector<V3> faceLo(fCount), faceHi(fCount);
    for (uint32_t f = 0; f < fCount; ++f) {
        const V3 a = oracle::readV3(pos, mesh.faces[3 * f + 0]);
        const V3 b = oracle::readV3(pos, mesh.faces[3 * f + 1]);
        const V3 c = oracle::readV3(pos, mesh.faces[3 * f + 2]);
        faceLo[f] = oracle::vmin(a, oracle::vmin(b, c));
        faceHi[f] = oracle::vmax(a, oracle::vmax(b, c));
    }

    // Exhaustive VT candidates under frozen `cuda/bench/oracle.hpp` eligibility.
    for (uint32_t v = 0; v < vCount; ++v) {
        const V3 p = oracle::readV3(pos, v);
        const V3 pRest = oracle::readV3(sc.rest, v);
        const bool isActive = sc.activeMinus[v] || sc.activeCore[v] || sc.activePlus[v];

        for (uint32_t f = 0; f < fCount; ++f) {
            if (p.x + kQueryRadius <= faceLo[f].x || p.x - kQueryRadius >= faceHi[f].x ||
                p.y + kQueryRadius <= faceLo[f].y || p.y - kQueryRadius >= faceHi[f].y ||
                p.z + kQueryRadius <= faceLo[f].z || p.z - kQueryRadius >= faceHi[f].z) {
                continue;
            }
            const uint32_t f0 = mesh.faces[3 * f + 0];
            const uint32_t f1 = mesh.faces[3 * f + 1];
            const uint32_t f2 = mesh.faces[3 * f + 2];
            if (f0 == v || f1 == v || f2 == v) continue;
            const V3 a = oracle::readV3(pos, f0);
            const V3 b = oracle::readV3(pos, f1);
            const V3 c = oracle::readV3(pos, f2);
            const float d2 = oracle::triDistSq(a, b, c, p);
            if (d2 >= r2) continue;

            if (isActive && (sc.faceRegion[f] == Region::Bend1 || sc.faceRegion[f] == Region::Bend2)) {
                throw std::runtime_error("U-bend triangle entered query radius of active pinch zone");
            }

            const bool isAdj = oracle::is1Ring(ring, v, f0)
                            || oracle::is1Ring(ring, v, f1)
                            || oracle::is1Ring(ring, v, f2);
            if (isAdj && d2 >= oracle::CREASE_R2) continue;

            const V3 ar = oracle::readV3(sc.rest, f0);
            const V3 br = oracle::readV3(sc.rest, f1);
            const V3 cr = oracle::readV3(sc.rest, f2);
            const float restD2 = oracle::triDistSq(ar, br, cr, pRest);
            const V3 cp = closestPointOnTri(a, b, c, p);
            const Role role = classifyRole(sc.vertexLobe[v], faceLobe[f], d2, restD2);
            pool.vt[v].push_back({d2, f, restD2, cp - p, role});
        }
    }

    std::vector<V3> edgeLo(eCount), edgeHi(eCount);
    for (uint32_t e = 0; e < eCount; ++e) {
        const V3 a = oracle::readV3(pos, mesh.edges[2 * e + 0]);
        const V3 b = oracle::readV3(pos, mesh.edges[2 * e + 1]);
        edgeLo[e] = oracle::vmin(a, b);
        edgeHi[e] = oracle::vmax(a, b);
    }

    // Exhaustive canonical EE candidates (e < o) under frozen `cuda/bench/oracle.hpp` eligibility.
    for (uint32_t e = 0; e < eCount; ++e) {
        const uint32_t u0 = mesh.edges[2 * e + 0];
        const uint32_t u1 = mesh.edges[2 * e + 1];
        const V3 p0 = oracle::readV3(pos, u0), p1 = oracle::readV3(pos, u1);
        const V3 p0r = oracle::readV3(sc.rest, u0), p1r = oracle::readV3(sc.rest, u1);
        const V3 loE = edgeLo[e], hiE = edgeHi[e];

        for (uint32_t o = e + 1; o < eCount; ++o) {
            if (hiE.x + kQueryRadius <= edgeLo[o].x || loE.x - kQueryRadius >= edgeHi[o].x ||
                hiE.y + kQueryRadius <= edgeLo[o].y || loE.y - kQueryRadius >= edgeHi[o].y ||
                hiE.z + kQueryRadius <= edgeLo[o].z || loE.z - kQueryRadius >= edgeHi[o].z) {
                continue;
            }
            const uint32_t v0 = mesh.edges[2 * o + 0];
            const uint32_t v1 = mesh.edges[2 * o + 1];
            if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
            const V3 q0 = oracle::readV3(pos, v0), q1 = oracle::readV3(pos, v1);
            const float d2 = oracle::edgeDistSq(p0, p1, q0, q1);
            if (d2 >= r2) continue;

            const bool isAdj = oracle::is1Ring(ring, u0, v0) || oracle::is1Ring(ring, u0, v1)
                            || oracle::is1Ring(ring, u1, v0) || oracle::is1Ring(ring, u1, v1);
            if (isAdj && d2 >= oracle::CREASE_R2) continue;

            const V3 q0r = oracle::readV3(sc.rest, v0), q1r = oracle::readV3(sc.rest, v1);
            const float restD2 = oracle::edgeDistSq(p0r, p1r, q0r, q1r);
            const V3 delta = closestDeltaEdgeEdge(p0, p1, q0, q1);
            const Role role = classifyRole(edgeLobe[e], edgeLobe[o], d2, restD2);
            pool.ee[e].push_back({d2, o, restD2, delta, role});
        }
    }

    // Cross-check exhaustive pool against frozen `fcd_bench::oracle::evaluate`.
    const int allCap = static_cast<int>(std::max(mesh.faceCount, mesh.edgeCount));
    const auto allRef = oracle::evaluate(mesh, pos, kQueryRadius, allCap);

    std::unordered_set<uint64_t> ourVt, ourEe;
    ourVt.reserve(static_cast<size_t>(allRef.vtAllCount) * 2 + 16);
    ourEe.reserve(static_cast<size_t>(allRef.eeAllCount) * 2 + 16);
    for (uint32_t v = 0; v < vCount; ++v) {
        for (const auto& c : pool.vt[v]) ourVt.insert(oracle::packKey(v, c.id));
    }
    for (uint32_t e = 0; e < eCount; ++e) {
        for (const auto& c : pool.ee[e]) ourEe.insert(oracle::packKey(e, c.id));
    }
    if (ourVt.size() != static_cast<size_t>(allRef.vtAllCount) || ourVt != allRef.vtTopK) {
        throw std::runtime_error("exhaustive VT pool disagrees with frozen CPU oracle");
    }
    if (ourEe.size() != static_cast<size_t>(allRef.eeAllCount) || ourEe != allRef.eeTopK) {
        throw std::runtime_error("exhaustive EE pool disagrees with frozen CPU oracle");
    }

    return pool;
}

void verifyTieGroups(const std::vector<fcd_bench::TieGroup>& groups, const std::unordered_set<uint64_t>& emitted) {
    for (const auto& g : groups) {
        int hit = 0;
        for (uint64_t key : g.members) {
            if (emitted.count(key) && ++hit == g.slots) break;
        }
        if (hit != g.slots) {
            throw std::runtime_error("nearest-K selection disagrees with frozen CPU oracle tie groups");
        }
    }
}

struct RoleCounts {
    uint64_t total = 0;
    std::array<uint64_t, 4> byRole{{0, 0, 0, 0}};

    void add(Role r) {
        ++total;
        ++byRole[static_cast<size_t>(r)];
    }
};

struct EvalSummary {
    int n = 0;
    bool reversed = false;
    const char* poseName = "";
    int k = -1; // -1 denotes All

    uint32_t activeCoreCount = 0;
    uint32_t coreToMinus = 0;
    uint32_t coreToPlus = 0;
    uint32_t coreBothSides = 0;

    uint32_t activeMinusCount = 0;
    uint32_t minusToCore = 0;

    uint32_t activePlusCount = 0;
    uint32_t plusToCore = 0;

    RoleCounts coreVtRoles; // Selected VT pairs owned by active Core vertices
    RoleCounts allVtRoles;  // Selected VT pairs across all vertices
    RoleCounts allEeRoles;  // Selected EE pairs across all canonical edge owners
};

EvalSummary evaluateBudget(
    const RibbonScene& sc,
    const fcd::CollisionMesh& mesh,
    const std::vector<float>& pos,
    const ExhaustivePool& pool,
    const PoseSpec& pose,
    int k
) {
    EvalSummary s;
    s.n = sc.n;
    s.reversed = sc.reversed;
    s.poseName = pose.name;
    s.k = k;

    const float critR2 = kCritRadius * kCritRadius;
    std::unordered_set<uint64_t> emittedVt, emittedEe;
    const size_t vtCap = k > 0 ? static_cast<size_t>(mesh.vertexCount) * static_cast<size_t>(k) : static_cast<size_t>(mesh.vertexCount) * 64u;
    const size_t eeCap = k > 0 ? static_cast<size_t>(mesh.edgeCount) * static_cast<size_t>(k) : static_cast<size_t>(mesh.edgeCount) * 128u;
    emittedVt.reserve(vtCap);
    emittedEe.reserve(eeCap);

    for (uint32_t v = 0; v < mesh.vertexCount; ++v) {
        const auto chosen = selectNearestK(pool.vt[v], k);
        bool hasMinus = false, hasPlus = false, hasCoreFromMinus = false, hasCoreFromPlus = false;
        uint32_t coverMinusCount = 0, coverPlusCount = 0;

        for (const auto& c : chosen) {
            if (!emittedVt.insert(oracle::packKey(v, c.id)).second) {
                throw std::runtime_error("duplicate VT pair emitted");
            }
            s.allVtRoles.add(c.role);
            if (sc.activeCore[v]) {
                s.coreVtRoles.add(c.role);
            }

            if (c.d2 < critR2 && covers(mesh, pos, v, c.id)) {
                const Region fReg = sc.faceRegion[c.id];
                if (sc.activeCore[v] && fReg == Region::FlapMinus) {
                    hasMinus = true;
                    ++coverMinusCount;
                } else if (sc.activeCore[v] && fReg == Region::FlapPlus) {
                    hasPlus = true;
                    ++coverPlusCount;
                } else if (sc.activeMinus[v] && fReg == Region::Core) {
                    hasCoreFromMinus = true;
                } else if (sc.activePlus[v] && fReg == Region::Core) {
                    hasCoreFromPlus = true;
                }
            }
        }

        if (sc.activeCore[v]) {
            ++s.activeCoreCount;
            if (hasMinus) ++s.coreToMinus;
            if (hasPlus) ++s.coreToPlus;
            if (hasMinus && hasPlus) ++s.coreBothSides;
            if (k < 0 && std::string(pose.name) == "offcenter_sheared") {
                if (coverMinusCount != 1u || coverPlusCount != 1u) {
                    throw std::runtime_error("sheared pose did not project inside a unique covering face");
                }
            }
        } else if (sc.activeMinus[v]) {
            ++s.activeMinusCount;
            if (hasCoreFromMinus) ++s.minusToCore;
        } else if (sc.activePlus[v]) {
            ++s.activePlusCount;
            if (hasCoreFromPlus) ++s.plusToCore;
        }
    }

    for (uint32_t e = 0; e < mesh.edgeCount; ++e) {
        const auto chosen = selectNearestK(pool.ee[e], k);
        for (const auto& c : chosen) {
            if (!emittedEe.insert(oracle::packKey(e, c.id)).second) {
                throw std::runtime_error("duplicate EE pair emitted");
            }
            s.allEeRoles.add(c.role);
        }
    }

    auto checkRoleSum = [](const RoleCounts& rc) {
        const uint64_t sum = rc.byRole[0] + rc.byRole[1] + rc.byRole[2] + rc.byRole[3];
        if (sum != rc.total) throw std::runtime_error("role partition does not sum to total");
    };
    checkRoleSum(s.coreVtRoles);
    checkRoleSum(s.allVtRoles);
    checkRoleSum(s.allEeRoles);

    // Cross-check K = 4, 8, 16 directly against `fcd_bench::oracle::evaluate(mesh, pos, r, K)`.
    if (k > 0) {
        const auto ref = oracle::evaluate(mesh, pos, kQueryRadius, k);
        if (emittedVt.size() != ref.vtTopK.size() || emittedEe.size() != ref.eeTopK.size()) {
            throw std::runtime_error("emitted Top-K size disagrees with frozen CPU oracle");
        }
        verifyTieGroups(ref.vtTopKGroups, emittedVt);
        verifyTieGroups(ref.vtCritGroups, emittedVt);
        verifyTieGroups(ref.eeTopKGroups, emittedEe);
        verifyTieGroups(ref.eeCritGroups, emittedEe);
    } else {
        // Exhaustive `All` must achieve 100% solver-required normal-projection coverage on every surface.
        if (s.coreToMinus != s.activeCoreCount ||
            s.coreToPlus != s.activeCoreCount ||
            s.coreBothSides != s.activeCoreCount ||
            s.minusToCore != s.activeMinusCount ||
            s.plusToCore != s.activePlusCount) {
            throw std::runtime_error("exhaustive All failed to achieve 100% normal-projection coverage");
        }
    }

    return s;
}

double pct(uint64_t num, uint64_t den) {
    return den == 0 ? 0.0 : (100.0 * static_cast<double>(num) / static_cast<double>(den));
}

std::string kLabel(int k) {
    return k < 0 ? "All" : ("K=" + std::to_string(k));
}

void printCsvHeader() {
    std::puts(
        "n,pitch_mm,reversed,pose,k,"
        "active_core,core_to_minus,core_to_plus,core_both_sides,"
        "active_minus,minus_to_core,active_plus,plus_to_core,"
        "core_vt_total,core_vt_opp_minus_crit,core_vt_opp_plus_crit,core_vt_cross_noncrit,core_vt_same_local,"
        "vt_total,vt_opp_minus_crit,vt_opp_plus_crit,vt_cross_noncrit,vt_same_local,"
        "ee_total,ee_opp_minus_crit,ee_opp_plus_crit,ee_cross_noncrit,ee_same_local"
    );
}

void printCsvRow(const EvalSummary& s, double pitchMm) {
    const std::string ks = s.k < 0 ? "all" : std::to_string(s.k);
    std::printf(
        "%d,%.4f,%d,%s,%s,"
        "%u,%u,%u,%u,"
        "%u,%u,%u,%u,"
        "%llu,%llu,%llu,%llu,%llu,"
        "%llu,%llu,%llu,%llu,%llu,"
        "%llu,%llu,%llu,%llu,%llu\n",
        s.n, pitchMm, s.reversed ? 1 : 0, s.poseName, ks.c_str(),
        s.activeCoreCount, s.coreToMinus, s.coreToPlus, s.coreBothSides,
        s.activeMinusCount, s.minusToCore, s.activePlusCount, s.plusToCore,
        static_cast<unsigned long long>(s.coreVtRoles.total),
        static_cast<unsigned long long>(s.coreVtRoles.byRole[0]),
        static_cast<unsigned long long>(s.coreVtRoles.byRole[1]),
        static_cast<unsigned long long>(s.coreVtRoles.byRole[2]),
        static_cast<unsigned long long>(s.coreVtRoles.byRole[3]),
        static_cast<unsigned long long>(s.allVtRoles.total),
        static_cast<unsigned long long>(s.allVtRoles.byRole[0]),
        static_cast<unsigned long long>(s.allVtRoles.byRole[1]),
        static_cast<unsigned long long>(s.allVtRoles.byRole[2]),
        static_cast<unsigned long long>(s.allVtRoles.byRole[3]),
        static_cast<unsigned long long>(s.allEeRoles.total),
        static_cast<unsigned long long>(s.allEeRoles.byRole[0]),
        static_cast<unsigned long long>(s.allEeRoles.byRole[1]),
        static_cast<unsigned long long>(s.allEeRoles.byRole[2]),
        static_cast<unsigned long long>(s.allEeRoles.byRole[3])
    );
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool csvMode = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--csv") {
                csvMode = true;
            } else {
                std::fprintf(stderr, "Usage: %s [--csv]\n", argv[0]);
                return 2;
            }
        }

        constexpr int kResolutions[] = {10, 12, 14, 16};
        constexpr int kBudgets[] = {4, 8, 16, -1};

        struct MeshInfo {
            int n;
            double pitchMm;
            uint32_t vertices, faces, edges, activeCore;
        };
        std::vector<MeshInfo> meshInfos;
        std::vector<std::pair<EvalSummary, double>> allResults;

        for (int n : kResolutions) {
            for (int revInt : {0, 1}) {
                const bool reversed = (revInt != 0);
                const RibbonScene sc = makeRibbonScene(n, reversed);
                const fcd::CollisionMesh mesh(
                    sc.rest.data(),
                    static_cast<uint32_t>(sc.rest.size() / 3),
                    sc.faces.data(),
                    static_cast<uint32_t>(sc.faces.size() / 3)
                );
                verifyMeshTopologyAndRestIsolation(sc, mesh);

                const double pitchMm = 1000.0 * sc.pitch;
                for (const auto& pose : kPoses) {
                    const auto pos = evaluatePose(sc, pose);
                    const auto pool = buildExhaustiveCandidates(sc, mesh, pos);
                    for (int k : kBudgets) {
                        const auto summary = evaluateBudget(sc, mesh, pos, pool, pose, k);
                        if (!reversed && std::string(pose.name) == "symmetric" && k == -1) {
                            meshInfos.push_back({
                                n, pitchMm, mesh.vertexCount, mesh.faceCount, mesh.edgeCount,
                                summary.activeCoreCount
                            });
                        }
                        allResults.emplace_back(summary, pitchMm);
                    }
                }
            }
        }

        // Verify order-invariance of bilateral coverage (`core_both_sides`) and mirrored one-sided tie behavior.
        for (size_t i = 0; i < allResults.size(); ++i) {
            const auto& a = allResults[i].first;
            if (a.reversed) continue;
            for (size_t j = 0; j < allResults.size(); ++j) {
                const auto& b = allResults[j].first;
                if (!b.reversed || a.n != b.n || a.k != b.k || std::string(a.poseName) != b.poseName) continue;
                if (a.coreBothSides != b.coreBothSides) {
                    throw std::runtime_error("bilateral core_both_sides coverage differed under index reversal");
                }
                if (std::string(a.poseName) != "symmetric") {
                    if (a.coreToMinus != b.coreToMinus || a.coreToPlus != b.coreToPlus ||
                        a.minusToCore != b.minusToCore || a.plusToCore != b.plusToCore) {
                        throw std::runtime_error("non-tied offcenter coverage differed under index reversal");
                    }
                } else {
                    if (a.coreToMinus != b.coreToPlus || a.coreToPlus != b.coreToMinus) {
                        throw std::runtime_error("symmetric tie-break did not mirror cleanly under index reversal");
                    }
                }
            }
        }

        if (csvMode) {
            printCsvHeader();
            for (const auto& [row, pitchMm] : allResults) {
                printCsvRow(row, pitchMm);
            }
            return 0;
        }

        std::puts("# Within-Body Two-Opposing-Patches Pinch — Nearest-Only Baseline (K = 4 / 8 / 16 vs All)\n");
        std::puts("All checks passed: compCount == 1, uniform rest grid, cross-patch restDist > 7.5 mm & hops > 4,");
        std::puts("100% agreement with `fcd_bench::oracle::evaluate(mesh, pos, r, K)` across normal & reversed orders.\n");

        std::puts("## Single-Body Uniform Ribbon Geometry\n");
        std::puts("| n | Pitch (mm) | Vertices | Faces | Edges | Active Core Verts (`[-10,+10]^2` mm) |");
        std::puts("|---:|---:|---:|---:|---:|---:|");
        for (const auto& m : meshInfos) {
            std::printf("| %d | %.2f | %u | %u | %u | %u |\n",
                        m.n, m.pitchMm, m.vertices, m.faces, m.edges, m.activeCore);
        }

        for (const auto& pose : kPoses) {
            std::printf(
                "\n## Pose: `%s` (g- = %.2f mm, g+ = %.2f mm, shear = [%.2f, %.2f] mm, reversed = 0)\n\n",
                pose.name, 1000.0 * pose.gMinus, 1000.0 * pose.gPlus,
                1000.0 * pose.shearY, 1000.0 * pose.shearZ
            );
            std::puts("| n | Pitch | Budget | Core -> Flap- | Core -> Flap+ | Core Both Sides | Flap- -> Core | Flap+ -> Core | Active-Core VT (opp- / opp+ / noncrit / local) | Full-Mesh EE (opp- / opp+ / noncrit / local) |");
            std::puts("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|");
            for (const auto& [s, pitchMm] : allResults) {
                if (s.reversed || std::string(s.poseName) != pose.name) continue;
                std::printf(
                    "| %d | %.2f mm | %-4s | %u/%u (%.1f%%) | %u/%u (%.1f%%) | **%u/%u (%.1f%%)** | %u/%u (%.1f%%) | %u/%u (%.1f%%) | %llu / %llu / %llu / %llu | %llu / %llu / %llu / %llu |\n",
                    s.n, pitchMm, kLabel(s.k).c_str(),
                    s.coreToMinus, s.activeCoreCount, pct(s.coreToMinus, s.activeCoreCount),
                    s.coreToPlus, s.activeCoreCount, pct(s.coreToPlus, s.activeCoreCount),
                    s.coreBothSides, s.activeCoreCount, pct(s.coreBothSides, s.activeCoreCount),
                    s.minusToCore, s.activeMinusCount, pct(s.minusToCore, s.activeMinusCount),
                    s.plusToCore, s.activePlusCount, pct(s.plusToCore, s.activePlusCount),
                    static_cast<unsigned long long>(s.coreVtRoles.byRole[0]),
                    static_cast<unsigned long long>(s.coreVtRoles.byRole[1]),
                    static_cast<unsigned long long>(s.coreVtRoles.byRole[2]),
                    static_cast<unsigned long long>(s.coreVtRoles.byRole[3]),
                    static_cast<unsigned long long>(s.allEeRoles.byRole[0]),
                    static_cast<unsigned long long>(s.allEeRoles.byRole[1]),
                    static_cast<unsigned long long>(s.allEeRoles.byRole[2]),
                    static_cast<unsigned long long>(s.allEeRoles.byRole[3])
                );
            }
        }
        std::puts("\nNote: Under `reversed = 1`, `core_both_sides` is identical in every row; `symmetric` mirrors `Core -> Flap-` and `Core -> Flap+`, and both `offcenter` poses are 100% invariant. Use `--csv` for all `reversed = 0, 1` rows.");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
