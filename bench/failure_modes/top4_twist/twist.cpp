// Five substeps of a closing fold. Only the CPU K=4 solution feeds back.
#include "fast_collision.h"
#include "cuda/bench/oracle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace twist {
namespace oracle = fcd_bench::oracle;
using V = oracle::D3;
using Id = uint32_t;
using Mesh = fcd::CollisionMesh;
using Positions = std::vector<V>;
V operator+(V p, V q) { return {p.x + q.x, p.y + q.y, p.z + q.z}; }
double length(V v) { return std::sqrt(dot(v, v)); }
double clamp01(double t) { return std::clamp(t, 0., 1.); }
void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

constexpr int nx = 20, nz = 21, cloth = nx * nz;
constexpr Id owner = 424;
constexpr double dt = 1. / 480, gap = .0015;
constexpr float radius = .0075f;
constexpr double tau = 6.283185307179586;
Positions rest(const Mesh& m) {
    Positions x;
    for (Id i = 0; i < m.vertexCount; ++i)
        x.push_back(oracle::toDouble(oracle::readV3(m.restPositions, i)));
    return x;
}
// Coplanar contact and an endpoint resting on the face are not crossings.
bool pierces(V p, V q, V a, V b, V c) {
    V ab = b - a, ac = c - a, n = cross(ab, ac);
    double s = dot(p - a, n), t = dot(q - a, n);
    if (s * t >= 0) return false;
    V offset = (p - a) + (s / (s - t)) * (q - p);
    double u = dot(cross(offset, ac), n), v = dot(cross(ab, offset), n);
    return u >= 0 && v >= 0 && u + v <= dot(n, n);
}

struct Pair {
    bool ee;
    Id i, j;
    bool operator<(const Pair& p) const { return std::tie(ee, i, j) < std::tie(p.ee, p.i, p.j); }
};
using Pairs = std::set<Pair>;

struct Search {
    const Mesh& m;
    const Id* face(Id i) const { return &m.faces[3 * i]; }
    const Id* edge(Id i) const { return &m.edges[2 * i]; }
};
using Weights = std::array<double, 4>;

// Signed coefficients of the closest-point difference. Find the orthogonal
// projection if it is inside a triangle, otherwise try its three edges.
Weights triangle(V p, V a, V b, V c) {
    V n = cross(b - a, c - a);
    double den = dot(n, n);
    if (den > 0) {
        double u = dot(cross(p - a, c - a), n) / den, v = dot(cross(b - a, p - a), n) / den;
        if (u >= 0 && v >= 0 && u + v <= 1) return {1, u + v - 1, -u, -v};
    }
    V pts[] = {a, b, c};
    double best = 1e30;
    Weights w{};
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        V d = pts[j] - pts[i], q = p - pts[i];
        double t = clamp01(dot(q, d) / std::max(dot(d, d), 1e-30));
        if (lenSq(q - t * d) < best) {
            best = lenSq(q - t * d);
            w = {1, 0, 0, 0};
            w[1 + i] = t - 1;
            w[1 + j] = -t;
        }
    }
    return w;
}

Weights segments(V a, V b, V c, V d) {
    V u = b - a, v = d - c, w = c - a, n = cross(u, v);
    double den = dot(n, n);
    double s = den > 0 ? clamp01(dot(cross(w, v), n) / den) : 0;
    double t = clamp01(dot(s * u - w, v) / std::max(dot(v, v), 1e-30));
    s = clamp01(dot(w + t * v, u) / std::max(dot(u, u), 1e-30));
    return {1 - s, s, t - 1, -t};
}

// A frictionless unilateral constraint, linearized at the start of the step.
struct Plane {
    std::array<Id, 4> ids;
    Weights w;
    V normal;
    double inv;
    V offset(const Positions& x) const {
        V v{};
        for (int j = 0; j < 4; ++j)
            v = v + w[j] * x[ids[j]];
        return v;
    }
    void project(Positions& x) const {
        double correction = (gap - dot(offset(x), normal)) * inv;
        if (correction > 0)
            for (int j = 0; j < 4; ++j)
                x[ids[j]] = x[ids[j]] + (w[j] * correction) * normal;
    }
};

Plane plane(const Search& g, Pair p, const Positions& x) {
    Plane c{};
    if (p.ee) {
        const Id *e = g.edge(p.i), *f = g.edge(p.j);
        c.ids = {e[0], e[1], f[0], f[1]};
        c.w = segments(x[e[0]], x[e[1]], x[f[0]], x[f[1]]);
    } else {
        const Id* t = g.face(p.j);
        c.ids = {p.i, t[0], t[1], t[2]};
        c.w = triangle(x[p.i], x[t[0]], x[t[1]], x[t[2]]);
    }
    V v = c.offset(x);
    double d = length(v), mass = 0;
    for (int j = 0; j < 4; ++j)
        mass += c.w[j] * c.w[j];
    if (mass > 1e-12 && d > 1e-12) {
        c.normal = (1 / d) * v;
        c.inv = 1 / mass;
    }
    return c;
}

struct Link {
    Id i, j;
    double distance, stiffness;
    void project(Positions& x) const {
        V delta = x[j] - x[i];
        double d = length(delta);
        if (d == 0) return;
        V push = (stiffness * (1 - distance / d) / 2) * delta;
        x[i] = x[i] + push;
        x[j] = x[j] - push;
    }
};

// Alternating Gauss-Seidel passes over stretch, shear and two-hop links.
struct Patch {
    Positions x, v;
    std::vector<Link> links;
    Patch(const Mesh& m) : x(rest(m)), v(cloth) {
        auto add = [&](Id a, Id b, double k) { links.push_back({a, b, length(x[a] - x[b]), k}); };
        for (unsigned k = 0; k < nz; k++)
            for (unsigned i = 0; i < nx; i++) {
                Id a = k * nx + i;
                if (i) add(a, a - 1, .75);
                if (k) add(a, a - nx, .75);
                if (i && k) {
                    add(a, a - nx - 1, .18);
                    add(a - 1, a - nx, .18);
                }
                if (i > 1) add(a, a - 2, .08);
                if (k > 1) add(a, a - 2 * nx, .08);
            }
    }
    void step(const Search& g, const Pairs& pairs, double h = dt) {
        auto old = x;
        std::vector<Plane> stencils;
        stencils.reserve(pairs.size());
        for (auto p : pairs) {
            auto c = plane(g, p, x);
            if (c.inv > 0) stencils.push_back(c);
        }
        for (Id j = 0; j < cloth; j++) {
            v[j].y -= 9.81 * h;
            x[j] = x[j] + h * v[j];
        }
        for (int pass = 0; pass < 5; pass++) {
            if (pass % 2)
                for (auto l = links.rbegin(); l != links.rend(); l++)
                    l->project(x);
            else
                for (auto& l : links)
                    l.project(x);
            for (auto& c : stencils)
                c.project(x);
        }
        for (Id j = 0; j < cloth; j++)
            v[j] = (.998 / h) * (x[j] - old[j]);
    }
};
bool nearGrid(Id a, Id b, int ring = 1) {
    return std::max(std::abs(int(a % nx) - int(b % nx)), std::abs(int(a / nx) - int(b / nx))) <= ring;
}
bool localPair(const Search& g, Pair q, int ring = 1) {
    if (q.ee) {
        auto a = g.edge(q.i), b = g.edge(q.j);
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < 2; ++k)
                if (nearGrid(a[j], b[k], ring)) return true;
    } else {
        auto f = g.face(q.j);
        for (int j = 0; j < 3; ++j)
            if (nearGrid(q.i, f[j], ring)) return true;
    }
    return false;
}

// Curl four rows through 180 degrees, with a small twist and ripples.
Mesh folded() {
    std::vector<float> x;
    std::vector<Id> f;
    double h = 0, z = 0;
    for (int k = 0; k < nz; ++k) {
        double turn = 0;
        if (k) {
            turn = .5 * tau * clamp01((k - 8.5) / 4.);
            h += .0082 * std::sin(turn);
            z += .0082 * std::cos(turn);
        }
        for (int i = 0; i < nx; i++) {
            double a = (i - 9.5) * .0082;
            double angle = -.13 * std::sin(.3 * k + .57) + .45 * (k - 10) / 10. + .145;
            double off = .00021 * (k - 10);
            double w = .002 * std::sin(37 * a + z * 16) + .00035 * std::sin(1.7 * k + .2 * i);
            double y = h + w;
            x.insert(x.end(), {float(a * std::cos(angle) - (z - .032) * std::sin(angle) + off), float(y),
                               float(a * std::sin(angle) + (z - .032) * std::cos(angle))});
            if (i && k) {
                Id d = k * nx + i, u = d - nx - 1;
                f.insert(f.end(), {u, u + nx, d, u, d, u + 1});
            }
        }
    }
    return Mesh(x.data(), Id(x.size() / 3), f.data(), Id(f.size() / 3));
}

void launch(Patch& sim, double rate = .93) {
    for (int k = 0; k < nz; k++)
        for (int i = 0; i < nx; i++) {
            double sign = std::clamp((10 - k) / 2., -1., 1.);
            double twist = 1. + .44 * std::sin(i * .26 + .8);
            sim.v[k * nx + i] = {.18 * sign, .5 * sign * twist * rate * radius / dt, -.085 * sign};
        }
}
using Reference = fcd_bench::ExactOracleResult;
Pairs contacts(const Reference& r) {
    Pairs pairs;
    for (auto key : r.vtTopK)
        pairs.insert({false, Id(key >> 32), Id(key)});
    for (auto key : r.eeTopK)
        pairs.insert({true, Id(key >> 32), Id(key)});
    return pairs;
}

#ifndef CPU_ONLY
struct Detector {
    std::unique_ptr<FcdDetector, decltype(&fcd_destroy)> handle{nullptr, fcd_destroy};
    std::vector<Id> v, f, e, o;
    Detector(const Mesh& m, FcdBackend backend) {
        FcdConfig cfg{};
        fcd_default_config(backend, radius, &cfg);
        cfg.hash_stride = 6;
        cfg.bvh_stride = 1;
        handle.reset(fcd_create(m.restPositions.data(), m.vertexCount, m.faces.data(), m.faceCount, &cfg));
        auto h = handle.get();
        check(h && fcd_edge_count(h) == m.edgeCount, "cannot create detector");
        if (backend == FCD_BACKEND_ST_KNN) fcd_set_fast_budget(h, 1);
        std::vector<Id> edges(m.edges.size());
        fcd_get_edges(h, edges.data());
        check(edges == m.edges, "different edge order");
        Id nv, ne;
        fcd_get_pair_capacity(h, &nv, &ne);
        v.resize(nv);
        f.resize(nv);
        e.resize(ne);
        o.resize(ne);
    }
    Pairs query(const Mesh& m, const std::vector<float>& p) {
        FcdDetectStats stats{};
        auto h = handle.get();
        check(fcd_detect(h, p.data(), radius, v.data(), f.data(), e.data(), o.data(), &stats) == 0,
              "detect failed");
        Id nv, ne;
        fcd_get_found_counts(h, &nv, &ne);
        check(nv == stats.vt_count && ne == stats.ee_count && nv <= v.size() && ne <= e.size(),
              "truncated output");
        Pairs pairs;
        std::vector<int> vt(m.vertexCount), ee(m.edgeCount);
        for (Id k = 0; k < nv; k++) {
            check(v[k] < m.vertexCount && f[k] < m.faceCount && ++vt[v[k]] <= 4, "bad VT or K");
            pairs.insert({false, v[k], f[k]});
        }
        for (Id k = 0; k < ne; k++) {
            check(e[k] < o[k] && o[k] < m.edgeCount && ++ee[e[k]] <= 4, "bad EE or K");
            pairs.insert({true, e[k], o[k]});
        }
        check(pairs.size() == nv + ne, "duplicate pair");
        std::printf("found VT %u/%zu EE %u/%zu  ", nv, v.size(), ne, e.size());
        return pairs;
    }
};
#endif

// Credit each current tie group at most once per slot, even in the union.
void coverage(const std::vector<fcd_bench::TieGroup>& groups, bool ee, const Pairs& pairs) {
    int hits = 0, total = 0;
    bool first = true;
    for (auto& group : groups) {
        int n = 0;
        for (auto k : group.members)
            n += pairs.count({ee, Id(k >> 32), Id(k)});
        if (first && n < group.slots) {
            auto k = group.members.front();
            std::printf(" [first deficient %s group %u/%u]", ee ? "EE" : "VT", Id(k >> 32), Id(k));
            first = false;
        }
        hits += std::min(n, group.slots);
        total += group.slots;
    }
    std::printf(" %d/%d", hits, total);
}

int piercings(const Search& g, const Positions& x, bool trace = false) {
    int hits = 0;
    for (Id e = 0; e < g.m.edgeCount; ++e) {
        auto a = g.edge(e);
        for (Id j = 0; j < g.m.faceCount; ++j) {
            if (localPair(g, {false, a[0], j}) || localPair(g, {false, a[1], j})) continue;
            auto f = g.face(j);
            if (pierces(x[a[0]], x[a[1]], x[f[0]], x[f[1]], x[f[2]])) {
                ++hits;
                if (trace) std::printf(" e%u/f%u", e, j);
            }
        }
    }
    return hits;
}

// Score raw lists. Apply the extra solver exclusion only after scoring.
Patch solve(const Search& g, const Patch& start, const Pairs& raw, const char* name, int expected = -1) {
    auto end = start;
    Pairs used;
    for (auto q : raw)
        if (!localPair(g, q)) used.insert(q);
    end.step(g, used);
    double motion = 0;
    for (int i = 0; i < cloth; i++)
        motion = std::max(motion, length(end.x[i] - start.x[i]));
    std::printf("%s used=%zu motion/r=%.6f", name, used.size(), motion / radius);
    int count = piercings(g, end.x, true);
    std::printf(" piercings=%d\n", count);
    if (expected >= 0) check(expected == count, "CPU reference outcome changed");
    return end;
}

struct History {
    std::array<Pairs, 3> lists;
    Pairs recent;
    Patch replay(int t, const char* name, const Search& g, const Patch& start, const Reference& ref,
                 const Pairs& raw, bool baseline = false) {
        lists[t % 3] = raw;
        recent.clear();
        for (auto& l : lists)
            recent.insert(l.begin(), l.end());
        std::printf("%s VT EE (one, trailing)", name);
        for (const Pairs* p : std::array<const Pairs*, 2>{&raw, &recent}) {
            coverage(ref.vtTopKGroups, false, *p);
            coverage(ref.eeTopKGroups, true, *p);
        }
        std::printf("  e%u now:", owner);
        for (auto q : raw)
            if (q.ee && q.i == owner) std::printf(" %u", q.j);
        std::printf("\n");
        return solve(g, start, raw, name, baseline ? (t == 5 ? 3 : 0) : -1);
    }
};

// Local witness on the straight chord between CPU states. A sign change of
// the signed volume alone would also accept intersections of infinite lines.
void traceCrossing(const Search& g, const Positions& x, const Positions& y, Id other) {
    auto a = g.edge(owner), b = g.edge(other);
    auto volume = [&](double t) {
        auto at = [&](Id i) { return x[i] + t * (y[i] - x[i]); };
        V p = at(a[0]), q = at(a[1]), u = at(b[0]), v = at(b[1]);
        return dot(u - p, cross(q - p, v - u));
    };
    double lo = 0, hi = 1, sign = volume(0);
    check(sign * volume(1) < 0, "no sign change");
    for (int i = 0; i < 48; ++i) {
        double mid = (lo + hi) / 2;
        if (sign * volume(mid) > 0)
            lo = mid;
        else
            hi = mid;
    }
    Positions z = x;
    for (Id i : {a[0], a[1], b[0], b[1]})
        z[i] = x[i] + hi * (y[i] - x[i]);
    auto c = plane(g, {true, owner, other}, z);
    check(length(c.offset(z)) < 1e-10 && std::min({c.w[0], c.w[1], -c.w[2], -c.w[3]}) > 0,
          "no interior meeting");
    std::printf("CPU chord e%u/e%u t=%.9f\n", owner, other, hi);
}

void controls(const Search& g, const Patch& start, const Positions& end, const std::vector<float>& p,
              const Pairs& cpu, const Pairs& recent) {
    auto all = oracle::evaluate(g.m, p, radius, std::max(g.m.edgeCount, g.m.faceCount));
    std::vector<Id> byRank;
    auto point = [&](Id i) { return oracle::readV3(p, i); };
    for (auto& group : all.eeTopKGroups) {
        if (Id(group.members.front() >> 32) != owner) continue;
        std::sort(group.members.begin(), group.members.end()); // Stable display within ties.
        if (byRank.empty()) check(group.members.size() == 1, "unexpected nearest tie");
        if (byRank.size() == 1) check(group.members.size() == 3, "expected a three-way tie");
        for (auto k : group.members) {
            Id other = Id(k);
            if (byRank.size() == 4 || byRank.size() == 5) {
                check(group.members.size() == 1 && !recent.count({true, owner, other}),
                      "tie or recent hit");
                traceCrossing(g, start.x, end, other);
            }
            auto a = g.edge(owner), b = g.edge(other);
            float d = std::sqrt(oracle::edgeDistSq(point(a[0]), point(a[1]), point(b[0]), point(b[1])));
            Pair q{true, owner, other};
            byRank.push_back(other);
            std::printf("rank=%zu edge=%u mm=%.6f tie=%zu local=%d last3=%zu\n", byRank.size(), other,
                        1e3 * d, group.members.size(), int(localPair(g, q)), recent.count(q));
        }
    }
    check(byRank.size() >= 7, "insufficient eligible edges");
    solve(g, start, recent, "union3", 3);
    // Intervene only on the CPU replay. Try each of the three tied contacts.
    for (int j = 1; j <= 3; ++j) {
        Pairs reduced = cpu;
        Pair drop{true, owner, byRank[j]};
        check(!localPair(g, drop) && reduced.erase(drop) == 1, "missing tied contact");
        std::printf("%u ", drop.j);
        solve(g, start, reduced, "drop", 3);
        for (int i = 4; i <= 6; i++) {
            Pairs swapped = reduced;
            Pair q{true, owner, byRank[i]};
            check(!localPair(g, q) && swapped.insert(q).second, "bad swap");
            std::printf("%u -> %u ", drop.j, q.j);
            solve(g, start, swapped, "swap", i == 6 ? 3 : 0);
        }
    }
    solve(g, start, contacts(oracle::evaluate(g.m, p, radius, 5)), "K5", 0);
    solve(g, start, contacts(all), "all", 0);
}

void run() {
    auto m = folded();
    Search g{m};
    Patch sim(m);
    launch(sim);
    check(!piercings(g, sim.x), "initial crossing");
    std::printf("vertices=%u faces=%u mean_edge_mm=%.5f initial=0\n", m.vertexCount, m.faceCount,
                1e3 * m.avgEdgeLen);
    History cpu;
#ifndef CPU_ONLY
    Detector hash(m, FCD_BACKEND_ST_KNN), bvh(m, FCD_BACKEND_BVH8);
    History st, exact;
#endif
    for (int t = 1; t <= 5; t++) {
        std::printf("\nstep %d\n", t);
        std::vector<float> p;
        for (V x : sim.x)
            p.insert(p.end(), {float(x.x), float(x.y), float(x.z)});
        auto ref = oracle::evaluate(m, p, radius, 4);
        auto current = contacts(ref);
        auto next = cpu.replay(t, "CPU", g, sim, ref, current, true);
#ifndef CPU_ONLY
        st.replay(t, "ST", g, sim, ref, hash.query(m, p));
        exact.replay(t, "BVH8", g, sim, ref, bvh.query(m, p));
#endif
        if (t == 5) controls(g, sim, next.x, p, current, cpu.recent);
        sim = std::move(next);
    }
}
} // namespace twist
int main() try {
    twist::run();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
