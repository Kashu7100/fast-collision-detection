// clang++ -O2 -std=c++17 scripts/test_oracle_geometry.cpp cuda/src/collision_mesh.cpp -o /tmp/test-oracle
#include "../cuda/bench/oracle.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>

using namespace fcd_bench::oracle;

static void check(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}

int main() {
    for (float gap : {0.001f, 0.004f}) {
        std::vector<float> rest{0,0,0, 0,0.01f,0, 0.02f,0,0, 0.008f,0,gap};
        auto frame = rest;
        frame[4] = 0;
        std::array<uint32_t, 3> face{0,1,2};
        do {
            const fcd::CollisionMesh mesh(rest.data(), 4, face.data(), 1);
            const auto result = evaluate(mesh, frame, 0.003f);
            check(result.vtTopK.count(packKey(3,0)) == (gap < 0.003f), "collapsed VT Top-4");
            check(result.vtCrit.count(packKey(3,0)) == (gap < 0.0015f), "collapsed VT critical");
        } while (std::next_permutation(face.begin(), face.end()));
    }
    const float rise = 5 * std::tan(0.01 * std::acos(-1.0) / 180);
    {
        const std::vector<float> frame{-5,0,0, 5,0,0, 0,0,-5, -5,-rise,0.001f, 5,rise,0.001f, 0,0,5.001f};
        const uint32_t faces[]{0,1,2, 3,4,5};
        const fcd::CollisionMesh mesh(frame.data(), 6, faces, 2);
        auto edge = [&](uint32_t a, uint32_t b) {
            for (uint32_t i = 0; i < mesh.edgeCount; ++i)
                if (mesh.edges[2*i] == a && mesh.edges[2*i+1] == b) return i;
            std::abort();
        };
        const auto i = edge(0,1), j = edge(3,4);
        const auto result = evaluate(mesh, frame, 0.0011f);
        check(result.eeTopK.count(packKey(std::min(i,j), std::max(i,j))), "skew crossing absent from Top-4");
    }
    struct Case { V3 a, b, c, d; float expected; };
    const Case cases[] = {
        {{-5,0,0},{5,0,0},{-5,-rise,0.001f},{5,rise,0.001f},0.001f*0.001f},
        {{0,0,0},{1,0,0},{2,-1,1},{2,1,1},2},
        {{0,0,0},{2,0,0},{1,1,0},{3,1,0},1},
        {{0,0,0},{1,0,0},{3,0,0},{4,0,0},4},
        {{1,2,0},{1,2,0},{0,0,0},{2,0,0},4},
        {{0,0,0},{0,0,0},{1,2,2},{1,2,2},9},
    };
    for (const auto& k : cases) {
        for (float x : {0.0f, 64.0f}) {
            const V3 shift{x,0,0};
            for (unsigned order = 0; order < 8; ++order) {
                V3 a = k.a + shift, b = k.b + shift, c = k.c + shift, d = k.d + shift;
                if (order & 1) std::swap(a,b);
                if (order & 2) std::swap(c,d);
                if (order & 4) { std::swap(a,c); std::swap(b,d); }
                check(std::abs(edgeDistSq(a,b,c,d) - k.expected) <= k.expected * 1e-6f, "finite EE distance");
            }
        }
    }
    {
        // A flat disc whose centre has 12 neighbours. Every face within range of the centre touches
        // it or a neighbour and lies 3.9 mm away, outside the crease radius.
        const uint32_t n = 12;
        const double step = 2 * std::acos(-1.0) / n;
        std::vector<float> pos(3 * (1 + 2 * n), 0.0f);
        std::vector<uint32_t> faces;
        for (uint32_t i = 0; i < n; ++i) {
            pos[3 * (1 + i)] = 0.004f * std::cos(i * step);
            pos[3 * (1 + i) + 2] = 0.004f * std::sin(i * step);
            pos[3 * (1 + n + i)] = 0.008f * std::cos((i + 0.5) * step);
            pos[3 * (1 + n + i) + 2] = 0.008f * std::sin((i + 0.5) * step);
            const uint32_t r0 = 1 + i, r1 = 1 + (i + 1) % n, o0 = 1 + n + i, o1 = 1 + n + (i + 1) % n;
            faces.insert(faces.end(), {0, r0, r1, r0, o0, r1, r1, o0, o1});
        }
        const fcd::CollisionMesh mesh(pos.data(), 1 + 2 * n, faces.data(), 3 * n);
        for (uint64_t key : evaluate(mesh, pos, 0.0075f).vtTopK) {
            check(key >> 32 != 0, "face beside a 12-neighbour vertex counted as a contact");
        }
    }
    std::puts("CPU oracle geometry passed");
}
