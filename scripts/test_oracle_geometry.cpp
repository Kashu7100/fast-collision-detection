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
    // 32K shear, step 6. An exact projection outside the critical radius
    // rounds to the cutoff, which the strict comparison must exclude.
    {
        const V3 p{-0x1.04967ep-2f, 0x1.fe703ap-12f, 0x1.a52694p-3f};
        const V3 f[] = {{-0x1.05e4ep-2f, 0x1.0c75dep-8f, 0x1.9af33ep-3f},
                        {-0x1.05e4ep-2f, 0x1.0a5d9p-8f, 0x1.a4a032p-3f},
                        {-0x1.010e66p-2f, 0x1.125636p-8f, 0x1.9af33ep-3f}};
        std::array<int, 3> order{0, 1, 2};
        do {
            const float d = triDistSq(f[order[0]], f[order[1]], f[order[2]], p);
            check(d == 0x1.d7dbf4p-17f, "VT critical cutoff");
        } while (std::next_permutation(order.begin(), order.end()));
    }
    // Rotated Crossing, frame 25. Expected values use rational barycentric coordinates.
    auto checkRank = [](V3 p, std::array<V3, 3> near, std::array<V3, 3> far, float expected) {
        std::array<int, 3> order{0,1,2};
        do {
            const auto project = [&](const std::array<V3, 3>& f) {
                return triDistSq(f[order[0]], f[order[1]], f[order[2]], p);
            };
            const float d = project(near);
            check(std::abs(d - expected) <= std::nextafter(expected, 1.0f) - expected, "near-corner VT projection");
            check(d < project(far), "near-corner VT ranking");
        } while (std::next_permutation(order.begin(), order.end()));
    };
    // Vertex 4347, faces 863 and 861.
    checkRank(V3{0.1144802198f, 0.1892322004f, -0.09474383295f},
          {V3{0.1190956533f, 0.19673343f, -0.09811099619f},
           V3{0.114473775f, 0.1892377883f, -0.09474060684f},
           V3{0.1191993505f, 0.1933102906f, -0.09238934517f}},
          {V3{0.1143688932f, 0.192661956f, -0.1004616618f},
           V3{0.1097628847f, 0.1851525754f, -0.09709919989f},
           V3{0.114473775f, 0.1892377883f, -0.09474060684f}},
          8.316729726797808e-11f);
    // Vertex 5864, faces 3847 and 3972.
    checkRank(V3{0.0249590911f, 0.03162544593f, -0.0009860461578f},
          {V3{0.02496474423f, 0.03495388478f, -0.006762376986f},
           V3{0.02010398917f, 0.02766512707f, -0.003272539005f},
           V3{0.02495629154f, 0.0316278711f, -0.0009846463799f}},
          {V3{0.02010398917f, 0.02766512707f, -0.003272539005f},
           V3{0.02010398917f, 0.02433178946f, 0.002500972711f},
           V3{0.02495629154f, 0.0316278711f, -0.0009846463799f}},
          1.5678264499545413e-11f);
    // Vertex 7864, faces 7785 and 7786.
    checkRank(V3{0.09994214028f, -0.006005674601f, 0.2159257233f},
          {V3{0.09998782724f, -0.002711899579f, 0.2101293653f},
           V3{0.09529488534f, -0.01014599204f, 0.2135353088f},
           V3{0.09994176775f, -0.006005354226f, 0.2159259021f}},
          {V3{0.09998782724f, -0.002711899579f, 0.2101293653f},
           V3{0.09994176775f, -0.006005354226f, 0.2159259021f},
           V3{0.104656525f, 0.001409851015f, 0.212509051f}},
          2.733805925438655e-13f);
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
