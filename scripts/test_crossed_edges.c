// Link against FastCollisionC (Metal) or FastCollisionCUDA after building the library.
#include "fast_collision.h"
#include <stdio.h>

// Move the crossing from the middle to the pointed end of one 48 x 2 mm triangle.
// Translations move the same pair relative to the hash grid. Coordinates are metres.
typedef struct {
    float offset[3];
    float slide;
    int axis;                 // cyclic permutation of x, y, z
} Placement;

static void crossed_strips(float pos[18], const Placement* placement, float gap) {
    const float xy[6][2] = {
        {-0.024f, -0.001f}, {0.024f, -0.001f}, {-0.024f, 0.001f},
        {-0.001f, -0.024f}, {-0.001f, 0.024f}, {0.001f, -0.024f}
    };
    for (int v = 0; v < 6; ++v) {
        const float p[3] = {xy[v][0] + (v < 3 ? 0 : placement->slide), xy[v][1], v < 3 ? 0 : gap};
        for (int k = 0; k < 3; ++k) pos[3 * v + (k + placement->axis) % 3] = p[k] + placement->offset[k];
    }
}

static int long_side(const uint32_t edge[2]) {
    const uint32_t ends[4][2] = {{0, 1}, {1, 2}, {3, 4}, {4, 5}};
    for (int s = 0; s < 4; ++s) {
        if ((edge[0] == ends[s][0] && edge[1] == ends[s][1]) ||
            (edge[0] == ends[s][1] && edge[1] == ends[s][0])) return s;
    }
    return -1;
}

static int edges_match(unsigned count, const uint32_t edge0[], const uint32_t edge1[],
                       const int sides[6], unsigned expected) {
    if (count != expected) return 0;
    unsigned seen = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (edge0[i] >= edge1[i] || edge1[i] >= 6) return 0;
        int a = sides[edge0[i]], b = sides[edge1[i]];
        int first = a < b ? a : b, second = a < b ? b : a;
        if (first < 0 || first > 1 || second < 2) return 0;
        seen |= 1u << (2 * first + second - 2);
    }
    return seen == (expected ? 0xfu : 0u);
}

int main(void) {
    const uint32_t orders[][6] = {{0, 1, 2, 3, 4, 5}, {3, 4, 5, 0, 1, 2}};
    const Placement places[] = {
        {{0, 0, 0}, 0, 0}, {{0.007f, -0.011f, 0.004f}, 0, 0},
        {{-0.012f, 0.007f, -0.009f}, 0, 0}, {{0.053f, 0.019f, 0.031f}, 0, 0},
        // The opposite centroid is in the neighbor on the far side of the midpoint cell.
        {{0.00799f, 0, 0}, 0.00836f, 0}, {{0.00799f, 0, 0}, 0.00936f, 0},
        {{0.00799f, 0, 0}, 0.024f, 0}, {{0.00799f, 0, 0}, 0.024f, 1},
        {{0.00799f, 0, 0}, 0.024f, 2}
    };
    const float radius = 0.0075f;
    // The middle frame also exercises removal of a previously cached pair.
    const float gaps[] = {0.001f, 0.012f, 0.001f};
    unsigned failures = 0;
    for (uint32_t stride = 1; stride <= 2; ++stride) {
        FcdConfig config;
        fcd_default_config(FCD_BACKEND_ST_KNN, radius, &config);
        config.hash_stride = stride;
        config.max_vt_pairs = config.max_ee_pairs = 24;
        for (size_t order = 0; order < sizeof orders / sizeof orders[0]; ++order) {
            float pos[18];
            crossed_strips(pos, &places[0], gaps[0]);
            FcdDetector* detector = fcd_create(pos, 6, orders[order], 2, &config);
            if (!detector || fcd_edge_count(detector) != 6) return 2;
            uint32_t edges[12];
            int sides[6];
            fcd_get_edges(detector, edges);
            for (int e = 0; e < 6; ++e) sides[e] = long_side(&edges[2 * e]);
            for (size_t i = 0; i < sizeof places / sizeof places[0]; ++i) {
                fcd_reset(detector);
                for (size_t frame = 0; frame < sizeof gaps / sizeof gaps[0]; ++frame) {
                    uint32_t vertex[24], face[24], edge0[24], edge1[24];
                    FcdDetectStats stats;
                    const unsigned expected = gaps[frame] < radius ? 4u : 0u;
                    // At the tip, vertex 1 is also in range of the moving face.
                    const unsigned expectedVt = expected && places[i].slide == 0.024f;
                    crossed_strips(pos, &places[i], gaps[frame]);
                    if (fcd_detect(detector, pos, radius, vertex, face, edge0, edge1, &stats) != 0) return 2;
                    if (!edges_match(stats.ee_count, edge0, edge1, sides, expected) ||
                        stats.vt_count != expectedVt || (expectedVt && (vertex[0] != 1 || face[0] != 1 - order))) {
                        fprintf(stderr, "stride %u, order %zu, placement %zu, frame %zu: incorrect pair set "
                                "(expected %u VT, %u EE; got %u VT, %u EE)\n",
                                stride, order, i, frame, expectedVt, expected, stats.vt_count, stats.ee_count);
                        ++failures;
                    }
                }
            }
            fcd_destroy(detector);
        }
    }
    return failures != 0;
}
