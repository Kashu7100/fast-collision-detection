// Link against FastCollisionCUDA after building the library with scripts/build_cuda.sh.
// Two perpendicular edges meet at their midpoints. Doubling all lengths moves the
// short edge's squared length across the former 1e-12f reciprocal cutoff.
#include "fast_collision.h"
#include <stdio.h>

static unsigned edge_id(const uint32_t edges[12], unsigned a, unsigned b) {
    for (unsigned i = 0; i < 6; ++i) {
        const unsigned v = edges[2*i], w = edges[2*i+1];
        if ((v == a && w == b) || (v == b && w == a)) return i;
    }
    return 6;
}

static int check(float s, int shift, int wide_first) {
    const uint32_t faces[] = {0, 1, 2, 3, 4, 5};
    float x[] = {
        -2*s, 0, 0,  2*s, 0, 0, -2*s, 0, 4*s,
        0, -s/2, 0,  0, s/2, 0,  0, -s/2, -s
    };
    if (shift) {
        for (unsigned i = 0; i < 6; ++i) x[3*i] -= s;
    }

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, wide_first ? 2*s : s/4, &cfg);
    cfg.max_ee_pairs = 48;
    cfg.hash_stride = 1;
    FcdDetector *det = fcd_create(x, 6, faces, 2, &cfg);
    if (!det) return 2;

    int result = 2;
    uint32_t edges[12], left[48], right[48], vt_cap = 0, ee_cap = 0;
    if (fcd_edge_count(det) != 6) goto done;
    fcd_get_edges(det, edges);
    const unsigned a = edge_id(edges, 0, 1), b = edge_id(edges, 3, 4);
    if (a >= 6 || b >= 6) goto done;
    fcd_get_pair_capacity(det, &vt_cap, &ee_cap);
    if (!ee_cap || ee_cap > 48) goto done;

    // A wide query can change candidate discovery. Only the narrow query is scored.
    for (int wide = wide_first; wide >= 0; --wide) {
        FcdDetectStats stats = {0};
        uint32_t vt = 0, ee = 0;
        if (fcd_detect(det, x, wide ? 2*s : s/4, NULL, NULL, left, right, &stats)) goto done;
        fcd_get_found_counts(det, &vt, &ee);
        if (vt > vt_cap || ee > ee_cap || vt != stats.vt_count || ee != stats.ee_count) goto done;
        unsigned hits = 0;
        for (uint32_t i = 0; i < ee; ++i) {
            const uint32_t u = left[i], v = right[i];
            if (u >= v || v >= 6) goto done;
            if ((u == a && v == b) || (u == b && v == a)) ++hits;
        }
        if (hits > 1) goto done;
        if (!wide) result = hits ? 0 : 1;
    }
done:
    fcd_destroy(det);
    return result;
}

int main(void) {
    int misses = 0;
    for (int scale = 0; scale < 2; ++scale) {
        const float s = scale ? 0x1p-19f : 0x1p-20f;
        for (int shift = 0; shift < 2; ++shift) {
            for (int wide_first = 0; wide_first < 2; ++wide_first) {
                const int rc = check(s, shift, wide_first);
                if (rc) {
                    fprintf(stderr, "%s at s=%a, shifted=%d, wide_first=%d\n",
                            rc == 1 ? "Missed crossing" : "Detector error", s, shift, wide_first);
                }
                if (rc == 2) return rc;
                misses += rc;
            }
        }
    }
    printf("ST-kNN short-edge crossings: %d/8\n", 8 - misses);
    return misses != 0;
}
