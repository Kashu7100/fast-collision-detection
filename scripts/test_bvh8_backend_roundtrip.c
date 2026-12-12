// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA.
//
// Amortized BVH8 (bvh_stride > 1) queries at positions extrapolated from the motion since its
// previous detection. After a detour through another backend, that "previous detection" is many
// frames old, so the extrapolation must not treat the whole detour as one detection interval.
// Two 10x10 sheets: the upper one starts 50 mm above the lower one, settles to 2 mm while
// ST-kNN runs, and then rests there for four frames. Back on BVH8, the resting 2 mm frame must
// report the same contacts as a fresh detector.
#include "fast_collision.h"
#include <stdio.h>

enum { N = 10, kVerts = 2 * (N + 1) * (N + 1), kFaces = 2 * 2 * N * N };
static const float kRadius = 0.0075f;
static uint32_t faces[3 * kFaces];

static void frame(float gap, float* pos) {
    for (int layer = 0; layer < 2; ++layer) {
        for (int j = 0; j <= N; ++j) {
            for (int i = 0; i <= N; ++i) {
                float* p = pos + 3 * (layer * (N + 1) * (N + 1) + j * (N + 1) + i);
                p[0] = 0.01f * i + (layer ? 0.003f : 0.0f);
                p[1] = 0.01f * j + (layer ? 0.004f : 0.0f);
                p[2] = layer ? gap : 0.0f;
            }
        }
    }
}

static unsigned detect(FcdDetector* d, float gap) {
    float pos[3 * kVerts];
    FcdDetectStats stats;
    frame(gap, pos);
    if (fcd_detect(d, pos, kRadius, NULL, NULL, NULL, NULL, &stats) != 0) return 0xFFFFFFFFu;
    return stats.vt_count;
}

int main(void) {
    uint32_t* f = faces;
    for (int layer = 0; layer < 2; ++layer) {
        const uint32_t base = (uint32_t)(layer * (N + 1) * (N + 1));
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < N; ++i) {
                const uint32_t a = base + (uint32_t)(j * (N + 1) + i), b = a + 1, c = a + N + 1, d = c + 1;
                *f++ = a; *f++ = b; *f++ = d;
                *f++ = a; *f++ = d; *f++ = c;
            }
        }
    }
    float rest[3 * kVerts];
    frame(0.05f, rest);
    FcdConfig config;
    fcd_default_config(FCD_BACKEND_BVH8, kRadius, &config);
    config.bvh_stride = 2;

    FcdDetector* fresh = fcd_create(rest, kVerts, faces, kFaces, &config);
    FcdDetector* det = fcd_create(rest, kVerts, faces, kFaces, &config);
    if (!fresh || !det) return 2;
    const unsigned expected = detect(fresh, 0.002f);

    detect(det, 0.05f);          // step 0: BVH8 detection, upper sheet far away
    detect(det, 0.05f);          // step 1: amortized skip
    fcd_set_backend(det, FCD_BACKEND_ST_KNN);
    const float settle[] = {0.04f, 0.03f, 0.02f, 0.01f};
    for (int k = 0; k < 4; ++k) detect(det, settle[k]);   // steps 2..5: settling
    for (int k = 0; k < 4; ++k) detect(det, 0.002f);       // steps 6..9: at rest
    fcd_set_backend(det, FCD_BACKEND_BVH8);
    const unsigned got = detect(det, 0.002f);              // step 10: a BVH8 detection step, still at rest

    printf("fresh BVH8: %u VT pairs; BVH8 after an ST-kNN detour: %u VT pairs\n", expected, got);
    fcd_destroy(fresh);
    fcd_destroy(det);
    return (expected == 0 || got != expected) ? 1 : 0;
}
