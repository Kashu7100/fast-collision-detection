// Link against FastCollisionC (Metal) or FastCollisionCUDA (add -lm). A flat disc whose centre has
// n neighbors: every face near the centre touches it or a neighbor 3.9 mm away, outside the crease
// radius, so the centre has no VT contact. The neighbor table used to keep only 8.
#include "fast_collision.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    const unsigned spokes[] = {8, 9, 16};
    unsigned failures = 0;
    for (int backend = FCD_BACKEND_ST_KNN; backend <= FCD_BACKEND_GRID_HASH; ++backend) {
        for (size_t i = 0; i < 3; ++i) {
            const unsigned n = spokes[i];
            float pos[3 * 33] = {0};
            uint32_t tris[9 * 16], vtV[1024], vtF[1024];
            for (unsigned k = 0; k < n; ++k) {
                const float a = 6.2831853f * k / n, b = 6.2831853f * (k + 0.5f) / n;
                pos[3 * (1 + k)] = 0.004f * cosf(a), pos[3 * (1 + k) + 2] = 0.004f * sinf(a);
                pos[3 * (1 + n + k)] = 0.008f * cosf(b), pos[3 * (1 + n + k) + 2] = 0.008f * sinf(b);
                const uint32_t r0 = 1 + k, r1 = 1 + (k + 1) % n, o0 = 1 + n + k, o1 = 1 + n + (k + 1) % n;
                const uint32_t t[9] = {0, r0, r1, r0, o0, r1, r1, o0, o1};
                for (int j = 0; j < 9; ++j) tris[9 * k + j] = t[j];
            }
            FcdConfig config;
            fcd_default_config((FcdBackend)backend, 0.0075f, &config);
            config.hash_stride = 1;
            config.max_vt_pairs = 1024;
            FcdDetector* detector = fcd_create(pos, 1 + 2 * n, tris, 3 * n, &config);
            if (!detector) return 2;
            unsigned centre = 0;
            for (int step = 0; step < 3; ++step) {
                FcdDetectStats stats;
                if (fcd_detect(detector, pos, 0.0075f, vtV, vtF, NULL, NULL, &stats) != 0) return 2;
                for (uint32_t k = 0; k < stats.vt_count; ++k) centre += vtV[k] == 0;
            }
            fcd_destroy(detector);
            if (centre) {
                fprintf(stderr, "backend %d, %u neighbors: %u centre VT pairs\n", backend, n, centre);
                ++failures;
            }
        }
    }
    return failures != 0;
}
