// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA. Every case puts a query a hair inside or outside the query radius of a
// feature whose exact distance is a single coordinate difference, so the answer is not in doubt:
//  1. a vertex next to the corner of a large face: the corner-region distance must not be
//     measured from another corner, which loses the last bits on a large face;
//  2. ST-kNN only: two perpendicular, disjoint edges whose gap is one float step above the
//     radius. The narrow-phase distance can round below it; the box test ST-kNN runs in front
//     of the narrow phase must still reject the pair.
#include "fast_collision.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const float kRadius = 0.0075f;

static float stepFloat(float f, int steps) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    bits += (uint32_t)steps;   // same sign and exponent for the small steps used here
    memcpy(&f, &bits, sizeof f);
    return f;
}

// A right triangle with its right angle at the origin and one free vertex at (x, 0, 0).
static unsigned vertexNearCorner(int backend, float length, float x) {
    const uint32_t face[3] = {0, 1, 2};
    const float pos[12] = {-length, 0, 0, 0, 0, 0, 0, length, 0, x, 0, 0};
    const uint32_t expected = x < kRadius ? 1u : 0u;
    FcdConfig config;
    fcd_default_config((FcdBackend)backend, kRadius, &config);
    config.hash_stride = 1;
    FcdDetector* detector = fcd_create(pos, 4, face, 1, &config);
    if (!detector) return 1;
    FcdDetectStats stats;
    unsigned failed = fcd_detect(detector, pos, kRadius, NULL, NULL, NULL, NULL, &stats) != 0;
    if (!failed && stats.vt_count != expected) {
        fprintf(stderr, "backend %d, face size %g, x %.9g: expected %u VT pairs, got %u\n",
                backend, length, x, expected, stats.vt_count);
        failed = 1;
    }
    fcd_destroy(detector);
    return failed;
}

// A long edge along x that ends at (p, 0, 0) and a short edge along y at x = q, with q - p just
// above the radius: the two must never be reported as a pair.
static unsigned perpendicularEdges(float length) {
    const int backend = FCD_BACKEND_ST_KNN;
    const uint32_t faces[6] = {0, 1, 2, 3, 4, 5};
    float pos[18] = {-length, 0, 0,  -0.02f, 0, 0,  -0.02f, 4.0f * length, 0,
                     -0.0125f, -0.002f, 0,  -0.0125f, 0.002f, 0,  -0.0125f, 0.002f, 0.001f};
    FcdConfig config;
    fcd_default_config((FcdBackend)backend, kRadius, &config);
    config.hash_stride = 1;
    FcdDetector* detector = fcd_create(pos, 6, faces, 2, &config);
    if (!detector || fcd_edge_count(detector) != 6) return 1;
    uint32_t ends[12], longEdge = 6, shortEdge = 6;
    fcd_get_edges(detector, ends);
    for (uint32_t i = 0; i < 6; ++i) {
        if (ends[2 * i] == 0 && ends[2 * i + 1] == 1) longEdge = i;
        if (ends[2 * i] == 3 && ends[2 * i + 1] == 4) shortEdge = i;
    }
    unsigned failed = longEdge >= shortEdge || shortEdge >= 6;
    for (int j = -64; j <= 64 && !failed; ++j) {
        const float p = stepFloat(-0.02f, j);
        const float q = nextafterf(p + kRadius, INFINITY);
        if ((double)q - (double)p <= (double)kRadius) continue;
        pos[3] = pos[6] = p;
        pos[9] = pos[12] = pos[15] = q;
        uint32_t first[24], second[24];
        FcdDetectStats stats;
        fcd_reset(detector);
        if (fcd_detect(detector, pos, kRadius, NULL, NULL, first, second, &stats) != 0 || stats.ee_count > 24) {
            failed = 1;
            break;
        }
        for (uint32_t i = 0; i < stats.ee_count; ++i) {
            if (first[i] == longEdge && second[i] == shortEdge) {
                fprintf(stderr, "edge length %g: reported edges %.9g apart (radius %.9g)\n",
                        length, (double)q - (double)p, (double)kRadius);
                failed = 1;
                break;
            }
        }
    }
    fcd_destroy(detector);
    return failed;
}

int main(void) {
    const struct { float length, x; } corner[] = {
        {0.25f, 0}, {1.0f, 0}, {1.0f, kRadius * 0.80f}, {0.25f, kRadius * 1.20f},
        {16384.0f, 0.00725f},   // a huge face must not blur the corner distance
        {8192.0f, 0.00755f}
    };
    unsigned failures = 0;
    for (int backend = FCD_BACKEND_ST_KNN; backend <= FCD_BACKEND_BVH8; ++backend) {
        for (size_t i = 0; i < sizeof corner / sizeof corner[0]; ++i) {
            // The first two rows are one float step outside and one inside the radius.
            const float x = i == 0 ? nextafterf(kRadius, INFINITY) : i == 1 ? nextafterf(kRadius, 0.0f) : corner[i].x;
            failures += vertexNearCorner(backend, corner[i].length, x);
        }
    }
    failures += perpendicularEdges(0.25f);
    failures += perpendicularEdges(1.0f);
    return failures != 0;
}
