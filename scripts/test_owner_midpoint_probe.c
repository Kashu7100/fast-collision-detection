// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA.
//
// An ST-kNN edge pair belongs to its lower-ID edge. Here that owner is the long edge of a large
// triangle. Its Top-4 list is already full of in-radius edges of two small triangles next to one
// of its endpoints, and the pair to find is an edge of another large triangle that crosses it
// 0.7 mm away, far from all six corners. No vertex is within the radius of the other triangle,
// so only a probe of the face hash from the interior of the owner edge can propose the pair:
//  1. a crossing at the midpoint must be reported on the first hash step, at either stride;
//  2. a crossing at a quarter point, in another hash cell than the midpoint, must be reported on
//     the hash-free step that follows a build (hash stride 2).
#include "fast_collision.h"
#include <stdio.h>

static const float kRadius = 0.0075f;
enum { kVertices = 12, kFaces = 4, kEdges = 12, kPairCapacity = 256 };

// `t` places the crossing along the owner edge; `origin` chooses the hash cells.
static unsigned crossing(float t, const float origin[3], uint32_t stride, int steps) {
    const uint32_t faces[3 * kFaces] = {0, 1, 2,  3, 4, 5,  6, 7, 8,  9, 10, 11};
    // Owner triangle in the plane x = 0; its edge (0, 1) runs along (0, 1, -1).
    const float b0[3] = {0.0f, -0.030f, 0.031f}, b1[3] = {0.0f, 0.030f, -0.029f};
    // The crossing triangle lies 1 mm lower along z under the point at `t`; its edge (3, 4) runs along x.
    const float x[3] = {0.0f, b0[1] + t * (b1[1] - b0[1]), b0[2] + t * (b1[2] - b0[2]) - 0.001f};
    const float local[kVertices][3] = {
        {b0[0], b0[1], b0[2]}, {b1[0], b1[1], b1[2]}, {0.0f, 0.060f, 0.061f},
        {x[0] - 0.040f, x[1], x[2]}, {x[0] + 0.040f, x[1], x[2]}, {x[0], x[1] - 0.020f, x[2]},
        // Two 2 mm triangles beside corner 0: six in-radius edges that fill the owner's list.
        {b0[0] + 0.002f, b0[1], b0[2]}, {b0[0] + 0.004f, b0[1], b0[2]}, {b0[0] + 0.002f, b0[1], b0[2] + 0.002f},
        {b0[0] - 0.002f, b0[1], b0[2]}, {b0[0] - 0.004f, b0[1], b0[2]}, {b0[0] - 0.002f, b0[1], b0[2] + 0.002f},
    };
    float pos[3 * kVertices];
    for (int v = 0; v < kVertices; ++v) {
        for (int k = 0; k < 3; ++k) pos[3 * v + k] = origin[k] + local[v][k];
    }

    FcdConfig config;
    fcd_default_config(FCD_BACKEND_ST_KNN, kRadius, &config);
    config.hash_stride = stride;
    FcdDetector* detector = fcd_create(pos, kVertices, faces, kFaces, &config);
    if (!detector || fcd_edge_count(detector) != kEdges) return 1;
    uint32_t ends[2 * kEdges], owner = kEdges, other = kEdges;
    fcd_get_edges(detector, ends);
    for (uint32_t i = 0; i < kEdges; ++i) {
        if (ends[2 * i] == 0 && ends[2 * i + 1] == 1) owner = i;
        if (ends[2 * i] == 3 && ends[2 * i + 1] == 4) other = i;
    }
    unsigned failed = owner >= other || other >= kEdges;

    unsigned found = 0;
    for (int step = 0; step < steps && !failed; ++step) {
        uint32_t first[kPairCapacity], second[kPairCapacity];
        FcdDetectStats stats;
        if (fcd_detect(detector, pos, kRadius, NULL, NULL, first, second, &stats) != 0 || stats.ee_count > kPairCapacity) {
            failed = 1;
            break;
        }
        found = 0;
        for (uint32_t i = 0; i < stats.ee_count; ++i) {
            found |= first[i] == owner && second[i] == other;
        }
    }
    if (!failed && !found) {
        fprintf(stderr, "crossing at t = %g, hash stride %u: pair (%u, %u) not reported after %d steps\n",
                t, stride, owner, other, steps);
        failed = 1;
    }
    fcd_destroy(detector);
    return failed;
}

int main(void) {
    // With these triangles a hash cell is about 38 mm wide. The first origin puts the owner's
    // midpoint and the crossing triangle's centroid in one cell; the second puts that centroid in
    // the cell of the owner's quarter point, one cell away from its midpoint.
    const float sameCell[3] = {0.010f, 0.012f, 0.008f};
    const float nextCell[3] = {0.010f, 0.005f, 0.004f};
    unsigned failures = 0;
    failures += crossing(0.5f, sameCell, 1, 1);
    failures += crossing(0.5f, sameCell, 2, 1);
    failures += crossing(0.25f, nextCell, 2, 2);
    return failures != 0;
}
