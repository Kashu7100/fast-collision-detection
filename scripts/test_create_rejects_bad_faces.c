// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA.
//
// fcd_create builds its topology tables by indexing per-vertex arrays with each face index, so it
// must return NULL, not crash, when a face names a vertex >= vertex_count: in any corner of the
// first or the last face, at vertex_count itself or at UINT32_MAX. It must keep returning NULL
// for NULL arrays and zero counts, and keep accepting a mesh whose largest index is
// vertex_count - 1 and a degenerate face that repeats a vertex.
#include "fast_collision.h"
#include <stdio.h>
#include <string.h>

enum { kVertices = 4, kFaces = 2 };
static const float kRest[3 * kVertices] = {0, 0, 0, 0.01f, 0, 0, 0, 0.01f, 0, 0, 0, 0.01f};
static const uint32_t kValidFaces[3 * kFaces] = {0, 1, 2, 0, 1, 3};

static unsigned expectNull(const char* what, const float* rest, uint32_t vertexCount,
                           const uint32_t* faces, uint32_t faceCount, const FcdConfig* config) {
    FcdDetector* detector = fcd_create(rest, vertexCount, faces, faceCount, config);
    if (!detector) return 0;
    fprintf(stderr, "%s: fcd_create returned a detector, expected NULL\n", what);
    fcd_destroy(detector);
    return 1;
}

int main(void) {
    FcdConfig config;
    fcd_default_config(FCD_BACKEND_ST_KNN, 0.0075f, &config);

    // Valid meshes first, so a build that rejects everything (or a machine without a GPU) fails.
    const uint32_t degenerate[3] = {0, 0, 1};
    FcdDetector* detector = fcd_create(kRest, kVertices, kValidFaces, kFaces, &config);
    if (!detector) return 2;
    fcd_destroy(detector);
    detector = fcd_create(kRest, kVertices, degenerate, 1, &config);
    if (!detector) return 2;
    fcd_destroy(detector);

    unsigned failures = 0;
    failures += expectNull("NULL rest_positions", NULL, kVertices, kValidFaces, kFaces, &config);
    failures += expectNull("NULL faces", kRest, kVertices, NULL, kFaces, &config);
    failures += expectNull("vertex_count 0", kRest, 0, kValidFaces, kFaces, &config);
    failures += expectNull("face_count 0", kRest, kVertices, kValidFaces, 0, &config);

    const uint32_t outOfRange[] = {kVertices, UINT32_MAX};
    for (size_t i = 0; i < sizeof outOfRange / sizeof outOfRange[0]; ++i) {
        for (size_t slot = 0; slot < 3 * kFaces; ++slot) {
            uint32_t faces[3 * kFaces];
            memcpy(faces, kValidFaces, sizeof faces);
            faces[slot] = outOfRange[i];
            char what[64];
            snprintf(what, sizeof what, "index %u at face %zu, corner %zu", (unsigned)outOfRange[i],
                     slot / 3, slot % 3);
            failures += expectNull(what, kRest, kVertices, faces, kFaces, &config);
        }
    }
    return failures != 0;
}
