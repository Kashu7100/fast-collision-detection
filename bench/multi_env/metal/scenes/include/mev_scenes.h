// C entry points for the shared C++ scene generators in bench/scenes.hpp, so the Metal
// multi-environment harness feeds the exact meshes and frames the CUDA harness (#152) uses.
#ifndef MEV_SCENES_H
#define MEV_SCENES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Vertex and face counts of makeTwoLayerCloth(gridN, ...).
uint32_t mev_cloth_vertex_count(int gridN);
uint32_t mev_cloth_face_count(int gridN);
/// makeTwoLayerCloth(gridN, size): writes vertex_count * 3 floats and face_count * 3 indices.
void mev_make_two_layer_cloth(int gridN, float size, float *positions, uint32_t *faces);
/// twoLayerShearFrame(rest, gridN, step, dt): writes vertex_count * 3 floats.
void mev_two_layer_shear_frame(const float *rest, int gridN, int step, float dt, float *out);

#ifdef __cplusplus
}
#endif

#endif
