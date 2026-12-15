// Thin C wrapper over bench/scenes.hpp (run.sh links it next to this file). Generators are
// not copied: the CUDA multi-environment benchmark compiles the same header.
#include "mev_scenes.h"
#include "scenes.hpp"

#include <algorithm>

extern "C" uint32_t mev_cloth_vertex_count(int gridN) {
    return static_cast<uint32_t>(2 * gridN * gridN);
}

extern "C" uint32_t mev_cloth_face_count(int gridN) {
    return static_cast<uint32_t>(4 * (gridN - 1) * (gridN - 1));
}

extern "C" void mev_make_two_layer_cloth(int gridN, float size, float *positions, uint32_t *faces) {
    const auto [rest, tris] = makeTwoLayerCloth(gridN, size);
    std::copy(rest.begin(), rest.end(), positions);
    std::copy(tris.begin(), tris.end(), faces);
}

extern "C" void mev_two_layer_shear_frame(const float *rest, int gridN, int step, float dt, float *out) {
    const std::vector<float> r(rest, rest + static_cast<size_t>(mev_cloth_vertex_count(gridN)) * 3);
    const auto frame = twoLayerShearFrame(r, gridN, step, dt);
    std::copy(frame.begin(), frame.end(), out);
}
