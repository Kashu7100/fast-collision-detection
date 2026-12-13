#pragma once
#include "dispatch.hpp"

namespace {
using U = uint32_t;
// 11 distinct world states. Force alternating CFL decisions, empty outputs,
// long edges, different phase offsets, tile remainder and a permuted reset.
inline std::vector<float> frame(const fcd::CollisionMesh& m, unsigned side, U k, U t) {
    auto p = twoLayerShearFrame(m.restPositions, side, k == 0 ? 0 : t + k, 1.f / 300.f);
    for (U i = 0; i < m.vertexCount; ++i) {
        if (k == 3 || k == 9)
            p[3 * i] *= 1.85f;
        if (k == 0 && i >= side * side)
            p[3 * i + 1] += .10f;
        if (k >= 5 && t % 2)
            p[3 * i] += .009f;
    }
    return p;
}
} // namespace
