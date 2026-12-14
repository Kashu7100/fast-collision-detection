// Synthetic multi-environment directed point-set -> triangle-mesh (VT-only) Apple Metal benchmark.
//
// Mirrors cuda/bench/directed_vt.cpp across identical scene geometry, trajectory, and oracle:
//   - Deformable target surface mesh (45x45 grid -> 2,025 vertices, 3,872 faces, 20 cm x 20 cm)
//   - External probe cloud of 6,400 points on a curved upper shell (r = 0.0060 m)
//   - Smooth multi-substep compression + lateral shear over 24 substeps (4 frames x 6 substeps)
//   - Swept across W in {1, 32, 128, 1024} parallel environments with heterogeneous per-world
//     phase offsets and world origin shifts.
//
// Compares:
//   1. general-bvh8      : legacy workaround packing unreferenced probes + target into mega-mesh
//                          chunks via fcd_create (pays for unused EE tree + target self-queries
//                          + spatial world packing)
//   2. general-meshlet   : legacy mega-mesh workaround using Meshlet-kNN via fcd_create
//   3. directed-bvh8     : fcd_create_directed_vt (BVH8, world-local, VT-only, shared topology)
//   4. directed-bvh8+mask: directed-bvh8 + coarse AABB active-query mask
//   5. directed-meshlet  : fcd_create_directed_vt (Meshlet-kNN s=6, world-local, per-world CFL)
//   6. directed-ms-high  : fcd_create_directed_vt (Meshlet-kNN high_recall, conservative CFL)
//   7. directed-ms+mask  : directed-meshlet + coarse AABB active-query mask
//
// Also validates VT critical recall (< 0.5r) and Top-4 recall against the shared CPU spatial-hash
// oracle (bench/directed_vt/oracle_score.hpp) on W=1 and heterogeneous W=32, plus Top-1 nearest
// regression via `--test-nearest`.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fast_collision.h"
#include "oracle_score.hpp"

extern "C" {
int32_t fcd_metal_device_name(char* out_name, size_t max_len);
uint64_t fcd_metal_allocated_bytes(const FcdDetector* det);
void* fcd_metal_buffer_create(const FcdDetector* det, const void* init_data, size_t byte_length);
void* fcd_metal_buffer_contents(const void* buf);
void fcd_metal_buffer_destroy(void* buf);
void* fcd_metal_command_buffer_create(const FcdDetector* det);
int32_t fcd_metal_encode_detect(
    FcdDetector* det,
    void* cmd,
    const void* pos_buf,
    float query_radius,
    const void* vt_v_buf,
    const void* vt_f_buf,
    const void* ee_0_buf,
    const void* ee_1_buf,
    const void* counts_buf,
    uint32_t override_max_vt,
    uint32_t override_max_ee
);
int32_t fcd_metal_encode_directed_vt(
    FcdDetector* det,
    void* cmd,
    const void* target_buf,
    const void* query_buf,
    const void* active_mask_buf,
    float query_radius,
    const void* vt_q_buf,
    const void* vt_f_buf,
    const void* counts_buf,
    uint32_t override_max_vt
);
int32_t fcd_metal_encode_directed_vt_nearest(
    FcdDetector* det,
    void* cmd,
    const void* target_buf,
    const void* query_buf,
    const void* active_mask_buf,
    float query_radius,
    const void* nearest_face_buf,
    const void* nearest_dist2_buf
);
int32_t fcd_metal_command_buffer_run(void* cmd, double* out_gpu_ms);
}

namespace {

constexpr uint32_t GRID_N = 45u;           // 2,025 target vertices, 3,872 triangles
constexpr uint32_t PROBE_N = 80u;          // 6,400 external probe points
constexpr float SHEET_LEN = 0.20f;         // 20 cm x 20 cm deformable surface
constexpr float QUERY_RADIUS = 0.006f;     // 6 mm proximity band
constexpr uint32_t NUM_STEPS = 24u;        // 4 cycles of s=6
constexpr uint32_t WARMUP_REPEATS = 1u;
constexpr uint32_t TIMED_REPEATS = 5u;

struct Vec3 {
    float x, y, z;
};

static inline float triDistSq(Vec3 a, Vec3 b, Vec3 c, Vec3 p) {
    const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z};
    const Vec3 ac{c.x - a.x, c.y - a.y, c.z - a.z};
    const Vec3 ap{p.x - a.x, p.y - a.y, p.z - a.z};
    const float d1 = ab.x * ap.x + ab.y * ap.y + ab.z * ap.z;
    const float d2 = ac.x * ap.x + ac.y * ap.y + ac.z * ap.z;
    if (d1 <= 0.0f && d2 <= 0.0f) return ap.x * ap.x + ap.y * ap.y + ap.z * ap.z;

    const Vec3 bp{p.x - b.x, p.y - b.y, p.z - b.z};
    const float d3 = ab.x * bp.x + ab.y * bp.y + ab.z * bp.z;
    const float d4 = ac.x * bp.x + ac.y * bp.y + ac.z * bp.z;
    if (d3 >= 0.0f && d4 <= d3) return bp.x * bp.x + bp.y * bp.y + bp.z * bp.z;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        const Vec3 q{a.x + v * ab.x - p.x, a.y + v * ab.y - p.y, a.z + v * ab.z - p.z};
        return q.x * q.x + q.y * q.y + q.z * q.z;
    }

    const Vec3 cp{p.x - c.x, p.y - c.y, p.z - c.z};
    const float d5 = ab.x * cp.x + ab.y * cp.y + ab.z * cp.z;
    const float d6 = ac.x * cp.x + ac.y * cp.y + ac.z * cp.z;
    if (d6 >= 0.0f && d5 <= d6) return cp.x * cp.x + cp.y * cp.y + cp.z * cp.z;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        const Vec3 q{a.x + w * ac.x - p.x, a.y + w * ac.y - p.y, a.z + w * ac.z - p.z};
        return q.x * q.x + q.y * q.y + q.z * q.z;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const Vec3 q{b.x + w * (c.x - b.x) - p.x, b.y + w * (c.y - b.y) - p.y, b.z + w * (c.z - b.z) - p.z};
        return q.x * q.x + q.y * q.y + q.z * q.z;
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    const Vec3 q{
        a.x + ab.x * v + ac.x * w - p.x,
        a.y + ab.y * v + ac.y * w - p.y,
        a.z + ab.z * v + ac.z * w - p.z
    };
    return q.x * q.x + q.y * q.y + q.z * q.z;
}

void buildRestScene(
    std::vector<float>& targetRest,
    std::vector<uint32_t>& faces,
    std::vector<float>& queryRest
) {
    targetRest.clear();
    faces.clear();
    queryRest.clear();

    const float dxT = SHEET_LEN / static_cast<float>(GRID_N - 1u);
    for (uint32_t j = 0u; j < GRID_N; ++j) {
        for (uint32_t i = 0u; i < GRID_N; ++i) {
            targetRest.push_back(static_cast<float>(i) * dxT - 0.5f * SHEET_LEN);
            targetRest.push_back(static_cast<float>(j) * dxT - 0.5f * SHEET_LEN);
            targetRest.push_back(0.0f);
        }
    }
    for (uint32_t j = 0u; j < GRID_N - 1u; ++j) {
        for (uint32_t i = 0u; i < GRID_N - 1u; ++i) {
            const uint32_t v00 = j * GRID_N + i;
            const uint32_t v10 = j * GRID_N + i + 1u;
            const uint32_t v01 = (j + 1u) * GRID_N + i;
            const uint32_t v11 = (j + 1u) * GRID_N + i + 1u;
            faces.push_back(v00); faces.push_back(v10); faces.push_back(v11);
            faces.push_back(v00); faces.push_back(v11); faces.push_back(v01);
        }
    }

    const float dxQ = SHEET_LEN / static_cast<float>(PROBE_N - 1u);
    for (uint32_t j = 0u; j < PROBE_N; ++j) {
        for (uint32_t i = 0u; i < PROBE_N; ++i) {
            const float x = static_cast<float>(i) * dxQ - 0.5f * SHEET_LEN;
            const float y = static_cast<float>(j) * dxQ - 0.5f * SHEET_LEN;
            const float r2 = x * x + y * y;
            const float domeZ = 0.0020f + 2.2f * r2;
            queryRest.push_back(x);
            queryRest.push_back(y);
            queryRest.push_back(domeZ);
        }
    }
}

void evalStepPositions(
    uint32_t step,
    uint32_t worlds,
    float motionScale,
    const std::vector<float>& targetRest,
    const std::vector<float>& queryRest,
    std::vector<float>& targetOut,
    std::vector<float>& queryOut,
    std::vector<uint8_t>& activeMask
) {
    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);
    targetOut.resize(static_cast<size_t>(worlds) * vCount * 3u);
    queryOut.resize(static_cast<size_t>(worlds) * qCount * 3u);
    activeMask.resize(static_cast<size_t>(worlds) * qCount);

    const float t = static_cast<float>(step) / static_cast<float>(NUM_STEPS);
    for (uint32_t w = 0u; w < worlds; ++w) {
        const float phase = 0.15f * static_cast<float>(w % 17u);
        const float ox = 0.5f * static_cast<float>(w % 32u);
        const float oy = 0.5f * static_cast<float>(w / 32u);
        const float waveAmp = 0.0018f;
        const float shearX = 0.0040f * motionScale * std::sin(2.0f * 3.14159265f * t + phase);
        const float shearY = 0.0030f * motionScale * std::cos(2.0f * 3.14159265f * t + phase);
        const float pressZ = -0.0014f * t;

        for (uint32_t i = 0u; i < vCount; ++i) {
            const float x = targetRest[i * 3u + 0u];
            const float y = targetRest[i * 3u + 1u];
            const float z = waveAmp * std::sin(18.0f * x + 2.0f * motionScale * t + phase) * std::cos(18.0f * y);
            const size_t dst = (static_cast<size_t>(w) * vCount + i) * 3u;
            targetOut[dst + 0u] = x + ox;
            targetOut[dst + 1u] = y + oy;
            targetOut[dst + 2u] = z;
        }
        const float coarseZCutoff = waveAmp + 2.0f * QUERY_RADIUS;
        for (uint32_t i = 0u; i < qCount; ++i) {
            const float x = queryRest[i * 3u + 0u] + shearX;
            const float y = queryRest[i * 3u + 1u] + shearY;
            const float z = queryRest[i * 3u + 2u] + pressZ;
            const size_t dst = (static_cast<size_t>(w) * qCount + i) * 3u;
            queryOut[dst + 0u] = x + ox;
            queryOut[dst + 1u] = y + oy;
            queryOut[dst + 2u] = z;
            activeMask[static_cast<size_t>(w) * qCount + i] = (queryRest[i * 3u + 2u] <= coarseZCutoff) ? 1u : 0u;
        }
    }
}

struct OracleMetrics {
    double critRecall = 100.0;
    double top4Recall = 100.0;
    uint32_t illegalPairs = 0u;
    uint32_t totalCrit = 0u;
    uint32_t totalTop4 = 0u;
};

OracleMetrics scoreAgainstOracle(
    uint32_t worlds,
    uint32_t vCount,
    uint32_t fCount,
    uint32_t qCount,
    const std::vector<uint32_t>& faces,
    const std::vector<float>& targetXyz,
    const std::vector<float>& queryXyz,
    const uint32_t* gotQ,
    const uint32_t* gotF,
    uint32_t gotCount,
    float r
) {
    const float r2 = r * r;
    const float cell = r;
    const float invCell = 1.0f / cell;

    std::vector<std::vector<uint32_t>> reported(static_cast<size_t>(worlds) * qCount);
    OracleMetrics m{};
    for (uint32_t i = 0u; i < gotCount; ++i) {
        const uint32_t gq = gotQ[i];
        const uint32_t gf = gotF[i];
        if (gq >= worlds * qCount || gf >= worlds * fCount || (gq / qCount) != (gf / fCount)) {
            ++m.illegalPairs;
            continue;
        }
        const uint32_t w = gq / qCount;
        const uint32_t fl = gf % fCount;
        const uint32_t* tri = &faces[fl * 3u];
        const Vec3 p{queryXyz[gq * 3u + 0u], queryXyz[gq * 3u + 1u], queryXyz[gq * 3u + 2u]};
        const Vec3 a{targetXyz[(w * vCount + tri[0]) * 3u + 0u], targetXyz[(w * vCount + tri[0]) * 3u + 1u], targetXyz[(w * vCount + tri[0]) * 3u + 2u]};
        const Vec3 b{targetXyz[(w * vCount + tri[1]) * 3u + 0u], targetXyz[(w * vCount + tri[1]) * 3u + 1u], targetXyz[(w * vCount + tri[1]) * 3u + 2u]};
        const Vec3 c{targetXyz[(w * vCount + tri[2]) * 3u + 0u], targetXyz[(w * vCount + tri[2]) * 3u + 1u], targetXyz[(w * vCount + tri[2]) * 3u + 3u - 1u]};
        if (triDistSq(a, b, c, p) > 1.001f * r2) {
            ++m.illegalPairs;
            continue;
        }
        reported[gq].push_back(fl);
    }

    auto hashKey = [](int ix, int iy, int iz) -> int64_t {
        return (static_cast<int64_t>(ix) * 73856093LL) ^
               (static_cast<int64_t>(iy) * 19349663LL) ^
               (static_cast<int64_t>(iz) * 83492791LL);
    };

    uint32_t hitCrit = 0u, hitTop4 = 0u;
    for (uint32_t w = 0u; w < worlds; ++w) {
        std::unordered_map<int64_t, std::vector<uint32_t>> grid;
        grid.reserve(fCount * 2u);
        for (uint32_t f = 0u; f < fCount; ++f) {
            const uint32_t* tri = &faces[f * 3u];
            float loX = 1e9f, loY = 1e9f, loZ = 1e9f;
            float hiX = -1e9f, hiY = -1e9f, hiZ = -1e9f;
            for (int k = 0; k < 3; ++k) {
                const size_t idx = (static_cast<size_t>(w) * vCount + tri[k]) * 3u;
                loX = std::min(loX, targetXyz[idx + 0u]); hiX = std::max(hiX, targetXyz[idx + 0u]);
                loY = std::min(loY, targetXyz[idx + 1u]); hiY = std::max(hiY, targetXyz[idx + 1u]);
                loZ = std::min(loZ, targetXyz[idx + 2u]); hiZ = std::max(hiZ, targetXyz[idx + 2u]);
            }
            const int x0 = static_cast<int>(std::floor((loX - r) * invCell));
            const int x1 = static_cast<int>(std::floor((hiX + r) * invCell));
            const int y0 = static_cast<int>(std::floor((loY - r) * invCell));
            const int y1 = static_cast<int>(std::floor((hiY + r) * invCell));
            const int z0 = static_cast<int>(std::floor((loZ - r) * invCell));
            const int z1 = static_cast<int>(std::floor((hiZ + r) * invCell));
            for (int iz = z0; iz <= z1; ++iz)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int ix = x0; ix <= x1; ++ix)
                        grid[hashKey(ix, iy, iz)].push_back(f);
        }

        std::vector<uint32_t> seenStamp(fCount, 0u);
        uint32_t stamp = 0u;
        std::vector<std::pair<float, uint32_t>> hits;
        for (uint32_t q = 0u; q < qCount; ++q) {
            const uint32_t gq = w * qCount + q;
            const Vec3 p{queryXyz[gq * 3u + 0u], queryXyz[gq * 3u + 1u], queryXyz[gq * 3u + 2u]};
            const int ix = static_cast<int>(std::floor(p.x * invCell));
            const int iy = static_cast<int>(std::floor(p.y * invCell));
            const int iz = static_cast<int>(std::floor(p.z * invCell));
            auto it = grid.find(hashKey(ix, iy, iz));
            if (it == grid.end()) continue;
            ++stamp;
            hits.clear();
            for (uint32_t f : it->second) {
                if (seenStamp[f] == stamp) continue;
                seenStamp[f] = stamp;
                const uint32_t* tri = &faces[f * 3u];
                const Vec3 a{targetXyz[(w * vCount + tri[0]) * 3u + 0u], targetXyz[(w * vCount + tri[0]) * 3u + 1u], targetXyz[(w * vCount + tri[0]) * 3u + 2u]};
                const Vec3 b{targetXyz[(w * vCount + tri[1]) * 3u + 0u], targetXyz[(w * vCount + tri[1]) * 3u + 1u], targetXyz[(w * vCount + tri[1]) * 3u + 2u]};
                const Vec3 c{targetXyz[(w * vCount + tri[2]) * 3u + 0u], targetXyz[(w * vCount + tri[2]) * 3u + 1u], targetXyz[(w * vCount + tri[2]) * 3u + 2u]};
                const float d2 = triDistSq(a, b, c, p);
                if (d2 < r2) hits.emplace_back(d2, f);
            }
            if (hits.empty()) continue;
            std::sort(hits.begin(), hits.end());
            const auto qm = fcd_directed_oracle::scoreQueryTopK(hits, reported[gq], r);
            m.totalTop4 += qm.totalTop4;
            hitTop4     += qm.hitTop4;
            m.totalCrit += qm.totalCrit;
            hitCrit     += qm.hitCrit;
        }
    }
    m.critRecall = m.totalCrit ? (100.0 * hitCrit / m.totalCrit) : 100.0;
    m.top4Recall = m.totalTop4 ? (100.0 * hitTop4 / m.totalTop4) : 100.0;
    return m;
}

struct BenchResult {
    double gpuMsPerStep = 0.0;
    double usPerWorld = 0.0;
    double memMiB = 0.0;
    uint32_t lastVtCount = 0u;
    double critRecall = -1.0;
    double top4Recall = -1.0;
    uint32_t illegal = 0u;
};

BenchResult runDirectedArm(
    FcdBackend backend,
    uint32_t highRecall,
    bool useActiveMask,
    uint32_t worlds,
    const std::vector<float>& targetRest,
    const std::vector<uint32_t>& faces,
    const std::vector<float>& queryRest,
    const std::vector<std::vector<float>>& stepTargets,
    const std::vector<std::vector<float>>& stepQueries,
    const std::vector<std::vector<uint8_t>>& stepMasks,
    bool runOracle
) {
    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);

    const uint64_t memBefore = fcd_metal_allocated_bytes(nullptr);

    FcdConfig cfg{};
    fcd_default_config(backend, QUERY_RADIUS, &cfg);
    cfg.meshlet_high_recall = highRecall;
    FcdDetector* det = fcd_create_directed_vt(
        targetRest.data(), vCount, faces.data(), fCount,
        queryRest.data(), qCount, worlds, &cfg
    );
    if (!det) {
        std::fprintf(stderr, "fcd_create_directed_vt failed (backend=%d, W=%u)\n", static_cast<int>(backend), worlds);
        std::exit(1);
    }

    const uint64_t memAfter = fcd_metal_allocated_bytes(det);
    const double detectorMemMiB = (memAfter > memBefore)
        ? static_cast<double>(memAfter - memBefore) / (1024.0 * 1024.0)
        : 0.0;

    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);

    // Pre-upload all NUM_STEPS shared Metal buffers so timing measures pure GPU compute.
    std::vector<void*> bTargets(NUM_STEPS, nullptr);
    std::vector<void*> bQueries(NUM_STEPS, nullptr);
    std::vector<void*> bMasks(NUM_STEPS, nullptr);
    for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
        bTargets[s] = fcd_metal_buffer_create(det, stepTargets[s].data(), stepTargets[s].size() * sizeof(float));
        bQueries[s] = fcd_metal_buffer_create(det, stepQueries[s].data(), stepQueries[s].size() * sizeof(float));
        if (useActiveMask) {
            bMasks[s] = fcd_metal_buffer_create(det, stepMasks[s].data(), stepMasks[s].size() * sizeof(uint8_t));
        }
    }

    void* bVtQ = fcd_metal_buffer_create(det, nullptr, static_cast<size_t>(maxVt) * sizeof(uint32_t));
    void* bVtF = fcd_metal_buffer_create(det, nullptr, static_cast<size_t>(maxVt) * sizeof(uint32_t));
    void* bCounts = fcd_metal_buffer_create(det, nullptr, 16u);

    // Warmup
    for (uint32_t r = 0u; r < WARMUP_REPEATS; ++r) {
        fcd_reset(det);
        void* cmd = fcd_metal_command_buffer_create(det);
        for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
            fcd_metal_encode_directed_vt(det, cmd, bTargets[s], bQueries[s], bMasks[s], QUERY_RADIUS, bVtQ, bVtF, bCounts, 0u);
        }
        double dummyMs = 0.0;
        fcd_metal_command_buffer_run(cmd, &dummyMs);
    }

    BenchResult res{};
    res.memMiB = detectorMemMiB;
    if (runOracle) {
        fcd_reset(det);
        double sumCrit = 0.0, sumTop4 = 0.0;
        uint32_t scoredSteps = 0u;
        for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
            void* cmd = fcd_metal_command_buffer_create(det);
            fcd_metal_encode_directed_vt(det, cmd, bTargets[s], bQueries[s], bMasks[s], QUERY_RADIUS, bVtQ, bVtF, bCounts, 0u);
            double stepMs = 0.0;
            fcd_metal_command_buffer_run(cmd, &stepMs);
            if (s >= 18u) {
                const uint32_t* hCnt = static_cast<const uint32_t*>(fcd_metal_buffer_contents(bCounts));
                const uint32_t n = std::min(hCnt[0], maxVt);
                const uint32_t* gotQ = static_cast<const uint32_t*>(fcd_metal_buffer_contents(bVtQ));
                const uint32_t* gotF = static_cast<const uint32_t*>(fcd_metal_buffer_contents(bVtF));
                const OracleMetrics om = scoreAgainstOracle(
                    worlds, vCount, fCount, qCount, faces,
                    stepTargets[s], stepQueries[s], gotQ, gotF, n, QUERY_RADIUS
                );
                sumCrit += om.critRecall;
                sumTop4 += om.top4Recall;
                res.illegal += om.illegalPairs;
                ++scoredSteps;
            }
        }
        res.critRecall = sumCrit / scoredSteps;
        res.top4Recall = sumTop4 / scoredSteps;
    }

    // Timed device-only loop (median of TIMED_REPEATS full 24-step trajectories).
    std::vector<double> times;
    for (uint32_t rep = 0u; rep < TIMED_REPEATS; ++rep) {
        fcd_reset(det);
        void* cmd = fcd_metal_command_buffer_create(det);
        for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
            if (fcd_metal_encode_directed_vt(det, cmd, bTargets[s], bQueries[s], bMasks[s], QUERY_RADIUS, bVtQ, bVtF, bCounts, 0u) != 1) {
                std::fprintf(stderr, "fcd_metal_encode_directed_vt failed\n");
                std::exit(1);
            }
        }
        double totalMs = 0.0;
        if (fcd_metal_command_buffer_run(cmd, &totalMs) != 0) {
            std::fprintf(stderr, "fcd_metal_command_buffer_run failed\n");
            std::exit(1);
        }
        times.push_back(totalMs / static_cast<double>(NUM_STEPS));
    }
    std::sort(times.begin(), times.end());
    res.gpuMsPerStep = times[times.size() / 2u];
    res.usPerWorld = (res.gpuMsPerStep * 1000.0) / static_cast<double>(worlds);

    const uint32_t* hCnt = static_cast<const uint32_t*>(fcd_metal_buffer_contents(bCounts));
    res.lastVtCount = hCnt[0];

    for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
        fcd_metal_buffer_destroy(bTargets[s]);
        fcd_metal_buffer_destroy(bQueries[s]);
        if (bMasks[s]) fcd_metal_buffer_destroy(bMasks[s]);
    }
    fcd_metal_buffer_destroy(bVtQ);
    fcd_metal_buffer_destroy(bVtF);
    fcd_metal_buffer_destroy(bCounts);
    fcd_destroy(det);
    return res;
}

struct MegaChunk {
    uint32_t first, count;
    FcdDetector* detector = nullptr;
};

std::vector<MegaChunk> partitionWorlds(uint32_t worlds, uint32_t width) {
    const uint32_t limit = std::max(1u, 262144u / width);
    std::vector<MegaChunk> chunks;
    for (uint32_t first = 0; first < worlds; ) {
        const uint32_t count = std::min(limit, worlds - first);
        chunks.push_back({first, count});
        first += count;
    }
    return chunks;
}

int testChunkPartition() {
    const uint32_t width = GRID_N * GRID_N + PROBE_N * PROBE_N;
    for (uint32_t worlds : {1u, 30u, 31u, 32u, 62u, 63u, 128u, 1024u}) {
        uint32_t next = 0;
        for (const auto& chunk : partitionWorlds(worlds, width)) {
            if (chunk.first != next || chunk.count != std::min(31u, worlds - next)) {
                std::fprintf(stderr, "Invalid chunk [%u, +%u) at W=%u\n", chunk.first, chunk.count, worlds);
                return 1;
            }
            next += chunk.count;
        }
        if (next != worlds) return 1;
    }
    std::fprintf(stderr, "Mega-mesh chunk partition passed.\n");
    return 0;
}

// Legacy workaround baseline: pack unreferenced probes + target into a mega-mesh via fcd_create
// (chunked to <= 31 worlds per instance to bound memory and tree depth, matching cuda/bench/directed_vt.cpp).
BenchResult runGeneralMegaMeshArm(
    FcdBackend backend,
    uint32_t worlds,
    const std::vector<float>& targetRest,
    const std::vector<uint32_t>& faces,
    const std::vector<float>& queryRest,
    const std::vector<std::vector<float>>& stepTargets,
    const std::vector<std::vector<float>>& stepQueries
) {
    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);
    const uint32_t width = qCount + vCount;
    auto chunks = partitionWorlds(worlds, width);
    const size_t numChunks = chunks.size();
    // Each detector uses a prefix of the same packed rest geometry.
    const uint32_t chunk = chunks.front().count;
    const uint32_t side = static_cast<uint32_t>(std::ceil(std::cbrt(static_cast<double>(chunk))));
    const float packSpacing = 0.60f;

    std::vector<float> megaRest(static_cast<size_t>(chunk) * width * 3u);
    std::vector<uint32_t> megaFaces(static_cast<size_t>(chunk) * fCount * 3u);
    for (uint32_t c = 0u; c < chunk; ++c) {
        const float gx = static_cast<float>(c % side) * packSpacing;
        const float gy = static_cast<float>((c / side) % side) * packSpacing;
        const float gz = static_cast<float>(c / (side * side)) * packSpacing;
        for (uint32_t q = 0u; q < qCount; ++q) {
            const size_t dst = (static_cast<size_t>(c) * width + q) * 3u;
            megaRest[dst + 0u] = queryRest[q * 3u + 0u] + gx;
            megaRest[dst + 1u] = queryRest[q * 3u + 1u] + gy;
            megaRest[dst + 2u] = queryRest[q * 3u + 2u] + gz;
        }
        for (uint32_t v = 0u; v < vCount; ++v) {
            const size_t dst = (static_cast<size_t>(c) * width + qCount + v) * 3u;
            megaRest[dst + 0u] = targetRest[v * 3u + 0u] + gx;
            megaRest[dst + 1u] = targetRest[v * 3u + 1u] + gy;
            megaRest[dst + 2u] = targetRest[v * 3u + 2u] + gz;
        }
        const uint32_t vBase = c * width + qCount;
        for (uint32_t f = 0u; f < fCount; ++f) {
            const size_t dst = (static_cast<size_t>(c) * fCount + f) * 3u;
            megaFaces[dst + 0u] = faces[f * 3u + 0u] + vBase;
            megaFaces[dst + 1u] = faces[f * 3u + 1u] + vBase;
            megaFaces[dst + 2u] = faces[f * 3u + 2u] + vBase;
        }
    }

    const uint64_t memBefore = fcd_metal_allocated_bytes(nullptr);

    FcdConfig cfg{};
    fcd_default_config(backend, QUERY_RADIUS, &cfg);
    // Keep each world's history in the same detector slot for all steps of a trajectory.
    // Only scratch outputs can be shared across sequential dispatches.
    uint32_t maxVt = 0u, maxEe = 0u;
    uint64_t standaloneBytes = 0;
    for (auto& part : chunks) {
        part.detector = fcd_create(megaRest.data(), part.count * width, megaFaces.data(), part.count * fCount, &cfg);
        if (!part.detector) {
            std::fprintf(stderr, "general fcd_create failed (backend=%d, first=%u, count=%u)\n",
                         static_cast<int>(backend), part.first, part.count);
            std::exit(1);
        }
        uint32_t vt = 0u, ee = 0u;
        fcd_get_pair_capacity(part.detector, &vt, &ee);
        maxVt = std::max(maxVt, vt);
        maxEe = std::max(maxEe, ee);
        // Subtract the preallocated standalone buffers from every resident detector.
        fcd_get_result_capacity(part.detector, &vt, &ee);
        standaloneBytes += static_cast<uint64_t>(part.count) * width * 12ULL +
                           (static_cast<uint64_t>(vt) + ee) * 8ULL + 64ULL;
    }

    FcdDetector* det = chunks.front().detector;  // Device and command queue for shared scratch.
    const uint64_t memAfter = fcd_metal_allocated_bytes(det);
    const uint64_t rawDelta = (memAfter > memBefore) ? (memAfter - memBefore) : 0ULL;
    const double detectorMemMiB = (rawDelta > standaloneBytes)
        ? static_cast<double>(rawDelta - standaloneBytes) / (1024.0 * 1024.0)
        : static_cast<double>(rawDelta) / (1024.0 * 1024.0);

    std::vector<std::vector<void*>> bPacked(NUM_STEPS, std::vector<void*>(numChunks, nullptr));
    std::vector<float> hPack(static_cast<size_t>(chunk) * width * 3u);
    for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
        for (uint32_t ch = 0u; ch < numChunks; ++ch) {
            const auto& part = chunks[ch];
            for (uint32_t c = 0u; c < part.count; ++c) {
                const uint32_t w = part.first + c;
                const float gx = static_cast<float>(c % side) * packSpacing;
                const float gy = static_cast<float>((c / side) % side) * packSpacing;
                const float gz = static_cast<float>(c / (side * side)) * packSpacing;
                const float ox = stepTargets[s][static_cast<size_t>(w) * vCount * 3u + 0u] - targetRest[0];
                const float oy = stepTargets[s][static_cast<size_t>(w) * vCount * 3u + 1u] - targetRest[1];
                for (uint32_t q = 0u; q < qCount; ++q) {
                    const size_t src = (static_cast<size_t>(w) * qCount + q) * 3u;
                    const size_t dst = (static_cast<size_t>(c) * width + q) * 3u;
                    hPack[dst + 0u] = stepQueries[s][src + 0u] - ox + gx;
                    hPack[dst + 1u] = stepQueries[s][src + 1u] - oy + gy;
                    hPack[dst + 2u] = stepQueries[s][src + 2u] + gz;
                }
                for (uint32_t v = 0u; v < vCount; ++v) {
                    const size_t src = (static_cast<size_t>(w) * vCount + v) * 3u;
                    const size_t dst = (static_cast<size_t>(c) * width + qCount + v) * 3u;
                    hPack[dst + 0u] = stepTargets[s][src + 0u] - ox + gx;
                    hPack[dst + 1u] = stepTargets[s][src + 1u] - oy + gy;
                    hPack[dst + 2u] = stepTargets[s][src + 2u] + gz;
                }
            }
            const size_t bytes = static_cast<size_t>(part.count) * width * 3u * sizeof(float);
            bPacked[s][ch] = fcd_metal_buffer_create(part.detector, hPack.data(), bytes);
        }
    }

    void* bVtV = fcd_metal_buffer_create(det, nullptr, static_cast<size_t>(maxVt) * sizeof(uint32_t));
    void* bVtF = fcd_metal_buffer_create(det, nullptr, static_cast<size_t>(maxVt) * sizeof(uint32_t));
    void* bEe0 = fcd_metal_buffer_create(det, nullptr, static_cast<size_t>(maxEe) * sizeof(uint32_t));
    void* bEe1 = fcd_metal_buffer_create(det, nullptr, static_cast<size_t>(maxEe) * sizeof(uint32_t));
    void* bCounts = fcd_metal_buffer_create(det, nullptr, 16u);

    // Chunk command buffers to <= 6 steps when numChunks >= 16 so no single command buffer exceeds
    // macOS GPU watchdog budgets on large mega-mesh runs.
    const uint32_t stepsPerCmd = (numChunks >= 16u) ? 6u : NUM_STEPS;

    auto runTrajectory = [&]() -> double {
        for (const auto& part : chunks) fcd_reset(part.detector);
        double totalMs = 0.0;
        for (uint32_t sBase = 0u; sBase < NUM_STEPS; sBase += stepsPerCmd) {
            void* cmd = fcd_metal_command_buffer_create(det);
            const uint32_t sEnd = std::min(NUM_STEPS, sBase + stepsPerCmd);
            for (uint32_t s = sBase; s < sEnd; ++s) {
                for (uint32_t ch = 0u; ch < numChunks; ++ch) {
                    if (fcd_metal_encode_detect(chunks[ch].detector, cmd, bPacked[s][ch], QUERY_RADIUS,
                                                bVtV, bVtF, bEe0, bEe1, bCounts, 0u, 0u) != 1) {
                        std::fprintf(stderr, "fcd_metal_encode_detect failed\n");
                        std::exit(1);
                    }
                }
            }
            double subMs = 0.0;
            if (fcd_metal_command_buffer_run(cmd, &subMs) != 0) {
                std::fprintf(stderr, "fcd_metal_command_buffer_run failed (general)\n");
                std::exit(1);
            }
            totalMs += subMs;
        }
        return totalMs;
    };

    for (uint32_t r = 0u; r < WARMUP_REPEATS; ++r) {
        (void)runTrajectory();
    }

    std::vector<double> times;
    for (uint32_t rep = 0u; rep < TIMED_REPEATS; ++rep) {
        times.push_back(runTrajectory() / static_cast<double>(NUM_STEPS));
    }
    std::sort(times.begin(), times.end());

    BenchResult res{};
    res.gpuMsPerStep = times[times.size() / 2u];
    res.usPerWorld = (res.gpuMsPerStep * 1000.0) / static_cast<double>(worlds);
    res.memMiB = detectorMemMiB;

    for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
        for (uint32_t ch = 0u; ch < numChunks; ++ch) {
            fcd_metal_buffer_destroy(bPacked[s][ch]);
        }
    }
    fcd_metal_buffer_destroy(bVtV);
    fcd_metal_buffer_destroy(bVtF);
    fcd_metal_buffer_destroy(bEe0);
    fcd_metal_buffer_destroy(bEe1);
    fcd_metal_buffer_destroy(bCounts);
    for (const auto& part : chunks) fcd_destroy(part.detector);
    return res;
}

static float cpuTriDistSq(const float* v, uint32_t i0, uint32_t i1, uint32_t i2,
                          float px, float py, float pz) {
    const Vec3 a{v[i0 * 3u], v[i0 * 3u + 1u], v[i0 * 3u + 2u]};
    const Vec3 b{v[i1 * 3u], v[i1 * 3u + 1u], v[i1 * 3u + 2u]};
    const Vec3 c{v[i2 * 3u], v[i2 * 3u + 1u], v[i2 * 3u + 2u]};
    return triDistSq(a, b, c, Vec3{px, py, pz});
}

// Two parallel faces are in range of both queries. Group IDs are local to
// each world, while the C API returns world-strided query and face indices.
static bool checkDirectedGroups(FcdBackend backend) {
    const float targets[] = {
        0,0,0, 1,0,0, 0,1,0,  0,0,.003f, 1,0,.003f, 0,1,.003f,
        2,0,0, 3,0,0, 2,1,0,  2,0,.003f, 3,0,.003f, 2,1,.003f
    };
    const uint32_t faces[] = {0, 1, 2, 3, 4, 5};
    const float queries[] = {.2f,.2f,0, .3f,.3f,.003f, 2.2f,.2f,0, 2.3f,.3f,.003f};
    const uint32_t groups[] = {7, 11}, swapped[] = {11, 7};
    FcdConfig cfg{};
    fcd_default_config(backend, 0.006f, &cfg);
    FcdDetector* det = fcd_create_directed_vt(targets, 6, faces, 2, queries, 2, 2, &cfg);
    if (!det) return false;

    uint32_t capacity = 0, ee = 0;
    fcd_get_pair_capacity(det, &capacity, &ee);
    std::vector<uint32_t> q(capacity), f(capacity);
    auto check = [&](const uint32_t* queryIds, const uint32_t* faceIds) {
        if (fcd_set_directed_groups(det, queryIds, faceIds) != 0) return false;
        FcdDetectStats stats{};
        if (fcd_detect_directed_vt(det, targets, queries, 0.006f, q.data(), f.data(), &stats) != 0 ||
            stats.vt_count != (queryIds ? 4u : 8u)) return false;
        bool seen[4][4] = {};
        for (uint32_t i = 0; i < stats.vt_count; ++i) {
            if (q[i] >= 4 || f[i] >= 4 || q[i] / 2 != f[i] / 2 || seen[q[i]][f[i]]) return false;
            if (queryIds && queryIds[q[i] % 2] == faceIds[f[i] % 2]) return false;
            seen[q[i]][f[i]] = true;
        }
        return true;
    };
    const bool ok = fcd_set_directed_groups(det, groups, nullptr) != 0 &&
                    fcd_set_directed_groups(det, nullptr, groups) != 0 &&
                    check(groups, groups) && check(groups, swapped) && check(nullptr, nullptr);
    fcd_destroy(det);
    return ok;
}

static int runNearestRegressionTest() {
    const uint32_t gn = 9u, pn = 8u, W = 4u;
    const float L = 0.16f;
    std::vector<float> tRest(gn * gn * 3u);
    for (uint32_t j = 0u; j < gn; ++j) {
        for (uint32_t i = 0u; i < gn; ++i) {
            const uint32_t idx = (j * gn + i) * 3u;
            tRest[idx + 0u] = (static_cast<float>(i) / (gn - 1u) - 0.5f) * L;
            tRest[idx + 1u] = (static_cast<float>(j) / (gn - 1u) - 0.5f) * L;
            tRest[idx + 2u] = 0.0f;
        }
    }
    std::vector<uint32_t> faces;
    for (uint32_t j = 0u; j < gn - 1u; ++j) {
        for (uint32_t i = 0u; i < gn - 1u; ++i) {
            const uint32_t v00 = j * gn + i, v10 = v00 + 1u, v01 = v00 + gn, v11 = v01 + 1u;
            faces.insert(faces.end(), {v00, v10, v11, v00, v11, v01});
        }
    }
    const uint32_t vCount = gn * gn, fCount = static_cast<uint32_t>(faces.size() / 3u), qCount = pn * pn;
    std::vector<float> qRest(qCount * 3u);
    for (uint32_t j = 0u; j < pn; ++j) {
        for (uint32_t i = 0u; i < pn; ++i) {
            const uint32_t idx = (j * pn + i) * 3u;
            const float x = (static_cast<float>(i) / (pn - 1u) - 0.5f) * L;
            const float y = (static_cast<float>(j) / (pn - 1u) - 0.5f) * L;
            qRest[idx + 0u] = x;
            qRest[idx + 1u] = y;
            qRest[idx + 2u] = 0.0015f + 2.5f * (x * x + y * y);
        }
    }

    std::vector<float> hT(W * vCount * 3u), hQ(W * qCount * 3u);
    std::vector<uint8_t> hMask(W * qCount, 1u);
    for (uint32_t w = 0u; w < W; ++w) {
        const float ox = 1.7f * static_cast<float>(w), oy = -0.9f * static_cast<float>(w);
        for (uint32_t v = 0u; v < vCount; ++v) {
            const size_t d = (static_cast<size_t>(w) * vCount + v) * 3u;
            hT[d + 0u] = tRest[v * 3u + 0u] + ox;
            hT[d + 1u] = tRest[v * 3u + 1u] + oy;
            hT[d + 2u] = 0.0005f * std::sin(15.0f * tRest[v * 3u + 0u] + static_cast<float>(w));
        }
        for (uint32_t q = 0u; q < qCount; ++q) {
            const size_t d = (static_cast<size_t>(w) * qCount + q) * 3u;
            hQ[d + 0u] = qRest[q * 3u + 0u] + ox;
            hQ[d + 1u] = qRest[q * 3u + 1u] + oy;
            hQ[d + 2u] = qRest[q * 3u + 2u];
            if ((q + w) % 5u == 0u) hMask[w * qCount + q] = 0u;
        }
    }

    auto verify = [&](const char* tag, float rad, bool useMask, bool checkDist2,
                      const int32_t* gotF, const float* gotD2) {
        const float r2 = rad * rad;
        for (uint32_t w = 0u; w < W; ++w) {
            const float* tw = hT.data() + static_cast<size_t>(w) * vCount * 3u;
            for (uint32_t q = 0u; q < qCount; ++q) {
                const uint32_t gq = w * qCount + q;
                const bool act = (!useMask) || (hMask[gq] != 0u);
                float bestD2 = r2;
                int32_t bestF = -1;
                if (act) {
                    const float* pq = hQ.data() + static_cast<size_t>(gq) * 3u;
                    for (uint32_t f = 0u; f < fCount; ++f) {
                        const float d2 = cpuTriDistSq(tw, faces[f * 3u], faces[f * 3u + 1u], faces[f * 3u + 2u],
                                                      pq[0], pq[1], pq[2]);
                        if (d2 < bestD2) {
                            bestD2 = d2;
                            bestF = static_cast<int32_t>(f);
                        }
                    }
                }
                const int32_t gf = gotF[gq];
                if (bestF < 0) {
                    if (gf != -1) {
                        std::fprintf(stderr, "[FAIL %s] w=%u q=%u expected -1 got %d\n", tag, w, q, gf);
                        std::exit(1);
                    }
                    if (checkDist2 && std::fabs(gotD2[gq] - r2) > 1e-9f) {
                        std::fprintf(stderr, "[FAIL %s] w=%u q=%u miss dist2=%.9g expected r2=%.9g\n", tag, w, q, gotD2[gq], r2);
                        std::exit(1);
                    }
                } else {
                    if (gf < 0 || static_cast<uint32_t>(gf) >= fCount) {
                        std::fprintf(stderr, "[FAIL %s] w=%u q=%u out-of-range local face %d (F=%u)\n", tag, w, q, gf, fCount);
                        std::exit(1);
                    }
                    const float* pq = hQ.data() + static_cast<size_t>(gq) * 3u;
                    const float actualD2 = cpuTriDistSq(tw, faces[gf * 3u], faces[gf * 3u + 1u], faces[gf * 3u + 2u],
                                                        pq[0], pq[1], pq[2]);
                    if (std::fabs(actualD2 - bestD2) > 1e-6f * std::max(r2, 1e-6f)) {
                        std::fprintf(stderr, "[FAIL %s] w=%u q=%u face=%d d2=%.9g best=%.9g\n", tag, w, q, gf, actualD2, bestD2);
                        std::exit(1);
                    }
                    if (checkDist2 && std::fabs(gotD2[gq] - actualD2) > 1e-6f * std::max(r2, 1e-6f)) {
                        std::fprintf(stderr, "[FAIL %s] w=%u q=%u gotD2=%.9g actual=%.9g\n", tag, w, q, gotD2[gq], actualD2);
                        std::exit(1);
                    }
                }
            }
        }
    };

    const FcdBackend backends[2] = { FCD_BACKEND_BVH8, FCD_BACKEND_MESHLET_KNN };
    const char* bNames[2] = { "bvh8", "meshlet" };
    std::vector<int32_t> sentinelF(W * qCount, 0x12345678);
    std::vector<float> sentinelD(W * qCount, -99.0f);

    for (int bi = 0; bi < 2; ++bi) {
        if (!checkDirectedGroups(backends[bi])) {
            std::fprintf(stderr, "[FAIL %s] fcd_set_directed_groups regression\n", bNames[bi]);
            return 1;
        }
        FcdConfig cfg{};
        fcd_default_config(backends[bi], 0.006f, &cfg);
        FcdDetector* det = fcd_create_directed_vt(tRest.data(), vCount, faces.data(), fCount, qRest.data(), qCount, W, &cfg);
        if (!det) {
            std::fprintf(stderr, "[FAIL] fcd_create_directed_vt failed for %s\n", bNames[bi]);
            return 1;
        }
        void* bT = fcd_metal_buffer_create(det, hT.data(), hT.size() * sizeof(float));
        void* bQ = fcd_metal_buffer_create(det, hQ.data(), hQ.size() * sizeof(float));
        void* bMask = fcd_metal_buffer_create(det, hMask.data(), hMask.size() * sizeof(uint8_t));
        void* bFace = fcd_metal_buffer_create(det, sentinelF.data(), sentinelF.size() * sizeof(int32_t));
        void* bDist2 = fcd_metal_buffer_create(det, sentinelD.data(), sentinelD.size() * sizeof(float));

        const int32_t* gotF = static_cast<const int32_t*>(fcd_metal_buffer_contents(bFace));
        const float* gotD = static_cast<const float*>(fcd_metal_buffer_contents(bDist2));

        // 1. Overwrite sentinels + mask + non-NULL dist2 across radius changes (0.006 -> 0.002 -> 0.012).
        for (float rad : { 0.006f, 0.002f, 0.012f }) {
            std::memcpy(fcd_metal_buffer_contents(bFace), sentinelF.data(), sentinelF.size() * sizeof(int32_t));
            std::memcpy(fcd_metal_buffer_contents(bDist2), sentinelD.data(), sentinelD.size() * sizeof(float));
            void* cmd = fcd_metal_command_buffer_create(det);
            if (fcd_metal_encode_directed_vt_nearest(det, cmd, bT, bQ, bMask, rad, bFace, bDist2) != 1 ||
                fcd_metal_command_buffer_run(cmd, nullptr) != 0) {
                std::fprintf(stderr, "[FAIL] encode_nearest failed (%s, r=%.3f)\n", bNames[bi], rad);
                return 1;
            }
            verify(bNames[bi], rad, true, true, gotF, gotD);
        }

        // 2. NULL nearest_dist2 + unmasked.
        std::memcpy(fcd_metal_buffer_contents(bFace), sentinelF.data(), sentinelF.size() * sizeof(int32_t));
        void* cmdNull = fcd_metal_command_buffer_create(det);
        if (fcd_metal_encode_directed_vt_nearest(det, cmdNull, bT, bQ, nullptr, 0.006f, bFace, nullptr) != 1 ||
            fcd_metal_command_buffer_run(cmdNull, nullptr) != 0) {
            std::fprintf(stderr, "[FAIL] encode_nearest NULL dist2 failed (%s)\n", bNames[bi]);
            return 1;
        }
        verify(bNames[bi], 0.006f, false, false, gotF, gotD);

        // 3. Multi-step replay across discovery & reuse steps.
        fcd_reset(det);
        for (int rep = 0; rep < 7; ++rep) {
            std::memcpy(fcd_metal_buffer_contents(bFace), sentinelF.data(), sentinelF.size() * sizeof(int32_t));
            std::memcpy(fcd_metal_buffer_contents(bDist2), sentinelD.data(), sentinelD.size() * sizeof(float));
            void* cmd = fcd_metal_command_buffer_create(det);
            if (fcd_metal_encode_directed_vt_nearest(det, cmd, bT, bQ, bMask, 0.006f, bFace, bDist2) != 1 ||
                fcd_metal_command_buffer_run(cmd, nullptr) != 0) {
                std::fprintf(stderr, "[FAIL] encode_nearest replay failed (%s)\n", bNames[bi]);
                return 1;
            }
            verify(bNames[bi], 0.006f, true, true, gotF, gotD);
        }

        fcd_metal_buffer_destroy(bT);
        fcd_metal_buffer_destroy(bQ);
        fcd_metal_buffer_destroy(bMask);
        fcd_metal_buffer_destroy(bFace);
        fcd_metal_buffer_destroy(bDist2);
        fcd_destroy(det);
    }

    std::printf("PASS: directed_vt_nearest Metal regression (bvh8 + meshlet: local IDs, mask/miss overwrite, NULL dist2, radius changes, multi-step replay, exclusion groups)\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--test-chunks") == 0) return testChunkPartition();
        if (std::strcmp(argv[i], "--test-nearest") == 0) {
            return runNearestRegressionTest();
        }
    }

    char devName[256] = {};
    if (fcd_metal_device_name(devName, sizeof(devName)) != 0) {
        std::fprintf(stderr, "No Metal GPU available\n");
        return 1;
    }

    std::vector<float> targetRest, queryRest;
    std::vector<uint32_t> faces;
    buildRestScene(targetRest, faces, queryRest);
    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);

    std::printf("# Directed VT Multi-Environment Benchmark (`%s`, Metal)\n\n", devName);
    std::printf("Scene: target=%u verts (%u faces), probes=%u external points, radius=%.4f m, steps=%u\n",
                vCount, fCount, qCount, QUERY_RADIUS, NUM_STEPS);

    // One-time Metal shader pipeline cache & GPU clock warm-up before timed tables.
    {
        std::vector<std::vector<float>> wT(NUM_STEPS), wQ(NUM_STEPS);
        std::vector<std::vector<uint8_t>> wM(NUM_STEPS);
        for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
            evalStepPositions(s, 1u, 0.35f, targetRest, queryRest, wT[s], wQ[s], wM[s]);
        }
        (void)runGeneralMegaMeshArm(FCD_BACKEND_BVH8, 1u, targetRest, faces, queryRest, wT, wQ);
        (void)runGeneralMegaMeshArm(FCD_BACKEND_MESHLET_KNN, 1u, targetRest, faces, queryRest, wT, wQ);
        (void)runDirectedArm(FCD_BACKEND_BVH8, 0u, false, 1u, targetRest, faces, queryRest, wT, wQ, wM, false);
        (void)runDirectedArm(FCD_BACKEND_MESHLET_KNN, 0u, false, 1u, targetRest, faces, queryRest, wT, wQ, wM, false);
    }

    const uint32_t worldCounts[] = {1u, 32u, 128u, 1024u};
    const struct { const char* name; float motionScale; } regimes[] = {
        { "Sub-CFL fine-substep contact (~0.06r/step, full s=6 reuse)", 0.35f },
        { "Fast lateral shear (~0.18r/step, frequent CFL resets)",        1.00f },
    };

    for (const auto& reg : regimes) {
        std::printf("\n## %s\n\n", reg.name);
        std::printf("| Backend | Worlds | GPU ms/step | us/world | Detector Mem (MiB) | VT Crit | VT Top-4 | Illegal |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        for (uint32_t W : worldCounts) {
            std::vector<std::vector<float>> stepTargets(NUM_STEPS), stepQueries(NUM_STEPS);
            std::vector<std::vector<uint8_t>> stepMasks(NUM_STEPS);
            uint64_t activeSum = 0u;
            for (uint32_t s = 0u; s < NUM_STEPS; ++s) {
                evalStepPositions(s, W, reg.motionScale, targetRest, queryRest, stepTargets[s], stepQueries[s], stepMasks[s]);
                if (s == NUM_STEPS - 1u) {
                    for (uint8_t b : stepMasks[s]) activeSum += b;
                }
            }
            const double activePct = 100.0 * static_cast<double>(activeSum) / (static_cast<double>(W) * qCount);
            std::fprintf(stderr, "[%s] Running W=%u (coarse-AABB active probes = %.1f%%)...\n", reg.name, W, activePct);

            const bool doOracle = (W <= 32u);

            auto printRow = [&](const char* label, const BenchResult& r, bool hasOracle) {
                if (hasOracle) {
                    std::printf("| %s | %u | %.3f | %.2f | %.1f | %.2f%% | %.2f%% | %u |\n",
                                label, W, r.gpuMsPerStep, r.usPerWorld, r.memMiB, r.critRecall, r.top4Recall, r.illegal);
                } else {
                    std::printf("| %s | %u | %.3f | %.2f | %.1f | — | — | — |\n",
                                label, W, r.gpuMsPerStep, r.usPerWorld, r.memMiB);
                }
            };

            printRow("`general-bvh8` (mega-mesh)",
                     runGeneralMegaMeshArm(FCD_BACKEND_BVH8, W, targetRest, faces, queryRest, stepTargets, stepQueries), false);
            printRow("`general-meshlet` (mega-mesh)",
                     runGeneralMegaMeshArm(FCD_BACKEND_MESHLET_KNN, W, targetRest, faces, queryRest, stepTargets, stepQueries), false);
            printRow("`directed-bvh8`",
                     runDirectedArm(FCD_BACKEND_BVH8, 0u, false, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            printRow("`directed-bvh8` + AABB mask",
                     runDirectedArm(FCD_BACKEND_BVH8, 0u, true, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            printRow("`directed-meshlet` (s=6)",
                     runDirectedArm(FCD_BACKEND_MESHLET_KNN, 0u, false, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            printRow("`directed-meshlet` (high)",
                     runDirectedArm(FCD_BACKEND_MESHLET_KNN, 1u, false, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            printRow("`directed-meshlet` + AABB mask",
                     runDirectedArm(FCD_BACKEND_MESHLET_KNN, 0u, true, W, targetRest, faces, queryRest, stepTargets, stepQueries, stepMasks, doOracle), doOracle);
            std::fflush(stdout);
        }
    }

    return 0;
}
