#pragma once

// Only used by the standalone benchmark binary. Compile the real detector
// implementation here instead of linking a second engine or copying its layout.
#include "fast_collision_engine.cu"
#define FCD_ST_WORLD_BENCH
#include "st_knn.cu"
#undef FCD_ST_WORLD_BENCH
#include "dispatch.hpp"

namespace multi {
static_assert(FCD_ST_KNN_SLOTS == 4, "the native EE launch bounds require K=4");
using fcd::StCudaParams;
using fcd::StEdgeGeo;
using fcd::StFaceGeo;
namespace st = fcd::world_body;
using U = uint32_t;
struct Topology {
    const U *faces, *edges, *adjGraph, *faceAdj, *faceEdges, *edgeAdj, *vertFace;
    const void* adj;
};
struct alignas(16) State {
    const float* pos;
    float4* prev;
    U *hash, *longState, *longQueue, *counts, *vtV, *vtF, *eeA, *eeB;
    U *hashCount, *slots;
    StFaceGeo* face;
    StEdgeGeo* edge;
    U* vt[2];
    U* vtRev[2];
    U* ee[2];
    U* eeRev[2];
};
__device__ __forceinline__ void motionBody(StCudaParams u, const State* states) {
    const auto& z = states[blockIdx.y];
    st::st_cfl_check_kernel<false>(u, z.pos, z.prev, z.hash, z.counts, z.longState, nullptr, nullptr);
}
__global__ void motion(StCudaParams u, const State* states) { motionBody(u, states); }
__device__ __forceinline__ void packBody(StCudaParams u, Topology top, const State* states) {
    const auto& z = states[blockIdx.y];
    st::st_pack_insert_hash_kernel<false>(u, 0, z.pos, top.faces, z.hashCount, z.slots, top.edges, z.face,
                                          z.edge, z.hash, z.counts, z.longState, z.longQueue, nullptr,
                                          nullptr);
}
__global__ void pack(StCudaParams u, Topology top, const State* states) { packBody(u, top, states); }
template <int A, bool H>
__device__ __forceinline__ void vtBody(StCudaParams u, Topology top, const State* states) {
    const auto& z = states[blockIdx.y];
    const U p = u.detectCount & 1;
    st::st_prop_vt_kernel<A, H, false, false>(u, z.pos, z.face, top.adjGraph, top.adj, top.faceAdj,
                                              z.hashCount, z.slots, z.vt[p], z.vt[1 - p], z.counts, z.vtV,
                                              z.vtF, z.prev, z.hash, top.vertFace, z.vtRev[p],
                                              z.vtRev[1 - p], nullptr, nullptr);
}
template <int A, bool H>
__global__ void __launch_bounds__(128) vt(StCudaParams u, Topology top, const State* states) {
    vtBody<A, H>(u, top, states);
}
template <int A>
__device__ __forceinline__ void tailBody(StCudaParams u, Topology top, const State* states) {
    const auto& z = states[blockIdx.y];
    const U p = u.detectCount & 1;
    st::st_prop_ee_long_kernel<A, false>(u, z.edge, top.edgeAdj, z.vt[1 - p], top.faceEdges, z.ee[p],
                                         z.ee[1 - p], z.counts, z.eeA, z.eeB, top.adj, z.hashCount,
                                         z.slots, z.hash, z.eeRev[p], z.eeRev[1 - p], z.longState,
                                         z.longQueue, nullptr);
}
template <int A>
__global__ void __launch_bounds__(128) tail(StCudaParams u, Topology top, const State* states) {
    tailBody<A>(u, top, states);
}
template <int A, bool H>
__device__ __forceinline__ void eeBody(StCudaParams u, Topology top, const State* states) {
    const auto& z = states[blockIdx.y];
    const U p = u.detectCount & 1;
    st::st_prop_ee_kernel<A, H, false, false>(
        u, z.edge, top.edgeAdj, z.vt[1 - p], top.faceEdges, z.ee[p], z.ee[1 - p], z.counts, z.eeA, z.eeB,
        top.adj, z.hashCount, z.slots, z.hash, z.eeRev[p], z.eeRev[1 - p], z.longState, nullptr);
}
template <int A, bool H>
__global__ void __launch_bounds__(128, 7) ee(StCudaParams u, Topology top, const State* states) {
    eeBody<A, H>(u, top, states);
}
struct Native {
    Batch& b;
    Topology top;
    Buffer<State> states;
    U tick{}, v, f, e, buckets, maxV, maxE;
    float avg;
    bool compact;
    explicit Native(Batch& batch) : b(batch), states(b.worlds) {
        require(b.worlds && b.worlds <= 65535, "invalid batch size");
        const auto& a = *b.detectors[0]->engine;
        require(a.stReady && a.st && a.deviceMesh, "uninitialized ST-kNN");
        const auto& d = *a.deviceMesh;
        const auto& s = *a.st;
        require(!s.stRemap && !d.ringMore,
                "requires homogeneous non-remapped, one-ring, shared hash detectors");
        compact = s.canCompactVertAdj8;
        v = a.mesh.vertexCount;
        f = a.mesh.faceCount;
        e = a.mesh.edgeCount;
        buckets = a.hashBuckets;
        maxV = b.io[0]->vt;
        maxE = b.io[0]->ee;
        avg = a.mesh.avgEdgeLen;
        top = {d.d_faces,     d.d_edges,    s.d_vertGraph8, s.d_faceAdj4,
               s.d_faceEdges, s.d_edgeAdj8, s.d_vertFace2,  compact ? s.d_vertAdj8Compact : d.d_vertAdj8};
        std::vector<State> table;
        std::set<const void*> distinct;
        auto unique = [&](const void* ptr) {
            require(ptr && distinct.insert(ptr).second, "missing or aliased world state");
        };
        for (unsigned w = 0; w < b.worlds; ++w) {
            const auto& m = *b.detectors[w]->engine;
            const auto& io = *b.io[w];
            require(m.st == a.st && m.deviceMesh == a.deviceMesh && m.config.hash_stride == 2 &&
                        m.stReady && !m.stFastBudget && m.hashBuckets == buckets && io.vt == maxV &&
                        io.ee == maxE && m.stDetectCount == 0,
                    "batch mismatch");
            unique(m.d_stPrevPos4);
            unique(m.d_stFaceGeo);
            unique(m.d_stEdgeGeo);
            unique(io.pos.p);
            for (auto ptr :
                 {m.d_stDoHashFlag, m.d_stLongState, m.d_stLongEdgeQueue, io.counts.p, io.v.p, io.f.p,
                  io.a.p, io.b.p, m.d_faceHashCount, m.d_faceHashSlots, m.d_vtCandA, m.d_vtCandB,
                  m.d_vtRevA, m.d_vtRevB, m.d_eeCandA, m.d_eeCandB, m.d_eeRevA, m.d_eeRevB})
                unique(ptr);
            table.push_back({io.pos.p,
                             m.d_stPrevPos4,
                             m.d_stDoHashFlag,
                             m.d_stLongState,
                             m.d_stLongEdgeQueue,
                             io.counts.p,
                             io.v.p,
                             io.f.p,
                             io.a.p,
                             io.b.p,
                             m.d_faceHashCount,
                             m.d_faceHashSlots,
                             m.d_stFaceGeo,
                             m.d_stEdgeGeo,
                             {m.d_vtCandA, m.d_vtCandB},
                             {m.d_vtRevA, m.d_vtRevB},
                             {m.d_eeCandA, m.d_eeCandB},
                             {m.d_eeRevA, m.d_eeRevB}});
        }
        check(cudaMemcpy(states.p, table.data(), table.size() * sizeof(State), cudaMemcpyHostToDevice));
    }
    // Direct warmup advances the original detectors. Never resume direct
    // encoding after native steps until the entire batch has been reset.
    void begin(unsigned expected) {
        require(!b.externalSteps, "reset before starting another native rollout");
        for (const auto& d : b.detectors)
            require(d->engine->stDetectCount == expected, "inconsistent starting phase");
        tick = expected;
        b.externalSteps = true;
    }
    template <int A, bool H>
    void launch(StCudaParams u, const State* z, U n, U longBlocks, cudaStream_t stream) const {
        if (!H)
            motion<<<dim3((v + 255) / 256, n), 256, 0, stream>>>(u, z);
        U work = std::max(std::max(f, e), (buckets + 3) / 4);
        pack<<<dim3((work + 255) / 256, n), 256, 0, stream>>>(u, top, z);
        vt<A, H><<<dim3((v + 31) / 32, n), 128, 0, stream>>>(u, top, z);
        tail<A><<<dim3(std::min(longBlocks, (e + 3) / 4), n), 128, 0, stream>>>(u, top, z);
        ee<A, H><<<dim3((e + 31) / 32, n), 128, 0, stream>>>(u, top, z);
    }
    // One shared schedule for homogeneous worlds. Motion decisions remain in each world's state.
    void step(U tile = 0, U longBlocks = 256) {
        require(b.externalSteps, "call begin after reset");
        StCudaParams u{};
        U ping{};
        int32_t cfl{};
        fcd_core_prepare_st_step(&tick, 2, v, f, e, buckets, radius, avg, maxV, maxE, &u, &ping, &cfl);
        require(ping == (u.detectCount & 1u) && longBlocks, "unsupported schedule");
        if (!tile || tile > b.worlds)
            tile = b.worlds;
        const auto stream = b.root();
        for (U i = 0; i < b.worlds; i += tile) {
            const auto z = states.p + i;
            U n = std::min(tile, b.worlds - i);
            if (compact) {
                if (cfl)
                    launch<st::kAdjCompact, false>(u, z, n, longBlocks, stream);
                else
                    launch<st::kAdjCompact, true>(u, z, n, longBlocks, stream);
            } else {
                if (cfl)
                    launch<st::kAdjRow, false>(u, z, n, longBlocks, stream);
                else
                    launch<st::kAdjRow, true>(u, z, n, longBlocks, stream);
            }
        }
        check(cudaGetLastError());
    }
};
} // namespace multi
