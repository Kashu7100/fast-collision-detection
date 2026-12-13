#pragma once

// Include after the engine types. Share the single-world device bodies without
// changing the launch bounds or entry points in the regular st_knn.cu TU.
#define FCD_ST_WORLD_BENCH
#include "st_knn.cu"
#undef FCD_ST_WORLD_BENCH

namespace st_worlds {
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
__device__ __forceinline__ void packBody(StCudaParams u, Topology top, const State* states) {
    const auto& z = states[blockIdx.y];
    st::st_pack_insert_hash_kernel<false>(u, 0, z.pos, top.faces, z.hashCount, z.slots, top.edges, z.face,
                                          z.edge, z.hash, z.counts, z.longState, z.longQueue, nullptr,
                                          nullptr);
}
template <int A, bool H>
__device__ __forceinline__ void vtBody(StCudaParams u, Topology top, const State& z) {
    const U p = u.detectCount & 1;
    st::st_prop_vt_kernel<A, H, false, false>(u, z.pos, z.face, top.adjGraph, top.adj, top.faceAdj,
                                              z.hashCount, z.slots, z.vt[p], z.vt[1 - p], z.counts, z.vtV,
                                              z.vtF, z.prev, z.hash, top.vertFace, z.vtRev[p],
                                              z.vtRev[1 - p], nullptr, nullptr);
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
template <int A, bool H>
__device__ __forceinline__ void eeBody(StCudaParams u, Topology top, const State& z) {
    const U p = u.detectCount & 1;
    st::st_prop_ee_kernel<A, H, false, false>(
        u, z.edge, top.edgeAdj, z.vt[1 - p], top.faceEdges, z.ee[p], z.ee[1 - p], z.counts, z.eeA, z.eeB,
        top.adj, z.hashCount, z.slots, z.hash, z.eeRev[p], z.eeRev[1 - p], z.longState, nullptr);
}
} // namespace st_worlds
