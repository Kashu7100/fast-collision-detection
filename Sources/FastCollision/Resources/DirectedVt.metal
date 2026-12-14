#include <metal_stdlib>
using namespace metal;

#include "fcd_gpu_common.h"

#ifndef DVT_BVH_TOP_K
#define DVT_BVH_TOP_K 4
#endif

#ifndef DVT_MS_TOP_K
#define DVT_MS_TOP_K 4
#endif

constant bool DVT_BOX_TEST     [[function_constant(0)]];
constant bool DVT_NEAREST_ONLY [[function_constant(1)]];
constant bool DVT_USE_GROUPS   [[function_constant(2)]];

constant uint  DVT_INVALID_ID       = FCD_INVALID_ID;
constant float DVT_FLT_MAX          = 3.402823466e+38f;
constant float DVT_HALF_MAX         = 65504.0f;
constant half  DVT_HALF_MAX_H       = 65504.0h;
// 3 * 147.5^2 = 65268.75 <= 65504.0: clamped FP16 box gaps never overflow to Inf under fast-math.
constant half  DVT_GAP_CLAMP_H      = 147.5h;
constant float DVT_GAP_CLAMP_SQ_F32 = 21750.0f;

constant uint  DVT_MS_SLOTS         = DVT_MS_TOP_K;
constant uint  DVT_MS_STRIDE4       = (DVT_MS_TOP_K == 8) ? 2u : 1u;
constant uint  DVT_MS_VT_SG_PER_TG  = 2u;
constant uint  DVT_MS_CAND_CAP      = 64u;

// ============================================================================
// Shared FP16 Directed Rounding, Vector & SIMD Helpers
// ============================================================================

inline bool dvtNonFinite3(float3 a) {
    return any((as_type<uint3>(a) & 0x7f800000u) == 0x7f800000u);
}

inline float3 dvtReadV3(device const float* arr, uint idx) {
    size_t o = size_t(idx) * 3ul;
    return float3(arr[o], arr[o + 1ul], arr[o + 2ul]);
}

inline float3 dvtWorldOriginFromTarget(device const float* targetWorld, uint anchorV) {
    float3 a = dvtReadV3(targetWorld, anchorV);
    return dvtNonFinite3(a) ? float3(0.0f) : a;
}

inline half dvtRoundDownHalf(float v) {
    float c = clamp(v, -DVT_HALF_MAX, DVT_HALF_MAX);
    half h = half(c);
    ushort bits = as_type<ushort>(h);
    ushort step = select(ushort(bits - 1u), ushort(bits + 1u), (bits & 0x8000u) != 0u);
    step = select(step, ushort(0x8001u), (bits & 0x7FFFu) == 0u);
    return select(h, as_type<half>(step), float(h) > c);
}

inline half dvtRoundUpHalf(float v) {
    float c = clamp(v, -DVT_HALF_MAX, DVT_HALF_MAX);
    half h = half(c);
    ushort bits = as_type<ushort>(h);
    ushort step = select(ushort(bits + 1u), ushort(bits - 1u), (bits & 0x8000u) != 0u);
    step = select(step, ushort(0x0001u), (bits & 0x7FFFu) == 0u);
    return select(h, as_type<half>(step), float(h) < c);
}

inline half3 dvtRoundDownHalf3(float3 v) {
    float3 c = clamp(v, float3(-DVT_HALF_MAX), float3(DVT_HALF_MAX));
    half3 h = half3(c);
    ushort3 bits = as_type<ushort3>(h);
    ushort3 step = select(bits - ushort3(1u), bits + ushort3(1u), (bits & ushort3(0x8000u)) != ushort3(0u));
    step = select(step, ushort3(0x8001u), (bits & ushort3(0x7FFFu)) == ushort3(0u));
    return select(h, as_type<half3>(step), float3(h) > c);
}

inline half3 dvtRoundUpHalf3(float3 v) {
    float3 c = clamp(v, float3(-DVT_HALF_MAX), float3(DVT_HALF_MAX));
    half3 h = half3(c);
    ushort3 bits = as_type<ushort3>(h);
    ushort3 step = select(bits + ushort3(1u), bits - ushort3(1u), (bits & ushort3(0x8000u)) != ushort3(0u));
    step = select(step, ushort3(0x0001u), (bits & ushort3(0x7FFFu)) == ushort3(0u));
    return select(h, as_type<half3>(step), float3(h) < c);
}

inline half4 dvtRoundDownHalf4(float4 v) {
    float4 c = clamp(v, float4(-DVT_HALF_MAX), float4(DVT_HALF_MAX));
    half4 h = half4(c);
    ushort4 bits = as_type<ushort4>(h);
    ushort4 step = select(bits - ushort4(1u), bits + ushort4(1u), (bits & ushort4(0x8000u)) != ushort4(0u));
    step = select(step, ushort4(0x8001u), (bits & ushort4(0x7FFFu)) == ushort4(0u));
    return select(h, as_type<half4>(step), float4(h) > c);
}

inline half4 dvtRoundUpHalf4(float4 v) {
    float4 c = clamp(v, float4(-DVT_HALF_MAX), float4(DVT_HALF_MAX));
    half4 h = half4(c);
    ushort4 bits = as_type<ushort4>(h);
    ushort4 step = select(bits + ushort4(1u), bits - ushort4(1u), (bits & ushort4(0x8000u)) != ushort4(0u));
    step = select(step, ushort4(0x0001u), (bits & ushort4(0x7FFFu)) == ushort4(0u));
    return select(h, as_type<half4>(step), float4(h) < c);
}

inline half dvtHalfDown(float v, float o) {
    float d = v - o;
    return dvtRoundDownHalf(fma(-abs(d), 0x1p-22f, d));
}

inline half dvtHalfUp(float v, float o) {
    float d = v - o;
    return dvtRoundUpHalf(fma(abs(d), 0x1p-22f, d));
}

inline half3 dvtHalfDown3(float3 v, float3 o) {
    float3 d = v - o;
    return dvtRoundDownHalf3(fma(-abs(d), float3(0x1p-22f), d));
}

inline half3 dvtHalfUp3(float3 v, float3 o) {
    float3 d = v - o;
    return dvtRoundUpHalf3(fma(abs(d), float3(0x1p-22f), d));
}

inline half4 dvtHalfDown4(float4 v, float o) {
    float4 d = v - o;
    return dvtRoundDownHalf4(fma(-abs(d), float4(0x1p-22f), d));
}

inline half4 dvtHalfUp4(float4 v, float o) {
    float4 d = v - o;
    return dvtRoundUpHalf4(fma(abs(d), float4(0x1p-22f), d));
}

inline half dvtThreshHalfUp(float wSq) {
    return (wSq >= DVT_GAP_CLAMP_SQ_F32) ? DVT_HALF_MAX_H : dvtRoundUpHalf(wSq);
}

inline void dvtReserveSimdSlots(uint lane, uint cnt, device atomic_uint* counter, thread uint& outBase) {
    uint sgTotal = simd_sum(cnt);
    if (sgTotal == 0u) {
        outBase = 0u;
        return;
    }
    uint sgBase = 0u;
    if (lane == 0u) {
        sgBase = atomic_fetch_add_explicit(counter, sgTotal, memory_order_relaxed);
    }
    sgBase = simd_broadcast_first(sgBase);
    outBase = sgBase + simd_prefix_exclusive_sum(cnt);
}

// ============================================================================
// PART 1: World-Batched Directed BVH8 (VT-Only, Shared Topology, World-Local FP16)
// ============================================================================

struct DvtBvh8Node {
    half4 minX0, minX1;
    half4 minY0, minY1;
    half4 minZ0, minZ1;
    half4 maxX0, maxX1;
    half4 maxY0, maxY1;
    half4 maxZ0, maxZ1;
};
static_assert(sizeof(DvtBvh8Node) == 96, "DvtBvh8Node must be 96 bytes");

struct DvtBvh8Params {
    FcdBvh8Params faceU;
    uint targetVertexCount;
    uint queryCount;
    uint worldCount;
    uint totalNodes;
    uint scratchAStride;
    uint scratchBStride;
    uint anchorV;
    uint clearCounters;
    uint hasActiveMask;
    uint hasNearestDist2;
    uint _pad0;
    uint _pad1;
};
static_assert(sizeof(DvtBvh8Params) == 140, "DvtBvh8Params must be 140 bytes");

struct DvtBvh8UpperParams {
    uint startLevel;
    uint inCount;
    uint inStride;
    uint outStride;
};
static_assert(sizeof(DvtBvh8UpperParams) == 16, "DvtBvh8UpperParams must be 16 bytes");

inline void dvtBvh8PackNodeRel(
    device DvtBvh8Node& dst,
    threadgroup const packed_float3* sLo,
    threadgroup const packed_float3* sHi,
    uint base,
    float3 origin,
    thread float3& outLo,
    thread float3& outHi
) {
    float3 lo0 = float3(sLo[base + 0u]), hi0 = float3(sHi[base + 0u]);
    float3 lo1 = float3(sLo[base + 1u]), hi1 = float3(sHi[base + 1u]);
    float3 lo2 = float3(sLo[base + 2u]), hi2 = float3(sHi[base + 2u]);
    float3 lo3 = float3(sLo[base + 3u]), hi3 = float3(sHi[base + 3u]);
    float3 lo4 = float3(sLo[base + 4u]), hi4 = float3(sHi[base + 4u]);
    float3 lo5 = float3(sLo[base + 5u]), hi5 = float3(sHi[base + 5u]);
    float3 lo6 = float3(sLo[base + 6u]), hi6 = float3(sHi[base + 6u]);
    float3 lo7 = float3(sLo[base + 7u]), hi7 = float3(sHi[base + 7u]);

    bool4 e0 = float4(lo0.x, lo1.x, lo2.x, lo3.x) > float4(hi0.x, hi1.x, hi2.x, hi3.x);
    bool4 e1 = float4(lo4.x, lo5.x, lo6.x, lo7.x) > float4(hi4.x, hi5.x, hi6.x, hi7.x);

    dst.minX0 = select(dvtHalfDown4(float4(lo0.x, lo1.x, lo2.x, lo3.x), origin.x), half4(DVT_HALF_MAX_H), e0);
    dst.minX1 = select(dvtHalfDown4(float4(lo4.x, lo5.x, lo6.x, lo7.x), origin.x), half4(DVT_HALF_MAX_H), e1);
    dst.minY0 = select(dvtHalfDown4(float4(lo0.y, lo1.y, lo2.y, lo3.y), origin.y), half4(DVT_HALF_MAX_H), e0);
    dst.minY1 = select(dvtHalfDown4(float4(lo4.y, lo5.y, lo6.y, lo7.y), origin.y), half4(DVT_HALF_MAX_H), e1);
    dst.minZ0 = select(dvtHalfDown4(float4(lo0.z, lo1.z, lo2.z, lo3.z), origin.z), half4(DVT_HALF_MAX_H), e0);
    dst.minZ1 = select(dvtHalfDown4(float4(lo4.z, lo5.z, lo6.z, lo7.z), origin.z), half4(DVT_HALF_MAX_H), e1);

    dst.maxX0 = select(dvtHalfUp4(float4(hi0.x, hi1.x, hi2.x, hi3.x), origin.x), half4(-DVT_HALF_MAX_H), e0);
    dst.maxX1 = select(dvtHalfUp4(float4(hi4.x, hi5.x, hi6.x, hi7.x), origin.x), half4(-DVT_HALF_MAX_H), e1);
    dst.maxY0 = select(dvtHalfUp4(float4(hi0.y, hi1.y, hi2.y, hi3.y), origin.y), half4(-DVT_HALF_MAX_H), e0);
    dst.maxY1 = select(dvtHalfUp4(float4(hi4.y, hi5.y, hi6.y, hi7.y), origin.y), half4(-DVT_HALF_MAX_H), e1);
    dst.maxZ0 = select(dvtHalfUp4(float4(hi0.z, hi1.z, hi2.z, hi3.z), origin.z), half4(-DVT_HALF_MAX_H), e0);
    dst.maxZ1 = select(dvtHalfUp4(float4(hi4.z, hi5.z, hi6.z, hi7.z), origin.z), half4(-DVT_HALF_MAX_H), e1);

    float3 aLo = min(min(lo0, lo1), min(lo2, lo3));
    float3 bLo = min(min(lo4, lo5), min(lo6, lo7));
    float3 aHi = max(max(hi0, hi1), max(hi2, hi3));
    float3 bHi = max(max(hi4, hi5), max(hi6, hi7));
    outLo = min(aLo, bLo);
    outHi = max(aHi, bHi);
}

// Kernel 1 (BVH8): Pack target pos4 and build L0 + L1 + L2 per world in world-local FP16 boxes.
kernel void dvt_bvh8_refit_bottom(
    constant DvtBvh8Params& p [[buffer(0)]],
    device const float* targetXyz [[buffer(1)]],
    device const uint4* faceVertsOrdered [[buffer(2)]],
    device DvtBvh8Node* allFaceNodes [[buffer(3)]],
    device FcdBvhBounds* allScratchOut [[buffer(4)]],
    device float4* allTargetPos4 [[buffer(5)]],
    device float4* worldOrigins [[buffer(6)]],
    device atomic_uint* pairCounts [[buffer(7)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    const uint tgId = tgPos.x;
    const uint w = tgPos.y;
    if (w >= p.worldCount) return;

    if (p.clearCounters != 0u && w == 0u && tgId == 0u && lid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }

    device const float* targetWorld = targetXyz + size_t(w) * size_t(p.targetVertexCount) * 3ul;
    const float3 origin = dvtWorldOriginFromTarget(targetWorld, p.anchorV);
    if (tgId == 0u && lid == 0u) {
        worldOrigins[w] = float4(origin, 0.0f);
    }

    const uint faceTgCount = (p.faceU.primCount + 511u) >> 9u;
    if (tgId >= faceTgCount) {
        const uint v = (tgId - faceTgCount) * 512u + lid;
        if (v < p.targetVertexCount) {
            const float3 pos = dvtReadV3(targetWorld, v);
            allTargetPos4[size_t(w) * size_t(p.targetVertexCount) + size_t(v)] = float4(pos, 0.0f);
        }
        return;
    }

    threadgroup packed_float3 sLo[512];
    threadgroup packed_float3 sHi[512];
    threadgroup packed_float3 l0Lo[64];
    threadgroup packed_float3 l0Hi[64];
    threadgroup packed_float3 l1Lo[8];
    threadgroup packed_float3 l1Hi[8];

    const float3 emptyLo = float3(DVT_FLT_MAX);
    const float3 emptyHi = float3(-DVT_FLT_MAX);

    const uint primIdx = tgId * 512u + lid;
    float3 lo = emptyLo;
    float3 hi = emptyHi;
    if (primIdx < p.faceU.primCount) {
        const uint4 fv = faceVertsOrdered[primIdx];
        const float3 a = dvtReadV3(targetWorld, fv.x);
        const float3 b = dvtReadV3(targetWorld, fv.y);
        const float3 c = dvtReadV3(targetWorld, fv.z);
        if (!dvtNonFinite3(a) && !dvtNonFinite3(b) && !dvtNonFinite3(c)) {
            lo = min(a, min(b, c));
            hi = max(a, max(b, c));
        }
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device DvtBvh8Node* nodes = allFaceNodes + size_t(w) * size_t(p.totalNodes);

    if (lid < 64u) {
        const uint n0 = tgId * 64u + lid;
        float3 uLo = emptyLo;
        float3 uHi = emptyHi;
        if (n0 < p.faceU.levelCount[0]) {
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[0] + n0], sLo, sHi, lid * 8u, origin, uLo, uHi);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.faceU.numLevels > 1u && lid < 8u) {
        const uint n1 = tgId * 8u + lid;
        float3 uLo = emptyLo;
        float3 uHi = emptyHi;
        if (n1 < p.faceU.levelCount[1]) {
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[1] + n1], l0Lo, l0Hi, lid * 8u, origin, uLo, uHi);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.faceU.numLevels > 2u && lid == 0u) {
        if (tgId < p.faceU.levelCount[2]) {
            float3 rLo, rHi;
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[2] + tgId], l1Lo, l1Hi, 0u, origin, rLo, rHi);
            device FcdBvhBounds* scratch = allScratchOut + size_t(w) * size_t(p.scratchAStride);
            scratch[tgId].loX = rLo.x; scratch[tgId].loY = rLo.y; scratch[tgId].loZ = rLo.z;
            scratch[tgId].hiX = rHi.x; scratch[tgId].hiY = rHi.y; scratch[tgId].hiZ = rHi.z;
        }
    }
}

// Kernel 2 (BVH8): Upper-level refit (3 levels per launch) across all worlds simultaneously.
kernel void dvt_bvh8_refit_upper(
    constant DvtBvh8Params& p [[buffer(0)]],
    constant DvtBvh8UpperParams& up [[buffer(1)]],
    device const FcdBvhBounds* allScratchIn [[buffer(2)]],
    device DvtBvh8Node* allFaceNodes [[buffer(3)]],
    device FcdBvhBounds* allScratchOut [[buffer(4)]],
    device const float4* worldOrigins [[buffer(5)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    const uint tgId = tgPos.x;
    const uint w = tgPos.y;
    if (w >= p.worldCount) return;

    const float3 origin = worldOrigins[w].xyz;
    const float3 emptyLo = float3(DVT_FLT_MAX);
    const float3 emptyHi = float3(-DVT_FLT_MAX);

    threadgroup packed_float3 sLo[512];
    threadgroup packed_float3 sHi[512];
    threadgroup packed_float3 l0Lo[64];
    threadgroup packed_float3 l0Hi[64];
    threadgroup packed_float3 l1Lo[8];
    threadgroup packed_float3 l1Hi[8];

    device const FcdBvhBounds* scratchIn = allScratchIn + size_t(w) * size_t(up.inStride);
    device DvtBvh8Node* nodes = allFaceNodes + size_t(w) * size_t(p.totalNodes);

    const uint idx = tgId * 512u + lid;
    float3 lo = emptyLo;
    float3 hi = emptyHi;
    if (idx < up.inCount) {
        const FcdBvhBounds b = scratchIn[idx];
        lo = float3(b.loX, b.loY, b.loZ);
        hi = float3(b.hiX, b.hiY, b.hiZ);
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lvl0 = up.startLevel;
    if (lvl0 < p.faceU.numLevels && lid < 64u) {
        const uint n0 = tgId * 64u + lid;
        float3 uLo = emptyLo;
        float3 uHi = emptyHi;
        if (n0 < p.faceU.levelCount[lvl0]) {
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[lvl0] + n0], sLo, sHi, lid * 8u, origin, uLo, uHi);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lvl1 = lvl0 + 1u;
    if (lvl1 < p.faceU.numLevels && lid < 8u) {
        const uint n1 = tgId * 8u + lid;
        float3 uLo = emptyLo;
        float3 uHi = emptyHi;
        if (n1 < p.faceU.levelCount[lvl1]) {
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[lvl1] + n1], l0Lo, l0Hi, lid * 8u, origin, uLo, uHi);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lvl2 = lvl0 + 2u;
    if (lvl2 < p.faceU.numLevels && lid == 0u) {
        if (tgId < p.faceU.levelCount[lvl2]) {
            float3 rLo, rHi;
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[lvl2] + tgId], l1Lo, l1Hi, 0u, origin, rLo, rHi);
            device FcdBvhBounds* scratchOut = allScratchOut + size_t(w) * size_t(up.outStride);
            scratchOut[tgId].loX = rLo.x; scratchOut[tgId].loY = rLo.y; scratchOut[tgId].loZ = rLo.z;
            scratchOut[tgId].hiX = rHi.x; scratchOut[tgId].hiY = rHi.y; scratchOut[tgId].hiZ = rHi.z;
        }
    }
}

inline uint dvtBvh8TestChildrenBox(device const DvtBvh8Node* nd, half3 loH, half3 hiH) {
    bool4 h0 = (nd->minX0 <= nd->maxX0)
             & (nd->minX0 <= hiH.x) & (nd->maxX0 >= loH.x)
             & (nd->minY0 <= hiH.y) & (nd->maxY0 >= loH.y)
             & (nd->minZ0 <= hiH.z) & (nd->maxZ0 >= loH.z);
    bool4 h1 = (nd->minX1 <= nd->maxX1)
             & (nd->minX1 <= hiH.x) & (nd->maxX1 >= loH.x)
             & (nd->minY1 <= hiH.y) & (nd->maxY1 >= loH.y)
             & (nd->minZ1 <= hiH.z) & (nd->maxZ1 >= loH.z);
    return uint(h0.x) | (uint(h0.y) << 1u) | (uint(h0.z) << 2u) | (uint(h0.w) << 3u)
         | (uint(h1.x) << 4u) | (uint(h1.y) << 5u) | (uint(h1.z) << 6u) | (uint(h1.w) << 7u);
}

inline uint dvtBvh8TestChildrenF32(device const DvtBvh8Node* nd, float3 qRel, float r2T, thread float* cd2) {
    bool4 ok0 = nd->minX0 <= nd->maxX0;
    float4 dx0 = max(max(float4(nd->minX0) - qRel.x, qRel.x - float4(nd->maxX0)), float4(0.0f));
    float4 dy0 = max(max(float4(nd->minY0) - qRel.y, qRel.y - float4(nd->maxY0)), float4(0.0f));
    float4 dz0 = max(max(float4(nd->minZ0) - qRel.z, qRel.z - float4(nd->maxZ0)), float4(0.0f));
    float4 d20 = fma(dx0, dx0, fma(dy0, dy0, dz0 * dz0));
    cd2[0] = d20.x; cd2[1] = d20.y; cd2[2] = d20.z; cd2[3] = d20.w;

    bool4 ok1 = nd->minX1 <= nd->maxX1;
    float4 dx1 = max(max(float4(nd->minX1) - qRel.x, qRel.x - float4(nd->maxX1)), float4(0.0f));
    float4 dy1 = max(max(float4(nd->minY1) - qRel.y, qRel.y - float4(nd->maxY1)), float4(0.0f));
    float4 dz1 = max(max(float4(nd->minZ1) - qRel.z, qRel.z - float4(nd->maxZ1)), float4(0.0f));
    float4 d21 = fma(dx1, dx1, fma(dy1, dy1, dz1 * dz1));
    cd2[4] = d21.x; cd2[5] = d21.y; cd2[6] = d21.z; cd2[7] = d21.w;

    bool4 h0 = ok0 & (d20 <= r2T);
    bool4 h1 = ok1 & (d21 <= r2T);
    return uint(h0.x) | (uint(h0.y) << 1u) | (uint(h0.z) << 2u) | (uint(h0.w) << 3u)
         | (uint(h1.x) << 4u) | (uint(h1.y) << 5u) | (uint(h1.z) << 6u) | (uint(h1.w) << 7u);
}

inline uint dvtBvh8ArgMinChild(uint mask, thread const float* cd2) {
    uint best = ctz(mask);
    float bestD2 = DVT_FLT_MAX;
    for (uint c = 0u; c < 8u; ++c) {
        bool take = (((mask >> c) & 1u) != 0u) && (cd2[c] < bestD2);
        bestD2 = take ? cd2[c] : bestD2;
        best = take ? c : best;
    }
    return best;
}

inline void dvtBvh8SetQueryBox(float3 p, float3 origin, float radius, thread half3& loH, thread half3& hiH) {
    float3 rel = p - origin;
    float3 pad = float3(radius) + max(max(abs(rel), float3(radius)) * 1.0e-6f, float3(1.0e-12f));
    loH = dvtRoundDownHalf3(fma(-abs(rel), float3(0x1p-22f), rel) - pad);
    hiH = dvtRoundUpHalf3(fma(abs(rel), float3(0x1p-22f), rel) + pad);
}

inline void dvtBvh8PopTrail(thread ulong& trail, thread uint& curLvl, thread uint& curIdx) {
    uint lsb = uint(ctz(trail));
    uint lvl = lsb >> 3u;
    uint bit = lsb & 7u;
    trail ^= (1ul << lsb);
    curIdx = ((curIdx >> (3u * (lvl - curLvl))) & ~7u) | bit;
    curLvl = lvl;
}

inline uint dvtBvh8WorstIdx(thread const float* d, thread float& worst) {
#if DVT_BVH_TOP_K == 4
    return fcd_bvh8_worst_idx_4(d, worst);
#else
    return fcd_bvh8_worst_idx_k(d, DVT_BVH_TOP_K, worst);
#endif
}

// Kernel 3 (BVH8): Directed VT Top-K traversal across all worlds simultaneously.
kernel void dvt_bvh8_query(
    constant DvtBvh8Params& p [[buffer(0)]],
    device const float* queryXyz [[buffer(1)]],
    device const uchar* activeQueries [[buffer(2)]],
    device const uint* queryOrder [[buffer(3)]],
    device const float4* allTargetPos4 [[buffer(4)]],
    device const uint4* faceVertsOrdered [[buffer(5)]],
    device const DvtBvh8Node* allFaceNodes [[buffer(6)]],
    device const float4* worldOrigins [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* vtPairQ [[buffer(9)]],
    device uint* vtPairF [[buffer(10)]],
    device const uint* queryGroupIds [[buffer(11)]],
    device const uint* faceGroupIds [[buffer(12)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint w = tgPos.y;
    if (w >= p.worldCount) return;

    const uint tid = tgPos.x * 128u + lid;
    const bool inRange = (tid < p.queryCount);

    const uint origQ = inRange ? queryOrder[tid] : 0u;
    const uint globalQ = w * p.queryCount + origQ;
    bool active = inRange;
    if (active && p.hasActiveMask != 0u && activeQueries[globalQ] == 0u) {
        active = false;
    }

    device const float* queryWorld = queryXyz + size_t(w) * size_t(p.queryCount) * 3ul;
    const float3 qPos = active ? dvtReadV3(queryWorld, origQ) : float3(0.0f);
    if (active && dvtNonFinite3(qPos)) {
        active = false;
    }
    const uint myGroup = (DVT_USE_GROUPS && active) ? queryGroupIds[origQ] : 0u;

    const float3 origin = worldOrigins[w].xyz;
    const float3 qRel = qPos - origin;

    uint topId[DVT_BVH_TOP_K];
    float topD2[DVT_BVH_TOP_K];
    uint topCnt = 0u;
    uint worstIdx = 0u;
    float r2 = p.faceU.queryRadiusSq;

    half3 loH = half3(0.0h), hiH = half3(0.0h);
    float r2T = 0.0f;
    if (active) {
        if (DVT_BOX_TEST) {
            dvtBvh8SetQueryBox(qPos, origin, p.faceU.queryRadius, loH, hiH);
        } else {
            r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
        }
    }

    device const DvtBvh8Node* faceNodes = allFaceNodes + size_t(w) * size_t(p.totalNodes);
    device const float4* targetPos4 = allTargetPos4 + size_t(w) * size_t(p.targetVertexCount);

    ulong trail = 0ul;
    uint curLvl = p.faceU.numLevels - 1u;
    uint curIdx = 0u;
    bool hasNode = active;
    float cd2[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    while (hasNode) {
        const uint nodeIdx = p.faceU.levelOffset[curLvl] + curIdx;
        uint mask = DVT_BOX_TEST
            ? dvtBvh8TestChildrenBox(faceNodes + nodeIdx, loH, hiH)
            : dvtBvh8TestChildrenF32(faceNodes + nodeIdx, qRel, r2T, cd2);

        if (curLvl != 0u) {
            const uint cBase = curIdx << 3u;
            const uint childCount = p.faceU.levelCount[curLvl - 1u];
            const uint validChildren = (cBase < childCount) ? min(8u, childCount - cBase) : 0u;
            mask &= (1u << validChildren) - 1u;
            if (mask != 0u) {
                const uint nextLvl = curLvl - 1u;
                uint firstC;
                if (DVT_BOX_TEST) {
                    firstC = ctz(mask);
                    mask &= (mask - 1u);
                } else {
                    firstC = dvtBvh8ArgMinChild(mask, cd2);
                    mask &= ~(1u << firstC);
                }
                if (mask != 0u) {
                    trail |= ulong(mask) << (nextLvl * 8u);
                }
                curLvl = nextLvl;
                curIdx = cBase + firstC;
            } else if (trail != 0ul) {
                dvtBvh8PopTrail(trail, curLvl, curIdx);
            } else {
                hasNode = false;
            }
        } else {
            const uint pBase = curIdx << 3u;
            const uint validSlots = (pBase < p.faceU.primCount) ? min(8u, p.faceU.primCount - pBase) : 0u;
            mask &= (1u << validSlots) - 1u;
            while (mask != 0u) {
                const uint c = ctz(mask);
                mask &= (mask - 1u);
                const uint4 fv = faceVertsOrdered[pBase + c];
                if (DVT_USE_GROUPS && faceGroupIds[fv.w] == myGroup) continue;
                const float3 pa = targetPos4[fv.x].xyz;
                const float3 pb = targetPos4[fv.y].xyz;
                const float3 pc = targetPos4[fv.z].xyz;
                const float d2 = fcd_tri_dist_sq_bounded(pa, pb, pc, qPos, r2);
                if (d2 < r2) {
                    if (topCnt < uint(DVT_BVH_TOP_K)) {
                        topId[topCnt] = fv.w;
                        topD2[topCnt] = d2;
                        ++topCnt;
                        if (topCnt == uint(DVT_BVH_TOP_K)) {
                            worstIdx = dvtBvh8WorstIdx(topD2, r2);
                            if (r2 == 0.0f) {
                                trail = 0ul;
                                break;
                            }
                            if (DVT_BOX_TEST) {
                                dvtBvh8SetQueryBox(qPos, origin, sqrt(r2), loH, hiH);
                            } else {
                                r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                            }
                        }
                    } else {
                        topId[worstIdx] = fv.w;
                        topD2[worstIdx] = d2;
                        worstIdx = dvtBvh8WorstIdx(topD2, r2);
                        if (r2 == 0.0f) {
                            trail = 0ul;
                            break;
                        }
                        if (DVT_BOX_TEST) {
                            dvtBvh8SetQueryBox(qPos, origin, sqrt(r2), loH, hiH);
                        } else {
                            r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                        }
                    }
                }
            }
            if (trail != 0ul) {
                dvtBvh8PopTrail(trail, curLvl, curIdx);
            } else {
                hasNode = false;
            }
        }
    }

    uint outBase = 0u;
    dvtReserveSimdSlots(lane, topCnt, &pairCounts[0], outBase);
    const uint faceBase = w * p.faceU.primCount;
    for (uint k = 0u; k < topCnt; ++k) {
        const uint slot = outBase + k;
        if (slot < p.faceU.maxPairs) {
            vtPairQ[slot] = globalQ;
            vtPairF[slot] = faceBase + topId[k];
        }
    }
}

// Kernel 3b (BVH8): Directed VT nearest-face (Top-1) traversal with zero global atomics.
kernel void dvt_bvh8_query_nearest(
    constant DvtBvh8Params& p [[buffer(0)]],
    device const float* queryXyz [[buffer(1)]],
    device const uchar* activeQueries [[buffer(2)]],
    device const uint* queryOrder [[buffer(3)]],
    device const float4* allTargetPos4 [[buffer(4)]],
    device const uint4* faceVertsOrdered [[buffer(5)]],
    device const DvtBvh8Node* allFaceNodes [[buffer(6)]],
    device const float4* worldOrigins [[buffer(7)]],
    device int* nearestFace [[buffer(8)]],
    device float* nearestDist2 [[buffer(9)]],
    device const uint* queryGroupIds [[buffer(10)]],
    device const uint* faceGroupIds [[buffer(11)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    const uint w = tgPos.y;
    if (w >= p.worldCount) return;

    const uint tid = tgPos.x * 128u + lid;
    const bool inRange = (tid < p.queryCount);
    if (!inRange) return;

    const uint origQ = queryOrder[tid];
    const uint globalQ = w * p.queryCount + origQ;
    bool active = true;
    if (p.hasActiveMask != 0u && activeQueries[globalQ] == 0u) {
        active = false;
    }

    device const float* queryWorld = queryXyz + size_t(w) * size_t(p.queryCount) * 3ul;
    const float3 qPos = active ? dvtReadV3(queryWorld, origQ) : float3(0.0f);
    if (active && dvtNonFinite3(qPos)) {
        active = false;
    }
    const uint myGroup = (DVT_USE_GROUPS && active) ? queryGroupIds[origQ] : 0u;

    const float3 origin = worldOrigins[w].xyz;
    const float3 qRel = qPos - origin;

    int bestF = -1;
    float r2 = p.faceU.queryRadiusSq;

    half3 loH = half3(0.0h), hiH = half3(0.0h);
    float r2T = 0.0f;
    if (active) {
        if (DVT_BOX_TEST) {
            dvtBvh8SetQueryBox(qPos, origin, p.faceU.queryRadius, loH, hiH);
        } else {
            r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
        }
    }

    device const DvtBvh8Node* faceNodes = allFaceNodes + size_t(w) * size_t(p.totalNodes);
    device const float4* targetPos4 = allTargetPos4 + size_t(w) * size_t(p.targetVertexCount);

    ulong trail = 0ul;
    uint curLvl = p.faceU.numLevels - 1u;
    uint curIdx = 0u;
    bool hasNode = active;
    float cd2[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    while (hasNode) {
        const uint nodeIdx = p.faceU.levelOffset[curLvl] + curIdx;
        uint mask = DVT_BOX_TEST
            ? dvtBvh8TestChildrenBox(faceNodes + nodeIdx, loH, hiH)
            : dvtBvh8TestChildrenF32(faceNodes + nodeIdx, qRel, r2T, cd2);

        if (curLvl != 0u) {
            const uint cBase = curIdx << 3u;
            const uint childCount = p.faceU.levelCount[curLvl - 1u];
            const uint validChildren = (cBase < childCount) ? min(8u, childCount - cBase) : 0u;
            mask &= (1u << validChildren) - 1u;
            if (mask != 0u) {
                const uint nextLvl = curLvl - 1u;
                uint firstC;
                if (DVT_BOX_TEST) {
                    firstC = ctz(mask);
                    mask &= (mask - 1u);
                } else {
                    firstC = dvtBvh8ArgMinChild(mask, cd2);
                    mask &= ~(1u << firstC);
                }
                if (mask != 0u) {
                    trail |= ulong(mask) << (nextLvl * 8u);
                }
                curLvl = nextLvl;
                curIdx = cBase + firstC;
            } else if (trail != 0ul) {
                dvtBvh8PopTrail(trail, curLvl, curIdx);
            } else {
                hasNode = false;
            }
        } else {
            const uint pBase = curIdx << 3u;
            const uint validSlots = (pBase < p.faceU.primCount) ? min(8u, p.faceU.primCount - pBase) : 0u;
            mask &= (1u << validSlots) - 1u;
            while (mask != 0u) {
                const uint c = ctz(mask);
                mask &= (mask - 1u);
                const uint4 fv = faceVertsOrdered[pBase + c];
                if (DVT_USE_GROUPS && faceGroupIds[fv.w] == myGroup) continue;
                const float3 pa = targetPos4[fv.x].xyz;
                const float3 pb = targetPos4[fv.y].xyz;
                const float3 pc = targetPos4[fv.z].xyz;
                const float d2 = fcd_tri_dist_sq_bounded(pa, pb, pc, qPos, r2);
                if (d2 < r2) {
                    bestF = int(fv.w);
                    r2 = d2;
                    if (r2 == 0.0f) {
                        trail = 0ul;
                        break;
                    }
                    if (DVT_BOX_TEST) {
                        dvtBvh8SetQueryBox(qPos, origin, sqrt(r2), loH, hiH);
                    } else {
                        r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                    }
                }
            }
            if (trail != 0ul) {
                dvtBvh8PopTrail(trail, curLvl, curIdx);
            } else {
                hasNode = false;
            }
        }
    }

    nearestFace[globalQ] = bestF;
    if (p.hasNearestDist2 != 0u) {
        nearestDist2[globalQ] = (bestF >= 0) ? r2 : p.faceU.queryRadiusSq;
    }
}

// ============================================================================
// PART 2: World-Batched Directed Meshlet-kNN (VT-Only, World-Local FP16, Per-World CFL)
// ============================================================================

struct DvtTriBox4 {
    half4 minX, minY, minZ;
    half4 maxX, maxY, maxZ;
};
static_assert(sizeof(DvtTriBox4) == 48, "DvtTriBox4 must be 48 bytes");

struct DvtBox32 {
    half minX[32], minY[32], minZ[32];
    half maxX[32], maxY[32], maxZ[32];
};
static_assert(sizeof(DvtBox32) == 384, "DvtBox32 must be 384 bytes");

struct DvtWorldState {
    atomic_uint doDisc[2];
    uint step;
    uint sinceDisc;
    uint lastRadiusSqBits;
    uint originXBits;
    uint originYBits;
    uint originZBits;
    uint historyVersion;
};
static_assert(sizeof(DvtWorldState) == 36, "DvtWorldState must be 36 bytes");

struct DvtMeshletParams {
    uint  targetVertexCount;
    uint  faceCount;
    uint  queryCount;
    uint  worldCount;
    uint  meshletCount;
    uint  numBlk;
    uint  numSuperBlk;
    uint  queryClusterCount;
    uint  maxVtPairs;
    uint  stride;
    uint  anchorRv;
    uint  clearCounters;
    uint  hasActiveMask;
    uint  hasNearestDist2;
    uint  curRadiusSqBits;
    uint  historyVersion;
    float queryRadiusSq;
    float discRadiusSq;
    float cflStepSq;
    float cflCumSq;
};
static_assert(sizeof(DvtMeshletParams) == 80, "DvtMeshletParams must be 80 bytes");

struct DvtTopK {
    uint  id[DVT_MS_SLOTS];
    float d2[DVT_MS_SLOTS];
    float worst;
    uint  worstIdx;
};

inline DvtTopK dvtTopInit(float r2) {
    DvtTopK t;
    t.worst = r2;
    t.worstIdx = 0u;
    #pragma unroll
    for (uint k = 0u; k < DVT_MS_SLOTS; ++k) {
        t.id[k] = DVT_INVALID_ID;
        t.d2[k] = r2;
    }
    return t;
}

inline bool dvtTopContains(thread const DvtTopK& t, uint slot) {
    #pragma unroll
    for (uint k = 0u; k < DVT_MS_SLOTS; ++k) {
        if (t.id[k] == slot) return true;
    }
    return false;
}

inline void dvtTopInsert(thread DvtTopK& t, uint slot, float d2) {
    if (d2 >= t.worst) return;
    t.id[t.worstIdx] = slot;
    t.d2[t.worstIdx] = d2;
    float w = t.d2[0];
    uint wi = 0u;
    #pragma unroll
    for (uint k = 1u; k < DVT_MS_SLOTS; ++k) {
        if (t.d2[k] > w) {
            w = t.d2[k];
            wi = k;
        }
    }
    t.worst = w;
    t.worstIdx = wi;
}

inline void dvtTopPromoteBest(thread DvtTopK& t) {
    uint bi = 0u;
    float bd = t.d2[0];
    #pragma unroll
    for (uint k = 1u; k < DVT_MS_SLOTS; ++k) {
        if (t.d2[k] < bd) {
            bd = t.d2[k];
            bi = k;
        }
    }
    if (bi != 0u) {
        uint tmpId = t.id[0]; t.id[0] = t.id[bi]; t.id[bi] = tmpId;
        float tmpD = t.d2[0]; t.d2[0] = t.d2[bi]; t.d2[bi] = tmpD;
    }
    float w = t.d2[0];
    uint wi = 0u;
    #pragma unroll
    for (uint k = 1u; k < DVT_MS_SLOTS; ++k) {
        if (t.d2[k] > w) {
            w = t.d2[k];
            wi = k;
        }
    }
    t.worst = w;
    t.worstIdx = wi;
}

inline uint dvtLane4(uint4 v, uint k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

inline half4 dvtShuffle4(half v, ushort base) {
    return half4(v, simd_shuffle(v, base + 1u), simd_shuffle(v, base + 2u), simd_shuffle(v, base + 3u));
}

inline void dvtStoreBox32(device DvtBox32* boxes, uint idx, float3 lo, float3 hi, float3 o) {
    const uint blk = idx >> 5u;
    const uint sl = idx & 31u;
    const bool empty = (lo.x > hi.x) || (lo.y > hi.y) || (lo.z > hi.z);
    const half3 loH = empty ? half3(DVT_HALF_MAX_H)  : dvtHalfDown3(lo, o);
    const half3 hiH = empty ? half3(-DVT_HALF_MAX_H) : dvtHalfUp3(hi, o);
    boxes[blk].minX[sl] = loH.x; boxes[blk].minY[sl] = loH.y; boxes[blk].minZ[sl] = loH.z;
    boxes[blk].maxX[sl] = hiH.x; boxes[blk].maxY[sl] = hiH.y; boxes[blk].maxZ[sl] = hiH.z;
}

inline half dvtHalfBoxDistSq(half3 bLo, half3 bHi, half3 qLo, half3 qHi) {
    half3 g = min(max(max(bLo - qHi, qLo - bHi), half3(0.0h)), half3(DVT_GAP_CLAMP_H));
    return fma(g.x, g.x, fma(g.y, g.y, g.z * g.z));
}

inline uint dvtTriBoxMask4(DvtTriBox4 tb, half3 qLo, half3 qHi, half thresh) {
    bool4 valid = tb.minX <= tb.maxX;
    half4 gx = min(max(max(tb.minX - qHi.x, qLo.x - tb.maxX), half4(0.0h)), half4(DVT_GAP_CLAMP_H));
    half4 gy = min(max(max(tb.minY - qHi.y, qLo.y - tb.maxY), half4(0.0h)), half4(DVT_GAP_CLAMP_H));
    half4 gz = min(max(max(tb.minZ - qHi.z, qLo.z - tb.maxZ), half4(0.0h)), half4(DVT_GAP_CLAMP_H));
    half4 d2 = fma(gx, gx, fma(gy, gy, gz * gz));
    bool4 hit = valid & (d2 <= thresh);
    return uint(hit.x) | (uint(hit.y) << 1u) | (uint(hit.z) << 2u) | (uint(hit.w) << 3u);
}

inline void dvtTestFaceSlot(
    uint slot,
    uint maxSlot,
    uint faceCount,
    float3 myP,
    device const uint4* meshletFaceReordVerts,
    device const float4* targetPos4,
    device const uint* faceGroupIds,
    uint myGroup,
    thread DvtTopK& top
) {
    if (slot >= maxSlot || dvtTopContains(top, slot)) return;
    const uint4 fv = meshletFaceReordVerts[slot];
    if (fv.w >= faceCount) return;
    if (DVT_USE_GROUPS && faceGroupIds[fv.w] == myGroup) return;
    const float3 pa = targetPos4[fv.x].xyz;
    const float3 pb = targetPos4[fv.y].xyz;
    const float3 pc = targetPos4[fv.z].xyz;
    if (dvtNonFinite3(pa) || dvtNonFinite3(pb) || dvtNonFinite3(pc)) return;
    const float d2 = fcd_tri_dist_sq_bounded_branchless(pa, pb, pc, myP, top.worst);
    if (d2 < top.worst) {
        dvtTopInsert(top, slot, d2);
    }
}

inline void dvtEmitTopK(
    uint lane,
    bool active,
    uint globalQ,
    uint faceBase,
    uint maxSlot,
    uint faceCount,
    uint maxVtPairs,
    float emitRadiusSq,
    thread const DvtTopK& top,
    device const uint4* meshletFaceReordVerts,
    device atomic_uint* pairCounts,
    device uint* vtPairQ,
    device uint* vtPairF
) {
    uint outF[DVT_MS_SLOTS];
    uint cnt = 0u;
    if (active) {
        #pragma unroll
        for (uint k = 0u; k < DVT_MS_SLOTS; ++k) {
            const uint sl = top.id[k];
            if (sl < maxSlot && top.d2[k] < emitRadiusSq) {
                const uint f = meshletFaceReordVerts[sl].w;
                if (f < faceCount) {
                    outF[cnt++] = faceBase + f;
                }
            }
        }
    }
    uint baseSlot = 0u;
    dvtReserveSimdSlots(lane, cnt, &pairCounts[0], baseSlot);
    for (uint k = 0u; k < cnt; ++k) {
        const uint slot = baseSlot + k;
        if (slot < maxVtPairs) {
            vtPairQ[slot] = globalQ;
            vtPairF[slot] = outF[k];
        }
    }
}

// Kernel 1 (Meshlet): Gather reordered target positions & evaluate per-world CFL flags.
kernel void dvt_ms_gather_cfl(
    constant DvtMeshletParams& u [[buffer(0)]],
    device const float* targetXyz [[buffer(1)]],
    device const float* queryXyz [[buffer(2)]],
    device const uchar* activeQueries [[buffer(3)]],
    device const uint* reordToOrigV [[buffer(4)]],
    device const uint* reordToOrigQ [[buffer(5)]],
    device float4* allTargetPos4 [[buffer(6)]],
    device const float4* allTargetPrevDisc4 [[buffer(7)]],
    device const float4* allQueryPrevDisc4 [[buffer(8)]],
    device DvtWorldState* worldStates [[buffer(9)]],
    device atomic_uint* pairCounts [[buffer(10)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint tgId = tgPos.x;
    const uint w = tgPos.y;
    if (w >= u.worldCount) return;

    if (u.clearCounters != 0u && w == 0u && tgId == 0u && lid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }

    device DvtWorldState* ws = worldStates + w;
    // Each encode carries its own version. Reset on the GPU in dispatch order,
    // even if the application changed filters before committing this buffer.
    const bool reset = ws->step == 0u || ws->historyVersion != u.historyVersion;
    const uint flagSlot = ws->step & 1u;

    device const float* targetWorld = targetXyz + size_t(w) * size_t(u.targetVertexCount) * 3ul;
    device const float* queryWorld = queryXyz + size_t(w) * size_t(u.queryCount) * 3ul;
    device float4* targetPos4 = allTargetPos4 + size_t(w) * size_t(u.targetVertexCount);
    device const float4* targetPrevDisc4 = allTargetPrevDisc4 + size_t(w) * size_t(u.targetVertexCount);
    device const float4* queryPrevDisc4 = allQueryPrevDisc4 + size_t(w) * size_t(u.queryCount);

    if (tgId == 0u && lid == 0u) {
        atomic_store_explicit(&ws->doDisc[flagSlot ^ 1u], 0u, memory_order_relaxed);
        const uint anchorOrigV = reordToOrigV[u.anchorRv];
        const float3 origin = dvtWorldOriginFromTarget(targetWorld, anchorOrigV);
        ws->originXBits = as_type<uint>(origin.x);
        ws->originYBits = as_type<uint>(origin.y);
        ws->originZBits = as_type<uint>(origin.z);

        const float prevR2 = as_type<float>(ws->lastRadiusSqBits);
        if (reset || (ws->sinceDisc + 1u) >= u.stride || u.queryRadiusSq > prevR2) {
            atomic_store_explicit(&ws->doDisc[flagSlot], 1u, memory_order_relaxed);
        }
    }

    const uint idx = tgId * 256u + lid;
    bool fast = false;

    if (idx < u.targetVertexCount) {
        const uint origV = reordToOrigV[idx];
        const float3 p = dvtReadV3(targetWorld, origV);
        if (!reset) {
            const float3 prevStep = targetPos4[idx].xyz;
            const float3 prevDisc = targetPrevDisc4[idx].xyz;
            const float3 dpStep = p - prevStep;
            const float3 dpCum  = p - prevDisc;
            if (dot(dpStep, dpStep) > u.cflStepSq ||
                dot(dpCum, dpCum)   > u.cflCumSq  ||
                dvtNonFinite3(p) || dvtNonFinite3(prevStep) || dvtNonFinite3(prevDisc)) {
                fast = true;
            }
        }
        targetPos4[idx] = float4(p, 0.0f);
    }

    if (!reset && idx < u.queryCount) {
        const uint origQ = reordToOrigQ[idx];
        const uint globalQ = w * u.queryCount + origQ;
        const bool isAct = (u.hasActiveMask == 0u) || (activeQueries[globalQ] != 0u);
        if (isAct) {
            const float4 prevDisc = queryPrevDisc4[idx];
            if (prevDisc.w <= 0.5f) {
                fast = true;
            } else {
                const float3 p = dvtReadV3(queryWorld, origQ);
                const float3 dpCum = p - prevDisc.xyz;
                if (dot(dpCum, dpCum) > u.cflCumSq ||
                    dvtNonFinite3(p) || dvtNonFinite3(prevDisc.xyz)) {
                    fast = true;
                }
            }
        }
    }

    if (simd_any(fast) && lane == 0u) {
        atomic_store_explicit(&ws->doDisc[flagSlot], 1u, memory_order_relaxed);
    }
}

// Kernel 2 (Meshlet): Build TriBox4 + MeshletBox32 + SuperBox32 per world (discovery worlds only).
kernel void dvt_ms_build_boxes(
    constant DvtMeshletParams& u [[buffer(0)]],
    device const uint* meshletReordVerts [[buffer(1)]],
    device const uint* meshletFaceCount [[buffer(2)]],
    device const uint* meshletFacesLocal [[buffer(3)]],
    device const float4* allTargetPos4 [[buffer(4)]],
    device float4* allTargetPrevDisc4 [[buffer(5)]],
    device DvtTriBox4* allTriBoxes [[buffer(6)]],
    device DvtBox32* allMeshletBoxes32 [[buffer(7)]],
    device DvtBox32* allSuperBoxes [[buffer(8)]],
    device const DvtWorldState* worldStates [[buffer(9)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint blk = tgPos.x;
    const uint w = tgPos.y;
    if (w >= u.worldCount) return;

    device const DvtWorldState& ws = worldStates[w];
    if (atomic_load_explicit(&ws.doDisc[ws.step & 1u], memory_order_relaxed) == 0u) return;

    device const float4* targetPos4 = allTargetPos4 + size_t(w) * size_t(u.targetVertexCount);
    device float4* targetPrevDisc4 = allTargetPrevDisc4 + size_t(w) * size_t(u.targetVertexCount);

    const uint totalThreads = u.numBlk * 256u;
    for (uint rv = blk * 256u + lid; rv < u.targetVertexCount; rv += totalThreads) {
        targetPrevDisc4[rv] = targetPos4[rv];
    }

    if (blk >= u.numBlk) return;

    const float3 origin = float3(
        as_type<float>(ws.originXBits),
        as_type<float>(ws.originYBits),
        as_type<float>(ws.originZBits)
    );

    device DvtTriBox4* triBoxes = allTriBoxes + size_t(w) * size_t(u.meshletCount) * 8ul;
    device DvtBox32* meshletBoxes32 = allMeshletBoxes32 + size_t(w) * size_t(u.numBlk);
    device DvtBox32* superBoxes = allSuperBoxes + size_t(w) * size_t(u.numSuperBlk);

    threadgroup float sVx[8][32], sVy[8][32], sVz[8][32];
    threadgroup packed_float3 sLo[8], sHi[8];
    float3 sgLo = float3(DVT_FLT_MAX);
    float3 sgHi = float3(-DVT_FLT_MAX);

    for (uint it = 0u; it < 4u; ++it) {
        const uint m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            const uint rv = meshletReordVerts[m * 32u + lane];
            const float3 p = (rv < u.targetVertexCount) ? targetPos4[rv].xyz : float3(0.0f);
            sVx[sgId][lane] = p.x; sVy[sgId][lane] = p.y; sVz[sgId][lane] = p.z;
            const bool pFinite = (rv < u.targetVertexCount) && !dvtNonFinite3(p);
            const bool anyFinite = simd_any(pFinite);
            const float3 lo = simd_min(pFinite ? p : float3(DVT_FLT_MAX));
            const float3 hi = simd_max(pFinite ? p : float3(-DVT_FLT_MAX));
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint fCnt = meshletFaceCount[m];
            half3 tLo = half3(DVT_HALF_MAX_H);
            half3 tHi = half3(-DVT_HALF_MAX_H);
            if (lane < fCnt) {
                const uint fp = meshletFacesLocal[m * 32u + lane];
                const uint ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                const float3 a = float3(sVx[sgId][ia], sVy[sgId][ia], sVz[sgId][ia]);
                const float3 b = float3(sVx[sgId][ib], sVy[sgId][ib], sVz[sgId][ib]);
                const float3 c = float3(sVx[sgId][ic], sVy[sgId][ic], sVz[sgId][ic]);
                if (!dvtNonFinite3(a) && !dvtNonFinite3(b) && !dvtNonFinite3(c)) {
                    tLo = dvtHalfDown3(min(a, min(b, c)), origin);
                    tHi = dvtHalfUp3(max(a, max(b, c)), origin);
                }
            }
            const ushort baseL = ushort(lane & ~3u);
            DvtTriBox4 tb = {
                dvtShuffle4(tLo.x, baseL), dvtShuffle4(tLo.y, baseL), dvtShuffle4(tLo.z, baseL),
                dvtShuffle4(tHi.x, baseL), dvtShuffle4(tHi.y, baseL), dvtShuffle4(tHi.z, baseL)
            };
            if ((lane & 3u) == 0u) triBoxes[m * 8u + (lane >> 2u)] = tb;
            if (lane == 0u) {
                dvtStoreBox32(meshletBoxes32, m, lo, hi, origin);
                if (anyFinite) {
                    sgLo = min(sgLo, lo);
                    sgHi = max(sgHi, hi);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (lane == 0u) { sLo[sgId] = sgLo; sHi[sgId] = sgHi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float3 outLo = float3(sLo[0]), outHi = float3(sHi[0]);
        for (uint i = 1u; i < 8u; ++i) {
            outLo = min(outLo, float3(sLo[i]));
            outHi = max(outHi, float3(sHi[i]));
        }
        dvtStoreBox32(superBoxes, blk, outLo, outHi, origin);
    }
}

inline void dvtFlushMeshletCandList(
    threadgroup const uint* sCand,
    uint head,
    uint tail,
    bool active,
    uint faceCount,
    float3 myP,
    half3 myLoH,
    half3 myHiH,
    device const DvtBox32* meshletBoxes32,
    device const DvtTriBox4* triBoxes,
    device const uint4* meshletFaceReordVerts,
    device const float4* targetPos4,
    device const uint* faceGroupIds,
    uint myGroup,
    thread DvtTopK& top,
    thread half& worstD2H
) {
    if (!active || top.worst <= 0.0f) return;

    const uint count = head + (DVT_MS_CAND_CAP - tail);
    for (uint first = 0u; first < count && top.worst > 0.0f; first += 32u) {
        uint candidates = 0u;
        const uint end = min(first + 32u, count);
        for (uint i = first; i < end; ++i) {
            const uint m = sCand[(i < head) ? i : (tail + (i - head))];
            const uint blk = m >> 5u;
            const uint sl = m & 31u;
            device const DvtBox32* mb = meshletBoxes32 + blk;
            const half3 bLo = half3(mb->minX[sl], mb->minY[sl], mb->minZ[sl]);
            const half3 bHi = half3(mb->maxX[sl], mb->maxY[sl], mb->maxZ[sl]);
            if ((bLo.x <= bHi.x) && (dvtHalfBoxDistSq(bLo, bHi, myLoH, myHiH) <= worstD2H)) {
                candidates |= (1u << (i - first));
            }
        }

        while (candidates != 0u && top.worst > 0.0f) {
            uint words[8] = {};
            uint bases[8] = {};
            uint pending = 0u;
            #pragma clang loop unroll(disable)
            for (uint b = 0u; b < 8u && candidates != 0u; ++b) {
                const uint i = first + ctz(candidates);
                candidates &= (candidates - 1u);
                const uint m = sCand[(i < head) ? i : (tail + (i - head))];
                const uint tbBase = m << 3u;
                const uint fBaseSlot = m << 5u;
                uint passMask = 0u;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    passMask |= (dvtTriBoxMask4(triBoxes[tbBase + g], myLoH, myHiH, worstD2H) << (g << 2u));
                }
                #pragma unroll
                for (uint k = 0u; k < DVT_MS_SLOTS; ++k) {
                    const uint id = top.id[k];
                    if ((id ^ fBaseSlot) < 32u) passMask &= ~(1u << (id & 31u));
                }
                words[b] = passMask;
                bases[b] = fBaseSlot;
                if (passMask != 0u) pending |= (1u << b);
            }

            while (pending != 0u && top.worst > 0.0f) {
                const uint b = ctz(pending);
                const uint word = words[b];
                const uint slot = bases[b] + ctz(word);
                words[b] = word & (word - 1u);
                if (words[b] == 0u) pending &= (pending - 1u);

                const uint4 fv = meshletFaceReordVerts[slot];
                if (fv.w >= faceCount) continue;
                if (DVT_USE_GROUPS && faceGroupIds[fv.w] == myGroup) continue;
                const float3 pa = targetPos4[fv.x].xyz;
                const float3 pb = targetPos4[fv.y].xyz;
                const float3 pc = targetPos4[fv.z].xyz;
                if (dvtNonFinite3(pa) || dvtNonFinite3(pb) || dvtNonFinite3(pc)) continue;
                const float d2 = fcd_tri_dist_sq_bounded_branchless(pa, pb, pc, myP, top.worst);
                if (d2 < top.worst) {
                    dvtTopInsert(top, slot, d2);
                }
            }
            worstD2H = dvtThreshHalfUp(top.worst * 1.005f + 1.0e-6f);
        }
    }
}

// Kernel 3 (Meshlet): World-local directed VT discovery (discovery worlds only).
kernel void dvt_ms_query_vt(
    constant DvtMeshletParams& u [[buffer(0)]],
    device const float4* allTargetPos4 [[buffer(1)]],
    device const float* queryXyz [[buffer(2)]],
    device const uchar* activeQueries [[buffer(3)]],
    device float4* allQueryPrevDisc4 [[buffer(4)]],
    device const uint2* clusterSpans [[buffer(5)]],
    device const uint* reordToOrigQ [[buffer(6)]],
    device const uint4* meshletFaceReordVerts [[buffer(7)]],
    device const uint4* faceAdj4 [[buffer(8)]],
    device const DvtTriBox4* allTriBoxes [[buffer(9)]],
    device const DvtBox32* allMeshletBoxes32 [[buffer(10)]],
    device const DvtBox32* allSuperBoxes [[buffer(11)]],
    device uint4* allVtTopK [[buffer(12)]],
    device const DvtWorldState* worldStates [[buffer(13)]],
    device atomic_uint* pairCounts [[buffer(14)]],
    device uint* vtPairQ [[buffer(15)]],
    device uint* vtPairF [[buffer(16)]],
    device int* nearestFace [[buffer(17)]],
    device float* nearestDist2 [[buffer(18)]],
    device const uint* queryGroupIds [[buffer(19)]],
    device const uint* faceGroupIds [[buffer(20)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint w = tgPos.y;
    if (w >= u.worldCount) return;

    device const DvtWorldState& ws = worldStates[w];
    if (atomic_load_explicit(&ws.doDisc[ws.step & 1u], memory_order_relaxed) == 0u) return;

    const uint qCluster = tgPos.x * DVT_MS_VT_SG_PER_TG + sgId;
    if (qCluster >= u.queryClusterCount) return;

    threadgroup uint sWork[DVT_MS_VT_SG_PER_TG][DVT_MS_CAND_CAP];

    device const float4* targetPos4 = allTargetPos4 + size_t(w) * size_t(u.targetVertexCount);
    device const float* queryWorld = queryXyz + size_t(w) * size_t(u.queryCount) * 3ul;
    device float4* queryPrevDisc4 = allQueryPrevDisc4 + size_t(w) * size_t(u.queryCount);
    device uint4* vtTopK = allVtTopK + size_t(w) * size_t(u.queryCount) * size_t(DVT_MS_STRIDE4);

    const uint2 span = clusterSpans[qCluster];
    const uint qStart = span.x;
    const uint qCnt = min(span.y, 32u);
    const bool slotActive = (lane < qCnt) && (qStart + lane < u.queryCount);
    const uint myRq = slotActive ? (qStart + lane) : min(qStart, u.queryCount - 1u);

    const uint origQ = slotActive ? reordToOrigQ[myRq] : 0u;
    const uint myGlobalQ = w * u.queryCount + origQ;
    const bool maskOn = slotActive && ((u.hasActiveMask == 0u) || (activeQueries[myGlobalQ] != 0u));
    const float3 myP = maskOn ? dvtReadV3(queryWorld, origQ) : float3(0.0f);
    if (slotActive) {
        queryPrevDisc4[myRq] = float4(myP, maskOn ? 1.0f : 0.0f);
    }
    const bool active = maskOn && !dvtNonFinite3(myP);
    const uint myGroup = (DVT_USE_GROUPS && active) ? queryGroupIds[origQ] : 0u;

    if (!simd_any(active)) {
        if (slotActive) {
            vtTopK[myRq * DVT_MS_STRIDE4] = uint4(DVT_INVALID_ID);
#if DVT_MS_TOP_K == 8
            vtTopK[myRq * 2u + 1u] = uint4(DVT_INVALID_ID);
#endif
            if (DVT_NEAREST_ONLY) {
                nearestFace[myGlobalQ] = -1;
                if (u.hasNearestDist2 != 0u) nearestDist2[myGlobalQ] = u.queryRadiusSq;
            }
        }
        return;
    }

    const float3 origin = float3(
        as_type<float>(ws.originXBits),
        as_type<float>(ws.originYBits),
        as_type<float>(ws.originZBits)
    );
    const float3 safeP = active ? myP : origin;
    const half3 myLoH = dvtHalfDown3(safeP, origin);
    const half3 myHiH = dvtHalfUp3(safeP, origin);

    const float3 qLo = simd_min(active ? myP : float3(DVT_FLT_MAX));
    const float3 qHi = simd_max(active ? myP : float3(-DVT_FLT_MAX));
    const half3 qLoH = dvtHalfDown3(qLo, origin);
    const half3 qHiH = dvtHalfUp3(qHi, origin);

    const uint maxSlot = u.meshletCount * 32u;
    DvtTopK top = dvtTopInit(u.discRadiusSq);

    // Warm-start from prior cached witnesses & SIMD neighbors before scanning boxes.
    uint prevX = DVT_INVALID_ID;
    if (active && ws.step != 0u && ws.historyVersion == u.historyVersion) {
        const uint4 prev0 = vtTopK[myRq * DVT_MS_STRIDE4];
        prevX = prev0.x;
        if (prevX < maxSlot) {
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                dvtTestFaceSlot(dvtLane4(prev0, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
            }
#if DVT_MS_TOP_K == 8
            const uint4 prev1 = vtTopK[myRq * 2u + 1u];
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                dvtTestFaceSlot(dvtLane4(prev1, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
            }
#endif
        }
    }
    const uint nbr1 = simd_shuffle_xor(prevX, ushort(1));
    const uint nbr4 = simd_shuffle_xor(prevX, ushort(4));
    if (active && top.worst > 0.25f * u.discRadiusSq) {
        dvtTestFaceSlot(nbr1, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
        dvtTestFaceSlot(nbr4, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
    }
    if (active) {
        dvtTopPromoteBest(top);
        const uint s0 = top.id[0];
        if (s0 < maxSlot) {
            const uint4 fa = faceAdj4[s0];
            #pragma unroll
            for (uint k = 0u; k < 3u; ++k) {
                dvtTestFaceSlot(dvtLane4(fa, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
            }
        }
    }

    device const DvtTriBox4* triBoxes = allTriBoxes + size_t(w) * size_t(u.meshletCount) * 8ul;
    device const DvtBox32* meshletBoxes32 = allMeshletBoxes32 + size_t(w) * size_t(u.numBlk);
    device const DvtBox32* superBoxes = allSuperBoxes + size_t(w) * size_t(u.numSuperBlk);

    half worstD2H = dvtThreshHalfUp(top.worst * 1.005f + 1.0e-6f);
    half sgMaxWorstH = dvtThreshHalfUp(simd_max(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
    const uint laneMaskLt = (1u << lane) - 1u;
    uint head = 0u;
    uint tail = DVT_MS_CAND_CAP;

    for (uint sb = 0u; sb < u.numSuperBlk; ++sb) {
        const uint s = (sb << 5u) + lane;
        bool sHit = false;
        if (s < u.numBlk) {
            device const DvtBox32* sbPtr = superBoxes + sb;
            const half3 sbLo = half3(sbPtr->minX[lane], sbPtr->minY[lane], sbPtr->minZ[lane]);
            const half3 sbHi = half3(sbPtr->maxX[lane], sbPtr->maxY[lane], sbPtr->maxZ[lane]);
            sHit = (sbLo.x <= sbHi.x) && (dvtHalfBoxDistSq(sbLo, sbHi, qLoH, qHiH) <= sgMaxWorstH);
        }
        uint sMask = uint(simd_vote::vote_t(simd_ballot(sHit)));
        while (sMask != 0u) {
            const uint blk = (sb << 5u) + ctz(sMask);
            sMask &= (sMask - 1u);
            const uint m = (blk << 5u) + lane;
            bool hitZero = false, hitFar = false;
            if (m < u.meshletCount) {
                device const DvtBox32* mb = meshletBoxes32 + blk;
                const half3 mbLo = half3(mb->minX[lane], mb->minY[lane], mb->minZ[lane]);
                const half3 mbHi = half3(mb->maxX[lane], mb->maxY[lane], mb->maxZ[lane]);
                if (mbLo.x <= mbHi.x) {
                    const half cd2 = dvtHalfBoxDistSq(mbLo, mbHi, qLoH, qHiH);
                    hitZero = (cd2 == 0.0h);
                    hitFar  = (cd2 > 0.0h) && (cd2 <= sgMaxWorstH);
                }
            }
            const uint zMask = uint(simd_vote::vote_t(simd_ballot(hitZero)));
            const uint fMask = uint(simd_vote::vote_t(simd_ballot(hitFar)));
            const uint nZ = popcount(zMask);
            const uint nF = popcount(fMask);
            if (nZ + nF > 0u) {
                if (head + nZ + (DVT_MS_CAND_CAP - tail) + nF > DVT_MS_CAND_CAP) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    dvtFlushMeshletCandList(
                        sWork[sgId], head, tail, active, u.faceCount, myP, myLoH, myHiH,
                        meshletBoxes32, triBoxes, meshletFaceReordVerts, targetPos4,
                        faceGroupIds, myGroup, top, worstD2H
                    );
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    head = 0u;
                    tail = DVT_MS_CAND_CAP;
                    sgMaxWorstH = dvtThreshHalfUp(simd_max(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
                }
                if (hitZero) {
                    const uint rank = popcount(zMask & laneMaskLt);
                    sWork[sgId][head + rank] = m;
                }
                head += nZ;
                if (hitFar) {
                    const uint rank = popcount(fMask & laneMaskLt);
                    sWork[sgId][tail - 1u - rank] = m;
                }
                tail -= nF;
            }
        }
    }

    if (head > 0u || tail < DVT_MS_CAND_CAP) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        dvtFlushMeshletCandList(
            sWork[sgId], head, tail, active, u.faceCount, myP, myLoH, myHiH,
            meshletBoxes32, triBoxes, meshletFaceReordVerts, targetPos4,
            faceGroupIds, myGroup, top, worstD2H
        );
    }

    if (active) {
        dvtTopPromoteBest(top);
    }
    if (slotActive) {
        if (active) {
            vtTopK[myRq * DVT_MS_STRIDE4] = uint4(top.id[0], top.id[1], top.id[2], top.id[3]);
#if DVT_MS_TOP_K == 8
            vtTopK[myRq * 2u + 1u] = uint4(top.id[4], top.id[5], top.id[6], top.id[7]);
#endif
        } else {
            vtTopK[myRq * DVT_MS_STRIDE4] = uint4(DVT_INVALID_ID);
#if DVT_MS_TOP_K == 8
            vtTopK[myRq * 2u + 1u] = uint4(DVT_INVALID_ID);
#endif
        }
    }

    if (DVT_NEAREST_ONLY) {
        if (slotActive) {
            int outF = -1;
            float outD2 = u.queryRadiusSq;
            if (active && top.id[0] < maxSlot && top.d2[0] < u.queryRadiusSq) {
                const uint f = meshletFaceReordVerts[top.id[0]].w;
                if (f < u.faceCount) {
                    outF = int(f);
                    outD2 = top.d2[0];
                }
            }
            nearestFace[myGlobalQ] = outF;
            if (u.hasNearestDist2 != 0u) nearestDist2[myGlobalQ] = outD2;
        }
    } else {
        const uint globalQ = active ? myGlobalQ : 0u;
        dvtEmitTopK(
            lane, active, globalQ, w * u.faceCount, maxSlot, u.faceCount, u.maxVtPairs,
            u.queryRadiusSq, top, meshletFaceReordVerts, pairCounts, vtPairQ, vtPairF
        );
    }
}

// Kernel 4 (Meshlet): Fast CFL temporal reuse + SIMD-neighbor + 1-ring face expansion (reuse worlds only).
kernel void dvt_ms_reuse_vt(
    constant DvtMeshletParams& u [[buffer(0)]],
    device const float4* allTargetPos4 [[buffer(1)]],
    device const float* queryXyz [[buffer(2)]],
    device const uchar* activeQueries [[buffer(3)]],
    device const uint* reordToOrigQ [[buffer(4)]],
    device const uint4* meshletFaceReordVerts [[buffer(5)]],
    device const uint4* faceAdj4 [[buffer(6)]],
    device uint4* allVtTopK [[buffer(7)]],
    device const DvtWorldState* worldStates [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* vtPairQ [[buffer(10)]],
    device uint* vtPairF [[buffer(11)]],
    device int* nearestFace [[buffer(12)]],
    device float* nearestDist2 [[buffer(13)]],
    device const uint* queryGroupIds [[buffer(14)]],
    device const uint* faceGroupIds [[buffer(15)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint w = tgPos.y;
    if (w >= u.worldCount) return;

    device const DvtWorldState& ws = worldStates[w];
    if (atomic_load_explicit(&ws.doDisc[ws.step & 1u], memory_order_relaxed) != 0u) return;

    const uint rq = tgPos.x * 64u + lid;
    const uint maxSlot = u.meshletCount * 32u;

    device const float4* targetPos4 = allTargetPos4 + size_t(w) * size_t(u.targetVertexCount);
    device const float* queryWorld = queryXyz + size_t(w) * size_t(u.queryCount) * 3ul;
    device uint4* vtTopK = allVtTopK + size_t(w) * size_t(u.queryCount) * size_t(DVT_MS_STRIDE4);

    const bool inRange = (rq < u.queryCount);
    const uint origQ = inRange ? reordToOrigQ[rq] : 0u;
    const uint myGlobalQ = w * u.queryCount + origQ;
    const bool maskOn = inRange && ((u.hasActiveMask == 0u) || (activeQueries[myGlobalQ] != 0u));

    const uint4 own0 = maskOn ? vtTopK[rq * DVT_MS_STRIDE4] : uint4(DVT_INVALID_ID);
    const uint own0Id = own0.x;
    const uint simdN1 = simd_shuffle_xor(own0Id, ushort(1));
    const uint simdN2 = simd_shuffle_xor(own0Id, ushort(2));
    const uint simdN4 = simd_shuffle_xor(own0Id, ushort(4));

    simdgroup_barrier(mem_flags::mem_none);

    DvtTopK top = dvtTopInit(u.discRadiusSq);
    bool doEmit = false;
    uint globalQ = 0u;

    if (maskOn) {
        const bool hasSeed = (own0Id < maxSlot) || (simdN1 < maxSlot) || (simdN2 < maxSlot) || (simdN4 < maxSlot);
        if (hasSeed) {
            const float3 myP = dvtReadV3(queryWorld, origQ);
            if (!dvtNonFinite3(myP)) {
                const uint myGroup = DVT_USE_GROUPS ? queryGroupIds[origQ] : 0u;
                if (own0Id < maxSlot) {
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        dvtTestFaceSlot(dvtLane4(own0, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
                    }
#if DVT_MS_TOP_K == 8
                    const uint4 own1 = vtTopK[rq * 2u + 1u];
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        dvtTestFaceSlot(dvtLane4(own1, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
                    }
#endif
                }
                if (top.worst > 0.0f) {
                    if (simdN1 < maxSlot) dvtTestFaceSlot(simdN1, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
                    if (simdN2 < maxSlot && simdN2 != simdN1) dvtTestFaceSlot(simdN2, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
                    if (simdN4 < maxSlot && simdN4 != simdN1 && simdN4 != simdN2) dvtTestFaceSlot(simdN4, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
                }
                dvtTopPromoteBest(top);

                uint seeds[4] = { top.id[0], top.id[1], top.id[2], top.id[3] };
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (top.worst <= 0.0f) break;
                    const uint s = seeds[j];
                    if (s >= maxSlot) continue;
                    const uint4 fa = faceAdj4[s];
                    const uint mLim = (j == 0u) ? 4u : 3u;
                    for (uint m = 0u; m < mLim; ++m) {
                        const uint nf = dvtLane4(fa, m);
                        if (nf >= maxSlot) break;
                        dvtTestFaceSlot(nf, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, faceGroupIds, myGroup, top);
                    }
                }
                dvtTopPromoteBest(top);

                vtTopK[rq * DVT_MS_STRIDE4] = uint4(top.id[0], top.id[1], top.id[2], top.id[3]);
#if DVT_MS_TOP_K == 8
                vtTopK[rq * 2u + 1u] = uint4(top.id[4], top.id[5], top.id[6], top.id[7]);
#endif
                globalQ = myGlobalQ;
                doEmit = true;
            }
        }
    }

    if (DVT_NEAREST_ONLY) {
        if (inRange) {
            int outF = -1;
            float outD2 = u.queryRadiusSq;
            if (doEmit && top.id[0] < maxSlot && top.d2[0] < u.queryRadiusSq) {
                const uint f = meshletFaceReordVerts[top.id[0]].w;
                if (f < u.faceCount) {
                    outF = int(f);
                    outD2 = top.d2[0];
                }
            }
            nearestFace[myGlobalQ] = outF;
            if (u.hasNearestDist2 != 0u) nearestDist2[myGlobalQ] = outD2;
        }
    } else {
        dvtEmitTopK(
            lane, doEmit, globalQ, w * u.faceCount, maxSlot, u.faceCount, u.maxVtPairs,
            u.queryRadiusSq, top, meshletFaceReordVerts, pairCounts, vtPairQ, vtPairF
        );
    }
}

// Kernel 5 (Meshlet): Advance per-world step/stride counters on GPU.
kernel void dvt_ms_advance_state(
    constant DvtMeshletParams& u [[buffer(0)]],
    device DvtWorldState* worldStates [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= u.worldCount) return;
    device DvtWorldState& ws = worldStates[gid];
    const uint didDisc = atomic_load_explicit(&ws.doDisc[ws.step & 1u], memory_order_relaxed);
    ws.step = ws.step + 1u;
    ws.historyVersion = u.historyVersion;
    ws.lastRadiusSqBits = u.curRadiusSqBits;
    if (didDisc != 0u) {
        ws.sinceDisc = 0u;
    } else {
        ws.sinceDisc = ws.sinceDisc + 1u;
    }
}
