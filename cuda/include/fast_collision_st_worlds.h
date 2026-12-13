#ifndef FAST_COLLISION_ST_WORLDS_H
#define FAST_COLLISION_ST_WORLDS_H

#include "fast_collision_cuda.h"

// Experimental CUDA extension. Build with FCD_ST_WORLDS=1 bash scripts/build_cuda.sh.
// Single device, homogeneous ST-kNN, K=4, hash stride 2, fixed query radius,
// fast budget off, no remapping or extended rings. Local vertex/face/edge IDs.
#ifdef __cplusplus
extern "C" {
#endif

typedef struct FcdStWorlds FcdStWorlds;
typedef struct FcdStWorldIO {
    const float* positions;  // device float[3 * vertex_count]
    uint32_t *vt_v, *vt_f;   // each device uint32_t[max_vt]
    uint32_t *ee_a, *ee_b;   // each device uint32_t[max_ee]
    uint32_t* counters;      // device uint32_t[2], VT then EE
    uint32_t max_vt, max_ee; // allocated capacities in pairs, checked at creation
} FcdStWorldIO;

// Cold setup outside capture. Counts outside [1, 65535] return NULL before
// reading any descriptor. For valid counts, io must point to a host array
// containing at least world_count descriptors.
// Use the full capacities from fcd_get_pair_capacity(prototype,...). All device
// ranges must be disjoint, on the current device, and live through the final
// replay. The batch owns fresh clones and copies the descriptors. The prototype
// and descriptor array can be released after creation. Returns NULL on failure.
FcdStWorlds* fcd_cuda_create_st_worlds(const FcdDetector* prototype, uint32_t world_count,
                                       const FcdStWorldIO* io);

// Enqueue one step per world on stream. Capturable. Supply a device uint32_t
// per world. Nonzero resets that world before detection, including on consecutive
// steps. The kernel never clears the mask. All worlds start cold. Update mask
// contents and positions in stream order. Capture fixes all pointer addresses.
// The step zeroes both counters in-stream and returns uncapped totals. If
// count exceeds prototype capacity the output is truncated. Read only the
// smaller of count and prototype capacity. The mask must not alias any IO.
// Serialize use of a batch and keep its device current. Returns 1 on enqueue,
// negative on error. Check for async failures before using the outputs.
int32_t fcd_cuda_encode_st_worlds(FcdStWorlds* worlds, const uint32_t* d_reset, cudaStream_t stream);

// Complete all uses and release any referencing graphs before destruction.
void fcd_cuda_destroy_st_worlds(FcdStWorlds* worlds);

#ifdef __cplusplus
}
#endif
#endif
