#pragma once

#include "worlds.cuh"

namespace multi {
// The caller supplies the full mask before each step on the same stream.
// A bit left set requests repeated resets. Every world advances
// once, even when reset. Phase is never selected by the host at graph capture.
struct Schedule {
    StCudaParams common;
    U* ticks;
    const U* reset;

    __device__ __forceinline__ StCudaParams current() const {
        auto p = common;
        U t = ticks[blockIdx.y];
        p.detectCount = p.edgeProbePhase = t;
        p.doHash = (t & 1u) ? 0u : 2u; // Fixed stride 2, save positions on refresh.
        return p;
    }
};

// Mirror resetSt() for just the marked rows. One block owns a row. The next
// kernel is the global barrier, so no consumer can observe a partially reset row.
__global__ void resetRows(Schedule s, const State* table) {
    const U w = blockIdx.x;
    if (!s.reset[w])
        return;
    const auto& z = table[w];
    if (!threadIdx.x)
        s.ticks[w] = 0;
    if (threadIdx.x < 6)
        z.hash[threadIdx.x] = 0;
    if (threadIdx.x < 4)
        z.longState[threadIdx.x] = 0;
    for (U i = threadIdx.x; i < 2u * s.common.hashBuckets; i += blockDim.x)
        z.hashCount[i] = 0;
    for (U i = threadIdx.x; i < fcd::CAND_STRIDE * s.common.vertexCount; i += blockDim.x)
        z.vt[0][i] = z.vt[1][i] = z.vtRev[0][i] = z.vtRev[1][i] = ~0u;
    for (U i = threadIdx.x; i < fcd::CAND_STRIDE * s.common.edgeCount; i += blockDim.x)
        z.ee[0][i] = z.ee[1][i] = z.eeRev[0][i] = z.eeRev[1][i] = ~0u;
}

__global__ void localMotion(Schedule s, const State* states) {
    auto u = s.current();
    if (!u.doHash)
        motionBody(u, states);
}
__global__ void localPack(Schedule s, Topology top, const State* states) {
    packBody(s.current(), top, states);
}
template <int A>
__global__ void __launch_bounds__(128) localVT(Schedule s, Topology top, const State* states) {
    auto u = s.current();
    // Both arms are block-uniform. Use the same specializations as direct,
    // including the motion-gated path even if CFL elected to rebuild.
    if (u.doHash)
        vtBody<A, true>(u, top, states);
    else
        vtBody<A, false>(u, top, states);
}
template <int A>
__global__ void __launch_bounds__(128) localTail(Schedule s, Topology top, const State* states) {
    tailBody<A>(s.current(), top, states);
}
template <int A>
__global__ void __launch_bounds__(128, 7) localEE(Schedule s, Topology top, const State* states) {
    auto u = s.current();
    if (u.doHash)
        eeBody<A, true>(u, top, states);
    else
        eeBody<A, false>(u, top, states);
}
__global__ void advance(U* ticks, U worlds) {
    U w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < worlds)
        ++ticks[w];
}

struct Independent {
    Native layout;
    Buffer<U> ticks, mask;
    Schedule s{};
    explicit Independent(Batch& b) : layout(b), ticks(b.worlds), mask(b.worlds) {
        layout.begin(0);
        U t{}, ping{};
        int32_t cfl{};
        auto& l = layout;
        fcd_core_prepare_st_step(&t, 2, l.v, l.f, l.e, l.buckets, radius, l.avg, l.maxV, l.maxE,
                                 &s.common, &ping, &cfl);
        require(s.common.doHash == 2 && !ping && !cfl, "unexpected first step");
        s.ticks = ticks.p;
        s.reset = mask.p;
        check(cudaMemsetAsync(ticks.p, 0, b.worlds * sizeof(U), b.root()));
        check(cudaMemsetAsync(mask.p, 0, b.worlds * sizeof(U), b.root()));
        check(cudaStreamSynchronize(b.root()));
    }
    template <int A> void submit() const {
        const auto& l = layout;
        auto stream = l.b.root();
        auto z = l.states.p;
        U n = l.b.worlds;
        U work = std::max(std::max(l.f, l.e), (l.buckets + 3) / 4);
        resetRows<<<n, 256, 0, stream>>>(s, z);
        localMotion<<<dim3((l.v + 255) / 256, n), 256, 0, stream>>>(s, z);
        localPack<<<dim3((work + 255) / 256, n), 256, 0, stream>>>(s, l.top, z);
        localVT<A><<<dim3((l.v + 31) / 32, n), 128, 0, stream>>>(s, l.top, z);
        localTail<A><<<dim3(std::min(8u, (l.e + 3) / 4), n), 128, 0, stream>>>(s, l.top, z);
        localEE<A><<<dim3((l.e + 31) / 32, n), 128, 0, stream>>>(s, l.top, z);
        // No block can advance a world while other EE blocks still consume its old phase.
        advance<<<(n + 255) / 256, 256, 0, stream>>>(s.ticks, n);
    }
    void step() const {
        require(layout.b.externalSteps, "reset using the device mask");
        if (layout.compact)
            submit<st::kAdjCompact>();
        else
            submit<st::kAdjRow>();
        check(cudaGetLastError());
    }
    void capture(Graph& graph) const {
        auto stream = layout.b.root();
        require(!graph.graph && !graph.exec, "capture once");
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        step();
        check(cudaStreamEndCapture(stream, &graph.graph));
        graph.instantiate();
        check(cudaGraphUpload(graph.exec, stream));
        check(cudaStreamSynchronize(stream));
    }
};
} // namespace multi
