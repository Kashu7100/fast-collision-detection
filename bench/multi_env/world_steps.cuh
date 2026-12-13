#pragma once

#define FCD_ENABLE_ST_WORLDS
#include "worlds.cuh"

namespace multi {
// Use the public API for both enqueue and replay. The audit additionally
// inspects private state after synchronization.
struct Independent {
    Batch& b;
    Buffer<U> mask;
    std::unique_ptr<FcdStWorlds, decltype(&fcd_cuda_destroy_st_worlds)> handle{
        nullptr, fcd_cuda_destroy_st_worlds};
    explicit Independent(Batch& batch) : b(batch), mask(b.worlds) {
        std::vector<FcdStWorldIO> rows;
        for (const auto& io : b.io)
            rows.push_back({io->pos.p, io->v.p, io->f.p, io->a.p, io->b.p, io->counts.p, io->vt, io->ee});
        require(!b.externalSteps, "batch already in use");
        handle.reset(fcd_cuda_create_st_worlds(b.detectors.front().get(), b.worlds, rows.data()));
        require(bool(handle), "world creation");
        b.externalSteps = true;
        b.detectors.clear(); // prototype lifetime ends before the first step
        check(cudaMemsetAsync(mask.p, 0, b.worlds * sizeof(U), b.root()));
        check(cudaStreamSynchronize(b.root()));
    }
    void step() const {
        require(fcd_cuda_encode_st_worlds(handle.get(), mask.p, b.root()) == 1, "world step");
    }
    void capture(Graph& graph) const {
        auto stream = b.root();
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
