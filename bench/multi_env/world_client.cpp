// Detection goes through the shared library's public CUDA API. The test
// uses the repository's CPU mesh and oracle for inputs and validation.
#include "fast_collision_st_worlds.h"
#include "audit_frame.hpp"

namespace {
void client(U n) {
    constexpr U side = 16;
    auto [rest, faces] = makeTwoLayerCloth(side, .6f * (side - 1) / 63);
    fcd::CollisionMesh mesh(rest.data(), rest.size() / 3, faces.data(), faces.size() / 3);
    FcdConfig config{};
    fcd_default_config(FCD_BACKEND_ST_KNN, radius, &config);
    config.hash_stride = 2;
    Detector prototype(fcd_create(rest.data(), mesh.vertexCount, faces.data(), mesh.faceCount, &config),
                       fcd_destroy);
    require(bool(prototype), "prototype");
    U vt = 0, ee = 0;
    fcd_get_pair_capacity(prototype.get(), &vt, &ee);
    Stream stream;
    Buffer<U> mask(n);
    std::vector<std::unique_ptr<IO>> ios;
    std::vector<FcdStWorldIO> rows;
    for (U i = 0; i < n; ++i) {
        ios.push_back(std::make_unique<IO>(mesh, vt, ee));
        auto& r = *ios.back();
        rows.push_back({r.pos.p, r.v.p, r.f.p, r.a.p, r.b.p, r.counts.p, vt, ee});
    }
    auto create = [&]() { return fcd_cuda_create_st_worlds(prototype.get(), n, rows.data()); };
    fcd_set_fast_budget(prototype.get(), 1);
    require(!create(), "accepted fast budget");
    fcd_set_fast_budget(prototype.get(), 0);
    // Invalid counts must be rejected before reading the descriptor array.
    require(!fcd_cuda_create_st_worlds(prototype.get(), 0, rows.data()), "accepted empty batch");
    require(!fcd_cuda_create_st_worlds(prototype.get(), 65536, rows.data()), "accepted excess worlds");
    auto saved = rows.back();
    --rows.back().max_vt;
    require(!create(), "accepted undersized output");
    rows.back() = saved;
    rows.back().counters = rows.front().ee_b + 1;
    require(!create(), "accepted overlapping ranges");
    rows.back() = saved;
    std::unique_ptr<FcdStWorlds, decltype(&fcd_cuda_destroy_st_worlds)> batch(create(),
                                                                              fcd_cuda_destroy_st_worlds);
    require(bool(batch), "create");
    rows.clear();
    prototype.reset();
    auto encode = [&](const U* p) { return fcd_cuda_encode_st_worlds(batch.get(), p, stream.s); };
    require(encode(nullptr) < 0, "accepted missing reset mask");

    Graph graph;
    check(cudaStreamBeginCapture(stream.s, cudaStreamCaptureModeThreadLocal));
    require(encode(mask.p) == 1, "encode");
    check(cudaStreamEndCapture(stream.s, &graph.graph));
    graph.instantiate();
    // Two distinct inputs. Critical slots must survive even when a reset
    // changes the order across a warp or the last tile has a single world.
    Frames positions = {frame(mesh, side, 0, 0), frame(mesh, side, 1, 0)};
    ExactOracleResult wanted[2] = {oracle::evaluate(mesh, positions[0], radius, 4),
                                   oracle::evaluate(mesh, positions[1], radius, 4)};
    std::vector<U> flags(n);
    for (U t = 0; t < 6; ++t) {
        for (U w = 0; w < n; ++w) {
            flags[w] = t == 5 || (t == 1 && (w & 1)) || (t >= 2 && (w % 7 == 0 || w == n - 1));
            auto& p = positions[(w + (t == 5)) % 2];
            check(cudaMemcpyAsync(ios[w]->pos.p, p.data(), p.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream.s));
            check(cudaMemsetAsync(ios[w]->counts.p, 0xff, 2 * sizeof(U), stream.s));
        }
        check(cudaMemcpyAsync(mask.p, flags.data(), n * sizeof(U), cudaMemcpyHostToDevice, stream.s));
        if (t == 3)
            require(encode(mask.p) == 1, "eager");
        else
            check(cudaGraphLaunch(graph.exec, stream.s));
        check(cudaStreamSynchronize(stream.s));
        for (U w = 0; w < n; ++w) {
            auto p = ios[w]->read(mesh);
            auto& o = wanted[(w + (t == 5)) % 2];
            auto v = match(o.vtCritGroups, p.vt), e = match(o.eeCritGroups, p.ee);
            require(!p.dupVT && !p.dupEE && v.hit == v.slots && e.hit == e.slots &&
                        p.vt.empty() == o.vtTopK.empty() && p.ee.empty() == o.eeTopK.empty(),
                    "public output mismatch");
        }
    }
    std::printf("client passed %u worlds, 6 steps\n", n);
}
} // namespace
int main() try {
    for (U n : {1u, 4u, 33u, 1025u})
        client(n);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "client failed: %s\n", e.what());
    return 1;
}
