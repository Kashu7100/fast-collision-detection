// Controlled ablation. Disabling only orderRows leaves the two expensive
// kernels, their index reads, buffers and replay schedule identical.
#include "world_steps.cuh"
#include <random>
#include <numeric>

namespace {
using U = uint32_t;
cudaGraphNode_t partition(cudaGraph_t graph) {
    size_t n = 0;
    check(cudaGraphGetNodes(graph, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    check(cudaGraphGetNodes(graph, nodes.data(), &n));
    for (auto node : nodes) {
        cudaKernelNodeParams params{};
        check(cudaGraphKernelNodeGetParams(node, &params));
        if (params.func == reinterpret_cast<void*>(multi::orderRows))
            return node;
    }
    throw std::runtime_error("missing partition");
}

void sweep(bool fold, U n) {
    const U side = fold ? 44 : 32;
    const float width = .6f * (side - 1) / 63;
    auto [rest, faces] = fold ? makeSingleLayerCloth(side, width) : makeTwoLayerCloth(side, width);
    fcd::CollisionMesh mesh(rest.data(), rest.size() / 3, faces.data(), faces.size() / 3);
    Frames frames;
    for (U i = 0; i < warm + steps + 7; ++i)
        frames.push_back(fold ? singleLayerFoldFrame(mesh.restPositions, side, i, 1.f / 300.f)
                              : twoLayerShearFrame(mesh.restPositions, side, i, 1.f / 300.f));
    Batch b(mesh, n, 1, true, false);
    multi::Independent x(b);
    auto stream = b.root();
    Graph g;
    x.capture(g);
    auto node = partition(g.graph);
    std::vector<U> id(n), perm(n), age(n), actual(n), flags(n);
    std::iota(id.begin(), id.end(), 0u);
    std::vector<U> sampled;
    for (int rep = 0; rep <= 4; ++rep) {
        for (int pattern : {0, 16, -16, 4, -4}) {
            for (int j = 0; j < 2; ++j) {
                int grouped = j ^ (rep & 1);
                check(cudaGraphNodeSetEnabled(g.exec, node, grouped));
                check(cudaMemcpyAsync(x.handle->order, id.data(), n * sizeof(U), cudaMemcpyHostToDevice,
                                      stream));
                // Regenerate identical randomized schedules in both arms of each pair.
                std::mt19937 rng(151u + rep);
                for (U t = 0; t < warm + steps; ++t) {
                    for (U w = 0; w < n; ++w)
                        flags[w] = t == 0 || (pattern > 0 && (t + w) % pattern == 0);
                    if (t && pattern < 0) {
                        perm = id;
                        for (U i = 0; i < n / U(-pattern); ++i) {
                            std::swap(perm[i], perm[i + rng() % (n - i)]);
                            flags[perm[i]] = 1;
                        }
                    }
                    U even = 0;
                    for (U w = 0; w < n; ++w) {
                        age[w] = flags[w] ? 1 : age[w] + 1;
                        even += age[w] & 1u;
                    }
                    b.upload(frames, t);
                    check(cudaMemcpyAsync(x.mask.p, flags.data(), n * sizeof(U), cudaMemcpyHostToDevice,
                                          stream));
                    check(cudaStreamSynchronize(stream));
                    auto start = Clock::now();
                    check(cudaGraphLaunch(g.exec, stream));
                    check(cudaStreamSynchronize(stream));
                    double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                    if (rep && t >= warm)
                        std::printf("%s,%u,%d,%d,%d,%u,%u,%.3f\n", fold ? "fold" : "shear", n, pattern,
                                    grouped, rep, t, even, us);
                }
                check(cudaMemcpy(actual.data(), x.handle->schedule.ticks, n * sizeof(U),
                                 cudaMemcpyDeviceToHost));
                require(age == actual, "schedule drift");
                check(cudaMemcpy(actual.data(), x.handle->order, n * sizeof(U), cudaMemcpyDeviceToHost));
                perm = id;
                if (grouped)
                    std::stable_partition(perm.begin(), perm.end(), [&](U w) { return age[w] & 1u; });
                require(perm == actual, "ordering drift");
                std::vector<U> scores;
                for (U w : {0u, n / 2 + 1, n - 1}) {
                    auto p = b.io[w]->read(mesh);
                    require(!p.dupVT && !p.dupEE, "duplicate pairs");
                    auto o = oracle::evaluate(mesh, frames[warm + steps - 1 + w % 8], radius, 4);
                    auto v = match(o.vtCritGroups, p.vt), e = match(o.eeCritGroups, p.ee);
                    scores.push_back(U(v.slots - v.hit));
                    scores.push_back(U(e.slots - e.hit));
                }
                if (!j)
                    sampled = scores;
                else
                    require(sampled == scores, "critical sample regression");
            }
        }
    }
}
} // namespace
int main(int argc, char** argv) try {
    U n = argc == 2 ? std::stoi(argv[1]) : 1024;
    require(n == 64 || n == 1024, "64 or 1024 worlds");
    std::puts("scene,worlds,pattern,grouped,rep,step,even,wall_us");
    for (bool fold : {false, true})
        sweep(fold, n);
    return std::ferror(stdout) ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "sweep: %s\n", e.what());
    return 1;
}
