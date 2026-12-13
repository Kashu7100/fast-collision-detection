// Standalone lockstep ST-kNN comparison. Build with worlds.sh.
#include "worlds.cuh"
#include <array>
#include <map>
#include <random>

namespace {
using U = uint32_t;
// 11 distinct world states. Force alternating CFL decisions, empty outputs,
// long edges, different phase offsets, tile remainder and a permuted reset.
std::vector<float> frame(const fcd::CollisionMesh& m, unsigned side, U k, U t) {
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
// Capture once at step zero. Reuse this window after a reset with a
// different permutation, never loop it after the 24th step.
void audit(U side, U len) {
    const U n = 11;
    require(side >= 16 && side <= 64 && len > 1 && len < 4096, "args");
    auto [rest, faces] = makeTwoLayerCloth(side, .6f * (side - 1) / 63);
    fcd::CollisionMesh mesh(rest.data(), rest.size() / 3, faces.data(), faces.size() / 3);
    Batch a(mesh, n, 8, true, false), b(mesh, n, 8, true, false), graph(mesh, n, 8, true, false);
    graph.build();
    multi::Native native(b);
    std::printf(
        "rot,step,world,k,refresh,mode,vt,ee,vt_miss,ee_miss,cvt_miss,cee_miss,cvt_slots,cee_slots\n");
    for (U rot : {0u, 3u}) {
        a.reset();
        b.reset();
        graph.reset();
        native.begin(0);
        for (U t = 0; t < len; ++t) {
            std::vector<Batch*> paths = {&a, &b};
            if (t < steps)
                paths.push_back(&graph);
            Frames frames;
            for (U w = 0; w < n; ++w) {
                U k = (w + rot) % n;
                frames.push_back(frame(mesh, side, k, t));
                for (Batch* q : paths)
                    check(cudaMemcpy(q->io[w]->pos.p, frames.back().data(),
                                     frames.back().size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            a.encode();
            native.step(rot ? 8 : 0, rot ? 8 : 256);
            if (t < steps)
                graph.submit(t, 1);
            check(cudaDeviceSynchronize());
            for (U w = 0; w < n; ++w) {
                U k = (w + rot) % n;
                bool refresh = t % 2 == 0 || k >= 5;
                std::array<U, 6> orig{}, test{};
                check(cudaMemcpy(orig.data(), a.detectors[w]->engine->d_stDoHashFlag, sizeof(orig),
                                 cudaMemcpyDeviceToHost));
                check(cudaMemcpy(test.data(), b.detectors[w]->engine->d_stDoHashFlag, sizeof(test),
                                 cudaMemcpyDeviceToHost));
                require(orig == test && orig[2] == (refresh ? t : t - 1) && orig[3] != 0 &&
                            orig[4] == orig[5],
                        "unexpected hash schedule or crossed world state");
                if (t < steps) {
                    std::array<U, 6> replay{};
                    check(cudaMemcpy(replay.data(), graph.detectors[w]->engine->d_stDoHashFlag,
                                     sizeof(replay), cudaMemcpyDeviceToHost));
                    require(orig == replay, "ordered graph diverged from direct state");
                }
                if (t >= steps && t % 17 && t + 1 < len)
                    continue;
                auto o = oracle::evaluate(mesh, frames[w], radius, 4);
                for (Batch* q : paths) {
                    auto p = q->io[w]->read(mesh);
                    require(!p.dupVT && !p.dupEE, "duplicate pairs");
                    if (k == 0)
                        require(p.vt.empty() && p.ee.empty(), "unexpected contacts on separated world");
                    auto cv = match(o.vtCritGroups, p.vt), ce = match(o.eeCritGroups, p.ee);
                    auto v = match(o.vtTopKGroups, p.vt), e = match(o.eeTopKGroups, p.ee);
                    require((v.slots == 0) == p.vt.empty() && (e.slots == 0) == p.ee.empty(),
                            "oracle emptiness mismatch");
                    std::printf("%u,%u,%u,%u,%u,%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n", rot, t, w, k,
                                unsigned(refresh),
                                q == &a   ? "direct"
                                : q == &b ? "native"
                                          : "graph",
                                p.vt.size(), p.ee.size(), size_t(v.slots - v.hit), size_t(e.slots - e.hit),
                                size_t(cv.slots - cv.hit), size_t(ce.slots - ce.hit), size_t(cv.slots),
                                size_t(ce.slots));
                }
            }
        }
    }
}
double micros(Clock::time_point a) {
    return std::chrono::duration<double, std::micro>(Clock::now() - a).count();
}
size_t mem() {
    size_t a, b;
    check(cudaMemGetInfo(&a, &b));
    return b - a;
}

struct Mode {
    const char* name;
    int submission;
    unsigned longBlocks;
};
void bench(int side, unsigned n, unsigned repeats) {
    auto [rest, faces] = makeTwoLayerCloth(side, 0.6f * (side - 1) / 63);
    fcd::CollisionMesh mesh(rest.data(), rest.size() / 3, faces.data(), faces.size() / 3);
    Frames frames;
    for (unsigned t = 0; t < warm + steps + 7; ++t)
        frames.push_back(twoLayerShearFrame(mesh.restPositions, side, t, 1.f / 300.f));
    check(cudaFree(nullptr));
    const auto base = mem();
    Batch b(mesh, n, 8, true, true);
    Event start(cudaEventDefault), stop(cudaEventDefault);

    const auto init = mem();
    auto then = Clock::now();
    multi::Native native(b);
    const auto bind = micros(then);
    const auto bound = mem();
    b.prewarm(frames);
    then = Clock::now();
    b.build();
    const double setup = micros(then);
    const auto ready = mem();
    std::printf("M,%zu,%zu,%zu,%zu,%.3f,%.3f,%d,%zu\n", base, init, bound, ready, bind, setup,
                native.compact, sizeof(multi::State) * n);
    // Modes 0 through 3 are exactly the existing #213 controls.
    std::vector<Mode> cases = {{"direct", 0, 0},  {"graph", 1, 0},    {"record", 2, 0},
                               {"bounded", 3, 0}, {"native", 4, 256}, {"tail", 4, 8}};
    std::map<unsigned, ExactOracleResult> oracleCache;
    std::mt19937 random(151);
    for (unsigned r = 0; r <= repeats + 1; ++r) {
        const bool validate = r == repeats + 1;
        if (r % 2)
            std::shuffle(cases.begin(), cases.end(), random);
        else if (r)
            std::reverse(cases.begin(), cases.end());
        for (auto m : cases) {
            const unsigned phase = validate ? 3 : 0;
            const auto cycle = Clock::now();
            b.reset();
            b.prewarm(frames, phase);
            if (m.submission == 4)
                native.begin(warm);
            const double warmup = micros(cycle);
            struct Stats {
                double upload, host, gpu, wall, sync;
            };
            Stats times[steps];
            for (unsigned i = 0; i < steps; ++i) {
                const auto upload = Clock::now();
                b.upload(frames, warm + i, phase);
                const double transfer = micros(upload);
                const auto w = Clock::now();
                check(cudaEventRecord(start.e, b.root()));
                const auto h = Clock::now();
                if (m.submission == 4)
                    native.step(0, m.longBlocks);
                else
                    b.submit(i, m.submission);
                const double host = micros(h);
                check(cudaEventRecord(stop.e, b.root()));
                const auto wait = Clock::now();
                check(cudaEventSynchronize(stop.e));
                const double sync = micros(wait);
                const double wall = micros(w);
                float duration;
                check(cudaEventElapsedTime(&duration, start.e, stop.e));
                times[i] = {transfer, host, 1000. * duration, wall, sync};
                if (validate && (i == 0 || i == 11 || i == 18 || i == 23)) {
                    for (unsigned j : {0u, n / 2 + 1, n - 1}) {
                        auto p = b.io[j]->read(mesh);
                        require(!p.vt.empty() && !p.ee.empty() && !p.dupVT && !p.dupEE, "invalid");
                        const unsigned t = warm + i + Batch::phase(frames, j, phase);
                        if (!oracleCache.count(t))
                            oracleCache.emplace(t, oracle::evaluate(mesh, frames[t], radius, 4));
                        auto& o = oracleCache.at(t);
                        auto cv = match(o.vtCritGroups, p.vt), ce = match(o.eeCritGroups, p.ee);
                        auto v = match(o.vtTopKGroups, p.vt), e = match(o.eeTopKGroups, p.ee);
                        std::printf("Q,%s,%u,%u,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n", m.name, j,
                                    warm + i, p.vt.size(), p.ee.size(), v.hit, v.slots, e.hit, e.slots,
                                    cv.hit, cv.slots, ce.hit, ce.slots);
                    }
                }
            }
            const double total = micros(cycle);
            if (r > 0 && !validate)
                for (unsigned i = 0; i < steps; ++i) {
                    const auto& z = times[i];
                    std::printf("T,%s,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", m.name, r, warm + i,
                                z.upload, z.host, z.gpu, z.wall, warmup, total, z.sync);
                }
            std::fflush(stdout);
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 4, "worlds SIDE WORLDS REPEATS or worlds check SIDE STEPS");
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    require(devices == 1, "select one visible GPU");
    check(cudaSetDevice(0));
    if (std::string(argv[1]) == "check")
        audit(std::stoi(argv[2]), std::stoi(argv[3]));
    else {
        const int s = std::stoi(argv[1]), n = std::stoi(argv[2]), r = std::stoi(argv[3]);
        require((s == 32 || s == 64) && n >= 16 && n <= 1024 && n % 16 == 0 && r >= 2 && r <= 100 &&
                    r % 2 == 0,
                "bad config");
        bench(s, n, r);
    }
    return std::ferror(stdout) ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "worlds: %s\n", e.what());
    return 1;
}
