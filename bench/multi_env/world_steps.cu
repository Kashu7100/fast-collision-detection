// Independent world reset and single-step graph replay checks for ST-kNN.
#include "world_steps.cuh"
#include "audit_frame.hpp"
#include <array>

namespace {
using multi::Independent;
using multi::State;

std::vector<U> readWords(const U* p, size_t n) {
    std::vector<U> data(n);
    check(cudaMemcpy(data.data(), p, n * sizeof(U), cudaMemcpyDeviceToHost));
    return data;
}
void setMask(Independent& x, const std::vector<U>& mask) {
    require(mask.size() == x.b.worlds, "mask size");
    // This is a fresh input for every launch. Order the transfer on the
    // consumer stream and exclude it from the measured replay window.
    auto stream = x.b.root();
    check(
        cudaMemcpyAsync(x.mask.p, mask.data(), mask.size() * sizeof(U), cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
}

// Test the reset alone. Poison both parities including inactive hash counts.
// Unselected rows must be bitwise unchanged. The first real step resets all rows.
void sentinel(Independent& x) {
    const auto& l = *x.handle;
    const auto& dims = l.schedule.common;
    const U n = l.count;
    std::vector<State> states(n);
    check(cudaMemcpy(states.data(), l.states, sizeof(State) * n, cudaMemcpyDeviceToHost));
    std::vector<U> flags(n);
    for (U w = 0; w < n; ++w)
        flags[w] = w == 0 || w == n / 2 || w == n - 1;
    setMask(x, flags);
    auto visit = [&](bool verify) {
        for (U w = 0; w < n; ++w) {
            const auto& z = states[w];
            auto region = [&](U* p, size_t len, U cleared) {
                if (!verify) {
                    check(cudaMemset(p, 0x25, len * sizeof(U)));
                    return;
                }
                for (auto a : readWords(p, len))
                    require(a == (flags[w] ? cleared : 0x25252525u), "reset crossed a world boundary");
            };
            region(x.handle->schedule.ticks + w, 1, 0);
            region(z.hash, 6, 0);
            region(z.hashCount, 2u * dims.hashBuckets, 0);
            region(z.longState, 4, 0);
            for (U p = 0; p < 2; ++p) {
                region(z.vt[p], 4 * dims.vertexCount, ~0u);
                region(z.vtRev[p], 4 * dims.vertexCount, ~0u);
                region(z.ee[p], 4 * dims.edgeCount, ~0u);
                region(z.eeRev[p], 4 * dims.edgeCount, ~0u);
            }
        }
    };
    visit(false);
    check(cudaDeviceSynchronize());
    auto sched = l.schedule;
    sched.reset = x.mask.p;
    multi::resetRows<<<n, 256, 0, x.b.root()>>>(sched, l.states);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(x.b.root()));
    visit(true);
}

bool resetAt(U k, U t) {
    if (t == 0 || t == 23)
        return true;
    // k=1 continues uninterrupted between batch resets. k=2 resets twice in a row.
    if (k < 2)
        return false;
    if (k == 2)
        return t % 7 == 1 || t % 7 == 2;
    if (k == 9)
        return t % 6 == 0;
    return (t + 2 * k) % (k + 2) == 0;
}

// Exercise partial warps and tile boundaries without allocating thousands of detectors.
void partitionTests() {
    for (U n : {1u, 2u, 31u, 32u, 33u, 63u, 65u, 1003u, 1024u, 1025u, 2047u, 2049u, 65535u}) {
        Buffer<U> ticks(n), ids(n);
        for (U style : {0u, 1u, 2u, 3u}) {
            std::vector<U> input(n), expected;
            for (U i = 0; i < n; ++i)
                input[i] = style < 2 ? style : (style == 2 ? i : ((i * 71237u) ^ (i >> 3)));
            for (U first = 0; first < n; first += 1024)
                for (U parity : {0u, 1u})
                    for (U i = first; i < std::min(first + 1024, n); ++i)
                        if ((input[i] & 1u) == parity)
                            expected.push_back(i);
            check(cudaMemcpy(ticks.p, input.data(), n * sizeof(U), cudaMemcpyHostToDevice));
            check(cudaMemset(ids.p, 0xff, n * sizeof(U)));
            multi::orderRows<<<(n + 1023) / 1024, std::min(1024u, ((n + 31) / 32) * 32)>>>(ids.p, ticks.p,
                                                                                           n);
            check(cudaGetLastError());
            require(readWords(ids.p, n) == expected, "bad world permutation");
        }
    }
}

void audit(U side, U length) {
    partitionTests();
    constexpr U n = 11;
    auto [rest, faces] = makeTwoLayerCloth(side, .6f * (side - 1) / 63);
    fcd::CollisionMesh mesh(rest.data(), rest.size() / 3, faces.data(), faces.size() / 3);
    Batch ref(mesh, n, 8, true, false), eager(mesh, n, 1, true, false), replay(mesh, n, 1, true, false);
    Independent x(eager), y(replay);
    sentinel(x);
    sentinel(y);
    Graph g;
    y.capture(g);
    size_t nodes = 0;
    check(cudaGraphGetNodes(g.graph, nullptr, &nodes));
    require(nodes == 8, "expected one reset, one partition, five detection kernels and one advance");
    std::puts("rotation,step,world,kind,reset,age,hash_step,mode,vt,ee,vt_miss,ee_miss,crit_vt,crit_ee,"
              "vt_slots,ee_slots,missing_920_3833,top_vt,top_ee");
    std::vector<U> mask(n), age(n);
    for (U rot : {0u, 3u}) {
        for (U t = 0; t < length; ++t) {
            Frames frames;
            for (U w = 0; w < n; ++w) {
                const U k = (w + rot) % n;
                mask[w] = resetAt(k, t);
                if (mask[w]) {
                    fcd_reset(ref.detectors[w].get());
                    age[w] = 0;
                }
                frames.push_back(frame(mesh, side, k, k == 9 ? 0 : age[w]));
                for (auto b : {&ref, &eager, &replay})
                    check(cudaMemcpyAsync(b->io[w]->pos.p, frames.back().data(),
                                          frames.back().size() * sizeof(float), cudaMemcpyHostToDevice,
                                          b->root()));
            }
            setMask(x, mask);
            setMask(y, mask);
            ref.encode();
            x.step();
            check(cudaGraphLaunch(g.exec, replay.root()));
            check(cudaDeviceSynchronize());
            auto xt = readWords(x.handle->schedule.ticks, n), yt = readWords(y.handle->schedule.ticks, n);
            std::vector<U> expected;
            for (U parity : {0u, 1u})
                for (U w = 0; w < n; ++w)
                    if ((age[w] & 1u) == parity)
                        expected.push_back(w);
            require(readWords(x.handle->order, n) == expected &&
                        readWords(y.handle->order, n) == expected,
                    "wrong rows after reset");
            for (U w = 0; w < n; ++w) {
                const U k = (w + rot) % n;
                const auto& engine = *ref.detectors[w]->engine;
                require(xt[w] == age[w] + 1 && yt[w] == xt[w] && engine.stDetectCount == xt[w],
                        "per-world step mismatch");
                auto h = readWords(engine.d_stDoHashFlag, 6);
                require(h[3] && h[4] == h[5] && (!mask[w] || (h[2] == 0 && h[4] == 1)),
                        "cold world did not rebuild");
                for (auto b : {&x, &y}) {
                    const auto& a = *b->handle->clones[w]->engine;
                    require(h == readWords(a.d_stDoHashFlag, 6), "different hash state");
                }
                auto o = oracle::evaluate(mesh, frames[w], radius, 4);
                size_t refV = 0, refE = 0;
                bool emptyV = false, emptyE = false;
                for (auto b : {&ref, &eager, &replay}) {
                    auto p = b->io[w]->read(mesh);
                    require(!p.dupVT && !p.dupEE, "duplicate pair");
                    auto v = match(o.vtTopKGroups, p.vt), e = match(o.eeTopKGroups, p.ee);
                    auto cv = match(o.vtCritGroups, p.vt), ce = match(o.eeCritGroups, p.ee);
                    const size_t a = cv.slots - cv.hit, c = ce.slots - ce.hit;
                    const bool cold = side == 32 && k == 9 && !age[w];
                    const bool missing =
                        cold && !std::binary_search(p.vt.begin(), p.vt.end(), oracle::packKey(920, 3833));
                    if (b == &ref) {
                        emptyV = p.vt.empty();
                        emptyE = p.ee.empty();
                        refV = a;
                        refE = c;
                    }
                    std::printf("%u,%u,%u,%u,%u,%u,%u,%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%d,%zu,%zu\n",
                                rot, t, w, k, mask[w], age[w], h[2],
                                b == &ref     ? "direct"
                                : b == &eager ? "device"
                                              : "replay",
                                p.vt.size(), p.ee.size(), v.slots - v.hit, e.slots - e.hit, a, c,
                                cv.slots, ce.slots, int(missing), v.slots, e.slots);
                    // Record baseline disagreements with the exact oracle. A new
                    // empty or non-empty output is a separate regression.
                    require(p.vt.empty() == emptyV && p.ee.empty() == emptyE, "changed emptiness");
                    if ((!v.slots) != emptyV || (!e.slots) != emptyE)
                        std::fprintf(stderr,
                                     "oracle mismatch side=%u t=%u k=%u age=%u GPU=%zu/%zu CPU=%zu/%zu\n",
                                     side, t, k, age[w], p.vt.size(), p.ee.size(), v.slots, e.slots);
                    require(a <= refV && c <= refE, "new critical miss");
                    if (side == 32 && k == 9)
                        require(!c && (!a || (a == 1 && missing)), "unexpected critical miss on stretch");
                }
                ++age[w];
            }
        }
    }
}

// Same input sequence across modes. Align the lockstep case by starting all
// rollouts at step zero. Per-step input and mask uploads finish before timing.
void timing(U n) {
    constexpr U side = 32;
    auto [rest, faces] = makeTwoLayerCloth(side, .6f * (side - 1) / 63);
    fcd::CollisionMesh mesh(rest.data(), rest.size() / 3, faces.data(), faces.size() / 3);
    Frames frames;
    for (U i = 0; i < warm + steps + 7; ++i)
        frames.push_back(twoLayerShearFrame(mesh.restPositions, side, i, 1.f / 300.f));
    Batch lock(mesh, n, 1, true, false), local(mesh, n, 1, true, false);
    multi::Native base(lock);
    Independent x(local);
    Graph g;
    x.capture(g);
    struct Mode {
        const char* name;
        bool independent, replay, staggered;
    };
    std::array<Mode, 5> modes = {{{"lock", false, false, false},
                                  {"device", true, false, false},
                                  {"replay", true, true, false},
                                  {"device_reset", true, false, true},
                                  {"replay_reset", true, true, true}}};
    std::vector<U> flags(n), age(n);
    std::puts("mode,rep,step,resets,submit_us,wall_us");
    for (int rep = 0; rep <= 4; ++rep) {
        if (rep & 1)
            std::rotate(modes.begin(), modes.begin() + 2, modes.end());
        else if (rep)
            std::reverse(modes.begin(), modes.end());
        for (const auto& m : modes) {
            Batch& b = m.independent ? local : lock;
            if (!m.independent) {
                b.reset();
                base.begin(0);
            }
            for (U t = 0; t < warm + steps; ++t) {
                U resets = 0;
                for (U w = 0; w < n; ++w) {
                    flags[w] = t == 0 || (m.staggered && (t + w) % 16 == 0);
                    resets += flags[w];
                    age[w] = flags[w] ? 1 : age[w] + 1;
                }
                b.upload(frames, t);
                setMask(x, flags);
                const auto start = Clock::now();
                if (!m.independent)
                    base.step(0, 8);
                else if (m.replay)
                    check(cudaGraphLaunch(g.exec, b.root()));
                else
                    x.step();
                const auto sent = Clock::now();
                check(cudaStreamSynchronize(b.root()));
                const auto finish = Clock::now();
                if (rep && t >= warm)
                    std::printf("%s,%d,%u,%u,%.3f,%.3f\n", m.name, rep, t, resets,
                                std::chrono::duration<double, std::micro>(sent - start).count(),
                                std::chrono::duration<double, std::micro>(finish - start).count());
            }
            if (m.independent)
                require(readWords(x.handle->schedule.ticks, n) == age, "timed world state mismatch");
            for (U w : {0u, n / 2 + 1, n - 1}) {
                auto p = b.io[w]->read(mesh);
                require(!p.dupVT && !p.dupEE && !p.vt.empty() && !p.ee.empty(), "timed output");
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    require(devices == 1, "select one GPU");
    check(cudaSetDevice(0));
    if (argc == 4 && std::string(argv[1]) == "audit") {
        const int side = std::stoi(argv[2]), length = std::stoi(argv[3]);
        require((side == 16 || side == 32 || side == 64) && length >= 2 && length <= 512, "audit args");
        audit(side, length);
    } else {
        require(argc == 3 && std::string(argv[1]) == "time", "audit SIDE STEPS or time WORLDS");
        const int n = std::stoi(argv[2]);
        require(n == 64 || n == 1024, "worlds");
        timing(n);
    }
    return std::ferror(stdout) ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "independent ST-kNN: %s\n", e.what());
    return 1;
}
