// Scores recorded detector output against the frozen oracle (cuda/bench/oracle.hpp), search by search.
// Input: the binary written by score.py. One output row per search on stdout (CSV).
// Top-4 / critical recall use the scoreboard's tie groups and its three-step window (windowRecall is
// copied from cuda/bench/main.cpp); the exhaustive columns call the same oracle with an unlimited K.
#include "../../../cuda/bench/oracle.hpp"

#include <cstdio>
#include <deque>
#include <fstream>
#include <stdexcept>
#include <string>

using namespace fcd_bench;
using Keys = std::unordered_set<uint64_t>;

// Verbatim from cuda/bench/main.cpp.
static double windowRecall(const std::vector<TieGroup>& groups, const std::deque<Keys>& window) {
    int slots = 0;
    int hit = 0;
    for (const TieGroup& g : groups) {
        slots += g.slots;
        int found = 0;
        for (uint64_t key : g.members) {
            for (const auto& s : window) {
                if (s.find(key) != s.end()) {
                    ++found;
                    break;
                }
            }
            if (found == g.slots) break;
        }
        hit += found;
    }
    if (slots == 0) return 1.0;
    return static_cast<double>(hit) / static_cast<double>(slots);
}

template <class T> static T get(std::ifstream& f) {
    T v;
    f.read(reinterpret_cast<char*>(&v), sizeof v);
    if (!f) throw std::runtime_error("truncated input");
    return v;
}
template <class T> static std::vector<T> getv(std::ifstream& f, size_t n) {
    std::vector<T> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    if (!f) throw std::runtime_error("truncated input");
    return v;
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "usage: score <input.bin> <radius> [<search> <queries.txt>]\n");
        return 2;
    }
    std::ifstream f(argv[1], std::ios::binary);
    const float r = std::stof(argv[2]);
    const float margin2 = 0.002f * 0.002f;  // closed_loop.MARGIN: Newton's contact distance
    const auto nv = get<uint32_t>(f), nf = get<uint32_t>(f), layer = get<uint32_t>(f), ns = get<uint32_t>(f);
    const auto faces = getv<uint32_t>(f, nf * 3);
    const auto ne_in = get<uint32_t>(f);
    const auto edges_in = getv<uint32_t>(f, ne_in * 2);
    std::vector<std::vector<float>> pos(ns);
    std::vector<std::vector<uint32_t>> vt(ns), ee(ns);
    for (uint32_t s = 0; s < ns; ++s) {
        pos[s] = getv<float>(f, nv * 3);
        const auto nvt = get<uint32_t>(f);
        vt[s] = getv<uint32_t>(f, nvt * 2);
        const auto nee = get<uint32_t>(f);
        ee[s] = getv<uint32_t>(f, nee * 2);
    }
    fcd::CollisionMesh mesh(pos[0].data(), nv, faces.data(), nf);
    if (ne_in && edges_in != mesh.edges) throw std::runtime_error("detector edge numbering differs from the oracle mesh");
    auto crossVT = [&](uint64_t k) { return ((k >> 32) < layer) != (mesh.faces[(k & 0xffffffffu) * 3] < layer); };
    auto crossEE = [&](uint64_t k) {
        return (mesh.edges[(k >> 32) * 2] < layer) != (mesh.edges[(k & 0xffffffffu) * 2] < layer);
    };

    if (argc == 5) {
        // Per query at one search: opposing-sheet entries in the oracle's Top-4, Top-8 and every pair within r.
        // Lines of the query file are "vt <vertex>" or "ee <owner edge>"; EE keys are owned by the lower edge ID.
        const uint32_t s = static_cast<uint32_t>(std::stoul(argv[3]));
        const auto o4 = oracle::evaluate(mesh, pos[s], r, 4), o8 = oracle::evaluate(mesh, pos[s], r, 8);
        const auto all = oracle::evaluate(mesh, pos[s], r, 1 << 30);
        std::ifstream qf(argv[4]);
        std::string kind;
        uint32_t id;
        std::printf("kind,id,top4_opposing,top4_total,top8_opposing,all_opposing\n");
        while (qf >> kind >> id) {
            const bool vtq = kind == "vt";
            auto count = [&](const Keys& keys, bool opposingOnly) {
                int n = 0;
                for (auto k : keys)
                    if ((k >> 32) == id && (!opposingOnly || (vtq ? crossVT(k) : crossEE(k)))) ++n;
                return n;
            };
            const auto& k4 = vtq ? o4.vtTopK : o4.eeTopK;
            std::printf("%s,%u,%d,%d,%d,%d\n", kind.c_str(), id, count(k4, true), count(k4, false),
                        count(vtq ? o8.vtTopK : o8.eeTopK, true), count(vtq ? all.vtTopK : all.eeTopK, true));
        }
        return 0;
    }
    std::printf("search,cross_min_mm,"
                "vt_top4_slots,vt_top4_cross,vt_top4_1,vt_top4_3,vt_crit_1,vt_crit_3,"
                "ee_top4_slots,ee_top4_cross,ee_top4_1,ee_top4_3,ee_crit_1,ee_crit_3,"
                "vt_cross_r,vt_cross_margin,vt_cross_r_emitted,vt_cross_margin_emitted,"
                "ee_cross_r,ee_cross_margin,ee_cross_r_emitted,ee_cross_margin_emitted,emitted_beyond_r\n");
    std::deque<Keys> winVt, winEe;
    for (uint32_t s = 0; s < ns; ++s) {
        Keys kv, ke;
        for (size_t i = 0; i < vt[s].size(); i += 2) kv.insert(oracle::packKey(vt[s][i], vt[s][i + 1]));
        for (size_t i = 0; i < ee[s].size(); i += 2) {
            const uint32_t a = std::min(ee[s][i], ee[s][i + 1]), b = std::max(ee[s][i], ee[s][i + 1]);
            ke.insert(oracle::packKey(a, b));
        }
        winVt.push_back(kv);
        winEe.push_back(ke);
        if (winVt.size() > 3) winVt.pop_front(), winEe.pop_front();
        const std::deque<Keys> nowVt{kv}, nowEe{ke};

        const auto o4 = oracle::evaluate(mesh, pos[s], r, 4);
        const auto all = oracle::evaluate(mesh, pos[s], r, 1 << 30);
        const auto slots = [](const std::vector<TieGroup>& g) {
            int n = 0;
            for (auto& x : g) n += x.slots;
            return n;
        };
        int vtTopCross = 0, eeTopCross = 0;
        for (auto k : o4.vtTopK) vtTopCross += crossVT(k);
        for (auto k : o4.eeTopK) eeTopCross += crossEE(k);

        // Exhaustive: every filtered pair within r, with its distance.
        double crossMin = 1e9;
        int vr = 0, vm = 0, vre = 0, vme = 0, er = 0, em = 0, ere = 0, eme = 0;
        for (auto k : all.vtTopK) {
            if (!crossVT(k)) continue;
            const uint32_t v = k >> 32, t = k & 0xffffffffu;
            const auto p = oracle::readV3(pos[s], v);
            const float d2 = oracle::triDistSq(oracle::readV3(pos[s], mesh.faces[t * 3]), oracle::readV3(pos[s], mesh.faces[t * 3 + 1]),
                                               oracle::readV3(pos[s], mesh.faces[t * 3 + 2]), p);
            crossMin = std::min(crossMin, std::sqrt(static_cast<double>(d2)));
            ++vr;
            const bool hit = kv.count(k) > 0;
            vre += hit;
            if (d2 < margin2) ++vm, vme += hit;
        }
        for (auto k : all.eeTopK) {
            if (!crossEE(k)) continue;
            const uint32_t a = k >> 32, b = k & 0xffffffffu;
            const float d2 = oracle::edgeDistSq(oracle::readV3(pos[s], mesh.edges[a * 2]), oracle::readV3(pos[s], mesh.edges[a * 2 + 1]),
                                                oracle::readV3(pos[s], mesh.edges[b * 2]), oracle::readV3(pos[s], mesh.edges[b * 2 + 1]));
            crossMin = std::min(crossMin, std::sqrt(static_cast<double>(d2)));
            ++er;
            const bool hit = ke.count(k) > 0;
            ere += hit;
            if (d2 < margin2) ++em, eme += hit;
        }
        int beyond = 0;
        for (auto k : kv) beyond += all.vtTopK.count(k) == 0;
        for (auto k : ke) beyond += all.eeTopK.count(k) == 0;
        std::printf("%u,%.4f,%d,%d,%.6f,%.6f,%.6f,%.6f,%d,%d,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", s,
                    crossMin * 1e3, slots(o4.vtTopKGroups), vtTopCross, windowRecall(o4.vtTopKGroups, nowVt),
                    windowRecall(o4.vtTopKGroups, winVt), windowRecall(o4.vtCritGroups, nowVt),
                    windowRecall(o4.vtCritGroups, winVt), slots(o4.eeTopKGroups), eeTopCross,
                    windowRecall(o4.eeTopKGroups, nowEe), windowRecall(o4.eeTopKGroups, winEe),
                    windowRecall(o4.eeCritGroups, nowEe), windowRecall(o4.eeCritGroups, winEe), vr, vm, vre, vme, er,
                    em, ere, eme, beyond);
    }
    return 0;
}
