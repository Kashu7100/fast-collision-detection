#include "fast_collision.h"

int main(void) {
    const int units[] = {0, 0, 0, 8, 23, 0, -1, 1, 0, 3, 20, -5, 3, 20, 5, 8, 22, 1};
    const uint32_t faces[] = {0, 1, 2, 3, 4, 5};
    const float radius = 0.0075f;
    enum { edge_count = 6, pair_capacity = 24 };
    float positions[18];
    for (size_t i = 0; i < sizeof units / sizeof units[0]; ++i) {
        positions[i] = units[i] / 512.0f + (i % 3 < 2 ? 16384.0f : 0.0f);
    }

    FcdConfig config;
    fcd_default_config(FCD_BACKEND_ST_KNN, radius, &config);
    config.max_ee_pairs = pair_capacity;
    FcdDetector* detector = fcd_create(positions, 6, faces, 2, &config);
    if (!detector || fcd_edge_count(detector) != edge_count) return 2;

    uint32_t edges[2 * edge_count], ee0[pair_capacity], ee1[pair_capacity];
    fcd_get_edges(detector, edges);
    FcdDetectStats stats;
    const int status = fcd_detect(detector, positions, radius, NULL, NULL, ee0, ee1, &stats);
    fcd_destroy(detector);
    if (status != 0 || stats.ee_count > pair_capacity) return 2;
    if (edges[0] != 0 || edges[1] != 1 || edges[6] != 3 || edges[7] != 4) return 2;
    for (uint32_t i = 0; i < stats.ee_count; ++i) {
        if (ee0[i] == 0 && ee1[i] == 3) return 0;
    }
    return 1;
}
