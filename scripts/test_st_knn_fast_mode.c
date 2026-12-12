// Build the shared library first, then link this C99 test against FastCollisionC (Metal) or
// FastCollisionCUDA.
//
// Exercises ST-kNN Tier 3 fast budget mode (fcd_set_fast_budget(det, 1), hash_stride = 6),
// runtime toggling between standard and fast budgets, reset/double-buffer hash safety across
// repeated CFL refreshes, NaN/Inf frame recovery (#101), found-count reporting (#104), and
// zero-invalid/duplicate-pair invariants across hash, off-hash, and long-edge substeps.
#include "fast_collision.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int check_valid_pairs(
    uint32_t v_count, uint32_t f_count, uint32_t e_count,
    const uint32_t* faces, const uint32_t* edges,
    uint32_t vt_count, const uint32_t* vt_v, const uint32_t* vt_f,
    uint32_t ee_count, const uint32_t* ee_0, const uint32_t* ee_1
) {
    for (uint32_t i = 0; i < vt_count; ++i) {
        uint32_t v = vt_v[i], f = vt_f[i];
        if (v >= v_count || f >= f_count) {
            fprintf(stderr, "invalid VT bounds: (%u, %u)\n", v, f);
            return 1;
        }
        uint32_t a = faces[f * 3 + 0], b = faces[f * 3 + 1], c = faces[f * 3 + 2];
        if (v == a || v == b || v == c) {
            fprintf(stderr, "invalid VT incident vertex: (%u, %u)\n", v, f);
            return 1;
        }
        for (uint32_t j = i + 1; j < vt_count; ++j) {
            if (vt_v[j] == v && vt_f[j] == f) {
                fprintf(stderr, "duplicate VT pair: (%u, %u)\n", v, f);
                return 1;
            }
        }
    }
    for (uint32_t i = 0; i < ee_count; ++i) {
        uint32_t e0 = ee_0[i], e1 = ee_1[i];
        if (e0 >= e_count || e1 >= e_count || e0 >= e1) {
            fprintf(stderr, "invalid EE order/bounds: (%u, %u)\n", e0, e1);
            return 1;
        }
        uint32_t u0 = edges[e0 * 2 + 0], u1 = edges[e0 * 2 + 1];
        uint32_t v0 = edges[e1 * 2 + 0], v1 = edges[e1 * 2 + 1];
        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) {
            fprintf(stderr, "invalid EE shared vertex: (%u, %u)\n", e0, e1);
            return 1;
        }
        for (uint32_t j = i + 1; j < ee_count; ++j) {
            if (ee_0[j] == e0 && ee_1[j] == e1) {
                fprintf(stderr, "duplicate EE pair: (%u, %u)\n", e0, e1);
                return 1;
            }
        }
    }
    return 0;
}

static int test_fast_mode_two_layer_shear(void) {
    const int gridN = 16;
    const int vertsPerLayer = gridN * gridN;
    const uint32_t vCount = (uint32_t)(vertsPerLayer * 2);
    const uint32_t fCount = (uint32_t)((gridN - 1) * (gridN - 1) * 4);
    const float size = 0.16f;
    const float gap = 0.0040f;
    const float radius = 0.0075f;

    float* rest = (float*)malloc((size_t)vCount * 3 * sizeof(float));
    float* pos  = (float*)malloc((size_t)vCount * 3 * sizeof(float));
    uint32_t* faces = (uint32_t*)malloc((size_t)fCount * 3 * sizeof(uint32_t));
    FcdDetector* det = NULL;
    uint32_t* edges = NULL;
    uint32_t* vtV = NULL;
    uint32_t* vtF = NULL;
    uint32_t* ee0 = NULL;
    uint32_t* ee1 = NULL;
    int status = 2;

    if (!rest || !pos || !faces) goto cleanup;

    size_t fp = 0;
    for (int layer = 0; layer < 2; ++layer) {
        float y = (float)layer * gap;
        for (int j = 0; j < gridN; ++j) {
            for (int i = 0; i < gridN; ++i) {
                int v = layer * vertsPerLayer + j * gridN + i;
                rest[v * 3 + 0] = ((float)i / (float)(gridN - 1) - 0.5f) * size;
                rest[v * 3 + 1] = y;
                rest[v * 3 + 2] = ((float)j / (float)(gridN - 1) - 0.5f) * size;
            }
        }
        uint32_t vOff = (uint32_t)(layer * vertsPerLayer);
        for (int j = 0; j < gridN - 1; ++j) {
            for (int i = 0; i < gridN - 1; ++i) {
                uint32_t a = vOff + (uint32_t)(j * gridN + i);
                uint32_t b = a + 1u;
                uint32_t c = a + (uint32_t)gridN;
                uint32_t d = c + 1u;
                faces[fp++] = a; faces[fp++] = c; faces[fp++] = b;
                faces[fp++] = b; faces[fp++] = c; faces[fp++] = d;
            }
        }
    }

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, radius, &cfg);
    if (cfg.hash_stride != 2u) {
        fprintf(stderr, "unexpected default config: hash_stride=%u\n", cfg.hash_stride);
        status = 1;
        goto cleanup;
    }

    cfg.hash_stride = 6u;
    det = fcd_create(rest, vCount, faces, fCount, &cfg);
    if (!det) goto cleanup;
    fcd_set_fast_budget(det, 1);

    uint32_t eCount = fcd_edge_count(det);
    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    edges = (uint32_t*)malloc((size_t)eCount * 2 * sizeof(uint32_t));
    vtV   = (uint32_t*)malloc((size_t)maxVt * sizeof(uint32_t));
    vtF   = (uint32_t*)malloc((size_t)maxVt * sizeof(uint32_t));
    ee0   = (uint32_t*)malloc((size_t)maxEe * sizeof(uint32_t));
    ee1   = (uint32_t*)malloc((size_t)maxEe * sizeof(uint32_t));
    if (!edges || !vtV || !vtF || !ee0 || !ee1) goto cleanup;
    fcd_get_edges(det, edges);

    status = 0;
    uint32_t firstStepVt = 0, firstStepEe = 0;
    for (int run = 0; run < 2 && status == 0; ++run) {
        fcd_reset(det);
        for (int step = 0; step < 12 && status == 0; ++step) {
            float t = (float)step * (1.0f / 300.0f);
            for (int layer = 0; layer < 2; ++layer) {
                float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < vertsPerLayer; ++idx) {
                    int v = layer * vertsPerLayer + idx;
                    pos[v * 3 + 0] = rest[v * 3 + 0] + sign * 0.12f * t;
                    pos[v * 3 + 1] = rest[v * 3 + 1];
                    pos[v * 3 + 2] = rest[v * 3 + 2] + sign * 0.05f * t;
                }
            }
            FcdDetectStats st = {0, 0, 0.0};
            if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st) != 0) {
                fprintf(stderr, "fcd_detect failed on run %d step %d\n", run, step);
                status = 1;
                break;
            }
            if (check_valid_pairs(vCount, fCount, eCount, faces, edges,
                                  st.vt_count, vtV, vtF, st.ee_count, ee0, ee1) != 0) {
                status = 1;
                break;
            }
            uint32_t foundVt = 0, foundEe = 0;
            fcd_get_found_counts(det, &foundVt, &foundEe);
            if (foundVt < st.vt_count || foundEe < st.ee_count) {
                fprintf(stderr, "found counts below reported counts: found=(%u,%u) stats=(%u,%u)\n",
                        foundVt, foundEe, st.vt_count, st.ee_count);
                status = 1;
                break;
            }
            if (st.vt_count < 100u || st.ee_count < 100u) {
                fprintf(stderr, "fast mode missed contacts on run %d step %d: vt=%u ee=%u\n",
                        run, step, st.vt_count, st.ee_count);
                status = 1;
                break;
            }
            if (step == 0) {
                if (run == 0) {
                    firstStepVt = st.vt_count;
                    firstStepEe = st.ee_count;
                } else if (st.vt_count != firstStepVt || st.ee_count != firstStepEe) {
                    fprintf(stderr, "reset non-determinism: run0=(%u,%u) run1=(%u,%u)\n",
                            firstStepVt, firstStepEe, st.vt_count, st.ee_count);
                    status = 1;
                    break;
                }
            }
        }
    }

    // Exercise runtime toggling between standard (0) and fast (1) budgets on the same detector.
    for (int toggle = 0; toggle < 2 && status == 0; ++toggle) {
        fcd_set_fast_budget(det, toggle == 0 ? 0 : 1);
        FcdDetectStats st = {0, 0, 0.0};
        if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st) != 0) {
            fprintf(stderr, "runtime toggle (%d) fcd_detect failed\n", toggle);
            status = 1;
            break;
        }
        if (check_valid_pairs(vCount, fCount, eCount, faces, edges,
                              st.vt_count, vtV, vtF, st.ee_count, ee0, ee1) != 0) {
            status = 1;
            break;
        }
        if (st.vt_count < 100u || st.ee_count < 100u) {
            fprintf(stderr, "runtime toggle (%d) missed contacts: vt=%u ee=%u\n",
                    toggle, st.vt_count, st.ee_count);
            status = 1;
            break;
        }
    }

cleanup:
    free(edges); free(vtV); free(vtF); free(ee0); free(ee1);
    if (det) fcd_destroy(det);
    free(rest); free(pos); free(faces);
    return status;
}

// Verify consecutive CFL refreshes in fast mode (exercises both double-buffered faceHashCount slots).
static int test_consecutive_cfl_refreshes(void) {
    const uint32_t faces[3] = {0, 1, 2};
    const float radius = 0.0075f;
    float pos[12] = {
        -0.008f, -0.008f, 0.0f,
         0.008f, -0.008f, 0.0f,
         0.000f,  0.008f, 0.0f,
         0.000f,  0.000f, 0.020f
    };

    FcdConfig cfg;
    fcd_default_config(FCD_BACKEND_ST_KNN, radius, &cfg);
    cfg.hash_stride = 6u;
    FcdDetector* det = fcd_create(pos, 4, faces, 1, &cfg);
    if (!det) return 2;
    fcd_set_fast_budget(det, 1);

    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    uint32_t* vtV = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    uint32_t* vtF = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
    int status = 2;
    if (!vtV || !vtF) goto cleanup;
    status = 0;

    // Step 0: regular hash build, separated (no contact)
    FcdDetectStats st = {0, 0, 0.0};
    if (fcd_detect(det, pos, radius, vtV, vtF, NULL, NULL, &st) != 0 || st.vt_count != 0u) {
        fprintf(stderr, "step 0 expected 0 VT, got %u\n", st.vt_count);
        status = 1;
    }
    // Steps 1..5: jump 10 cm every step (triggers CFL refresh on every off-hash step -> flips hash buffer every step!)
    for (int step = 1; step <= 5 && status == 0; ++step) {
        float shift = 0.10f * (float)step;
        float h = (step % 2 == 1) ? 0.003f : 0.020f;
        float frame[12] = {
            shift - 0.008f, -0.008f, 0.0f,
            shift + 0.008f, -0.008f, 0.0f,
            shift,           0.008f, 0.0f,
            shift,           0.000f, h
        };
        if (fcd_detect(det, frame, radius, vtV, vtF, NULL, NULL, &st) != 0) {
            status = 1;
            break;
        }
        uint32_t expected = (step % 2 == 1) ? 1u : 0u;
        if (st.vt_count != expected || (expected == 1u && (vtV[0] != 3u || vtF[0] != 0u))) {
            fprintf(stderr, "CFL step %d: expected %u VT, got %u\n", step, expected, st.vt_count);
            status = 1;
        }
    }

cleanup:
    free(vtV); free(vtF);
    fcd_destroy(det);
    return status;
}

// Verify fast mode across hash_stride 0/1/6 with moving long crossing edges (>> 2 * query_radius),
// plus NaN/Inf frame recovery (#101) without corrupting long-edge indirect counters or hash buffers.
static int test_fast_mode_strides_long_edge_and_nan(void) {
    const float radius = 0.0075f;
    // Two orthogonal triangles with 8 cm crossing edges (>> 2 * radius = 1.5 cm -> long-edge queue).
    const float basePos[18] = {
        -0.04f,  0.00f,  0.000f,
         0.04f,  0.00f,  0.000f,
         0.00f,  0.04f,  0.020f,
         0.00f, -0.04f,  0.002f,
         0.00f,  0.04f,  0.002f,
         0.04f,  0.00f,  0.022f
    };
    const uint32_t faces[6] = { 0, 1, 2, 3, 4, 5 };

    const uint32_t strides[3] = { 0u, 1u, 6u };
    for (int si = 0; si < 3; ++si) {
        FcdConfig cfg;
        fcd_default_config(FCD_BACKEND_ST_KNN, radius, &cfg);
        cfg.hash_stride = strides[si];
        FcdDetector* det = fcd_create(basePos, 6, faces, 2, &cfg);
        if (!det) return 2;
        fcd_set_fast_budget(det, 1);

        uint32_t eCount = fcd_edge_count(det);
        uint32_t maxVt = 0, maxEe = 0;
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
        uint32_t* edges = (uint32_t*)malloc((size_t)eCount * 2 * sizeof(uint32_t));
        uint32_t* vtV   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
        uint32_t* vtF   = (uint32_t*)malloc((size_t)(maxVt ? maxVt : 1u) * sizeof(uint32_t));
        uint32_t* ee0   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
        uint32_t* ee1   = (uint32_t*)malloc((size_t)(maxEe ? maxEe : 1u) * sizeof(uint32_t));
        int status = 2;
        if (!edges || !vtV || !vtF || !ee0 || !ee1) {
            free(edges); free(vtV); free(vtF); free(ee0); free(ee1);
            fcd_destroy(det);
            return 2;
        }
        fcd_get_edges(det, edges);
        status = 0;

        // Steps 0..1: valid moving frames; Step 2: NaN frame (#101); Steps 3..5: valid recovery frames with jump.
        for (int step = 0; step < 6 && status == 0; ++step) {
            float pos[18];
            float shift = (step >= 3) ? (0.05f * (float)(step - 2)) : (0.002f * (float)step);
            for (int v = 0; v < 6; ++v) {
                pos[v * 3 + 0] = basePos[v * 3 + 0] + shift;
                pos[v * 3 + 1] = basePos[v * 3 + 1];
                pos[v * 3 + 2] = basePos[v * 3 + 2];
            }
            if (step == 2) {
                pos[0] = (float)NAN;
                pos[1] = (float)INFINITY;
            }
            FcdDetectStats st = {0, 0, 0.0};
            if (fcd_detect(det, pos, radius, vtV, vtF, ee0, ee1, &st) != 0) {
                fprintf(stderr, "long-edge fast mode detect failed (stride=%u step=%d)\n", strides[si], step);
                status = 1;
                break;
            }
            if (check_valid_pairs(6, 2, eCount, faces, edges,
                                  st.vt_count, vtV, vtF, st.ee_count, ee0, ee1) != 0) {
                status = 1;
                break;
            }
            if (step != 2 && strides[si] != 0u && st.ee_count == 0u) {
                fprintf(stderr, "long-edge fast mode missed crossing EE (stride=%u step=%d)\n",
                        strides[si], step);
                status = 1;
                break;
            }
        }
        free(edges); free(vtV); free(vtF); free(ee0); free(ee1);
        fcd_destroy(det);
        if (status != 0) return status;
    }
    return 0;
}

int main(void) {
    int failures = 0;
    failures += test_fast_mode_two_layer_shear();
    failures += test_consecutive_cfl_refreshes();
    failures += test_fast_mode_strides_long_edge_and_nan();
    if (failures == 0) {
        printf("PASS: test_st_knn_fast_mode\n");
    }
    return failures != 0;
}
