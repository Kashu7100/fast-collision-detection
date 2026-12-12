#include "fcd_core.h"
#include "fcd_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

struct FcdCoreMesh {
    fcd::CollisionMesh impl;
};

static inline const uint32_t* vecDataOrNull(const std::vector<uint32_t>& v) {
    return v.empty() ? nullptr : v.data();
}

extern "C" {

FcdCoreMesh* fcd_core_mesh_create(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const uint32_t* explicit_edges,
    uint32_t explicit_edge_count,
    int32_t has_explicit_edges
) {
    if ((vertex_count > 0u && !rest_positions) || (face_count > 0u && !faces)) {
        return nullptr;
    }
    if (has_explicit_edges != 0 && explicit_edge_count > 0u && !explicit_edges) {
        return nullptr;
    }
    for (uint32_t i = 0u; i < face_count * 3u; ++i) {
        if (faces[i] >= vertex_count) return nullptr;
    }
    if (has_explicit_edges != 0) {
        for (uint32_t i = 0u; i < explicit_edge_count * 2u; ++i) {
            if (explicit_edges[i] >= vertex_count) return nullptr;
        }
    }
    try {
        auto* handle = new FcdCoreMesh{
            fcd::CollisionMesh(
                rest_positions,
                vertex_count,
                faces,
                face_count,
                explicit_edges,
                explicit_edge_count,
                has_explicit_edges != 0
            )
        };
        return handle;
    } catch (...) {
        return nullptr;
    }
}

FcdCoreMeshView fcd_core_mesh_view(const FcdCoreMesh* mesh) {
    FcdCoreMeshView view{};
    if (!mesh) {
        view.avg_edge_len = 0.01f;
        return view;
    }
    const auto& m = mesh->impl;
    view.vertex_count = m.vertexCount;
    view.face_count   = m.faceCount;
    view.edge_count   = m.edgeCount;
    view.avg_edge_len = m.avgEdgeLen;
    view.edges        = vecDataOrNull(m.edges);
    view.vert_graph8  = vecDataOrNull(m.vertGraph8);
    view.vert_adj8    = vecDataOrNull(m.vertAdj8);
    view.face_adj4    = vecDataOrNull(m.faceAdj4);
    view.vert_face2   = vecDataOrNull(m.vertFace2);
    view.face_edges   = vecDataOrNull(m.faceEdges);
    view.edge_adj8    = vecDataOrNull(m.edgeAdj8);
    view.comp_ids     = vecDataOrNull(m.compIds);
    view.vert_adj_full = vecDataOrNull(m.vertAdjFull);
    view.vert_adj_full_count = static_cast<uint32_t>(m.vertAdjFull.size());
    return view;
}

void fcd_core_mesh_destroy(FcdCoreMesh* mesh) {
    delete mesh;
}

void fcd_core_build_edge_adj8(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const uint32_t* edges,
    uint32_t edge_count,
    const uint32_t* face_edges,
    int32_t edges_may_repeat,
    uint32_t wide_degree,
    uint32_t* out_edge_adj8
) {
    if (!out_edge_adj8 || edge_count == 0u) return;
    try {
        fcd::CollisionMesh m;
        m.vertexCount = vertex_count;
        m.faceCount = face_count;
        m.edgeCount = edge_count;
        if (rest_positions && vertex_count > 0u) {
            m.restPositions.assign(rest_positions, rest_positions + static_cast<size_t>(vertex_count) * 3u);
        }
        if (faces && face_count > 0u) {
            m.faces.assign(faces, faces + static_cast<size_t>(face_count) * 3u);
        }
        if (edges && edge_count > 0u) {
            m.edges.assign(edges, edges + static_cast<size_t>(edge_count) * 2u);
        }
        if (face_edges && face_count > 0u) {
            m.faceEdges.assign(face_edges, face_edges + static_cast<size_t>(face_count) * 3u);
        }
        m.buildEdgeAdj8(edges_may_repeat != 0, static_cast<size_t>(wide_degree));
        std::memcpy(out_edge_adj8, m.edgeAdj8.data(), static_cast<size_t>(edge_count) * 8u * sizeof(uint32_t));
    } catch (...) {
        std::memset(out_edge_adj8, 0xFF, static_cast<size_t>(edge_count) * 8u * sizeof(uint32_t));
    }
}

void fcd_core_build_bvh8_order(
    const float* centroids_xyz,
    const uint32_t* comp_ids,
    uint32_t count,
    int32_t num_levels,
    uint32_t* out_order
) {
    if (!out_order || count == 0u) return;
    if (!centroids_xyz) {
        for (uint32_t i = 0u; i < count; ++i) out_order[i] = i;
        return;
    }
    try {
        std::vector<fcd::Vec3f> centroids(count);
        for (uint32_t i = 0u; i < count; ++i) {
            centroids[i] = {
                centroids_xyz[static_cast<size_t>(i) * 3u + 0u],
                centroids_xyz[static_cast<size_t>(i) * 3u + 1u],
                centroids_xyz[static_cast<size_t>(i) * 3u + 2u]
            };
        }
        std::vector<uint32_t> comps(count, 0u);
        if (comp_ids) {
            std::memcpy(comps.data(), comp_ids, static_cast<size_t>(count) * sizeof(uint32_t));
        }
        const auto order = fcd::CollisionMesh::buildBvh8Order(centroids, comps, static_cast<int>(num_levels));
        std::memcpy(out_order, order.data(), static_cast<size_t>(count) * sizeof(uint32_t));
    } catch (...) {
        for (uint32_t i = 0u; i < count; ++i) out_order[i] = i;
    }
}

void fcd_core_build_bvh8_geometry_raw(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const uint32_t* edges,
    uint32_t edge_count,
    const uint32_t* comp_ids,
    uint32_t face_num_levels,
    uint32_t edge_num_levels,
    uint32_t* out_face_verts4,
    uint32_t* out_edge_verts4,
    uint32_t* out_vert_order,
    uint32_t* out_edge_leaf_ids,
    uint32_t* out_edge_child_max_ids
) {
    if (vertex_count > 0u && !rest_positions) return;
    try {
        std::vector<fcd::Vec3f> vertCentroids(vertex_count);
        for (uint32_t i = 0u; i < vertex_count; ++i) {
            vertCentroids[i] = {
                rest_positions[static_cast<size_t>(i) * 3u + 0u],
                rest_positions[static_cast<size_t>(i) * 3u + 1u],
                rest_positions[static_cast<size_t>(i) * 3u + 2u]
            };
        }

        std::vector<uint32_t> vertComps(vertex_count, 0u);
        if (comp_ids && vertex_count > 0u) {
            std::memcpy(vertComps.data(), comp_ids, static_cast<size_t>(vertex_count) * sizeof(uint32_t));
        }

        if (out_face_verts4 && face_count > 0u && faces && vertex_count > 0u) {
            std::vector<fcd::Vec3f> faceCentroids(face_count);
            std::vector<uint32_t> faceComps(face_count, 0u);
            for (uint32_t i = 0u; i < face_count; ++i) {
                const uint32_t a = faces[static_cast<size_t>(i) * 3u + 0u];
                const uint32_t b = faces[static_cast<size_t>(i) * 3u + 1u];
                const uint32_t c = faces[static_cast<size_t>(i) * 3u + 2u];
                if (a >= vertex_count || b >= vertex_count || c >= vertex_count) return;
                faceCentroids[i] = {
                    (vertCentroids[a].x + vertCentroids[b].x + vertCentroids[c].x) * (1.0f / 3.0f),
                    (vertCentroids[a].y + vertCentroids[b].y + vertCentroids[c].y) * (1.0f / 3.0f),
                    (vertCentroids[a].z + vertCentroids[b].z + vertCentroids[c].z) * (1.0f / 3.0f)
                };
                faceComps[i] = vertComps[a];
            }
            const auto faceOrder = fcd::CollisionMesh::buildBvh8Order(
                faceCentroids, faceComps, static_cast<int>(face_num_levels)
            );
            for (uint32_t k = 0u; k < face_count; ++k) {
                const uint32_t fid = faceOrder[k];
                const size_t dst = static_cast<size_t>(k) * 4u;
                const size_t src = static_cast<size_t>(fid) * 3u;
                out_face_verts4[dst + 0u] = faces[src + 0u];
                out_face_verts4[dst + 1u] = faces[src + 1u];
                out_face_verts4[dst + 2u] = faces[src + 2u];
                out_face_verts4[dst + 3u] = fid;
            }
        }

        const bool wantEdges = (out_edge_verts4 || out_edge_leaf_ids || out_edge_child_max_ids);
        if (wantEdges && edge_count > 0u && edges && vertex_count > 0u) {
            std::vector<fcd::Vec3f> edgeCentroids(edge_count);
            std::vector<uint32_t> edgeComps(edge_count, 0u);
            for (uint32_t i = 0u; i < edge_count; ++i) {
                const uint32_t a = edges[static_cast<size_t>(i) * 2u + 0u];
                const uint32_t b = edges[static_cast<size_t>(i) * 2u + 1u];
                if (a >= vertex_count || b >= vertex_count) return;
                edgeCentroids[i] = {
                    (vertCentroids[a].x + vertCentroids[b].x) * 0.5f,
                    (vertCentroids[a].y + vertCentroids[b].y) * 0.5f,
                    (vertCentroids[a].z + vertCentroids[b].z) * 0.5f
                };
                edgeComps[i] = vertComps[a];
            }
            const auto edgeOrder = fcd::CollisionMesh::buildBvh8Order(
                edgeCentroids, edgeComps, static_cast<int>(edge_num_levels)
            );

            if (out_edge_verts4) {
                std::vector<uint32_t> slotForEdge(edge_count, 0u);
                for (uint32_t k = 0u; k < edge_count; ++k) {
                    const uint32_t eid = edgeOrder[k];
                    slotForEdge[eid] = k;
                    const size_t dst = static_cast<size_t>(k) * 4u;
                    const size_t src = static_cast<size_t>(eid) * 2u;
                    out_edge_verts4[dst + 0u] = edges[src + 0u];
                    out_edge_verts4[dst + 1u] = edges[src + 1u];
                    out_edge_verts4[dst + 2u] = eid;
                    out_edge_verts4[dst + 3u] = 0u;
                }
                /* Earliest BVH slot containing a higher mesh edge ID (canonical Top-K skip). */
                uint32_t firstCandidate = edge_count;
                for (auto it = slotForEdge.rbegin(); it != slotForEdge.rend(); ++it) {
                    const uint32_t slot = *it;
                    out_edge_verts4[static_cast<size_t>(slot) * 4u + 3u] = firstCandidate;
                    firstCandidate = std::min(firstCandidate, slot);
                }
            }

            if (out_edge_leaf_ids || out_edge_child_max_ids) {
                FcdBvh8Params edgeLayout{};
                fcd_core_build_bvh8_layout(edge_count, vertex_count, 64u, FCD_DEFAULT_QUERY_RADIUS, &edgeLayout, nullptr);
                if (out_edge_leaf_ids) {
                    const size_t totalSlots = static_cast<size_t>(edgeLayout.levelCount[0]) * 8u;
                    std::memset(out_edge_leaf_ids, 0, totalSlots * sizeof(uint32_t));
                    std::memcpy(out_edge_leaf_ids, edgeOrder.data(), static_cast<size_t>(edge_count) * sizeof(uint32_t));
                }
                if (out_edge_child_max_ids) {
                    const uint32_t levels = std::min<uint32_t>(edgeLayout.numLevels, std::min<uint32_t>(edge_num_levels, 8u));
                    std::vector<uint32_t> children = edgeOrder;
                    size_t writeOffset = 0u;
                    for (uint32_t level = 1u; level < levels; ++level) {
                        const uint32_t prevCount = edgeLayout.levelCount[level - 1u];
                        const uint32_t curCount = edgeLayout.levelCount[level];
                        std::vector<uint32_t> maxima(prevCount, 0u);
                        for (size_t slot = 0u; slot < children.size(); ++slot) {
                            const size_t parent = slot / 8u;
                            if (parent < prevCount) {
                                maxima[parent] = std::max(maxima[parent], children[slot]);
                            }
                        }
                        if (!maxima.empty()) {
                            std::memcpy(out_edge_child_max_ids + writeOffset, maxima.data(), maxima.size() * sizeof(uint32_t));
                        }
                        const size_t padded = static_cast<size_t>(curCount) * 8u;
                        if (padded > maxima.size()) {
                            std::memset(out_edge_child_max_ids + writeOffset + maxima.size(), 0,
                                        (padded - maxima.size()) * sizeof(uint32_t));
                        }
                        writeOffset += padded;
                        children = std::move(maxima);
                    }
                }
            }
        } else if (out_edge_leaf_ids && edge_count == 0u) {
            std::memset(out_edge_leaf_ids, 0, 8u * sizeof(uint32_t));
        }

        if (out_vert_order && vertex_count > 0u) {
            const uint32_t groups = std::max<uint32_t>(1u, fcd_core_ceil_div_u32(vertex_count, 8u));
            const int vOrderLevels = std::max(
                1,
                static_cast<int>(std::ceil(std::log(static_cast<double>(groups)) / std::log(8.0))) + 1
            );
            const auto vertOrder = fcd::CollisionMesh::buildBvh8Order(vertCentroids, vertComps, vOrderLevels);
            std::memcpy(out_vert_order, vertOrder.data(), static_cast<size_t>(vertex_count) * sizeof(uint32_t));
        }
    } catch (...) {
        /* Swallow C++ exceptions across the extern "C" FFI boundary. */
    }
}

} // extern "C"
