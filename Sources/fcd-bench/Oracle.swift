import Foundation
import simd
import FastCollision

/// Frozen, independent exact CPU spatial-hash oracle for VT and EE self-collision.
/// Never depends on StKnn.metal or Bvh8.metal so both GPU backends are graded fairly.
/// Oracle Top-K entries whose distance ties (within float tolerance) with other in-radius hits.
/// `slots` is how many Top-K entries the tie group holds; any `slots` of its `members` are equally correct.
struct TieGroup {
    let slots: Int
    let members: [UInt64]
}

struct ExactOracleResult {
    /// Exact VT pairs within queryRadius (per-vertex Top-K closest, K=4)
    let vtTopK: Set<UInt64>
    /// Exact critical VT pairs with d < 0.5 * queryRadius (per-vertex Top-K)
    let vtCrit: Set<UInt64>
    /// Exact EE pairs within queryRadius (canonical e0 < e1, per-edge Top-K)
    let eeTopK: Set<UInt64>
    /// Exact critical EE pairs with d < 0.5 * queryRadius (canonical e0 < e1)
    let eeCrit: Set<UInt64>
    /// Tie groups covering vtTopK / vtCrit / eeTopK / eeCrit (used for scoring)
    let vtTopKGroups: [TieGroup]
    let vtCritGroups: [TieGroup]
    let eeTopKGroups: [TieGroup]
    let eeCritGroups: [TieGroup]
    /// Total exact pairs within queryRadius (for bloat ratio)
    let vtAllCount: Int
    let eeAllCount: Int
}

enum ExactCpuOracle {
    static let creaseR2: Float = 0.0024 * 0.0024
    /// Relative tolerance under which two squared distances count as a tie. Regular grids put many
    /// targets at exactly the same distance, and a detector's float arithmetic may order them
    /// differently from the oracle's sort.
    static let tieRelTol: Float = 1.0e-5

    /// Splits distance-sorted `hits` into runs of tied distances (neighbours within the tolerance)
    /// and makes one tie group per run that holds Top-K entries; groups never overlap.
    static func appendTieGroups(
        query: UInt32, hits: [(Float, UInt32)], lim: Int, critR2: Float,
        topKGroups: inout [TieGroup], critGroups: inout [TieGroup]
    ) {
        let n = hits.count
        var runStart = 0
        while runStart < lim {
            var runEnd = runStart
            while runEnd + 1 < n && hits[runEnd + 1].0 - hits[runEnd].0 <= hits[runEnd].0 * tieRelTol { runEnd += 1 }
            var members = [UInt64]()
            var topSlots = 0, critSlots = 0
            for j in runStart...runEnd {
                members.append(packKey(query, hits[j].1))
                if j < lim {
                    topSlots += 1
                    if hits[j].0 < critR2 { critSlots += 1 }
                }
            }
            topKGroups.append(TieGroup(slots: topSlots, members: members))
            if critSlots > 0 { critGroups.append(TieGroup(slots: critSlots, members: members)) }
            runStart = runEnd + 1
        }
    }

    @inline(__always)
    static func packKey(_ a: UInt32, _ b: UInt32) -> UInt64 {
        (UInt64(a) << 32) | UInt64(b)
    }

    @inline(__always)
    static func readV3(_ pos: [Float], _ i: Int) -> SIMD3<Float> {
        SIMD3<Float>(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2])
    }

    @inline(__always)
    static func pointSegmentDistSq(_ p: SIMD3<Double>, _ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double {
        let edge = b - a, offset = p - a
        let lengthSq = simd_length_squared(edge)
        if lengthSq == 0 { return simd_length_squared(offset) }
        let t = min(1, max(0, simd_dot(offset, edge) / lengthSq))
        return simd_length_squared(offset - t * edge)
    }

    @inline(__always)
    static func triDistSq(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ p: SIMD3<Float>) -> Float {
        if a == b || b == c || c == a {
            let end = a == c ? b : c
            return Float(pointSegmentDistSq(SIMD3<Double>(p), SIMD3<Double>(a), SIMD3<Double>(end)))
        }
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
        if d1 <= 0 && d2 <= 0 { return simd_length_squared(ap) }
        let bp = p - b
        let d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
        if d3 >= 0 && d4 <= d3 { return simd_length_squared(bp) }
        let vc = d1 * d4 - d3 * d2
        if vc <= 0 && d1 >= 0 && d3 <= 0 {
            return simd_length_squared(ap - (d1 / (d1 - d3)) * ab)
        }
        let cp = p - c
        let d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
        if d6 >= 0 && d5 <= d6 { return simd_length_squared(cp) }
        let vb = d5 * d2 - d1 * d6
        if vb <= 0 && d2 >= 0 && d6 <= 0 {
            return simd_length_squared(ap - (d2 / (d2 - d6)) * ac)
        }
        let va = d3 * d6 - d5 * d4
        if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            return simd_length_squared(bp - w * (c - b))
        }
        let denom = 1.0 / (va + vb + vc)
        let diff = ap - ab * (vb * denom) - ac * (vc * denom)
        return simd_length_squared(diff)
    }

    @inline(__always)
    static func edgeDistSq(_ p1: SIMD3<Float>, _ q1: SIMD3<Float>, _ p2: SIMD3<Float>, _ q2: SIMD3<Float>) -> Float {
        let a = SIMD3<Double>(p1), b = SIMD3<Double>(q1)
        let c = SIMD3<Double>(p2), d = SIMD3<Double>(q2)
        let u = b - a, v = d - c, w = c - a
        // Squaring the cross product avoids subtracting nearly equal squared dot products.
        let normal = simd_cross(u, v), normalSq = simd_length_squared(normal)
        if normalSq > 0 {
            let s = simd_dot(simd_cross(w, v), normal)
            let t = simd_dot(simd_cross(w, u), normal)
            if s >= 0 && s <= normalSq && t >= 0 && t <= normalSq {
                let height = simd_dot(w, normal)
                return Float(height * height / normalSq)
            }
        }
        // Parallel segments and minima outside either segment attain the minimum at an endpoint.
        return Float(min(pointSegmentDistSq(a, c, d), pointSegmentDistSq(b, c, d),
                         pointSegmentDistSq(c, a, b), pointSegmentDistSq(d, a, b)))
    }

    @inline(__always)
    static func cellKey(_ x: Int32, _ y: Int32, _ z: Int32) -> Int64 {
        (Int64(x & 0x1FFFFF) << 42) | (Int64(y & 0x1FFFFF) << 21) | Int64(z & 0x1FFFFF)
    }

    /// Whether v and target share a mesh edge. Uses every neighbour: mesh.vertAdj8 keeps only the first 8.
    @inline(__always)
    static func is1Ring(_ ring: [[UInt32]], _ v: Int, _ target: UInt32) -> Bool {
        ring[v].contains(target)
    }

    /// Compute exact VT + EE ground truth on a single frame using an exact CPU 3D spatial hash.
    static func evaluate(mesh: CollisionMesh, pos: [Float], queryRadius: Float, topK: Int = 4) -> ExactOracleResult {
        let vCount = mesh.vertexCount
        let fCount = mesh.faceCount
        let eCount = mesh.edgeCount
        let r = queryRadius
        let r2 = r * r
        let critR2 = (0.5 * r) * (0.5 * r)
        let cell = max(r * 1.5, mesh.avgEdgeLen * 1.5)
        let invCell = 1.0 / cell

        var ring = [[UInt32]](repeating: [], count: vCount)
        for e in 0..<eCount {
            let a = mesh.edges[e * 2], b = mesh.edges[e * 2 + 1]
            ring[Int(a)].append(b)
            ring[Int(b)].append(a)
        }

        // 1) Exact Face Hash (insert every cell overlapped by each triangle's AABB)
        var faceGrid = [Int64: [Int]]()
        faceGrid.reserveCapacity(fCount * 2)
        for f in 0..<fCount {
            let a = readV3(pos, Int(mesh.faces[f * 3]))
            let b = readV3(pos, Int(mesh.faces[f * 3 + 1]))
            let c = readV3(pos, Int(mesh.faces[f * 3 + 2]))
            let lo = simd_min(a, simd_min(b, c))
            let hi = simd_max(a, simd_max(b, c))
            let x0 = Int32(floor(lo.x * invCell)), x1 = Int32(floor(hi.x * invCell))
            let y0 = Int32(floor(lo.y * invCell)), y1 = Int32(floor(hi.y * invCell))
            let z0 = Int32(floor(lo.z * invCell)), z1 = Int32(floor(hi.z * invCell))
            for gz in z0...z1 {
                for gy in y0...y1 {
                    for gx in x0...x1 {
                        faceGrid[cellKey(gx, gy, gz), default: []].append(f)
                    }
                }
            }
        }

        // Exact VT query
        var vtTopK = Set<UInt64>()
        var vtCrit = Set<UInt64>()
        var vtTopKGroups = [TieGroup]()
        var vtCritGroups = [TieGroup]()
        var vtAllCount = 0
        var seenStamp = [Int32](repeating: -1, count: fCount)

        for v in 0..<vCount {
            let p = readV3(pos, v)
            let vu = UInt32(v)
            let x0 = Int32(floor((p.x - r) * invCell)), x1 = Int32(floor((p.x + r) * invCell))
            let y0 = Int32(floor((p.y - r) * invCell)), y1 = Int32(floor((p.y + r) * invCell))
            let z0 = Int32(floor((p.z - r) * invCell)), z1 = Int32(floor((p.z + r) * invCell))

            var hits = [(Float, UInt32)]()
            let stamp = Int32(v)
            for gz in z0...z1 {
                for gy in y0...y1 {
                    for gx in x0...x1 {
                        guard let list = faceGrid[cellKey(gx, gy, gz)] else { continue }
                        for f in list {
                            if seenStamp[f] == stamp { continue }
                            seenStamp[f] = stamp
                            let f0 = mesh.faces[f * 3], f1 = mesh.faces[f * 3 + 1], f2 = mesh.faces[f * 3 + 2]
                            if f0 == vu || f1 == vu || f2 == vu { continue }
                            let a = readV3(pos, Int(f0)), b = readV3(pos, Int(f1)), c = readV3(pos, Int(f2))
                            let d2 = triDistSq(a, b, c, p)
                            if d2 >= r2 { continue }
                            // Match 1-ring exclusion with 2.4mm crease guard
                            let isAdj = is1Ring(ring, v, f0) || is1Ring(ring, v, f1) || is1Ring(ring, v, f2)
                            if isAdj && d2 >= creaseR2 { continue }
                            hits.append((d2, UInt32(f)))
                        }
                    }
                }
            }
            if hits.isEmpty { continue }
            vtAllCount += hits.count
            hits.sort { $0.0 < $1.0 }
            for i in 0..<min(topK, hits.count) {
                let k = packKey(vu, hits[i].1)
                vtTopK.insert(k)
                if hits[i].0 < critR2 { vtCrit.insert(k) }
            }
            appendTieGroups(query: vu, hits: hits, lim: min(topK, hits.count), critR2: critR2,
                            topKGroups: &vtTopKGroups, critGroups: &vtCritGroups)
        }

        // 2) Exact Edge Hash
        var edgeGrid = [Int64: [Int]]()
        edgeGrid.reserveCapacity(eCount * 2)
        for e in 0..<eCount {
            let a = readV3(pos, Int(mesh.edges[e * 2]))
            let b = readV3(pos, Int(mesh.edges[e * 2 + 1]))
            let lo = simd_min(a, b), hi = simd_max(a, b)
            let x0 = Int32(floor(lo.x * invCell)), x1 = Int32(floor(hi.x * invCell))
            let y0 = Int32(floor(lo.y * invCell)), y1 = Int32(floor(hi.y * invCell))
            let z0 = Int32(floor(lo.z * invCell)), z1 = Int32(floor(hi.z * invCell))
            for gz in z0...z1 {
                for gy in y0...y1 {
                    for gx in x0...x1 {
                        edgeGrid[cellKey(gx, gy, gz), default: []].append(e)
                    }
                }
            }
        }

        // Exact EE query (canonical e0 < e1)
        var eeTopK = Set<UInt64>()
        var eeCrit = Set<UInt64>()
        var eeTopKGroups = [TieGroup]()
        var eeCritGroups = [TieGroup]()
        var eeAllCount = 0
        var seenE = [Int32](repeating: -1, count: eCount)

        for e in 0..<eCount {
            let u0 = mesh.edges[e * 2], u1 = mesh.edges[e * 2 + 1]
            let p0 = readV3(pos, Int(u0)), p1 = readV3(pos, Int(u1))
            let lo = simd_min(p0, p1), hi = simd_max(p0, p1)
            let x0 = Int32(floor((lo.x - r) * invCell)), x1 = Int32(floor((hi.x + r) * invCell))
            let y0 = Int32(floor((lo.y - r) * invCell)), y1 = Int32(floor((hi.y + r) * invCell))
            let z0 = Int32(floor((lo.z - r) * invCell)), z1 = Int32(floor((hi.z + r) * invCell))

            var hits = [(Float, UInt32)]()
            let stamp = Int32(e)
            for gz in z0...z1 {
                for gy in y0...y1 {
                    for gx in x0...x1 {
                        guard let list = edgeGrid[cellKey(gx, gy, gz)] else { continue }
                        for o in list {
                            if o <= e || seenE[o] == stamp { continue }
                            seenE[o] = stamp
                            let v0 = mesh.edges[o * 2], v1 = mesh.edges[o * 2 + 1]
                            if u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1 { continue }
                            let q0 = readV3(pos, Int(v0)), q1 = readV3(pos, Int(v1))
                            let d2 = edgeDistSq(p0, p1, q0, q1)
                            if d2 >= r2 { continue }
                            let isAdj = is1Ring(ring, Int(u0), v0) || is1Ring(ring, Int(u0), v1) ||
                                        is1Ring(ring, Int(u1), v0) || is1Ring(ring, Int(u1), v1)
                            if isAdj && d2 >= creaseR2 { continue }
                            hits.append((d2, UInt32(o)))
                        }
                    }
                }
            }
            if hits.isEmpty { continue }
            eeAllCount += hits.count
            hits.sort { $0.0 < $1.0 }
            for i in 0..<min(topK, hits.count) {
                let k = packKey(UInt32(e), hits[i].1)
                eeTopK.insert(k)
                if hits[i].0 < critR2 { eeCrit.insert(k) }
            }
            appendTieGroups(query: UInt32(e), hits: hits, lim: min(topK, hits.count), critR2: critR2,
                            topKGroups: &eeTopKGroups, critGroups: &eeCritGroups)
        }

        return ExactOracleResult(
            vtTopK: vtTopK,
            vtCrit: vtCrit,
            eeTopK: eeTopK,
            eeCrit: eeCrit,
            vtTopKGroups: vtTopKGroups,
            vtCritGroups: vtCritGroups,
            eeTopKGroups: eeTopKGroups,
            eeCritGroups: eeCritGroups,
            vtAllCount: vtAllCount,
            eeAllCount: eeAllCount
        )
    }
}
