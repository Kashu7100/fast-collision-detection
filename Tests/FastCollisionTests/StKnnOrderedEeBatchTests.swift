import FastCollision
import Metal
import XCTest

final class StKnnOrderedEeBatchTests: XCTestCase {
    private struct Pair: Hashable {
        let a: UInt32
        let b: UInt32
    }

    /// Two close 6x6 sheets with 4 mm edge length (< 2*r = 15 mm, exercising short-edge st_prop_ee)
    /// and 2 mm inter-sheet separation so interior vertices/edges have full 6-neighbor Graph-JFA
    /// and overlapping endpoint VT face lists.
    private static func makeShortEdgeSheets(
        n: Int = 6,
        spacing: Float = 0.004,
        gap: Float = 0.002,
        includeFarNonCompactSpan: Bool = false
    ) -> (mesh: CollisionMesh, positions: [Float]) {
        var positions: [Float] = []
        let sheetVerts = 2 * (n + 1) * (n + 1)
        let extraVerts = includeFarNonCompactSpan ? 32_805 : 0
        positions.reserveCapacity((sheetVerts + extraVerts) * 3)

        for layer in 0..<2 {
            let ox: Float = (layer == 1) ? 0.0013 : 0.0
            let oy: Float = (layer == 1) ? 0.0017 : 0.0
            let z: Float = (layer == 1) ? gap : 0.0
            for j in 0...n {
                for i in 0...n {
                    positions += [spacing * Float(i) + ox, spacing * Float(j) + oy, z]
                }
            }
        }

        var faces: [UInt32] = []
        for layer in 0..<2 {
            let base = UInt32(layer * (n + 1) * (n + 1))
            for j in 0..<n {
                for i in 0..<n {
                    let a = base + UInt32(j * (n + 1) + i)
                    let b = a + 1
                    let c = a + UInt32(n + 1)
                    let d = c + 1
                    faces += [a, b, d, a, d, c]
                }
            }
        }

        if includeFarNonCompactSpan {
            // Place isolated dummy vertices far outside queryRadius and connect the first
            // dummy vertex to one >32,767 indices higher so Int16 delta packing is skipped
            // (kCompactTopo == false) while average edge span stays below the Morton-remap threshold.
            let firstDummy = UInt32(sheetVerts)
            for k in 0..<extraVerts {
                let baseZ: Float = 50.0 + Float(k / 64) * 0.05
                let baseX: Float = 50.0 + Float(k % 64) * 0.05
                positions += [baseX, 50.0, baseZ]
            }
            let hi0 = firstDummy + 32_800
            let hi1 = firstDummy + 32_801
            let pFirst = Int(firstDummy) * 3
            for idx in [Int(hi0), Int(hi1)] {
                positions[idx * 3] = positions[pFirst] + (idx == Int(hi0) ? 0.003 : 0.0)
                positions[idx * 3 + 1] = positions[pFirst + 1] + (idx == Int(hi1) ? 0.003 : 0.0)
                positions[idx * 3 + 2] = positions[pFirst + 2]
            }
            faces += [firstDummy, hi0, hi1]
        }

        return (CollisionMesh(restPositions: positions, faces: faces), positions)
    }

    private func assertValidResult(_ result: CollisionResult, mesh: CollisionMesh, context: String) {
        XCTAssertEqual(result.vtV.count, result.vtF.count, context)
        XCTAssertEqual(result.ee0.count, result.ee1.count, context)

        var seenVt = Set<Pair>()
        for k in 0..<result.vtV.count {
            let v = result.vtV[k]
            let f = result.vtF[k]
            XCTAssertLessThan(Int(v), mesh.vertexCount, "\(context): VT vertex OOB")
            XCTAssertLessThan(Int(f), mesh.faceCount, "\(context): VT face OOB")
            let fo = Int(f) * 3
            XCTAssertTrue(v != mesh.faces[fo] && v != mesh.faces[fo + 1] && v != mesh.faces[fo + 2],
                          "\(context): VT incident vertex")
            XCTAssertTrue(seenVt.insert(Pair(a: v, b: f)).inserted, "\(context): duplicate VT")
        }

        var seenEe = Set<Pair>()
        for k in 0..<result.ee0.count {
            let e0 = result.ee0[k]
            let e1 = result.ee1[k]
            XCTAssertLessThan(Int(e0), mesh.edgeCount, "\(context): EE edge0 OOB")
            XCTAssertLessThan(Int(e1), mesh.edgeCount, "\(context): EE edge1 OOB")
            XCTAssertNotEqual(e0, e1, "\(context): EE self pair")
            let lo = min(e0, e1)
            let hi = max(e0, e1)
            let u0 = mesh.edges[Int(lo) * 2]
            let u1 = mesh.edges[Int(lo) * 2 + 1]
            let v0 = mesh.edges[Int(hi) * 2]
            let v1 = mesh.edges[Int(hi) * 2 + 1]
            XCTAssertTrue(u0 != v0 && u0 != v1 && u1 != v0 && u1 != v1, "\(context): EE shared endpoint")
            XCTAssertTrue(seenEe.insert(Pair(a: lo, b: hi)).inserted, "\(context): duplicate EE")
        }
    }

    private func eePairSet(_ result: CollisionResult) -> Set<Pair> {
        Set(zip(result.ee0, result.ee1).map { Pair(a: min($0, $1), b: max($0, $1)) })
    }

    func testShortEdgeOrderedFaceMaskAndWingsAcrossTopKAndBudgets() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let queryRadius: Float = 0.0075
        let (mesh, basePos) = Self.makeShortEdgeSheets()

        let exactCfg = CollisionConfig(backend: .bvh8, queryRadius: queryRadius, bvhTopK: 8)
        let exactEngine = try FastCollisionEngine(device: device, mesh: mesh, config: exactCfg)

        for stTopK in [4, 8] {
            for (stride, fast) in [(1, false), (2, false), (6, true)] {
                let cfg = CollisionConfig(
                    backend: .stKnn,
                    queryRadius: queryRadius,
                    hashStride: stride,
                    fastBudget: fast,
                    stTopK: stTopK
                )
                let stEngine = try FastCollisionEngine(device: device, mesh: mesh, config: cfg)

                for step in 0..<4 {
                    var pos = basePos
                    let shift = Float(step) * 0.00025
                    let layer1Start = (mesh.vertexCount / 2) * 3
                    for idx in Swift.stride(from: layer1Start, to: pos.count, by: 3) {
                        pos[idx] += shift
                        pos[idx + 1] -= 0.5 * shift
                    }

                    let stRes = stEngine.detect(positions: pos)
                    let exRes = exactEngine.detect(positions: pos)
                    let ctx = "stTopK=\(stTopK) stride=\(stride) fast=\(fast) step=\(step)"
                    assertValidResult(stRes, mesh: mesh, context: ctx)
                    XCTAssertFalse(stRes.vtV.isEmpty, ctx)
                    XCTAssertFalse(stRes.ee0.isEmpty, ctx)

                    let stEe = eePairSet(stRes)
                    let exEe = eePairSet(exRes)
                    let overlap = stEe.intersection(exEe).count
                    XCTAssertGreaterThan(Double(overlap), 0.90 * Double(min(stEe.count, exEe.count)), ctx)
                }
            }
        }
    }

    func testNonCompact32BitAdjacencyAndPartialFaceEdges() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let queryRadius: Float = 0.0075

        // 1) Non-compact (>32,767 index delta) 32-bit loadAdj8Lo4 / loadAdj8Mid2 path across hash-build and hash-skip steps.
        let (nonCompactMesh, basePos) = Self.makeShortEdgeSheets(includeFarNonCompactSpan: true)
        for (stride, fast) in [(2, false), (6, true)] {
            let cfg = CollisionConfig(
                backend: .stKnn,
                queryRadius: queryRadius,
                hashStride: stride,
                fastBudget: fast,
                stTopK: 4
            )
            let engine = try FastCollisionEngine(device: device, mesh: nonCompactMesh, config: cfg)
            let sheetVerts = 2 * 7 * 7
            for step in 0..<4 {
                var pos = basePos
                let shift = Float(step) * 0.0002
                for v in (sheetVerts / 2)..<sheetVerts {
                    pos[v * 3] += shift
                }
                let res = engine.detect(positions: pos)
                assertValidResult(res, mesh: nonCompactMesh, context: "nonCompact stride=\(stride) step=\(step)")
                XCTAssertGreaterThan(res.ee0.count, 100, "nonCompact stride=\(stride) step=\(step)")
            }
        }

        // 2) Explicit edge subset leaving INVALID_ID slots inside packed_uint3 faceEdges[f].
        var partialPos: [Float] = [
            0.0, 0.0, 0.0,   0.006, 0.0, 0.0,   0.0, 0.006, 0.0,
            0.002, -0.002, 0.002,   0.002, 0.005, 0.002,   -0.003, 0.002, 0.002
        ]
        let partialFaces: [UInt32] = [0, 1, 2, 3, 4, 5]
        // Only register 1 edge per triangle so 2 of 3 faceEdges[f] entries are INVALID_ID.
        let partialEdges: [UInt32] = [0, 1, 3, 4]
        let partialMesh = CollisionMesh(restPositions: partialPos, faces: partialFaces, edges: partialEdges)
        let partialEngine = try FastCollisionEngine(
            device: device,
            mesh: partialMesh,
            config: CollisionConfig(backend: .stKnn, queryRadius: queryRadius, hashStride: 2)
        )
        for step in 0..<3 {
            partialPos[9] += Float(step) * 0.0001
            let res = partialEngine.detect(positions: partialPos)
            assertValidResult(res, mesh: partialMesh, context: "partialFaceEdges step=\(step)")
            XCTAssertEqual(eePairSet(res), [Pair(a: 0, b: 1)], "partialFaceEdges step=\(step)")
        }
    }
}
