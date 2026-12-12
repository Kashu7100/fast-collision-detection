@testable import FastCollision
import XCTest

/// `vertFace2` and `edgeAdj8` must describe the same physical neighbours however the caller numbers the
/// mesh: relabelling vertices, reordering faces, rotating face corners and reordering edges must give the
/// same tables once the IDs are mapped back.
final class AdjacencyOrderTests: XCTestCase {
    private struct Lcg {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state >> 33
        }
        mutating func shuffled(_ n: Int) -> [Int] {
            var p = Array(0..<n)
            for i in stride(from: n - 1, to: 0, by: -1) { p.swapAt(i, Int(next() % UInt64(i + 1))) }
            return p
        }
    }

    /// Two stacked row-major grids split along one diagonal (exact ties everywhere), optionally jittered.
    private func gridMesh(n: Int, jitter: Float, seed: UInt64) -> (positions: [Float], faces: [UInt32]) {
        var rng = Lcg(state: seed)
        var positions = [Float]()
        var faces = [UInt32]()
        for sheet in 0..<2 {
            for z in 0..<n {
                for x in 0..<n {
                    let jx = jitter * (Float(rng.next() % 1000) / 1000 - 0.5)
                    let jz = jitter * (Float(rng.next() % 1000) / 1000 - 0.5)
                    positions += [(Float(x) + jx) * 0.01, Float(sheet) * 0.004, (Float(z) + jz) * 0.01]
                }
            }
            for z in 0..<(n - 1) {
                for x in 0..<(n - 1) {
                    let a = UInt32(sheet * n * n + z * n + x)
                    let c = a + UInt32(n)
                    faces += [a, c, a + 1, a + 1, c, c + 1]
                }
            }
        }
        return (positions, faces)
    }

    /// Triangles around a hub (raised to a cone by `height`), every third rim vertex doubled by a copy at
    /// the same position that some triangles use instead (exact ties at the hub).
    private func fanMesh(n: Int, height: Float, copies: Bool) -> (positions: [Float], faces: [UInt32]) {
        var positions: [Float] = [0, height, 0]
        for i in 0..<n {
            let angle = 2 * Float.pi * Float(i) / Float(n)
            positions += [cos(angle), 0, sin(angle)]
        }
        var faces = [UInt32]()
        for i in 0..<n {
            var p = UInt32(i + 1), q = UInt32((i + 1) % n + 1)
            if copies && i % 3 == 0 {
                positions += Array(positions[(Int(q) * 3)..<(Int(q) * 3 + 3)])
                q = UInt32(positions.count / 3 - 1)
                if i % 2 == 0 { swap(&p, &q) }
            }
            faces += [0, p, q]
        }
        return (positions, faces)
    }

    /// UV sphere: the poles have one edge per segment, and the jumps along the meridians land on them.
    private func sphereMesh(rings: Int, segments: Int) -> (positions: [Float], faces: [UInt32]) {
        var positions: [Float] = [0, 1, 0]
        for r in 1..<rings {
            let theta = Float.pi * Float(r) / Float(rings)
            for k in 0..<segments {
                let phi = 2 * Float.pi * Float(k) / Float(segments)
                positions += [sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi)]
            }
        }
        positions += [0, -1, 0]
        func ring(_ r: Int, _ k: Int) -> UInt32 { UInt32(1 + (r - 1) * segments + k % segments) }
        var faces = [UInt32]()
        for k in 0..<segments { faces += [0, ring(1, k + 1), ring(1, k)] }
        for r in 1..<(rings - 1) {
            for k in 0..<segments {
                faces += [ring(r, k), ring(r, k + 1), ring(r + 1, k), ring(r, k + 1), ring(r + 1, k + 1), ring(r + 1, k)]
            }
        }
        for k in 0..<segments { faces += [ring(rings - 1, k), ring(rings - 1, k + 1), UInt32(positions.count / 3 - 1)] }
        return (positions, faces)
    }

    private func edgeKey(_ a: UInt32, _ b: UInt32) -> UInt64 { UInt64(min(a, b)) << 32 | UInt64(max(a, b)) }

    private func assertRelabelInvariant(positions: [Float], faces: [UInt32], seed: UInt64, explicitEdges: Bool,
                                        file: StaticString = #filePath, line: UInt = #line) {
        let reference = CollisionMesh(restPositions: positions, faces: faces)
        var rng = Lcg(state: seed)
        let vCount = positions.count / 3, fCount = faces.count / 3
        let newOfVertex = rng.shuffled(vCount)            // old vertex -> new vertex
        let oldOfFace = rng.shuffled(fCount)              // new face -> old face
        var positions2 = [Float](repeating: 0, count: positions.count)
        for v in 0..<vCount { for k in 0..<3 { positions2[newOfVertex[v] * 3 + k] = positions[v * 3 + k] } }
        var faces2 = [UInt32]()
        for f in oldOfFace {
            let r = Int(rng.next() % 3)                   // rotate corners, keep winding
            for k in 0..<3 { faces2.append(UInt32(newOfVertex[Int(faces[f * 3 + (k + r) % 3])])) }
        }
        var edges2: [UInt32]?
        if explicitEdges {
            var list = [UInt32]()
            for e in rng.shuffled(reference.edgeCount) {
                let a = UInt32(newOfVertex[Int(reference.edges[e * 2])])
                let b = UInt32(newOfVertex[Int(reference.edges[e * 2 + 1])])
                list += rng.next() % 2 == 0 ? [a, b] : [b, a]
            }
            edges2 = list
        }
        let relabelled = CollisionMesh(restPositions: positions2, faces: faces2, edges: edges2)
        XCTAssertEqual(relabelled.edgeCount, reference.edgeCount, file: file, line: line)

        var oldOfNewFace = [UInt32](repeating: UInt32.max, count: fCount)
        for (newF, oldF) in oldOfFace.enumerated() { oldOfNewFace[newF] = UInt32(oldF) }
        var oldVertexOfNew = [Int](repeating: 0, count: vCount)
        for v in 0..<vCount { oldVertexOfNew[newOfVertex[v]] = v }
        var oldEdgeOfKey = [UInt64: UInt32]()
        for e in 0..<reference.edgeCount {
            oldEdgeOfKey[edgeKey(reference.edges[e * 2], reference.edges[e * 2 + 1])] = UInt32(e)
        }
        func oldEdge(_ newE: UInt32) -> UInt32 {
            if newE == UInt32.max { return newE }
            let a = UInt32(oldVertexOfNew[Int(relabelled.edges[Int(newE) * 2])])
            let b = UInt32(oldVertexOfNew[Int(relabelled.edges[Int(newE) * 2 + 1])])
            return oldEdgeOfKey[edgeKey(a, b)] ?? UInt32.max - 1
        }

        var vfMismatch = 0
        for v in 0..<vCount {
            for k in 0..<2 {
                let f = relabelled.vertFace2[newOfVertex[v] * 2 + k]
                if (f == UInt32.max ? f : oldOfNewFace[Int(f)]) != reference.vertFace2[v * 2 + k] { vfMismatch += 1 }
            }
        }
        XCTAssertEqual(vfMismatch, 0, "vertFace2 entries that changed under relabelling", file: file, line: line)

        var newEdgeOfOld = [Int](repeating: -1, count: reference.edgeCount)
        for e in 0..<relabelled.edgeCount { newEdgeOfOld[Int(oldEdge(UInt32(e)))] = e }
        var adjMismatch = 0
        for e in 0..<reference.edgeCount {
            for k in 0..<8 where oldEdge(relabelled.edgeAdj8[newEdgeOfOld[e] * 8 + k]) != reference.edgeAdj8[e * 8 + k] {
                adjMismatch += 1
            }
        }
        XCTAssertEqual(adjMismatch, 0, "edgeAdj8 slots that changed under relabelling", file: file, line: line)
    }

    func testTablesIgnoreLabellingOnRegularGrid() {
        let mesh = gridMesh(n: 12, jitter: 0, seed: 1)
        assertRelabelInvariant(positions: mesh.positions, faces: mesh.faces, seed: 7, explicitEdges: false)
        assertRelabelInvariant(positions: mesh.positions, faces: mesh.faces, seed: 8, explicitEdges: true)
    }

    func testTablesIgnoreLabellingOnJitteredGrid() {
        let mesh = gridMesh(n: 12, jitter: 0.4, seed: 3)
        assertRelabelInvariant(positions: mesh.positions, faces: mesh.faces, seed: 9, explicitEdges: false)
        assertRelabelInvariant(positions: mesh.positions, faces: mesh.faces, seed: 10, explicitEdges: true)
    }

    func testTablesIgnoreLabellingAroundAHighValenceHub() {
        let mesh = fanMesh(n: 72, height: 0.3, copies: false)
        assertRelabelInvariant(positions: mesh.positions, faces: mesh.faces, seed: 11, explicitEdges: false)
        assertRelabelInvariant(positions: mesh.positions, faces: mesh.faces, seed: 12, explicitEdges: true)
    }

    /// Vertices with many edges are searched outwards from each query direction instead of scanned in
    /// full. Both must give the same table, ties included.
    func testHighValenceSearchMatchesFullScan() {
        let meshes = [fanMesh(n: 96, height: 0, copies: false), fanMesh(n: 80, height: 0.4, copies: true),
                      sphereMesh(rings: 10, segments: 48), gridMesh(n: 10, jitter: 0.3, seed: 4)]
        for (i, mesh) in meshes.enumerated() {
            for explicitEdges in [false, true] {
                var edges: [UInt32]?
                if explicitEdges {
                    // Repeat four edges, reversed.
                    let reference = CollisionMesh(restPositions: mesh.positions, faces: mesh.faces)
                    edges = reference.edges + reference.edges[0..<8].reversed()
                }
                let m = CollisionMesh(restPositions: mesh.positions, faces: mesh.faces, edges: edges)
                for wideDegree in [1, Int.max] {
                    let table = CollisionMesh.buildEdgeAdj8(
                        restPositions: m.restPositions, faces: m.faces, edges: m.edges, faceEdges: m.faceEdges,
                        vertexCount: m.vertexCount, edgesMayRepeat: explicitEdges, wideDegree: wideDegree
                    )
                    XCTAssertEqual(table, m.edgeAdj8, "mesh \(i), explicit edges \(explicitEdges), wideDegree \(wideDegree)")
                }
            }
        }
    }

    func testEdgeAdjacencyShape() {
        let (positions, faces) = gridMesh(n: 9, jitter: 0.3, seed: 5)
        let mesh = CollisionMesh(restPositions: positions, faces: faces)
        func touches(_ edge: UInt32, _ v: UInt32) -> Bool { mesh.edges[Int(edge) * 2] == v || mesh.edges[Int(edge) * 2 + 1] == v }
        for e in 0..<mesh.edgeCount {
            let a = mesh.edges[e * 2], b = mesh.edges[e * 2 + 1]
            let slots = Array(mesh.edgeAdj8[(e * 8)..<(e * 8 + 8)])
            let direct = slots[0..<6].prefix { $0 != UInt32.max }
            XCTAssertTrue(slots[direct.count..<6].allSatisfy { $0 == UInt32.max }, "slots 0-5 are packed")
            XCTAssertFalse(slots.contains(UInt32(e)))
            XCTAssertEqual(Set(slots.filter { $0 != UInt32.max }).count, slots.filter { $0 != UInt32.max }.count)
            for ne in direct {
                XCTAssertTrue(touches(ne, a) != touches(ne, b), "direct neighbours share exactly one endpoint")
            }
            for ne in slots[6..<8] where ne != UInt32.max {
                XCTAssertFalse(touches(ne, a) || touches(ne, b), "jumps are two hops away")
            }
            // An interior edge reaches both sides: both endpoints contribute direct neighbours.
            XCTAssertTrue(direct.contains { touches($0, a) } && direct.contains { touches($0, b) })
        }
        for v in 0..<mesh.vertexCount {
            let f0 = mesh.vertFace2[v * 2], f1 = mesh.vertFace2[v * 2 + 1]
            XCTAssertNotEqual(f0, UInt32.max)
            XCTAssertNotEqual(f0, f1)
            for f in [f0, f1] where f != UInt32.max {
                XCTAssertTrue((0..<3).contains { mesh.faces[Int(f) * 3 + $0] == UInt32(v) })
            }
        }
    }
}
