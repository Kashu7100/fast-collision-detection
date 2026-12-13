import FastCollision
import Metal
import XCTest

final class Bvh8SiblingLeafTests: XCTestCase {
    func testNearestPartnersAcrossSiblingGroupsAndWarmStarts() throws {
        // More than 64 primitives forces a return to a higher level of the tree.
        try checkPartners(targets: 73, k: 4, radius: 0.0075, origin: 0)
        try checkPartners(targets: 73, k: 8, radius: 0.0075, origin: 64)
    }

    func testSingleValidSlotInLastLeafWithSmallRadius() throws {
        // The owner and eight targets fill one leaf plus one slot. Exercise
        // both world and relative-coordinate box tests on the partial leaf.
        try checkPartners(targets: 8, k: 8, radius: 0.003, origin: 0)
        try checkPartners(targets: 8, k: 8, radius: 0.003, origin: 64)
    }

    func testFourthTiedPartnerComesFromHighestPendingSibling() throws {
        // Each component has one face and one edge, so IDs 0...7 share the
        // first leaf. Three targets tie there and one ties in each sibling.
        // After leaf 0 the original traversal visits leaves 3, 2, 1.
        let tied = [1, 2, 3, 8, 16, 24]
        let positions = pose(targets: 24, origin: 0) { tied.contains($0) ? 1.0 / 512 : 0.125 }
        let detector = try engine(positions, k: 4, radius: 0.0075)
        let result = detector.detect(positions: positions)
        assertPartners(result, [1, 2, 3, 24])
    }

    // Vertex 0 projects inside every target. Edge 0 crosses each target's
    // first edge in projection. With disjoint vertices, both distances are
    // exactly the height of that target, even after translation.
    private func pose(targets: Int, origin: Float, height: (Int) -> Float) -> [Float] {
        var p: [Float] = [0, 0, 0, 0.0625, 0, 0, 0, -0.0625, 0]
        for id in 1...targets {
            let z = height(id)
            p += [0.03125, -0.0625, z, 0.03125, 0.0625, z, -0.0625, 0, z]
        }
        return p.map { $0 + origin }
    }

    private func engine(_ rest: [Float], k: Int, radius: Float) throws -> FastCollisionEngine {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let faces = (0..<(rest.count / 3)).map(UInt32.init)
        var edges = [UInt32]()
        for i in stride(from: 0, to: faces.count, by: 3) {
            edges += [faces[i], faces[i + 1]]
        }
        let mesh = CollisionMesh(restPositions: rest, faces: faces, edges: edges)
        let config = CollisionConfig(backend: .bvh8, queryRadius: radius, bvhTopK: k)
        return try FastCollisionEngine(device: device, mesh: mesh, config: config)
    }

    private func assertPartners(_ result: CollisionResult, _ expected: [Int], _ context: String = "",
                                file: StaticString = #filePath, line: UInt = #line) {
        let vt = zip(result.vtV, result.vtF).filter { $0.0 == 0 }.map { Int($0.1) }
        let ee = zip(result.ee0, result.ee1).filter { $0.0 == 0 }.map { Int($0.1) }
        XCTAssertEqual(vt.sorted(), expected, "VT \(context)", file: file, line: line)
        XCTAssertEqual(ee.sorted(), expected, "EE \(context)", file: file, line: line)
    }

    private func checkPartners(targets: Int, k: Int, radius: Float, origin: Float) throws {
        // Permute heights across leaves and rotate ranks to replace warm winners.
        func rank(_ id: Int, _ phase: Int) -> Int { (17 * id + phase) % targets }
        func frame(_ phase: Int) -> [Float] {
            pose(targets: targets, origin: origin) { Float(rank($0, phase) + 1) / 32768 }
        }
        let detector = try engine(frame(0), k: k, radius: radius)
        for phase in [0, 0, 1, targets / 2, 0] {
            let result = detector.detect(positions: frame(phase))
            let expected = (1...targets).filter { rank($0, phase) < k }
            assertPartners(result, expected, "phase \(phase), K=\(k), origin=\(origin)")
        }
    }
}
