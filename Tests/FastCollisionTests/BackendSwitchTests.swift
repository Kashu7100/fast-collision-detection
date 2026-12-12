import FastCollision
import Metal
import XCTest

final class BackendSwitchTests: XCTestCase {
    func testSwitchingToBVHBuildsTheTreeAndUsesTheRequestedTopK() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Each triangle contributes one edge crossing the probe at a different height.
        var positions: [Float] = []
        var faces: [UInt32] = []
        for height in 1...6 {
            let v = UInt32(positions.count / 3)
            let z = Float(height) * 0.001
            positions += [0, -2, z, 0, 2, z, 10, 2, z]
            faces += [v, v + 1, v + 2]
        }
        let probe = UInt32(positions.count / 3)
        positions += [-1, 0, 0, 1, 0, 0, 1, -5, 0]
        faces.insert(contentsOf: [probe, probe + 1, probe + 2], at: 0)
        let mesh = CollisionMesh(restPositions: positions, faces: faces)

        for k in [4, 8, 4] {
            let config = CollisionConfig(backend: .stKnn, queryRadius: 0.01, maxVtPairs: 256, maxEePairs: 256, bvhTopK: k)
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            for initialBackend: CollisionBackend in [.stKnn, .gridHash] {
                engine.config.backend = initialBackend
                _ = engine.detect(positions: positions)
                engine.reset()
                engine.config.backend = .bvh8
                let result = engine.detect(positions: positions)
                // The probe is edge zero. Its expected partners are the vertical edges.
                let partners = zip(result.ee0, result.ee1).compactMap { a, b in a == 0 ? b : nil }
                let expected = (0..<min(k, 6)).map { UInt32(3 + 3 * $0) }
                XCTAssertEqual(partners.sorted(), expected)
            }
        }
    }

    func testSwitchingToMeshletKnnBuildsLazilyAndHandlesRadiusChange() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Two parallel triangles separated by 4mm: vertex 3 sits directly over face 0, and edges cross.
        let positions: [Float] = [
            0.000, 0.000, 0.000,   0.040, 0.000, 0.000,   0.000, 0.040, 0.000,
            0.005, 0.005, 0.004,   0.045, 0.005, 0.004,   0.005, 0.045, 0.004,
        ]
        let faces: [UInt32] = [0, 1, 2, 3, 4, 5]
        let mesh = CollisionMesh(restPositions: positions, faces: faces)

        let config = CollisionConfig(backend: .stKnn, queryRadius: 0.003, maxVtPairs: 64, maxEePairs: 64)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        for initialBackend: CollisionBackend in [.stKnn, .gridHash] {
            engine.config.backend = initialBackend
            _ = engine.detect(positions: positions)
            engine.reset()
            engine.config.backend = .meshletKnn

            // At 3mm radius, the 4mm-separated triangles have no contacts.
            let miss = engine.detect(positions: positions, queryRadius: 0.003)
            XCTAssertTrue(miss.vtV.isEmpty)
            XCTAssertTrue(miss.ee0.isEmpty)

            // At 7.5mm both VT and EE contacts appear, on the discovery step and the following reuse step.
            for _ in 0..<2 {
                let hit = engine.detect(positions: positions, queryRadius: 0.0075)
                XCTAssertTrue(zip(hit.vtV, hit.vtF).contains { $0 == 3 && $1 == 0 })
                XCTAssertFalse(hit.ee0.isEmpty)
            }
        }
    }
}
