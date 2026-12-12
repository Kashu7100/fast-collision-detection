import FastCollision
import Metal
import XCTest

final class HashStrideSwitchTests: XCTestCase {
    /// A CFL-triggered refresh leaves a flag behind on the GPU. Lowering `hashStride` to 0 afterwards
    /// must still give a hash-free detector: a contact that only the hash could seed stays unseen.
    func testDisablingTheHashAfterACflRefreshKeepsItDisabled() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // One triangle and one free vertex above its centre.
        func frame(shift: Float, height: Float) -> [Float] {
            [shift - 0.008, -0.008, 0, shift + 0.008, -0.008, 0, shift, 0.008, 0, shift, 0, height]
        }
        let mesh = CollisionMesh(restPositions: frame(shift: 0, height: 0.02), faces: [0, 1, 2])
        let config = CollisionConfig(backend: .stKnn, queryRadius: 0.0075, hashStride: 2)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)

        XCTAssertTrue(engine.detect(positions: frame(shift: 0, height: 0.02)).vtV.isEmpty)
        // Step 1 skips the hash, but the 8 cm jump trips the CFL check and refreshes it.
        XCTAssertTrue(engine.detect(positions: frame(shift: 0.08, height: 0.02)).vtV.isEmpty)

        engine.config.hashStride = 0
        // The vertex is now 4 mm above the face, in a cell nothing has been hashed into.
        let result = engine.detect(positions: frame(shift: 0.70, height: 0.004))
        XCTAssertTrue(result.vtV.isEmpty, "hash-free mode reported a contact that only the hash could seed")

        // With the hash back on, the same contact is found.
        engine.config.hashStride = 1
        XCTAssertEqual(engine.detect(positions: frame(shift: 0.70, height: 0.004)).vtV, [3])
    }

    /// On the step after a build a long edge may probe that build's table once more. Lowering
    /// `hashStride` to 0 must drop the record of the build as well, so the old table stays unread.
    func testDisablingTheHashForgetsTheLastBuild() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // The quarter-point scene of scripts/test_owner_midpoint_probe.c: edge (3, 4) crosses edge
        // (0, 1) 0.7 mm away at its quarter point, far from every corner, and two small triangles
        // beside vertex 0 fill the list of edge (0, 1). Only a probe of the face hash at that
        // quarter point, one cell away from the midpoint, proposes the pair.
        let origin = SIMD3<Float>(0.010, 0.005, 0.004)
        let b0 = SIMD3<Float>(0, -0.030, 0.031), b1 = SIMD3<Float>(0, 0.030, -0.029)
        let x = b0 + 0.25 * (b1 - b0) - SIMD3<Float>(0, 0, 0.001)
        let corners: [SIMD3<Float>] = [
            b0, b1, SIMD3(0, 0.060, 0.061),
            x + SIMD3(-0.040, 0, 0), x + SIMD3(0.040, 0, 0), x + SIMD3(0, -0.020, 0),
            b0 + SIMD3(0.002, 0, 0), b0 + SIMD3(0.004, 0, 0), b0 + SIMD3(0.002, 0, 0.002),
            b0 + SIMD3(-0.002, 0, 0), b0 + SIMD3(-0.004, 0, 0), b0 + SIMD3(-0.002, 0, 0.002)
        ]
        let positions = corners.flatMap { corner -> [Float] in
            let p = corner + origin
            return [p.x, p.y, p.z]
        }
        let mesh = CollisionMesh(restPositions: positions, faces: (0..<12).map(UInt32.init))
        func edge(_ a: UInt32, _ b: UInt32) throws -> UInt32 {
            let index = (0..<mesh.edgeCount).first { mesh.edges[2 * $0] == a && mesh.edges[2 * $0 + 1] == b }
            return UInt32(try XCTUnwrap(index))
        }
        let owner = try edge(0, 1), other = try edge(3, 4)
        XCTAssertLessThan(owner, other)

        let config = CollisionConfig(backend: .stKnn, queryRadius: 0.0075, hashStride: 1)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        func crossingReported() -> Bool {
            let result = engine.detect(positions: positions)
            return zip(result.ee0, result.ee1).contains { $0 == owner && $1 == other }
        }

        // Step 0 builds the hash and probes the midpoint, which is in another cell.
        XCTAssertFalse(crossingReported())
        engine.config.hashStride = 0
        XCTAssertFalse(crossingReported(), "hash-free mode probed the table of an earlier build")
        XCTAssertFalse(crossingReported())

        // With the hash back on at stride 2, step 4 rebuilds it and step 5 probes the quarter points.
        engine.config.hashStride = 2
        XCTAssertFalse(crossingReported())
        XCTAssertFalse(crossingReported())
        XCTAssertTrue(crossingReported())
    }
}
