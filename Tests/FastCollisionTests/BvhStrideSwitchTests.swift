import FastCollision
import Metal
import XCTest
import simd

/// Two parallel 10x10 sheets with 1 cm cells, the upper one `gap` above the lower one and shifted
/// by (3, 4) mm plus `slide` along x.
private func twoSheets(gap: Float, slide: Float = 0) -> (positions: [Float], faces: [UInt32]) {
    let n = 10, h: Float = 0.01
    var positions: [Float] = []
    var faces: [UInt32] = []
    for layer in 0..<2 {
        let base = UInt32(positions.count / 3)
        for j in 0...n { for i in 0...n {
            positions += layer == 0
                ? [Float(i) * h, Float(j) * h, 0]
                : [Float(i) * h + 0.003 + slide, Float(j) * h + 0.004, gap]
        } }
        for j in 0..<n { for i in 0..<n {
            let a = base + UInt32(j * (n + 1) + i), b = a + 1, c = a + UInt32(n + 1), d = c + 1
            faces += [a, b, d, a, d, c]
        } }
    }
    return (positions, faces)
}

/// VT pairs, then EE pairs with the top bit of the first edge set, in a fixed order.
private func sortedPairs(_ r: CollisionResult) -> [SIMD2<UInt32>] {
    let vt = zip(r.vtV, r.vtF).map { SIMD2($0, $1) }
    let ee = zip(r.ee0, r.ee1).map { SIMD2($0 | 0x8000_0000, $1) }
    return (vt + ee).sorted { ($0.x, $0.y) < ($1.x, $1.y) }
}

final class BvhStrideSwitchTests: XCTestCase {
    /// Only the swept BVH8 refit, compiled for amortized strides, writes the extrapolated positions
    /// those queries read. Raising `bvhStride` after init must not make the query read positions
    /// nothing wrote (all zero, so every vertex was paired with faces near the origin).
    func testRaisingBvhStrideAfterInitKeepsContacts() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let scene = twoSheets(gap: 0.002)
        let mesh = CollisionMesh(restPositions: scene.positions, faces: scene.faces)
        let engine = try FastCollisionEngine(device: device, mesh: mesh,
                                             config: CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1))
        XCTAssertGreaterThan(engine.detect(positions: scene.positions).vtV.count, 0)
        engine.reset()
        engine.config.bvhStride = 2
        let result = engine.detect(positions: scene.positions)
        XCTAssertGreaterThan(result.vtV.count, 0)
        // Each face is a right triangle with 1 cm legs, so a partner within the radius has its
        // centroid within radius + 1 cm of the vertex.
        func point(_ i: UInt32) -> SIMD3<Float> {
            SIMD3(scene.positions[Int(i) * 3], scene.positions[Int(i) * 3 + 1], scene.positions[Int(i) * 3 + 2])
        }
        var far = 0
        for (v, f) in zip(result.vtV, result.vtF) {
            let c = (point(scene.faces[Int(f) * 3]) + point(scene.faces[Int(f) * 3 + 1]) + point(scene.faces[Int(f) * 3 + 2])) / 3
            if simd_distance(point(v), c) > 0.0075 + 0.01 { far += 1 }
        }
        XCTAssertEqual(far, 0, "pairs far outside the query radius at the real positions")
    }

    /// After `reset()`, a detector whose `bvhStride` was changed must report what a detector created
    /// with that stride (and the same Top-K) reports, on a moving scene where amortized detections
    /// query extrapolated positions.
    func testChangedBvhStrideMatchesADetectorCreatedWithIt() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // The upper sheet descends 1.5 mm and slides 3 mm per step.
        let frames = (0..<8).map { twoSheets(gap: 0.012 - 0.0015 * Float($0), slide: 0.003 * Float($0)).positions }
        let mesh = CollisionMesh(restPositions: frames[0], faces: twoSheets(gap: 0.012).faces)
        func makeEngine(stride: Int) throws -> FastCollisionEngine {
            try FastCollisionEngine(device: device, mesh: mesh,
                                    config: CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: stride, bvhTopK: 8))
        }
        func pairsPerStep(_ engine: FastCollisionEngine) -> [[SIMD2<UInt32>]] {
            frames.map { sortedPairs(engine.detect(positions: $0)) }
        }

        for strides in [[1, 2], [2, 1], [1, 2, 1]] {
            let switched = try makeEngine(stride: strides[0])
            for stride in strides {
                switched.config.bvhStride = stride
                switched.reset()
                let expected = pairsPerStep(try makeEngine(stride: stride))
                let got = pairsPerStep(switched)
                let differing = expected.indices.filter { got[$0] != expected[$0] }
                XCTAssertEqual(differing, [], "steps with other pairs, strides \(strides) now at \(stride)")
            }
        }
    }

    /// The BVH8 kernels keep the Top-K resolved at init (8 for stride 2). Lowering the stride before
    /// the first BVH8 detection must not size the BVH8 buffers for a smaller Top-K.
    func testLoweringBvhStrideBeforeTheFirstBvhDetectionKeepsTheTopK() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let scene = twoSheets(gap: 0.002)
        let mesh = CollisionMesh(restPositions: scene.positions, faces: scene.faces)
        let switched = try FastCollisionEngine(device: device, mesh: mesh,
                                               config: CollisionConfig(backend: .stKnn, queryRadius: 0.0075, bvhStride: 2))
        switched.config.bvhStride = 1
        switched.config.backend = .bvh8
        let reference = try FastCollisionEngine(device: device, mesh: mesh,
                                                config: CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1, bvhTopK: 8))
        for step in 0..<3 {
            let got = sortedPairs(switched.detect(positions: scene.positions))
            let expected = sortedPairs(reference.detect(positions: scene.positions))
            XCTAssertTrue(got == expected, "step \(step): \(got.count) pairs, expected \(expected.count)")
        }
    }
}
