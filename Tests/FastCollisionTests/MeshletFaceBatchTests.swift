import FastCollision
import Metal
import XCTest

final class MeshletFaceBatchTests: XCTestCase {
    func testClosestFacesAfterMultipleCandidateFlushes() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Each target has independent vertices. Even at 32 vertices per
        // meshlet these targets exceed the 64-entry shared candidate list.
        // All projections of query vertex zero are inside the target faces.
        let n = 723
        func pose(reversed: Bool) -> [Float] {
            var p: [Float] = [0, 0, 0, -0.001, 0, 0, 0, -0.001, 0]
            for i in 0..<n {
                let z = 0.003 + Float(reversed ? n - 1 - i : i) * 0.00001
                p += [-0.003, -0.003, z, 0.003, -0.003, z, 0, 0.003, z]
            }
            return p
        }
        let mesh = CollisionMesh(restPositions: pose(reversed: false),
                                 faces: (0..<(3 * (n + 1))).map(UInt32.init))
        let bodies = [UInt32](repeating: 0, count: 3) + [UInt32](repeating: 1, count: 3 * n)
        for k in [4, 8] {
            for filter in [CollisionBodyFilter.all, .externalOnly, .selfOnly] {
                let config = CollisionConfig(backend: .meshletKnn, queryRadius: 0.015,
                                             stTopK: k, bodyFilter: filter)
                let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config, bodyIds: bodies)
                for reversed in [false, true] {
                    engine.reset()
                    let result = engine.detect(positions: pose(reversed: reversed))
                    let hits = zip(result.vtV, result.vtF).filter { $0.0 == 0 }.map { Int($0.1) }.sorted()
                    let expected = reversed ? Array((n - k + 1)...n) : Array(1...k)
                    XCTAssertEqual(hits, filter == .selfOnly ? [] : expected)
                }
            }
        }
    }
}
