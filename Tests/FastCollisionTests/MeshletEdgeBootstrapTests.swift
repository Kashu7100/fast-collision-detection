import FastCollision
import Metal
import XCTest

final class MeshletEdgeBootstrapTests: XCTestCase {
    func testInteriorCrossingWithoutVertexSeedsAfterReset() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Thin perpendicular triangles. The nearest endpoint is more than
        // r from the other face, but the four long edge pairs pass at 0.45r.
        // All edges are shorter than 2r, so none has a virtual sample.
        let r: Float = 0.01
        let triangles: [UInt32] = [0, 1, 2, 3, 4, 5]
        func pose(_ offset: Float, gap: Float) -> [Float] {
            let vertices: [Float] = [
                -0.95, 0, 0, 0.95, 0, 0, -0.95, 0.01, 0,
                0, -0.95, gap, 0, 0.95, gap, 0.01, -0.95, gap
            ]
            return vertices.map { offset + $0 * r }
        }
        let mesh = CollisionMesh(restPositions: pose(0, gap: 2), faces: triangles)
        let engine = try FastCollisionEngine(device: device, mesh: mesh,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletSpatialDiscovery: true))
        func longEdges(through vertex: UInt32) -> [UInt32] {
            (0..<mesh.edgeCount).filter {
                mesh.edges[$0 * 2] == vertex || mesh.edges[$0 * 2 + 1] == vertex
            }.map { UInt32($0) }
        }
        func key(_ a: UInt32, _ b: UInt32) -> UInt64 {
            (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
        }
        let expected = Set(longEdges(through: 1).flatMap { a in longEdges(through: 4).map { key(a, $0) } })
        XCTAssertEqual(expected.count, 4)
        // Switching an already-high-recall engine must invalidate both its
        // pipeline choice and its temporal cache, even at the same radius.
        engine.config.meshletHighRecall = true
        for _ in 0..<2 {
            engine.config.meshletSpatialDiscovery = false
            let ordinary = engine.detect(positions: pose(0, gap: 0.45))
            XCTAssertTrue(ordinary.ee0.isEmpty)
            engine.config.meshletSpatialDiscovery = true
            let spatial = engine.detect(positions: pose(0, gap: 0.45))
            XCTAssertEqual(Set(zip(spatial.ee0, spatial.ee1).map { key($0, $1) }), expected)
        }
        for offset: Float in [0, 64, -64] {
            engine.reset()
            let result = engine.detect(positions: pose(offset, gap: 0.45))
            XCTAssertTrue(result.vtV.isEmpty)
            let actual = zip(result.ee0, result.ee1).map { key($0, $1) }
            XCTAssertEqual(actual.count, expected.count)
            XCTAssertEqual(Set(actual), expected)
            XCTAssertTrue(engine.detect(positions: pose(offset, gap: 2)).ee0.isEmpty)
        }
    }
}
