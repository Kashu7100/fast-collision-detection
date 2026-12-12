import FastCollision
import Metal
import XCTest

final class EdgePruningTests: XCTestCase {
    func testPruningEmptyChildrenPreservesTheFourthTiedEdge() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let n = 17
        var positions = [Float]()
        var faces = [UInt32]()
        for sheet in 0..<2 {
            for z in 0..<n {
                for x in 0..<n {
                    positions += [(Float(x) / 16 - 0.5) * 0.07, Float(sheet) * 0.0045,
                                  (Float(z) / 16 - 0.5) * 0.07]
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
        let mesh = CollisionMesh(restPositions: positions, faces: faces)
        let config = CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1)
        let result = try FastCollisionEngine(device: device, mesh: mesh, config: config).detect(positions: positions)

        // The probe (350,366) can reach several tied edges on the upper sheet.
        // Dropping the first child and promoting the next-lowest child swaps
        // the last slot from edge (368,369) to (368,385).
        func endpoints(_ edge: UInt32) -> [UInt32] {
            let index = 2 * Int(edge)
            return [mesh.edges[index], mesh.edges[index + 1]].sorted()
        }
        let partners = zip(result.ee0, result.ee1).compactMap { a, b in
            endpoints(a) == [350, 366] ? endpoints(b) : nil
        }
        XCTAssertEqual(partners.count, 4)
        XCTAssertTrue(partners.contains([368, 369]))
        XCTAssertFalse(partners.contains([368, 385]))
    }

    func testRelativeEdgeBoundsFollowTwoMovingPatches() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Binary fractions keep the same separations at every tested translation.
        let patch: [Float] = [
            0, 0, 0, 0.25, 0, 0, 0, 0.25, 0,
            0.0625, -0.0625, 0.00390625, 0.0625, 0.1875, 0.00390625, 0.3125, 0.1875, 0.00390625
        ]
        func positions(_ a: Float, _ b: Float) -> [Float] {
            patch.map { $0 + a } + patch.map { $0 + b }
        }
        let rest = positions(0, 2)
        let mesh = CollisionMesh(restPositions: rest, faces: (0..<12).map(UInt32.init))
        let config = CollisionConfig(backend: .bvh8, queryRadius: 0.015625, bvhStride: 1)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        func pairs(_ a: [UInt32], _ b: [UInt32]) -> [UInt64] {
            zip(a, b).map { (UInt64($0.0) << 32) | UInt64($0.1) }.sorted()
        }
        let reference = engine.detect(positions: rest)
        let ee = pairs(reference.ee0, reference.ee1)
        let vt = pairs(reference.vtV, reference.vtF)
        XCTAssertFalse(ee.isEmpty)
        XCTAssertFalse(vt.isEmpty)
        for (a, b): (Float, Float) in [(64, 66), (256, -256), (-64, -62), (0, 2)] {
            let actual = engine.detect(positions: positions(a, b))
            XCTAssertEqual(pairs(actual.ee0, actual.ee1), ee)
            XCTAssertEqual(pairs(actual.vtV, actual.vtF), vt)
        }
    }
}
