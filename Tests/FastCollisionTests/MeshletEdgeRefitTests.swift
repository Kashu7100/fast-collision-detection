import FastCollision
import Metal
import XCTest

final class MeshletEdgeRefitTests: XCTestCase {
    func testRefitReplacesOldPartnersAcrossBlockBoundary() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }

        // 258 edges leave only two lanes in the final 256-edge refit block.
        // Each pair of thin triangles has exactly four close edge interiors.
        let count = 43
        func pose(_ shift: Int, _ offset: Float) -> [Float] {
            var p = [Float]()
            for i in 0..<count {
                let x = Float(i) * 0.05
                let y = Float(i + shift) * 0.05
                p += [x - 0.0095, 0, 0, x + 0.0095, 0, 0, x - 0.0095, 0.0001, 0]
                p += [y, -0.0095, 0.0045, y, 0.0095, 0.0045, y + 0.0001, -0.0095, 0.0045]
            }
            return p.map { $0 + offset }
        }
        let mesh = CollisionMesh(restPositions: pose(0, 0), faces: (0..<(6 * count)).map(UInt32.init))
        XCTAssertEqual(mesh.edgeCount, 258)
        let bodies = (0..<(6 * count)).map { UInt32(($0 / 6) & 1) }
        var longEdges = [[UInt32]](repeating: [], count: count * 2)
        for e in 0..<mesh.edgeCount {
            let a = mesh.edges[e * 2], b = mesh.edges[e * 2 + 1]
            if a % 3 == 1 || b % 3 == 1 { longEdges[Int(a / 3)].append(UInt32(e)) }
        }
        func key(_ a: UInt32, _ b: UInt32) -> UInt64 {
            UInt64(min(a, b)) << 32 | UInt64(max(a, b))
        }
        for filter in [CollisionBodyFilter.all, .selfOnly, .externalOnly] {
            let config = CollisionConfig(backend: .meshletKnn, queryRadius: 0.01,
                                         meshletSpatialDiscovery: true, bodyFilter: filter)
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config, bodyIds: bodies)
            for (shift, offset) in [(0, Float(0)), (1, 0), (1, 64), (0, -64), (0, 0)] {
                var expected = Set<UInt64>()
                let same = shift == 0
                if filter == .all || filter == (same ? .selfOnly : .externalOnly) {
                    for i in 0..<(count - shift) {
                        for a in longEdges[2 * (i + shift)] {
                            for b in longEdges[2 * i + 1] { expected.insert(key(a, b)) }
                        }
                    }
                }
                let result = engine.detect(positions: pose(shift, offset))
                XCTAssertEqual(result.ee0.count, expected.count)
                XCTAssertEqual(Set(zip(result.ee0, result.ee1).map { key($0, $1) }), expected)
            }
        }
    }

    func testDiscoverySpansMultipleGroupsOf32Blocks() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Separate the two sets of triangles in ID order. Their partners are in
        // reverse order, so a lane's potential matches span several blocks.
        // 8,220 edges put 28 edges in the second group of 32 blocks.
        let count = 1370
        func pose(_ shift: Int) -> [Float] {
            var positions = [Float]()
            for vertical in [false, true] {
                for i in 0..<count {
                    let cell = vertical ? (count - 1 - i + shift) % count : i
                    let x = Float(cell % 37 - 18) * 0.045
                    let y = Float(cell / 37 - 18) * 0.045
                    if vertical {
                        positions += [x, y - 0.0095, 0.0045, x, y + 0.0095, 0.0045, x + 0.0001, y - 0.0095, 0.0045]
                    } else {
                        positions += [x - 0.0095, y, 0, x + 0.0095, y, 0, x - 0.0095, y + 0.0001, 0]
                    }
                }
            }
            return positions
        }
        let mesh = CollisionMesh(restPositions: pose(0), faces: (0..<(count * 6)).map(UInt32.init))
        XCTAssertEqual(mesh.edgeCount, 8220)
        let config = CollisionConfig(backend: .meshletKnn, queryRadius: 0.01, meshletSpatialDiscovery: true)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        for shift in [0, 1, 683, 0] {
            let result = engine.detect(positions: pose(shift))
            var unique = Set<UInt64>()
            for (a, b) in zip(result.ee0, result.ee1) {
                // Two long edges on each triangle yield exactly four pairs.
                let i = Int(mesh.edges[2 * Int(a)] / 3)
                let j = Int(mesh.edges[2 * Int(b)] / 3) - count
                XCTAssertTrue((0..<count).contains(i) && (0..<count).contains(j))
                XCTAssertEqual(i, (count - 1 - j + shift) % count)
                for e in [a, b] {
                    let k = 2 * Int(e)
                    XCTAssertTrue(mesh.edges[k] % 3 == 1 || mesh.edges[k + 1] % 3 == 1)
                }
                unique.insert(UInt64(a) << 32 | UInt64(b))
            }
            XCTAssertEqual(unique.count, count * 4)
            XCTAssertEqual(result.ee0.count, unique.count)
        }
    }
}
