import FastCollision
import Metal
import XCTest
@testable import fcd_bench

final class MeshletEdgeRankingTests: XCTestCase {
    // A sliding fold puts a fan vertex about 19 nm from edge (0,1).
    // Two incident edges pass slightly closer through their interiors.
    func testSlidingFold() throws {
        try checkFan([
            -0.00080404786, 0.0042478056, -0.16592179,
            -0.012657793,   0.0042595332, -0.16592179,
            -0.00080404786, 0.0042478056, -0.18592179,
            -0.009305818,   0.0042561982, -0.16592179,
            -0.009305818,   0.0042019174, -0.16927375,
            -0.005953879,   0.0041977596, -0.16927375,
            -0.005953879,   0.0042531793, -0.16592179,
            -0.012657793,   0.0043127127, -0.16256984,
            -0.009305818,   0.0043106400, -0.16256984
        ], faces: [0,1,2, 3,4,5, 3,5,6, 3,7,8], target: (3,7), radius: 0.0075)
    }

    // Rotated Crossing has several candidates within 528 nm of the query.
    func testRotatedCrossing() throws {
        try checkFan([
            -0.102204882,   0.0079652667,   -0.214794353,
            -0.0973801091,  0.0119518489,   -0.212492689,
            -0.102204882,  -0.0420347333,   -0.214794353,
            -0.102170721,   0.0112690106,   -0.220584929,
            -0.0975254476,  0.0154110491,   -0.218193531,
            -0.102204509,   0.00796493888,  -0.214794531,
            -0.0975576267,  0.0121055841,   -0.212403938,
            -0.106919266,   0.000549741089, -0.21137768,
            -0.102250569,   0.00467149168,  -0.208997995
        ], faces: [0,1,2, 5,3,4, 5,4,6, 5,7,8], target: (3,5), radius: 0.005)
    }

    private func checkFan(_ pose: [Float], faces: [UInt32], target: (UInt32, UInt32), radius: Float) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        for order in 0..<4 {
            // Change endpoint order without changing either surface.
            func renumber(_ id: UInt32) -> UInt32 {
                if order & 1 != 0 && id < 2 { return 1 - id }
                if order & 2 != 0 && id == target.0 { return target.1 }
                if order & 2 != 0 && id == target.1 { return target.0 }
                return id
            }
            var frame = pose
            for i in 0..<pose.count {
                frame[i] = pose[3 * Int(renumber(UInt32(i / 3))) + i % 3]
            }
            let mesh = CollisionMesh(restPositions: frame, faces: faces.map(renumber))
            let owner = try XCTUnwrap((0..<mesh.edgeCount).first {
                mesh.edges[2 * $0] == 0 && mesh.edges[2 * $0 + 1] == 1
            })
            let ref = ExactCpuOracle.evaluate(mesh: mesh, pos: frame, queryRadius: radius, topK: 4)
            let groups = ref.eeTopKGroups.filter { $0.members.first.map { $0 >> 32 == UInt64(owner) } == true }
            XCTAssertEqual(groups.reduce(0) { $0 + $1.slots }, 4)
            let engine = try FastCollisionEngine(device: device, mesh: mesh,
                config: CollisionConfig(backend: .meshletKnn, queryRadius: radius, meshletSpatialDiscovery: true))
            for _ in 0..<2 {
                let result = engine.detect(positions: frame)
                let pairs = Set(zip(result.ee0, result.ee1).map { ExactCpuOracle.packKey($0.0, $0.1) })
                for group in groups {
                    XCTAssertGreaterThanOrEqual(group.members.filter(pairs.contains).count, group.slots,
                                                "Endpoint order \(order)")
                }
            }
        }
    }
}
