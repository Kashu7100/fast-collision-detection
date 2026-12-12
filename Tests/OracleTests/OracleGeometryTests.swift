import XCTest
import FastCollision
@testable import fcd_bench

final class OracleGeometryTests: XCTestCase {
    func testCollapsedTriangleInEveryCornerOrder() {
        for gap: Float in [0.001, 0.004] {
            let rest: [Float] = [0,0,0, 0,0.01,0, 0.02,0,0, 0.008,0,gap]
            var frame = rest
            frame[4] = 0
            for face: [UInt32] in [[0,1,2], [0,2,1], [1,0,2], [1,2,0], [2,0,1], [2,1,0]] {
                let mesh = CollisionMesh(restPositions: rest, faces: face)
                let result = ExactCpuOracle.evaluate(mesh: mesh, pos: frame, queryRadius: 0.003)
                let key = ExactCpuOracle.packKey(3, 0)
                XCTAssertEqual(result.vtTopK.contains(key), gap < 0.003, "face \(face), gap \(gap)")
                XCTAssertEqual(result.vtCrit.contains(key), gap < 0.0015, "face \(face), gap \(gap)")
            }
        }
    }

    func testShallowCrossingIsInRadius() throws {
        let rise = Float(5 * tan(0.01 * Double.pi / 180))
        let frame: [Float] = [-5,0,0, 5,0,0, 0,0,-5, -5,-rise,0.001, 5,rise,0.001, 0,0,5.001]
        let mesh = CollisionMesh(restPositions: frame, faces: [0,1,2, 3,4,5])
        func edge(_ a: UInt32, _ b: UInt32) throws -> UInt32 {
            try UInt32(XCTUnwrap((0..<mesh.edgeCount).first {
                mesh.edges[2 * $0] == a && mesh.edges[2 * $0 + 1] == b
            }))
        }
        let i = try edge(0, 1), j = try edge(3, 4)
        let result = ExactCpuOracle.evaluate(mesh: mesh, pos: frame, queryRadius: 0.0011)
        XCTAssertTrue(result.eeTopK.contains(ExactCpuOracle.packKey(min(i, j), max(i, j))))
    }

    func testHighValenceNeighbourFacesAreLocal() {
        // A flat disc whose centre has 12 neighbours. Every face within range of the centre touches
        // it or a neighbour and lies 3.9 mm away, outside the crease radius.
        let n = 12
        let step = 2 * Float.pi / Float(n)
        var pos = [Float](repeating: 0, count: 3 * (1 + 2 * n))
        var faces = [UInt32]()
        for i in 0..<n {
            pos[3 * (1 + i)] = 0.004 * cos(Float(i) * step)
            pos[3 * (1 + i) + 2] = 0.004 * sin(Float(i) * step)
            pos[3 * (1 + n + i)] = 0.008 * cos((Float(i) + 0.5) * step)
            pos[3 * (1 + n + i) + 2] = 0.008 * sin((Float(i) + 0.5) * step)
            let r0 = UInt32(1 + i), r1 = UInt32(1 + (i + 1) % n)
            let o0 = UInt32(1 + n + i), o1 = UInt32(1 + n + (i + 1) % n)
            faces += [0, r0, r1, r0, o0, r1, r1, o0, o1]
        }
        let mesh = CollisionMesh(restPositions: pos, faces: faces)
        let result = ExactCpuOracle.evaluate(mesh: mesh, pos: pos, queryRadius: 0.0075)
        XCTAssertFalse(result.vtTopK.contains { $0 >> 32 == 0 })
    }

    func testFiniteSegmentDistances() {
        typealias V = SIMD3<Float>
        // Skew interiors at 0.01 degrees, an exterior line intersection, parallel overlap,
        // collinear separation, a segment collapsed to a point, and two points.
        let rise = Float(5 * tan(0.01 * Double.pi / 180))
        let cases: [(V, V, V, V, Float)] = [
            (V(-5,0,0), V(5,0,0), V(-5,-rise,0.001), V(5,rise,0.001), 0.001 * 0.001),
            (V(0,0,0), V(1,0,0), V(2,-1,1), V(2,1,1), 2),
            (V(0,0,0), V(2,0,0), V(1,1,0), V(3,1,0), 1),
            (V(0,0,0), V(1,0,0), V(3,0,0), V(4,0,0), 4),
            (V(1,2,0), V(1,2,0), V(0,0,0), V(2,0,0), 4),
            (V(0,0,0), V(0,0,0), V(1,2,2), V(1,2,2), 9),
        ]
        for (a, b, c, d, expected) in cases {
            for shift in [V.zero, V(64,0,0)] {
                for (p, q) in [(a,b), (b,a)] {
                    for (r, s) in [(c,d), (d,c)] {
                        for (v, w, x, y) in [(p,q,r,s), (r,s,p,q)] {
                            let actual = ExactCpuOracle.edgeDistSq(v+shift, w+shift, x+shift, y+shift)
                            XCTAssertEqual(actual, expected, accuracy: expected * 1e-6)
                        }
                    }
                }
            }
        }
    }
}
