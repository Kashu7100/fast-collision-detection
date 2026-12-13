import FastCollision
import Metal
import XCTest

final class MeshletRecoveryTests: XCTestCase {
    func testEmptyCacheRecoveryWithCallerOwnedCounters() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Every cross-patch pair is eligible at the last pre-crossing pose.
        // Each patch travels only 0.22r per step, 0.44r relative to the other patch.
        let r: Float = 0.008
        func frame(_ gap: Float) -> [Float] {
            let z = gap * r / 2
            return [0,0,-z, 0.004,0,-z, 0,0.004,-z,
                    0,0,z, 0.004,0,z, 0,0.004,z]
        }
        let mesh = CollisionMesh(restPositions: frame(1.04), faces: [0,1,2, 3,5,4])
        let config = CollisionConfig(backend: .meshletKnn, queryRadius: r,
                                     maxVtPairs: 64, maxEePairs: 64, meshletSpatialDiscovery: true)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            try XCTUnwrap(device.makeBuffer(length: bytes, options: .storageModeShared))
        }
        let shared = try buffer(16)
        let gaps: [Float] = [1.04, 1.04, 1.04, 1.04, 0.60, 0.16, 1.04, 0.60, 0.16]
        for mode in 0..<3 {
            engine.reset()
            for (step, gap) in gaps.enumerated() {
                let xyz = frame(gap)
                let pos = try buffer(xyz.count * 4)
                xyz.withUnsafeBytes { pos.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                let counters = try mode == 0 ? shared : buffer(16)
                let count = counters.contents().assumingMemoryBound(to: UInt32.self)
                let append = mode == 2
                let offset = append ? 2 : 0
                if mode != 0 { count[0] = 2; count[1] = 2 }
                let out = try (0..<4).map { _ in try buffer(64 * 4) }
                for b in out { memset(b.contents(), 0xFF, b.length) }
                let cmd = try XCTUnwrap(engine.queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder(dispatchType: .concurrent))
                // Clip the first arrival in append mode. Recovery cannot depend on readback.
                let limit = append && step == 4 ? offset : 64
                XCTAssertTrue(engine.encodeDetect(encoder: enc, positions: pos,
                    vtPairV: out[0], vtPairF: out[1], eePair0: out[2], eePair1: out[3],
                    counters: counters, maxVtPairs: limit, maxEePairs: limit, preserveCounters: append))
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                XCTAssertEqual(cmd.status, .completed)
                let expected = gap < 1 ? [6, 9] : [0, 0]
                for kind in 0..<2 {
                    XCTAssertEqual(Int(count[kind]), offset + expected[kind], "mode \(mode), step \(step)")
                    let a = out[2 * kind].contents().assumingMemoryBound(to: UInt32.self)
                    let b = out[2 * kind + 1].contents().assumingMemoryBound(to: UInt32.self)
                    var pairs = Set<UInt64>()
                    for i in 0..<64 {
                        if i < offset || i >= min(limit, offset + expected[kind]) {
                            XCTAssertEqual(a[i], UInt32.max)
                            XCTAssertEqual(b[i], UInt32.max)
                        } else {
                            XCTAssertLessThan(a[i], 6)
                            XCTAssertLessThan(b[i], kind == 0 ? 2 : 6)
                            if kind == 0 { XCTAssertNotEqual(a[i] / 3, b[i]) }
                            else { XCTAssertLessThan(a[i], 3); XCTAssertGreaterThanOrEqual(b[i], 3) }
                            pairs.insert((UInt64(a[i]) << 32) | UInt64(b[i]))
                        }
                    }
                    XCTAssertEqual(pairs.count, min(limit - offset, expected[kind]))
                }
            }
        }
    }

    func testNewApproachWhileAnotherContactRemainsActive() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let r: Float = 0.008
        func patch(_ gap: Float, at x: Float) -> [Float] {
            let z = gap * r / 2
            return [x,0,-z, x+0.004,0,-z, x,0.004,-z,
                    x,0,z, x+0.004,0,z, x,0.004,z]
        }
        let localFaces: [UInt32] = [0,1,2, 3,5,4]
        let faces = localFaces + localFaces.map { $0 + 6 }
        // Swap the two patches to exercise anchors on either component.
        for activeFirst in [false, true] {
            func frame(_ gap: Float) -> [Float] {
                patch(activeFirst ? 0.3 : gap, at: 0) + patch(activeFirst ? gap : 0.3, at: 0.1)
            }
            let mesh = CollisionMesh(restPositions: frame(1.04), faces: faces)
            let engine = try FastCollisionEngine(device: device, mesh: mesh,
                config: CollisionConfig(backend: .meshletKnn, queryRadius: r, meshletSpatialDiscovery: true))
            for gap: Float in [1.04, 1.04, 1.04, 1.04, 0.60, 0.16, 1.04, 0.60, 0.16] {
                let pairs = engine.detect(positions: frame(gap))
                XCTAssertEqual(pairs.vtV.count, gap < 1 ? 12 : 6)
                XCTAssertEqual(pairs.ee0.count, gap < 1 ? 18 : 9)
                let moving = activeFirst ? 1 : 0
                XCTAssertEqual(pairs.vtV.filter { Int($0) / 6 == moving }.count, gap < 1 ? 6 : 0)
                XCTAssertEqual(pairs.ee0.filter { Int($0) / 6 == moving }.count, gap < 1 ? 9 : 0)
            }
        }
    }
}
