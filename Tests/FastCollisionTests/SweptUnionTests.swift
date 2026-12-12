import FastCollision
import Metal
import XCTest

final class SweptUnionTests: XCTestCase {
    private func keys(_ a: [UInt32], _ b: [UInt32]) -> Set<UInt64> {
        Set(zip(a, b).map { UInt64($0.0) << 32 | UInt64($0.1) })
    }

    func testSweptUnionAndExplicitLimits() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Binary fractions keep the CPU-constructed prediction identical to the GPU's.
        let n = 16
        var rest = [Float](), faces = [UInt32]()
        for layer in 0..<2 {
            for y in 0..<n {
                for x in 0..<n {
                    rest += [Float(x) / 128, Float(y) / 128, Float(layer) / 256]
                }
            }
            for y in 0..<n-1 {
                for x in 0..<n-1 {
                    let a = UInt32(layer*n*n + y*n + x), c = a + UInt32(n)
                    faces += [a, a+1, c, c, a+1, c+1]
                }
            }
        }
        let mesh = CollisionMesh(restPositions: rest, faces: faces)
        var moved = rest
        for v in 0..<mesh.vertexCount {
            moved[3*v+2] += 0.125
            moved[3*v] += v < n*n ? 0.015625 : -0.015625
        }
        func predicted(_ scale: Float) -> [Float] {
            zip(moved, rest).map { $0.0 + scale * ($0.0 - $0.1) }
        }
        let radius: Float = 0.03125
        let exact = try FastCollisionEngine(device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: radius, bvhStride: 1, bvhTopK: 8))
        // The first swept query uses the previous detection's warm-start slots.
        // The corrective endpoint query searches with warm start disabled.
        _ = exact.detect(positions: rest)
        let midpoint = exact.detect(positions: predicted(0.25))
        exact.reset()
        let endpoint = exact.detect(positions: predicted(0.5))
        let vt = keys(midpoint.vtV, midpoint.vtF).union(keys(endpoint.vtV, endpoint.vtF))
        let ee = keys(midpoint.ee0, midpoint.ee1).union(keys(endpoint.ee0, endpoint.ee1))
        func engine(_ maxVT: Int = 0, _ maxEE: Int = 0) throws -> FastCollisionEngine {
            try FastCollisionEngine(device: device, mesh: mesh,
                config: CollisionConfig(backend: .bvh8, queryRadius: radius, maxVtPairs: maxVT,
                                        maxEePairs: maxEE, bvhStride: 2))
        }
        func advance(_ engine: FastCollisionEngine) {
            _ = engine.detect(positions: rest)
            _ = engine.detect(positions: moved)
        }
        let auto = try engine()
        XCTAssertTrue(vt.count > auto.maxVtPairs || ee.count > auto.maxEePairs)
        advance(auto)
        // The pointer API retains its published limits, including a count-only call.
        let raw = moved.withUnsafeBufferPointer {
            auto.detectRaw(positionsPtr: $0.baseAddress!, queryRadius: radius,
                           outVtV: nil, outVtF: nil, outEe0: nil, outEe1: nil)
        }
        XCTAssertEqual(raw.vtCount, min(vt.count, auto.maxVtPairs))
        XCTAssertEqual(raw.eeCount, min(ee.count, auto.maxEePairs))
        let full = auto.detect(positions: moved)  // reused frame, same GPU output
        XCTAssertTrue(keys(full.vtV, full.vtF) == vt)
        XCTAssertTrue(keys(full.ee0, full.ee1) == ee)
        XCTAssertEqual(full.vtV.count, vt.count)
        XCTAssertEqual(full.ee0.count, ee.count)
        let gpu = try engine()
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            try XCTUnwrap(device.makeBuffer(length: bytes, options: .storageModeShared))
        }
        let pos = try buffer(rest.count * 4), counters = try buffer(16)
        let vtBuffers = try (0..<2).map { _ in try buffer(gpu.resultVtCapacity * 4) }
        let eeBuffers = try (0..<2).map { _ in try buffer(gpu.resultEeCapacity * 4) }
        for frame in [rest, moved, moved] {
            frame.withUnsafeBytes { pos.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let cmd = try XCTUnwrap(gpu.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder(dispatchType: .concurrent))
            gpu.encodeDetect(encoder: enc, positions: pos, queryRadius: radius,
                             vtPairV: vtBuffers[0], vtPairF: vtBuffers[1],
                             eePair0: eeBuffers[0], eePair1: eeBuffers[1], counters: counters)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertEqual(cmd.status, .completed)
        }
        let counts = counters.contents().assumingMemoryBound(to: UInt32.self)
        for (index, buffers, expected) in [(0, vtBuffers, vt), (1, eeBuffers, ee)] {
            let count = Int(counts[index])
            XCTAssertEqual(count, expected.count)
            guard count <= buffers[0].length / 4 else { return }
            let ids = buffers.map { Array(UnsafeBufferPointer(
                start: $0.contents().assumingMemoryBound(to: UInt32.self), count: count)) }
            XCTAssertTrue(keys(ids[0], ids[1]) == expected)
        }

        let limited = try engine(31, 53)
        advance(limited)
        let small = limited.detect(positions: moved)
        XCTAssertEqual(small.vtV.count, 31)
        XCTAssertEqual(small.ee0.count, 53)
        XCTAssertTrue(keys(small.vtV, small.vtF).isSubset(of: vt))
        XCTAssertTrue(keys(small.ee0, small.ee1).isSubset(of: ee))
    }
}
