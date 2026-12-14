import FastCollision
import Metal
import XCTest
import simd

/// Two parallel 10x10 sheets with 10 mm cells (> 7.5 mm query radius, so zero intra-sheet contacts
/// when separated) and an asymmetric in-plane offset `(3.1, 4.3) mm`.
private func separatedSheets(gap: Float, slide: Float = 0) -> (positions: [Float], faces: [UInt32]) {
    let n = 10
    let h: Float = 0.010
    var positions: [Float] = []
    var faces: [UInt32] = []
    for layer in 0..<2 {
        let base = UInt32(positions.count / 3)
        for j in 0...n {
            for i in 0...n {
                if layer == 0 {
                    positions += [Float(i) * h, Float(j) * h, 0]
                } else {
                    positions += [Float(i) * h + 0.0031 + slide, Float(j) * h + 0.0043, gap]
                }
            }
        }
        for j in 0..<n {
            for i in 0..<n {
                let a = base + UInt32(j * (n + 1) + i)
                let b = a + 1
                let c = a + UInt32(n + 1)
                let d = c + 1
                faces += [a, b, d, a, d, c]
            }
        }
    }
    return (positions, faces)
}

/// Two parallel 12x12 sheets with 5 mm cells (< 7.5 mm query radius, so 2-hop intra-sheet edges
/// at 5 mm compete with approaching cross-sheet critical contacts under rapid tangential sliding).
private func denseSlidingSheets(gap: Float, slide: Float) -> (positions: [Float], faces: [UInt32]) {
    let n = 12
    let h: Float = 0.005
    var positions: [Float] = []
    var faces: [UInt32] = []
    for layer in 0..<2 {
        let base = UInt32(positions.count / 3)
        for j in 0...n {
            for i in 0...n {
                if layer == 0 {
                    positions += [Float(i) * h, Float(j) * h, 0]
                } else {
                    positions += [Float(i) * h + 0.0013 + slide, Float(j) * h + 0.0019, gap]
                }
            }
        }
        for j in 0..<n {
            for i in 0..<n {
                let a = base + UInt32(j * (n + 1) + i)
                let b = a + 1
                let c = a + UInt32(n + 1)
                let d = c + 1
                faces += [a, b, d, a, d, c]
            }
        }
    }
    return (positions, faces)
}

private func canonicalPairSet(_ r: CollisionResult) -> (vt: Set<UInt64>, ee: Set<UInt64>) {
    var vt = Set<UInt64>()
    for (v, f) in zip(r.vtV, r.vtF) {
        vt.insert((UInt64(v) << 32) | UInt64(f))
    }
    var ee = Set<UInt64>()
    for (e0, e1) in zip(r.ee0, r.ee1) {
        let lo = min(e0, e1), hi = max(e0, e1)
        ee.insert((UInt64(lo) << 32) | UInt64(hi))
    }
    return (vt, ee)
}

final class BvhHighRecallTests: XCTestCase {
    /// Covers:
    /// 1. Odd-step nonlinear jump (> 0.25r error): Tier-2 refreshes via `bvh8_check_pred_cfl` while Tier-3 skips.
    /// 2. Stop-after-jump (`50 mm -> 2.2 mm -> 2.2 mm -> 2.2 mm`): Step 2 lookahead predicts `-21.7 mm`, so
    ///    Pass 2 current-pose union must retain 100% of the resting `2.2 mm` contacts on Step 2!
    /// 3. Dense sliding sheets: full-window lookahead covers 100% of exact Top-4 pairs at the end of the stride.
    func testOddStepJumpStopAfterJumpAndDenseSliding() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let rest = separatedSheets(gap: 0.050)
        let mesh = CollisionMesh(restPositions: rest.positions, faces: rest.faces)
        let qR: Float = 0.0075

        let exact = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: qR, bvhStride: 1, bvhTopK: 8)
        )
        let amort = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: qR, bvhStride: 2, bvhHighRecall: false)
        )
        let high = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: qR, bvhStride: 2, bvhHighRecall: true)
        )

        // Step 0 (even): sheets 50 mm apart (0 contacts).
        let f0 = separatedSheets(gap: 0.050, slide: 0.0).positions
        XCTAssertEqual(amort.detect(positions: f0).vtV.count, 0)
        XCTAssertEqual(high.detect(positions: f0).vtV.count, 0)

        // Step 1 (odd): sudden jump to 2.2 mm gap (> 0.25 * 7.5 mm = 1.875 mm prediction error).
        let f1 = separatedSheets(gap: 0.0022, slide: 0.0015).positions
        let exact1 = canonicalPairSet(exact.detect(positions: f1))
        let amort1 = amort.detect(positions: f1)
        let high1 = canonicalPairSet(high.detect(positions: f1))

        XCTAssertFalse(exact1.vt.isEmpty)
        XCTAssertFalse(exact1.ee.isEmpty)
        XCTAssertEqual(amort1.vtV.count, 0, "Tier-3 amortized BVH8 skips odd step 1")
        XCTAssertEqual(amort1.ee0.count, 0, "Tier-3 amortized BVH8 skips odd step 1")
        XCTAssertEqual(high1.vt, exact1.vt, "Tier-2 odd-step CFL refresh must match exact Top-8 VT")
        XCTAssertEqual(high1.ee, exact1.ee, "Tier-2 odd-step CFL refresh must match exact Top-8 EE")

        // Step 2 (even) & Step 3 (odd): sheets rest at 2.2 mm after the jump (`50 -> 2.2 -> 2.2 -> 2.2 mm`).
        // Even though lookahead from step 0 -> step 2 predicts -21.7 mm, Pass 2 current-pose union
        // must preserve 100% of exact1 contacts on step 2, and step 3 odd-step CFL settles cleanly!
        let high2 = canonicalPairSet(high.detect(positions: f1))
        XCTAssertTrue(exact1.vt.isSubset(of: high2.vt), "Step 2 current-pose union lost resting VT contacts")
        XCTAssertTrue(exact1.ee.isSubset(of: high2.ee), "Step 2 current-pose union lost resting EE contacts")
        let high3 = canonicalPairSet(high.detect(positions: f1))
        XCTAssertEqual(high3.vt, exact1.vt)
        XCTAssertEqual(high3.ee.count, exact1.ee.count)

        // Dense sliding sheets (h = 5 mm < qR = 7.5 mm) at constant tangential velocity (1.6 mm/step < 0.25r/step):
        // full-window lookahead predicts the odd-step pose with zero error, covering 100% of exact Top-4 contacts.
        let dense0 = denseSlidingSheets(gap: 0.0026, slide: 0.0)
        let denseMesh = CollisionMesh(restPositions: dense0.positions, faces: dense0.faces)
        let denseHigh = try FastCollisionEngine(
            device: device, mesh: denseMesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: qR, bvhStride: 2, bvhHighRecall: true)
        )
        let denseExactTop4 = try FastCollisionEngine(
            device: device, mesh: denseMesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: qR, bvhStride: 1)
        )
        for step in 0...5 {
            let p = denseSlidingSheets(gap: 0.0026, slide: 0.0016 * Float(step)).positions
            let got = canonicalPairSet(denseHigh.detect(positions: p))
            if step == 3 || step == 5 {
                let ref = canonicalPairSet(denseExactTop4.detect(positions: p))
                XCTAssertTrue(ref.vt.isSubset(of: got.vt), "Step \(step): full-window lookahead missed Top-4 VT pair")
                XCTAssertTrue(ref.ee.isSubset(of: got.ee), "Step \(step): full-window lookahead missed Top-4 EE pair")
            }
        }
    }

    /// Backend detours, dynamic query-radius increases, runtime `bvhHighRecall` toggles,
    /// zero-copy output buffer replacements, and `preserveCounters: true` must all stay valid.
    func testDetourRadiusIncreaseModeToggleAndZeroCopyBufferSwap() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let scene = separatedSheets(gap: 0.0060, slide: 0.001)
        let mesh = CollisionMesh(restPositions: scene.positions, faces: scene.faces)

        let engine = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: 0.0040, bvhStride: 2, bvhHighRecall: true)
        )
        // Step 0 at r = 4 mm (gap is 6 mm -> 0 contacts).
        XCTAssertEqual(engine.detect(positions: scene.positions, queryRadius: 0.0040).vtV.count, 0)

        // Step 1 (odd step) grows queryRadius to 7.5 mm: must immediately cold-refresh and find the 6 mm contacts.
        let r1 = canonicalPairSet(engine.detect(positions: scene.positions, queryRadius: 0.0075))
        let fresh6 = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1, bvhTopK: 8)
        )
        let expected6 = canonicalPairSet(fresh6.detect(positions: scene.positions, queryRadius: 0.0075))
        XCTAssertFalse(expected6.vt.isEmpty)
        XCTAssertEqual(r1.vt, expected6.vt)
        XCTAssertEqual(r1.ee, expected6.ee)

        // Detour through stKnn while sheets move closer, then return to bvh8 (high recall) on an arbitrary step.
        engine.config.backend = .stKnn
        let closer = separatedSheets(gap: 0.0025, slide: 0.004).positions
        _ = engine.detect(positions: closer, queryRadius: 0.0075)
        _ = engine.detect(positions: closer, queryRadius: 0.0075)
        _ = engine.detect(positions: closer, queryRadius: 0.0075)

        engine.config.backend = .bvh8
        let afterDetour = canonicalPairSet(engine.detect(positions: closer, queryRadius: 0.0075))
        let freshCloser = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1, bvhTopK: 8)
        )
        let freshTop4 = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1)
        )
        let expectedCloser = canonicalPairSet(freshCloser.detect(positions: closer, queryRadius: 0.0075))
        let expectedCloserTop4 = canonicalPairSet(freshTop4.detect(positions: closer, queryRadius: 0.0075))
        XCTAssertEqual(afterDetour.vt, expectedCloser.vt)
        XCTAssertEqual(afterDetour.ee.count, expectedCloser.ee.count)
        XCTAssertTrue(expectedCloserTop4.ee.isSubset(of: afterDetour.ee))

        // Toggling bvhHighRecall false -> true mid-stream without reset() must also recover cleanly.
        engine.config.bvhHighRecall = false
        let far = separatedSheets(gap: 0.050, slide: 0.0).positions
        _ = engine.detect(positions: far, queryRadius: 0.0075)
        engine.config.bvhHighRecall = true
        let shifted = separatedSheets(gap: 0.0023, slide: 0.0217).positions
        let toggled = canonicalPairSet(engine.detect(positions: shifted, queryRadius: 0.0075))
        let freshShifted = try FastCollisionEngine(
            device: device, mesh: mesh,
            config: CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1, bvhTopK: 8)
        )
        let expectedShifted = canonicalPairSet(freshShifted.detect(positions: shifted, queryRadius: 0.0075))
        let expectedShiftedTop4 = canonicalPairSet(
            try FastCollisionEngine(
                device: device, mesh: mesh,
                config: CollisionConfig(backend: .bvh8, queryRadius: 0.0075, bvhStride: 1)
            ).detect(positions: shifted, queryRadius: 0.0075)
        )
        XCTAssertEqual(toggled.vt, expectedShifted.vt)
        XCTAssertEqual(toggled.ee.count, expectedShifted.ee.count)
        XCTAssertTrue(expectedShiftedTop4.ee.isSubset(of: toggled.ee))

        // Zero-copy encodeDetect: replacing output buffers on a stationary odd step + preserveCounters: true.
        engine.reset()
        let queue = device.makeCommandQueue()!
        let posBuf = device.makeBuffer(bytes: closer, length: closer.count * 4, options: .storageModeShared)!
        let cap = 4096
        func makeOut() -> (MTLBuffer, MTLBuffer, MTLBuffer, MTLBuffer, MTLBuffer) {
            (
                device.makeBuffer(length: cap * 4, options: .storageModeShared)!,
                device.makeBuffer(length: cap * 4, options: .storageModeShared)!,
                device.makeBuffer(length: cap * 4, options: .storageModeShared)!,
                device.makeBuffer(length: cap * 4, options: .storageModeShared)!,
                device.makeBuffer(length: 16, options: .storageModeShared)!
            )
        }
        let outA = makeOut()
        let outB = makeOut()
        let cmd0 = queue.makeCommandBuffer()!
        let enc0 = cmd0.makeComputeCommandEncoder()!
        XCTAssertTrue(engine.encodeDetect(
            encoder: enc0, positions: posBuf, queryRadius: 0.0075,
            vtPairV: outA.0, vtPairF: outA.1, eePair0: outA.2, eePair1: outA.3, counters: outA.4
        ))
        enc0.endEncoding()
        cmd0.commit()
        cmd0.waitUntilCompleted()

        // Step 1 (odd stationary step) into brand-new buffers outB with pre-populated counter offset (preserveCounters: true).
        let vtVP = outB.0.contents().assumingMemoryBound(to: UInt32.self)
        let vtFP = outB.1.contents().assumingMemoryBound(to: UInt32.self)
        let ee0P = outB.2.contents().assumingMemoryBound(to: UInt32.self)
        let ee1P = outB.3.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0..<7 {
            vtVP[i] = UInt32.max - 1
            vtFP[i] = UInt32.max - 2 - UInt32(i)
        }
        for i in 0..<11 {
            ee0P[i] = UInt32.max - 1
            ee1P[i] = UInt32.max - 2 - UInt32(i)
        }
        let cntB = outB.4.contents().assumingMemoryBound(to: UInt32.self)
        cntB[0] = 7
        cntB[1] = 11
        let cmd1 = queue.makeCommandBuffer()!
        let enc1 = cmd1.makeComputeCommandEncoder()!
        XCTAssertTrue(engine.encodeDetect(
            encoder: enc1, positions: posBuf, queryRadius: 0.0075,
            vtPairV: outB.0, vtPairF: outB.1, eePair0: outB.2, eePair1: outB.3, counters: outB.4,
            preserveCounters: true
        ))
        enc1.endEncoding()
        cmd1.commit()
        cmd1.waitUntilCompleted()
        XCTAssertEqual(Int(cntB[0]), 7 + expectedCloser.vt.count)
        XCTAssertEqual(Int(cntB[1]), 11 + expectedCloser.ee.count)

        func readOutB(vtOffset: Int, vtCount: Int, eeOffset: Int, eeCount: Int) -> (vt: Set<UInt64>, ee: Set<UInt64>) {
            var vt = Set<UInt64>()
            for i in vtOffset..<(vtOffset + vtCount) {
                vt.insert((UInt64(vtVP[i]) << 32) | UInt64(vtFP[i]))
            }
            var ee = Set<UInt64>()
            for i in eeOffset..<(eeOffset + eeCount) {
                let lo = min(ee0P[i], ee1P[i]), hi = max(ee0P[i], ee1P[i])
                ee.insert((UInt64(lo) << 32) | UInt64(hi))
            }
            return (vt, ee)
        }
        let appendedPairs = readOutB(vtOffset: 7, vtCount: expectedCloser.vt.count,
                                     eeOffset: 11, eeCount: expectedCloser.ee.count)
        XCTAssertEqual(appendedPairs.vt, expectedCloser.vt)
        XCTAssertEqual(appendedPairs.ee.count, expectedCloser.ee.count)
        XCTAssertTrue(expectedCloserTop4.ee.isSubset(of: appendedPairs.ee))

        // Transitioning back to standalone mode (preserveCounters: false) on the same stationary buffers outB
        // must NOT reuse the accumulated prefix; it must force a fresh standalone traversal from index 0.
        let cmd2 = queue.makeCommandBuffer()!
        let enc2 = cmd2.makeComputeCommandEncoder()!
        XCTAssertTrue(engine.encodeDetect(
            encoder: enc2, positions: posBuf, queryRadius: 0.0075,
            vtPairV: outB.0, vtPairF: outB.1, eePair0: outB.2, eePair1: outB.3, counters: outB.4,
            preserveCounters: false
        ))
        enc2.endEncoding()
        cmd2.commit()
        cmd2.waitUntilCompleted()
        XCTAssertEqual(Int(cntB[0]), expectedCloser.vt.count)
        XCTAssertEqual(Int(cntB[1]), expectedCloser.ee.count)
        let standalonePairs = readOutB(vtOffset: 0, vtCount: Int(cntB[0]),
                                       eeOffset: 0, eeCount: Int(cntB[1]))
        XCTAssertEqual(standalonePairs.vt, expectedCloser.vt)
        XCTAssertEqual(standalonePairs.ee, appendedPairs.ee)

        // Subsequent stationary standalone step on outB may now legitimately reuse the refreshed standalone output.
        let cmd3 = queue.makeCommandBuffer()!
        let enc3 = cmd3.makeComputeCommandEncoder()!
        XCTAssertTrue(engine.encodeDetect(
            encoder: enc3, positions: posBuf, queryRadius: 0.0075,
            vtPairV: outB.0, vtPairF: outB.1, eePair0: outB.2, eePair1: outB.3, counters: outB.4,
            preserveCounters: false
        ))
        enc3.endEncoding()
        cmd3.commit()
        cmd3.waitUntilCompleted()
        XCTAssertEqual(Int(cntB[0]), expectedCloser.vt.count)
        XCTAssertEqual(Int(cntB[1]), expectedCloser.ee.count)
        let reusedPairs = readOutB(vtOffset: 0, vtCount: Int(cntB[0]),
                                   eeOffset: 0, eeCount: Int(cntB[1]))
        XCTAssertEqual(reusedPairs.vt, expectedCloser.vt)
        XCTAssertEqual(reusedPairs.ee, standalonePairs.ee)
    }
}
