import FastCollision
import Metal
import simd
import XCTest

final class DirectedVtTests: XCTestCase {
    private func makeSheet(n: Int, spacing: Float, z: Float) -> (positions: [Float], faces: [UInt32]) {
        var positions: [Float] = []
        positions.reserveCapacity(n * n * 3)
        var faces: [UInt32] = []
        faces.reserveCapacity((n - 1) * (n - 1) * 6)
        let halfSpan = 0.5 * Float(n - 1) * spacing
        for j in 0..<n {
            for i in 0..<n {
                positions.append(Float(i) * spacing - halfSpan)
                positions.append(Float(j) * spacing - halfSpan)
                positions.append(z)
            }
        }
        for j in 0..<(n - 1) {
            for i in 0..<(n - 1) {
                let v00 = UInt32(j * n + i)
                let v10 = v00 + 1
                let v01 = v00 + UInt32(n)
                let v11 = v01 + 1
                faces += [v00, v10, v11, v00, v11, v01]
            }
        }
        return (positions, faces)
    }

    private func pointTriDistSq(
        _ p: SIMD3<Float>,
        _ a: SIMD3<Float>,
        _ b: SIMD3<Float>,
        _ c: SIMD3<Float>
    ) -> Float {
        let ab = b - a
        let ac = c - a
        let ap = p - a
        let d1 = simd_dot(ab, ap)
        let d2 = simd_dot(ac, ap)
        if d1 <= 0 && d2 <= 0 { return simd_dot(ap, ap) }

        let bp = p - b
        let d3 = simd_dot(ab, bp)
        let d4 = simd_dot(ac, bp)
        if d3 >= 0 && d4 <= d3 { return simd_dot(bp, bp) }

        let vc = d1 * d4 - d3 * d2
        if vc <= 0 && d1 >= 0 && d3 <= 0 {
            let v = d1 / (d1 - d3)
            let diff = a + v * ab - p
            return simd_dot(diff, diff)
        }

        let cp = p - c
        let d5 = simd_dot(ab, cp)
        let d6 = simd_dot(ac, cp)
        if d6 >= 0 && d5 <= d6 { return simd_dot(cp, cp) }

        let vb = d5 * d2 - d1 * d6
        if vb <= 0 && d2 >= 0 && d6 <= 0 {
            let w = d2 / (d2 - d6)
            let diff = a + w * ac - p
            return simd_dot(diff, diff)
        }

        let va = d3 * d6 - d5 * d4
        if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            let diff = b + w * (c - b) - p
            return simd_dot(diff, diff)
        }

        let denom: Float = 1.0 / (va + vb + vc)
        let v = vb * denom
        let w = vc * denom
        let diff = a + ab * v + ac * w - p
        return simd_dot(diff, diff)
    }

    func testValidationAndBackendSwitch() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let (target, faces) = makeSheet(n: 6, spacing: 0.01, z: 0.0)
        let (query, _) = makeSheet(n: 5, spacing: 0.01, z: 0.003)

        // Unsupported backends throw cleanly.
        for badBackend: CollisionBackend in [.stKnn, .gridHash] {
            XCTAssertThrowsError(
                try DirectedVtCollisionEngine(
                    device: device, restTargetPositions: target, faces: faces,
                    restQueryPositions: query, worldCount: 1,
                    config: CollisionConfig(backend: badBackend, queryRadius: 0.008)
                )
            )
        }

        // Zero worlds / empty inputs / out-of-range faces / non-finite rest coordinates throw cleanly.
        XCTAssertThrowsError(
            try DirectedVtCollisionEngine(
                device: device, restTargetPositions: target, faces: faces,
                restQueryPositions: query, worldCount: 0,
                config: CollisionConfig(backend: .bvh8, queryRadius: 0.008)
            )
        )
        var badFaces = faces
        badFaces[0] = UInt32(target.count / 3)
        XCTAssertThrowsError(
            try DirectedVtCollisionEngine(
                device: device, restTargetPositions: target, faces: badFaces,
                restQueryPositions: query, worldCount: 1,
                config: CollisionConfig(backend: .bvh8, queryRadius: 0.008)
            )
        )
        for nonFinite: Float in [.nan, .infinity, -.infinity] {
            var badQ = query
            badQ[0] = nonFinite
            XCTAssertThrowsError(
                try DirectedVtCollisionEngine(
                    device: device, restTargetPositions: target, faces: faces,
                    restQueryPositions: badQ, worldCount: 1,
                    config: CollisionConfig(backend: .bvh8, queryRadius: 0.008)
                )
            )
        }

        // Switch BVH8 <-> Meshlet-kNN and check clamped capacity vs uncapped foundCount.
        let eng = try DirectedVtCollisionEngine(
            device: device, restTargetPositions: target, faces: faces,
            restQueryPositions: query, worldCount: 2,
            config: CollisionConfig(backend: .bvh8, queryRadius: 0.008)
        )
        let allTarget = target + target
        let allQuery = query + query
        let bvhRes = eng.detect(targetPositions: allTarget, queryPositions: allQuery)
        XCTAssertGreaterThan(bvhRes.vtQ.count, 0)
        XCTAssertEqual(bvhRes.vtQ.count, bvhRes.foundCount)

        // Unsupported backend switch is ignored.
        eng.setBackend(.stKnn)
        XCTAssertEqual(eng.config.backend, .bvh8)

        eng.setBackend(.meshletKnn)
        XCTAssertEqual(eng.config.backend, .meshletKnn)
        let msRes = eng.detect(targetPositions: allTarget, queryPositions: allQuery)
        XCTAssertEqual(msRes.vtQ.count, bvhRes.vtQ.count)

        let capped = try DirectedVtCollisionEngine(
            device: device, restTargetPositions: target, faces: faces,
            restQueryPositions: query, worldCount: 2,
            config: CollisionConfig(backend: .bvh8, queryRadius: 0.008, maxVtPairs: 8)
        )
        let capRes = capped.detect(targetPositions: allTarget, queryPositions: allQuery)
        XCTAssertEqual(capRes.vtQ.count, 8)
        XCTAssertEqual(capRes.foundCount, bvhRes.foundCount)
        XCTAssertEqual(capped.lastFoundVtCount, bvhRes.foundCount)
        capped.reset()
        XCTAssertEqual(capped.lastFoundVtCount, 0)
    }

    func testMultiWorldOracleAndFarOffsetsAndK8() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let (targetRest, faces) = makeSheet(n: 10, spacing: 0.01, z: 0.0)
        let (queryRest, _) = makeSheet(n: 8, spacing: 0.01, z: 0.004)
        let vCount = targetRest.count / 3
        let fCount = faces.count / 3
        let qCount = queryRest.count / 3
        let worlds = 6
        let qR: Float = 0.0075
        let qR2 = qR * qR

        let offsets: [SIMD3<Float>] = [
            SIMD3(0.0, 0.0, 0.0),
            SIMD3(500.0, -300.0, 120.0),
            SIMD3(-80.0, 250.0, -40.0),
            SIMD3(10000.0, -10000.0, 5000.0),
            SIMD3(1000.0, 1000.0, 500.0),
            SIMD3(-0.2, 0.3, -0.1),
        ]
        let zGaps: [Float] = [0.200, 0.0025, 0.0055, 0.0015, 0.0030, 0.0065]

        var allTarget = [Float](repeating: 0, count: worlds * targetRest.count)
        var allQuery = [Float](repeating: 0, count: worlds * queryRest.count)
        for w in 0..<worlds {
            for i in 0..<vCount {
                let dst = (w * vCount + i) * 3
                allTarget[dst + 0] = targetRest[i * 3 + 0] + offsets[w].x
                allTarget[dst + 1] = targetRest[i * 3 + 1] + offsets[w].y
                allTarget[dst + 2] = targetRest[i * 3 + 2] + offsets[w].z
            }
            for i in 0..<qCount {
                let dst = (w * qCount + i) * 3
                allQuery[dst + 0] = queryRest[i * 3 + 0] + offsets[w].x + 0.003
                allQuery[dst + 1] = queryRest[i * 3 + 1] + offsets[w].y + 0.002
                allQuery[dst + 2] = offsets[w].z + zGaps[w]
            }
        }

        var oracleBestF = [Int32](repeating: -1, count: worlds * qCount)
        var oracleBestD2 = [Float](repeating: qR2, count: worlds * qCount)
        for w in 0..<worlds {
            for q in 0..<qCount {
                let gq = w * qCount + q
                let p = SIMD3<Float>(allQuery[gq * 3], allQuery[gq * 3 + 1], allQuery[gq * 3 + 2])
                var best = qR2
                var bestF: Int32 = -1
                for f in 0..<fCount {
                    let i0 = (w * vCount + Int(faces[f * 3 + 0])) * 3
                    let i1 = (w * vCount + Int(faces[f * 3 + 1])) * 3
                    let i2 = (w * vCount + Int(faces[f * 3 + 2])) * 3
                    let a = SIMD3<Float>(allTarget[i0], allTarget[i0 + 1], allTarget[i0 + 2])
                    let b = SIMD3<Float>(allTarget[i1], allTarget[i1 + 1], allTarget[i1 + 2])
                    let c = SIMD3<Float>(allTarget[i2], allTarget[i2 + 1], allTarget[i2 + 2])
                    let d2 = pointTriDistSq(p, a, b, c)
                    if d2 < best {
                        best = d2
                        bestF = Int32(f)
                    }
                }
                oracleBestF[gq] = bestF
                oracleBestD2[gq] = best
            }
        }

        let configs: [(String, CollisionConfig)] = [
            ("bvh8-k4", CollisionConfig(backend: .bvh8, queryRadius: qR, bvhTopK: 4)),
            ("bvh8-k8", CollisionConfig(backend: .bvh8, queryRadius: qR, bvhTopK: 8)),
            ("meshlet-k4", CollisionConfig(backend: .meshletKnn, queryRadius: qR, meshletHighRecall: false, stTopK: 4)),
            ("meshlet-high-k4", CollisionConfig(backend: .meshletKnn, queryRadius: qR, meshletHighRecall: true, stTopK: 4)),
            ("meshlet-high-k8", CollisionConfig(backend: .meshletKnn, queryRadius: qR, meshletHighRecall: true, stTopK: 8)),
        ]

        for (label, cfg) in configs {
            let eng = try DirectedVtCollisionEngine(
                device: device, restTargetPositions: targetRest, faces: faces,
                restQueryPositions: queryRest, worldCount: worlds, config: cfg
            )
            let res = eng.detect(targetPositions: allTarget, queryPositions: allQuery, queryRadius: qR)
            var bestFoundD2 = [Float](repeating: qR2 * 2.0, count: worlds * qCount)
            for i in 0..<res.vtQ.count {
                let gq = Int(res.vtQ[i])
                let gf = Int(res.vtF[i])
                XCTAssertLessThan(gq, worlds * qCount, label)
                XCTAssertLessThan(gf, worlds * fCount, label)
                let wq = gq / qCount
                let wf = gf / fCount
                XCTAssertEqual(wq, wf, label)
                XCTAssertNotEqual(wq, 0, "\(label): separated world 0 must have 0 hits")
                let fl = gf % fCount
                let i0 = (wq * vCount + Int(faces[fl * 3 + 0])) * 3
                let i1 = (wq * vCount + Int(faces[fl * 3 + 1])) * 3
                let i2 = (wq * vCount + Int(faces[fl * 3 + 2])) * 3
                let p = SIMD3<Float>(allQuery[gq * 3], allQuery[gq * 3 + 1], allQuery[gq * 3 + 2])
                let a = SIMD3<Float>(allTarget[i0], allTarget[i0 + 1], allTarget[i0 + 2])
                let b = SIMD3<Float>(allTarget[i1], allTarget[i1 + 1], allTarget[i1 + 2])
                let c = SIMD3<Float>(allTarget[i2], allTarget[i2 + 1], allTarget[i2 + 2])
                let d2 = pointTriDistSq(p, a, b, c)
                XCTAssertLessThanOrEqual(d2, 1.0005 * qR2, label)
                if d2 < bestFoundD2[gq] { bestFoundD2[gq] = d2 }
            }
            for gq in 0..<(worlds * qCount) where oracleBestD2[gq] < 0.25 * qR2 {
                XCTAssertLessThanOrEqual(bestFoundD2[gq], oracleBestD2[gq] + 1.0e-6, "\(label) gq=\(gq)")
            }

            // Also validate Top-1 nearest-face mode.
            eng.reset()
            let near = eng.detectNearest(targetPositions: allTarget, queryPositions: allQuery, queryRadius: qR)
            for gq in 0..<(worlds * qCount) {
                if oracleBestF[gq] < 0 {
                    XCTAssertEqual(near.nearestFace[gq], -1, "\(label) nearest miss gq=\(gq)")
                    XCTAssertEqual(near.nearestDist2[gq], qR2, accuracy: 1.0e-8, "\(label) nearest miss d2")
                } else {
                    XCTAssertGreaterThanOrEqual(near.nearestFace[gq], 0, "\(label) nearest hit gq=\(gq)")
                    XCTAssertLessThan(near.nearestFace[gq], Int32(fCount), label)
                    XCTAssertEqual(near.nearestDist2[gq], oracleBestD2[gq], accuracy: 2.0e-6, "\(label) nearest d2 gq=\(gq)")
                }
            }
        }
    }

    func testApproachingMaskAndRadiusShrinkGrow() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }

        // 1. Radius shrink & grow without reset: 10 mm -> 1 mm -> 10 mm => [1, 0, 1].
        let triTarget: [Float] = [-0.02, -0.02, 0.0, 0.02, -0.02, 0.0, 0.0, 0.02, 0.0]
        let triFaces: [UInt32] = [0, 1, 2]
        let triQuery: [Float] = [0.0, 0.0, 0.004]
        let radii: [Float] = [0.010, 0.001, 0.010]
        let expected = [1, 0, 1]
        for cfg in [
            CollisionConfig(backend: .bvh8, queryRadius: 0.010),
            CollisionConfig(backend: .meshletKnn, queryRadius: 0.010, meshletHighRecall: false),
            CollisionConfig(backend: .meshletKnn, queryRadius: 0.010, meshletHighRecall: true),
        ] {
            let det = try DirectedVtCollisionEngine(
                device: device, restTargetPositions: triTarget, faces: triFaces,
                restQueryPositions: triQuery, worldCount: 1, config: cfg
            )
            for s in 0..<3 {
                let r = det.detect(targetPositions: triTarget, queryPositions: triQuery, queryRadius: radii[s])
                XCTAssertEqual(r.vtQ.count, expected[s], "backend=\(cfg.backend) high=\(cfg.meshletHighRecall) step=\(s)")
            }
        }

        // 2. Approaching sheet from 1.35r -> 0.25r across s=6 reuse + mid-stride world mask reactivation.
        let (targetRest, faces) = makeSheet(n: 12, spacing: 0.01, z: 0.0)
        let (queryRest, _) = makeSheet(n: 10, spacing: 0.01, z: 0.010)
        let qCount = queryRest.count / 3
        let worlds = 4
        let qR: Float = 0.008
        let eng = try DirectedVtCollisionEngine(
            device: device, restTargetPositions: targetRest, faces: faces,
            restQueryPositions: queryRest, worldCount: worlds,
            config: CollisionConfig(backend: .meshletKnn, queryRadius: qR, meshletHighRecall: true)
        )
        var allTarget: [Float] = []
        var allQuery: [Float] = []
        for _ in 0..<worlds {
            allTarget += targetRest
            allQuery += queryRest
        }
        var mask = [UInt8](repeating: 1, count: worlds * qCount)
        for step in 0..<12 {
            let z = qR * (1.35 - 0.10 * Float(step))
            for w in 0..<worlds {
                for q in 0..<qCount {
                    allQuery[(w * qCount + q) * 3 + 2] = z
                    mask[w * qCount + q] = (w == 1 && step < 8) ? 0 : 1
                }
            }
            let res = eng.detect(targetPositions: allTarget, queryPositions: allQuery, activeQueries: mask, queryRadius: qR)
            if z > qR + 1.0e-4 {
                XCTAssertEqual(res.vtQ.count, 0, "step \(step)")
            } else if z < qR - 1.0e-4 {
                var perWorld = [0, 0, 0, 0]
                for gq in res.vtQ { perWorld[Int(gq) / qCount] += 1 }
                if step < 8 {
                    XCTAssertEqual(perWorld[1], 0, "masked world 1 at step \(step)")
                    XCTAssertGreaterThan(perWorld[0], 0)
                    XCTAssertGreaterThan(perWorld[2], 0)
                    XCTAssertGreaterThan(perWorld[3], 0)
                } else {
                    XCTAssertEqual(perWorld[1], perWorld[0], "reactivated world 1 at step \(step)")
                }
            }
        }
    }

    private let islands: [Float] = [
        0, 0, 0,    1, 0, 0,    0, 1, 0,
        0, 0, 0.05, 1, 0, 0.05, 0, 1, 0.05,
    ]
    private let point: [Float] = [0.2, 0.2, 0.01]

    func testConcurrentFirstGroupSpecialization() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // Reserve a distinct cache key for this test so other group tests cannot prewarm it.
        let config = CollisionConfig(backend: .meshletKnn, queryRadius: 0.1, bvhTopK: 16, stTopK: 8)
        let detectors = try (0..<24).map { _ in
            try DirectedVtCollisionEngine(
                device: device, restTargetPositions: islands, faces: [0, 1, 2, 3, 4, 5],
                restQueryPositions: point, worldCount: 1, config: config
            )
        }
        DispatchQueue.concurrentPerform(iterations: detectors.count) { i in
            let detector = detectors[i]
            do {
                try detector.setGroups(queryGroupIds: [0], faceGroupIds: [0, 1])
                let result = detector.detectNearest(targetPositions: islands, queryPositions: point)
                XCTAssertEqual(result.nearestFace, [1], "detector \(i)")
            } catch {
                XCTFail("detector \(i) failed to specialize group pipelines: \(error)")
            }
        }
    }

    func testEncodedQueriesKeepTheirGroupConfiguration() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let targets = try XCTUnwrap(device.makeBuffer(bytes: islands, length: islands.count * 4, options: .storageModeShared))
        let queries = try XCTUnwrap(device.makeBuffer(bytes: point, length: point.count * 4, options: .storageModeShared))
        for backend: CollisionBackend in [.bvh8, .meshletKnn] {
            let detector = try DirectedVtCollisionEngine(
                device: device, restTargetPositions: islands, faces: [0, 1, 2, 3, 4, 5],
                restQueryPositions: point, worldCount: 1,
                config: CollisionConfig(backend: backend, queryRadius: 0.1)
            )
            let cmd = try XCTUnwrap(detector.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            let outputs = try (0..<4).map { _ in
                try XCTUnwrap(device.makeBuffer(length: 4, options: .storageModeShared))
            }
            // Disconnected triangles make stale reuse visible when a face becomes eligible.
            let filters: [UInt32?] = [0, 1, 0, nil]
            for (i, group) in filters.enumerated() {
                if let group {
                    try detector.setGroups(queryGroupIds: [group], faceGroupIds: [0, 1])
                } else {
                    try detector.setGroups(queryGroupIds: nil, faceGroupIds: nil)
                }
                XCTAssertTrue(detector.encodeDirectedVtNearest(
                    encoder: enc, targetPositions: targets, queryPositions: queries, nearestFace: outputs[i]
                ))
                enc.memoryBarrier(scope: .buffers)
            }
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertEqual(cmd.status, .completed, "\(String(describing: cmd.error))")
            let ids = outputs.map { $0.contents().load(as: Int32.self) }
            XCTAssertEqual(ids, [1, 0, 1, 0], "\(backend)")
        }
    }

    func testGroupExclusionAcrossBackendsAndUpdates() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }

        // 3 stacked horizontal plates (6x6 each) separated by gap = 3 mm, queryRadius = 6 mm (2 * gap).
        let (plate, plateFaces) = makeSheet(n: 6, spacing: 0.01, z: 0.0)
        let vertsPerBody = plate.count / 3
        let facesPerBody = plateFaces.count / 3
        let gap: Float = 0.003
        let qR: Float = 0.006
        let worlds = 3

        var combinedVerts: [Float] = []
        var combinedFaces: [UInt32] = []
        var queryGroups: [UInt32] = []
        var faceGroups: [UInt32] = []
        for b in 0..<3 {
            let vBase = UInt32(b * vertsPerBody)
            for v in 0..<vertsPerBody {
                combinedVerts += [plate[v * 3], plate[v * 3 + 1], Float(b) * gap]
                queryGroups.append(UInt32(b))
            }
            for f in 0..<facesPerBody {
                combinedFaces += [
                    plateFaces[f * 3 + 0] + vBase,
                    plateFaces[f * 3 + 1] + vBase,
                    plateFaces[f * 3 + 2] + vBase,
                ]
                faceGroups.append(UInt32(b))
            }
        }
        let totalVerts = combinedVerts.count / 3
        let totalFaces = combinedFaces.count / 3

        var worldPos: [Float] = []
        for w in 0..<worlds {
            let ox = Float(w) * 10.0
            for v in 0..<totalVerts {
                worldPos += [combinedVerts[v * 3] + ox, combinedVerts[v * 3 + 1], combinedVerts[v * 3 + 2]]
            }
        }

        for backend: CollisionBackend in [.bvh8, .meshletKnn] {
            let eng = try DirectedVtCollisionEngine(
                device: device, restTargetPositions: combinedVerts, faces: combinedFaces,
                restQueryPositions: combinedVerts, worldCount: worlds,
                config: CollisionConfig(backend: backend, queryRadius: qR, meshletHighRecall: true)
            )
            // Mismatched nil / wrong count must throw.
            XCTAssertThrowsError(try eng.setGroups(queryGroupIds: queryGroups, faceGroupIds: nil))
            XCTAssertThrowsError(try eng.setGroups(queryGroupIds: [0], faceGroupIds: faceGroups))

            // Enable group exclusion: every query hits an adjacent plate at d2 == gap^2, never its own plate.
            try eng.setGroups(queryGroupIds: queryGroups, faceGroupIds: faceGroups)
            for step in 0..<7 {
                let topK = eng.detect(targetPositions: worldPos, queryPositions: worldPos, queryRadius: qR)
                XCTAssertGreaterThan(topK.vtQ.count, 0, "\(backend) step \(step)")
                for i in 0..<topK.vtQ.count {
                    let ql = Int(topK.vtQ[i]) % totalVerts
                    let fl = Int(topK.vtF[i]) % totalFaces
                    XCTAssertNotEqual(queryGroups[ql], faceGroups[fl], "\(backend) self-group leak at step \(step)")
                }
                let near = eng.detectNearest(targetPositions: worldPos, queryPositions: worldPos, queryRadius: qR)
                for d2 in near.nearestDist2 {
                    XCTAssertEqual(d2, gap * gap, accuracy: 1.0e-5, "\(backend) nearest d2 step \(step)")
                }
            }

            // Merge plates 0 and 1 into group 0: plate 0's closest allowed plate is plate 2 at 2*gap == qR (miss!).
            let mergedQ = queryGroups.map { $0 == 1 ? 0 : $0 }
            let mergedF = faceGroups.map { $0 == 1 ? 0 : $0 }
            try eng.setGroups(queryGroupIds: mergedQ, faceGroupIds: mergedF)
            let nearMerged = eng.detectNearest(targetPositions: worldPos, queryPositions: worldPos, queryRadius: qR)
            for w in 0..<worlds {
                for v in 0..<vertsPerBody {
                    let f = nearMerged.nearestFace[w * totalVerts + v]
                    if f >= 0 {
                        XCTAssertNotEqual(mergedF[Int(f)], 0, "\(backend) stale group hit after update")
                    }
                }
            }

            // Clear groups: self-hits at d2 == 0 return immediately.
            try eng.setGroups(queryGroupIds: nil, faceGroupIds: nil)
            let nearCleared = eng.detectNearest(targetPositions: worldPos, queryPositions: worldPos, queryRadius: qR)
            for d2 in nearCleared.nearestDist2 {
                XCTAssertLessThan(d2, 1.0e-8, "\(backend) expected d2==0 after clearing groups")
            }
        }
    }

    func testOutliersNonFiniteRecoveryAndZeroCopyEncoder() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let (targetRest, faces) = makeSheet(n: 8, spacing: 0.01, z: 0.0)
        let (queryRest, _) = makeSheet(n: 6, spacing: 0.01, z: 0.003)
        let qR: Float = 0.008

        // 1. Finite extreme rest outlier acceptance + runtime NaN frame recovery.
        for backend: CollisionBackend in [.bvh8, .meshletKnn] {
            var outlierQ = queryRest
            outlierQ[0] = 3.0e38
            outlierQ[3] = -3.0e38
            let outlierEng = try DirectedVtCollisionEngine(
                device: device, restTargetPositions: targetRest, faces: faces,
                restQueryPositions: outlierQ, worldCount: 1,
                config: CollisionConfig(backend: backend, queryRadius: qR)
            )
            _ = outlierEng.detect(targetPositions: targetRest, queryPositions: outlierQ)

            let eng = try DirectedVtCollisionEngine(
                device: device, restTargetPositions: targetRest, faces: faces,
                restQueryPositions: queryRest, worldCount: 2,
                config: CollisionConfig(backend: backend, queryRadius: qR, meshletHighRecall: true)
            )
            let cleanT = targetRest + targetRest
            let cleanQ = queryRest + queryRest
            let baseline = eng.detect(targetPositions: cleanT, queryPositions: cleanQ)
            XCTAssertGreaterThan(baseline.vtQ.count, 0)

            var nanFrameQ = cleanQ
            nanFrameQ[0] = .nan
            nanFrameQ[1] = .infinity
            _ = eng.detect(targetPositions: cleanT, queryPositions: nanFrameQ)

            let recovered = eng.detect(targetPositions: cleanT, queryPositions: cleanQ)
            XCTAssertEqual(recovered.vtQ.count, baseline.vtQ.count, "\(backend) recovery after NaN/Inf query frame")

            // 2. Direct zero-copy MTLComputeCommandEncoder API (encodeDirectedVt + encodeDirectedVtNearest).
            eng.reset()
            let tBuf = device.makeBuffer(bytes: cleanT, length: cleanT.count * 4, options: .storageModeShared)!
            let qBuf = device.makeBuffer(bytes: cleanQ, length: cleanQ.count * 4, options: .storageModeShared)!
            let outQBuf = device.makeBuffer(length: eng.maxVtPairs * 4, options: .storageModeShared)!
            let outFBuf = device.makeBuffer(length: eng.maxVtPairs * 4, options: .storageModeShared)!
            let cntBuf = device.makeBuffer(length: 16, options: .storageModeShared)!
            let nearFBuf = device.makeBuffer(length: eng.worldCount * eng.queryCount * 4, options: .storageModeShared)!
            let nearDBuf = device.makeBuffer(length: eng.worldCount * eng.queryCount * 4, options: .storageModeShared)!

            let cmd = eng.queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            XCTAssertTrue(eng.encodeDirectedVt(
                encoder: enc, targetPositions: tBuf, queryPositions: qBuf,
                queryRadius: qR, vtPairQ: outQBuf, vtPairF: outFBuf, counters: cntBuf
            ))
            enc.memoryBarrier(scope: .buffers)
            XCTAssertTrue(eng.encodeDirectedVtNearest(
                encoder: enc, targetPositions: tBuf, queryPositions: qBuf,
                queryRadius: qR, nearestFace: nearFBuf, nearestDist2: nearDBuf
            ))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()

            let found = cntBuf.contents().assumingMemoryBound(to: UInt32.self)[0]
            XCTAssertEqual(Int(found), baseline.vtQ.count, "\(backend) zero-copy encodeDirectedVt count")
            let nearFaces = nearFBuf.contents().assumingMemoryBound(to: Int32.self)
            for i in 0..<(eng.worldCount * eng.queryCount) {
                XCTAssertGreaterThanOrEqual(nearFaces[i], 0, "\(backend) zero-copy nearest hit")
            }
        }
    }
}
