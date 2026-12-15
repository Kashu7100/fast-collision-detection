import FastCollision
import Metal
import XCTest

/// Backends build their buffers on first use. A backend selected at runtime must start exactly like
/// an engine created with it, a reset must cover workspaces built after creation, and switching back
/// must reuse a workspace instead of building it again.
final class LazyWorkspaceTests: XCTestCase {
    private static let backends: [CollisionBackend] = [.stKnn, .bvh8, .gridHash, .meshletKnn]
    private static let radius: Float = 0.0075

    /// Two jittered n x n sheets with 4 cm edges, 5 mm apart; the upper one slides 0.4 mm per frame.
    /// The sheets are offset so that each query has at most 4 candidates inside the radius (checked
    /// below), so no Top-4 list ever drops one and ties between candidates decide nothing.
    /// `shuffled` relabels the vertices, which at 1,152 vertices sends ST-kNN through its
    /// Morton-remapped topology.
    private static func makeScene(n: Int = 24, shuffled: Bool, frames: Int = 8)
        -> (mesh: CollisionMesh, frames: [[Float]]) {
        var rng = SplitMix(state: 42)
        let spacing: Float = 0.04
        var rest = [Float]()
        for layer in 0..<2 {
            for j in 0..<n {
                for i in 0..<n {
                    rest += [Float(i) * spacing + Float(layer) * 0.010 + rng.jitter(0.001),
                             Float(j) * spacing + Float(layer) * 0.025 + rng.jitter(0.001),
                             Float(layer) * 0.005 + rng.jitter(0.0002)]
                }
            }
        }
        var faces = [UInt32]()
        for layer in 0..<2 {
            let base = UInt32(layer * n * n)
            for j in 0..<(n - 1) {
                for i in 0..<(n - 1) {
                    let a = base + UInt32(j * n + i), b = a + 1, c = a + UInt32(n), d = c + 1
                    faces += [a, b, d, a, d, c]
                }
            }
        }
        let count = 2 * n * n
        var label = Array(0..<UInt32(count))
        if shuffled { label.shuffle(using: &rng) }
        var relabeled = [Float](repeating: 0, count: count * 3)
        for old in 0..<count {
            let new = Int(label[old])
            relabeled[new * 3 ..< new * 3 + 3] = rest[old * 3 ..< old * 3 + 3]
        }
        faces = faces.map { label[Int($0)] }
        let upper = Set((n * n ..< count).map { Int(label[$0]) })
        let frameList = (0..<frames).map { t -> [Float] in
            var p = relabeled
            for v in upper { p[v * 3] += Float(t) * 0.0004 }
            return p
        }
        return (CollisionMesh(restPositions: relabeled, faces: faces), frameList)
    }

    private struct Keys: Equatable {
        let vt: [UInt64]
        let ee: [UInt64]
    }

    private static func keys(_ r: CollisionResult) -> Keys {
        Keys(vt: zip(r.vtV, r.vtF).map { UInt64($0) << 32 | UInt64($1) }.sorted(),
             ee: zip(r.ee0, r.ee1).map { UInt64(min($0, $1)) << 32 | UInt64(max($0, $1)) }.sorted())
    }

    /// meshlet-knn runs with spatial discovery, where queries that target the same reverse EE hint
    /// keep the lowest index (`atomic_fetch_min`). The default mode keeps the last writer, so its
    /// output can depend on thread order. Both modes are built on first use by the same code into the
    /// one `meshletKnn` workspace; spatial mode adds its edge-bound buffers.
    private func engine(_ device: MTLDevice, _ mesh: CollisionMesh, _ backend: CollisionBackend) throws -> FastCollisionEngine {
        try FastCollisionEngine(device: device, mesh: mesh, config: CollisionConfig(
            backend: backend, queryRadius: Self.radius, meshletSpatialDiscovery: true))
    }

    /// ST-kNN keeps whichever faces win a full hash bucket and whichever thread writes a reverse
    /// candidate last, so two new ST-kNN engines can miss different VT pairs on their first steps (on
    /// `main` too): in 50 runs of this test on an Apple M5 an engine missed up to 3 of 1,058 and two
    /// engines differed by up to 4. So ST-kNN is checked against the pairs in the radius instead: none
    /// outside it, and at most 2% missing.
    private static func plausible(_ k: Keys, _ truth: Keys) -> Bool {
        func ok(_ found: [UInt64], _ all: [UInt64]) -> Bool {
            Set(found).isSubset(of: all) && all.count - found.count <= all.count / 50
        }
        return ok(k.vt, truth.vt) && ok(k.ee, truth.ee)
    }

    /// Every ordered pair of backends: run A, switch to B, and compare B with an engine created with B,
    /// before and after a reset. Also reset between the switch and B's first step, and switch back to A
    /// and reset, which must leave A as clean as a new engine.
    func testEverySwitchMatchesAnEngineCreatedWithThatBackend() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        for (n, shuffled) in [(8, false), (24, true)] {
            let (mesh, frames) = Self.makeScene(n: n, shuffled: shuffled)
            // BVH8, grid-hash and spatial meshlet-knn have no writes whose winner depends on thread
            // order, with at most 4 candidates per query no Top-4 list drops one, and grid-hash's
            // overflow lists have a slot for every primitive, so two of their engines must agree
            // exactly. Every pair is at least 0.1 mm inside or outside the radius, so rounding cannot
            // decide one either.
            let truth = frames.map { Self.pairsInRadius(mesh, $0) }
            for (t, k) in truth.enumerated() {
                XCTAssertLessThanOrEqual(k.most, 4, "\(mesh.vertexCount) vertices, step \(t): candidates per query")
                XCTAssertGreaterThan(k.margin, 0.0001, "\(mesh.vertexCount) vertices, step \(t): pair on the radius")
            }
            func same(_ x: FastCollisionEngine, _ y: FastCollisionEngine, _ t: Int, _ ctx: @autoclosure () -> String) {
                let kx = Self.keys(x.detect(positions: frames[t])), ky = Self.keys(y.detect(positions: frames[t]))
                let pass = x.config.backend == .stKnn ? Self.plausible(kx, truth[t].keys) && Self.plausible(ky, truth[t].keys) : kx == ky
                XCTAssertTrue(pass, "\(ctx()), \(mesh.vertexCount) vertices, step \(t): \(kx.vt.count)/\(kx.ee.count) vs \(ky.vt.count)/\(ky.ee.count) pairs, \(truth[t].keys.vt.count)/\(truth[t].keys.ee.count) in the radius")
            }
            // The comparison means something only if two new engines pass it.
            for b in Self.backends {
                let x = try engine(device, mesh, b), y = try engine(device, mesh, b)
                for t in 0..<4 { same(x, y, t, "\(b) is not repeatable") }
                let k = Self.keys(x.detect(positions: frames[0]))
                XCTAssertFalse(k.vt.isEmpty || k.ee.isEmpty, "\(b) finds no contacts")
            }
            for a in Self.backends {
                for b in Self.backends where b != a {
                    // Switch after two steps of A, then reset.
                    let switched = try engine(device, mesh, a)
                    _ = switched.detect(positions: frames[0])
                    _ = switched.detect(positions: frames[1])
                    switched.config.backend = b
                    let fresh = try engine(device, mesh, b)
                    for t in 2..<5 { same(switched, fresh, t, "\(a) -> \(b)") }
                    switched.reset()
                    fresh.reset()
                    for t in 5..<7 { same(switched, fresh, t, "\(a) -> \(b), reset") }

                    // Back to A, whose buffers were kept: a reset restores a new engine's state.
                    switched.config.backend = a
                    _ = switched.detect(positions: frames[7])
                    switched.reset()
                    let freshA = try engine(device, mesh, a)
                    for t in 0..<3 { same(switched, freshA, t, "\(a) -> \(b) -> \(a), reset") }

                    // Reset between the switch and B's first step (B's buffers may not exist yet).
                    let early = try engine(device, mesh, a)
                    _ = early.detect(positions: frames[0])
                    early.config.backend = b
                    early.reset()
                    let fresh2 = try engine(device, mesh, b)
                    for t in 1..<3 { same(early, fresh2, t, "\(a) -> \(b), reset before its first step") }
                }
            }
        }
    }

    /// The engine's properties that hold buffers only one backend binds.
    private static let workspaces: [CollisionBackend: Set<String>] = [
        .stKnn: ["stKnn", "stGeoBuffers"],
        .bvh8: ["bvh8Buffers"],
        .gridHash: ["gridHashBuffers"],
        .meshletKnn: ["meshletKnn"],
    ]

    /// Which of `workspaces` hold a value, and every Metal buffer the engine can reach. Read with
    /// Mirror (a lazy property's storage is nil until first use), so it does not depend on how a
    /// driver accounts for memory.
    private static func inspect(_ engine: FastCollisionEngine) -> (built: Set<String>, buffers: Set<ObjectIdentifier>) {
        let names = workspaces.values.reduce(into: Set<String>()) { $0.formUnion($1) }
        var built = Set<String>(), found = Set<String>(), buffers = Set<ObjectIdentifier>(), seen = Set<ObjectIdentifier>()
        func walk(_ value: Any) {
            if let b = value as? MTLBuffer { buffers.insert(ObjectIdentifier(b)); return }
            let m = Mirror(reflecting: value)
            if m.displayStyle == .class, !seen.insert(ObjectIdentifier(value as AnyObject)).inserted { return }
            if m.displayStyle == .collection, m.children.count > 64 { return }  // vertex and index arrays
            for c in m.children { walk(c.value) }
        }
        for c in Mirror(reflecting: engine).children {
            let name = (c.label ?? "").replacingOccurrences(of: "$__lazy_storage_$_", with: "")
            if names.contains(name) {
                found.insert(name)
                if !Mirror(reflecting: c.value).children.isEmpty { built.insert(name) }  // a non-nil optional
            }
            walk(c.value)
        }
        XCTAssertEqual(found, names, "engine properties renamed")
        return (built, buffers)
    }

    /// A backend's workspace appears on its first step, not before, and later switches reuse every buffer.
    func testEachBackendBuildsItsWorkspaceOnFirstUseOnly() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let (mesh, frames) = Self.makeScene(n: 8, shuffled: false, frames: 2)
        for first in Self.backends {
            let e = try engine(device, mesh, first)
            var expected = Self.workspaces[first]!
            XCTAssertEqual(Self.inspect(e).built, expected, "created with \(first)")
            for b in Self.backends where b != first {
                e.config.backend = b
                XCTAssertEqual(Self.inspect(e).built, expected, "\(first) -> \(b): built before its first step")
                _ = e.detect(positions: frames[0])
                expected.formUnion(Self.workspaces[b]!)
                XCTAssertEqual(Self.inspect(e).built, expected, "\(first) -> \(b): first step")
            }
            let held = Self.inspect(e).buffers
            for b in Self.backends + Self.backends {
                e.config.backend = b
                _ = e.detect(positions: frames[1])
                e.reset()
            }
            XCTAssertEqual(Self.inspect(e).buffers, held, "created with \(first): switching back replaced or added a buffer")
        }
    }

    /// Every pair inside the radius, by brute force on the CPU: faces not incident to a vertex, and
    /// edges sharing no vertex. Also the most pairs any one vertex or edge has, and how close the
    /// nearest candidate comes to the radius from either side. Candidates come from a grid of their
    /// lower xy corners.
    private static func pairsInRadius(_ mesh: CollisionMesh, _ p: [Float]) -> (keys: Keys, most: Int, margin: Float) {
        let x = (0..<mesh.vertexCount).map { SIMD3(p[$0 * 3], p[$0 * 3 + 1], p[$0 * 3 + 2]) }
        let faces = stride(from: 0, to: mesh.faces.count, by: 3).map { mesh.faces[$0 ..< $0 + 3].map(Int.init) }
        let edges = stride(from: 0, to: mesh.edges.count, by: 2).map { mesh.edges[$0 ..< $0 + 2].map(Int.init) }
        func box(_ c: [Int]) -> (lo: SIMD2<Float>, hi: SIMD2<Float>) {
            (SIMD2(c.map { x[$0].x }.min()!, c.map { x[$0].y }.min()!), SIMD2(c.map { x[$0].x }.max()!, c.map { x[$0].y }.max()!))
        }
        let cell: Float = 0.05
        func key(_ v: SIMD2<Float>) -> SIMD2<Int> { SIMD2(Int((v.x / cell).rounded(.down)), Int((v.y / cell).rounded(.down))) }
        // A candidate within `reach` has its lower corner between the query's lower corner minus
        // (reach + widest candidate) and its upper corner plus reach. Reaching 1 mm past the radius
        // makes `margin` cover every pair that could round to the other side of it.
        let reach = radius + 0.001
        func grid(_ prims: [[Int]]) -> (buckets: [SIMD2<Int>: [Int]], widest: Float) {
            var buckets = [SIMD2<Int>: [Int]](), widest: Float = 0
            for (i, c) in prims.enumerated() {
                let b = box(c)
                buckets[key(b.lo), default: []].append(i)
                widest = max(widest, (b.hi - b.lo).max())
            }
            return (buckets, widest)
        }
        func near(_ q: [Int], _ g: (buckets: [SIMD2<Int>: [Int]], widest: Float)) -> [Int] {
            let b = box(q), from = key(b.lo - (reach + g.widest)), to = key(b.hi + reach)
            return (from.x...to.x).flatMap { i in (from.y...to.y).flatMap { j in g.buckets[SIMD2(i, j)] ?? [] } }
        }
        let faceGrid = grid(faces), edgeGrid = grid(edges)
        var vt = [UInt64](), ee = [UInt64](), margin = Float.infinity
        var count = [Int](repeating: 0, count: mesh.vertexCount + mesh.edgeCount)
        func test(_ d2: Float) -> Bool {
            margin = min(margin, abs(d2.squareRoot() - radius))
            return d2 < radius * radius
        }
        for v in 0..<mesh.vertexCount {
            for t in near([v], faceGrid) where !faces[t].contains(v) {
                let f = faces[t]
                if test(pointTriangleDistSq(x[v], x[f[0]], x[f[1]], x[f[2]])) { vt.append(UInt64(v) << 32 | UInt64(t)); count[v] += 1 }
            }
        }
        for (a, ea) in edges.enumerated() {
            for b in near(ea, edgeGrid) where b > a && !edges[b].contains(where: ea.contains) {
                let eb = edges[b]
                if test(segmentDistSq(x[ea[0]], x[ea[1]], x[eb[0]], x[eb[1]])) {
                    ee.append(UInt64(a) << 32 | UInt64(b))
                    count[mesh.vertexCount + a] += 1
                    count[mesh.vertexCount + b] += 1
                }
            }
        }
        return (Keys(vt: vt.sorted(), ee: ee.sorted()), count.max() ?? 0, margin)
    }

    /// Squared distance from p to triangle abc (Ericson, Real-Time Collision Detection 5.1.5).
    private static func pointTriangleDistSq(_ p: SIMD3<Float>, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> Float {
        func d2(_ q: SIMD3<Float>) -> Float { let d = p - q; return (d * d).sum() }
        func dot(_ u: SIMD3<Float>, _ v: SIMD3<Float>) -> Float { (u * v).sum() }
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = dot(ab, ap), d2v = dot(ac, ap)
        if d1 <= 0 && d2v <= 0 { return d2(a) }
        let bp = p - b, d3 = dot(ab, bp), d4 = dot(ac, bp)
        if d3 >= 0 && d4 <= d3 { return d2(b) }
        let vc = d1 * d4 - d3 * d2v
        if vc <= 0 && d1 >= 0 && d3 <= 0 { return d2(a + ab * (d1 / (d1 - d3))) }
        let cp = p - c, d5 = dot(ab, cp), d6 = dot(ac, cp)
        if d6 >= 0 && d5 <= d6 { return d2(c) }
        let vb = d5 * d2v - d1 * d6
        if vb <= 0 && d2v >= 0 && d6 <= 0 { return d2(a + ac * (d2v / (d2v - d6))) }
        let va = d3 * d6 - d5 * d4
        if va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0 { return d2(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))) }
        let s = 1 / (va + vb + vc)
        return d2(a + ab * (vb * s) + ac * (vc * s))
    }

    /// Squared distance between segments p0p1 and q0q1 (Ericson 5.1.9).
    private static func segmentDistSq(_ p0: SIMD3<Float>, _ p1: SIMD3<Float>, _ q0: SIMD3<Float>, _ q1: SIMD3<Float>) -> Float {
        let d1 = p1 - p0, d2 = q1 - q0, r = p0 - q0
        let a = (d1 * d1).sum(), e = (d2 * d2).sum(), f = (d2 * r).sum(), c = (d1 * r).sum(), b = (d1 * d2).sum()
        let den = a * e - b * b
        var s: Float = den > 0 ? min(max((b * f - c * e) / den, 0), 1) : 0
        var t = (b * s + f) / e
        if t < 0 { t = 0; s = min(max(-c / a, 0), 1) } else if t > 1 { t = 1; s = min(max((b - c) / a, 0), 1) }
        let d = (p0 + d1 * s) - (q0 + d2 * t)
        return (d * d).sum()
    }
}

/// Deterministic generator for reproducible jitter and labels.
private struct SplitMix: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func jitter(_ amplitude: Float) -> Float {
        (Float(next() >> 40) / Float(1 << 24) * 2 - 1) * amplitude
    }
}
