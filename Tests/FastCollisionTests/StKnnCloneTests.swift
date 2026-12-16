import FastCollision
import Metal
import XCTest

/// `FastCollisionEngine(cloning:)` shares only the read-only ST-kNN tables with its source. Each
/// clone must start cold, keep every buffer a kernel or `reset()` writes to itself, and find the
/// contacts an engine created from the mesh finds, whatever its source does meanwhile.
final class StKnnCloneTests: XCTestCase {
    private typealias Fixture = LazyWorkspaceTests

    /// The workspace tables a clone binds from its source; nil in both when not built for this mesh.
    private static let sharedNames: Set<String> = [
        "vertPerm", "facePerm", "edgePerm", "faces", "edges", "faceEdges",
        "vertFace2", "vertGraph8", "vertAdj8", "faceAdj4", "edgeAdj8", "bodyIds",
    ]

    private static func config(_ backend: CollisionBackend = .stKnn) -> CollisionConfig {
        CollisionConfig(backend: backend, queryRadius: 0.0075)
    }

    /// The ST-kNN workspace's buffers by property name (nil optionals left out), and its remap flag.
    private static func workspace(_ engine: FastCollisionEngine) -> (buffers: [String: MTLBuffer], remap: Bool) {
        guard let opt = Mirror(reflecting: engine).children.first(where: { $0.label == "stKnn" })?.value,
              let ws = Mirror(reflecting: opt).children.first?.value else {
            XCTFail("engine has no ST-kNN workspace")
            return ([:], false)
        }
        var buffers = [String: MTLBuffer](), remap = false
        for c in Mirror(reflecting: ws).children {
            guard let label = c.label else { continue }
            if label == "remap", let flag = c.value as? Bool { remap = flag }
            if let b = c.value as? MTLBuffer {
                buffers[label] = b
            } else if let b = Mirror(reflecting: c.value).children.first?.value as? MTLBuffer {
                buffers[label] = b
            }
        }
        return (buffers, remap)
    }

    private static func bytes(_ b: MTLBuffer) -> Data {
        Data(bytes: b.contents(), count: b.length)
    }

    /// The only buffers a clone and its source both reach are the shared tables, and those are the
    /// same objects; the Morton-remapped topology (shuffled labels) and body labels are covered.
    func testCloneSharesOnlyTheReadOnlyTables() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        for (n, shuffled) in [(8, false), (24, true)] {
            let (mesh, frames) = Fixture.makeScene(n: n, shuffled: shuffled, frames: 2)
            for bodies in [false, true] {
                // Each sheet is one body; the filter keeps the cross-sheet contacts the scene has.
                var cfg = Self.config()
                if bodies { cfg.bodyFilter = .externalOnly }
                let source = try FastCollisionEngine(device: device, mesh: mesh, config: cfg,
                                                     bodyIds: bodies ? mesh.compIds : nil)
                _ = source.detect(positions: frames[0])
                let clone = try FastCollisionEngine(cloning: source)
                let ctx = "\(mesh.vertexCount) vertices, body labels \(bodies)"
                XCTAssertTrue(clone.queue === source.queue, ctx)
                XCTAssertTrue(clone.mesh.faces == mesh.faces && clone.config.backend == .stKnn, ctx)
                XCTAssertEqual(clone.config.bodyFilter, cfg.bodyFilter, ctx)

                let s = Self.workspace(source), c = Self.workspace(clone)
                XCTAssertEqual(s.remap, shuffled, "\(ctx): the shuffled mesh must take the remapped path")
                XCTAssertEqual(c.remap, s.remap, ctx)
                XCTAssertEqual(s.buffers["bodyIds"] != nil, bodies, ctx)
                for name in Self.sharedNames {
                    XCTAssertEqual(s.buffers[name] == nil, c.buffers[name] == nil, "\(ctx): \(name)")
                    if let a = s.buffers[name], let b = c.buffers[name] { XCTAssertTrue(a === b, "\(ctx): \(name) not shared") }
                }
                for (name, b) in c.buffers where !Self.sharedNames.contains(name) {
                    XCTAssertFalse(s.buffers[name] === b, "\(ctx): \(name) is per-world but shared")
                }
                XCTAssertEqual(c.buffers["pos"] != nil, shuffled, ctx)

                let shared = Set(Self.sharedNames.compactMap { s.buffers[$0] }.map { ObjectIdentifier($0) })
                let common = Fixture.inspect(source).buffers.intersection(Fixture.inspect(clone).buffers)
                XCTAssertEqual(common, shared, "\(ctx): buffers reachable from both engines")
            }
        }
    }

    /// A clone of a source with history starts like a new engine and stays on its own frames while
    /// the source steps on other frames, is reset, switches and is released, and while the clone
    /// itself switches to BVH8 and back. No kernel writes a shared table.
    func testCloneStartsColdAndIgnoresItsSource() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        for (n, shuffled) in [(8, false), (24, true)] {
            let (mesh, frames) = Fixture.makeScene(n: n, shuffled: shuffled, frames: 8)
            let truth = frames.map { Fixture.pairsInRadius(mesh, $0).keys }
            var source: FastCollisionEngine? = try FastCollisionEngine(device: device, mesh: mesh, config: Self.config())
            for t in 0..<4 { _ = source!.detect(positions: frames[t]) }
            let clone = try FastCollisionEngine(cloning: source!)
            let ctx = "\(mesh.vertexCount) vertices"

            // Cold: the source's candidate lists are filled, the clone's are all empty slots.
            let filled = Self.workspace(source!).buffers, cold = Self.workspace(clone).buffers
            XCTAssertTrue(Self.bytes(filled["eeCandA"]!).contains { $0 != 0xFF }, "\(ctx): source has no history")
            for name in ["vtCandA", "vtCandB", "eeCandA", "eeCandB"] {
                XCTAssertTrue(Self.bytes(cold[name]!).allSatisfy { $0 == 0xFF }, "\(ctx): clone \(name) not empty")
            }
            let tables = Self.sharedNames.compactMap { cold[$0] }
            let before = tables.map(Self.bytes)

            func check(_ e: FastCollisionEngine, _ t: Int, _ what: String) {
                let k = Fixture.keys(e.detect(positions: frames[t]))
                XCTAssertTrue(Fixture.plausible(k, truth[t]), "\(ctx), \(what), step \(t): \(k.vt.count)/\(k.ee.count) pairs, \(truth[t].vt.count)/\(truth[t].ee.count) in the radius")
            }
            let fresh = try FastCollisionEngine(device: device, mesh: mesh, config: Self.config())
            for t in 0..<3 {
                check(clone, t, "clone")
                check(fresh, t, "new engine")
                _ = source!.detect(positions: frames[7 - t])  // the source moves the other way
            }
            source!.reset()
            check(clone, 3, "clone after the source's reset")
            source!.config.backend = .bvh8
            _ = source!.detect(positions: frames[0])
            check(clone, 4, "clone after the source switched")
            source = nil
            check(clone, 5, "clone after the source was released")
            clone.reset()
            for t in 6..<8 { check(clone, t, "clone after its own reset") }

            // The clone switches too: BVH8 builds its own buffers and must match a new BVH8 engine
            // exactly (at most 4 candidates per query, see LazyWorkspaceTests), then ST-kNN resumes.
            clone.config.backend = .bvh8
            let bvh = try FastCollisionEngine(device: device, mesh: mesh, config: Self.config(.bvh8))
            for t in 0..<2 {
                XCTAssertEqual(Fixture.keys(clone.detect(positions: frames[t])), Fixture.keys(bvh.detect(positions: frames[t])),
                               "\(ctx), clone switched to BVH8, step \(t)")
            }
            clone.config.backend = .stKnn
            clone.reset()
            for t in 2..<4 { check(clone, t, "clone switched back to ST-kNN") }

            XCTAssertEqual(tables.map(Self.bytes), before, "\(ctx): a shared table changed")
        }
    }

    /// Only ST-kNN worlds share tables: any other backend, also one switched to at runtime, throws.
    func testOnlyStKnnEnginesCanBeCloned() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        let (mesh, _) = Fixture.makeScene(n: 8, shuffled: false, frames: 1)
        for b in [CollisionBackend.bvh8, .gridHash, .meshletKnn] {
            let e = try FastCollisionEngine(device: device, mesh: mesh, config: Self.config(b))
            XCTAssertThrowsError(try FastCollisionEngine(cloning: e), "\(b)")
        }
        let switched = try FastCollisionEngine(device: device, mesh: mesh, config: Self.config())
        switched.config.backend = .bvh8
        XCTAssertThrowsError(try FastCollisionEngine(cloning: switched), "switched to bvh8")
        switched.config.backend = .stKnn
        XCTAssertNoThrow(try FastCollisionEngine(cloning: switched), "switched back to ST-kNN")
    }
}
