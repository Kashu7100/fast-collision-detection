import Foundation
import Metal
import FastCollision

// Memory audit: which of a detector's buffers could all worlds share?
//
// The buffers are found by reflecting over the engine's stored properties (including private,
// lazy and nested ones such as the BVH8, grid-hash and meshlet-knn sets), deduplicated by object
// identity. Each buffer is then classified from its bytes and its bindings, not its name:
//   shared-topology   bound by the backend, unchanged by a full reset + rollout, and identical
//                     in two worlds built from the same mesh
//   per-world-state   bound and changed by the GPU or CPU during the rollout
//   per-world-const   bound and unchanged, but different between the two worlds
//   unbound           allocated by the engine but never bound by this backend during the rollout
//   held-once         the same object in both worlds (clones share it), so not per-world memory
// Caller arrays (positions, pair outputs, counters) are listed separately as per-world I/O.

/// Every MTLBuffer reachable from `root`, with the stored-property path that holds it.
func reachableBuffers(_ root: Any, name: String) -> [(String, MTLBuffer)] {
    var out = [(String, MTLBuffer)]()
    var seenBuffers = Set<ObjectIdentifier>()
    var seenObjects = Set<ObjectIdentifier>()
    func clean(_ label: String) -> String {
        label.replacingOccurrences(of: "$__lazy_storage_$_", with: "")
    }
    func visit(_ value: Any, _ path: String, _ depth: Int) {
        if depth > 8 { return }
        if let b = value as? MTLBuffer {
            if seenBuffers.insert(ObjectIdentifier(b)).inserted { out.append((path, b)) }
            return
        }
        if value is MTLDevice || value is MTLCommandQueue || value is MTLComputePipelineState || value is MTLLibrary {
            return
        }
        let m = Mirror(reflecting: value)
        switch m.displayStyle {
        case .class?:
            guard seenObjects.insert(ObjectIdentifier(value as AnyObject)).inserted else { return }
        case .collection?, .set?, .dictionary?:
            // Host-side topology arrays (Float / UInt32) hold no buffers; skip them.
            if m.children.count > 64 { return }
        default:
            break
        }
        for c in m.children {
            let label = c.label.map(clean) ?? "?"
            visit(c.value, label == "some" ? path : "\(path).\(label)", depth + 1)
        }
    }
    visit(root, name, 0)
    return out
}

/// 64-bit content hash of a buffer (private buffers are copied out through a blit).
final class BufferHasher {
    let device: MTLDevice
    let queue: MTLCommandQueue
    private var staging: MTLBuffer?
    init(device: MTLDevice, queue: MTLCommandQueue) {
        self.device = device
        self.queue = queue
    }
    func hash(_ b: MTLBuffer) -> UInt64 {
        var src = b
        if b.storageMode == .private {
            if staging == nil || staging!.length < b.length {
                staging = device.makeBuffer(length: b.length, options: .storageModeShared)
            }
            let cb = queue.makeCommandBuffer()!
            let blit = cb.makeBlitCommandEncoder()!
            blit.copy(from: b, sourceOffset: 0, to: staging!, destinationOffset: 0, size: b.length)
            blit.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            src = staging!
        }
        var h: UInt64 = 0xcbf29ce484222325
        let words = b.length / 8
        let p = src.contents()
        let w = p.assumingMemoryBound(to: UInt64.self)
        for i in 0..<words {
            h = (h ^ w[i]) &* 0x100000001b3
            h ^= h >> 29
        }
        let tail = p.advanced(by: words * 8).assumingMemoryBound(to: UInt8.self)
        for i in 0..<(b.length - words * 8) { h = (h ^ UInt64(tail[i])) &* 0x100000001b3 }
        return h
    }
}

func auditMemory(path: String, device: MTLDevice, queue: MTLCommandQueue, worlds: [World], pair first: Int = 0,
                 label: (String, Int),
                 before: Int, created: Int, worldCount: Int,
                 runStep: (Int) throws -> Void, steps: Int) throws {
    guard worlds.count >= first + 2 else { throw Failure("--audit needs at least \(first + 2) worlds") }
    let pair = [worlds[first], worlds[first + 1]]
    // The timed rollouts ran first, so lazily built backend buffers exist by now.
    let inv = pair.map { reachableBuffers($0.engine, name: "engine") }
    guard inv[0].count == inv[1].count, zip(inv[0], inv[1]).allSatisfy({ $0.0 == $1.0 && $0.1.length == $1.1.length }) else {
        throw Failure("worlds 0 and 1 hold different buffer layouts")
    }
    let hasher = BufferHasher(device: device, queue: queue)
    for w in worlds { w.engine.reset() }
    let initial = inv.map { $0.map { hasher.hash($0.1) } }
    var changed = [Bool](repeating: false, count: inv[0].count)
    let logs = [BindingLog(), BindingLog()]
    pair[0].bindingLog = logs[0]
    pair[1].bindingLog = logs[1]
    for t in 0..<steps {
        try runStep(t)
        for k in 0..<2 {
            for (j, (_, b)) in inv[k].enumerated() where !changed[j] && hasher.hash(b) != initial[k][j] {
                changed[j] = true
            }
        }
    }
    pair[0].bindingLog = nil
    pair[1].bindingLog = nil

    let mib = 1048576.0
    var rows = [String]()
    var classBytes = [String: Int]()
    var classLength = [String: Int]()
    for (j, (name, b)) in inv[0].enumerated() {
        let bound = logs[0].bound.contains(ObjectIdentifier(b)) || logs[1].bound.contains(ObjectIdentifier(inv[1][j].1))
        let same = initial[0][j] == initial[1][j]
        let once = b === inv[1][j].1
        let cls = once ? "held-once" : !bound ? "unbound" : changed[j] ? "per-world-state" : same ? "shared-topology" : "per-world-const"
        classBytes[cls, default: 0] += b.allocatedSize
        classLength[cls, default: 0] += b.length
        rows.append(String(format: "%@,%d,detail,%@,%@,%d,%d,%d,%d,%d,%@", label.0, label.1, name,
                           b.storageMode == .private ? "private" : "shared", b.length, b.allocatedSize,
                           bound ? 1 : 0, changed[j] ? 1 : 0, same ? 1 : 0, cls))
    }
    for (name, b) in pair[0].callerBuffers {
        classBytes["caller-io", default: 0] += b.allocatedSize
        classLength["caller-io", default: 0] += b.length
        rows.append(String(format: "%@,%d,detail,%@,shared,%d,%d,1,1,0,caller-io", label.0, label.1, name, b.length, b.allocatedSize))
    }
    for cls in ["shared-topology", "per-world-state", "per-world-const", "unbound", "held-once", "caller-io"] {
        rows.append(String(format: "%@,%d,class,%@,,%d,%d,,,,%.4f MiB", label.0, label.1, cls,
                           classLength[cls, default: 0], classBytes[cls, default: 0],
                           Double(classBytes[cls, default: 0]) / mib))
    }
    // Reconcile with the device counter: engine buffers vs the per-world creation delta, which
    // also holds pipelines and the library's own allocations (shared, so they amortize).
    let engineBytes = zip(inv[0], inv[1]).reduce(0) { $0 + ($1.0.1 === $1.1.1 ? 0 : $1.0.1.allocatedSize) }
    rows.append(String(format: "%@,%d,reconcile,engine-buffers-per-world,,,%d,,,,%.4f MiB", label.0, label.1, engineBytes,
                       Double(engineBytes) / mib))
    rows.append(String(format: "%@,%d,reconcile,created-delta-per-world,,,%d,,,,%.4f MiB (%d worlds)", label.0, label.1,
                       (created - before) / worldCount, Double(created - before) / mib / Double(worldCount), worldCount))
    try appendCSV(path, header: "mode,vertices,kind,name,storage,length,allocated,bound,changed,same_in_two_worlds,class",
                  rows: rows)
}

/// Replays sampled worlds alone, from reset, with the same inputs, and compares final pair sets.
func spotCheck(path: String, device: MTLDevice, queue: MTLCommandQueue, mesh: CollisionMesh, config: CollisionConfig,
               frames: [[Float]], worlds: [World], steps: Int, label: (String, Int, Int, String)) throws {
    func runAlone(_ w: Int) throws -> (vt: [UInt64], ee: [UInt64]) {
        let engine = try FastCollisionEngine(device: device, queue: queue, mesh: mesh, config: config)
        let ref = World(engine: engine, device: device)
        ref.engine.reset()
        for t in 0..<steps {
            frames[t + w % 8].withUnsafeBytes { ref.positions.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
            let any = ref.encode(enc)
            enc.endEncoding()
            if any {
                cb.commit()
                cb.waitUntilCompleted()
                if cb.status != .completed { throw Failure("reference command buffer failed") }
            }
        }
        return ref.pairKeys()
    }
    func diff(_ a: [UInt64], _ b: [UInt64]) -> Int { Set(a).symmetricDifference(Set(b)).count }
    let n = worlds.count
    let sample = Array(Set([0, 1, 7, n / 2, n - 1].filter { $0 < n })).sorted()
    let batch = worlds.map { $0.pairKeys() }
    var rows = [String]()
    for w in sample {
        let a = try runAlone(w), b = try runAlone(w)
        let twin = w + 8 < n ? w + 8 : (w >= 8 ? w - 8 : -1)
        let tv = twin >= 0 ? diff(batch[w].vt, batch[twin].vt) : -1
        let te = twin >= 0 ? diff(batch[w].ee, batch[twin].ee) : -1
        rows.append(String(format: "%@,%d,%d,%d,%@,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
            label.0, label.1, n, label.2, label.3, w, batch[w].vt.count, batch[w].ee.count,
            diff(batch[w].vt, a.vt), diff(batch[w].ee, a.ee), diff(a.vt, b.vt), diff(a.ee, b.ee), twin, tv, te,
            Set(batch[w].vt).count == batch[w].vt.count && Set(batch[w].ee).count == batch[w].ee.count ? 1 : 0))
    }
    try appendCSV(path, header: "mode,vertices,worlds,streams,variant,world,vt_pairs,ee_pairs,vt_diff_vs_alone,ee_diff_vs_alone,"
                  + "vt_diff_alone_rerun,ee_diff_alone_rerun,twin_world,vt_diff_vs_twin,ee_diff_vs_twin,no_duplicates",
                  rows: rows)
}
