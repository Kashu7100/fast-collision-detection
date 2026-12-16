// Independent Metal detectors, one position buffer and one output set per world.
// Metal counterpart of bench/multi_env/bench.cpp (#152). Run each configuration in a fresh
// process. See README.md for measurement boundaries.
//
//   multi-env-metal MODE GRID_SIDE WORLDS STREAMS [options]
//
// STREAMS is the number of MTLCommandQueues. The CSV row on stdout has exactly the columns of
// bench/multi_env/results.csv. Options:
//   --variant V      queues (default) | shared-encoder | cb-per-world | threads | interleaved |
//                    pass-descriptor | sampled
//   --extra PATH     append a row with host/GPU timing splits to PATH
//   --trace PATH     append one row per committed command buffer (timed steps) to PATH
//   --counters PATH  sample GPU timestamps at each world's encoder boundaries (perturbs timing)
//   --audit PATH     append a buffer-by-buffer memory inventory of worlds 0 and 1 to PATH
//   --check PATH     replay sampled worlds alone and compare their final pair sets
//   --rollouts N     timed rollouts (default 5)
//   --preheat-ms MS  run untimed batch steps for MS milliseconds first (default 0, as in #152)
import Foundation
import Metal
import QuartzCore
import FastCollision
import MevScenes

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ d: String) { description = d }
}

struct Mode {
    let name: String
    let backend: CollisionBackend
    let hashStride: Int
    let bvhStride: Int
    let fastBudget: Bool
    /// Worlds 1... are `FastCollisionEngine(cloning:)` world 0 and share its read-only ST-kNN tables.
    var shared = false
}

// Same settings as #152's modes and the Suite v3 rows of Sources/fcd-bench/main.swift.
let modes: [Mode] = [
    Mode(name: "hash", backend: .stKnn, hashStride: 2, bvhStride: 1, fastBudget: false),
    Mode(name: "fast", backend: .stKnn, hashStride: 6, bvhStride: 1, fastBudget: true),
    Mode(name: "meshlet", backend: .meshletKnn, hashStride: 2, bvhStride: 1, fastBudget: false),
    Mode(name: "bvh", backend: .bvh8, hashStride: 2, bvhStride: 1, fastBudget: false),
    Mode(name: "amort", backend: .bvh8, hashStride: 2, bvhStride: 2, fastBudget: false),
    Mode(name: "grid", backend: .gridHash, hashStride: 2, bvhStride: 1, fastBudget: false),
    // Not in the default sweep: as #200's CUDA `hash-shared` and `fast-shared`.
    Mode(name: "hash-shared", backend: .stKnn, hashStride: 2, bvhStride: 1, fastBudget: false, shared: true),
    Mode(name: "fast-shared", backend: .stKnn, hashStride: 6, bvhStride: 1, fastBudget: true, shared: true),
]

enum Variant: String {
    /// STREAMS queues; worlds round-robin; one command buffer per queue per step holding one
    /// concurrent compute encoder per world. Each queue's buffer is committed once encoded.
    case queues
    /// As `queues`, but all worlds of a queue share one concurrent compute encoder.
    case sharedEncoder = "shared-encoder"
    /// One command buffer per world (queue = world % STREAMS), committed as soon as it is encoded.
    case cbPerWorld = "cb-per-world"
    /// As `queues`, but each queue is encoded and committed on its own CPU thread.
    case threads
    /// Prototype: worlds of a queue are recorded, then replayed into one encoder stage by stage,
    /// so the batch has one barrier per stage instead of one per stage per world.
    case interleaved
    /// As `queues`, but each encoder comes from an MTLComputePassDescriptor (no sampling).
    case passDescriptor = "pass-descriptor"
    /// As `queues`, with stage-boundary timestamps on every encoder during the timed rollouts.
    case sampled
}

struct Options {
    var mode: Mode
    var n: Int
    var worlds: Int
    var streams: Int
    var variant = Variant.queues
    var rollouts = 5
    var preheatMs = 0
    var extraPath: String?
    var tracePath: String?
    var countersPath: String?
    var auditPath: String?
    var checkPath: String?
}

func parseOptions() throws -> Options {
    var a = Array(CommandLine.arguments.dropFirst())
    func number(_ s: String, _ limit: Int) throws -> Int {
        guard let v = Int(s), v >= 1, v <= limit else { throw Failure("argument outside supported range (see README)") }
        return v
    }
    guard a.count >= 4 else { throw Failure("usage: multi-env-metal MODE GRID_SIDE WORLDS STREAMS [options]") }
    guard let mode = modes.first(where: { $0.name == a[0] }) else { throw Failure("unknown mode") }
    let n = try number(a[1], 128), worlds = try number(a[2], 4096)
    let streams = try number(a[3], worlds)
    if n < 16 { throw Failure("minimum grid side is 16") }
    var o = Options(mode: mode, n: n, worlds: worlds, streams: streams)
    a.removeFirst(4)
    while !a.isEmpty {
        let flag = a.removeFirst()
        guard !a.isEmpty else { throw Failure("missing value for \(flag)") }
        let value = a.removeFirst()
        switch flag {
        case "--variant":
            guard let v = Variant(rawValue: value) else { throw Failure("unknown variant \(value)") }
            o.variant = v
        case "--rollouts": o.rollouts = try number(value, 100)
        case "--preheat-ms": o.preheatMs = try number(value, 600_000)
        case "--extra": o.extraPath = value
        case "--trace": o.tracePath = value
        case "--counters": o.countersPath = value
        case "--audit": o.auditPath = value
        case "--check": o.checkPath = value
        default: throw Failure("unknown option \(flag)")
        }
    }
    if o.countersPath != nil && ![.queues, .cbPerWorld].contains(o.variant) {
        throw Failure("--counters needs one encoder per world (variant queues or cb-per-world)")
    }
    return o
}

/// Appends `row` to a CSV file, writing `header` first when the file is new.
func appendCSV(_ path: String, header: String, rows: [String]) throws {
    let fm = FileManager.default
    if !fm.fileExists(atPath: path) {
        try (header + "\n").write(toFile: path, atomically: true, encoding: .utf8)
    }
    guard let h = FileHandle(forWritingAtPath: path) else { throw Failure("cannot open \(path)") }
    defer { try? h.close() }
    h.seekToEndOfFile()
    h.write(rows.map { $0 + "\n" }.joined().data(using: .utf8)!)
}

func median(_ xs: [Double]) -> Double {
    let s = xs.sorted()
    return s.isEmpty ? .nan : s[s.count / 2]
}

/// Total length of the union of [start, end] intervals.
func unionLength(_ intervals: [(Double, Double)]) -> Double {
    var total = 0.0
    var curStart = -Double.infinity, curEnd = -Double.infinity
    for (s, e) in intervals.sorted(by: { $0.0 < $1.0 }) {
        if s > curEnd {
            if curEnd > curStart { total += curEnd - curStart }
            curStart = s; curEnd = e
        } else {
            curEnd = max(curEnd, e)
        }
    }
    if curEnd > curStart { total += curEnd - curStart }
    return total
}

/// `ioreg` GPU utilization, logged next to each row; nil when unavailable.
func gpuUtilization() -> Int? {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/sbin/ioreg")
    p.arguments = ["-r", "-d", "1", "-c", "IOAccelerator"]
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = FileHandle.nullDevice
    guard (try? p.run()) != nil else { return nil }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    let s = String(decoding: data, as: UTF8.self)
    guard let r = s.range(of: "\"Device Utilization %\"=") else { return nil }
    return Int(s[r.upperBound...].prefix { $0.isNumber })
}

/// One independent world: its own detector, positions, pair arrays and counters.
final class World {
    let engine: FastCollisionEngine
    let positions: MTLBuffer
    let vtV, vtF, ee0, ee1, counters: MTLBuffer
    /// Largest count the engine may write into these arrays (both poses on swept BVH8 frames).
    let vtCapacity, eeCapacity: Int

    /// Set by the memory audit to log the buffers this world's engine binds.
    var bindingLog: BindingLog?

    init(engine: FastCollisionEngine, device: MTLDevice) {
        self.engine = engine
        vtCapacity = engine.resultVtCapacity
        eeCapacity = engine.resultEeCapacity
        func buffer(_ bytes: Int) -> MTLBuffer {
            let b = device.makeBuffer(length: max(16, bytes), options: .storageModeShared)!
            memset(b.contents(), 0, b.length)
            return b
        }
        positions = buffer(engine.mesh.vertexCount * 12)
        vtV = buffer(vtCapacity * 4)
        vtF = buffer(vtCapacity * 4)
        ee0 = buffer(eeCapacity * 4)
        ee1 = buffer(eeCapacity * 4)
        // The standalone path uses 64 bytes; the kernels read [0] (VT) and [1] (EE).
        counters = buffer(64)
    }

    var callerBuffers: [(String, MTLBuffer)] {
        [("caller.positions", positions), ("caller.vtV", vtV), ("caller.vtF", vtF),
         ("caller.ee0", ee0), ("caller.ee1", ee1), ("caller.counters", counters)]
    }

    @discardableResult
    func encode(_ enc: MTLComputeCommandEncoder) -> Bool {
        let target = bindingLog.map { BindingRecorder(enc, log: $0).asComputeEncoder } ?? enc
        return engine.encodeDetect(encoder: target, positions: positions, vtPairV: vtV, vtPairF: vtF,
                                   eePair0: ee0, eePair1: ee1, counters: counters)
    }

    var found: (vt: UInt32, ee: UInt32) {
        let c = counters.contents().assumingMemoryBound(to: UInt32.self)
        return (c[0], c[1])
    }

    /// Sorted packed pair keys of the current output (VT: v << 32 | f; EE: lo << 32 | hi).
    func pairKeys() -> (vt: [UInt64], ee: [UInt64]) {
        let (cv, ce) = found
        let nv = min(Int(cv), vtCapacity), ne = min(Int(ce), eeCapacity)
        let v = vtV.contents().assumingMemoryBound(to: UInt32.self)
        let f = vtF.contents().assumingMemoryBound(to: UInt32.self)
        let a = ee0.contents().assumingMemoryBound(to: UInt32.self)
        let b = ee1.contents().assumingMemoryBound(to: UInt32.self)
        let vt = (0..<nv).map { UInt64(v[$0]) << 32 | UInt64(f[$0]) }.sorted()
        let ee = (0..<ne).map { i -> UInt64 in
            let lo = min(a[i], b[i]), hi = max(a[i], b[i])
            return UInt64(lo) << 32 | UInt64(hi)
        }.sorted()
        return (vt, ee)
    }
}

/// Per-step timing of one batch. Times are host seconds (CACurrentMediaTime base).
struct StepTiming {
    var t0 = 0.0, hostEnd = 0.0, done = 0.0
    var cbs: [(queue: Int, worlds: Int, encStart: Double, encEnd: Double, gpuStart: Double, gpuEnd: Double)] = []
    /// #152's interval analogue: first encode to the last GPU completion (host submission included).
    var batch: Double { cbs.isEmpty ? hostEnd - t0 : cbs.map(\.gpuEnd).max()! - t0 }
    var gpuSpan: Double { cbs.isEmpty ? 0 : cbs.map(\.gpuEnd).max()! - cbs.map(\.gpuStart).min()! }
    var gpuBusy: Double { unionLength(cbs.map { ($0.gpuStart, $0.gpuEnd) }) }
    var host: Double { hostEnd - t0 }
}

let opt: Options
do { opt = try parseOptions() } catch {
    FileHandle.standardError.write("multi-env-metal: \(error)\n".data(using: .utf8)!)
    exit(1)
}

func run() throws {
    let warm = 6, timed = 24
    let radius: Float = 0.0075, dt: Float = 1.0 / 300.0
    let mode = opt.mode, n = opt.n, worldCount = opt.worlds
    let utilBefore = gpuUtilization() ?? -1

    // Keep r/h and the layer gap fixed across resolutions. At n=64 this is Suite v3 S1.
    let vCount = Int(mev_cloth_vertex_count(Int32(n))), fCount = Int(mev_cloth_face_count(Int32(n)))
    var rest = [Float](repeating: 0, count: vCount * 3)
    var faces = [UInt32](repeating: 0, count: fCount * 3)
    mev_make_two_layer_cloth(Int32(n), 0.6 * Float(n - 1) / 63.0, &rest, &faces)
    // World i starts at step i modulo 8; worlds >= 8 repeat the first eight inputs.
    let frames: [[Float]] = (0..<(warm + timed + 8)).map { t in
        var out = [Float](repeating: 0, count: vCount * 3)
        mev_two_layer_shear_frame(rest, Int32(n), Int32(t), dt, &out)
        return out
    }
    let mesh = CollisionMesh(restPositions: rest, faces: faces)
    let config = CollisionConfig(backend: mode.backend, queryRadius: radius, hashStride: mode.hashStride,
                                 bvhStride: mode.bvhStride, fastBudget: mode.fastBudget)

    guard let device = MTLCreateSystemDefaultDevice() else { throw Failure("no Metal device") }
    let mib = 1048576.0
    let queueDepth = max(64, worldCount / opt.streams + 8)
    let queues = (0..<opt.streams).map { _ in device.makeCommandQueue(maxCommandBufferCount: queueDepth)! }
    let before = device.currentAllocatedSize
    var engines = [FastCollisionEngine]()
    for i in 0..<worldCount {
        engines.append(try mode.shared && i > 0
            ? FastCollisionEngine(cloning: engines[0], queue: queues[0])
            : FastCollisionEngine(device: device, queue: queues[0], mesh: mesh, config: config))
    }
    let created = device.currentAllocatedSize
    let worlds = engines.map { World(engine: $0, device: device) }
    engines.removeAll()
    var peak = device.currentAllocatedSize

    let counterSampler = (opt.countersPath != nil || opt.variant == .sampled)
        ? try EncoderTimestamps(device: device, encoders: worldCount) : nil
    let interleaver = opt.variant == .interleaved ? Interleaver() : nil

    func upload(_ t: Int) {
        for (i, w) in worlds.enumerated() {
            frames[t + i % 8].withUnsafeBytes { w.positions.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
    }

    func check(_ cb: MTLCommandBuffer) throws {
        if cb.status != .completed { throw Failure("command buffer failed: \(cb.error.map { "\($0)" } ?? "status \(cb.status.rawValue)")") }
    }

    /// Encodes, commits and waits for one batch step.
    func step(sampleCounters: Bool) throws -> StepTiming {
        var st = StepTiming()
        var committed = [(queue: Int, worlds: Int, encStart: Double, encEnd: Double, cb: MTLCommandBuffer)]()
        let lock = NSLock()
        func encoder(_ cb: MTLCommandBuffer, world i: Int) -> MTLComputeCommandEncoder {
            if sampleCounters || opt.variant == .sampled, let s = counterSampler { return s.makeEncoder(cb, slot: i) }
            if opt.variant == .passDescriptor {
                let pd = MTLComputePassDescriptor()
                pd.dispatchType = .concurrent
                return cb.makeComputeCommandEncoder(descriptor: pd)!
            }
            return cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        }
        func encodeQueue(_ q: Int) {
            let encStart = CACurrentMediaTime()
            let cb = queues[q].makeCommandBuffer()!
            var any = false, count = 0
            switch opt.variant {
            case .queues, .threads, .passDescriptor, .sampled:
                for i in stride(from: q, to: worldCount, by: opt.streams) {
                    let enc = encoder(cb, world: i)
                    any = worlds[i].encode(enc) || any
                    enc.endEncoding()
                    count += 1
                }
            case .sharedEncoder:
                let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
                for i in stride(from: q, to: worldCount, by: opt.streams) {
                    any = worlds[i].encode(enc) || any
                    count += 1
                }
                enc.endEncoding()
            case .interleaved:
                let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
                let members = Array(stride(from: q, to: worldCount, by: opt.streams))
                any = interleaver!.encode(members.map { worlds[$0] }, into: enc)
                count = members.count
                enc.endEncoding()
            case .cbPerWorld:
                fatalError("unreachable")
            }
            if any { cb.commit() }
            let encEnd = CACurrentMediaTime()
            if any {
                lock.lock(); committed.append((q, count, encStart, encEnd, cb)); lock.unlock()
            }
        }
        st.t0 = CACurrentMediaTime()
        switch opt.variant {
        case .cbPerWorld:
            for i in 0..<worldCount {
                let encStart = CACurrentMediaTime()
                let cb = queues[i % opt.streams].makeCommandBuffer()!
                let enc = encoder(cb, world: i)
                let any = worlds[i].encode(enc)
                enc.endEncoding()
                if any { cb.commit(); committed.append((i % opt.streams, 1, encStart, CACurrentMediaTime(), cb)) }
            }
        case .threads:
            DispatchQueue.concurrentPerform(iterations: opt.streams) { encodeQueue($0) }
        default:
            for q in 0..<opt.streams { encodeQueue(q) }
        }
        st.hostEnd = CACurrentMediaTime()
        for c in committed { c.cb.waitUntilCompleted() }
        st.done = CACurrentMediaTime()
        for c in committed {
            try check(c.cb)
            st.cbs.append((c.queue, c.worlds, c.encStart, c.encEnd, c.cb.gpuStartTime, c.cb.gpuEndTime))
        }
        return st
    }

    if opt.preheatMs > 0 {
        // Untimed batches first, e.g. to test whether GPU clocks ramp within the timed window.
        let until = CACurrentMediaTime() + Double(opt.preheatMs) / 1000
        var t = 0
        while CACurrentMediaTime() < until {
            if t == 0 { for w in worlds { w.engine.reset() } }
            upload(t)
            _ = try step(sampleCounters: false)
            t = (t + 1) % (warm + timed)
        }
    }

    var rolloutBatch = [Double](), rolloutHost = [Double](), rolloutSpan = [Double](), rolloutBusy = [Double]()
    var rolloutWall = [Double]()
    var sumVT: UInt64 = 0, sumEE: UInt64 = 0
    var traceRows = [String]()
    var clockViolations = 0
    for r in 0..<opt.rollouts {
        for w in worlds { w.engine.reset() }
        var batch = 0.0, host = 0.0, span = 0.0, busy = 0.0, wall = 0.0
        for t in 0..<(warm + timed) {
            upload(t)
            let st = try step(sampleCounters: false)
            peak = max(peak, device.currentAllocatedSize)
            let mustSkip = mode.backend == .bvh8 && t % mode.bvhStride != 0
            if st.cbs.isEmpty != mustSkip { throw Failure("unexpected encode status at step \(t)") }
            for c in st.cbs where c.gpuStart < st.t0 - 1e-4 || c.gpuEnd > st.done + 1e-4 { _ = c; clockViolations += 1 }
            if t < warm { continue }
            batch += st.batch / Double(timed)
            host += st.host / Double(timed)
            span += st.gpuSpan / Double(timed)
            busy += st.gpuBusy / Double(timed)
            wall += (st.done - st.t0) / Double(timed)
            for w in worlds {
                let (a, b) = w.found
                if a == 0 || b == 0 || Int(a) > w.vtCapacity || Int(b) > w.eeCapacity {
                    throw Failure("empty or truncated output")
                }
                sumVT += UInt64(a)
                sumEE += UInt64(b)
            }
            if opt.tracePath != nil {
                for c in st.cbs {
                    traceRows.append(String(format: "%@,%d,%d,%d,%@,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f",
                        mode.name, vCount, worldCount, opt.streams, opt.variant.rawValue, r, t, c.queue, c.worlds,
                        (c.encStart - st.t0) * 1e6, (c.encEnd - st.t0) * 1e6,
                        (c.gpuStart - st.t0) * 1e6, (c.gpuEnd - st.t0) * 1e6,
                        (st.hostEnd - st.t0) * 1e6, (st.done - st.t0) * 1e6))
                }
            }
        }
        rolloutBatch.append(batch * 1000); rolloutHost.append(host * 1000)
        rolloutSpan.append(span * 1000); rolloutBusy.append(busy * 1000); rolloutWall.append(wall * 1000)
    }
    if clockViolations > 0 {
        FileHandle.standardError.write("multi-env-metal: \(clockViolations) command buffers outside the host interval\n".data(using: .utf8)!)
    }

    let sorted = rolloutBatch.sorted()
    let ms = sorted[sorted.count / 2]
    let samples = Double(opt.rollouts * timed * worldCount)
    let createdMiB = Double(created - before) / mib, peakMiB = Double(peak - before) / mib
    print(String(format: "%@,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.1f,%.3f,%.3f,%.3f,%.1f,%.1f",
        mode.name, vCount, worldCount, opt.streams, sorted.first!, ms, sorted.last!, ms / Double(worldCount),
        1000.0 * Double(worldCount) / ms, createdMiB, peakMiB, peakMiB / Double(worldCount),
        Double(sumVT) / samples, Double(sumEE) / samples))

    if let path = opt.extraPath {
        let thermal = ["nominal", "fair", "serious", "critical"][ProcessInfo.processInfo.thermalState.rawValue]
        try appendCSV(path, header: "mode,vertices,worlds,streams,variant,batch_ms,host_ms,gpu_span_ms,gpu_busy_ms,wall_ms,"
                      + "host_us_per_world,world_steps_per_s,created_mib,peak_mib,mib_per_world,util_before,thermal,preheat_ms,min_ms,max_ms",
                      rows: [String(format: "%@,%d,%d,%d,%@,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.1f,%.3f,%.3f,%.3f,%d,%@,%d,%.6f,%.6f",
                        mode.name, vCount, worldCount, opt.streams, opt.variant.rawValue,
                        ms, median(rolloutHost), median(rolloutSpan), median(rolloutBusy), median(rolloutWall),
                        1000.0 * median(rolloutHost) / Double(worldCount), 1000.0 * Double(worldCount) / ms,
                        createdMiB, peakMiB, peakMiB / Double(worldCount), utilBefore, thermal,
                        opt.preheatMs, sorted.first!, sorted.last!)])
    }
    if let path = opt.tracePath {
        try appendCSV(path, header: "mode,vertices,worlds,streams,variant,rollout,step,queue,cb_worlds,"
                      + "enc_start_us,enc_end_us,gpu_start_us,gpu_end_us,host_end_us,done_us", rows: traceRows)
    }

    // Extra passes after the timed rollouts: they never affect the printed row.
    if let path = opt.countersPath, let sampler = counterSampler {
        var rows = [String]()
        for w in worlds { w.engine.reset() }
        for t in 0..<(warm + timed) {
            upload(t)
            let st = try step(sampleCounters: true)
            if t < warm || st.cbs.isEmpty { continue }
            let stamps = try sampler.resolve(count: worldCount)
            for (i, s) in stamps.enumerated() {
                rows.append(String(format: "%@,%d,%d,%d,%@,%d,%d,%d,%.3f,%.3f,%.3f",
                    mode.name, vCount, worldCount, opt.streams, opt.variant.rawValue, t, i, i % opt.streams,
                    (s.0 - st.t0) * 1e6, (s.1 - st.t0) * 1e6, st.batch * 1e6))
            }
        }
        try appendCSV(path, header: "mode,vertices,worlds,streams,variant,step,world,queue,enc_gpu_start_us,enc_gpu_end_us,batch_us",
                      rows: rows)
    }
    if let path = opt.auditPath {
        // World 0 of a shared mode also holds the original-order arrays its tables came from, so
        // two clones are compared instead.
        try auditMemory(path: path, device: device, queue: queues[0], worlds: worlds, pair: mode.shared ? 1 : 0,
                        label: (mode.name, vCount),
                        before: before, created: created, worldCount: worldCount,
                        runStep: { t in upload(t); _ = try step(sampleCounters: false) },
                        steps: warm + timed)
    }
    if let path = opt.checkPath {
        // A fresh batch rollout from reset, so every world's outputs belong to the final step.
        for w in worlds { w.engine.reset() }
        for t in 0..<(warm + timed) { upload(t); _ = try step(sampleCounters: false) }
        try spotCheck(path: path, device: device, queue: queues[0], mesh: mesh, config: config, frames: frames,
                      worlds: worlds, steps: warm + timed, label: (mode.name, vCount, opt.streams, opt.variant.rawValue))
    }
}

do { try run() } catch {
    FileHandle.standardError.write("multi-env-metal: \(error)\n".data(using: .utf8)!)
    exit(1)
}
