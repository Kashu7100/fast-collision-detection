import Foundation
import Metal

// The library encodes through `any MTLComputeCommandEncoder`, an Objective-C protocol, so every
// call is an Objective-C message. These stand-ins answer the few messages they care about and
// either forward the rest to a real encoder or reject them. Harness-only; no library change.

extension NSObject {
    /// The object viewed as an encoder. Only valid for the stand-ins below.
    var asComputeEncoder: MTLComputeCommandEncoder { unsafeBitCast(self, to: MTLComputeCommandEncoder.self) }
}

/// Buffers a world's engine bound while encoding (memory audit).
final class BindingLog {
    var bound = Set<ObjectIdentifier>()
}

/// Forwards every message to `inner` and logs the buffers bound for reading or indirect arguments.
final class BindingRecorder: NSObject {
    let inner: MTLComputeCommandEncoder
    let log: BindingLog
    init(_ inner: MTLComputeCommandEncoder, log: BindingLog) {
        self.inner = inner
        self.log = log
    }
    override func forwardingTarget(for aSelector: Selector!) -> Any? { inner }
    override func responds(to aSelector: Selector!) -> Bool {
        super.responds(to: aSelector) || inner.responds(to: aSelector)
    }
    @objc(setBuffer:offset:atIndex:)
    func setBuffer(_ buffer: MTLBuffer?, offset: Int, index: Int) {
        if let b = buffer { log.bound.insert(ObjectIdentifier(b)) }
        inner.setBuffer(buffer, offset: offset, index: index)
    }
    @objc(setBuffers:offsets:withRange:)
    func setBuffers(_ buffers: UnsafePointer<MTLBuffer?>, offsets: UnsafePointer<Int>, range: NSRange) {
        for i in 0..<range.length {
            if let b = buffers[i] { log.bound.insert(ObjectIdentifier(b)) }
            inner.setBuffer(buffers[i], offset: offsets[i], index: range.location + i)
        }
    }
    @objc(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:)
    func dispatchIndirect(_ buffer: MTLBuffer, indirectBufferOffset: Int, threadsPerThreadgroup: MTLSize) {
        log.bound.insert(ObjectIdentifier(buffer))
        inner.dispatchThreadgroups(indirectBuffer: buffer, indirectBufferOffset: indirectBufferOffset,
                                   threadsPerThreadgroup: threadsPerThreadgroup)
    }
}

/// Records one world's compute commands, split at its memory barriers. Each dispatch keeps the
/// full binding state it saw, so replaying it after other worlds' commands is order-independent.
final class EpochRecorder: NSObject {
    struct Dispatch {
        enum Grid {
            case direct(MTLSize, MTLSize)
            case indirect(MTLBuffer, Int, MTLSize)
        }
        let pso: MTLComputePipelineState
        let buffers: [Int: (MTLBuffer?, Int)]
        let bytes: [Int: [UInt8]]
        let grid: Grid
    }
    private(set) var epochs: [[Dispatch]] = [[]]
    private var pso: MTLComputePipelineState?
    private var buffers = [Int: (MTLBuffer?, Int)]()
    private var bytes = [Int: [UInt8]]()

    override func forwardingTarget(for aSelector: Selector!) -> Any? {
        fatalError("EpochRecorder cannot record \(NSStringFromSelector(aSelector))")
    }
    @objc(setComputePipelineState:)
    func setComputePipelineState(_ state: MTLComputePipelineState) { pso = state }
    @objc(setBytes:length:atIndex:)
    func setBytes(_ p: UnsafeRawPointer, length: Int, index: Int) {
        bytes[index] = Array(UnsafeRawBufferPointer(start: p, count: length))
        buffers[index] = nil
    }
    @objc(setBuffer:offset:atIndex:)
    func setBuffer(_ buffer: MTLBuffer?, offset: Int, index: Int) {
        buffers[index] = (buffer, offset)
        bytes[index] = nil
    }
    @objc(dispatchThreadgroups:threadsPerThreadgroup:)
    func dispatchThreadgroups(_ groups: MTLSize, threadsPerThreadgroup: MTLSize) {
        record(.direct(groups, threadsPerThreadgroup))
    }
    @objc(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:)
    func dispatchIndirect(_ buffer: MTLBuffer, indirectBufferOffset: Int, threadsPerThreadgroup: MTLSize) {
        record(.indirect(buffer, indirectBufferOffset, threadsPerThreadgroup))
    }
    @objc(memoryBarrierWithScope:)
    func memoryBarrier(scope: MTLBarrierScope) {
        precondition(scope == .buffers, "unexpected barrier scope")
        if !(epochs.last!.isEmpty) { epochs.append([]) }
    }
    private func record(_ grid: Dispatch.Grid) {
        epochs[epochs.count - 1].append(Dispatch(pso: pso!, buffers: buffers, bytes: bytes, grid: grid))
    }
}

/// Prototype throughput mode: replay the worlds of one queue stage by stage into one concurrent
/// encoder, with a single buffer barrier between stages (instead of one per stage per world).
/// Worlds stay isolated: each keeps its own engine and buffers, and no world reads another's data.
final class Interleaver {
    private(set) var lastEpochs = 0, lastDispatches = 0

    func encode(_ worlds: [World], into enc: MTLComputeCommandEncoder) -> Bool {
        var any = false
        var recs = [EpochRecorder]()
        for w in worlds {
            let r = EpochRecorder()
            any = w.engine.encodeDetect(encoder: r.asComputeEncoder, positions: w.positions, vtPairV: w.vtV,
                                        vtPairF: w.vtF, eePair0: w.ee0, eePair1: w.ee1, counters: w.counters) || any
            recs.append(r)
        }
        let epochs = recs.map { $0.epochs.count }.max() ?? 0
        var curPso: ObjectIdentifier?
        var curBuf = [Int: (ObjectIdentifier?, Int)]()
        var curBytes = [Int: [UInt8]]()
        var dispatches = 0
        for e in 0..<epochs {
            var emitted = false
            for r in recs where e < r.epochs.count {
                for d in r.epochs[e] {
                    if curPso != ObjectIdentifier(d.pso) {
                        enc.setComputePipelineState(d.pso)
                        curPso = ObjectIdentifier(d.pso)
                    }
                    for (i, (b, off)) in d.buffers {
                        let id = b.map { ObjectIdentifier($0) }
                        if let c = curBuf[i], c.0 == id, c.1 == off { continue }
                        enc.setBuffer(b, offset: off, index: i)
                        curBuf[i] = (id, off)
                        curBytes[i] = nil
                    }
                    for (i, data) in d.bytes {
                        if curBytes[i] == data { continue }
                        data.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: i) }
                        curBytes[i] = data
                        curBuf[i] = nil
                    }
                    switch d.grid {
                    case .direct(let g, let t):
                        enc.dispatchThreadgroups(g, threadsPerThreadgroup: t)
                    case .indirect(let b, let off, let t):
                        enc.dispatchThreadgroups(indirectBuffer: b, indirectBufferOffset: off, threadsPerThreadgroup: t)
                    }
                    dispatches += 1
                    emitted = true
                }
            }
            if emitted && e + 1 < epochs { enc.memoryBarrier(scope: .buffers) }
        }
        lastEpochs = epochs
        lastDispatches = dispatches
        return any
    }
}
