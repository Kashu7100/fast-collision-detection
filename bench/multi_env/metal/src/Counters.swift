import Foundation
import Metal

/// GPU timestamps at the start and end of each world's compute encoder (stage-boundary counter
/// sampling, the only point Apple GPUs support). Sampling every encoder can change scheduling,
/// so this pass runs after the timed rollouts and never feeds the CSV row.
final class EncoderTimestamps {
    let device: MTLDevice
    let buffer: MTLCounterSampleBuffer

    init(device: MTLDevice, encoders: Int) throws {
        guard device.supportsCounterSampling(.atStageBoundary),
              let set = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue }) else {
            throw Failure("stage-boundary timestamp sampling unavailable")
        }
        let d = MTLCounterSampleBufferDescriptor()
        d.counterSet = set
        d.sampleCount = 2 * encoders
        d.storageMode = .shared
        self.device = device
        buffer = try device.makeCounterSampleBuffer(descriptor: d)
    }

    func makeEncoder(_ cb: MTLCommandBuffer, slot i: Int) -> MTLComputeCommandEncoder {
        let pd = MTLComputePassDescriptor()
        pd.dispatchType = .concurrent
        let a = pd.sampleBufferAttachments[0]!
        a.sampleBuffer = buffer
        a.startOfEncoderSampleIndex = 2 * i
        a.endOfEncoderSampleIndex = 2 * i + 1
        return cb.makeComputeCommandEncoder(descriptor: pd)!
    }

    /// (start, end) per encoder in host seconds (CACurrentMediaTime base).
    func resolve(count: Int) throws -> [(Double, Double)] {
        guard let data = try buffer.resolveCounterRange(0..<(2 * count)) else { throw Failure("counter resolve failed") }
        // GPU ticks map linearly onto the CPU clock; sampleTimestamps gives one CPU/GPU pair.
        // On Apple GPUs both are nanoseconds of the uptime clock behind CACurrentMediaTime.
        let (cpu, gpu) = device.sampleTimestamps()
        return data.withUnsafeBytes { raw -> [(Double, Double)] in
            let ts = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            func host(_ t: UInt64) -> Double { (Double(cpu) + (Double(t) - Double(gpu))) * 1e-9 }
            return (0..<count).map { (host(ts[2 * $0].timestamp), host(ts[2 * $0 + 1].timestamp)) }
        }
    }
}
