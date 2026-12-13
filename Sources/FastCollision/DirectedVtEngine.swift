import Foundation
import Metal
import simd
import FastCollisionCore

/// Result of a world-batched directed point-set -> triangle-mesh Top-K proximity query.
public struct DirectedVtResult {
    /// World-strided global query indices (`w * queryCount + qLocal`), clamped to `maxVtPairs`.
    public let vtQ: [UInt32]
    /// World-strided global face indices (`w * faceCount + fLocal`), clamped to `maxVtPairs`.
    public let vtF: [UInt32]
    /// Total uncapped VT pairs found before clamping to `maxVtPairs`.
    public let foundCount: Int
    /// Pure GPU execution time in milliseconds.
    public let gpuMs: Double
}

/// Result of a world-batched directed point-set -> triangle-mesh nearest-face (Top-1) query.
public struct DirectedVtNearestResult {
    /// Local target face index in `[0, faceCount - 1]` for each `(w * queryCount + q)`, or `-1` on miss/inactive.
    public let nearestFace: [Int32]
    /// Squared distance to `nearestFace`, or `queryRadius^2` on miss/inactive.
    public let nearestDist2: [Float]
    /// Pure GPU execution time in milliseconds.
    public let gpuMs: Double
}

private enum DirectedVtConstants {
    static let msDiscStride: UInt32 = 6
    static let msVtSimdGroupsPerTg = 2
    static let msReuseTgSize = 64
    static let bvhQueryTgSize = 128
    static let fltMax: Float = 3.402823466e+38
}

private struct DvtBvh8Params {
    var faceU: FcdBvh8Params = FcdBvh8Params()
    var targetVertexCount: UInt32 = 0
    var queryCount: UInt32 = 0
    var worldCount: UInt32 = 0
    var totalNodes: UInt32 = 0
    var scratchAStride: UInt32 = 0
    var scratchBStride: UInt32 = 0
    var anchorV: UInt32 = 0
    var clearCounters: UInt32 = 0
    var hasActiveMask: UInt32 = 0
    var hasNearestDist2: UInt32 = 0
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
}

private struct DvtBvh8UpperParams {
    var startLevel: UInt32 = 0
    var inCount: UInt32 = 0
    var inStride: UInt32 = 0
    var outStride: UInt32 = 0
}

private struct DvtMeshletParams {
    var targetVertexCount: UInt32 = 0
    var faceCount: UInt32 = 0
    var queryCount: UInt32 = 0
    var worldCount: UInt32 = 0
    var meshletCount: UInt32 = 0
    var numBlk: UInt32 = 0
    var numSuperBlk: UInt32 = 0
    var queryClusterCount: UInt32 = 0
    var maxVtPairs: UInt32 = 0
    var stride: UInt32 = DirectedVtConstants.msDiscStride
    var anchorRv: UInt32 = 0
    var clearCounters: UInt32 = 0
    var hasActiveMask: UInt32 = 0
    var hasNearestDist2: UInt32 = 0
    var curRadiusSqBits: UInt32 = 0
    var _pad0: UInt32 = 0
    var queryRadiusSq: Float = 0
    var discRadiusSq: Float = 0
    var cflStepSq: Float = 0
    var cflCumSq: Float = 0
}

/// Cached Metal compute pipeline states for world-batched Directed VT (`BVH8` and `Meshlet-kNN`).
private final class DirectedVtPipelines {
    private static let cache: NSCache<NSString, DirectedVtPipelines> = {
        let c = NSCache<NSString, DirectedVtPipelines>()
        c.countLimit = 16
        return c
    }()
    private static let lock = NSLock()

    static func load(device: MTLDevice, bvhTopK: Int, msTopK: Int) throws -> DirectedVtPipelines {
        let key = "\(ObjectIdentifier(device))-\(bvhTopK)-\(msTopK)" as NSString
        if let existing = cache.object(forKey: key) { return existing }
        lock.lock()
        defer { lock.unlock() }
        if let existing = cache.object(forKey: key) { return existing }
        let created = try DirectedVtPipelines(device: device, bvhTopK: bvhTopK, msTopK: msTopK)
        cache.setObject(created, forKey: key)
        return created
    }

    let bvhTopK: Int
    let msTopK: Int
    private let device: MTLDevice
    private let lib: MTLLibrary
    private let groupLock = NSLock()

    let bvhRefitBottom: MTLComputePipelineState
    let bvhRefitUpper: MTLComputePipelineState
    // Indexed by boxTest ? 1 : 0
    private let bvhQueryNoGrp: [MTLComputePipelineState]
    private let bvhNearestNoGrp: [MTLComputePipelineState]
    private var bvhQueryGrp: [MTLComputePipelineState]?
    private var bvhNearestGrp: [MTLComputePipelineState]?

    let msGatherCfl: MTLComputePipelineState
    let msBuildBoxes: MTLComputePipelineState
    let msAdvanceState: MTLComputePipelineState
    // Indexed by nearestOnly ? 1 : 0
    private let msQueryNoGrp: [MTLComputePipelineState]
    private let msReuseNoGrp: [MTLComputePipelineState]
    private var msQueryGrp: [MTLComputePipelineState]?
    private var msReuseGrp: [MTLComputePipelineState]?

    private init(device: MTLDevice, bvhTopK: Int, msTopK: Int) throws {
        self.device = device
        self.bvhTopK = bvhTopK
        self.msTopK = msTopK

        guard let commonUrl = Bundle.module.url(forResource: "fcd_gpu_common", withExtension: "h"),
              let dvtUrl = Bundle.module.url(forResource: "DirectedVt", withExtension: "metal") else {
            throw NSError(domain: "FastCollision", code: 20,
                          userInfo: [NSLocalizedDescriptionKey: "Missing bundled DirectedVt.metal or fcd_gpu_common.h"])
        }
        let commonSrc = try String(contentsOf: commonUrl, encoding: .utf8)
        let inlined = try CollisionPipelines.inlineCommonHeader(
            try String(contentsOf: dvtUrl, encoding: .utf8),
            shaderName: "DirectedVt.metal",
            commonSrc: commonSrc
        )
        let defines = """
            #define DVT_BVH_TOP_K \(bvhTopK)
            #define DVT_MS_TOP_K \(msTopK)

            """
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        if #available(macOS 15.0, *) { opts.mathMode = .fast } else { opts.fastMathEnabled = true }

        let lib = try device.makeLibrary(source: defines + inlined, options: opts)
        self.lib = lib

        func plainPso(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "FastCollision", code: 21,
                              userInfo: [NSLocalizedDescriptionKey: "Missing Metal kernel \(name)"])
            }
            return try device.makeComputePipelineState(function: fn)
        }

        bvhRefitBottom = try plainPso("dvt_bvh8_refit_bottom")
        bvhRefitUpper  = try plainPso("dvt_bvh8_refit_upper")
        msGatherCfl    = try plainPso("dvt_ms_gather_cfl")
        msBuildBoxes   = try plainPso("dvt_ms_build_boxes")
        msAdvanceState = try plainPso("dvt_ms_advance_state")

        bvhQueryNoGrp = [
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_bvh8_query", boxTest: false, nearestOnly: false, useGroups: false),
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_bvh8_query", boxTest: true,  nearestOnly: false, useGroups: false),
        ]
        bvhNearestNoGrp = [
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_bvh8_query_nearest", boxTest: false, nearestOnly: true, useGroups: false),
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_bvh8_query_nearest", boxTest: true,  nearestOnly: true, useGroups: false),
        ]
        msQueryNoGrp = [
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_ms_query_vt", boxTest: false, nearestOnly: false, useGroups: false),
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_ms_query_vt", boxTest: false, nearestOnly: true,  useGroups: false),
        ]
        msReuseNoGrp = [
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_ms_reuse_vt", boxTest: false, nearestOnly: false, useGroups: false),
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_ms_reuse_vt", boxTest: false, nearestOnly: true,  useGroups: false),
        ]
    }

    private static func makeSpecialisedPso(
        device: MTLDevice, lib: MTLLibrary, name: String,
        boxTest: Bool, nearestOnly: Bool, useGroups: Bool
    ) throws -> MTLComputePipelineState {
        let fcv = MTLFunctionConstantValues()
        var bt = boxTest
        var no = nearestOnly
        var ug = useGroups
        fcv.setConstantValue(&bt, type: .bool, index: 0)
        fcv.setConstantValue(&no, type: .bool, index: 1)
        fcv.setConstantValue(&ug, type: .bool, index: 2)
        let fn = try lib.makeFunction(name: name, constantValues: fcv)
        return try device.makeComputePipelineState(function: fn)
    }

    private func ensureGroupPsos() throws {
        if bvhQueryGrp != nil { return }
        groupLock.lock()
        defer { groupLock.unlock() }
        if bvhQueryGrp != nil { return }
        bvhQueryGrp = [
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_bvh8_query", boxTest: false, nearestOnly: false, useGroups: true),
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_bvh8_query", boxTest: true,  nearestOnly: false, useGroups: true),
        ]
        bvhNearestGrp = [
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_bvh8_query_nearest", boxTest: false, nearestOnly: true, useGroups: true),
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_bvh8_query_nearest", boxTest: true,  nearestOnly: true, useGroups: true),
        ]
        msQueryGrp = [
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_ms_query_vt", boxTest: false, nearestOnly: false, useGroups: true),
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_ms_query_vt", boxTest: false, nearestOnly: true,  useGroups: true),
        ]
        msReuseGrp = [
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_ms_reuse_vt", boxTest: false, nearestOnly: false, useGroups: true),
            try Self.makeSpecialisedPso(device: device, lib: lib, name: "dvt_ms_reuse_vt", boxTest: false, nearestOnly: true,  useGroups: true),
        ]
    }

    func psoBvhQuery(boxTest: Bool, useGroups: Bool) -> MTLComputePipelineState {
        let idx = boxTest ? 1 : 0
        if !useGroups { return bvhQueryNoGrp[idx] }
        try! ensureGroupPsos()
        return bvhQueryGrp![idx]
    }

    func psoBvhNearest(boxTest: Bool, useGroups: Bool) -> MTLComputePipelineState {
        let idx = boxTest ? 1 : 0
        if !useGroups { return bvhNearestNoGrp[idx] }
        try! ensureGroupPsos()
        return bvhNearestGrp![idx]
    }

    func psoMsQuery(nearestOnly: Bool, useGroups: Bool) -> MTLComputePipelineState {
        let idx = nearestOnly ? 1 : 0
        if !useGroups { return msQueryNoGrp[idx] }
        try! ensureGroupPsos()
        return msQueryGrp![idx]
    }

    func psoMsReuse(nearestOnly: Bool, useGroups: Bool) -> MTLComputePipelineState {
        let idx = nearestOnly ? 1 : 0
        if !useGroups { return msReuseNoGrp[idx] }
        try! ensureGroupPsos()
        return msReuseGrp![idx]
    }
}

/// World-batched, directed point-set -> triangle-mesh (VT-only) Metal collision engine.
///
/// Static target topology (faces, BVH8 / meshlet tables, spatially sorted query order, and query
/// clusters) is built once from the rest pose and shared read-only across all `worldCount` worlds.
/// Dynamic bounds and per-world temporal witness caches run in world-local FP16 coordinates with
/// zero edge-edge or target self-collision work.
public final class DirectedVtCollisionEngine {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let targetVertexCount: Int
    public let faceCount: Int
    public let queryCount: Int
    public let worldCount: Int
    public private(set) var config: CollisionConfig
    public let maxVtPairs: Int
    public private(set) var lastFoundVtCount: Int = 0
    public private(set) var groupsEnabled: Bool = false

    private let pipelines: DirectedVtPipelines
    private let restTargetPositions: [Float]
    private let faces: [UInt32]
    private let restQueryPositions: [Float]
    private let hostQueryOrder: [UInt32]
    private let bufQueryOrder: MTLBuffer
    private let bufDummy: MTLBuffer

    // Optional group exclusion buffers (kept alive at stable addresses once allocated)
    private var bufQueryGroupIds: MTLBuffer?
    private var bufFaceGroupIds: MTLBuffer?

    // Lazy BVH8 state
    private struct Bvh8State {
        var params: DvtBvh8Params
        let faceVertsOrdered: MTLBuffer
        let faceNodes: MTLBuffer
        let scratchA: MTLBuffer
        let scratchB: MTLBuffer
        let targetPos4: MTLBuffer
        let worldOrigins: MTLBuffer
    }
    private var bvhState: Bvh8State?

    // Lazy Meshlet-kNN state
    private struct MeshletState {
        let builtHighRecall: Bool
        var params: DvtMeshletParams
        let reordToOrigV: MTLBuffer
        let meshletReordVerts: MTLBuffer
        let meshletFaceCount: MTLBuffer
        let meshletFacesLocal: MTLBuffer
        let meshletFaceReordVerts: MTLBuffer
        let faceAdj4: MTLBuffer
        let clusterSpans: MTLBuffer
        let targetPos4: MTLBuffer
        let targetPrevDisc4: MTLBuffer
        let queryPrevDisc4: MTLBuffer
        let triBoxes: MTLBuffer
        let meshletBoxes32: MTLBuffer
        let superBoxes: MTLBuffer
        let vtTopK: MTLBuffer
        let worldStates: MTLBuffer

        func reset() {
            memset(worldStates.contents(), 0, worldStates.length)
            memset(vtTopK.contents(), 0xFF, vtTopK.length)
            memset(queryPrevDisc4.contents(), 0, queryPrevDisc4.length)
            memset(targetPos4.contents(), 0, targetPos4.length)
            memset(targetPrevDisc4.contents(), 0, targetPrevDisc4.length)
        }
    }
    private var msState: MeshletState?

    // Lazy standalone synchronous IO buffers (not allocated for zero-copy GPU callers)
    private struct StandaloneIo {
        let target: MTLBuffer
        let query: MTLBuffer
        var mask: MTLBuffer?
        let vtQ: MTLBuffer
        let vtF: MTLBuffer
        let counts: MTLBuffer
    }
    private var standaloneIo: StandaloneIo?

    private struct StandaloneNearestIo {
        let target: MTLBuffer
        let query: MTLBuffer
        var mask: MTLBuffer?
        let nearestFace: MTLBuffer
        let nearestDist2: MTLBuffer
    }
    private var standaloneNearestIo: StandaloneNearestIo?

    private static func allocShared(_ device: MTLDevice, bytes: Int, zero: Bool = false) -> MTLBuffer? {
        let len = max(16, bytes)
        guard let buf = device.makeBuffer(length: len, options: .storageModeShared) else { return nil }
        if zero { memset(buf.contents(), 0, len) }
        return buf
    }

    private static func allocPrivate(_ device: MTLDevice, bytes: Int) -> MTLBuffer? {
        let len = max(16, bytes)
        return device.makeBuffer(length: len, options: .storageModePrivate)
    }

    private static func uploadShared<T>(_ device: MTLDevice, _ arr: [T]) -> MTLBuffer? {
        let bytes = arr.count * MemoryLayout<T>.stride
        guard let buf = allocShared(device, bytes: bytes, zero: bytes == 0) else { return nil }
        if bytes > 0 {
            arr.withUnsafeBytes { raw in
                buf.contents().copyMemory(from: raw.baseAddress!, byteCount: bytes)
            }
        }
        return buf
    }

    private static func uploadPtr(_ device: MTLDevice, _ ptr: UnsafeRawPointer?, byteCount: Int) -> MTLBuffer? {
        guard let buf = allocShared(device, bytes: byteCount, zero: byteCount == 0) else { return nil }
        if let ptr, byteCount > 0 {
            buf.contents().copyMemory(from: ptr, byteCount: byteCount)
        }
        return buf
    }

    private static func pickCentralVertex(_ xyz: [Float], count: Int) -> UInt32 {
        guard count > 0 else { return 0 }
        var sx = 0.0, sy = 0.0, sz = 0.0
        for i in 0..<count {
            sx += Double(xyz[i * 3 + 0])
            sy += Double(xyz[i * 3 + 1])
            sz += Double(xyz[i * 3 + 2])
        }
        let inv = 1.0 / Double(count)
        let cx = sx * inv, cy = sy * inv, cz = sz * inv
        var best: UInt32 = 0
        var bestD2 = Double.greatestFiniteMagnitude
        for i in 0..<count {
            let dx = Double(xyz[i * 3 + 0]) - cx
            let dy = Double(xyz[i * 3 + 1]) - cy
            let dz = Double(xyz[i * 3 + 2]) - cz
            let d2 = dx * dx + dy * dy + dz * dz
            if d2 < bestD2 {
                bestD2 = d2
                best = UInt32(i)
            }
        }
        return best
    }

    private static func buildQueryClusters(
        restQueryXyz: [Float],
        queryOrder: [UInt32],
        maxDiag: Float
    ) -> [SIMD2<UInt32>] {
        let n = queryOrder.count
        let maxDiagD = Double(maxDiag)
        let maxDiagSq = maxDiagD * maxDiagD
        var spans: [SIMD2<UInt32>] = []
        spans.reserveCapacity((n + 31) / 32)
        var off = 0
        while off < n {
            var cnt = 0
            var loX = Double.greatestFiniteMagnitude
            var loY = Double.greatestFiniteMagnitude
            var loZ = Double.greatestFiniteMagnitude
            var hiX = -Double.greatestFiniteMagnitude
            var hiY = -Double.greatestFiniteMagnitude
            var hiZ = -Double.greatestFiniteMagnitude
            while off + cnt < n && cnt < 32 {
                let origQ = Int(queryOrder[off + cnt])
                let px = Double(restQueryXyz[origQ * 3 + 0])
                let py = Double(restQueryXyz[origQ * 3 + 1])
                let pz = Double(restQueryXyz[origQ * 3 + 2])
                let nLoX = min(loX, px), nLoY = min(loY, py), nLoZ = min(loZ, pz)
                let nHiX = max(hiX, px), nHiY = max(hiY, py), nHiZ = max(hiZ, pz)
                let dx = nHiX - nLoX, dy = nHiY - nLoY, dz = nHiZ - nLoZ
                if maxDiagD > 0.0 && cnt >= 4 && (dx * dx + dy * dy + dz * dz) > maxDiagSq {
                    break
                }
                loX = nLoX; loY = nLoY; loZ = nLoZ
                hiX = nHiX; hiY = nHiY; hiZ = nHiZ
                cnt += 1
            }
            spans.append(SIMD2<UInt32>(UInt32(off), UInt32(cnt)))
            off += cnt
        }
        return spans
    }

    public init(
        device: MTLDevice,
        queue: MTLCommandQueue? = nil,
        restTargetPositions: [Float],
        faces: [UInt32],
        restQueryPositions: [Float],
        worldCount: Int = 1,
        config: CollisionConfig = CollisionConfig(backend: .bvh8)
    ) throws {
        assert(MemoryLayout<DvtBvh8Params>.stride == 140)
        assert(MemoryLayout<DvtBvh8UpperParams>.stride == 16)
        assert(MemoryLayout<DvtMeshletParams>.stride == 80)

        guard config.backend == .bvh8 || config.backend == .meshletKnn else {
            throw NSError(domain: "FastCollision", code: 30,
                          userInfo: [NSLocalizedDescriptionKey: "DirectedVtCollisionEngine supports .bvh8 and .meshletKnn only"])
        }
        let vCount = restTargetPositions.count / 3
        let fCount = faces.count / 3
        let qCount = restQueryPositions.count / 3
        guard vCount > 0, fCount > 0, qCount > 0, worldCount > 0,
              restTargetPositions.count == vCount * 3,
              faces.count == fCount * 3,
              restQueryPositions.count == qCount * 3 else {
            throw NSError(domain: "FastCollision", code: 31,
                          userInfo: [NSLocalizedDescriptionKey: "DirectedVtCollisionEngine counts must be non-zero and multiples of 3"])
        }
        guard UInt64(worldCount) * UInt64(qCount) <= UInt64(UInt32.max),
              UInt64(worldCount) * UInt64(fCount) <= UInt64(UInt32.max),
              UInt64(worldCount) * UInt64(vCount) <= UInt64(Int.max / 16) else {
            throw NSError(domain: "FastCollision", code: 32,
                          userInfo: [NSLocalizedDescriptionKey: "DirectedVtCollisionEngine world index overflow"])
        }
        guard CollisionMesh.facesAreInRange(faces, vertexCount: vCount) else {
            throw NSError(domain: "FastCollision", code: 33,
                          userInfo: [NSLocalizedDescriptionKey: "DirectedVtCollisionEngine face index out of range"])
        }
        guard CollisionMesh.positionsAreFinite(restTargetPositions),
              CollisionMesh.positionsAreFinite(restQueryPositions) else {
            throw NSError(domain: "FastCollision", code: 34,
                          userInfo: [NSLocalizedDescriptionKey: "DirectedVtCollisionEngine rest positions must be finite"])
        }

        var normalizedConfig = config
        normalizedConfig.queryRadius = fcd_core_resolve_query_radius(config.queryRadius)
        guard normalizedConfig.queryRadius.isFinite && normalizedConfig.queryRadius > 0 else {
            throw NSError(domain: "FastCollision", code: 35,
                          userInfo: [NSLocalizedDescriptionKey: "DirectedVtCollisionEngine queryRadius must be positive and finite"])
        }

        guard let resolvedQueue = queue ?? device.makeCommandQueue() else {
            throw NSError(domain: "FastCollision", code: 36,
                          userInfo: [NSLocalizedDescriptionKey: "Failed to create MTLCommandQueue"])
        }

        self.device = device
        self.queue = resolvedQueue
        self.targetVertexCount = vCount
        self.faceCount = fCount
        self.queryCount = qCount
        self.worldCount = worldCount
        self.config = normalizedConfig
        self.restTargetPositions = restTargetPositions
        self.faces = faces
        self.restQueryPositions = restQueryPositions

        let bvhTopK = normalizedConfig.resolvedBvhTopK
        let msTopK = normalizedConfig.resolvedStTopK
        let maxTopK = UInt32(max(bvhTopK, msTopK))
        let totalQueries = UInt32(worldCount * qCount)
        self.maxVtPairs = Int(fcd_core_resolve_max_pairs(totalQueries, UInt32(max(0, normalizedConfig.maxVtPairs)), maxTopK))

        self.pipelines = try DirectedVtPipelines.load(device: device, bvhTopK: bvhTopK, msTopK: msTopK)

        // Build shared spatial query ordering once (reused by both BVH8 and Meshlet-kNN).
        var qLayout = FcdBvh8Params()
        fcd_core_build_bvh8_layout(UInt32(qCount), UInt32(qCount), 0, 0, &qLayout, nil)
        var qOrder = [UInt32](repeating: 0, count: qCount)
        restQueryPositions.withUnsafeBufferPointer { qBuf in
            qOrder.withUnsafeMutableBufferPointer { oBuf in
                fcd_core_build_bvh8_order(qBuf.baseAddress, nil, UInt32(qCount), Int32(qLayout.numLevels), oBuf.baseAddress)
            }
        }
        self.hostQueryOrder = qOrder

        guard let uploadedQOrder = Self.uploadShared(device, qOrder),
              let dummy = Self.allocShared(device, bytes: 16, zero: true) else {
            throw NSError(domain: "FastCollision", code: 37,
                          userInfo: [NSLocalizedDescriptionKey: "Failed to allocate DirectedVtCollisionEngine base buffers"])
        }
        self.bufQueryOrder = uploadedQOrder
        self.bufDummy = dummy

        if normalizedConfig.backend == .bvh8 {
            guard ensureBvh8() != nil else {
                throw NSError(domain: "FastCollision", code: 38,
                              userInfo: [NSLocalizedDescriptionKey: "Failed to allocate DirectedVtCollisionEngine BVH8 buffers"])
            }
        } else {
            guard ensureMeshlet(highRecall: normalizedConfig.meshletHighRecall) != nil else {
                throw NSError(domain: "FastCollision", code: 39,
                              userInfo: [NSLocalizedDescriptionKey: "Failed to allocate DirectedVtCollisionEngine Meshlet buffers"])
            }
        }
    }

    private func ensureBvh8() -> Bvh8State? {
        if let existing = bvhState { return existing }

        var params = DvtBvh8Params()
        var totalNodes: UInt32 = 0
        fcd_core_build_bvh8_layout(
            UInt32(faceCount), UInt32(targetVertexCount),
            UInt32(maxVtPairs), config.queryRadius,
            &params.faceU, &totalNodes
        )
        var scratchA: UInt32 = 1, scratchB: UInt32 = 1
        fcd_core_bvh8_scratch_counts(UInt32(faceCount), &scratchA, &scratchB)

        params.targetVertexCount = UInt32(targetVertexCount)
        params.queryCount = UInt32(queryCount)
        params.worldCount = UInt32(worldCount)
        params.totalNodes = totalNodes
        params.scratchAStride = scratchA
        params.scratchBStride = scratchB
        params.anchorV = Self.pickCentralVertex(restTargetPositions, count: targetVertexCount)

        var faceVertsOrdered = [UInt32](repeating: 0, count: faceCount * 4)
        restTargetPositions.withUnsafeBufferPointer { posBuf in
            faces.withUnsafeBufferPointer { faceBuf in
                faceVertsOrdered.withUnsafeMutableBufferPointer { fvBuf in
                    fcd_core_build_bvh8_geometry_raw(
                        posBuf.baseAddress, UInt32(targetVertexCount),
                        faceBuf.baseAddress, UInt32(faceCount),
                        nil, 0, nil,
                        params.faceU.numLevels, 0,
                        fvBuf.baseAddress, nil, nil, nil, nil
                    )
                }
            }
        }

        let w = worldCount
        let boundsStride = MemoryLayout<FcdBvhBounds>.stride
        guard let nodesBytes = Int(exactly: UInt64(w) * UInt64(totalNodes) * 96),
              let scratchABytes = Int(exactly: UInt64(w) * UInt64(scratchA) * UInt64(boundsStride)),
              let scratchBBytes = Int(exactly: UInt64(w) * UInt64(scratchB) * UInt64(boundsStride)),
              let pos4Bytes = Int(exactly: UInt64(w) * UInt64(targetVertexCount) * 16),
              let originBytes = Int(exactly: UInt64(w) * 16),
              let bufFv = Self.uploadShared(device, faceVertsOrdered),
              let bufNodes = Self.allocPrivate(device, bytes: nodesBytes),
              let bufSa = Self.allocPrivate(device, bytes: scratchABytes),
              let bufSb = Self.allocPrivate(device, bytes: scratchBBytes),
              let bufPos4 = Self.allocPrivate(device, bytes: pos4Bytes),
              let bufOrigins = Self.allocPrivate(device, bytes: originBytes) else {
            return nil
        }

        let built = Bvh8State(
            params: params,
            faceVertsOrdered: bufFv,
            faceNodes: bufNodes,
            scratchA: bufSa,
            scratchB: bufSb,
            targetPos4: bufPos4,
            worldOrigins: bufOrigins
        )
        bvhState = built
        return built
    }

    private func ensureMeshlet(highRecall: Bool) -> MeshletState? {
        if let existing = msState, existing.builtHighRecall == highRecall {
            return existing
        }

        let targetMesh = CollisionMesh(restPositions: restTargetPositions, faces: faces)
        let rawBuilt: OpaquePointer? = restTargetPositions.withUnsafeBufferPointer { posBuf in
            faces.withUnsafeBufferPointer { faceBuf in
                targetMesh.edges.withUnsafeBufferPointer { edgeBuf in
                    targetMesh.faceEdges.withUnsafeBufferPointer { feBuf in
                        targetMesh.vertAdj8.withUnsafeBufferPointer { vaBuf in
                            targetMesh.edgeAdj8.withUnsafeBufferPointer { eaBuf in
                                targetMesh.compIds.withUnsafeBufferPointer { compBuf in
                                    fcd_core_meshlet_build(
                                        posBuf.baseAddress, UInt32(targetVertexCount),
                                        faceBuf.baseAddress, UInt32(faceCount),
                                        edgeBuf.baseAddress, UInt32(targetMesh.edgeCount),
                                        feBuf.baseAddress,
                                        vaBuf.baseAddress,
                                        eaBuf.baseAddress,
                                        compBuf.baseAddress,
                                        targetMesh.avgEdgeLen,
                                        config.queryRadius,
                                        highRecall ? 1 : 0,
                                        0
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
        guard let builtPtr = rawBuilt else { return nil }
        defer { fcd_core_meshlet_destroy(builtPtr) }

        let view = fcd_core_meshlet_view(builtPtr)
        let mCount = max(1, Int(view.meshlet_count))
        let numBlk = (mCount + 31) >> 5
        let numSuperBlk = (numBlk + 31) >> 5
        let slotCount = mCount * 32

        let centralOrigV = Self.pickCentralVertex(restTargetPositions, count: targetVertexCount)
        var anchorRv: UInt32 = 0
        if let r2o = view.reord_to_orig_v {
            for rv in 0..<targetVertexCount where r2o[rv] == centralOrigV {
                anchorRv = UInt32(rv)
                break
            }
        }

        let clusterMaxDiag = 14.0 * max(config.queryRadius, targetMesh.avgEdgeLen)
        let clusters = Self.buildQueryClusters(
            restQueryXyz: restQueryPositions,
            queryOrder: hostQueryOrder,
            maxDiag: clusterMaxDiag
        )

        var params = DvtMeshletParams()
        params.targetVertexCount = UInt32(targetVertexCount)
        params.faceCount = UInt32(faceCount)
        params.queryCount = UInt32(queryCount)
        params.worldCount = UInt32(worldCount)
        params.meshletCount = UInt32(mCount)
        params.numBlk = UInt32(numBlk)
        params.numSuperBlk = UInt32(numSuperBlk)
        params.queryClusterCount = UInt32(clusters.count)
        params.maxVtPairs = UInt32(maxVtPairs)
        params.stride = DirectedVtConstants.msDiscStride
        params.anchorRv = anchorRv

        let w = worldCount
        let candBytesPerQuery = (pipelines.msTopK == 8 ? 8 : 4) * 4

        guard let tPosBytes = Int(exactly: UInt64(w) * UInt64(targetVertexCount) * 16),
              let qPrevBytes = Int(exactly: UInt64(w) * UInt64(queryCount) * 16),
              let triBoxBytes = Int(exactly: UInt64(w) * UInt64(mCount) * 8 * 48),
              let mbBytes = Int(exactly: UInt64(w) * UInt64(numBlk) * 384),
              let sbBytes = Int(exactly: UInt64(w) * UInt64(numSuperBlk) * 384),
              let topKBytes = Int(exactly: UInt64(w) * UInt64(queryCount) * UInt64(candBytesPerQuery)),
              let wsBytes = Int(exactly: UInt64(w) * 32),
              let bufR2O = Self.uploadPtr(device, view.reord_to_orig_v, byteCount: targetVertexCount * 4),
              let bufMVerts = Self.uploadPtr(device, view.meshlet_reord_verts, byteCount: slotCount * 4),
              let bufMFCnt = Self.uploadPtr(device, view.meshlet_face_count, byteCount: mCount * 4),
              let bufMFLoc = Self.uploadPtr(device, view.meshlet_faces_local, byteCount: slotCount * 4),
              let bufMFReord = Self.uploadPtr(device, view.meshlet_face_reord_verts, byteCount: slotCount * 16),
              let bufFAdj = Self.uploadPtr(device, view.face_adj4, byteCount: slotCount * 16),
              let bufClusters = Self.uploadShared(device, clusters),
              let bufTPos4 = Self.allocShared(device, bytes: tPosBytes, zero: true),
              let bufTPrev4 = Self.allocShared(device, bytes: tPosBytes, zero: true),
              let bufQPrev4 = Self.allocShared(device, bytes: qPrevBytes, zero: true),
              let bufTriBoxes = Self.allocPrivate(device, bytes: triBoxBytes),
              let bufMBoxes = Self.allocPrivate(device, bytes: mbBytes),
              let bufSBoxes = Self.allocPrivate(device, bytes: sbBytes),
              let bufVtTopK = Self.allocShared(device, bytes: topKBytes, zero: false),
              let bufWS = Self.allocShared(device, bytes: wsBytes, zero: true) else {
            return nil
        }

        let built = MeshletState(
            builtHighRecall: highRecall,
            params: params,
            reordToOrigV: bufR2O,
            meshletReordVerts: bufMVerts,
            meshletFaceCount: bufMFCnt,
            meshletFacesLocal: bufMFLoc,
            meshletFaceReordVerts: bufMFReord,
            faceAdj4: bufFAdj,
            clusterSpans: bufClusters,
            targetPos4: bufTPos4,
            targetPrevDisc4: bufTPrev4,
            queryPrevDisc4: bufQPrev4,
            triBoxes: bufTriBoxes,
            meshletBoxes32: bufMBoxes,
            superBoxes: bufSBoxes,
            vtTopK: bufVtTopK,
            worldStates: bufWS
        )
        built.reset()
        msState = built
        return built
    }

    /// Switch runtime backend between `.bvh8` and `.meshletKnn` without rebuilding the detector handle.
    /// Unsupported backends (`.stKnn`, `.gridHash`) are ignored, matching CUDA `fcd_set_backend`.
    public func setBackend(_ backend: CollisionBackend) {
        guard backend == .bvh8 || backend == .meshletKnn else { return }
        if backend == config.backend { return }
        if backend == .bvh8 {
            guard ensureBvh8() != nil else { return }
            config.backend = .bvh8
        } else {
            guard let ms = ensureMeshlet(highRecall: config.meshletHighRecall) else { return }
            config.backend = .meshletKnn
            ms.reset()
        }
    }

    /// Toggle Meshlet-kNN high-recall mode (`false` = fast `s=6`, `true` = conservative CFL).
    public func setMeshletHighRecall(_ enabled: Bool) {
        if config.meshletHighRecall == enabled { return }
        config.meshletHighRecall = enabled
        if config.backend == .meshletKnn {
            msState = nil
            _ = ensureMeshlet(highRecall: enabled)
        }
    }

    /// Reset temporal candidate caches and clear last found count (call on simulation reset / teleport).
    public func reset() {
        lastFoundVtCount = 0
        msState?.reset()
    }

    /// Configure or clear optional per-query / per-face self-group exclusion IDs (shared across worlds).
    /// Pass `(nil, nil)` to disable group exclusion with zero runtime overhead.
    public func setGroups(queryGroupIds: [UInt32]?, faceGroupIds: [UInt32]?) throws {
        if (queryGroupIds == nil) != (faceGroupIds == nil) {
            throw NSError(domain: "FastCollision", code: 40,
                          userInfo: [NSLocalizedDescriptionKey: "queryGroupIds and faceGroupIds must both be non-nil or both be nil"])
        }
        if let qIds = queryGroupIds, let fIds = faceGroupIds {
            guard qIds.count == queryCount, fIds.count == faceCount else {
                throw NSError(domain: "FastCollision", code: 41,
                              userInfo: [NSLocalizedDescriptionKey: "Group ID lengths must match queryCount (\(queryCount)) and faceCount (\(faceCount))"])
            }
            let rc = qIds.withUnsafeBufferPointer { qBuf in
                fIds.withUnsafeBufferPointer { fBuf in
                    setGroupsRaw(queryGroupIds: qBuf.baseAddress, faceGroupIds: fBuf.baseAddress)
                }
            }
            if rc != 0 {
                throw NSError(domain: "FastCollision", code: 42,
                              userInfo: [NSLocalizedDescriptionKey: "Failed to upload group exclusion buffers"])
            }
        } else {
            _ = setGroupsRaw(queryGroupIds: nil, faceGroupIds: nil)
        }
    }

    /// Raw C-pointer fast path for `fcd_set_directed_groups`. Returns `0` on success, `-1` on invalid input or failure.
    @discardableResult
    public func setGroupsRaw(
        queryGroupIds: UnsafePointer<UInt32>?,
        faceGroupIds: UnsafePointer<UInt32>?
    ) -> Int32 {
        if (queryGroupIds == nil) != (faceGroupIds == nil) { return -1 }
        guard let qPtr = queryGroupIds, let fPtr = faceGroupIds else {
            groupsEnabled = false
            lastFoundVtCount = 0
            msState?.reset()
            return 0
        }

        if bufQueryGroupIds == nil || bufFaceGroupIds == nil {
            guard let newQ = Self.allocShared(device, bytes: queryCount * 4),
                  let newF = Self.allocShared(device, bytes: faceCount * 4) else {
                return -1
            }
            bufQueryGroupIds = newQ
            bufFaceGroupIds = newF
        }
        bufQueryGroupIds!.contents().copyMemory(from: qPtr, byteCount: queryCount * 4)
        bufFaceGroupIds!.contents().copyMemory(from: fPtr, byteCount: faceCount * 4)
        groupsEnabled = true
        lastFoundVtCount = 0
        msState?.reset()
        return 0
    }

    private func resolveRadius(_ queryRadius: Float?) -> Float? {
        let raw = queryRadius ?? 0
        if raw.isNaN { return nil }
        let qR = raw > 0 ? raw : config.queryRadius
        guard qR.isFinite && qR > 0 else { return nil }
        return qR
    }

    /// Zero-copy GPU encoding of world-batched Directed VT Top-K detection into `encoder`.
    /// `counters` holds `atomic_uint[0] = uncapped found VT pairs`, `atomic_uint[1] = 0`.
    @discardableResult
    public func encodeDirectedVt(
        encoder enc: MTLComputeCommandEncoder,
        targetPositions: MTLBuffer,
        queryPositions: MTLBuffer,
        activeQueries: MTLBuffer? = nil,
        queryRadius: Float? = nil,
        vtPairQ: MTLBuffer,
        vtPairF: MTLBuffer,
        counters: MTLBuffer,
        maxVtPairs overrideMaxVt: Int? = nil
    ) -> Bool {
        guard let qR = resolveRadius(queryRadius) else { return false }
        let vtCap = UInt32((overrideMaxVt ?? 0) > 0 ? overrideMaxVt! : maxVtPairs)
        let useGrp = groupsEnabled && bufQueryGroupIds != nil && bufFaceGroupIds != nil
        let qGrpBuf = useGrp ? bufQueryGroupIds! : bufDummy
        let fGrpBuf = useGrp ? bufFaceGroupIds! : bufDummy
        let maskBuf = activeQueries ?? bufDummy

        if config.backend == .bvh8 {
            guard let bvh = ensureBvh8() else { return false }
            var p = bvh.params
            p.faceU.queryRadius = qR
            p.faceU.queryRadiusSq = qR * qR
            p.faceU.maxPairs = vtCap
            p.clearCounters = 1
            p.hasActiveMask = activeQueries != nil ? 1 : 0
            p.hasNearestDist2 = 0

            let faceTg = (faceCount + 511) / 512
            let vertTg = (targetVertexCount + 511) / 512
            enc.setComputePipelineState(pipelines.bvhRefitBottom)
            enc.setBytes(&p, length: MemoryLayout<DvtBvh8Params>.stride, index: 0)
            enc.setBuffer(targetPositions, offset: 0, index: 1)
            enc.setBuffer(bvh.faceVertsOrdered, offset: 0, index: 2)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 3)
            enc.setBuffer(bvh.scratchA, offset: 0, index: 4)
            enc.setBuffer(bvh.targetPos4, offset: 0, index: 5)
            enc.setBuffer(bvh.worldOrigins, offset: 0, index: 6)
            enc.setBuffer(counters, offset: 0, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: faceTg + vertTg, height: worldCount, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            encodeBvhUpperPasses(encoder: enc, bvh: bvh, params: &p)

            let boxTest = qR < FCD_BVH8_BOX_TEST_RADIUS
            let pso = pipelines.psoBvhQuery(boxTest: boxTest, useGroups: useGrp)
            let qGroups = max(1, (queryCount + DirectedVtConstants.bvhQueryTgSize - 1) / DirectedVtConstants.bvhQueryTgSize)
            enc.setComputePipelineState(pso)
            enc.setBytes(&p, length: MemoryLayout<DvtBvh8Params>.stride, index: 0)
            enc.setBuffer(queryPositions, offset: 0, index: 1)
            enc.setBuffer(maskBuf, offset: 0, index: 2)
            enc.setBuffer(bufQueryOrder, offset: 0, index: 3)
            enc.setBuffer(bvh.targetPos4, offset: 0, index: 4)
            enc.setBuffer(bvh.faceVertsOrdered, offset: 0, index: 5)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 6)
            enc.setBuffer(bvh.worldOrigins, offset: 0, index: 7)
            enc.setBuffer(counters, offset: 0, index: 8)
            enc.setBuffer(vtPairQ, offset: 0, index: 9)
            enc.setBuffer(vtPairF, offset: 0, index: 10)
            enc.setBuffer(qGrpBuf, offset: 0, index: 11)
            enc.setBuffer(fGrpBuf, offset: 0, index: 12)
            enc.dispatchThreadgroups(MTLSize(width: qGroups, height: worldCount, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: DirectedVtConstants.bvhQueryTgSize, height: 1, depth: 1))
            return true
        }

        // Meshlet-kNN
        guard let ms = ensureMeshlet(highRecall: config.meshletHighRecall) else { return false }
        var u = makeMeshletStepParams(ms: ms, qR: qR, maxVt: vtCap, clearCounters: true,
                                      hasMask: activeQueries != nil, hasNearestDist2: false)

        let maxGatherN = max(targetVertexCount, queryCount)
        let gatherGroups = max(1, (maxGatherN + 255) / 256)
        enc.setComputePipelineState(pipelines.msGatherCfl)
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(targetPositions, offset: 0, index: 1)
        enc.setBuffer(queryPositions, offset: 0, index: 2)
        enc.setBuffer(maskBuf, offset: 0, index: 3)
        enc.setBuffer(ms.reordToOrigV, offset: 0, index: 4)
        enc.setBuffer(bufQueryOrder, offset: 0, index: 5)
        enc.setBuffer(ms.targetPos4, offset: 0, index: 6)
        enc.setBuffer(ms.targetPrevDisc4, offset: 0, index: 7)
        enc.setBuffer(ms.queryPrevDisc4, offset: 0, index: 8)
        enc.setBuffer(ms.worldStates, offset: 0, index: 9)
        enc.setBuffer(counters, offset: 0, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: gatherGroups, height: worldCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pipelines.msBuildBoxes)
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(ms.meshletReordVerts, offset: 0, index: 1)
        enc.setBuffer(ms.meshletFaceCount, offset: 0, index: 2)
        enc.setBuffer(ms.meshletFacesLocal, offset: 0, index: 3)
        enc.setBuffer(ms.targetPos4, offset: 0, index: 4)
        enc.setBuffer(ms.targetPrevDisc4, offset: 0, index: 5)
        enc.setBuffer(ms.triBoxes, offset: 0, index: 6)
        enc.setBuffer(ms.meshletBoxes32, offset: 0, index: 7)
        enc.setBuffer(ms.superBoxes, offset: 0, index: 8)
        enc.setBuffer(ms.worldStates, offset: 0, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: max(1, Int(u.numBlk)), height: worldCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let reuseGroups = max(1, (queryCount + DirectedVtConstants.msReuseTgSize - 1) / DirectedVtConstants.msReuseTgSize)
        enc.setComputePipelineState(pipelines.psoMsReuse(nearestOnly: false, useGroups: useGrp))
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(ms.targetPos4, offset: 0, index: 1)
        enc.setBuffer(queryPositions, offset: 0, index: 2)
        enc.setBuffer(maskBuf, offset: 0, index: 3)
        enc.setBuffer(bufQueryOrder, offset: 0, index: 4)
        enc.setBuffer(ms.meshletFaceReordVerts, offset: 0, index: 5)
        enc.setBuffer(ms.faceAdj4, offset: 0, index: 6)
        enc.setBuffer(ms.vtTopK, offset: 0, index: 7)
        enc.setBuffer(ms.worldStates, offset: 0, index: 8)
        enc.setBuffer(counters, offset: 0, index: 9)
        enc.setBuffer(vtPairQ, offset: 0, index: 10)
        enc.setBuffer(vtPairF, offset: 0, index: 11)
        enc.setBuffer(bufDummy, offset: 0, index: 12)
        enc.setBuffer(bufDummy, offset: 0, index: 13)
        enc.setBuffer(qGrpBuf, offset: 0, index: 14)
        enc.setBuffer(fGrpBuf, offset: 0, index: 15)
        enc.dispatchThreadgroups(MTLSize(width: reuseGroups, height: worldCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: DirectedVtConstants.msReuseTgSize, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        let discGroups = max(1, (Int(u.queryClusterCount) + DirectedVtConstants.msVtSimdGroupsPerTg - 1) / DirectedVtConstants.msVtSimdGroupsPerTg)
        enc.setComputePipelineState(pipelines.psoMsQuery(nearestOnly: false, useGroups: useGrp))
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(ms.targetPos4, offset: 0, index: 1)
        enc.setBuffer(queryPositions, offset: 0, index: 2)
        enc.setBuffer(maskBuf, offset: 0, index: 3)
        enc.setBuffer(ms.queryPrevDisc4, offset: 0, index: 4)
        enc.setBuffer(ms.clusterSpans, offset: 0, index: 5)
        enc.setBuffer(bufQueryOrder, offset: 0, index: 6)
        enc.setBuffer(ms.meshletFaceReordVerts, offset: 0, index: 7)
        enc.setBuffer(ms.faceAdj4, offset: 0, index: 8)
        enc.setBuffer(ms.triBoxes, offset: 0, index: 9)
        enc.setBuffer(ms.meshletBoxes32, offset: 0, index: 10)
        enc.setBuffer(ms.superBoxes, offset: 0, index: 11)
        enc.setBuffer(ms.vtTopK, offset: 0, index: 12)
        enc.setBuffer(ms.worldStates, offset: 0, index: 13)
        enc.setBuffer(counters, offset: 0, index: 14)
        enc.setBuffer(vtPairQ, offset: 0, index: 15)
        enc.setBuffer(vtPairF, offset: 0, index: 16)
        enc.setBuffer(bufDummy, offset: 0, index: 17)
        enc.setBuffer(bufDummy, offset: 0, index: 18)
        enc.setBuffer(qGrpBuf, offset: 0, index: 19)
        enc.setBuffer(fGrpBuf, offset: 0, index: 20)
        enc.dispatchThreadgroups(MTLSize(width: discGroups, height: worldCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: DirectedVtConstants.msVtSimdGroupsPerTg * 32, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        let advGroups = max(1, (worldCount + 255) / 256)
        enc.setComputePipelineState(pipelines.msAdvanceState)
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(ms.worldStates, offset: 0, index: 1)
        enc.dispatchThreadgroups(MTLSize(width: advGroups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        return true
    }

    /// Zero-copy GPU encoding of world-batched Directed VT nearest-face (Top-1) detection into `encoder`.
    /// Writes `nearestFace[w * queryCount + q] = localFace` (`-1` on miss/inactive) with zero atomic compaction.
    @discardableResult
    public func encodeDirectedVtNearest(
        encoder enc: MTLComputeCommandEncoder,
        targetPositions: MTLBuffer,
        queryPositions: MTLBuffer,
        activeQueries: MTLBuffer? = nil,
        queryRadius: Float? = nil,
        nearestFace: MTLBuffer,
        nearestDist2: MTLBuffer? = nil
    ) -> Bool {
        guard let qR = resolveRadius(queryRadius) else { return false }
        let useGrp = groupsEnabled && bufQueryGroupIds != nil && bufFaceGroupIds != nil
        let qGrpBuf = useGrp ? bufQueryGroupIds! : bufDummy
        let fGrpBuf = useGrp ? bufFaceGroupIds! : bufDummy
        let maskBuf = activeQueries ?? bufDummy
        let dist2Buf = nearestDist2 ?? bufDummy

        if config.backend == .bvh8 {
            guard let bvh = ensureBvh8() else { return false }
            var p = bvh.params
            p.faceU.queryRadius = qR
            p.faceU.queryRadiusSq = qR * qR
            p.faceU.maxPairs = 0
            p.clearCounters = 0
            p.hasActiveMask = activeQueries != nil ? 1 : 0
            p.hasNearestDist2 = nearestDist2 != nil ? 1 : 0

            let faceTg = (faceCount + 511) / 512
            let vertTg = (targetVertexCount + 511) / 512
            enc.setComputePipelineState(pipelines.bvhRefitBottom)
            enc.setBytes(&p, length: MemoryLayout<DvtBvh8Params>.stride, index: 0)
            enc.setBuffer(targetPositions, offset: 0, index: 1)
            enc.setBuffer(bvh.faceVertsOrdered, offset: 0, index: 2)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 3)
            enc.setBuffer(bvh.scratchA, offset: 0, index: 4)
            enc.setBuffer(bvh.targetPos4, offset: 0, index: 5)
            enc.setBuffer(bvh.worldOrigins, offset: 0, index: 6)
            enc.setBuffer(bufDummy, offset: 0, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: faceTg + vertTg, height: worldCount, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            encodeBvhUpperPasses(encoder: enc, bvh: bvh, params: &p)

            let boxTest = qR < FCD_BVH8_BOX_TEST_RADIUS
            let pso = pipelines.psoBvhNearest(boxTest: boxTest, useGroups: useGrp)
            let qGroups = max(1, (queryCount + DirectedVtConstants.bvhQueryTgSize - 1) / DirectedVtConstants.bvhQueryTgSize)
            enc.setComputePipelineState(pso)
            enc.setBytes(&p, length: MemoryLayout<DvtBvh8Params>.stride, index: 0)
            enc.setBuffer(queryPositions, offset: 0, index: 1)
            enc.setBuffer(maskBuf, offset: 0, index: 2)
            enc.setBuffer(bufQueryOrder, offset: 0, index: 3)
            enc.setBuffer(bvh.targetPos4, offset: 0, index: 4)
            enc.setBuffer(bvh.faceVertsOrdered, offset: 0, index: 5)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 6)
            enc.setBuffer(bvh.worldOrigins, offset: 0, index: 7)
            enc.setBuffer(nearestFace, offset: 0, index: 8)
            enc.setBuffer(dist2Buf, offset: 0, index: 9)
            enc.setBuffer(qGrpBuf, offset: 0, index: 10)
            enc.setBuffer(fGrpBuf, offset: 0, index: 11)
            enc.dispatchThreadgroups(MTLSize(width: qGroups, height: worldCount, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: DirectedVtConstants.bvhQueryTgSize, height: 1, depth: 1))
            return true
        }

        // Meshlet-kNN
        guard let ms = ensureMeshlet(highRecall: config.meshletHighRecall) else { return false }
        var u = makeMeshletStepParams(ms: ms, qR: qR, maxVt: 0, clearCounters: false,
                                      hasMask: activeQueries != nil, hasNearestDist2: nearestDist2 != nil)

        let maxGatherN = max(targetVertexCount, queryCount)
        let gatherGroups = max(1, (maxGatherN + 255) / 256)
        enc.setComputePipelineState(pipelines.msGatherCfl)
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(targetPositions, offset: 0, index: 1)
        enc.setBuffer(queryPositions, offset: 0, index: 2)
        enc.setBuffer(maskBuf, offset: 0, index: 3)
        enc.setBuffer(ms.reordToOrigV, offset: 0, index: 4)
        enc.setBuffer(bufQueryOrder, offset: 0, index: 5)
        enc.setBuffer(ms.targetPos4, offset: 0, index: 6)
        enc.setBuffer(ms.targetPrevDisc4, offset: 0, index: 7)
        enc.setBuffer(ms.queryPrevDisc4, offset: 0, index: 8)
        enc.setBuffer(ms.worldStates, offset: 0, index: 9)
        enc.setBuffer(bufDummy, offset: 0, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: gatherGroups, height: worldCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pipelines.msBuildBoxes)
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(ms.meshletReordVerts, offset: 0, index: 1)
        enc.setBuffer(ms.meshletFaceCount, offset: 0, index: 2)
        enc.setBuffer(ms.meshletFacesLocal, offset: 0, index: 3)
        enc.setBuffer(ms.targetPos4, offset: 0, index: 4)
        enc.setBuffer(ms.targetPrevDisc4, offset: 0, index: 5)
        enc.setBuffer(ms.triBoxes, offset: 0, index: 6)
        enc.setBuffer(ms.meshletBoxes32, offset: 0, index: 7)
        enc.setBuffer(ms.superBoxes, offset: 0, index: 8)
        enc.setBuffer(ms.worldStates, offset: 0, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: max(1, Int(u.numBlk)), height: worldCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let reuseGroups = max(1, (queryCount + DirectedVtConstants.msReuseTgSize - 1) / DirectedVtConstants.msReuseTgSize)
        enc.setComputePipelineState(pipelines.psoMsReuse(nearestOnly: true, useGroups: useGrp))
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(ms.targetPos4, offset: 0, index: 1)
        enc.setBuffer(queryPositions, offset: 0, index: 2)
        enc.setBuffer(maskBuf, offset: 0, index: 3)
        enc.setBuffer(bufQueryOrder, offset: 0, index: 4)
        enc.setBuffer(ms.meshletFaceReordVerts, offset: 0, index: 5)
        enc.setBuffer(ms.faceAdj4, offset: 0, index: 6)
        enc.setBuffer(ms.vtTopK, offset: 0, index: 7)
        enc.setBuffer(ms.worldStates, offset: 0, index: 8)
        enc.setBuffer(bufDummy, offset: 0, index: 9)
        enc.setBuffer(bufDummy, offset: 0, index: 10)
        enc.setBuffer(bufDummy, offset: 0, index: 11)
        enc.setBuffer(nearestFace, offset: 0, index: 12)
        enc.setBuffer(dist2Buf, offset: 0, index: 13)
        enc.setBuffer(qGrpBuf, offset: 0, index: 14)
        enc.setBuffer(fGrpBuf, offset: 0, index: 15)
        enc.dispatchThreadgroups(MTLSize(width: reuseGroups, height: worldCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: DirectedVtConstants.msReuseTgSize, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        let discGroups = max(1, (Int(u.queryClusterCount) + DirectedVtConstants.msVtSimdGroupsPerTg - 1) / DirectedVtConstants.msVtSimdGroupsPerTg)
        enc.setComputePipelineState(pipelines.psoMsQuery(nearestOnly: true, useGroups: useGrp))
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(ms.targetPos4, offset: 0, index: 1)
        enc.setBuffer(queryPositions, offset: 0, index: 2)
        enc.setBuffer(maskBuf, offset: 0, index: 3)
        enc.setBuffer(ms.queryPrevDisc4, offset: 0, index: 4)
        enc.setBuffer(ms.clusterSpans, offset: 0, index: 5)
        enc.setBuffer(bufQueryOrder, offset: 0, index: 6)
        enc.setBuffer(ms.meshletFaceReordVerts, offset: 0, index: 7)
        enc.setBuffer(ms.faceAdj4, offset: 0, index: 8)
        enc.setBuffer(ms.triBoxes, offset: 0, index: 9)
        enc.setBuffer(ms.meshletBoxes32, offset: 0, index: 10)
        enc.setBuffer(ms.superBoxes, offset: 0, index: 11)
        enc.setBuffer(ms.vtTopK, offset: 0, index: 12)
        enc.setBuffer(ms.worldStates, offset: 0, index: 13)
        enc.setBuffer(bufDummy, offset: 0, index: 14)
        enc.setBuffer(bufDummy, offset: 0, index: 15)
        enc.setBuffer(bufDummy, offset: 0, index: 16)
        enc.setBuffer(nearestFace, offset: 0, index: 17)
        enc.setBuffer(dist2Buf, offset: 0, index: 18)
        enc.setBuffer(qGrpBuf, offset: 0, index: 19)
        enc.setBuffer(fGrpBuf, offset: 0, index: 20)
        enc.dispatchThreadgroups(MTLSize(width: discGroups, height: worldCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: DirectedVtConstants.msVtSimdGroupsPerTg * 32, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        let advGroups = max(1, (worldCount + 255) / 256)
        enc.setComputePipelineState(pipelines.msAdvanceState)
        enc.setBytes(&u, length: MemoryLayout<DvtMeshletParams>.stride, index: 0)
        enc.setBuffer(ms.worldStates, offset: 0, index: 1)
        enc.dispatchThreadgroups(MTLSize(width: advGroups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        return true
    }

    private func encodeBvhUpperPasses(
        encoder enc: MTLComputeCommandEncoder,
        bvh: Bvh8State,
        params p: inout DvtBvh8Params
    ) {
        let numLevels = Int(p.faceU.numLevels)
        guard numLevels > 3 else { return }
        let levelCounts: [UInt32] = withUnsafeBytes(of: p.faceU.levelCount) { raw in
            Array(raw.bindMemory(to: UInt32.self))
        }
        var curIn = bvh.scratchA
        var curOut = bvh.scratchB
        var inStride = p.scratchAStride
        var outStride = p.scratchBStride
        var lvl = 3
        while lvl < numLevels {
            let inCount = levelCounts[lvl - 1]
            let groups = max(1, (Int(inCount) + 511) / 512)
            var up = DvtBvh8UpperParams(
                startLevel: UInt32(lvl),
                inCount: inCount,
                inStride: inStride,
                outStride: outStride
            )
            enc.setComputePipelineState(pipelines.bvhRefitUpper)
            enc.setBytes(&p, length: MemoryLayout<DvtBvh8Params>.stride, index: 0)
            enc.setBytes(&up, length: MemoryLayout<DvtBvh8UpperParams>.stride, index: 1)
            enc.setBuffer(curIn, offset: 0, index: 2)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 3)
            enc.setBuffer(curOut, offset: 0, index: 4)
            enc.setBuffer(bvh.worldOrigins, offset: 0, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: groups, height: worldCount, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            swap(&curIn, &curOut)
            swap(&inStride, &outStride)
            lvl += 3
        }
    }

    private func makeMeshletStepParams(
        ms: MeshletState,
        qR: Float,
        maxVt: UInt32,
        clearCounters: Bool,
        hasMask: Bool,
        hasNearestDist2: Bool
    ) -> DvtMeshletParams {
        var u = ms.params
        u.maxVtPairs = maxVt
        u.clearCounters = clearCounters ? 1 : 0
        u.hasActiveMask = hasMask ? 1 : 0
        u.hasNearestDist2 = hasNearestDist2 ? 1 : 0
        let qR2 = qR * qR
        u.queryRadiusSq = qR2
        u.curRadiusSqBits = qR2.bitPattern
        let highRecall = config.meshletHighRecall
        let discScale: Float = highRecall ? 1.50 : 1.25
        let cflStepScale: Float = highRecall ? 0.35 : 0.45
        let cflCumScale: Float = highRecall ? 0.25 : 0.45
        u.discRadiusSq = (qR * discScale) * (qR * discScale)
        u.cflStepSq = (qR * cflStepScale) * (qR * cflStepScale)
        u.cflCumSq = (qR * cflCumScale) * (qR * cflCumScale)
        return u
    }

    private func ensureStandaloneIo(needMask: Bool) -> StandaloneIo? {
        if var existing = standaloneIo {
            if needMask && existing.mask == nil {
                guard let maskBytes = Int(exactly: UInt64(worldCount) * UInt64(queryCount)),
                      let mBuf = Self.allocShared(device, bytes: maskBytes) else {
                    return nil
                }
                existing.mask = mBuf
                standaloneIo = existing
            }
            return existing
        }
        guard let targetBytes = Int(exactly: UInt64(worldCount) * UInt64(targetVertexCount) * 12),
              let queryBytes = Int(exactly: UInt64(worldCount) * UInt64(queryCount) * 12),
              let outBytes = Int(exactly: UInt64(maxVtPairs) * 4),
              let tBuf = Self.allocShared(device, bytes: targetBytes),
              let qBuf = Self.allocShared(device, bytes: queryBytes),
              let vtQBuf = Self.allocShared(device, bytes: outBytes),
              let vtFBuf = Self.allocShared(device, bytes: outBytes),
              let cntBuf = Self.allocShared(device, bytes: 32, zero: true) else {
            return nil
        }
        var mBuf: MTLBuffer? = nil
        if needMask {
            guard let maskBytes = Int(exactly: UInt64(worldCount) * UInt64(queryCount)),
                  let allocatedMask = Self.allocShared(device, bytes: maskBytes) else {
                return nil
            }
            mBuf = allocatedMask
        }
        let created = StandaloneIo(target: tBuf, query: qBuf, mask: mBuf, vtQ: vtQBuf, vtF: vtFBuf, counts: cntBuf)
        standaloneIo = created
        return created
    }

    private func ensureStandaloneNearestIo(needMask: Bool) -> StandaloneNearestIo? {
        if var existing = standaloneNearestIo {
            if needMask && existing.mask == nil {
                guard let maskBytes = Int(exactly: UInt64(worldCount) * UInt64(queryCount)),
                      let mBuf = Self.allocShared(device, bytes: maskBytes) else {
                    return nil
                }
                existing.mask = mBuf
                standaloneNearestIo = existing
            }
            return existing
        }
        guard let targetBytes = Int(exactly: UInt64(worldCount) * UInt64(targetVertexCount) * 12),
              let queryBytes = Int(exactly: UInt64(worldCount) * UInt64(queryCount) * 12),
              let outBytes = Int(exactly: UInt64(worldCount) * UInt64(queryCount) * 4),
              let tBuf = Self.allocShared(device, bytes: targetBytes),
              let qBuf = Self.allocShared(device, bytes: queryBytes),
              let faceBuf = Self.allocShared(device, bytes: outBytes),
              let dist2Buf = Self.allocShared(device, bytes: outBytes) else {
            return nil
        }
        var mBuf: MTLBuffer? = nil
        if needMask {
            guard let maskBytes = Int(exactly: UInt64(worldCount) * UInt64(queryCount)),
                  let allocatedMask = Self.allocShared(device, bytes: maskBytes) else {
                return nil
            }
            mBuf = allocatedMask
        }
        let created = StandaloneNearestIo(target: tBuf, query: qBuf, mask: mBuf, nearestFace: faceBuf, nearestDist2: dist2Buf)
        standaloneNearestIo = created
        return created
    }

    /// Standalone synchronous Top-K detection from raw CPU pointers (used by C ABI and benchmarks).
    /// Returns `nil` on invalid `queryRadius` or staging buffer failure.
    public func detectRaw(
        targetXyzPtr: UnsafePointer<Float>,
        queryXyzPtr: UnsafePointer<Float>,
        activeQueriesPtr: UnsafePointer<UInt8>? = nil,
        queryRadius: Float = 0,
        outVtQ: UnsafeMutablePointer<UInt32>?,
        outVtF: UnsafeMutablePointer<UInt32>?,
        vtOutputCapacity: Int? = nil
    ) -> (vtCount: Int, gpuMs: Double)? {
        lastFoundVtCount = 0
        guard let qR = resolveRadius(queryRadius) else { return nil }
        guard let io = ensureStandaloneIo(needMask: activeQueriesPtr != nil) else { return nil }

        let targetBytes = worldCount * targetVertexCount * 12
        let queryBytes = worldCount * queryCount * 12
        io.target.contents().copyMemory(from: targetXyzPtr, byteCount: targetBytes)
        io.query.contents().copyMemory(from: queryXyzPtr, byteCount: queryBytes)
        var maskBuf: MTLBuffer? = nil
        if let mPtr = activeQueriesPtr, let mBuf = io.mask {
            mBuf.contents().copyMemory(from: mPtr, byteCount: worldCount * queryCount)
            maskBuf = mBuf
        }

        guard let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return nil
        }
        let ok = encodeDirectedVt(
            encoder: enc,
            targetPositions: io.target,
            queryPositions: io.query,
            activeQueries: maskBuf,
            queryRadius: qR,
            vtPairQ: io.vtQ,
            vtPairF: io.vtF,
            counters: io.counts
        )
        enc.endEncoding()
        guard ok else { return nil }

        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { return nil }
        let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0

        let rawFound = Int(io.counts.contents().assumingMemoryBound(to: UInt32.self)[0])
        lastFoundVtCount = rawFound
        let cap = min(maxVtPairs, max(0, vtOutputCapacity ?? maxVtPairs))
        let vtCnt = min(rawFound, cap)
        if let dstQ = outVtQ, vtCnt > 0 {
            dstQ.update(from: io.vtQ.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
        }
        if let dstF = outVtF, vtCnt > 0 {
            dstF.update(from: io.vtF.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
        }
        return (vtCnt, gpuMs)
    }

    /// Standalone synchronous Swift Top-K directed VT detection.
    public func detect(
        targetPositions: [Float],
        queryPositions: [Float],
        activeQueries: [UInt8]? = nil,
        queryRadius: Float? = nil
    ) -> DirectedVtResult {
        precondition(targetPositions.count == worldCount * targetVertexCount * 3,
                     "targetPositions count must equal worldCount * targetVertexCount * 3")
        precondition(queryPositions.count == worldCount * queryCount * 3,
                     "queryPositions count must equal worldCount * queryCount * 3")
        if let mask = activeQueries {
            precondition(mask.count == worldCount * queryCount,
                         "activeQueries count must equal worldCount * queryCount")
        }

        let qR = queryRadius ?? config.queryRadius
        let res: (vtCount: Int, gpuMs: Double)? = targetPositions.withUnsafeBufferPointer { tBuf in
            queryPositions.withUnsafeBufferPointer { qBuf in
                if let mask = activeQueries {
                    return mask.withUnsafeBufferPointer { mBuf in
                        detectRaw(targetXyzPtr: tBuf.baseAddress!, queryXyzPtr: qBuf.baseAddress!,
                                  activeQueriesPtr: mBuf.baseAddress, queryRadius: qR,
                                  outVtQ: nil, outVtF: nil)
                    }
                } else {
                    return detectRaw(targetXyzPtr: tBuf.baseAddress!, queryXyzPtr: qBuf.baseAddress!,
                                     activeQueriesPtr: nil, queryRadius: qR,
                                     outVtQ: nil, outVtF: nil)
                }
            }
        }
        guard let r = res, let io = standaloneIo else {
            return DirectedVtResult(vtQ: [], vtF: [], foundCount: 0, gpuMs: 0)
        }
        let qPtr = io.vtQ.contents().assumingMemoryBound(to: UInt32.self)
        let fPtr = io.vtF.contents().assumingMemoryBound(to: UInt32.self)
        return DirectedVtResult(
            vtQ: Array(UnsafeBufferPointer(start: qPtr, count: r.vtCount)),
            vtF: Array(UnsafeBufferPointer(start: fPtr, count: r.vtCount)),
            foundCount: lastFoundVtCount,
            gpuMs: r.gpuMs
        )
    }

    /// Standalone synchronous Top-1 nearest-face detection from raw CPU pointers.
    /// Returns GPU time in milliseconds on success, or `nil` on invalid input/failure.
    public func detectNearestRaw(
        targetXyzPtr: UnsafePointer<Float>,
        queryXyzPtr: UnsafePointer<Float>,
        activeQueriesPtr: UnsafePointer<UInt8>? = nil,
        queryRadius: Float = 0,
        outNearestFace: UnsafeMutablePointer<Int32>,
        outNearestDist2: UnsafeMutablePointer<Float>? = nil
    ) -> Double? {
        guard let qR = resolveRadius(queryRadius) else { return nil }
        guard let io = ensureStandaloneNearestIo(needMask: activeQueriesPtr != nil) else { return nil }

        let targetBytes = worldCount * targetVertexCount * 12
        let queryBytes = worldCount * queryCount * 12
        let totalQueries = worldCount * queryCount
        io.target.contents().copyMemory(from: targetXyzPtr, byteCount: targetBytes)
        io.query.contents().copyMemory(from: queryXyzPtr, byteCount: queryBytes)
        var maskBuf: MTLBuffer? = nil
        if let mPtr = activeQueriesPtr, let mBuf = io.mask {
            mBuf.contents().copyMemory(from: mPtr, byteCount: totalQueries)
            maskBuf = mBuf
        }

        guard let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return nil
        }
        let ok = encodeDirectedVtNearest(
            encoder: enc,
            targetPositions: io.target,
            queryPositions: io.query,
            activeQueries: maskBuf,
            queryRadius: qR,
            nearestFace: io.nearestFace,
            nearestDist2: outNearestDist2 != nil ? io.nearestDist2 : nil
        )
        enc.endEncoding()
        guard ok else { return nil }

        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { return nil }
        let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0

        outNearestFace.update(from: io.nearestFace.contents().bindMemory(to: Int32.self, capacity: totalQueries), count: totalQueries)
        if let dstD2 = outNearestDist2 {
            dstD2.update(from: io.nearestDist2.contents().bindMemory(to: Float.self, capacity: totalQueries), count: totalQueries)
        }
        return gpuMs
    }

    /// Standalone synchronous Swift Top-1 nearest-face directed VT detection.
    public func detectNearest(
        targetPositions: [Float],
        queryPositions: [Float],
        activeQueries: [UInt8]? = nil,
        queryRadius: Float? = nil
    ) -> DirectedVtNearestResult {
        let totalQueries = worldCount * queryCount
        precondition(targetPositions.count == worldCount * targetVertexCount * 3,
                     "targetPositions count must equal worldCount * targetVertexCount * 3")
        precondition(queryPositions.count == totalQueries * 3,
                     "queryPositions count must equal worldCount * queryCount * 3")
        if let mask = activeQueries {
            precondition(mask.count == totalQueries,
                         "activeQueries count must equal worldCount * queryCount")
        }

        let qR = queryRadius ?? config.queryRadius
        var facesOut = [Int32](repeating: -1, count: totalQueries)
        var dist2Out = [Float](repeating: qR * qR, count: totalQueries)
        let ms: Double? = targetPositions.withUnsafeBufferPointer { tBuf in
            queryPositions.withUnsafeBufferPointer { qBuf in
                facesOut.withUnsafeMutableBufferPointer { fOut in
                    dist2Out.withUnsafeMutableBufferPointer { dOut in
                        if let mask = activeQueries {
                            return mask.withUnsafeBufferPointer { mBuf in
                                detectNearestRaw(targetXyzPtr: tBuf.baseAddress!, queryXyzPtr: qBuf.baseAddress!,
                                                 activeQueriesPtr: mBuf.baseAddress, queryRadius: qR,
                                                 outNearestFace: fOut.baseAddress!, outNearestDist2: dOut.baseAddress)
                            }
                        } else {
                            return detectNearestRaw(targetXyzPtr: tBuf.baseAddress!, queryXyzPtr: qBuf.baseAddress!,
                                                    activeQueriesPtr: nil, queryRadius: qR,
                                                    outNearestFace: fOut.baseAddress!, outNearestDist2: dOut.baseAddress)
                        }
                    }
                }
            }
        }
        return DirectedVtNearestResult(nearestFace: facesOut, nearestDist2: dist2Out, gpuMs: ms ?? 0)
    }
}
