import Foundation
import Metal
import QuartzCore
import Synchronization

/// One stacked-GEMV segment, as `Seg` in gemv.metal.
struct Seg {
    var w: UInt64, s: UInt64, b: UInt64
    var end: UInt32, x: UInt32, y: UInt32, pad: UInt32 = 0
}

struct KVJob { var k: UInt32, v: UInt32, kc: UInt32, vc: UInt32 }

struct AttnParams {
    var S: Int32, CH: Int32, C: Int32, maxS: Int32, pos: Int32, ng: Int32, pad0: Int32 = 0, pad1: Int32 = 0
}

struct MoEWeights {
    var router: UInt64
    var fc_w: UInt64, fc_s: UInt64, fc_b: UInt64, sh_w: UInt64, sh_s: UInt64, sh_b: UInt64, bias: UInt64
    var pw: UInt64, ps: UInt64, pb: UInt64, spw: UInt64, sps: UInt64, spb: UInt64
}

/// The decode engine: the weights, every activation and cache buffer, and the encoding of one token's
/// step into one command buffer.
public final class Engine: @unchecked Sendable {
    public let ctx: MetalContext
    /// The model's shape, from its config.json: every plan, buffer and kernel instantiation below
    /// derives from it.
    public let config: ModelConfig
    public let weights: SafeTensors
    /// Full layers whose keys the sparse layers after them select from (config.selects, kept).
    let selects: Set<Int>
    public let table: EngramTable
    public let maxContext: Int
    public internal(set) var position = 0

    let W: MTLBuffer
    /// The MoE down projections neuron-major (moe_fused's sparse down reads a live neuron's row in
    /// one load), or nil on an iPhone with 8 GB of memory or less (`neuronMajorMemory`): a decode
    /// step binds both this copy (1.7 GB for Embla 1) and W, and on an 8 GB iPhone (5.3 GB GPU
    /// working set) every step's command buffer then failed with
    /// kIOGPUCommandBufferCallbackErrorOutOfMemory. moe_fused (NMAJOR 0) reads them from W as
    /// published instead. EMBLA_NM=0 or 1 overrides it.
    let nm: MTLBuffer?
    /// The memory above which an iPhone gets `nm`: more than 8 GB (12 GB iPhones). An iPhone's
    /// physicalMemory is a little under its nominal size. Macs always build it.
    static let neuronMajorMemory: UInt64 = 8 << 30
    let state, x, hs, qkv, o, hmlp, rlogits, route, part, apart, counter, scores, sel: MTLBuffer
    let e, ekv, hist, cache, tokens, greedy, m0, stats: MTLBuffer
    /// Learn each step's token by polling the word the argmax writes for the CPU (greedy[-1]), which
    /// the CPU sees ~60 µs before the command buffer's completion (EMBLA_POLL=0: wait for it).
    /// The other direction, CPU to GPU, goes through `engramReady`: a GPU kernel spinning on memory
    /// the CPU writes does not see the write for about a millisecond.
    public let poll = ProcessInfo.processInfo.environment["EMBLA_POLL"] != "0"
    /// Signaled by the CPU with position + 1 once that position's engram rows are in `e`.
    let engramReady: MTLSharedEvent
    /// engramReady's value before this sequence's first position: a shared event only counts up,
    /// so each sequence continues from where the last one left it (resetting it to 0 did not take
    /// effect on the A20 Pro, and later sequences' steps then read their engram rows before the CPU
    /// had written them).
    var engramBase: UInt64 = 0
    /// Orders the GPU work of decode steps and prefill chunks: every such command buffer waits for
    /// the one before it to signal. One queue did not: the next step's embedding and layer 0 could
    /// start while the previous step was still running.
    let gpuChain: MTLEvent
    var chainValue: UInt64 = 0

    /// A command buffer that starts after the last chained one has finished.
    func chainedCommandBuffer() -> MTLCommandBuffer {
        let cb = ctx.queue.makeCommandBuffer()!
        cb.encodeWaitForEvent(gpuChain, value: chainValue)
        return cb
    }

    /// Ends a chained command buffer's work (after its last encoder): the next may start.
    func endChained(_ cb: MTLCommandBuffer) {
        chainValue += 1
        cb.encodeSignalEvent(gpuChain, value: chainValue)
    }
    var promptEnd = 0
    /// The position being encoded.
    var encPos = 0
    public let logits: MTLBuffer
    private(set) var queries: MTLBuffer!
    /// When set, every mix output of a step is copied here in order (for checking against a reference).
    public var debugMixes: MTLBuffer?
    /// Profiling only: parts of the step to leave out ("mix", "qkv", "attn", "oproj", "router",
    /// "moe", "reduce", "dense", "engram", "lmhead"). The output is then wrong; the time is not.
    public var skip: Set<String> = []
    /// Profiling only: parts of the step to encode twice (after a barrier), so that the step's time
    /// grows by what they cost in place.
    public var twice: Set<String> = []

    var ids: [UInt64] = []

    // ------------------------------------------------------------------ pipelines and plans

    struct Mix {
        let pipeline: MTLComputePipelineState
        let col: Int32, k: Int
        /// The sources' logit offsets apply (srcBias).
        var bias = false
    }

    struct Layer {
        let i: Int
        /// 0, or 1 for a looped layer's second pass (`ModelConfig.loop`).
        let pass: Int
        let kind: ModelConfig.Attention
        /// The q/k/v GEMV, which computes its input mixes (columns attnCol ..) itself, and the router
        /// (or layer 0's c_fc), which computes its own (mlpCol); nil for a layer without an MLP.
        let qkvPipe: MTLComputePipelineState, mlpPipe: MTLComputePipelineState?
        let attnCol: Int32, attnK: Int, mlpCol: Int32, mlpK: Int
        /// When the sources change before this layer: prep's pipeline and its columns.
        let prep: Prep?
        /// Before prep: the looped blocks' second sources b* (the loop's end).
        var loopEnd = false
        /// The sources before this pass, and how a block start changes them (as `prep` makes them;
        /// the batched prefill's mixes do the same): append x, copy x to that loopX row, offsets.
        var sources = 0, append = false, save = -1, bias = false
        let qkv: [Seg], oproj: [Seg], oFirst: Bool
        let qGain: Int, kGain: Int, nGains: Int32
        let kvJobs: [KVJob]
        let kOffset: Int, vOffset: Int   // bytes into `cache`: sliding ring, or the attended full layer
        let dense: (fc: [Seg], proj: [Seg])?
        let moe: MoEWeights?
        /// The q/k/v GEMV reads its input mixes from hs, written by the layer before's MoE reduce
        /// (or by prep at a block start), instead of computing them in every threadgroup.
        var premixed = false
        /// The MoE reduce's pipeline, and the next layer's mix columns when it writes them.
        var reduce: (pipe: MTLComputePipelineState, col: Int32)? = nil
    }

    /// The step's sub-layer passes in order: layers 0 ..< loop end, the loop's second pass, the rest.
    var layers: [Layer] = []
    var engramMix: Mix!, finalMix: Mix!
    /// The loop (`ModelConfig.loop`): the first and second passes' sums of its blocks (f32, [2 blocks][D]:
    /// x1 of each block, then x2 of all but the last, which is x at the loop's end), loop_alpha (f32),
    /// the logit offset of each source slot (f32 [NSRC]: zero but the looped blocks' and their b*'s),
    /// and the kernel that makes the b*.
    var loopX: MTLBuffer?, loopAlpha: MTLBuffer?, srcBias: MTLBuffer?
    var pLoopStar: MTLComputePipelineState?
    var engramSegs: [Seg] = [], lmHead: [Seg] = []
    var wte: (UInt64, UInt64, UInt64) = (0, 0, 0)
    var convWeight = 0

    let gemvPipes: [MTLComputePipelineState]
    /// A prep dispatch: its pipeline, its first column and their count, and (save >= 0) the loopX row
    /// it also copies x to.
    typealias Prep = (pipe: MTLComputePipelineState, col: Int32, count: Int, save: Int)
    var prep0: Prep!
    var prep1: Prep!
    let pSliding, pKV, pFull, pFullScores, pSparse, pSparseSel, pSparseShort, pSelect: MTLComputePipelineState
    var reduceTGs: Int { config.hidden * reduceGroups / 256 }
    let dots: MTLBuffer
    let pFused, pShared, pReduce, pEmbed, pGate, pArgmax, pSample, pCopy: MTLComputePipelineState
    /// How `generate` picks each token (greedy unless it is told otherwise).
    public private(set) var sampling = Sampling.greedy
    let sampleScratch: MTLBuffer
    /// The shared expert's MoE slices beside the router (they need no routing), the routed ones
    /// after it (EMBLA_SHARED=1).
    static let sharedBeside = ProcessInfo.processInfo.environment["EMBLA_SHARED"] == "1"

    /// Tuning overrides from the environment, e.g. EMBLA_MOE="UNR=8,RPI=2".
    /// Rows a simdgroup takes in the GEMVs, and in the GEMVs that compute their input mixes (a
    /// threadgroup is 8 simdgroups).
    static let gemvRows = envMacros("EMBLA_GEMV")["ROWS"] ?? 1
    static let mixRows = envMacros("EMBLA_GEMV")["MIXROWS"] ?? 2

    /// Positions of engram rows the CPU may read ahead of the GPU (the prompt's are known).
    static let engramRing = 64
    /// The full layers' caches in int8 (common.metal's KV8), EMBLA_KV8=0: bf16.
    public static let kv8 = ProcessInfo.processInfo.environment["EMBLA_KV8"] != "0"
    /// Simdgroups a head in sliding attention (each takes every NS-th of the 128 keys).
    static let slidingSG = envMacros("EMBLA_SLIDING")["NS"] ?? 16
    /// Positions in the sliding layers' caches and the engram's history (RING, HRING in the
    /// kernels): the window or the conv's reach, plus a prefill chunk.
    static let ring = 4096

    public static func envMacros(_ name: String) -> [String: Int] {
        var m: [String: Int] = [:]
        for kv in (ProcessInfo.processInfo.environment[name] ?? "").split(separator: ",") {
            let p = kv.split(separator: "=")
            if p.count == 2, let v = Int(p[1]) { m[String(p[0])] = v }
        }
        return m
    }

    /// A kernel file on the neural accelerators: MLX's NAX tiles (nax.metal), then as kernelSource.
    public static func naxSource(_ name: String) throws -> String {
        try kernelFile("nax") + "\n" + kernelSource(name)
    }

    public static func kernelSource(_ name: String) throws -> String {
        try (kv8 ? "#define KV8 1\n" : "") + kernelFile("common") + "\n" + kernelFile(name)
    }

    /// Kernel work on a device: a directory whose `<name>.metal` files replace the built-in ones
    /// (EMBLA_KERNELS; relative to the app's Documents on iOS), so a kernel can change without a
    /// rebuild. The kernels compile from source at load either way.
    static let kernelOverrides: URL? = {
        guard let dir = ProcessInfo.processInfo.environment["EMBLA_KERNELS"], !dir.isEmpty else { return nil }
        if dir.hasPrefix("/") { return URL(fileURLWithPath: dir) }
        return FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(dir)
    }()

    static func kernelFile(_ n: String) throws -> String {
        if let dir = kernelOverrides {
            let url = dir.appendingPathComponent(n + ".metal")
            if FileManager.default.fileExists(atPath: url.path) { return try String(contentsOf: url, encoding: .utf8) }
        }
        guard let url = Bundle.module.url(forResource: n, withExtension: "metal", subdirectory: "Kernels") else {
            throw EngineError.badFile("Kernels/\(n).metal")
        }
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// A kernel file as `kernelSource`, with the model's per-token layouts: NSRC source slots in the
    /// AttnRes state, NMIX mixes in a mix output (mix.metal, prefill.metal).
    func kernel(_ name: String) throws -> String {
        "#define NSRC \(config.sourceSlots)\n#define NMIX \(config.mixSlots)\n" + (try Self.kernelSource(name))
    }

    /// The shapes the kernels are written for (common.metal's D, HD and EPS; moe.metal's E, TOPK, F,
    /// FS; attention.metal's heads, TOPK and RECENT; the AttnRes and K/V plans `buildPlans` makes),
    /// and the config options this engine runs. Anything else is refused by name rather than run wrong.
    public static func check(_ c: ModelConfig) throws {
        var no: [String] = c.unknownOptions.map { "\($0) (not run by this engine)" }
        func need(_ ok: Bool, _ what: @autoclosure () -> String) { if !ok { no.append(what()) } }
        need(c.hidden == 2048, "hidden_size \(c.hidden) (kernels: 2048)")
        need(c.headDim == 128, "head_dim \(c.headDim) (kernels: 128)")
        need(c.heads == 16 && c.kvHeads == 2, "\(c.heads) heads, \(c.kvHeads) kv heads (kernels: 16, 2)")
        need(c.slidingHeads == 16 && c.slidingKVHeads == 4, "sliding \(c.slidingHeads) heads, \(c.slidingKVHeads) kv heads (kernels: 16, 4)")
        need(c.window == 128, "sliding_window \(c.window) (kernels: 128)")
        need(c.sparseTopK == 1024 && c.sparseRecent == 128, "sparse_topk \(c.sparseTopK), sparse_recent \(c.sparseRecent) (kernels: 1024, 128)")
        need(c.experts == 96 && c.expertsPerToken == 8 && c.expertDim == 512 && c.sharedDim == 1024,
             "experts \(c.experts) x \(c.expertDim), top \(c.expertsPerToken), shared \(c.sharedDim) (kernels: 96 x 512, top 8, shared 1024)")
        need(c.denseDim == 2048, "intermediate_size \(c.denseDim) (kernels: 2048)")
        need(c.rmsEps == 0.0078125, "rms_norm_eps \(c.rmsEps) (kernels: 2^-7)")
        need(c.logitSoftcap == 15, "final_logit_softcapping \(c.logitSoftcap) (kernels: 15)")
        need(c.ropeTheta == 10000 && c.ropeFraction == 0.5, "rope theta \(c.ropeTheta), fraction \(c.ropeFraction) (kernels: 10000, 0.5)")
        need(c.vocab <= 65536, "vocab_size \(c.vocab) (token ids are 16 bits in the step's polled word)")
        let e = c.engram, t = EngramTable.self
        need(e.layer == 0 && e.conv == 4 && e.heads == t.heads && e.pageHeads == t.pageHeads && e.headDim == t.dim
             && e.pages == t.pages && e.pageBytes == 4096 && e.orders.map(UInt64.init) == t.orders,
             "engram (layer \(e.layer), \(e.heads) heads, \(e.pages) pages, orders \(e.orders)): EngramTable reads one layout, after layer 0")
        need(c.mlp.first == .dense, "layer 0's MLP \(c.mlp.first.map(\.rawValue) ?? "-") (the step's first command buffer runs a dense one)")
        for i in 1 ..< c.layers where c.mlp[i] == .dense { need(false, "layer \(i)'s MLP dense (only layer 0 is dense)") }
        for i in c.kvMixLayers {
            need(i < c.layers && c.attention[i] == .full && c.kvSources[i] == i, "kv_mix_layers \(i): not a full layer that is its own K/V source")
        }
        if let l = c.loop {
            need(l.lowerBound > c.engram.layer && l.lowerBound % c.resBlock == 0 && l.upperBound % c.resBlock == 0,
                 "loop_config \(l): whole AttnRes blocks after the engram's layer")
            need(l.upperBound <= c.prefillLayers, "loop_config \(l): past the prefill half (num_prefill_layers \(c.prefillLayers))")
            need(l.allSatisfy { c.attention[$0] == .sliding }, "loop_config \(l): only sliding layers are looped")
        }
        need(c.loop == nil ? c.loopMLPSkip.isEmpty : c.loopMLPSkip.isSubset(of: Set(c.loop!)), "loop_config's mlp_skip_layers outside the loop")
        for i in c.routerMixLayers { need(i < c.layers && c.mlp[i] == .moe, "router_mix_layers \(i): not an MoE layer") }
        need(c.attention.first == .sliding, "layer 0's attention \(c.attention.first.map(\.rawValue) ?? "-")")
        for i in 0 ..< c.layers where c.attention[i] == .sparse { need(c.blockFull(i) != nil, "sparse layer \(i) has no full layer before it") }
        let full = Set((0 ..< c.layers).filter { c.attention[$0] == .full })
        need(Set(c.kvSources.keys) == full, "kv_sources must name every full layer")
        for (f, s) in c.kvSources {
            need(full.contains(s) && c.kvSources[s] == s, "kv_sources \(f): \(s) is not a full layer that is its own source")
            need(s <= c.prefillLayers, "kv_sources \(f): \(s) is past the prefill half (num_prefill_layers \(c.prefillLayers))")
        }
        need(c.prefillLayers < c.layers && full.contains(c.prefillLayers), "num_prefill_layers \(c.prefillLayers): the prefill half ends at a full layer's K/V")
        // the q/k/v rows of a layer, and the K/V of the full layers it bridges to, fit the 4096-wide qkv row
        for i in 0 ..< c.layers {
            let rows = c.heads * c.headDim + (c.attention[i] == .sliding ? 2 * c.slidingKVHeads * c.headDim
                : c.kvSources[i] == i ? 2 * c.kvHeads * c.headDim * (1 + (c.bridges[i]?.count ?? 0)) : 0)
            need(rows <= qkvWidth, "layer \(i)'s q/k/v rows \(rows) (at most \(qkvWidth))")
        }
        if !no.isEmpty { throw EngineError.unsupported(no.joined(separator: "; ")) }
    }

    /// Columns of a token's q/k/v row (and of the prefill's).
    static let qkvWidth = 4096

    public init(modelDirectory: URL, maxContext: Int = 8192, ctx: MetalContext? = nil) throws {
        config = try ModelConfig.load(directory: modelDirectory)
        try Self.check(config)
        selects = config.selects
        let ctx = try ctx ?? MetalContext()
        self.ctx = ctx
        self.maxContext = maxContext
        weights = try SafeTensors(url: modelDirectory.appendingPathComponent("model.safetensors"), device: ctx.device)
        table = try EngramTable(url: modelDirectory.appendingPathComponent("engram_table.safetensors"))
        W = weights.buffer
        let dev = ctx.device

        // kernels
        let gemv = try Self.kernelSource("gemv"), attn = try Self.kernelSource("attention")
        let moe = try Self.kernelSource("moe"), misc = try Self.kernelSource("misc")
        gemvPipes = try (0 ..< 5).map { try ctx.pipeline("gemv", source: gemv, macros: ["EPI": $0, "ROWS": Self.gemvRows]) }
        pSliding = try ctx.pipeline("attn_sliding", source: attn, macros: ["SCORES": 0, "SEL": 0, "NS": Self.slidingSG])
        pKV = try ctx.pipeline("kv_append", source: attn, macros: ["SCORES": 0, "SEL": 0])
        let fullName = Self.kv8 ? "attn_full8" : "attn_full"
        pFull = try ctx.pipeline(fullName, source: attn, macros: ["SCORES": 0, "SEL": 0])
        pFullScores = try ctx.pipeline(fullName, source: attn, macros: ["SCORES": 1, "SEL": 0])
        let sparseName = Self.kv8 ? "attn_sparse8" : "attn_sparse"
        pSparse = try ctx.pipeline(sparseName, source: attn, macros: ["SCORES": 0, "SEL": 0])
        pSparseShort = try ctx.pipeline("attn_sparse_short", source: attn, macros: ["SCORES": 0, "SEL": 0])
        pSparseSel = try ctx.pipeline(sparseName, source: attn, macros: ["SCORES": 0, "SEL": 1])
        pSelect = try ctx.pipeline("select_keys", source: attn, macros: ["SCORES": 0, "SEL": 0])
        pReduce = try ctx.pipeline("moe_reduce", source: moe, macros: ["RG": 1])
        dots = buf(64 * 8 * 4)
        pEmbed = try ctx.pipeline("embed", source: misc)
        pGate = try ctx.pipeline("engram_gate", source: misc)
        pArgmax = try ctx.pipeline("argmax", source: misc)
        pSample = try ctx.pipeline("sample", source: misc)
        for (p, what) in [(pSelect, "select_keys"), (pGate, "engram_gate"), (pArgmax, "argmax"), (pSample, "sample")] {
            try needThreads(p, 1024, what)
        }
        pCopy = try ctx.pipeline("copy16", source: misc)

        // activations
        func buf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: bytes, options: .storageModeShared)! }
        let c = config, d = c.hidden, hd = c.headDim
        state = buf(c.sourceSlots * d * 2)
        x = buf(d * 4)
        hs = buf(c.mixSlots * d * 2)
        qkv = buf(Self.qkvWidth * 2)
        o = buf(d * 2)
        hmlp = buf(d * 2)
        rlogits = buf(c.experts * 4)
        route = buf(2 * c.expertsPerToken * 4)
        part = buf(Self.moeSlices(c) * d * 4)
        apart = buf((maxContext / 64 + 2) * c.heads * (hd + 2) * 4)
        counter = buf(64)
        scores = buf(c.kvHeads * maxContext * 4)
        sel = buf(c.kvHeads * (c.sparseTopK + c.sparseRecent) * 4)
        e = buf(Self.engramRing * d * 2)   // a ring by position, so the CPU can read ahead
        ekv = buf(2 * d * 2)
        hist = buf(Self.ring * d * 2)
        tokens = buf((maxContext + 2) * 4)
        greedy = buf((maxContext + 3) * 4)
        engramReady = dev.makeSharedEvent()!
        gpuChain = dev.makeEvent()!
        let columns = Self.queryColumns(c)
        m0 = buf(columns * d * 2)
        stats = buf(columns * 16)
        logits = buf(c.vocab * 4)
        sampleScratch = buf(c.vocab * 4)

        // caches: a ring [kv heads][ring][head dim] for each sliding layer, then [kv heads][maxContext][head dim]
        // for each full layer, k then v each (with KV8 int8 rows, then their [kv heads][maxContext] float scales)
        var cacheBytes = 0
        var slidingOffset: [Int: (Int, Int)] = [:], fullOffset: [Int: (Int, Int)] = [:]
        for i in 0 ..< c.layers where c.attention[i] == .sliding {
            let n = c.slidingKVHeads * Self.ring * hd * 2
            slidingOffset[i] = (cacheBytes, cacheBytes + n)
            cacheBytes += 2 * n
        }
        for i in 0 ..< c.layers where c.attention[i] == .full {
            let n = Self.kv8 ? c.kvHeads * maxContext * (hd + 4) : c.kvHeads * maxContext * hd * 2
            fullOffset[i] = (cacheBytes, cacheBytes + n)
            cacheBytes += 2 * n
        }
        // the loop's second pass: a ring of its own for each looped (sliding) layer, after the others
        var loopOffset: [Int: (Int, Int)] = [:]
        for j in c.loop ?? 0 ..< 0 {
            let n = c.slidingKVHeads * Self.ring * hd * 2
            loopOffset[j] = (cacheBytes, cacheBytes + n)
            cacheBytes += 2 * n
        }
        cache = dev.makeBuffer(length: cacheBytes, options: .storageModePrivate)!
        slidingRegions = slidingOffset.sorted { $0.key < $1.key }.map(\.value) + loopOffset.sorted { $0.key < $1.key }.map(\.value)
        fullRegions = fullOffset.sorted { $0.key < $1.key }.map(\.value)
        (slidingCache, fullCache, loopCache) = (slidingOffset, fullOffset, loopOffset)

        // neuron-major down projections, built on the GPU: a slot for each MoE layer, on Macs and on
        // iPhones with more than 8 GB (a decode step binds them beside the weights)
        let perLayer = Self.neuronMajorBytes(c)
        let nmBytes = c.moeLayers.count * perLayer
        #if os(macOS)
        let roomy = true
        #else
        let roomy = ProcessInfo.processInfo.physicalMemory > Self.neuronMajorMemory
        #endif
        switch ProcessInfo.processInfo.environment["EMBLA_NM"] {
        case "0": nm = nil
        case "1": nm = dev.makeBuffer(length: nmBytes, options: .storageModePrivate)!
        default: nm = roomy && nmBytes > 0 ? dev.makeBuffer(length: nmBytes, options: .storageModePrivate) : nil
        }
        let fused = Self.envMacros("EMBLA_FUSED").merging(["NMAJOR": nm != nil ? 1 : 0]) { a, _ in a }
        pFused = try ctx.pipeline("moe_fused", source: moe, macros: fused.merging(["PART": Self.sharedBeside ? 1 : 0]) { a, _ in a })
        pShared = try ctx.pipeline("moe_fused", source: moe, macros: fused.merging(["PART": 2]) { a, _ in a })

        try buildPlans(slidingOffset: slidingOffset, fullOffset: fullOffset, loopOffset: loopOffset, perLayer: perLayer)
        try buildNeuronMajor(source: misc)
        if ProcessInfo.processInfo.environment["EMBLA_VERBOSE"] != nil {
            print("decode: MoE down projections \(nm != nil ? "neuron-major" : "as published")")
        }
        try buildQueries()
        reset()
        if batchedPrefill { _ = prefiller }   // compile its pipelines now, not in the first prompt
    }

    /// Clears the caches and the position for a new sequence. `generate` does this itself when the
    /// prompt shares nothing with what is cached; call it to drop the cache on purpose.
    public func reset() {
        position = 0
        known = []
        ringValidFrom = 0
        ids = [UInt64(config.vocab), UInt64(config.vocab)]
        memset(hist.contents(), 0, hist.length)
        memset(counter.contents(), 0, counter.length)
        memset(greedy.contents(), 0, 4)
    }

    // ------------------------------------------------------------------ prefix cache

    /// Reuse cached keys and values for the start of a prompt (on by default; EMBLA_PREFIX_CACHE=0
    /// turns it off). See `generate`.
    public var prefixCaching = ProcessInfo.processInfo.environment["EMBLA_PREFIX_CACHE"] != "0"
    /// Speculative decoding's verification costs: GPU seconds of a chunk of T tokens (index T, 1 ... 8), measured
    /// once on this device (`calibrateVerify`), and the seconds a scheduled block adds on top (the wait while the rest
    /// of its chunk is encoded after the draft), a running estimate.
    public internal(set) var verifyCost: [Double] = []
    /// The calibration's tables (chunk lengths 1 ... 8) by kernel choice.
    public internal(set) var verifyTables: [String: [Double]] = [:]
    var verifyOverhead = 0.0
    /// The tokens whose keys and values are in the live caches, positions 0 ..< `position`.
    public var cachedTokens: [Int] { Array(known.prefix(position)) }
    /// Prompt tokens the last `generate` took from the cache instead of computing them.
    public internal(set) var reusedTokens = 0

    /// Earlier sequences' keys and values (`PrefixCache`), beside the live caches.
    let prefixStore = PrefixCache(limit: (Int(ProcessInfo.processInfo.environment["EMBLA_CACHE_MB"] ?? "") ?? 512) << 20)
    /// Most bytes the store of earlier sequences holds (EMBLA_CACHE_MB, default 512 MB): the least
    /// recently used go past it. 0 keeps only the live sequence.
    public var prefixCacheLimit: Int {
        get { prefixStore.limit }
        set { prefixStore.limit = max(0, newValue); prefixStore.evict() }
    }
    /// Bytes the store holds now, and its blocks of 128 positions.
    public var prefixCacheBytes: Int { prefixStore.bytes }
    public var prefixCacheBlocks: Int { prefixStore.count }

    /// Drops every stored sequence and the live one.
    public func clearPrefixCache() {
        prefixStore.removeAll()
        reset()
    }

    /// The byte offsets of the sliding and full layers' caches in `cache`, k then v, by layer.
    var slidingRegions: [(Int, Int)] = [], fullRegions: [(Int, Int)] = []
    /// The same regions by layer: a sliding layer's ring, a full layer's cache, a looped layer's second-pass ring.
    var slidingCache: [Int: (Int, Int)] = [:], fullCache: [Int: (Int, Int)] = [:], loopCache: [Int: (Int, Int)] = [:]

    /// The cache a drafter source names (the drafter config's target sources): `full:<l>` the full-attention cache of
    /// l's K/V source (`kv_sources`: what training captured for l, its owner's own K/V, not a bridged layer's), `swa:<l>`
    /// sliding layer l's ring, `swa:<l>.2` the loop's second-pass ring of l. (k, v) byte offsets into `cache`.
    public func cacheRegion(_ source: String) -> (k: Int, v: Int, full: Bool)? {
        let parts = source.split(separator: ":")
        guard parts.count == 2 else { return nil }
        let rest = parts[1].split(separator: ".")
        guard let l = Int(rest[0]) else { return nil }
        if parts[0] == "full" {
            return fullCache[config.kvSources[l] ?? l].map { ($0.0, $0.1, true) }
        }
        guard parts[0] == "swa" else { return nil }
        let r = rest.count > 1 && rest[1] == "2" ? loopCache[l] : slidingCache[l]
        return r.map { ($0.0, $0.1, false) }
    }
    /// The first position whose sliding-layer rows and engram conv inputs in the rings are this
    /// sequence's: 0, or a restored checkpoint's first position (the slots before it hold another
    /// sequence's).
    var ringValidFrom = 0

    /// How many first tokens `prompt` shares with the live caches (at most its length - 1: its
    /// last token's logits pick the first new token).
    func livePrefix(_ prompt: [Int]) -> Int {
        let limit = min(position, known.count, prompt.count - 1)
        var n = 0
        while n < limit && known[n] == prompt[n] { n += 1 }
        return n
    }

    /// Where `prompt` can resume in the live caches: `livePrefix`, unless the window before it is
    /// gone. Decoding at n reads the sliding layers' and the engram conv's rows of up to
    /// `config.window` positions before it, which must be this sequence's (`ringValidFrom`) and not
    /// yet overwritten by later positions in rings of `ring`.
    func reusablePrefix(_ prompt: [Int], live n: Int) -> Int {
        guard prefixCaching, !noWait else { return 0 }
        if position - n > Self.ring - config.window || max(0, n - config.window) < ringValidFrom { return 0 }
        return n
    }

    /// Continues the sequence at position n: the caches of positions 0 ..< n are `tokens`' first n.
    func resume(at n: Int, tokens: [Int]) {
        position = n
        known = Array(tokens.prefix(n))
        memset(counter.contents(), 0, counter.length)
        memset(greedy.contents(), 0, 4)   // the word the CPU polls: no step's tag
        // the step at position n waits for engramReady to pass engramBase + n + 1: above what is
        // signaled now (a shared event only counts up, so it is raised first if it is below n)
        if engramReady.signaledValue < UInt64(n) { engramReady.signaledValue = UInt64(n) }
        engramBase = engramReady.signaledValue - UInt64(n)
    }

    // ------------------------------------------------------------------ weights

    private func t(_ name: String) throws -> SafeTensors.Tensor { try weights.tensor(name) }

    /// A 4-bit matrix as a segment: rows end at `end`, input at `x`, output at `y`.
    private func seg(_ name: String, end: inout Int, x: Int, y: Int) throws -> Seg {
        let w = try t(name + ".weight"), s = try t(name + ".scales"), b = try t(name + ".biases")
        precondition(w.shape[1] == 256, "\(name): segments take 2048 inputs")
        end += w.shape[0]
        return Seg(w: UInt64(w.offset), s: UInt64(s.offset), b: UInt64(b.offset), end: UInt32(end), x: UInt32(x), y: UInt32(y))
    }

    private func mix(n: Int, k: Int, hasX: Bool, norm: Bool, append: Bool, col: Int, bias: Bool = false) throws -> Mix {
        let p = try ctx.pipeline("mix", source: kernel("mix"), macros: [
            "N": n, "K": k, "HAS_X": hasX ? 1 : 0, "NORM": norm ? 1 : 0, "APPEND": append ? 1 : 0, "SBIAS": bias ? 1 : 0,
        ])
        try needThreads(p, 1024, "mix (N \(n), K \(k))")
        return Mix(pipeline: p, col: Int32(col), k: k, bias: bias)
    }

    /// prep for the columns cols, over n sources (the last one appended from x with `append`); `save`:
    /// also copy x to that row of loopX; `bias`: the sources' logit offsets (srcBias).
    private func prep(n: Int, append: Bool, cols: Range<Int>, kout: Int = 0, save: Int = -1, bias: Bool = false) throws -> Prep {
        let p = try ctx.pipeline("prep", source: kernel("mix"), macros: [
            "N": n, "K": 1, "HAS_X": 0, "NORM": 0, "APPEND": append ? 1 : 0, "KOUT": kout,
            "SAVEX": save >= 0 ? 1 : 0, "SBIAS": bias ? 1 : 0,
        ])
        return (p, Int32(cols.lowerBound), cols.count, save)
    }

    var queryNames: [String] = []

    /// One sub-layer pass of the step: layer i, in the first pass or the loop's second.
    struct Pass: Hashable { let i: Int, pass: Int }

    /// The step's passes in order: the first pass up to the loop's end, the loop's second pass, then
    /// the rest of the first.
    static func passes(_ c: ModelConfig) -> [Pass] {
        guard let l = c.loop else { return (0 ..< c.layers).map { Pass(i: $0, pass: 0) } }
        return (0 ..< l.upperBound).map { Pass(i: $0, pass: 0) } + l.map { Pass(i: $0, pass: 1) }
            + (l.upperBound ..< c.layers).map { Pass(i: $0, pass: 0) }
    }

    /// The AttnRes pseudo-queries in column order: each layer's attention query, its own K/V mix's,
    /// the K/V queries of the full layers it bridges to, its MLP's and its router's; the engram's and
    /// the final mix's; then the loop's second pass (each looped layer's attention, MLP and router
    /// queries). With each pass's columns (attention, then MLP: one range).
    static func queryLayout(_ c: ModelConfig) -> (names: [String], attn: [Pass: Int], mlp: [Pass: Int], cols: [Pass: Range<Int>], engram: Int, final: Int) {
        var names: [String] = [], attn: [Pass: Int] = [:], mlp: [Pass: Int] = [:], cols: [Pass: Range<Int>] = [:]
        func layer(_ i: Int, _ pass: Int) {
            let p = "transformer.h.\(i).", key = Pass(i: i, pass: pass), first = names.count
            attn[key] = names.count
            if pass == 0 {
                names.append(p + "attn_res_query")
                if c.kvMixLayers.contains(i) { names.append(p + "kv_res_query") }
                for j in c.bridges[i] ?? [] { names.append("transformer.h.\(j).kv_res_query") }
            } else {
                names.append(p + "loop_attn_res_query")
            }
            if pass == 0 ? c.hasMLP(i) : c.loopHasMLP(i) {
                mlp[key] = names.count
                names.append(p + (pass == 0 ? "" : "loop_") + "mlp_res_query")
                if c.hasRouterMix(i) { names.append(p + (pass == 0 ? "" : "loop_") + "router_res_query") }
            }
            cols[key] = first ..< names.count
        }
        for i in 0 ..< c.layers { layer(i, 0) }
        let engram = names.count
        names.append("engram_res_query")
        let final = names.count
        names.append("final_res_query")
        for j in c.loop ?? 0 ..< 0 { layer(j, 1) }
        return (names, attn, mlp, cols, engram, final)
    }

    static func queryColumns(_ c: ModelConfig) -> Int { queryLayout(c).names.count }

    /// Slices of 64 rows of a token's MoE (the routed experts' and the shared expert's), a threadgroup each.
    static func moeSlices(_ c: ModelConfig) -> Int { (c.expertsPerToken * c.expertDim + c.sharedDim) / 64 }
    var moeSlices: Int { Self.moeSlices(config) }

    /// Bytes of one MoE layer's neuron-major down projections: the routed experts' words, scales and
    /// biases, then the shared expert's.
    static func neuronMajorBytes(_ c: ModelConfig) -> Int {
        let d = c.hidden, e = c.experts, f = c.expertDim, s = c.sharedDim
        return e * d * f / 2 + 2 * e * (f / 64) * d * 2 + d * s / 2 + 2 * (s / 64) * d * 2
    }

    private func buildPlans(slidingOffset: [Int: (Int, Int)], fullOffset: [Int: (Int, Int)], loopOffset: [Int: (Int, Int)], perLayer: Int) throws {
        let c = config, d = c.hidden, hd = c.headDim
        let q = Self.queryLayout(c)
        queryNames = q.names
        let seq = Self.passes(c)
        /// The columns from pass k's to the end of its AttnRes block in the same pass: what a prep there computes.
        func blockColumns(from k: Int) -> Range<Int> {
            let p = seq[k]
            let last = min(c.layers, (p.i / c.resBlock + 1) * c.resBlock) - 1
            return q.cols[p]!.lowerBound ..< q.cols[Pass(i: last, pass: p.pass)]!.upperBound
        }
        let moeSlot = Dictionary(uniqueKeysWithValues: c.moeLayers.enumerated().map { ($1, $0) })
        let gemvSource = try Self.kernelSource("gemv"), moeSource = try Self.kernelSource("moe")
        let qRows = c.heads * hd, kvRows = c.kvHeads * hd, slidingKVRows = c.slidingKVHeads * hd
        let loopEnd = c.loop?.upperBound ?? -1, nb = c.loopBlocks

        for (k, P) in seq.enumerated() {
            let i = P.i, kind = c.attention[i], p = "transformer.h.\(i)."
            let blockStart = c.blockStart(i)
            let second = P.pass == 1
            let n = second ? c.loopSources(i) : c.sources(i)
            let bridged = second ? [] : c.bridges[i] ?? []
            let kvMix = !second && c.kvMixLayers.contains(i)
            let attnK = second ? 1 : c.attentionMixes(i)
            let hasMLP = second ? c.loopHasMLP(i) : c.hasMLP(i)
            let mlpK = hasMLP ? (c.hasRouterMix(i) ? 2 : 1) : 0
            // premixed: its block's prep, or the MoE reduce of the pass before it (not the engram's
            // layer, whose prep does not write them), writes its attention mixes
            let prev = k > 0 ? layers[k - 1] : nil
            let premixed = premix && k > 0 && (blockStart || (prev!.moe != nil && prev!.i != c.engram.layer))
            let qkvPipe = premixed
                ? try ctx.pipeline("gemv", source: gemvSource, macros: ["EPI": 0, "ROWS": Self.gemvRows])
                : try ctx.pipeline("gemv", source: gemvSource, macros: [
                    "EPI": 0, "MIX": 1, "K": attnK, "HAS_X": blockStart ? 0 : 1, "ROWS": Self.mixRows])
            let mlpPipe: MTLComputePipelineState? = !hasMLP ? nil : c.mlp[i] == .dense
                ? try ctx.pipeline("gemv", source: gemvSource, macros: ["EPI": 1, "MIX": 1, "K": 1, "HAS_X": 1, "ROWS": Self.mixRows])
                : try ctx.pipeline("moe_router", source: moeSource, macros: ["HAS_X": 1, "RSG": routerRows, "RMIX": mlpK == 2 ? 1 : 0])
            // the sources change at each block start: a completed block is appended (in the first
            // pass up to the loop's end, and in the second pass), or (the loop's end) the b* were
            // written before; after the engram they change again (prep1, encoded after its gate).
            // The looped blocks' first and second sums are kept (f32) for the b*.
            var blockPrep: Prep? = nil
            var append = false, save = -1
            let bias = !second && loopEnd >= 0 && i >= loopEnd
            if blockStart && i > 0 {
                if let l = c.loop, !second, i == l.upperBound {
                    append = false
                } else if let l = c.loop, second {
                    // at the loop's start: the first pass's last looped block (x1), else the second pass's last (x2)
                    append = true
                    save = i == l.lowerBound ? nb - 1 : nb + (i - l.lowerBound) / c.resBlock - 1
                } else {
                    append = true
                    if let l = c.loop, i > l.lowerBound && i < l.upperBound { save = (i - l.lowerBound) / c.resBlock - 1 }
                }
                blockPrep = try prep(n: n, append: append, cols: blockColumns(from: k), kout: premixed ? attnK : 0, save: save, bias: bias)
            }

            var end = 0
            var qkvSegs = [try seg(p + "attn.c_q", end: &end, x: 0, y: 0)]
            var jobs: [KVJob] = []
            var kOff = 0, vOff = 0
            switch kind {
            case .sliding:
                qkvSegs.append(try seg(p + "attn.c_k", end: &end, x: 0, y: qRows))
                qkvSegs.append(try seg(p + "attn.c_v", end: &end, x: 0, y: qRows + slidingKVRows))
                (kOff, vOff) = second ? loopOffset[i]! : slidingOffset[i]!
            case .full:
                if c.kvSources[i] == i {
                    // its own K/V from its input (mix 0) or its own K/V mix (mix 1), then each bridged
                    // layer's from the mixes after
                    for (m, j) in ([i] + bridged).enumerated() {
                        let pj = "transformer.h.\(j).", mx = m + (kvMix ? 1 : 0)
                        let ky = qRows + 2 * kvRows * m
                        qkvSegs.append(try seg(pj + "attn.c_k", end: &end, x: mx * d, y: ky))
                        qkvSegs.append(try seg(pj + "attn.c_v", end: &end, x: mx * d, y: ky + kvRows))
                        let (kc, vc) = fullOffset[j]!
                        jobs.append(KVJob(k: UInt32(ky), v: UInt32(ky + kvRows), kc: UInt32(Self.kv8 ? kc : kc / 2), vc: UInt32(Self.kv8 ? vc : vc / 2)))
                    }
                }
                (kOff, vOff) = fullOffset[i]!
            case .sparse:
                (kOff, vOff) = fullOffset[c.blockFull(i)!]!
            }
            var oend = 0
            let oproj = [try seg(p + "attn.c_proj", end: &oend, x: 0, y: 0)]

            var dense: ([Seg], [Seg])? = nil
            var moe: MoEWeights? = nil
            switch hasMLP ? c.mlp[i] : .none {
            case .dense:
                var e1 = 0, e2 = 0
                dense = ([try seg(p + "mlp.c_fc", end: &e1, x: 0, y: 0)], [try seg(p + "mlp.c_proj", end: &e2, x: 0, y: 0)])
            case .moe:
                let e = c.experts, f = c.expertDim, s = c.sharedDim
                func off(_ n: String) throws -> UInt64 { UInt64(try t(p + "mlp." + n).offset) }
                // the down projections: this layer's slot in nm, or as published in W
                var pw = UInt64(moeSlot[i]! * perLayer), ps = pw + UInt64(e * d * f / 2), pb = ps + UInt64(e * (f / 64) * d * 2)
                var spw = pb + UInt64(e * (f / 64) * d * 2), sps = spw + UInt64(d * s / 2), spb = sps + UInt64((s / 64) * d * 2)
                if nm == nil {
                    (pw, ps, pb) = (try off("experts_proj.weight"), try off("experts_proj.scales"), try off("experts_proj.biases"))
                    (spw, sps, spb) = (try off("shared_proj.weight"), try off("shared_proj.scales"), try off("shared_proj.biases"))
                }
                moe = MoEWeights(
                    router: try off("router.weight"), fc_w: try off("experts_fc.weight"), fc_s: try off("experts_fc.scales"), fc_b: try off("experts_fc.biases"),
                    sh_w: try off("shared_fc.weight"), sh_s: try off("shared_fc.scales"), sh_b: try off("shared_fc.biases"),
                    bias: try off("expert_bias"), pw: pw, ps: ps, pb: pb, spw: spw, sps: sps, spb: spb)
            case .none:
                break
            }
            let sliding = kind == .sliding
            var layer = Layer(
                i: i, pass: P.pass, kind: kind, qkvPipe: qkvPipe, mlpPipe: mlpPipe, attnCol: Int32(q.attn[P]!), attnK: attnK,
                mlpCol: Int32(q.mlp[P] ?? 0), mlpK: mlpK, prep: blockPrep, qkv: qkvSegs, oproj: oproj, oFirst: blockStart,
                qGain: try t(p + "attn.q_norm.weight").offset, kGain: try t(p + "attn.k_norm.weight").offset,
                nGains: sliding ? 1 : 2, kvJobs: jobs, kOffset: kOff, vOffset: vOff, dense: dense, moe: moe)
            layer.premixed = premixed
            layer.loopEnd = !second && i == loopEnd
            (layer.sources, layer.append, layer.save, layer.bias) = (n, append, save, bias)
            layers.append(layer)
        }
        // each MoE pass's reduce: plain, or with the next pass's attention mixes (when that one is
        // premixed and not a block start, whose prep writes them)
        for k in layers.indices where layers[k].moe != nil {
            if k + 1 < layers.count && layers[k + 1].premixed && !c.blockStart(layers[k + 1].i) {
                let next = layers[k + 1]
                layers[k].reduce = (try ctx.pipeline("moe_reduce", source: moeSource, macros: ["RG": reduceGroups, "MIXK": next.attnK]), next.attnCol)
            } else {
                layers[k].reduce = (try ctx.pipeline("moe_reduce", source: moeSource, macros: ["RG": reduceGroups]), 0)
            }
        }
        // layer 0's block before the engram (one source), then the rest of it after (the engram appended)
        prep0 = try prep(n: c.sources(0), append: false, cols: q.cols[Pass(i: 0, pass: 0)]!)
        prep1 = try prep(n: c.sources(1), append: false, cols: blockColumns(from: 1))
        engramMix = try mix(n: c.sources(0), k: 1, hasX: true, norm: false, append: false, col: q.engram)
        finalMix = try mix(n: c.finalSources, k: 1, hasX: true, norm: true, append: false, col: q.final, bias: c.loop != nil)
        var end = 0
        engramSegs = [try seg("engram.w_k", end: &end, x: 0, y: 0), try seg("engram.w_v", end: &end, x: 0, y: d)]
        end = 0
        lmHead = [try seg("lm_head", end: &end, x: 0, y: 0)]
        let w = try t("transformer.wte.weight"), s = try t("transformer.wte.scales"), b = try t("transformer.wte.biases")
        wte = (UInt64(w.offset), UInt64(s.offset), UInt64(b.offset))
        convWeight = try t("engram.conv_weight").offset
        if c.loop != nil {
            // loop_alpha and loop_src_bias as f32 (whatever the checkpoint stores them in)
            let alpha = try floats("transformer.loop_alpha"), bias = try floats("transformer.loop_src_bias")
            guard alpha.count == d, bias.count == 2 * nb else { throw EngineError.badFile("loop_alpha / loop_src_bias: \(alpha.count), \(bias.count)") }
            loopAlpha = ctx.buffer(Float.self, count: d)
            memcpy(loopAlpha!.contents(), alpha, d * 4)
            var sb = [Float](repeating: 0, count: c.sourceSlots)
            for n in 0 ..< nb {
                sb[c.loopSlot + n] = bias[2 * n]
                sb[c.loopSlot + nb + n] = bias[2 * n + 1]
            }
            srcBias = ctx.buffer(Float.self, count: c.sourceSlots)
            memcpy(srcBias!.contents(), sb, sb.count * 4)
            loopX = ctx.buffer(Float.self, count: 2 * nb * d)
            pLoopStar = try ctx.pipeline("loop_star", source: kernel("mix"), macros: [   // (mix and prep compile alongside)
                "NB": nb, "SLOT": c.loopSlot, "N": 1, "K": 1, "HAS_X": 0, "NORM": 0, "APPEND": 0])
        }
    }

    /// A small tensor (bf16, f16 or f32) as floats.
    func floats(_ name: String) throws -> [Float] {
        let t = try t(name), n = t.shape.reduce(1, *), p = W.contents() + t.offset
        switch t.dtype {
        case "F32": return (0 ..< n).map { p.load(fromByteOffset: $0 * 4, as: Float.self) }
        case "BF16": return (0 ..< n).map { BF16.float(p.load(fromByteOffset: $0 * 2, as: UInt16.self)) }
        case "F16": return (0 ..< n).map { Float(p.load(fromByteOffset: $0 * 2, as: Float16.self)) }
        default: throw EngineError.badFile("\(name): \(t.dtype)")
        }
    }

    private func buildQueries() throws {
        let d = config.hidden
        queries = ctx.buffer(Float.self, count: queryNames.count * d)
        let out = queries.contents().assumingMemoryBound(to: Float.self)
        for (q, name) in queryNames.enumerated() {
            let src = (W.contents() + (try t(name)).offset).assumingMemoryBound(to: UInt16.self)
            for i in 0 ..< d { out[q * d + i] = BF16.float(src[i]) }
        }
    }

    private func buildNeuronMajor(source: String) throws {
        guard let nm else { return }
        let c = config, d = c.hidden
        let pT = try ctx.pipeline("nibble_transpose", source: source), p16 = try ctx.pipeline("transpose16", source: source)
        for i in c.moeLayers {
            let cb = ctx.queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
            let m = layers.first { $0.i == i && $0.pass == 0 }!.moe!
            let p = "transformer.h.\(i).mlp."
            func words(_ name: String, to: UInt64, e: Int, r: Int, c: Int) throws {
                enc.setComputePipelineState(pT)
                enc.setBuffer(W, offset: try t(name).offset, index: 0)
                enc.setBuffer(nm, offset: Int(to), index: 1)
                var rc = SIMD2<UInt32>(UInt32(r), UInt32(c))
                enc.setBytes(&rc, length: 8, index: 2)
                enc.dispatchThreads(MTLSize(width: r / 8, height: c, depth: e), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
            }
            func groups(_ name: String, to: UInt64, e: Int, r: Int, g: Int) throws {
                enc.setComputePipelineState(p16)
                enc.setBuffer(W, offset: try t(name).offset, index: 0)
                enc.setBuffer(nm, offset: Int(to), index: 1)
                var rg = SIMD2<UInt32>(UInt32(r), UInt32(g))
                enc.setBytes(&rg, length: 8, index: 2)
                enc.dispatchThreads(MTLSize(width: r, height: g, depth: e), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            try words(p + "experts_proj.weight", to: m.pw, e: c.experts, r: d, c: c.expertDim)
            try groups(p + "experts_proj.scales", to: m.ps, e: c.experts, r: d, g: c.expertDim / 64)
            try groups(p + "experts_proj.biases", to: m.pb, e: c.experts, r: d, g: c.expertDim / 64)
            try words(p + "shared_proj.weight", to: m.spw, e: 1, r: d, c: c.sharedDim)
            try groups(p + "shared_proj.scales", to: m.sps, e: 1, r: d, g: c.sharedDim / 64)
            try groups(p + "shared_proj.biases", to: m.spb, e: 1, r: d, g: c.sharedDim / 64)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
        }
    }

    // ------------------------------------------------------------------ profiling

    /// GPU µs per layer of the fused MoE alone (with `macros` for moe.metal), over the MoE
    /// layers on the current buffers (run a few steps first). Best of `reps`.
    /// GPU µs per call of the o projection GEMV chained over the layers (weights from DRAM), and of
    /// layer 0's alone (cached after the first call); `macros` for gemv.metal.
    public func timeGEMV(macros: [String: Int], reps: Int = 5) throws -> (dram: Double, cached: Double) {
        let p = try ctx.pipeline("gemv", source: Self.kernelSource("gemv"), macros: macros.merging(["EPI": 0]) { a, _ in a })
        let rowsPerTG = 8 * (macros["NSG"] ?? 8) * (macros["ROWS"] ?? 4) / 8
        func run(_ pick: (Int) -> Layer) -> Double {
            var best = Double.infinity
            for _ in 0 ..< reps {
                let cb = ctx.queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
                for i in 0 ..< 64 {
                    let segs = pick(i).oproj
                    enc.setComputePipelineState(p)
                    enc.setBuffer(W, offset: 0, index: 0)
                    enc.setBuffer(o, offset: 0, index: 1)
                    enc.setBuffer(qkv, offset: 0, index: 2)
                    segs.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 3) }
                    var n = Int32(1)
                    enc.setBytes(&n, length: 4, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: config.hidden / rowsPerTG, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32 * (macros["NSG"] ?? 8), height: 1, depth: 1))
                    enc.memoryBarrier(scope: .buffers)
                }
                enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                best = min(best, (cb.gpuEndTime - cb.gpuStartTime) / 64 * 1e6)
            }
            return best
        }
        return (run { self.layers[$0 % self.layers.count] }, run { _ in self.layers[0] })
    }

    // ------------------------------------------------------------------ encoding

    /// The decode step's encoders: serial (each dispatch after the one before, no barriers) or
    /// concurrent with a barrier between dependent dispatches (EMBLA_SERIAL=0).
    static let serial = ProcessInfo.processInfo.environment["EMBLA_SERIAL"] == "1"
    /// While set, every dependent group of the step's dispatches is an encoder of its own, timed.
    var profiler: Profiler?

    /// Profiling: GPU µs each part of a decode step takes in the real step (every dependent group of
    /// dispatches its own timestamped encoder, so the step itself runs slower), averaged over `n`
    /// steps at the current position, and the time between encoders.
    public func profileSteps(_ n: Int) throws -> (parts: [(String, Double)], gaps: Double, total: Double) {
        let p = try Profiler(device: ctx.device)
        profiler = p
        defer { profiler = nil }
        let (c0, g0) = ctx.device.sampleTimestamps()
        let pos = position
        var last: MTLCommandBuffer?
        for _ in 0 ..< n {
            // one step at a time: with several sampled command buffers in flight only the first
            // got its timestamps
            engramReady.signaledValue = max(engramReady.signaledValue, engramBase + UInt64(pos + 1))
            let c = encodeStep(pos: pos)
            c.0.commit(); c.1.commit()
            c.1.waitUntilCompleted()
            last = c.1
        }
        last?.waitUntilCompleted()
        let (c1, g1) = ctx.device.sampleTimestamps()
        let ratio = g1 > g0 ? Double(c1 - c0) / Double(g1 - g0) : 1
        return p.report(steps: n, ticksToNs: ratio)
    }

    private func barrier(_ enc: StepEncoder) { enc.barrier() }

    /// With `mix`, the GEMV (that pipeline) computes its input mixes from column `col` itself, into X.
    private func gemv(_ enc: StepEncoder, _ segs: [Seg], epi: Int, x: MTLBuffer, y: MTLBuffer, part: String,
                      mix: MTLComputePipelineState? = nil, col: Int32 = 0, plain: MTLComputePipelineState? = nil) {
        if skip.contains(part) { return }
        enc.setComputePipelineState(mix ?? plain ?? gemvPipes[epi])
        enc.setBuffer(W, offset: 0, index: 0)
        enc.setBuffer(x, offset: 0, index: 1)
        enc.setBuffer(y, offset: 0, index: 2)
        if mix != nil {
            enc.setBuffer(queries, offset: 0, index: 7)
            enc.setBuffer(m0, offset: 0, index: 8)
            enc.setBuffer(stats, offset: 0, index: 9)
            enc.setBuffer(self.x, offset: 0, index: 10)
            var c = col
            enc.setBytes(&c, length: 4, index: 11)
        }
        segs.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 3) }
        var n = Int32(segs.count)
        enc.setBytes(&n, length: 4, index: 4)
        let rows = Int(segs.last!.end), perTG = 8 * (mix == nil ? Self.gemvRows : Self.mixRows)
        dispatch(enc, part, MTLSize(width: (rows + perTG - 1) / perTG, height: 1, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Dispatches, and again after a barrier if `part` is in `twice`.
    private func dispatch(_ enc: StepEncoder, _ part: String, _ groups: MTLSize, _ threads: MTLSize) {
        enc.label = part
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
        if twice.contains(part) {
            barrier(enc)
            enc.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
        }
    }

    var debugCount = 0

    private func encodeMix(_ enc: StepEncoder, _ m: Mix) {
        enc.setComputePipelineState(m.pipeline)
        enc.setBuffer(state, offset: 0, index: 0)
        enc.setBuffer(queries, offset: 0, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(hs, offset: 0, index: 3)
        var col = m.col
        enc.setBytes(&col, length: 4, index: 4)
        if m.bias { enc.setBuffer(srcBias!, offset: 0, index: 5) }
        dispatch(enc, "mix", MTLSize(width: 1, height: 1, depth: 1), MTLSize(width: 1024, height: 1, depth: 1))
        debugCopy(enc, m.k)
    }

    /// The loop's end: each looped block's second source b* = b + loop_alpha (b' - b) into its slot.
    private func encodeLoopStar(_ enc: StepEncoder) {
        enc.label = "loop"
        enc.setComputePipelineState(pLoopStar!)
        enc.setBuffer(state, offset: 0, index: 0)
        enc.setBuffer(loopX!, offset: 0, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(loopAlpha!, offset: 0, index: 3)
        var ts = Int32(1)
        enc.setBytes(&ts, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        barrier(enc)
    }

    private func encodePrep(_ enc: StepEncoder, _ p: Prep) {
        enc.setComputePipelineState(p.pipe)
        enc.setBuffer(state, offset: 0, index: 0)
        enc.setBuffer(queries, offset: 0, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(m0, offset: 0, index: 3)
        enc.setBuffer(stats, offset: 0, index: 4)
        var c = p.col
        enc.setBytes(&c, length: 4, index: 5)
        enc.setBuffer(hs, offset: 0, index: 6)
        if let sb = srcBias { enc.setBuffer(sb, offset: 0, index: 7) }
        if p.save >= 0 { enc.setBuffer(loopX!, offset: p.save * config.hidden * 4, index: 8) }
        dispatch(enc, "prep", MTLSize(width: p.count, height: 1, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
        barrier(enc)
    }

    /// With `debugMixes`: copies the k mixes just written to `hs` there.
    private func debugCopy(_ enc: StepEncoder, _ k: Int) {
        guard let dbg = debugMixes else { return }
        barrier(enc)
        enc.setComputePipelineState(pCopy)
        enc.setBuffer(hs, offset: 0, index: 0)
        enc.setBuffer(dbg, offset: debugCount * config.hidden * 2, index: 1)
        enc.dispatchThreads(MTLSize(width: k * config.hidden, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        debugCount += k
    }

    /// Chunking of `keys` keys for the split attention kernels.
    private func chunks(_ keys: Int) -> (ch: Int, c: Int) {
        let ch = keys <= 2048 ? 64 : keys <= 8192 ? 128 : keys <= 16384 ? 256 : 512
        return (ch, (keys + ch - 1) / ch)
    }

    /// Threadgroups a kv head in the full layers' attention (EMBLA_CHUNKS=TG=..): 32 on the M5 Pro,
    /// 8 on the iPhone 18 Pro's 6 cores (full attention 126 -> 93 µs a token at 1.1k keys).
    lazy var fullTGs = Self.envMacros("EMBLA_CHUNKS")["TG"] ?? (Self.isPhone(ctx.device) ? 8 : 32)

    /// Router rows a threadgroup (EMBLA_ROUTER=RSG=..; 96 / RSG threadgroups).
    lazy var routerRows = Self.envMacros("EMBLA_ROUTER")["RSG"] ?? 8

    /// The attention inputs' mixes computed once a layer (in the MoE reduce, or prep at a block
    /// start) rather than in each q/k/v threadgroup: decode 6.24 -> 6.05 ms a token on the iPhone
    /// 18 Pro, 3.16 -> 3.08 on the M5 Pro (1k keys; the same at 16k). EMBLA_PREMIX=0 turns it off.
    lazy var premix = ProcessInfo.processInfo.environment["EMBLA_PREMIX"] != "0"
    /// Groups of MoE slices a column's sum is split over in the reduce (EMBLA_REDUCE=RG=..): 2 on
    /// iPhones.
    lazy var reduceGroups = Self.envMacros("EMBLA_REDUCE")["RG"] ?? (Self.isPhone(ctx.device) ? 2 : 1)

    /// An iPhone's GPU (an A-series chip), which gets its own launch settings.
    static func isPhone(_ device: MTLDevice) -> Bool { device.name.hasPrefix("Apple A") }

    /// Keys a chunk in the sparse layers' attention (EMBLA_CHUNKS=SP=..): 64 on the M5 Pro, 128 on
    /// the iPhone 18 Pro (sparse attention 265 -> 192 µs a token at 1.1k keys, the same output).
    lazy var sparseCH = Self.envMacros("EMBLA_CHUNKS")["SP"] ?? (Self.isPhone(ctx.device) ? 128 : 64)
    /// Up to this many keys (and no selection) the sparse layers attend a threadgroup per query head.
    static let shortKeys = envMacros("EMBLA_CHUNKS")["SHORT"] ?? 512

    /// attn_sparse8's chunking: sparseCH keys (at most 256).
    func sparseChunks(_ keys: Int) -> (ch: Int, c: Int) {
        (sparseCH, (keys + sparseCH - 1) / sparseCH)
    }

    /// attn_full8's chunking: about fullTGs threadgroups a kv head, at least 64 keys each.
    private func chunks8(_ keys: Int) -> (ch: Int, c: Int) {
        let ch = max(64, (keys / fullTGs + 31) / 32 * 32)
        return (ch, (keys + ch - 1) / ch)
    }

    /// With `kvOnly`, only the layer's q/k/v GEMV and its k/v append (a prompt token's last layer).
    private func encodeAttention(_ enc: StepEncoder, _ L: Layer, pos: Int, kvOnly: Bool = false) {
        if L.loopEnd { encodeLoopStar(enc) }
        if let p = L.prep { encodePrep(enc, p) }
        if L.premixed {
            gemv(enc, L.qkv, epi: 0, x: hs, y: qkv, part: "qkv", plain: L.qkvPipe)
        } else {
            gemv(enc, L.qkv, epi: 0, x: hs, y: qkv, part: "qkv", mix: L.qkvPipe, col: L.attnCol)
        }
        debugCopy(enc, L.attnK)
        barrier(enc)
        if kvOnly {
            if !L.kvJobs.isEmpty {
                enc.label = "kv"
                enc.label = "kv"
            enc.setComputePipelineState(pKV)
                enc.setBuffer(qkv, offset: 0, index: 0)
                enc.setBuffer(cache, offset: 0, index: 1)
                L.kvJobs.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 2) }
                var pm = SIMD2<Int32>(Int32(pos), Int32(maxContext))
                enc.setBytes(&pm, length: 8, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: 2 * L.kvJobs.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                barrier(enc)
            }
            return
        }
        var p = Int32(pos)
        let skipKind = skip.contains("attn") || skip.contains(L.kind == .sliding ? "sliding" : L.kind == .full ? "full" : "sparse")
        switch skipKind ? nil : L.kind {
        case nil: break
        case .sliding:
            enc.setComputePipelineState(pSliding)
            enc.setBuffer(qkv, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.qGain, index: 1)
            enc.setBuffer(W, offset: L.kGain, index: 2)
            enc.setBuffer(cache, offset: L.kOffset, index: 3)
            enc.setBuffer(cache, offset: L.vOffset, index: 4)
            enc.setBuffer(o, offset: 0, index: 5)
            enc.setBytes(&p, length: 4, index: 6)
            dispatch(enc, "attn", MTLSize(width: config.slidingHeads, height: 1, depth: 1), MTLSize(width: 32 * Self.slidingSG, height: 1, depth: 1))
        case .full, .sparse:
            if !L.kvJobs.isEmpty {
                enc.label = "kv"
                enc.label = "kv"
            enc.setComputePipelineState(pKV)
                enc.setBuffer(qkv, offset: 0, index: 0)
                enc.setBuffer(cache, offset: 0, index: 1)
                L.kvJobs.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 2) }
                var pm = SIMD2<Int32>(Int32(pos), Int32(maxContext))
                enc.setBytes(&pm, length: 8, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: 2 * L.kvJobs.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                barrier(enc)
            }
            // past topk + recent keys, the full layers before sparse ones score every key and select,
            // and the sparse layers attend the selected rows only
            let keys = pos + 1, selecting = keys > config.sparseTopK + config.sparseRecent
            let scoring = selecting && L.kind == .full && selects.contains(L.i)
            let rows = selecting && L.kind == .sparse ? config.sparseTopK + config.sparseRecent : keys
            let short = Self.kv8 && L.kind == .sparse && !selecting && rows <= Self.shortKeys
            let (ch, c) = !Self.kv8 ? chunks(rows) : L.kind == .full ? chunks8(rows) : sparseChunks(rows)
            var ap = AttnParams(S: Int32(rows), CH: Int32(ch), C: Int32(c), maxS: Int32(maxContext), pos: Int32(pos), ng: L.nGains)
            enc.setComputePipelineState(L.kind == .full ? (scoring ? pFullScores : pFull) : short ? pSparseShort : (selecting ? pSparseSel : pSparse))
            enc.setBuffer(qkv, offset: 0, index: 0)
            enc.setBuffer(W, offset: L.qGain, index: 1)
            enc.setBuffer(W, offset: L.kGain, index: 2)
            enc.setBuffer(cache, offset: L.kOffset, index: 3)
            enc.setBuffer(cache, offset: L.vOffset, index: 4)
            enc.setBuffer(apart, offset: 0, index: 5)
            enc.setBuffer(L.kind == .full ? scores : sel, offset: 0, index: 6)
            enc.setBuffer(counter, offset: 0, index: 7)
            enc.setBuffer(o, offset: 0, index: 8)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.size, index: 9)
            if short {   // a threadgroup per query head (attn_sparse_short)
                dispatch(enc, "sparse", MTLSize(width: config.heads, height: 1, depth: 1), MTLSize(width: 512, height: 1, depth: 1))
            } else {
                let threads = Self.kv8 ? 128 : 256
                dispatch(enc, L.kind == .full ? "full" : "sparse", MTLSize(width: c, height: config.kvHeads, depth: 1), MTLSize(width: threads, height: 1, depth: 1))
            }
            if scoring {
                barrier(enc)
                enc.setComputePipelineState(pSelect)
                enc.setBuffer(scores, offset: 0, index: 0)
                enc.setBuffer(sel, offset: 0, index: 1)
                var sm = SIMD2<Int32>(Int32(keys), Int32(maxContext))
                enc.setBytes(&sm, length: 8, index: 2)
                dispatch(enc, "select", MTLSize(width: config.kvHeads, height: 1, depth: 1), MTLSize(width: 1024, height: 1, depth: 1))
            }
        }
        barrier(enc)
        gemv(enc, L.oproj, epi: L.oFirst ? 3 : 2, x: o, y: x, part: "oproj")
        barrier(enc)
    }

    private func setMoEBuffers(_ enc: StepEncoder, _ mw: inout MoEWeights, col: Int32) {
        enc.setBuffer(W, offset: 0, index: 0)
        enc.setBuffer(nm ?? W, offset: 0, index: 1)   // the down projections (MoEWeights.pw ..)
        enc.setBuffer(hs, offset: 0, index: 2)
        enc.setBuffer(route, offset: 0, index: 3)
        enc.setBuffer(part, offset: 0, index: 4)
        enc.setBytes(&mw, length: MemoryLayout<MoEWeights>.size, index: 5)
        enc.setBuffer(queries, offset: 0, index: 6)
        enc.setBuffer(m0, offset: 0, index: 7)
        enc.setBuffer(stats, offset: 0, index: 8)
        enc.setBuffer(x, offset: 0, index: 9)
        var c = col
        enc.setBytes(&c, length: 4, index: 10)
    }

    private func encodeMLP(_ enc: StepEncoder, _ L: Layer) {
        guard let mlpPipe = L.mlpPipe else { return }   // a layer (or pass) without an MLP
        if let (fc, proj) = L.dense {
            gemv(enc, fc, epi: 1, x: hs, y: hmlp, part: "dense", mix: mlpPipe, col: L.mlpCol)
            debugCopy(enc, 1)
            barrier(enc)
            gemv(enc, proj, epi: 2, x: hmlp, y: x, part: "dense")
            barrier(enc)
            return
        }
        var mw = L.moe!
        if !skip.contains("router") {
            enc.setComputePipelineState(mlpPipe)
            enc.setBuffer(W, offset: 0, index: 0)
            enc.setBytes(&mw, length: MemoryLayout<MoEWeights>.size, index: 1)
            enc.setBuffer(queries, offset: 0, index: 2)
            enc.setBuffer(m0, offset: 0, index: 3)
            enc.setBuffer(stats, offset: 0, index: 4)
            enc.setBuffer(x, offset: 0, index: 5)
            enc.setBuffer(hs, offset: 0, index: 6)
            enc.setBuffer(rlogits, offset: 0, index: 7)
            enc.setBuffer(counter, offset: 16, index: 8)
            enc.setBuffer(route, offset: 0, index: 9)
            var col = L.mlpCol
            enc.setBytes(&col, length: 4, index: 10)
            dispatch(enc, "router", MTLSize(width: config.experts / routerRows, height: 1, depth: 1), MTLSize(width: 32 * routerRows, height: 1, depth: 1))
            debugCopy(enc, L.mlpK)
            if Self.sharedBeside && !skip.contains("moe") {   // no barrier: beside the router
                enc.setComputePipelineState(pShared)
                setMoEBuffers(enc, &mw, col: L.mlpCol)
                dispatch(enc, "moe", MTLSize(width: config.sharedDim / 64, height: 1, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
            }
            barrier(enc)
        }
        if !skip.contains("moe") {
            enc.setComputePipelineState(pFused)
            setMoEBuffers(enc, &mw, col: L.mlpCol)
            let slices = Self.sharedBeside ? config.expertsPerToken * config.expertDim / 64 : moeSlices
            dispatch(enc, "moe", MTLSize(width: slices, height: 1, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
            barrier(enc)
        }
        if !skip.contains("reduce") {
            let r = L.reduce!
            enc.setComputePipelineState(r.pipe)
            enc.setBuffer(part, offset: 0, index: 0)
            enc.setBuffer(x, offset: 0, index: 1)
            enc.setBuffer(queries, offset: 0, index: 2)
            enc.setBuffer(m0, offset: 0, index: 3)
            enc.setBuffer(stats, offset: 0, index: 4)
            var c = r.col
            enc.setBytes(&c, length: 4, index: 5)
            enc.setBuffer(counter, offset: 32, index: 6)
            enc.setBuffer(dots, offset: 0, index: 7)
            enc.setBuffer(hs, offset: 0, index: 8)
            dispatch(enc, "reduce", MTLSize(width: reduceTGs, height: 1, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
            barrier(enc)
        }
    }

    private func encodeEngram(_ enc: StepEncoder, pos: Int) {
        if skip.contains("engram") { return }
        encodeMix(enc, engramMix)
        gemv(enc, engramSegs.map { var s = $0; s.x += UInt32(pos % Self.engramRing * config.hidden); return s }, epi: 0, x: e, y: ekv, part: "engram")
        barrier(enc)
        enc.label = "engram"
        enc.setComputePipelineState(pGate)
        enc.setBuffer(ekv, offset: 0, index: 0)
        enc.setBuffer(hs, offset: 0, index: 1)
        enc.setBuffer(W, offset: convWeight, index: 2)
        enc.setBuffer(hist, offset: 0, index: 3)
        enc.setBuffer(state, offset: 0, index: 4)
        var p = Int32(pos)
        enc.setBytes(&p, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
        barrier(enc)
        encodePrep(enc, prep1)
    }

    /// Encodes the step of position `pos` as two command buffers: the embedding and layer 0, which
    /// need only the token (in `tokens`, written by the CPU for the prompt and by the previous step's
    /// argmax after it), then the rest, which waits for the CPU to signal the engram rows.
    ///
    /// With `prompt` (a prompt token whose logits nobody reads) the step stops at the q/k/v of layer
    /// `config.prefillLayers` (16 in Embla 1):
    /// every key and value the decode half will read projects a mix of layers 0 to 16 (layers 20,
    /// 24 and 28 take theirs from layers 16 and 7), so layers 16 to 31 run only for the last token.
    func encodeStep(pos: Int, prompt: Bool = false) -> (MTLCommandBuffer, MTLCommandBuffer) {
        encPos = pos
        debugCount = 0
        let first = chainedCommandBuffer()
        var enc = StepEncoder(first, serial: Self.serial, profiler: profiler)
        enc.label = "embed"
        enc.setComputePipelineState(pEmbed)
        enc.setBuffer(W, offset: 0, index: 0)
        var off = SIMD3<UInt64>(wte.0, wte.1, wte.2)
        enc.setBytes(&off, length: 32, index: 1)
        enc.setBuffer(tokens, offset: 0, index: 2)
        enc.setBuffer(state, offset: 0, index: 3)
        var p = Int32(pos)
        enc.setBytes(&p, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        barrier(enc)
        encodePrep(enc, prep0)
        encodeAttention(enc, layers[0], pos: pos)
        encodeMLP(enc, layers[0])

        enc.endEncoding()
        endChained(first)
        let rest = chainedCommandBuffer()
        rest.encodeWaitForEvent(engramReady, value: engramBase + UInt64(pos + 1))
        enc = StepEncoder(rest, serial: Self.serial, profiler: profiler)
        encodeEngram(enc, pos: pos)
        for L in layers.dropFirst() {
            if prompt && L.i == config.prefillLayers && L.pass == 0 {
                encodeAttention(enc, L, pos: pos, kvOnly: true)
                enc.endEncoding()
                endChained(rest)
                return (first, rest)
            }
            encodeAttention(enc, L, pos: pos)
            encodeMLP(enc, L)
        }
        encodeMix(enc, finalMix)
        barrier(enc)
        gemv(enc, lmHead, epi: 4, x: hs, y: logits, part: "lmhead")
        barrier(enc)
        enc.label = "argmax"
        enc.setComputePipelineState(sampling.isGreedy ? pArgmax : pSample)
        enc.setBuffer(logits, offset: 0, index: 0)
        enc.setBuffer(tokens, offset: 0, index: 1)
        var v = Int32(config.vocab)
        enc.setBytes(&v, length: 4, index: 2)
        enc.setBuffer(greedy, offset: 4, index: 3)
        var pp = SIMD2<Int32>(Int32(pos), Int32(promptEnd))
        enc.setBytes(&pp, length: 8, index: 4)
        if !sampling.isGreedy {
            var sp = (1 / sampling.temperature, sampling.topP, sampling.seed)
            enc.setBytes(&sp, length: 12, index: 5)
            enc.setBuffer(sampleScratch, offset: 0, index: 6)
        }
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
        enc.endEncoding()
        endChained(rest)
        return (first, rest)
    }

    private func token(at p: Int) -> Int { Int(tokens.contents().assumingMemoryBound(to: UInt32.self)[p]) }

    /// The sequence's tokens as the CPU knows them (the prompt's, then each step's from the word it
    /// polls): what the engram rows are read for. The GPU's copy in `tokens`, read before its step
    /// completes, could still hold an old value, and the rows were then another token's.
    var known: [Int] = []
    private func knownToken(_ q: Int) -> UInt64 { q < 0 ? UInt64(config.vocab) : UInt64(known[q]) }

    /// CPU seconds spent reading engram rows, and waiting for steps, in `generate` (profiling).
    public private(set) var engramSeconds = 0.0, waitSeconds = 0.0
    /// Seconds from the start of `generate` to the first new token (the prompt).
    public private(set) var prefillSeconds = 0.0
    /// Prefill in batches (the prompt's matrices as GEMMs); EMBLA_BATCH=0 runs the prompt as decode steps.
    public var batchedPrefill = ProcessInfo.processInfo.environment["EMBLA_BATCH"] != "0"
    lazy var prefiller: Prefill = { prefillerMade = true; return try! Prefill(self) }()
    var prefillerMade = false
    /// The batched prefill's buffers, if it was made.
    var prefillerBytes: Int { prefillerMade ? prefiller.bytes : 0 }
    /// Profiling only: prefill dispatch categories to encode twice (see Prefill.twice).
    public var prefillTwice: Set<String> { get { prefiller.twice } set { prefiller.twice = newValue } }
    /// The last batched prefill: GPU seconds, and CPU seconds reading engram rows.
    public private(set) var prefillGPU = 0.0, prefillRead = 0.0

    /// Signaled by the CPU once a prefill chunk's engram rows are in the prefill's `e` (a running count).
    lazy var prefillRows: MTLSharedEvent = ctx.device.makeSharedEvent()!
    var prefillRowsValue: UInt64 = 0

    /// Batched prefill of positions start ..< n (their tokens in `tokens`; the caches of the
    /// positions before `start` already filled): chunks of up to
    /// `Prefill.chunk` tokens, each submitted before its engram rows are read. A chunk's command
    /// buffer waits for them only after layer 0 (an event the CPU signals), so the reads overlap
    /// the embedding and layer 0, and no chunk has to be short for them: a short chunk costs the
    /// routed experts nearly as much as a full one (a tile for almost every expert).
    /// Returns the chunks' command buffers, committed and not waited for: the GPU runs the
    /// prompt's last step after them (one queue), so the caller encodes it meanwhile. It sets
    /// `prefillGPU` with `finishPrefill` once they are done.
    /// Profiling: EMBLA_TRACE=1 prints when the prompt's parts happen, ms from the prompt's start.
    let trace = ProcessInfo.processInfo.environment["EMBLA_TRACE"] == "1"
    var traceStart: Double?
    func mark(_ what: String) {
        if trace, let t0 = traceStart { print(String(format: "trace: %@ %.2f ms", what, (CACurrentMediaTime() - t0) * 1e3)) }
    }

    func prefill(from start: Int = 0, upTo n: Int) -> [MTLCommandBuffer] {
        let pf = prefiller, T = Prefill.chunk
        prefillGPU = 0
        prefillRead = 0
        pf.committed = []
        nonisolated(unsafe) let e = pf.e.contents().assumingMemoryBound(to: UInt16.self)
        // the engram rows of positions p0 ..< p1 into half k of e
        func read(_ p0: Int, _ k: Int, _ p1: Int) {
            let r0 = Date()
            DispatchQueue.concurrentPerform(iterations: p1 - p0) { j in
                let q = p0 + j
                self.table.read(rows: self.table.rows([self.knownToken(q - 2), self.knownToken(q - 1), self.knownToken(q)]), into: e + (k * T + j) * config.hidden)
            }
            prefillRead += Date().timeIntervalSince(r0)
        }
        let starts = Array(stride(from: start, to: n, by: T)) + [n]
        var submitted: [MTLCommandBuffer] = []
        for c in 0 ..< starts.count - 1 {
            // half c % 2 of e was chunk c - 2's
            if c >= 2 { submitted[c - 2].waitUntilCompleted() }
            prefillRowsValue += 1
            mark("chunk \(c) encode")
            let cb = pf.encode(p0: starts[c], tokens: starts[c + 1] - starts[c], half: c % 2, wait: (prefillRows, prefillRowsValue))
            cb.commit()
            mark("chunk \(c) committed")
            submitted.append(cb)
            read(starts[c], c % 2, starts[c + 1])
            prefillRows.signaledValue = prefillRowsValue
            mark("chunk \(c) rows signaled")
        }
        return submitted
    }

    /// Waits for the prefill's command buffers; `prefillGPU` is their GPU time (the GPU's wait for
    /// the engram rows included).
    func finishPrefill(_ cbs: [MTLCommandBuffer]) {
        for cb in cbs { cb.waitUntilCompleted() }
        let all = (prefiller.committed + cbs).sorted { $0.gpuStartTime < $1.gpuStartTime }
        for cb in all {
            if let err = cb.error { fatalError("prefill failed: \(err)") }
        }
        if trace, let t0 = traceStart {
            for (i, cb) in all.enumerated() {
                print(String(format: "trace: prefill cb %d GPU %.2f .. %.2f ms (%.1f ms)", i, (cb.gpuStartTime - t0) * 1e3, (cb.gpuEndTime - t0) * 1e3, (cb.gpuEndTime - cb.gpuStartTime) * 1e3))
            }
        }
        if let a = all.first, let b = all.last { prefillGPU = b.gpuEndTime - a.gpuStartTime }
    }

    /// Run every prompt token through the whole model (EMBLA_FULL_PROMPT=1; for comparison).
    public var fullPrompt = ProcessInfo.processInfo.environment["EMBLA_FULL_PROMPT"] == "1"
    /// Medians from the last `generate`, µs: first command buffer, gap to the second, second, gap to the next step.
    public private(set) var gaps = (0.0, 0.0, 0.0, 0.0)
    /// Medians from the last `generate`, µs: step end to the CPU waking, the CPU's engram read and
    /// signal, the signal to the GPU starting the second buffer.
    public private(set) var latency = (0.0, 0.0, 0.0)

    /// Reads position p's engram rows into e[p % engramRing] and signals them.
    func readEngram(_ p: Int) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        defer { engramSeconds += Double(DispatchTime.now().uptimeNanoseconds - t0) * 1e-9 }
        table.read(rows: table.rows([knownToken(p - 2), knownToken(p - 1), knownToken(p)]), into: e.contents().assumingMemoryBound(to: UInt16.self) + p % Self.engramRing * config.hidden)
        engramReady.signaledValue = engramBase + UInt64(p + 1)
    }

    /// Waits for step p's token: polls the word its argmax writes for the CPU, or waits for the
    /// command buffer.
    /// Returns the step's token: from the polled word, which carries it ((pos + 1) << 16 | token),
    /// or from `tokens` once the step has completed. A step whose command buffer failed stops
    /// here, as a failed prefill does: its token would be whatever `tokens` held (0), not an answer.
    func awaitStep(_ p: Int, _ cb: MTLCommandBuffer) -> Int {
        if poll {
            let done = UnsafeMutableRawPointer(greedy.contents()).assumingMemoryBound(to: UInt32.self)
            let want = UInt32((p + 1) & 0xFFFF)
            while cb.status != .completed && cb.status != .error {
                let v = loadAcquire(done)
                if v >> 16 == want { return Int(v & 0xFFFF) }
            }
        }
        cb.waitUntilCompleted()
        if let err = cb.error { fatalError("step \(p) failed: \(err)") }
        return token(at: p + 1)
    }

    /// Checks the last step's key selection (layer 28's) against a CPU sort: per kv head, distinct
    /// rows, the top-k older keys by score, then the recent ones. Returns a failure, or nil.
    public func verifySelection() -> String? {
        let keys = position, k = config.sparseTopK, r = config.sparseRecent
        guard keys > k + r else { return "context too short to select" }
        let sc = scores.contents().assumingMemoryBound(to: Float.self)
        let ix = sel.contents().assumingMemoryBound(to: UInt32.self)
        for h in 0 ..< config.kvHeads {
            let n = keys - r
            let row = (0 ..< k + r).map { Int(ix[h * (k + r) + $0]) }
            if Set(row).count != k + r { return "head \(h): repeated rows" }
            if Array(row[k...]) != Array(n ..< keys) { return "head \(h): recent rows" }
            let s = (0 ..< n).map { sc[h * maxContext + $0] }
            let kth = s.sorted(by: >)[k - 1]
            if row[..<k].contains(where: { $0 >= n || s[$0] < kth }) { return "head \(h): a selected key below the top \(k)" }
            if s.filter({ $0 > kth }).count > k { return "head \(h): count" }
        }
        return nil
    }

    /// Profiling only: GPU ms per step for `n` steps at the current position submitted back to back
    /// (the GPU never idles between them), against waiting for each (the state is not advanced).
    public func timeBackToBack(_ n: Int) -> (backToBack: Double, oneAtATime: Double) {
        let pos = position
        var cbs: [(MTLCommandBuffer, MTLCommandBuffer)] = []
        for _ in 0 ..< n {
            let c = encodeStep(pos: pos)
            c.0.commit(); c.1.commit()
            cbs.append(c)
        }
        cbs.last!.1.waitUntilCompleted()
        let b2b = cbs.map { $0.1.gpuEndTime - $0.0.gpuStartTime }.sorted()[n / 2]
        var single: [Double] = []
        for _ in 0 ..< n {
            let c = encodeStep(pos: pos)
            c.0.commit(); c.1.commit()
            c.1.waitUntilCompleted()
            usleep(300)
            single.append(c.1.gpuEndTime - c.0.gpuStartTime)
        }
        return (b2b * 1e3, single.sorted()[n / 2] * 1e3)
    }

    /// Runs the step of `tokenID` at the current position, waiting for it; returns the greedy next
    /// token and the step's GPU time.
    @discardableResult
    public func step(_ tokenID: Int) -> (next: Int, gpuSeconds: Double) {
        precondition(position < maxContext, "context full")
        if position == 0 { engramBase = engramReady.signaledValue }
        tokens.contents().assumingMemoryBound(to: UInt32.self)[position] = UInt32(tokenID)
        if position == 0 { known = [] }
        known.append(tokenID)
        promptEnd = position + 2   // the argmax does not write the next token
        let (a, b) = encodeStep(pos: position)
        a.commit(); b.commit()
        readEngram(position)
        b.waitUntilCompleted()
        if let err = b.error { fatalError("step failed: \(err)") }
        let next = Int(greedy.contents().assumingMemoryBound(to: UInt32.self)[position + 1])
        position += 1
        return (next, b.gpuEndTime - a.gpuStartTime)
    }

    /// Greedy decoding of `count` new tokens after `prompt`, pipelined: the GPU runs one step while
    /// the CPU encodes the next and reads its engram rows. Returns the new tokens, the wall time per
    /// generated token and the median GPU time per step.
    /// Profiling only: do not wait for a step's token before reading the next step's engram rows
    /// (the rows are then wrong; the time shows what the CPU round trip costs).
    public var noWait = ProcessInfo.processInfo.environment["EMBLA_NOWAIT"] == "1"

    /// `sampling` picks the tokens; `onToken`, called with each new token as soon as the next
    /// step is under way, ends generation early by returning false (one step more has then run,
    /// and its token is dropped).
    ///
    /// Prefix cache: a prompt that starts like an earlier sequence (the next turn of a conversation,
    /// another conversation with the same instructions) takes the keys and values of that start from
    /// the cache and computes only the rest; `reusedTokens` says how much. The cache is the live
    /// sequence (`cachedTokens`: the last prompt and its new tokens), which resumes anywhere, and the
    /// store of earlier ones (`PrefixCache`), which resumes at its checkpoints, within
    /// `prefixCacheLimit`. Computed the same way, the result is the same bit for bit; a reused
    /// reply's positions were computed by decode steps where computing from scratch runs them
    /// through the batched prefill, which differs slightly (README). `prefixCaching = false`
    /// (EMBLA_PREFIX_CACHE=0) always starts over.
    public func generate(prompt: [Int], count: Int, sampling: Sampling = .greedy,
                         onToken: (Int) -> Bool = { _ in true }) -> (tokens: [Int], wallPerToken: Double, gpuPerStep: Double) {
        precondition(!prompt.isEmpty && count > 0, "need a prompt and a token to generate")
        // the live caches, or a stored sequence that goes further (restored into the caches)
        let live = prefixCaching && !noWait ? livePrefix(prompt) : 0
        var reuse = reusablePrefix(prompt, live: live)
        if prefixCaching, !noWait, let start = restoreFromStore(prompt, live: live, beyond: reuse) {
            reuse = start
        } else if reuse > 0 {
            resume(at: reuse, tokens: prompt)
        } else {
            reset()
            engramBase = engramReady.signaledValue
        }
        reusedTokens = reuse
        self.sampling = sampling
        engramSeconds = 0
        waitSeconds = 0
        precondition(prompt.count + count < maxContext, "context full")
        let t = tokens.contents().assumingMemoryBound(to: UInt32.self)
        for (i, id) in prompt.enumerated() { t[i] = UInt32(id) }
        known = prompt
        promptEnd = prompt.count
        let steps = prompt.count + count - 1, P = prompt.count
        var submitted: [(MTLCommandBuffer, MTLCommandBuffer)] = []
        var wakeTimes = [Double](repeating: 0, count: steps + 1), signalTimes = wakeTimes
        // the prompt: every step submitted as soon as its engram rows are read (the tokens are
        // known), up to engramRing ahead of the GPU; all but the last stop at config.prefillLayers
        let promptStart = Date()
        traceStart = CACurrentMediaTime()
        // positions before `reuse` are in the cache already
        var first = reuse
        var prefilling: [MTLCommandBuffer] = []
        if batchedPrefill && !fullPrompt && P - 1 > reuse {
            prefilling = prefill(from: reuse, upTo: P - 1)
            first = P - 1
        }
        for q in first ..< P {
            if q - first >= Self.engramRing { submitted[q - first - Self.engramRing].1.waitUntilCompleted() }
            let c = encodeStep(pos: q, prompt: q < P - 1 && !fullPrompt)
            c.0.commit(); c.1.commit()
            submitted.append(c)
            readEngram(q)
        }
        // then generation: step p + 1 is encoded while step p runs; its engram rows need step p's token
        var genStart = Date()
        var stoppedAt: Int?
        for p in P - 1 ..< steps {
            // The first new token's second half waits for engram rows the CPU can read only once
            // the prompt's last step is done, behind the whole batched prefill (tens of seconds at
            // 14k+ tokens on an M2). Committed that early, it sits on the GPU waiting that long and
            // macOS kills it (kIOGPUCommandBufferCallbackErrorTimeout), then ignores every later
            // command buffer: zero tokens, then a dead queue. So it is committed once the prompt's
            // token is known, still before the GPU gets to it (it runs the first half meanwhile).
            var held: MTLCommandBuffer?
            if p + 1 < steps {
                let c = encodeStep(pos: p + 1)
                c.0.commit()
                if p == P - 1 && !prefilling.isEmpty { held = c.1 } else { c.1.commit() }
                submitted.append(c)
            }
            let w0 = DispatchTime.now().uptimeNanoseconds
            if !noWait { known.append(awaitStep(p, submitted[p - first].1)) } else { known.append(0) }
            held?.commit()
            if p == P - 1 {
                mark("first token")
                if trace {
                    let s = submitted[p - first]
                    print(String(format: "trace: last prompt step GPU %.2f .. %.2f ms", (s.0.gpuStartTime - traceStart!) * 1e3, (s.1.gpuEndTime - traceStart!) * 1e3))
                }
                finishPrefill(prefilling)
                prefillSeconds = Date().timeIntervalSince(promptStart)
                genStart = Date()
            } else {
                waitSeconds += Double(DispatchTime.now().uptimeNanoseconds - w0) * 1e-9
            }
            wakeTimes[p] = CACurrentMediaTime()
            if p + 1 < steps { readEngram(p + 1) }
            signalTimes[p + 1] = CACurrentMediaTime()
            if !onToken(known[p + 1]), p + 1 < steps {
                stoppedAt = p
                break
            }
        }
        submitted.last!.1.waitUntilCompleted()
        // an early stop: the steps that made the tokens kept (the one after them ran for nothing)
        let made = stoppedAt.map { $0 - (P - 1) + 1 } ?? count
        if let stop = stoppedAt { submitted = Array(submitted.prefix(stop - first + 1)) }
        let count = made
        let wall = Date().timeIntervalSince(genStart) / Double(max(1, count - 1))
        position = P + count - 1
        let gpu = submitted.suffix(count).map { $0.1.gpuEndTime - $0.0.gpuStartTime }.sorted()[count / 2]
        func median(_ v: [Double]) -> Double { v.isEmpty ? 0 : v.sorted()[v.count / 2] * 1e6 }
        let tail = Array(submitted.suffix(count))
        let base = submitted.count - count
        latency = (median((base ..< submitted.count - 1).map { wakeTimes[$0] - submitted[$0].1.gpuEndTime }),
                   median((base ..< submitted.count - 1).map { signalTimes[$0 + 1] - wakeTimes[$0] }),
                   median((base + 1 ..< submitted.count).map { submitted[$0].1.gpuStartTime - signalTimes[$0] }))
        gaps = (median(tail.map { $0.0.gpuEndTime - $0.0.gpuStartTime }), median(tail.map { $0.1.gpuStartTime - $0.0.gpuEndTime }),
                median(tail.map { $0.1.gpuEndTime - $0.1.gpuStartTime }),
                median(zip(tail.dropFirst(), tail).map { $0.0.0.gpuStartTime - $0.1.1.gpuEndTime }))
        let new = Array(known[P ..< P + count])
        // The cache now holds positions 0 ..< position: the prompt and every new token but the last
        // (no step has run it). Profiling with noWait leaves the new tokens unknown: keep the prompt.
        known.removeLast(known.count - (noWait ? min(P, position) : position))
        if prefixCaching && !noWait { saveToStore(turnEnds: [P, position]) }
        return (new, wall, gpu)
    }
}

/// A load the compiler keeps in a polling loop, ordered before the loads after it.
@inline(never)
func loadAcquire(_ p: UnsafeMutablePointer<UInt32>) -> UInt32 {
    let v = UnsafeRawPointer(p).load(as: UInt32.self)
    atomicMemoryFence(ordering: .acquiring)
    return v
}

/// How a step picks its token: the argmax, or a draw from softmax(logits / temperature) cut to
/// its top-p nucleus (on the GPU, so decoding stays pipelined).
public struct Sampling: Sendable, Equatable {
    public var temperature: Float
    public var topP: Float
    public var seed: UInt32

    public static let greedy = Sampling(temperature: 0, topP: 1, seed: 0)

    public init(temperature: Float, topP: Float = 1, seed: UInt32 = .random(in: 0 ... .max)) {
        self.temperature = temperature
        self.topP = min(max(topP, 0), 1)
        self.seed = seed
    }

    public var isGreedy: Bool { temperature <= 0 || topP <= 0 }
}

extension Engine {
    /// Bytes the engine holds, by what for: the mapped weights (file-backed, paged in from the SSD
    /// as they are read), the MoE down projections' neuron-major copy, the caches (the loop's rings
    /// apart), the batched prefill's buffers (once a prompt has used it), the step's activations,
    /// and the prefix cache's stored sequences.
    public var memoryBreakdown: [(String, Int)] {
        let c = config, loopRings = (c.loop?.count ?? 0) * 2 * c.slidingKVHeads * Self.ring * c.headDim * 2
        var acts = [state, x, hs, qkv, o, hmlp, rlogits, route, part, apart, counter, scores, sel, e, ekv, hist,
                    tokens, greedy, m0, stats, logits, sampleScratch, dots].reduce(0) { $0 + $1.length }
        acts += (queries?.length ?? 0) + [loopX, loopAlpha, srcBias].reduce(0) { $0 + ($1?.length ?? 0) }
        return [("weights (mapped file)", W.length), ("MoE down projections (neuron-major)", nm?.length ?? 0),
                ("KV caches", cache.length - loopRings), ("loop's KV rings", loopRings),
                ("prefill buffers", prefillerBytes), ("step activations", acts), ("prefix cache store", prefixStore.bytes)]
    }
}

extension Engine {
    /// Debugging: the KV caches' first `positions` rows of each kv head, by region ("sliding L", "loop L",
    /// "full L"; k then v), as floats (bf16 caches only: EMBLA_KV8=0).
    public func dumpCaches(positions: Int) -> [(String, [Float])] {
        precondition(!Self.kv8, "dumpCaches reads bf16 caches (EMBLA_KV8=0)")
        let c = config, hd = c.headDim
        let out = ctx.device.makeBuffer(length: cache.length, options: .storageModeShared)!
        let cb = ctx.queue.makeCommandBuffer()!, b = cb.makeBlitCommandEncoder()!
        b.copy(from: cache, sourceOffset: 0, to: out, destinationOffset: 0, size: cache.length)
        b.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        let p = out.contents()
        func rows(_ off: Int, heads: Int, stride: Int) -> [Float] {
            var v: [Float] = []
            for h in 0 ..< heads { for r in 0 ..< positions { for d in 0 ..< hd {
                v.append(BF16.float(p.load(fromByteOffset: off + ((h * stride + r) * hd + d) * 2, as: UInt16.self)))
            } } }
            return v
        }
        var res: [(String, [Float])] = []
        let sl = (0 ..< c.layers).filter { c.attention[$0] == .sliding }.map { "sliding \($0)" } + (c.loop.map { $0.map { "loop \($0)" } } ?? [])
        for (name, (k, v)) in zip(sl, slidingRegions) {
            res.append((name + " k", rows(k, heads: c.slidingKVHeads, stride: Self.ring)))
            res.append((name + " v", rows(v, heads: c.slidingKVHeads, stride: Self.ring)))
        }
        for (i, (k, v)) in zip((0 ..< c.layers).filter { c.attention[$0] == .full }, fullRegions) {
            res.append(("full \(i) k", rows(k, heads: c.kvHeads, stride: maxContext)))
            res.append(("full \(i) v", rows(v, heads: c.kvHeads, stride: maxContext)))
        }
        return res
    }
}
