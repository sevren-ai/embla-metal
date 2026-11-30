import Foundation
import Metal

/// As `GemmParams` in gemm.metal.
struct GemmParams {
    var T: Int32, O: Int32, ldx: Int32, ldy: Int32, K: Int32, pad0: Int32 = 0, pad1: Int32 = 0, pad2: Int32 = 0
    var ew = SIMD3<UInt64>(0, 0, 0)
}

/// Batched prefill: the prefill half (layers [0, config.prefillLayers) and that layer's K/V; 16 in
/// Embla 1) for chunks of up to
/// `Prefill.chunk` prompt tokens at once. The matrices go through the 4-bit GEMM (each weight read
/// once a chunk, not once a token); the per-token pieces through prefill.metal. It fills the same
/// caches as the decode steps, so decoding continues from where it stops.
final class Prefill {
    /// Whether the GEMMs run on the neural accelerators (gemm_nax.metal, Metal 4 tensor ops); set
    /// at init: only where the GPU has them (`MetalContext.hasNeuralAccelerators`, the M5 on; EMBLA_NAX
    /// overrides) and the kernels compile.
    let nax: Bool
    /// Tokens a GEMM threadgroup takes, and so entries an expert tile holds.
    var bm: Int { nax ? Self.expertRows * Self.expertTiles : Engine.envMacros("EMBLA_GEMM")["BM"] ?? 32 }
    /// Token subtiles a routed expert's threadgroup takes, sharing each dequantized weight tile.
    static let expertTiles = Engine.envMacros("EMBLA_PREFILL")["EXPERT_TILES"] ?? 1
    /// Entries of a routed expert's tile (and tokens of its GEMM threadgroups) on the accelerators.
    static let expertRows = Engine.envMacros("EMBLA_PREFILL")["EXPERT_ROWS"] ?? 64
    var threads: Int { nax ? 128 : 256 }
    static let chunk = Engine.envMacros("EMBLA_PREFILL")["CHUNK"] ?? 2048
    /// Layers a command buffer takes in a chunk (EMBLA_PREFILL=LAYERS=n, 0 for the whole chunk in
    /// one). iOS restarts the GPU ("progress timeout") when a command buffer runs for seconds, as an
    /// A17 Pro's whole chunk does at 4k, so on iOS a layer a command buffer. No cost on a Mac either.
    #if os(iOS)
    static let layersPerBuffer = Engine.envMacros("EMBLA_PREFILL")["LAYERS"] ?? 1
    #else
    static let layersPerBuffer = Engine.envMacros("EMBLA_PREFILL")["LAYERS"] ?? 0
    #endif
    /// Query tokens a full attention dispatch takes on GPUs without neural accelerators (attn_full_b;
    /// EMBLA_PREFILL=ATTN_TOKENS=n), one after the other: their partial sums are 33 KB a token, 270
    /// MB for a whole chunk, wired memory that an 8 GB iPhone runs out of at long contexts (the app
    /// killed for vm-pageshortage at 64k on the A18 Pro).
    static let attnTokens = Engine.envMacros("EMBLA_PREFILL")["ATTN_TOKENS"] ?? 128
    /// That attention in command buffers of at most this many query-key pairs (EMBLA_PREFILL=
    /// ATTN_PAIRS=n, 0 for no limit): its time grows with the context, 3.6 s for a chunk at 32k on
    /// the A18 Pro, about 54 ns a pair. 4M pairs: ~0.2 s on the A18 Pro, ~0.7 s on the A17 Pro.
    #if os(iOS)
    static let attnPairs = Engine.envMacros("EMBLA_PREFILL")["ATTN_PAIRS"] ?? 1 << 22
    #else
    static let attnPairs = Engine.envMacros("EMBLA_PREFILL")["ATTN_PAIRS"] ?? 0
    #endif
    /// The command buffers `encode` committed itself (a chunk's earlier parts), since the prefill began.
    var committed: [MTLCommandBuffer] = []
    /// The sliding layers' attention on simdgroup matrices, a kv head and two tokens a threadgroup
    /// (attn_sliding8_b), not a query head and token a threadgroup: a 1024-token prompt 245 -> 225 ms
    /// on the iPhone 18 Pro, 109 -> 102 ms on the M5 Pro (16k: 1530 -> 1400 ms); against the reference
    /// logits as close as the old kernel (9 prompts). EMBLA_PREFILL=SLIDING8=0 for the old one.
    let sliding8: Bool
    /// KV8 verification attention: two tokens and four query heads per kv head share K/V (986 -> 604 µs
    /// on the iPhone 18 Pro). Only chunks of at most 8 tokens use it; SPARSE8=0 and bf16 KV keep the old one.
    static let sparse8 = (Engine.envMacros("EMBLA_PREFILL")["SPARSE8"] ?? 1) != 0 && Engine.kv8
    /// Token subtiles of 64 a dense GEMM threadgroup takes on the accelerators, sharing each
    /// dequantized W tile (the dequantization is then done once for 64 · denseTiles tokens).
    static let denseTiles = Engine.envMacros("EMBLA_PREFILL")["DENSE_TILES"] ?? 1

    unowned let engine: Engine
    let state, x, inp, qkv, o, hmlp, hex, hsh, yex, ysh, e, ekv, gated: MTLBuffer
    let logits, experts, gates, entryTok, slotEntry, tiles, ntiles, counter: MTLBuffer
    var part: MTLBuffer
    /// The neural accelerator attention (attn_nax.metal) for the full layer, its normed queries and
    /// thresholds (0).
    var pAttnNax: MTLComputePipelineState? = nil
    let qn, thresholds: MTLBuffer
    let pQPrep: MTLComputePipelineState

    struct GemmPipes { let plain: [MTLComputePipelineState], experts: [MTLComputePipelineState], gather: [MTLComputePipelineState] }
    /// W4A8 (EMBLA_W4A8=1, with the neural accelerators): every prefill GEMM's input quantized to
    /// int8 (q8_act), then gemm_w4a8. Faster, but no longer bf16-exact with the reference.
    var w4a8: (quant: MTLComputePipelineState, gemm: GemmPipes)? = nil
    var xq: MTLBuffer! = nil, sx: MTLBuffer! = nil, xz: MTLBuffer! = nil
    let gemm: GemmPipes
    /// Chunks of up to 8 tokens (verification): the GEMMs on 8x8 simdgroup matrices split over K (gemm8.metal):
    /// the 64-token tiles leave most of their work idle and too few threadgroups. EMBLA_PREFILL=GEMM8=0: off.
    let gemm8: GemmPipes, gemm8Seg: MTLComputePipelineState
    /// Chunks of up to `gvMax` tokens: the dense 2048-input matrices as the decode step's GEMV, each row's words
    /// loaded once and dotted with every token (gemvt), not on simdgroup matrices. EMBLA_PREFILL=GV=0: gemm8.
    let gemvt: [MTLComputePipelineState], gemvtSeg: MTLComputePipelineState
    static let gvMax = Engine.envMacros("EMBLA_PREFILL")["GV"] ?? 3
    static let gvr = Engine.envMacros("EMBLA_PREFILL")["GVR"] ?? 2
    /// Which multi-token GEMV: 0 gemvt (inputs from device memory), 1 gemvd (rows dequantized once into
    /// registers), 2 gemvs (inputs staged in threadgroup memory, 4 tokens at a time).
    static let gvKind = Engine.envMacros("EMBLA_PREFILL")["GVK"] ?? 0
    private var chunkT = 0
    /// Above gvMax tokens, the dense 2048-input matrices on gemm8r: RB blocks of 8 rows a simdgroup.
    let gemm8r: [MTLComputePipelineState], gemm8rSeg: MTLComputePipelineState
    static let rb = Engine.envMacros("EMBLA_PREFILL")["RB"] ?? 4
    /// FOLD=1: gemm8r multiplies the raw 4-bit codes and applies each row's scale and bias once a group (off: on
    /// the iPhone 18 Pro it spills, 19.6 -> 24.5 ms an 8-token chunk).
    static let fold = Engine.envMacros("EMBLA_PREFILL")["FOLD"] ?? 0
    static let gemm8On = (Engine.envMacros("EMBLA_PREFILL")["GEMM8"] ?? 1) != 0
    static let gemm8SG = Engine.envMacros("EMBLA_PREFILL")["GSG"] ?? 8
    /// The chunk being encoded has at most 8 tokens.
    private var small = false
    private var eOffset = 0
    /// Profiling only: categories of dispatches to encode twice ("gemm", "mix", "attn", "router",
    /// "moe", "engram", "embed").
    var twice: Set<String> = []
    /// Profiling only: categories of dispatches to leave out (the output is then wrong, the time is not).
    /// Profiling: while set, every dependent group of a chunk's dispatches is a timestamped encoder of its own.
    var profiler: Profiler?
    /// The part a GEMM dispatch is profiled as.
    private var gemmLabel = "gemm"
    /// Profiling: attention timed by the layer's kind ("attn-sliding", "attn-full", "attn-sparse").
    private var attnLabel = "attn"
    var skip: Set<String> = Set((ProcessInfo.processInfo.environment["EMBLA_PREFILL_SKIP"] ?? "").split(separator: ",").map(String.init))
    private func dispatch(_ enc: StepEncoder, _ part: String, _ g: MTLSize, _ t: MTLSize, threads: Bool = false) {
        if skip.contains(part) { return }
        enc.label = part == "attn" ? attnLabel : part
        for k in 0 ..< (twice.contains(part) ? 2 : 1) {
            if k == 1 { enc.barrier() }
            if threads { enc.dispatchThreads(g, threadsPerThreadgroup: t) } else { enc.dispatchThreadgroups(g, threadsPerThreadgroup: t) }
        }
    }
    let pEmbed, pGate, pConv, pKVSliding, pSliding, pKV, pFull, pRouter, pRoute, pGroup, pCombine: MTLComputePipelineState
    /// Per pass (engine.layers' order: every pass, as a verification chunk runs the whole model): the attention and MLP
    /// input mixes (one threadgroup a token; nil: no MLP).
    var attnMix: [MTLComputePipelineState] = [], mlpMix: [MTLComputePipelineState?] = []
    /// The passes the prefill half runs: engine.layers up to the K/V of layer config.prefillLayers.
    let passes: [Engine.Layer]
    /// The loop: each token's looped blocks' sums (f32, [2 blocks - 1][chunk][D], as Engine.loopX), and the b* kernel.
    var xsave: MTLBuffer? = nil
    /// Verification chunks (`encode(..., full: true)`): the sparse layers' attention over every key (no
    /// selection), the final mix, and each token's argmax over the LM head's logits.
    let pSparse, pArgmax: MTLComputePipelineState
    let pSparse8: MTLComputePipelineState?
    /// Verification chunks past the sparse layers' selection (KV8): each token's key scores at a selecting full
    /// layer ([verifyMax][2][maxS] f32) and its selected rows ([verifyMax][2][topk + recent] u32), as a decode
    /// step's (attn_full8 SCORES, select_keys) but for every token of the chunk.
    let pScoreB, pSelectB: MTLComputePipelineState?
    let selScores, selRows: MTLBuffer
    /// The sparse layers' attention past the selection, per token with the decode step's kernel (attn_sparse8:
    /// a kv head's 8 query heads share each selected row, the rows split over threadgroups): each token its own
    /// partial sums and arrival counters, so the chunk's tokens run side by side.
    let selPart, selCounter: MTLBuffer
    var selPartStride: Int { (engine.config.sparseTopK + engine.config.sparseRecent + 63) / 64 * 16 * 130 * 4 }
    /// Chunks of up to 8 tokens: the routed experts as the decode step's fused MoE over each expert's entries
    /// (moe_experts_b: up rows read once for all entries, down rows of the live neurons only), and their
    /// partials' sum (moe_combine8_b). EMBLA_PREFILL=FUSED8=0: the two expert GEMMs instead.
    let pExperts8, pShared8, pCombine8, pCombine8b: MTLComputePipelineState
    let expertPart, sharedPart: MTLBuffer
    /// Neurons a slice of the verification experts (EMBLA_EXPERTS8=ESL=..).
    var expertSlice = 64
    /// EMBLA_EXPERTS8=STATS=1: slices, live neurons and entries the verification experts saw (summed).
    public let expertStats: MTLBuffer
    static let fused8 = (Engine.envMacros("EMBLA_PREFILL")["FUSED8"] ?? 1) != 0
    /// The shared expert fused too (live down rows; its up rows dotted with every token), EMBLA_PREFILL=SHARED8=1:
    /// off by default, slower at 8 tokens (M5 Pro: 11.4 -> 13.2 ms a chunk) than its two GEMMs.
    static let shared8 = (Engine.envMacros("EMBLA_PREFILL")["SHARED8"] ?? 0) != 0
    /// Chunks of up to this many tokens fuse the shared expert too (EMBLA_PREFILL=SHARED8T=..): its sparse down
    /// projection over the chunk's live neurons instead of its two dense GEMMs, which a short verification chunk pays
    /// in full for one or two tokens.
    static let shared8T = Engine.envMacros("EMBLA_PREFILL")["SHARED8T"] ?? 0
    /// This chunk's choice of shared expert (fused, or its two GEMMs).
    private var fuseShared = false
    /// Per chunk length (index T, 0 ... 16): fuse the shared expert. Set by the engine's verification calibration (each
    /// length timed both ways on this device); before it, SHARED8T's cutoff.
    var fuseSharedAt = (0 ... 16).map { $0 <= Prefill.shared8T }
    /// Per chunk length: the dense 2048-input matrices as the decode step's GEMV dotted with each token (else gemm8r's
    /// simdgroup matrices). Set by the calibration too; before it, GV's cutoff.
    var gvAt = (0 ... 16).map { $0 <= Prefill.gvMax }
    var finalMix: MTLComputePipelineState! = nil
    /// Verification chunks: the LM head's logits [verifyMax][vocab] (f32) and each token's argmax.
    static let verifyMax = 16
    let lmLogits, verifyTokens: MTLBuffer
    let engramMix: MTLComputePipelineState
    /// Per MoE layer: byte offsets of the down projections in their published layout.
    var down: [Int: (routed: (UInt64, UInt64, UInt64), shared: (UInt64, UInt64, UInt64))] = [:]

    init(_ engine: Engine) throws {
        self.engine = engine
        let ctx = engine.ctx, T = Self.chunk, c = engine.config, d = c.hidden, hd = c.headDim, k = c.expertsPerToken
        sliding8 = (Engine.envMacros("EMBLA_PREFILL")["SLIDING8"] ?? 1) != 0
        func buf(_ bytes: Int) -> MTLBuffer { ctx.device.makeBuffer(length: bytes, options: .storageModePrivate)! }
        state = buf(T * c.sourceSlots * d * 2)
        x = buf(T * d * 4)
        inp = buf(T * c.mixSlots * d * 2)
        qkv = buf(T * Engine.qkvWidth * 2)
        o = buf(T * d * 2)
        hmlp = buf(T * d * 2)
        hex = buf(T * k * c.expertDim * 2)
        hsh = buf(T * c.sharedDim * 2)
        yex = buf(T * k * d * 2)
        ysh = buf(T * d * 2)
        e = ctx.device.makeBuffer(length: 2 * T * d * 2, options: .storageModeShared)!   // two chunks' rows
        ekv = buf(T * 2 * d * 2)
        gated = buf(T * d * 2)
        logits = buf(T * c.experts * 4)
        experts = buf(T * k * 4)
        gates = buf(T * k * 4)
        entryTok = buf(T * k * 4)
        slotEntry = buf(T * k * 4)
        tiles = buf((T * k / 32 + c.experts) * 16)
        ntiles = buf(16)
        part = buf(16)   // the per-key full attention's partial sums: allocated below if it is used
        counter = ctx.device.makeBuffer(length: T * 2 * 4, options: .storageModeShared)!
        qn = buf(c.heads * T * hd * 2)
        thresholds = ctx.device.makeBuffer(length: 16 * 4, options: .storageModeShared)!
        memset(thresholds.contents(), 0, 16 * 4)
        memset(counter.contents(), 0, counter.length)

        let mix = try engine.kernel("mix")
        func pipes(_ name: String, _ source: String, _ extra: [String: Int]) throws -> GemmPipes {
            GemmPipes(
                plain: try (0 ..< 5).map { try ctx.pipeline(name, source: source, macros: extra.merging(["EPI": $0]) { a, _ in a }) },
                experts: try (0 ..< 5).map { try ctx.pipeline(name, source: source, macros: extra.merging(["EPI": $0, "EXPERTS": 1]) { a, _ in a }) },
                gather: try (0 ..< 5).map { try ctx.pipeline(name, source: source, macros: extra.merging(["EPI": $0, "EXPERTS": 1, "GATHER": 1]) { a, _ in a }) })
        }
        var g: GemmPipes? = nil
        if ctx.hasNeuralAccelerators {
            let pad = Engine.envMacros("EMBLA_PREFILL")["PAD"].map { "#define NPAD \($0)\n" } ?? ""
            let src = "#define NT bfloat\n" + pad + (try Engine.naxSource("gemm_nax"))
            if let dense = try? pipes("gemm_nax", src, Self.denseTiles > 1 ? ["MT": Self.denseTiles] : [:]) {
                // the routed experts' tiles: expertRows tokens (fewer padding rows when an expert gets few)
                let small = try pipes("gemm_nax", src, ["NBM": Self.expertRows, "MT": Self.expertTiles])
                g = GemmPipes(plain: dense.plain, experts: small.experts, gather: small.gather)
            }
        }
        nax = g != nil
        let bm = nax ? Self.expertRows : Engine.envMacros("EMBLA_GEMM")["BM"] ?? 32
        if g == nil { g = try pipes("gemm", Engine.kernelSource("gemm"), ["BM": bm]) }
        gemm = g!
        gemm8 = try pipes("gemm8", Engine.kernelSource("gemm8"), ["GSG": Self.gemm8SG])
        gemm8Seg = try ctx.pipeline("gemm8_seg", source: Engine.kernelSource("gemm8"), macros: ["GSG": Self.gemm8SG])
        let gvName = ["gemvt", "gemvd", "gemvs"][Self.gvKind]
        gemm8r = try (0 ..< 5).map { try ctx.pipeline("gemm8r", source: Engine.kernelSource("gemm8"), macros: ["EPI": $0, "GSG": Self.gemm8SG, "RB": Self.rb, "FOLD": Self.fold]) }
        gemm8rSeg = try ctx.pipeline("gemm8r_seg", source: Engine.kernelSource("gemm8"), macros: ["GSG": Self.gemm8SG, "RB": Self.rb, "FOLD": Self.fold])
        gemvt = try (0 ..< 5).map { try ctx.pipeline(gvName, source: Engine.kernelSource("gemm8"), macros: ["EPI": $0, "GVR": Self.gvr]) }
        gemvtSeg = try ctx.pipeline(gvName + "_seg", source: Engine.kernelSource("gemm8"), macros: ["GVR": Self.gvr])
        if nax && ProcessInfo.processInfo.environment["EMBLA_W4A8"] == "1" {
            let src = try Engine.kernelSource("w4a8")
            w4a8 = (try ctx.pipeline("q8_act", source: src), try pipes("gemm_w4a8", src, [:]))
            let rows = max(T * k, T)
            xq = buf(rows * 2048)
            sx = buf(rows * 32 * 4)
            xz = buf(rows * 32 * 4)
        }
        let pf = "#define TILE_ENTRIES \(bm)\n" + (try engine.kernel("prefill"))
        pEmbed = try ctx.pipeline("embed_b", source: pf)
        pGate = try ctx.pipeline("engram_gate_b", source: pf)
        try needThreads(pGate, 1024, "engram_gate_b")
        pConv = try ctx.pipeline("engram_conv_b", source: pf)
        pKVSliding = try ctx.pipeline("kv_sliding_b", source: pf)
        pSliding = try ctx.pipeline(sliding8 ? "attn_sliding8_b" : "attn_sliding_b", source: pf)
        pKV = try ctx.pipeline("kv_append_b", source: pf)
        pFull = try ctx.pipeline("attn_full_b", source: pf)
        pRouter = try ctx.pipeline("router_b", source: pf)
        pRoute = try ctx.pipeline("route_b", source: pf)
        pGroup = try ctx.pipeline("group_b", source: pf)
        pCombine = try ctx.pipeline("moe_combine_b", source: pf)
        pQPrep = try ctx.pipeline("q_prep_b", source: pf, macros: Engine.envMacros("EMBLA_ATT8"))
        pSparse = try ctx.pipeline("attn_sparse_b", source: pf)
        pSparse8 = Self.sparse8 ? try ctx.pipeline("attn_sparse8_b", source: pf) : nil
        pScoreB = Engine.kv8 ? try ctx.pipeline("score_keys_b", source: pf) : nil
        pSelectB = Engine.kv8 ? try ctx.pipeline("select_keys_b", source: pf) : nil
        selScores = buf(Engine.kv8 ? Self.verifyMax * 2 * engine.maxContext * 4 : 16)
        selRows = buf(Self.verifyMax * 2 * ((c.sparseTopK + c.sparseRecent)) * 4)
        selPart = buf(Self.verifyMax * (((c.sparseTopK + c.sparseRecent) + 63) / 64) * 16 * 130 * 4)
        selCounter = ctx.device.makeBuffer(length: Self.verifyMax * 64, options: .storageModeShared)!
        memset(selCounter.contents(), 0, selCounter.length)
        // The verification experts' own settings (EMBLA_EXPERTS8): unpack once, a singleton up path, 16 live
        // down rows in flight, one entry's sums at a time, and no work for an entry's dead neurons. On the
        // iPhone 18 Pro these take experts in an 8-token chunk from 10.62 to 10.14 ms in the verification profile.
        let e8 = ["MR": 1, "UNR": 16, "EMAX": 1, "ESL": 64, "EATOMIC": 1, "UPO": 1, "UP1": 1, "DOWNZ": 1].merging(Engine.envMacros("EMBLA_EXPERTS8")) { _, b in b }
        expertSlice = e8["ESL"]!
        pExperts8 = try ctx.pipeline("moe_experts_b", source: pf, macros: e8.merging(["SHARED": 0]) { a, _ in a })
        // the shared expert's slices are separate partials ([T][16][D], summed by moe_combine8_b with SHSL): never the
        // routed experts' atomic sums (EATOMIC), which would add them into one unzeroed sum the combine does not read
        pShared8 = try ctx.pipeline("moe_experts_b", source: pf, macros: e8.merging(["SHARED": 1, "EATOMIC": 0]) { _, b in b })
        sharedPart = buf(Self.verifyMax * 32 * d * 4)
        expertStats = ctx.device.makeBuffer(length: 16, options: .storageModeShared)!
        memset(expertStats.contents(), 0, 16)
        pCombine8 = try ctx.pipeline("moe_combine8_b", source: pf, macros: ["SHSL": 1, "ESL": expertSlice, "EATOMIC": e8["EATOMIC"]!])
        pCombine8b = try ctx.pipeline("moe_combine8_b", source: pf, macros: ["SHSL": 0, "ESL": expertSlice, "EATOMIC": e8["EATOMIC"]!])
        expertPart = buf(Self.verifyMax * 8 * 16 * d * 4)
        // EATOMIC sums start at zero (moe_combine8_b zeroes them again after reading)
        let zcb = ctx.queue.makeCommandBuffer()!, blit = zcb.makeBlitCommandEncoder()!
        blit.fill(buffer: expertPart, range: 0 ..< expertPart.length, value: 0)
        blit.endEncoding(); zcb.commit(); zcb.waitUntilCompleted()
        pArgmax = try ctx.pipeline("argmax_b", source: pf)
        lmLogits = buf(Self.verifyMax * c.vocab * 4)
        verifyTokens = ctx.device.makeBuffer(length: Self.verifyMax * 4, options: .storageModeShared)!
        if nax {
            do { pAttnNax = try ctx.pipeline("relu2_prefill_nax", source: Engine.naxSource("attn_nax"), macros: Engine.envMacros("EMBLA_ATT8")) } catch {
                if ProcessInfo.processInfo.environment["EMBLA_VERBOSE"] != nil { print("attn_nax: \(error)") }
            }
        }
        if pAttnNax == nil { part = buf(min(T, Self.attnTokens) * 16 * c.heads * (hd + 1) * 4) }
        let cut = engine.layers.firstIndex { $0.i == c.prefillLayers && $0.pass == 0 }!
        passes = Array(engine.layers[...cut])
        if c.loop != nil { xsave = buf((2 * c.loopBlocks - 1) * T * d * 4) }
        if ProcessInfo.processInfo.environment["EMBLA_VERBOSE"] != nil {
            print("prefill: GEMM on \(nax ? "neural accelerators" : "simdgroup matrices"), full attention \(pAttnNax != nil ? "on neural accelerators" : "a key at a time")")
        }
        func mixPipe(n: Int, k: Int, hasX: Bool, norm: Bool, append: Bool, save: Bool = false, bias: Bool = false) throws -> MTLComputePipelineState {
            let p = try ctx.pipeline("mix", source: mix, macros: ["N": n, "K": k, "HAS_X": hasX ? 1 : 0, "NORM": norm ? 1 : 0, "APPEND": append ? 1 : 0,
                                                              "SAVEX": save ? 1 : 0, "SBIAS": bias ? 1 : 0])
            try needThreads(p, 1024, "prefill mix (N \(n), K \(k))")
            return p
        }
        // every pass: a verification chunk runs the whole model (the prefill half the first passes.count)
        for L in engine.layers {
            let i = L.i, blockStart = c.blockStart(i)
            attnMix.append(try mixPipe(n: L.sources, k: L.attnK, hasX: !blockStart, norm: true, append: L.append, save: L.save >= 0, bias: L.bias))
            mlpMix.append(L.mlpK == 0 ? nil : try mixPipe(n: L.sources, k: L.mlpK, hasX: true, norm: true, append: false, bias: L.bias))
            if c.mlp[i] == .moe && down[i] == nil {
                func off(_ name: String) throws -> (UInt64, UInt64, UInt64) {
                    let p = "transformer.h.\(i).mlp.\(name)."
                    return (UInt64(try engine.weights.tensor(p + "weight").offset), UInt64(try engine.weights.tensor(p + "scales").offset),
                            UInt64(try engine.weights.tensor(p + "biases").offset))
                }
                down[i] = (try off("experts_proj"), try off("shared_proj"))
            }
        }
        engramMix = try mixPipe(n: 1, k: 1, hasX: true, norm: false, append: false)
        finalMix = try mixPipe(n: c.finalSources, k: 1, hasX: true, norm: true, append: false, bias: c.loop != nil)
    }

    /// Bytes of the prefill's buffers.
    var bytes: Int {
        [state, x, inp, qkv, o, hmlp, hex, hsh, yex, ysh, e, ekv, gated, logits, experts, gates, entryTok, slotEntry, tiles,
         ntiles, counter, part, qn, thresholds].reduce(0) { $0 + $1.length }
            + [xsave, xq, sx, xz].reduce(0) { $0 + ($1?.length ?? 0) }
    }

    // ------------------------------------------------------------------ encoding helpers

    private func barrier(_ enc: StepEncoder) { enc.barrier() }

    enum Kind { case plain, experts, gather }

    private static func pick(_ g: GemmPipes, _ kind: Kind, _ epi: Int) -> MTLComputePipelineState {
        switch kind { case .plain: return g.plain[epi]; case .experts: return g.experts[epi]; case .gather: return g.gather[epi] }
    }

    /// Y = X Wᵀ for `tokens` rows of X (EPI `epi`); W at byte offsets `w`; `kind` .experts / .gather for
    /// the routed experts' tiles (X rows gathered by token).
    private func gemm(_ enc: StepEncoder, _ kind: Kind, epi: Int, w: (UInt64, UInt64, UInt64),
                      x: MTLBuffer, xOffset: Int = 0, ldx: Int, y: MTLBuffer, yOffset: Int = 0, ldy: Int,
                      tokens: Int, rows: Int, inputs: Int? = nil, experts: (stride: SIMD3<UInt64>, tiles: Int)? = nil) {
        let inputs = inputs ?? engine.config.hidden
        if let q = w4a8 {
            // quantize X's rows (all T of them for a gathered GEMM: it reads them by token), then the int8 GEMM
            let xrows = kind == .gather ? tokens / engine.config.expertsPerToken : tokens
            enc.setComputePipelineState(q.quant)
            enc.setBuffer(x, offset: xOffset, index: 0)
            enc.setBuffer(xq, offset: 0, index: 1)
            enc.setBuffer(sx, offset: 0, index: 2)
            enc.setBuffer(xz, offset: 0, index: 3)
            var kl = SIMD2<Int32>(Int32(inputs), Int32(ldx))
            enc.setBytes(&kl, length: 8, index: 4)
            dispatch(enc, "quant", MTLSize(width: 32 * inputs / 64, height: xrows, depth: 1), MTLSize(width: 256, height: 1, depth: 1), threads: true)
            enc.barrier()
            enc.setComputePipelineState(Self.pick(q.gemm, kind, epi))
            enc.setBuffer(engine.W, offset: 0, index: 0)
            var wo = SIMD3<UInt64>(w.0, w.1, w.2)
            enc.setBytes(&wo, length: 32, index: 1)
            enc.setBuffer(xq, offset: 0, index: 2)
            enc.setBuffer(y, offset: yOffset, index: 3)
            var p = GemmParams(T: Int32(tokens), O: Int32(rows), ldx: Int32(inputs), ldy: Int32(ldy), K: Int32(inputs), ew: experts?.stride ?? .zero)
            enc.setBytes(&p, length: MemoryLayout<GemmParams>.size, index: 4)
            enc.setBuffer(tiles, offset: 0, index: 5)
            enc.setBuffer(ntiles, offset: 0, index: 6)
            enc.setBuffer(entryTok, offset: 0, index: 7)
            enc.setBuffer(sx, offset: 0, index: 8)
            enc.setBuffer(xz, offset: 0, index: 9)
            dispatch(enc, experts != nil ? "experts" : gemmLabel, MTLSize(width: (rows + 63) / 64, height: experts?.tiles ?? (tokens + 63) / 64, depth: 1),
                     MTLSize(width: 128, height: 1, depth: 1))
            return
        }
        if small && kind == .plain && inputs == engine.config.hidden && gvAt[min(chunkT, 16)] && rows % (8 * Self.gvr) == 0 {
            enc.setComputePipelineState(gemvt[epi])
            enc.setBuffer(engine.W, offset: 0, index: 0)
            var wo = SIMD3<UInt64>(w.0, w.1, w.2)
            enc.setBytes(&wo, length: 32, index: 1)
            enc.setBuffer(x, offset: xOffset, index: 2)
            enc.setBuffer(y, offset: yOffset, index: 3)
            var p = GemmParams(T: Int32(tokens), O: Int32(rows), ldx: Int32(ldx), ldy: Int32(ldy), K: Int32(inputs))
            enc.setBytes(&p, length: MemoryLayout<GemmParams>.size, index: 4)
            dispatch(enc, gemmLabel, MTLSize(width: rows / (8 * Self.gvr), height: 1, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
            return
        }
        if small && kind == .plain && inputs % 512 == 0 && rows % (8 * Self.rb) == 0 {
            enc.setComputePipelineState(gemm8r[epi])
            enc.setBuffer(engine.W, offset: 0, index: 0)
            var wo = SIMD3<UInt64>(w.0, w.1, w.2)
            enc.setBytes(&wo, length: 32, index: 1)
            enc.setBuffer(x, offset: xOffset, index: 2)
            enc.setBuffer(y, offset: yOffset, index: 3)
            var p = GemmParams(T: Int32(tokens), O: Int32(rows), ldx: Int32(ldx), ldy: Int32(ldy), K: Int32(inputs))
            enc.setBytes(&p, length: MemoryLayout<GemmParams>.size, index: 4)
            dispatch(enc, gemmLabel, MTLSize(width: rows / (8 * Self.rb), height: 1, depth: 1), MTLSize(width: 32 * Self.gemm8SG, height: 1, depth: 1))
            return
        }
        if small {
            enc.setComputePipelineState(Self.pick(gemm8, kind, epi))
            enc.setBuffer(engine.W, offset: 0, index: 0)
            var wo = SIMD3<UInt64>(w.0, w.1, w.2)
            enc.setBytes(&wo, length: 32, index: 1)
            enc.setBuffer(x, offset: xOffset, index: 2)
            enc.setBuffer(y, offset: yOffset, index: 3)
            var p = GemmParams(T: Int32(tokens), O: Int32(rows), ldx: Int32(ldx), ldy: Int32(ldy), K: Int32(inputs), ew: experts?.stride ?? .zero)
            enc.setBytes(&p, length: MemoryLayout<GemmParams>.size, index: 4)
            enc.setBuffer(tiles, offset: 0, index: 5)
            enc.setBuffer(ntiles, offset: 0, index: 6)
            enc.setBuffer(entryTok, offset: 0, index: 7)
            dispatch(enc, experts != nil ? "experts" : gemmLabel, MTLSize(width: (rows + 7) / 8, height: experts?.tiles ?? 1, depth: 1),
                     MTLSize(width: 32 * Self.gemm8SG, height: 1, depth: 1))
            return
        }
        enc.setComputePipelineState(Self.pick(gemm, kind, epi))
        enc.setBuffer(engine.W, offset: 0, index: 0)
        var wo = SIMD3<UInt64>(w.0, w.1, w.2)
        enc.setBytes(&wo, length: 32, index: 1)
        enc.setBuffer(x, offset: xOffset, index: 2)
        enc.setBuffer(y, offset: yOffset, index: 3)
        var p = GemmParams(T: Int32(tokens), O: Int32(rows), ldx: Int32(ldx), ldy: Int32(ldy), K: Int32(inputs), ew: experts?.stride ?? .zero)
        enc.setBytes(&p, length: MemoryLayout<GemmParams>.size, index: 4)
        enc.setBuffer(tiles, offset: 0, index: 5)
        enc.setBuffer(ntiles, offset: 0, index: 6)
        enc.setBuffer(entryTok, offset: 0, index: 7)
        // threadgroups: on the accelerators 64 x 64 (dense) or expertRows x (4096 / expertRows)
        let tokensPer = nax ? (experts != nil ? Self.expertRows * Self.expertTiles : 64 * Self.denseTiles) : bm
        let rowsPer = nax ? 4096 / (experts != nil ? Self.expertRows : 64) : 64
        dispatch(enc, experts != nil ? "experts" : gemmLabel, MTLSize(width: (rows + rowsPer - 1) / rowsPer, height: experts?.tiles ?? (tokens + tokensPer - 1) / tokensPer, depth: 1),
                 MTLSize(width: threads, height: 1, depth: 1))
    }

    /// A segment of the stacked GEMVs as a GEMM over the chunk: its rows of W, its input mix, its
    /// output columns of qkv.
    private func segmentGEMM(_ enc: StepEncoder, _ segs: [Seg], tokens: Int, skipFirst: Bool = false) {
        if small && !skipFirst && w4a8 == nil {
            // one dispatch over the stacked segments (q, k, v, and the bridged layers' k, v)
            let gv = gvAt[min(chunkT, 16)] && Int(segs.last!.end) % (8 * Self.gvr) == 0
            enc.setComputePipelineState(gv ? gemvtSeg : gemm8rSeg)
            enc.setBuffer(engine.W, offset: 0, index: 0)
            segs.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 1) }
            enc.setBuffer(inp, offset: 0, index: 2)
            enc.setBuffer(qkv, offset: 0, index: 3)
            var p = SIMD4<Int32>(Int32(tokens), Int32(segs.count), Int32(engine.config.mixSlots * engine.config.hidden), Int32(Engine.qkvWidth))
            enc.setBytes(&p, length: 16, index: 4)
            dispatch(enc, gemmLabel, MTLSize(width: Int(segs.last!.end) / (gv ? 8 * Self.gvr : 8 * Self.rb), height: 1, depth: 1),
                     MTLSize(width: gv ? 256 : 32 * Self.gemm8SG, height: 1, depth: 1))
            return
        }
        var start: UInt32 = 0
        for (i, s) in segs.enumerated() {
            defer { start = s.end }
            if skipFirst && i == 0 { continue }
            gemm(enc, .plain, epi: 0, w: (s.w, s.s, s.b), x: inp, xOffset: Int(s.x) * 2, ldx: engine.config.mixSlots * engine.config.hidden,
                 y: qkv, yOffset: Int(s.y) * 2, ldy: Engine.qkvWidth, tokens: tokens, rows: Int(s.end - start))
        }
    }

    private func mix(_ enc: StepEncoder, _ pipe: MTLComputePipelineState, col: Int32, tokens: Int, save: Int = -1) {
        enc.setComputePipelineState(pipe)
        enc.setBuffer(state, offset: 0, index: 0)
        enc.setBuffer(engine.queries, offset: 0, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(inp, offset: 0, index: 3)
        var c = col
        enc.setBytes(&c, length: 4, index: 4)
        if let sb = engine.srcBias { enc.setBuffer(sb, offset: 0, index: 5) }
        if save >= 0 { enc.setBuffer(xsave!, offset: save * Self.chunk * engine.config.hidden * 4, index: 6) }
        dispatch(enc, "mix", MTLSize(width: tokens, height: 1, depth: 1), MTLSize(width: 1024, height: 1, depth: 1))
    }

    // ------------------------------------------------------------------ the chunk

    /// Encodes the prefill half for positions p0 ..< p0 + tokens (their ids in engine.tokens, their
    /// engram rows in half `half` of `e`).
    ///
    /// Returns the chunk's last command buffer, encoded but not committed. With `wait`, the
    /// embedding and layer 0 are a command buffer of their own, committed as soon as they are
    /// encoded (the GPU starts while the CPU encodes the rest), and the rest waits for the event to
    /// reach that value before the engram stage: the CPU reads the chunk's rows meanwhile.
    ///
    /// With `full` (a verification chunk: every token's logits are wanted), every layer runs for every token,
    /// then the final mix (the normed hidden states in `inp`, a token's at [tok][0 ..< D]), the LM head and
    /// each token's argmax (`verifyTokens`). The sparse layers attend every key: the chunk must end at or
    /// before (c.sparseTopK + c.sparseRecent) keys.
    ///
    /// `piece` (with `wait`, speculative decoding): `.head` encodes and commits the embedding and layer 0 only (its
    /// return is that committed buffer); `.tail(wait:signal:)` encodes the rest (layer 0's engram stage on), waiting for
    /// and signalling the given values of the engine's chain instead of advancing it, so several tails of different
    /// lengths can be encoded ahead and only the one committed counts (the caller sets `chainValue` to its signal).
    enum Part { case whole, head, tail(wait: UInt64, signal: UInt64) }

    func encode(p0: Int, tokens T: Int, half: Int, wait: (MTLSharedEvent, UInt64)? = nil, full: Bool = false,
                piece: Part = .whole) -> MTLCommandBuffer {
        let E = engine, c = E.config, d = c.hidden
        eOffset = half * Self.chunk * d * 2
        small = Self.gemm8On && T <= 8 && w4a8 == nil
        chunkT = T
        var tailChain: (wait: UInt64, signal: UInt64)? = nil
        if case let .tail(w, sg) = piece { tailChain = (w, sg) }
        var cb: MTLCommandBuffer
        if let tc = tailChain, let (event, value) = wait {
            cb = E.ctx.queue.makeCommandBuffer()!
            cb.encodeWaitForEvent(E.gpuChain, value: tc.wait)
            cb.encodeWaitForEvent(event, value: value)
        } else {
            cb = E.chainedCommandBuffer()
        }
        var enc = StepEncoder(cb, serial: false, profiler: profiler)
        var pos0 = Int32(p0)
        // commits what is encoded and goes on in a new command buffer, after it on the GPU
        func split() {
            enc.endEncoding()
            E.endChained(cb)
            cb.commit()
            committed.append(cb)
            cb = E.chainedCommandBuffer()
            enc = StepEncoder(cb, serial: false, profiler: profiler)
        }

        if tailChain == nil {
            enc.setComputePipelineState(pEmbed)
            enc.setBuffer(E.W, offset: 0, index: 0)
            var off = SIMD3<UInt64>(E.wte.0, E.wte.1, E.wte.2)
            enc.setBytes(&off, length: 32, index: 1)
            enc.setBuffer(E.tokens, offset: 0, index: 2)
            enc.setBuffer(state, offset: 0, index: 3)
            enc.setBytes(&pos0, length: 4, index: 4)
            dispatch(enc, "embed", MTLSize(width: 1, height: T, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
            barrier(enc)
        }

        for (k, L) in (full ? E.layers : passes).enumerated() {
            let i = L.i
            if tailChain != nil && k == 0 {   // a tail: layer 0 ran in the head, its engram stage starts the tail
                encodeEngram(enc, tokens: T, pos0: &pos0)
                continue
            }
            // ---- attention
            if L.loopEnd {   // the looped blocks' b*
                enc.setComputePipelineState(E.pLoopStar!)
                enc.setBuffer(state, offset: 0, index: 0)
                enc.setBuffer(xsave!, offset: 0, index: 1)
                enc.setBuffer(x, offset: 0, index: 2)
                enc.setBuffer(E.loopAlpha!, offset: 0, index: 3)
                var ts = Int32(Self.chunk)
                enc.setBytes(&ts, length: 4, index: 4)
                dispatch(enc, "mix", MTLSize(width: 1, height: T, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
                barrier(enc)
            }
            mix(enc, attnMix[k], col: L.attnCol, tokens: T, save: L.save)
            barrier(enc)
            let last = !full && k == passes.count - 1
            gemmLabel = profiler == nil ? "gemm" : "qkv"
            segmentGEMM(enc, L.qkv, tokens: T, skipFirst: last)   // the prefill half's last layer: its K/V only
            barrier(enc)
            attnLabel = profiler == nil ? "attn" : "attn-\(L.kind)"
            switch L.kind {
            case .sliding:
                enc.setComputePipelineState(pKVSliding)
                enc.setBuffer(qkv, offset: 0, index: 0)
                enc.setBuffer(E.W, offset: L.kGain, index: 1)
                enc.setBuffer(E.cache, offset: L.kOffset, index: 2)
                enc.setBuffer(E.cache, offset: L.vOffset, index: 3)
                enc.setBytes(&pos0, length: 4, index: 4)
                dispatch(enc, "attn", MTLSize(width: c.slidingKVHeads, height: T, depth: 1), MTLSize(width: 32, height: 1, depth: 1))
                barrier(enc)
                enc.setComputePipelineState(pSliding)
                enc.setBuffer(qkv, offset: 0, index: 0)
                enc.setBuffer(E.W, offset: L.qGain, index: 1)
                enc.setBuffer(E.cache, offset: L.kOffset, index: 2)
                enc.setBuffer(E.cache, offset: L.vOffset, index: 3)
                enc.setBuffer(o, offset: 0, index: 4)
                enc.setBytes(&pos0, length: 4, index: 5)
                if sliding8 {
                    var t32 = Int32(T)
                    enc.setBytes(&t32, length: 4, index: 6)
                    dispatch(enc, "attn", MTLSize(width: c.slidingKVHeads, height: (T + 1) / 2, depth: 1), MTLSize(width: 128, height: 1, depth: 1))
                } else {
                    dispatch(enc, "attn", MTLSize(width: c.slidingHeads, height: T, depth: 1), MTLSize(width: 128, height: 1, depth: 1))
                }
            case .sparse:
                // every key of the block's full layer up to the token's own, or past topk + recent keys the
                // token's selected rows (selRows, from the block's full layer)
                precondition(full && T <= Self.verifyMax, "sparse layers run in verification chunks only")
                precondition(pSelectB != nil || p0 + T <= (c.sparseTopK + c.sparseRecent), "a verification chunk past the sparse layers' selection needs KV8")
                let useSparse8 = pSparse8 != nil && T <= 8 && p0 + T <= (c.sparseTopK + c.sparseRecent)
                if Engine.kv8 && p0 + T > (c.sparseTopK + c.sparseRecent) {
                    // each token as a decode step attends: its selected rows, or (a chunk across the selection's
                    // start) every key up to its own
                    for tok in 0 ..< T {
                        let keys = p0 + tok + 1, selecting = keys > (c.sparseTopK + c.sparseRecent)
                        let rows = selecting ? (c.sparseTopK + c.sparseRecent) : keys
                        let (ch, nc) = E.sparseChunks(rows)
                        var ap = AttnParams(S: Int32(rows), CH: Int32(ch), C: Int32(nc), maxS: Int32(E.maxContext), pos: Int32(p0 + tok), ng: L.nGains)
                        enc.setComputePipelineState(selecting ? E.pSparseSel : E.pSparse)
                        enc.setBuffer(qkv, offset: tok * Engine.qkvWidth * 2, index: 0)
                        enc.setBuffer(E.W, offset: L.qGain, index: 1)
                        enc.setBuffer(E.W, offset: L.kGain, index: 2)
                        enc.setBuffer(E.cache, offset: L.kOffset, index: 3)
                        enc.setBuffer(E.cache, offset: L.vOffset, index: 4)
                        enc.setBuffer(selPart, offset: tok * selPartStride, index: 5)
                        enc.setBuffer(selRows, offset: tok * 2 * ((c.sparseTopK + c.sparseRecent)) * 4, index: 6)
                        enc.setBuffer(selCounter, offset: tok * 64, index: 7)
                        enc.setBuffer(o, offset: tok * d * 2, index: 8)
                        enc.setBytes(&ap, length: MemoryLayout<AttnParams>.size, index: 9)
                        dispatch(enc, "attn", MTLSize(width: nc, height: 2, depth: 1), MTLSize(width: 128, height: 1, depth: 1))
                    }
                    break
                }
                enc.setComputePipelineState(useSparse8 ? pSparse8! : pSparse)
                enc.setBuffer(qkv, offset: 0, index: 0)
                enc.setBuffer(E.W, offset: L.qGain, index: 1)
                enc.setBuffer(E.W, offset: L.kGain, index: 2)
                enc.setBuffer(E.cache, offset: L.kOffset, index: 3)
                enc.setBuffer(E.cache, offset: L.vOffset, index: 4)
                enc.setBuffer(o, offset: 0, index: 5)
                var pm = SIMD2<Int32>(pos0, Int32(E.maxContext))
                enc.setBytes(&pm, length: 8, index: 6)
                if useSparse8 {
                    var t32 = Int32(T)
                    enc.setBytes(&t32, length: 4, index: 7)
                    dispatch(enc, "attn", MTLSize(width: 4, height: (T + 1) / 2, depth: 1), MTLSize(width: 128, height: 1, depth: 1))
                } else {
                    enc.setBuffer(selRows, offset: 0, index: 7)
                    dispatch(enc, "attn", MTLSize(width: 16, height: T, depth: 1), MTLSize(width: 512, height: 1, depth: 1))
                }
            case .full:
                // layers 20, 24 and 28 attend keys and values layers 16 and 7 wrote
                if !L.kvJobs.isEmpty {
                    enc.setComputePipelineState(pKV)
                    enc.setBuffer(qkv, offset: 0, index: 0)
                    enc.setBuffer(E.cache, offset: 0, index: 1)
                    L.kvJobs.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 2) }
                    var pm = SIMD2<Int32>(pos0, Int32(E.maxContext))
                    enc.setBytes(&pm, length: 8, index: 3)
                    dispatch(enc, "attn", MTLSize(width: 2 * L.kvJobs.count, height: T, depth: 1), MTLSize(width: 32, height: 1, depth: 1))
                    barrier(enc)
                }
                if last { enc.endEncoding(); E.endChained(cb); return cb }
                // past topk + recent keys, the block's sparse layers attend each token's selected rows: every
                // token scores the keys older than its recent ones, then selects (beside the attention below:
                // both only read the caches and this layer's queries)
                if full && c.selects.contains(i) && p0 + T > (c.sparseTopK + c.sparseRecent), let pScoreB, let pSelectB {
                    let scored = p0 + T - c.sparseRecent
                    enc.setComputePipelineState(pScoreB)
                    enc.setBuffer(qkv, offset: 0, index: 0)
                    enc.setBuffer(E.W, offset: L.qGain, index: 1)
                    enc.setBuffer(E.W, offset: L.kGain, index: 2)
                    enc.setBuffer(E.cache, offset: L.kOffset, index: 3)
                    enc.setBuffer(selScores, offset: 0, index: 4)
                    var pm = SIMD4<Int32>(pos0, Int32(E.maxContext), Int32(T), 0)
                    enc.setBytes(&pm, length: 16, index: 5)
                    dispatch(enc, "select", MTLSize(width: (scored + 31) / 32, height: 2, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
                    barrier(enc)
                    enc.setComputePipelineState(pSelectB)
                    enc.setBuffer(selScores, offset: 0, index: 0)
                    enc.setBuffer(selRows, offset: 0, index: 1)
                    var sm = SIMD2<Int32>(pos0, Int32(E.maxContext))
                    enc.setBytes(&sm, length: 8, index: 2)
                    dispatch(enc, "select", MTLSize(width: 2, height: T, depth: 1), MTLSize(width: 1024, height: 1, depth: 1))
                }
                if let nax = pAttnNax {
                    encodeFullNAX(enc, L, nax, p0: p0, tokens: T)
                    break
                }
                // the queries attnTokens at a time, one after the other in the same partial sums, a
                // new command buffer once attnPairs query-key pairs are in this one; the keys in the
                // same blocks for every slice: the same sums as in one dispatch
                let keys = p0 + T, ch = max(64, (keys + 15) / 16 + 63) / 64 * 64, c = (keys + ch - 1) / ch
                var pairs = 0
                for t0 in stride(from: 0, to: T, by: Self.attnTokens) {
                    let n = min(Self.attnTokens, T - t0)
                    if t0 > 0 {
                        if Self.attnPairs > 0 && pairs + n * keys > Self.attnPairs { split(); pairs = 0 } else { barrier(enc) }
                    }
                    pairs += n * keys
                    var ap = SIMD4<Int32>(pos0 + Int32(t0), Int32(ch), Int32(c), Int32(E.maxContext))
                    enc.setComputePipelineState(pFull)
                    enc.setBuffer(qkv, offset: t0 * Engine.qkvWidth * 2, index: 0)
                    enc.setBuffer(E.W, offset: L.qGain, index: 1)
                    enc.setBuffer(E.W, offset: L.kGain, index: 2)
                    enc.setBuffer(E.cache, offset: L.kOffset, index: 3)
                    enc.setBuffer(E.cache, offset: L.vOffset, index: 4)
                    enc.setBuffer(part, offset: 0, index: 5)
                    enc.setBuffer(counter, offset: 0, index: 6)
                    enc.setBuffer(o, offset: t0 * d * 2, index: 7)
                    enc.setBytes(&ap, length: 16, index: 8)
                    dispatch(enc, "attn", MTLSize(width: c, height: 2, depth: n), MTLSize(width: 256, height: 1, depth: 1))
                }
            }
            barrier(enc)
            let os = L.oproj[0]
            gemmLabel = profiler == nil ? "gemm" : "oproj"
            gemm(enc, .plain, epi: L.oFirst ? 3 : 2, w: (os.w, os.s, os.b), x: o, ldx: d, y: x, ldy: d, tokens: T, rows: d)
            barrier(enc)

            // ---- MLP
            if let m = mlpMix[k] {
                mix(enc, m, col: L.mlpCol, tokens: T)
                barrier(enc)
            }
            if L.mlpK == 0 {
            } else if let (fc, proj) = L.dense {
                gemm(enc, .plain, epi: 1, w: (fc[0].w, fc[0].s, fc[0].b), x: inp, ldx: c.mixSlots * d, y: hmlp, ldy: d, tokens: T, rows: c.denseDim)
                barrier(enc)
                gemm(enc, .plain, epi: 2, w: (proj[0].w, proj[0].s, proj[0].b), x: hmlp, ldx: c.denseDim, y: x, ldy: d, tokens: T, rows: d, inputs: c.denseDim)
                barrier(enc)
            } else {
                encodeMoE(enc, L, tokens: T)
            }
            if i == c.engram.layer && L.pass == 0 {
                if let (event, value) = wait {
                    enc.endEncoding()
                    E.endChained(cb)
                    cb.commit()
                    committed.append(cb)
                    E.mark("layer 0 committed")
                    if case .head = piece { return cb }
                    cb = E.chainedCommandBuffer()
                    cb.encodeWaitForEvent(event, value: value)
                    enc = StepEncoder(cb, serial: false, profiler: profiler)
                }
                encodeEngram(enc, tokens: T, pos0: &pos0)
            } else if !full && Self.layersPerBuffer > 0 && (i + 1) % Self.layersPerBuffer == 0 {   // a verification chunk (<= 16 tokens) is one
                split()
            }
        }
        if full {
            mix(enc, finalMix, col: E.finalMix.col, tokens: T)
            barrier(enc)
            let lm = E.lmHead[0]
            gemmLabel = profiler == nil ? "gemm" : "lmhead"
            gemm(enc, .plain, epi: 4, w: (lm.w, lm.s, lm.b), x: inp, ldx: c.mixSlots * d, y: lmLogits, ldy: c.vocab, tokens: T, rows: c.vocab)
            barrier(enc)
            enc.setComputePipelineState(pArgmax)
            enc.setBuffer(lmLogits, offset: 0, index: 0)
            enc.setBuffer(verifyTokens, offset: 0, index: 1)
            dispatch(enc, "argmax", MTLSize(width: T, height: 1, depth: 1), MTLSize(width: 1024, height: 1, depth: 1))
        }
        enc.endEncoding()
        if let tc = tailChain { cb.encodeSignalEvent(E.gpuChain, value: tc.signal) } else { E.endChained(cb) }
        return cb
    }

    /// The full layer's attention on the neural accelerators: the queries normed head-major, then
    /// the ReLU² prefill kernel (attn_nax.metal) over the cache (causal: the chunk is the last T of p0 + T keys).
    private func encodeFullNAX(_ enc: StepEncoder, _ L: Engine.Layer, _ pipe: MTLComputePipelineState, p0: Int, tokens T: Int) {
        let E = engine
        var t32 = Int32(T)
        enc.setComputePipelineState(pQPrep)
        enc.setBuffer(qkv, offset: 0, index: 0)
        enc.setBuffer(E.W, offset: L.qGain, index: 1)
        enc.setBuffer(E.W, offset: L.kGain, index: 2)
        enc.setBuffer(qn, offset: 0, index: 3)
        enc.setBytes(&t32, length: 4, index: 4)
        dispatch(enc, "attn", MTLSize(width: E.config.heads, height: T, depth: 1), MTLSize(width: 32, height: 1, depth: 1))
        barrier(enc)
        enc.setComputePipelineState(pipe)
        enc.setBuffer(qn, offset: 0, index: 0)
        enc.setBuffer(E.cache, offset: L.kOffset, index: 1)   // bf16, or int8 rows and their scales
        enc.setBuffer(E.cache, offset: L.vOffset, index: 2)
        let hd = E.config.headDim
        var strides: [Int64] = [0, Int64(E.maxContext * hd), Int64(hd)]
        enc.setBytes(&strides, length: 24, index: 3)
        enc.setBytes(&strides, length: 24, index: 4)
        var tk = Int32(p0 + T), heads = Int32(E.config.heads), g = Int32(E.config.heads / E.config.kvHeads)
        var scale = 1 / Float(hd).squareRoot(), sink = Float(hd).squareRoot()
        enc.setBytes(&t32, length: 4, index: 5)
        enc.setBytes(&tk, length: 4, index: 6)
        enc.setBytes(&heads, length: 4, index: 7)
        enc.setBytes(&g, length: 4, index: 8)
        enc.setBytes(&scale, length: 4, index: 9)
        enc.setBytes(&sink, length: 4, index: 10)
        enc.setBuffer(thresholds, offset: 0, index: 11)
        enc.setBuffer(o, offset: 0, index: 12)
        dispatch(enc, "attn", MTLSize(width: (T + 63) / 64, height: Int(heads), depth: 1), MTLSize(width: 128, height: 1, depth: 1))
    }

    private func encodeMoE(_ enc: StepEncoder, _ L: Engine.Layer, tokens T: Int) {
        let E = engine, c = E.config, d = c.hidden, mw = L.moe!, k = c.expertsPerToken, f = c.expertDim, sh = c.sharedDim
        enc.setComputePipelineState(pRouter)
        enc.setBuffer(E.W, offset: Int(mw.router), index: 0)
        enc.setBuffer(inp, offset: (L.mlpK - 1) * d * 2, index: 1)   // the router's own mix, if it has one
        enc.setBuffer(logits, offset: 0, index: 2)
        dispatch(enc, "router", MTLSize(width: c.experts / 8, height: T, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
        // the shared expert's up projection needs no routing
        fuseShared = small && Self.fused8 && (Self.shared8 || fuseSharedAt[min(T, 16)])
        if fuseShared {
            // the whole shared expert as a fused MoE over the chunk's tokens, beside the router
            enc.setComputePipelineState(pShared8)
            enc.setBuffer(E.W, offset: 0, index: 0)
            enc.setBuffer(E.nm, offset: 0, index: 1)
            var ew = (mw.sh_w, mw.sh_s, mw.sh_b, mw.spw, mw.sps, mw.spb)
            enc.setBytes(&ew, length: 48, index: 2)
            enc.setBuffer(inp, offset: 0, index: 3)
            enc.setBuffer(entryTok, offset: 0, index: 4)
            enc.setBuffer(tiles, offset: 0, index: 5)
            enc.setBuffer(ntiles, offset: 0, index: 6)
            enc.setBuffer(sharedPart, offset: 0, index: 7)
            var t32 = Int32(T)
            enc.setBytes(&t32, length: 4, index: 8)
            dispatch(enc, "moe", MTLSize(width: sh / expertSlice, height: 1, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
        } else {
            gemmLabel = profiler == nil ? "gemm" : "shared"
            gemm(enc, .plain, epi: 1, w: (mw.sh_w, mw.sh_s, mw.sh_b), x: inp, ldx: c.mixSlots * d, y: hsh, ldy: sh, tokens: T, rows: sh)
        }
        barrier(enc)
        enc.setComputePipelineState(pRoute)
        enc.setBuffer(logits, offset: 0, index: 0)
        enc.setBuffer(E.W, offset: Int(mw.bias), index: 1)
        enc.setBuffer(experts, offset: 0, index: 2)
        enc.setBuffer(gates, offset: 0, index: 3)
        dispatch(enc, "moe", MTLSize(width: T, height: 1, depth: 1), MTLSize(width: 32, height: 1, depth: 1))
        barrier(enc)
        enc.setComputePipelineState(pGroup)
        enc.setBuffer(experts, offset: 0, index: 0)
        enc.setBuffer(entryTok, offset: 0, index: 1)
        enc.setBuffer(slotEntry, offset: 0, index: 2)
        enc.setBuffer(tiles, offset: 0, index: 3)
        enc.setBuffer(ntiles, offset: 0, index: 4)
        var t32 = Int32(T)
        enc.setBytes(&t32, length: 4, index: 5)
        dispatch(enc, "moe", MTLSize(width: 1, height: 1, depth: 1), MTLSize(width: 128, height: 1, depth: 1))
        // the shared expert's down projection meanwhile
        let (routed, shared) = down[L.i]!
        if !fuseShared {
            gemm(enc, .plain, epi: 0, w: shared, x: hsh, ldx: sh, y: ysh, ldy: d, tokens: T, rows: d, inputs: sh)
        }
        barrier(enc)
        // a chunk of up to 8 tokens: at most one tile an expert, at most T · k of them
        let maxTiles = small ? min(T * k, c.experts) : T * k / bm + c.experts
        if small && Self.fused8 {
            enc.setComputePipelineState(pExperts8)
            enc.setBuffer(E.W, offset: 0, index: 0)
            enc.setBuffer(E.nm, offset: 0, index: 1)
            var ew = (mw.fc_w, mw.fc_s, mw.fc_b, mw.pw, mw.ps, mw.pb)
            enc.setBytes(&ew, length: 48, index: 2)
            enc.setBuffer(inp, offset: 0, index: 3)
            enc.setBuffer(entryTok, offset: 0, index: 4)
            enc.setBuffer(tiles, offset: 0, index: 5)
            enc.setBuffer(ntiles, offset: 0, index: 6)
            enc.setBuffer(expertPart, offset: 0, index: 7)
            var t32 = Int32(T)
            enc.setBytes(&t32, length: 4, index: 8)
            enc.setBuffer(expertStats, offset: 0, index: 9)
            dispatch(enc, "experts", MTLSize(width: f / expertSlice, height: maxTiles, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
            barrier(enc)
            enc.setComputePipelineState(fuseShared ? pCombine8 : pCombine8b)
            enc.setBuffer(fuseShared ? sharedPart : ysh, offset: 0, index: 0)
            enc.setBuffer(expertPart, offset: 0, index: 1)
            enc.setBuffer(gates, offset: 0, index: 2)
            enc.setBuffer(slotEntry, offset: 0, index: 3)
            enc.setBuffer(x, offset: 0, index: 4)
            dispatch(enc, "moe", MTLSize(width: d, height: T, depth: 1), MTLSize(width: 256, height: 1, depth: 1), threads: true)
            barrier(enc)
            return
        }
        // routed experts: up (rows of each expert, X gathered by token), then down (K = 512)
        gemm(enc, .gather, epi: 1, w: (mw.fc_w, mw.fc_s, mw.fc_b), x: inp, ldx: c.mixSlots * d, y: hex, ldy: f, tokens: T * k, rows: f,
             experts: (SIMD3(UInt64(f * d / 2), UInt64(f * (d / 64) * 2), UInt64(f * (d / 64) * 2)), maxTiles))
        barrier(enc)
        gemm(enc, .experts, epi: 0, w: routed, x: hex, ldx: f, y: yex, ldy: d, tokens: T * k, rows: d, inputs: f,
             experts: (SIMD3(UInt64(d * f / 2), UInt64(d * (f / 64) * 2), UInt64(d * (f / 64) * 2)), maxTiles))
        barrier(enc)
        enc.setComputePipelineState(pCombine)
        enc.setBuffer(ysh, offset: 0, index: 0)
        enc.setBuffer(yex, offset: 0, index: 1)
        enc.setBuffer(gates, offset: 0, index: 2)
        enc.setBuffer(slotEntry, offset: 0, index: 3)
        enc.setBuffer(x, offset: 0, index: 4)
        dispatch(enc, "moe", MTLSize(width: d, height: T, depth: 1), MTLSize(width: 256, height: 1, depth: 1), threads: true)
        barrier(enc)
    }

    private func encodeEngram(_ enc: StepEncoder, tokens T: Int, pos0: inout Int32) {
        let E = engine, d = E.config.hidden
        mix(enc, engramMix, col: E.engramMix.col, tokens: T)
        for (j, s) in E.engramSegs.enumerated() {
            gemm(enc, .plain, epi: 0, w: (s.w, s.s, s.b), x: e, xOffset: eOffset, ldx: d, y: ekv, yOffset: j * d * 2, ldy: 2 * d, tokens: T, rows: d)
        }
        barrier(enc)
        enc.setComputePipelineState(pGate)
        enc.setBuffer(ekv, offset: 0, index: 0)
        enc.setBuffer(inp, offset: 0, index: 1)
        enc.setBuffer(gated, offset: 0, index: 2)
        enc.setBuffer(E.hist, offset: 0, index: 3)
        enc.setBytes(&pos0, length: 4, index: 4)
        dispatch(enc, "engram", MTLSize(width: 1, height: T, depth: 1), MTLSize(width: 1024, height: 1, depth: 1))
        barrier(enc)
        enc.setComputePipelineState(pConv)
        enc.setBuffer(gated, offset: 0, index: 0)
        enc.setBuffer(E.hist, offset: 0, index: 1)
        enc.setBuffer(E.W, offset: E.convWeight, index: 2)
        enc.setBuffer(state, offset: 0, index: 3)
        enc.setBytes(&pos0, length: 4, index: 4)
        dispatch(enc, "engram", MTLSize(width: d, height: T, depth: 1), MTLSize(width: 256, height: 1, depth: 1), threads: true)
        barrier(enc)
    }
}
