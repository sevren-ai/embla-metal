import Foundation
import Metal

/// The DFlash block drafter for speculative decoding (Kernels/drafter.metal): from the anchor (the last token
/// the target emitted), the target's final normed state before it and the target's caches (each layer's sources from
/// its drafter_config: Embla 1.1's drafter reads the loop's second-pass rings of layers 14 and 15, layer 7's cache
/// and layer 16's), one forward drafts the anchor's next 7 tokens, and (`conf_head`) a confidence for each: the
/// probability that the target accepts it given every earlier draft accepted (DSpark's confidence head).
///
/// Weights: `drafter.safetensors` (shipped beside the model's weights): every linear with a
/// multiple of 64 inputs as MLX 4-bit g64 (the codes its QAT trained against), the rest f32, the draft
/// vocabulary (32768 token ids, int32), and the path selector's A and B projections of the target's
/// normed embedding as tables (`sel_atab` over the whole vocabulary, `sel_btab` over the draft vocabulary).
/// Every 4-bit matrix is read once a block for the block's 8 positions.
public final class Drafter: @unchecked Sendable {
    public let weights: SafeTensors
    let W: MTLBuffer
    unowned let engine: Engine
    public let layers: Int, mlp: Int, vocabSize: Int
    /// The exported drafter_config's facts the encoding needs (the file's "config" metadata; Embla 1's drafter without).
    public struct Layout {
        public var layerSources: [[String]] = [["swa:14", "swa:15"]] + Array(repeating: ["full:24", "swa:14", "swa:15"], count: 3)
        public var roSources = ["full:24"]
        public var prevRank = 12
        public var pfSrc = false, pfHorizon = false, confHead = false
        public var moeTopK: Int? = nil
    }
    public let layout: Layout
    /// The confidence head refitted on the target's greedy text (the head trained on sampled rollouts, where later
    /// drafts are harder): `<drafter>.conf.json` beside the weights ({"positions": [7][7]}, `embla-bench draftcheck`
    /// with EMBLA_CONF_REFIT), per drafted position 7 coefficients over the head's terms,
    /// c = σ(a·(w_h·rms(h)) + b·(w_g·g) + Σ_j c_j·scalar_j + d). Without the file, the head as trained.
    public var confFit: [[Float]]? = nil
    /// The block-routed MoE beside each layer's dense MLP (`layers.i.moe`): routed experts (0:
    /// none), their width, and how many a block reads (EMBLA_DRAFT_MOEK, default the config's moe_topk, else 3). One
    /// routing decision a block from the mean of its 8 positions' router logits (the router is linear), so the block
    /// reads k experts' weights a layer.
    public let moeE: Int, moeH: Int, moeK: Int
    /// MoE: router logits [8][E], the experts' dgemv slots ([layers][E][2]: fc, proj), the chosen experts' gated hidden.
    let RL, PT, MFC: MTLBuffer
    let pMoeFc, pMoeProj: MTLComputePipelineState
    static let dgSlot = 256
    /// Attention-residual sources before the sublayers': the block input, and (pf_src) the target's anchor state.
    var lead: Int { 1 + (layout.pfSrc ? 1 : 0) }
    /// The path selector walks the top 16 (false: each position's top-1).
    public var useSelector = ProcessInfo.processInfo.environment["EMBLA_DRAFT_GREEDY"] != "1"
    /// Profiling (EMBLA_DRAFT_PROFILE=1): every dependent group of the drafter's dispatches its own timed command
    /// buffer; `profile` sums GPU µs by part over the blocks drafted.
    public var profiling = ProcessInfo.processInfo.environment["EMBLA_DRAFT_PROFILE"] == "1"
    public var profile: [String: Double] = [:]

    let gemv: [MTLComputePipelineState], gemm8: [MTLComputePipelineState]
    /// The drafter's matrices on simdgroup matrices split over K (dgemm8), or dgemv (EMBLA_DRAFT_GEMM=gemv).
    public var kernel = ProcessInfo.processInfo.environment["EMBLA_DRAFT_GEMM"] ?? "gemm8"
    /// dgemm8's simdgroups a threadgroup (the split of K).
    static let gsg = Engine.envMacros("EMBLA_DRAFT")["GSG"] ?? 8
    /// dgemm8's blocks of 8 rows a threadgroup.
    static let drb = Engine.envMacros("EMBLA_DRAFT")["DRB"] ?? 2
    /// Pair adjacent attention positions to share K/V reads and K norms (EMBLA_DRAFT=ATTN2=1).
    static let attn2 = (Engine.envMacros("EMBLA_DRAFT")["ATTN2"] ?? 1) != 0
    /// Fuse the top-k LOG scans (EMBLA_DRAFT=TOPK1=1).
    static let topk1 = (Engine.envMacros("EMBLA_DRAFT")["TOPK1"] ?? 1) != 0
    let pInit, pMix, pConv, pAttn, pRms, pBmix, pRo, pFinal, pTopk, pWalk, pCvt, pConf: MTLComputePipelineState
    let X, src, H, HC, CR, Q, KVA, KV, G, A, Y, FC, XO, XN, Z, R, RQ, RA, HN, LOG, U, TOP, QH, HH, PD: MTLBuffer
    /// The target's final normed state before the anchor (f32 [D]), and the drafted tokens ([7] u32).
    public let PF, draft: MTLBuffer
    /// Per drafted position: the walk's gate [7][256] and score features [7][4], and the confidence c_p ([7] f32).
    let GO, CS: MTLBuffer
    /// The confidence head's terms per drafted position ([7][6]: w_h·rms(h), w_g·g, the 4 scalars).
    public let CZC: MTLBuffer
    public let CONF: MTLBuffer
    let maxSrc = 10

    public struct Mat { public let w: UInt64, s: UInt64, b: UInt64, O: Int, K: Int }

    public init(engine: Engine, url: URL) throws {
        self.engine = engine
        let ctx = engine.ctx
        weights = try SafeTensors(url: url, device: ctx.device)
        W = weights.buffer
        var lay = Layout()
        if let js = weights.metadata["config"], let c = try JSONSerialization.jsonObject(with: Data(js.utf8)) as? [String: Any] {
            if let ls = c["layer_sources"] as? [[String]] { lay.layerSources = ls }
            if let rs = c["ro_ctx_sources"] as? [String] { lay.roSources = rs }
            lay.prevRank = (c["prev_rank"] as? Int) ?? lay.prevRank
            lay.pfSrc = (c["pf_src"] as? Bool) ?? false
            lay.pfHorizon = (c["pf_horizon"] as? Bool) ?? false
            lay.confHead = (c["conf_head"] as? Bool) ?? false
            lay.moeTopK = c["moe_topk"] as? Int
        }
        layout = lay
        let cj = url.deletingPathExtension().appendingPathExtension("conf.json")
        if let d = try? Data(contentsOf: cj), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
           let f = o["positions"] as? [[Double]], f.count == 7, f.allSatisfy({ $0.count == 7 }) {
            confFit = f.map { $0.map(Float.init) }
        }
        layers = lay.layerSources.count
        for (i, ss) in lay.layerSources.enumerated() {
            for s in ss where engine.cacheRegion(s) == nil { throw EngineError.badFile("drafter layer \(i): source \(s) is not a cache of this model") }
        }
        mlp = try weights.tensor("layers.0.fc.weight").shape[0]
        vocabSize = try weights.tensor("draft_vocab").shape[0]
        let src = try Engine.kernelSource("drafter")
        gemv = try (0 ..< 5).map { try ctx.pipeline("dgemv", source: src, macros: ["DEPI": $0, "DNR": 4]) }
        gemm8 = try (0 ..< 5).map { try ctx.pipeline("dgemm8", source: src, macros: ["DEPI": $0, "GSG": Self.gsg, "DRB": Self.drb]) }
        pInit = try ctx.pipeline("d_init", source: src)
        pMix = try ctx.pipeline("d_mix", source: src)
        pConv = try ctx.pipeline("d_conv", source: src)
        pAttn = try ctx.pipeline(Self.attn2 ? "d_attn2" : "d_attn", source: src, macros: ["ATTN2": Self.attn2 ? 1 : 0])
        pRms = try ctx.pipeline("d_rms", source: src)
        pBmix = try ctx.pipeline("d_bmix", source: src)
        pRo = try ctx.pipeline("d_roattn", source: src)
        pFinal = try ctx.pipeline("d_final", source: src)
        pTopk = try ctx.pipeline("d_topk", source: src, macros: ["TOPK1": Self.topk1 ? 1 : 0])
        pWalk = try ctx.pipeline("d_walk", source: src)
        pCvt = try ctx.pipeline("d_cvt", source: src)
        pConf = try ctx.pipeline("d_conf", source: src)
        let d = engine.config.hidden
        func f(_ n: Int) -> MTLBuffer { ctx.buffer(Float.self, count: n) }
        X = f(8 * d); self.src = f((1 + (lay.pfSrc ? 1 : 0) + 2 * lay.layerSources.count) * 8 * d); H = f(8 * d); HC = f(8 * d); CR = f(8 * 256); Q = f(8 * d)
        KVA = f(8 * 256); KV = f(8 * 2560); G = f(8 * 32); A = f(8 * d); Y = f(8 * d); FC = f(8 * mlp)
        XO = f(8 * d); XN = f(8 * d); Z = f(8 * 64); R = f(8 * 64); RQ = f(8 * 256); RA = f(8 * 256); HN = f(8 * d)
        LOG = f(7 * vocabSize); U = f(7 * 16); TOP = ctx.buffer(Int32.self, count: 7 * 16); QH = f(7 * 256); HH = f(7 * 256)
        PD = f(16); PF = f(d); draft = ctx.buffer(UInt32.self, count: 8)
        GO = f(7 * 256); CS = f(7 * 4); CONF = f(8); CZC = f(7 * 6)
        moeE = (try? weights.tensor("layers.0.moe.router.weight").shape[0]) ?? 0
        moeH = moeE > 0 ? try weights.tensor("layers.0.moe.fc.0.weight").shape[0] : 0
        moeK = moeE > 0 ? min(moeE, Int(ProcessInfo.processInfo.environment["EMBLA_DRAFT_MOEK"] ?? "") ?? lay.moeTopK ?? 3) : 0
        guard moeE <= 32 && moeK <= 4 else { throw EngineError.badFile("drafter MoE: \(moeE) experts, \(moeK) a block (kernels: at most 32, 4)") }
        let slotF = Self.dgSlot / 4
        RL = f(8 * max(moeE, 1)); PT = f(layers * max(moeE, 1) * 2 * slotF); MFC = f(max(moeK, 1) * 8 * max(moeH, 1))
        pMoeFc = try ctx.pipeline("d_moe_fc", source: src, macros: ["GSG": Self.gsg, "DRB": Self.drb])
        pMoeProj = try ctx.pipeline("d_moe_proj", source: src, macros: ["GSG": Self.gsg, "DRB": Self.drb])
        // the experts' dgemv params, ready for the kernels to read by the chosen expert's index
        for i in 0 ..< layers where moeE > 0 {
            for e in 0 ..< moeE {
                for (w, name) in ["fc", "proj"].enumerated() {
                    let m = try mat("layers.\(i).moe.\(name).\(e)")
                    let (ldx, ldy) = w == 0 ? (d, moeH) : (moeH, d)
                    var g = DG(w: m.w, s: m.s, b: m.b, O: Int32(m.O), K: Int32(m.K), T: 8, ldx: Int32(ldx), ldy: Int32(ldy),
                               rowmap: 0, cap: 15)
                    memcpy(PT.contents() + ((i * moeE + e) * 2 + w) * Self.dgSlot, &g, MemoryLayout<DG>.size)
                }
            }
        }
    }

    /// Memoized: a block's encoding looks up ~90 matrices.
    private var mats: [String: Mat] = [:], offs: [String: UInt64] = [:]
    public func mat(_ name: String) throws -> Mat {
        if let m = mats[name] { return m }
        let w = try weights.tensor(name + ".weight"), s = try weights.tensor(name + ".scales"), b = try weights.tensor(name + ".biases")
        let m = Mat(w: UInt64(w.offset), s: UInt64(s.offset), b: UInt64(b.offset), O: w.shape[0], K: w.shape[1] * 8)
        mats[name] = m
        return m
    }
    func off(_ name: String) throws -> UInt64 {
        if let o = offs[name] { return o }
        let o = UInt64(try weights.tensor(name).offset)
        offs[name] = o
        return o
    }

    // ------------------------------------------------------------------------------------------- encoding

    struct DG { var w, s, b: UInt64; var O, K, T, ldx, ldy, rowmap: Int32; var cap: Float; var pad: Int32 = 0 }

    public func dgemv(_ enc: DEnc, _ m: Mat, x: MTLBuffer, xOff: Int = 0, ldx: Int, y: MTLBuffer, ldy: Int,
               T: Int, epi: Int = 0, gate: (MTLBuffer, Int)? = nil, rows: (MTLBuffer, Int, Int)? = nil, cap: Float = 15) {
        let O = rows?.2 ?? m.O
        var p = DG(w: m.w, s: m.s, b: m.b, O: Int32(O), K: Int32(m.K), T: Int32(T), ldx: Int32(ldx), ldy: Int32(ldy),
                   rowmap: rows == nil ? 0 : 1, cap: cap)
        enc.setComputePipelineState(kernel == "gemm8" ? gemm8[epi] : gemv[epi])
        enc.setBuffer(W, offset: 0, index: 0)
        enc.setBytes(&p, length: MemoryLayout<DG>.stride, index: 1)
        enc.setBuffer(x, offset: xOff, index: 2)
        enc.setBuffer(y, offset: 0, index: 3)
        enc.setBuffer(rows?.0 ?? W, offset: rows?.1 ?? 0, index: 4)
        enc.setBuffer(gate?.0 ?? W, offset: gate?.1 ?? 0, index: 5)
        dispatchGEMM(enc, O)
    }

    struct DMoe { var tab, dw, ds, db: UInt64; var dK, E, k, H: Int32 }

    func dispatchGEMM(_ enc: DEnc, _ O: Int) {
        if kernel == "gemm8" {
            enc.dispatchThreadgroups(MTLSize(width: (O + 8 * Self.drb - 1) / (8 * Self.drb), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32 * Self.gsg, height: 1, depth: 1))
        } else {
            enc.dispatchThreadgroups(MTLSize(width: (O + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    struct DMix { var qw, qs, qb, gain: UInt64; var N, srcStride: Int32 }
    func mix(_ enc: DEnc, _ name: String, n: Int, out: MTLBuffer) throws {
        let q = try mat(name + ".q")
        var p = DMix(qw: q.w, qs: q.s, qb: q.b, gain: try off(name + ".gain"), N: Int32(n), srcStride: Int32(8 * engine.config.hidden))
        enc.setComputePipelineState(pMix)
        enc.setBuffer(W, offset: 0, index: 0)
        enc.setBytes(&p, length: MemoryLayout<DMix>.stride, index: 1)
        enc.setBuffer(X, offset: 0, index: 2)
        enc.setBuffer(src, offset: 0, index: 3)
        enc.setBuffer(out, offset: 0, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
    }

    /// The two-tap conv `name` on `input` into `out` (with `add`: also X += out).
    func conv(_ enc: DEnc, _ name: String, input: MTLBuffer, out: MTLBuffer, outOff: Int = 0, add: Bool) throws {
        dgemv(enc, try mat(name + ".corr"), x: input, ldx: engine.config.hidden, y: CR, ldy: 256, T: 8)
        enc.memoryBarrier(scope: .buffers)
        var p = (try off(name + ".base"), Int32(add ? 1 : 0), Int32(0))
        enc.setComputePipelineState(pConv)
        enc.setBuffer(W, offset: 0, index: 0)
        enc.setBytes(&p, length: 16, index: 1)
        enc.setBuffer(input, offset: 0, index: 2)
        enc.setBuffer(CR, offset: 0, index: 3)
        enc.setBuffer(out, offset: outOff, index: 4)
        enc.setBuffer(X, offset: 0, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    struct KVSrc { var k: UInt64, v: UInt64; var kind: Int32, head: Int32 }
    struct DAttn {
        var src: (KVSrc, KVSrc, KVSrc, KVSrc, KVSrc, KVSrc, KVSrc, KVSrc, KVSrc, KVSrc)
        var qg, kg, qscale: UInt64
        var Hkv, anchor, maxS, span: Int32
    }

    /// The kv heads of drafter layer i's context, in its kv_blk column order: each source's heads in turn (a full
    /// cache's kv heads, a ring's).
    func sources(_ i: Int) -> [KVSrc] {
        let c = engine.config
        return layout.layerSources[i].flatMap { s -> [KVSrc] in
            let r = engine.cacheRegion(s)!
            return (0 ..< (r.full ? c.kvHeads : c.slidingKVHeads)).map { KVSrc(k: UInt64(r.k), v: UInt64(r.v), kind: r.full ? 0 : 1, head: Int32($0)) }
        }
    }

    /// Encodes the block's forward: anchor token `anchor` at position `pos` (the context is positions
    /// 0 ..< pos), `PF` holding the target's final normed state at pos - 1. Leaves the 7 drafted tokens in
    /// `draft`. The caller has ordered it after the target's work that wrote the caches.
    public func encode(_ enc: DEnc, anchor: Int, pos: Int) throws {
        let d = engine.config.hidden, E = engine
        func barrier() { enc.memoryBarrier(scope: .buffers) }
        enc.label = "init"
        // the block input (and, Embla 1's drafter, the target's anchor state through its rank-12 route)
        let rank = layout.prevRank
        if rank > 0 {
            dgemv(enc, try mat("prev_down"), x: PF, ldx: d, y: PD, ldy: 16, T: 1)
            barrier()
        }
        let (ww, ws, wb) = E.wte
        struct DInit { var a, b, c, d, e, f, g, h: UInt64; var anchor, rank, pfsrc, pad: Int32 }
        let me = try off("mask_emb")
        var ip = DInit(a: ww, b: ws, c: wb, d: me, e: rank > 0 ? try off("prev_up.weight") : me, f: try off("prev_gate"),
                       g: try off("block_pos"), h: layout.pfHorizon ? try off("pf_mod") : me, anchor: Int32(anchor),
                       rank: Int32(rank), pfsrc: layout.pfSrc ? (layout.pfHorizon ? 2 : 1) : 0, pad: 0)
        enc.setComputePipelineState(pInit)
        enc.setBuffer(E.W, offset: 0, index: 0)
        enc.setBuffer(W, offset: 0, index: 1)
        enc.setBytes(&ip, length: MemoryLayout<DInit>.stride, index: 2)
        enc.setBuffer(PD, offset: 0, index: 3)
        enc.setBuffer(X, offset: 0, index: 4)
        enc.setBuffer(src, offset: 0, index: 5)
        enc.setBuffer(PF, offset: 0, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        barrier()
        let slot = 8 * d * 4   // bytes a source
        for i in 0 ..< layers {
            let p = "layers.\(i)."
            enc.label = "mix"
            try mix(enc, p + "mix_a", n: 1 + lead + 2 * i, out: H)
            barrier()
            enc.label = "conv"
            try conv(enc, p + "conv_a", input: H, out: HC, add: false)
            barrier()
            let kvs = sources(i), Hkv = kvs.count
            enc.label = "qkv"
            dgemv(enc, try mat(p + "q"), x: HC, ldx: d, y: Q, ldy: d, T: 8)
            dgemv(enc, try mat(p + "kv_blk_a"), x: HC, ldx: d, y: KVA, ldy: 256, T: 8)
            dgemv(enc, try mat(p + "succ_gate"), x: HC, ldx: d, y: G, ldy: 32, T: 8)
            barrier()
            dgemv(enc, try mat(p + "kv_blk_b"), x: KVA, ldx: 256, y: KV, ldy: 2 * Hkv * 128, T: 8)
            barrier()
            var s = kvs + Array(repeating: kvs[0], count: 10 - Hkv)
            var ap = DAttn(src: (s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9]),
                           qg: try off(p + "q_norm.weight"), kg: try off(p + "k_norm.weight"), qscale: try off(p + "q_scale"),
                           Hkv: Int32(Hkv), anchor: Int32(pos), maxS: Int32(E.maxContext), span: 2)
            s = []
            enc.label = "attn"
            enc.setComputePipelineState(pAttn)
            enc.setBuffer(W, offset: 0, index: 0)
            enc.setBytes(&ap, length: MemoryLayout<DAttn>.stride, index: 1)
            enc.setBuffer(E.cache, offset: 0, index: 2)
            enc.setBuffer(Q, offset: 0, index: 3)
            enc.setBuffer(KV, offset: 0, index: 4)
            enc.setBuffer(G, offset: 0, index: 5)
            enc.setBuffer(A, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: Self.attn2 ? 4 : 8, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: Self.attn2 ? 256 : 512, height: 1, depth: 1))
            barrier()
            enc.label = "oproj"
            dgemv(enc, try mat(p + "o"), x: A, ldx: d, y: Y, ldy: d, T: 8)
            barrier()
            enc.label = "conv"
            try conv(enc, p + "conv_ao", input: Y, out: src, outOff: (lead + 2 * i) * slot, add: true)
            barrier()
            enc.label = "mix"
            try mix(enc, p + "mix_m", n: 2 + lead + 2 * i, out: H)
            barrier()
            enc.label = "conv"
            try conv(enc, p + "conv_m", input: H, out: HC, add: false)
            barrier()
            enc.label = "mlp"
            dgemv(enc, try mat(p + "fc"), x: HC, ldx: d, y: FC, ldy: mlp, T: 8, epi: 1)
            if moeE > 0 {
                // the routed experts (d_moe_fc / d_moe_proj route for themselves from the router's logits); the
                // projection sums the dense proj and the chosen experts' over their concatenated inputs
                dgemv(enc, try mat(p + "moe.router"), x: HC, ldx: d, y: RL, ldy: moeE, T: 8)
                barrier()
                enc.label = "moe"
                let dp = try mat(p + "proj")
                var mp = DMoe(tab: UInt64(i * moeE * 2 * Self.dgSlot), dw: dp.w, ds: dp.s, db: dp.b, dK: Int32(mlp),
                              E: Int32(moeE), k: Int32(moeK), H: Int32(moeH))
                let tg = MTLSize(width: 32 * Self.gsg, height: 1, depth: 1), rows = 8 * Self.drb
                enc.setComputePipelineState(pMoeFc)
                enc.setBuffer(W, offset: 0, index: 0)
                enc.setBytes(&mp, length: MemoryLayout<DMoe>.stride, index: 1)
                enc.setBuffer(HC, offset: 0, index: 2)
                enc.setBuffer(MFC, offset: 0, index: 3)
                enc.setBuffer(RL, offset: 0, index: 4)
                enc.setBuffer(PT, offset: 0, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (moeH + rows - 1) / rows, height: moeK, depth: 1), threadsPerThreadgroup: tg)
                barrier()
                enc.setComputePipelineState(pMoeProj)
                enc.setBuffer(W, offset: 0, index: 0)
                enc.setBytes(&mp, length: MemoryLayout<DMoe>.stride, index: 1)
                enc.setBuffer(FC, offset: 0, index: 2)
                enc.setBuffer(Y, offset: 0, index: 3)
                enc.setBuffer(RL, offset: 0, index: 4)
                enc.setBuffer(PT, offset: 0, index: 5)
                enc.setBuffer(MFC, offset: 0, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: (d + rows - 1) / rows, height: 1, depth: 1), threadsPerThreadgroup: tg)
            } else {
                barrier()
                dgemv(enc, try mat(p + "proj"), x: FC, ldx: mlp, y: Y, ldy: d, T: 8)
            }
            barrier()
            enc.label = "conv"
            try conv(enc, p + "conv_mo", input: Y, out: src, outOff: (lead + 1 + 2 * i) * slot, add: true)
            barrier()
        }
        // the readout
        enc.label = "readout"
        try mix(enc, "mix_out", n: 1 + lead + 2 * layers, out: XO)
        barrier()
        func rms(_ input: MTLBuffer, _ out: MTLBuffer) {
            enc.setComputePipelineState(pRms)
            enc.setBuffer(input, offset: 0, index: 0)
            enc.setBuffer(out, offset: 0, index: 1)
            enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        rms(XO, XN)
        barrier()
        dgemv(enc, try mat("blk_mix.w"), x: XN, ldx: d, y: Z, ldy: 64, T: 8)
        barrier()
        var bias = try off("blk_mix.bias")
        enc.setComputePipelineState(pBmix)
        enc.setBuffer(W, offset: 0, index: 0)
        enc.setBytes(&bias, length: 8, index: 1)
        enc.setBuffer(Z, offset: 0, index: 2)
        enc.setBuffer(R, offset: 0, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        barrier()
        dgemv(enc, try mat("blk_mix.up"), x: R, ldx: 64, y: XO, ldy: d, T: 8, epi: 3, gate: (W, Int(try off("blk_mix.gate"))))
        barrier()
        rms(XO, XN)
        barrier()
        dgemv(enc, try mat("ro_ctx.q"), x: XN, ldx: d, y: RQ, ldy: 256, T: 8)
        barrier()
        let (k24, v24, _) = E.cacheRegion(layout.roSources[0])!
        struct DRo { var k, v, qg, kg: UInt64; var anchor, maxS: Int32 }
        var rp = DRo(k: UInt64(k24), v: UInt64(v24), qg: try off("ro_ctx.q_norm.weight"), kg: try off("ro_ctx.k_norm.weight"),
                     anchor: Int32(pos), maxS: Int32(E.maxContext))
        enc.setComputePipelineState(pRo)
        enc.setBuffer(W, offset: 0, index: 0)
        enc.setBytes(&rp, length: MemoryLayout<DRo>.stride, index: 1)
        enc.setBuffer(E.cache, offset: 0, index: 2)
        enc.setBuffer(RQ, offset: 0, index: 3)
        enc.setBuffer(RA, offset: 0, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 2, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        barrier()
        dgemv(enc, try mat("ro_ctx.o"), x: RA, ldx: 256, y: XO, ldy: d, T: 8, epi: 3, gate: (W, Int(try off("ro_ctx.gate"))))
        barrier()
        var fp = (try off("pf_scale"), try off("pf_gate"))
        enc.setComputePipelineState(pFinal)
        enc.setBuffer(W, offset: 0, index: 0)
        enc.setBytes(&fp, length: 16, index: 1)
        enc.setBuffer(PF, offset: 0, index: 2)
        enc.setBuffer(XO, offset: 0, index: 3)
        enc.setBuffer(HN, offset: 0, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        barrier()
        // the head over the draft vocabulary (the target's lm_head rows), positions 1 .. 7
        enc.label = "head"
        let lm = E.lmHead[0]
        let head = Mat(w: lm.w, s: lm.s, b: lm.b, O: engine.config.vocab, K: d)
        try dgemvTarget(enc, head, x: HN, xOff: d * 4, ldx: d, y: LOG, ldy: vocabSize, T: 7,
                        rows: (W, Int(try off("draft_vocab")), vocabSize))
        dgemv(enc, try mat("selector.Qh"), x: HN, xOff: d * 4, ldx: d, y: QH, ldy: 256, T: 7)
        dgemv(enc, try mat("selector.H"), x: HN, xOff: d * 4, ldx: d, y: HH, ldy: 256, T: 7)
        barrier()
        enc.label = "topk"
        var V = Int32(vocabSize)
        enc.setComputePipelineState(pTopk)
        enc.setBuffer(LOG, offset: 0, index: 0)
        enc.setBytes(&V, length: 4, index: 1)
        enc.setBuffer(U, offset: 0, index: 2)
        enc.setBuffer(TOP, offset: 0, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 7, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
        barrier()
        enc.label = "walk"
        try encodeWalk(enc, anchor: anchor, pos: pos)
        if layout.confHead && useSelector {
            barrier()
            enc.label = "conf"
            var cp = (try off("conf.w_h"), try off("conf.w_g"), try off("conf.w_s"), try off("conf.bias"))
            enc.setComputePipelineState(pConf)
            enc.setBuffer(W, offset: 0, index: 0)
            enc.setBytes(&cp, length: 32, index: 1)
            enc.setBuffer(HN, offset: 0, index: 2)
            enc.setBuffer(GO, offset: 0, index: 3)
            enc.setBuffer(CS, offset: 0, index: 4)
            enc.setBuffer(CONF, offset: 0, index: 5)
            enc.setBuffer(CZC, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 7, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    /// dgemv over the target's weights (the LM head's rows).
    func dgemvTarget(_ enc: DEnc, _ m: Mat, x: MTLBuffer, xOff: Int, ldx: Int, y: MTLBuffer, ldy: Int, T: Int,
                     rows: (MTLBuffer, Int, Int)) throws {
        let O = rows.2
        var p = DG(w: m.w, s: m.s, b: m.b, O: Int32(O), K: Int32(m.K), T: Int32(T), ldx: Int32(ldx), ldy: Int32(ldy), rowmap: 1, cap: 15)
        enc.setComputePipelineState(kernel == "gemm8" ? gemm8[4] : gemv[4])
        enc.setBuffer(engine.W, offset: 0, index: 0)
        enc.setBytes(&p, length: MemoryLayout<DG>.stride, index: 1)
        enc.setBuffer(x, offset: xOff, index: 2)
        enc.setBuffer(y, offset: 0, index: 3)
        enc.setBuffer(rows.0, offset: rows.1, index: 4)
        enc.setBuffer(W, offset: 0, index: 5)
        dispatchGEMM(enc, O)
    }

    func encodeWalk(_ enc: DEnc, anchor: Int, pos: Int) throws {
        func m3(_ n: String) throws -> (UInt64, UInt64, UInt64) { let m = try mat("selector." + n); return (m.w, m.s, m.b) }
        var words: [UInt64] = [try off("sel_atab"), try off("sel_btab"), try off("draft_vocab"), try off("selector.path_pos")]
        for n in ["Qa", "K", "V", "O", "N1", "N2", "O2", "Sg", "Sw", "O3"] {
            let (a, b, c) = try m3(n)
            words += [a, b, c]
        }
        let tail: [Int32] = [Int32(anchor), useSelector ? 0 : 1]
        var bytes = Data()
        words.withUnsafeBytes { bytes.append(contentsOf: $0) }
        tail.withUnsafeBytes { bytes.append(contentsOf: $0) }
        enc.setComputePipelineState(pWalk)
        enc.setBuffer(W, offset: 0, index: 0)
        bytes.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        enc.setBuffer(U, offset: 0, index: 2)
        enc.setBuffer(TOP, offset: 0, index: 3)
        enc.setBuffer(QH, offset: 0, index: 4)
        enc.setBuffer(HH, offset: 0, index: 5)
        enc.setBuffer(draft, offset: 0, index: 6)
        // the drafted ids also go straight into the engine's tokens after the anchor, where the verification
        // chunk's embedding reads them (no CPU in between)
        enc.setBuffer(engine.tokens, offset: (pos + 1) * 4, index: 7)
        enc.setBuffer(GO, offset: 0, index: 8)
        enc.setBuffer(CS, offset: 0, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
    }

    /// The drafted tokens of the last block.
    public var drafted: [Int] {
        let p = draft.contents().assumingMemoryBound(to: UInt32.self)
        return (0 ..< 7).map { Int(p[$0]) }
    }

    /// The last block's confidence terms ([7][6]), for a refit.
    public var confTerms: [[Float]] {
        let z = CZC.contents().assumingMemoryBound(to: Float.self)
        return (0 ..< 7).map { k in (0 ..< 6).map { z[k * 6 + $0] } }
    }

    /// The last block's confidences (conf_head): per drafted position the probability the target accepts it given
    /// every earlier draft accepted; nil without the head (or with the top-1 walk).
    public var confidences: [Float]? {
        guard layout.confHead && useSelector else { return nil }
        let p = CONF.contents().assumingMemoryBound(to: Float.self)
        if let fit = confFit {
            let z = CZC.contents().assumingMemoryBound(to: Float.self)
            return (0 ..< 7).map { k in
                var v = fit[k][6]
                for j in 0 ..< 6 { v += fit[k][j] * z[k * 6 + j] }
                return 1 / (1 + exp(-v))
            }
        }
        return (0 ..< 7).map { p[$0] }
    }
}

/// The drafter's compute encoder: one encoder with memory barriers, or while profiling a command buffer per
/// dependent group of dispatches, each timed (GPU µs by label).
public final class DEnc {
    let queue: MTLCommandQueue
    public private(set) var cb: MTLCommandBuffer
    private(set) var e: MTLComputeCommandEncoder
    let profiling: Bool
    var label = "other"
    public private(set) var times: [String: Double] = [:]

    /// Wraps an existing encoder (benchmarks).
    public init(_ enc: MTLComputeCommandEncoder) {
        e = enc
        profiling = false
        queue = enc.device.makeCommandQueue()!
        cb = queue.makeCommandBuffer()!
    }

    public init(_ cb: MTLCommandBuffer, queue: MTLCommandQueue, profiling: Bool = false) {
        self.cb = cb
        self.queue = queue
        self.profiling = profiling
        e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    }
    func setComputePipelineState(_ p: MTLComputePipelineState) { e.setComputePipelineState(p) }
    func setBuffer(_ b: MTLBuffer?, offset: Int, index: Int) { e.setBuffer(b, offset: offset, index: index) }
    func setBytes(_ p: UnsafeRawPointer, length: Int, index: Int) { e.setBytes(p, length: length, index: index) }
    func dispatchThreadgroups(_ g: MTLSize, threadsPerThreadgroup t: MTLSize) { e.dispatchThreadgroups(g, threadsPerThreadgroup: t) }
    func dispatchThreads(_ g: MTLSize, threadsPerThreadgroup t: MTLSize) { e.dispatchThreads(g, threadsPerThreadgroup: t) }
    func memoryBarrier(scope: MTLBarrierScope) {
        guard profiling else { e.memoryBarrier(scope: scope); return }
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        times[label, default: 0] += (cb.gpuEndTime - cb.gpuStartTime) * 1e6
        cb = queue.makeCommandBuffer()!
        e = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    }
    /// Ends the encoding (the caller commits `cb`; profiling: it is committed and timed here).
    public func end() {
        e.endEncoding()
        if profiling {
            cb.commit()
            cb.waitUntilCompleted()
            times[label, default: 0] += (cb.gpuEndTime - cb.gpuStartTime) * 1e6
        }
    }
}
