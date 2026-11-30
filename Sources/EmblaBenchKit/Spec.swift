import EmblaMetal
import Metal
import Foundation

/// `embla-bench spec <model dir> <drafter.safetensors> <prompts> [new tokens] [reps]`: speculative decoding
/// with the DFlash block drafter against plain greedy decoding, on each prompt of `prompts` (comma-separated:
/// a file of token ids, or `random:<n>:<seed>` for n uniformly random ids). Per prompt: the baseline's decode
/// tok/s and GPU ms a step; speculative tok/s, the mean accepted length tau (tokens a block: accepted drafts + 1),
/// the acceptance rate at each draft position, the drafter's and the verification's GPU / wall ms a block, and
/// how many of the new tokens match the baseline's. EMBLA_DRAFT_GREEDY=1: the drafter's top-1 per position
/// instead of the path selector's walk.
func runSpec(_ args: [String]) throws {
    let count = args.count > 3 ? Int(args[3])! : 128
    let reps = args.count > 4 ? Int(args[4])! : 3
    /// Seconds idle before each run (EMBLA_SPEC_COOL).
    let cool = Double(ProcessInfo.processInfo.environment["EMBLA_SPEC_COOL"] ?? "") ?? 0
    let t0 = Date()
    let engine = try Engine(modelDirectory: URL(fileURLWithPath: args[0]), maxContext: 4096)
    engine.prefixCaching = false
    let drafter = try Drafter(engine: engine, url: URL(fileURLWithPath: args[1]))
    if let tw = ProcessInfo.processInfo.environment["EMBLA_VERIFY_TWICE"] { engine.prefillTwice = Set(tw.split(separator: ",").map(String.init)) }
    print(String(format: "engine + drafter ready in %.2f s (drafter: %d layers, MLP %d, draft vocab %d, %@)",
                 Date().timeIntervalSince(t0), drafter.layers, drafter.mlp, drafter.vocabSize,
                 drafter.useSelector ? "path selector" : "top-1"))
    func med(_ v: [Double]) -> Double { v.isEmpty ? 0 : v.sorted()[v.count / 2] }
    var all: [(String, Double, Double, Double)] = []
    // prompts: '+'- or ','-separated; a directory stands for its .txt files; EMBLA_SPEC_EXTRA adds more (e.g. random:300:1)
    var specs: [String] = []
    for item in (args[2] + "+" + (ProcessInfo.processInfo.environment["EMBLA_SPEC_EXTRA"] ?? "")).split(whereSeparator: { $0 == "+" || $0 == "," }).map(String.init) {
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: item, isDirectory: &isDir), isDir.boolValue {
            specs += try FileManager.default.contentsOfDirectory(atPath: item).filter { $0.hasSuffix(".txt") }.sorted().map { item + "/" + $0 }
        } else {
            specs.append(item)
        }
    }
    for spec in specs {
        var prompt: [Int]
        if spec.hasPrefix("random:") {
            let p = spec.split(separator: ":")
            var g = UInt64(p.count > 2 ? Int(p[2])! : 1) &* 0x9E3779B97F4A7C15
            prompt = (0 ..< Int(p[1])!).map { _ in g = g &* 6364136223846793005 &+ 1442695040888963407; return Int(g >> 33) % 65000 + 100 }
        } else {
            prompt = try String(contentsOfFile: spec, encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
        }
        let name = (spec as NSString).lastPathComponent
        let n = min(count, engine.maxContext - prompt.count - 8)
        // alternated: a baseline run then a speculative one, each after `cool` seconds idle and with the
        // thermal state noted (a warm phone throttles: compare runs made at the same state)
        var base: (tokens: [Int], wallPerToken: Double, gpuPerStep: Double) = ([], 0, 0)
        var baseRate: [Double] = [], rates: [Double] = [], thermal: [String] = []
        var last: ([Int], SpecStats)? = nil
        func state() -> String { ["nominal", "fair", "serious", "critical"][ProcessInfo.processInfo.thermalState.rawValue] }
        for rep in 0 ... reps {
            if cool > 0 && rep > 0 { usleep(UInt32(cool * 1e6)) }
            let t0 = state()
            base = engine.generate(prompt: prompt, count: n)
            if cool > 0 { usleep(UInt32(cool * 1e6)) }
            let t1 = state()
            let r = try engine.generateSpeculative(prompt: prompt, count: n, drafter: drafter)
            if rep > 0 {
                baseRate.append(1 / base.wallPerToken)
                rates.append(Double(r.stats.made) / r.stats.wall)
                thermal.append(t0 == t1 ? t0 : t0 + "/" + t1)
            }
            last = r
        }
        let (toks, st) = last!
        if ProcessInfo.processInfo.environment["EMBLA_VERIFY_CHECK"] == "1" {
            // teacher-forced: the greedy continuation's own tokens verified in chunks, below and past the sparse
            // layers' selection (keys = position + 1)
            let g = engine.generate(prompt: prompt, count: n)
            let r = engine.checkVerify(prompt + g.tokens, from: prompt.count)
            let lim = engine.config.sparseTopK + engine.config.sparseRecent
            let lo = r.filter { $0.pos + 1 <= lim }, hi = r.filter { $0.pos + 1 > lim }
            print("  teacher-forced verification: \(lo.filter(\.agrees).count) of \(lo.count) picks agree up to \(lim) keys, \(hi.filter(\.agrees).count) of \(hi.count) past them; disagreeing at \(r.filter { !$0.agrees }.map(\.pos).prefix(12))")
        }
        let es = engine.expertStats
        if es.0 > 0 {
            print(String(format: "  experts: %.1f live neurons of 64 a slice, %.2f entries an expert tile (over %d slices)",
                         Double(es.1) / Double(es.0), Double(es.2) / Double(es.0), es.0))
        }
        if let pt = ProcessInfo.processInfo.environment["EMBLA_VERIFY_PROFILE"], let T = Int(pt) {
            let r = try engine.profileVerify(T: T)
            print(String(format: "  verify chunk of %d, profiled: %.0f µs inside encoders, %.0f µs between them", T, r.total, r.gaps))
            for (k, v) in r.parts { print(String(format: "    %-12@ %7.1f µs", k as NSString, v)) }
        }
        if ProcessInfo.processInfo.environment["EMBLA_VERIFY_SWEEP"] == "1" {
            let sizes = (ProcessInfo.processInfo.environment["EMBLA_VERIFY_SIZES"] ?? "1,2,4,8").split(separator: ",").map { Int($0)! }
            for (T, ms, nt) in engine.timeVerify(sizes: sizes) {
                print(String(format: "  verify chunk of %d: GPU %.2f ms, last layer's routed experts %d", T, ms, nt))
            }
        }
        var same = 0
        while same < min(toks.count, base.tokens.count) && toks[same] == base.tokens[same] { same += 1 }
        let br = med(baseRate), sr = med(rates)
        print(String(format: "%@: %d prompt + %d new | baseline %.1f tok/s (GPU %.2f ms a step) | speculative %.1f tok/s (%.2fx), tau %.2f over %d blocks | draft GPU %.2f ms (wall %.2f), verify GPU %.2f ms (wall %.2f) a block | same as baseline: %d of %d",
                     name, prompt.count, n, br, base.gpuPerStep * 1e3, sr, sr / br, st.tau, st.blocks,
                     med(st.draftGPU) * 1e3, med(st.draftWall) * 1e3, med(st.verifyGPU) * 1e3, med(st.verifyWall) * 1e3, same, n))
        print("  thermal state at the timed runs: " + thermal.joined(separator: ", ") + " | per run: baseline " + baseRate.map { String(format: "%.1f", $0) }.joined(separator: " ") + ", speculative " + rates.map { String(format: "%.1f", $0) }.joined(separator: " "))
        if st.decodeSteps > 0 { print(String(format: "  adaptive: %d of %d tokens by decode steps (%d fallbacks), %.2f ms a step", st.decodeSteps, n, st.fallbacks, st.decodeWall / Double(st.decodeSteps) * 1e3)) }
        if st.timelineBlocks > 0 {
            let order = ["encode draft", "draft GPU", "wake", "encode rest", "rows+signal", "layer0 GPU", "rest GPU", "after", "block"]
            print("  a block's timeline (ms): " + order.map { String(format: "%@ %.2f", $0, (st.timeline[$0] ?? 0) / Double(st.timelineBlocks) * 1e3) }.joined(separator: ", "))
            let blocks = (st.timeline["block"] ?? 0)
            print(String(format: "  time: blocks %.0f ms, decode steps %.0f ms, other %.0f ms of %.0f ms", blocks * 1e3, st.decodeWall * 1e3,
                         (st.wall - blocks - st.decodeWall) * 1e3, st.wall * 1e3))
        }
        print("  acceptance by draft position: " + (0 ..< 7).map { String(format: "%d:%.2f", $0 + 1, st.reached[$0] == 0 ? 0 : Double(st.hit[$0]) / Double(st.reached[$0])) }.joined(separator: " "))
        print("  accepted drafts a block: " + (0 ... 7).map { k in "\(k):\(st.accepted.filter { $0 == k }.count)" }.joined(separator: " "))
        if !st.verified.isEmpty {
            let mv = Double(st.verified.reduce(0, +)) / Double(st.verified.count)
            // over the blocks that verified a chunk (a block that ran its anchor as a decode step has no accepted count)
            let chunkEx = zip(st.verified, st.expected).filter { $0.0 > 0 }.map(\.1)
            let ex = chunkEx.reduce(0, +) / Double(max(1, chunkEx.count))
            print(String(format: "  scheduled: %.2f drafts verified a block (", mv) + (0 ... 7).map { k in "\(k):\(st.verified.filter { $0 == k }.count)" }.joined(separator: " ")
                  + String(format: "), tokens a block expected %.2f, got %.2f; %d blocks as a decode step, %d tails encoded ahead", ex, 1 + Double(st.accepted.reduce(0, +)) / Double(st.accepted.count), st.zeroDraft, st.preHit))
            print("  chunk ms by tokens (calibrated): " + engine.verifyCost.enumerated().dropFirst().map { String(format: "%d:%.2f", $0.offset, $0.element * 1e3) }.joined(separator: " "))
            for (name, t) in engine.verifyTables.sorted(by: { $0.key < $1.key }) {
                print("    \(name): " + t.enumerated().map { String(format: "%d:%.2f", $0.offset + 1, $0.element * 1e3) }.joined(separator: " "))
            }
        }
        print("  first new tokens: " + toks.prefix(24).map(String.init).joined(separator: " "))
        if drafter.profiling {
            let total = drafter.profile.values.reduce(0, +)
            let blocks = Double(max(1, (reps + 1) * st.blocks))
            print(String(format: "  drafter profile (GPU µs a block, a command buffer per stage): total %.0f", total / blocks))
            for (k, v) in drafter.profile.sorted(by: { $0.value > $1.value }) { print(String(format: "    %-8@ %7.1f", k as NSString, v / blocks)) }
            drafter.profile = [:]
        }
        all.append((name, st.tau, br, sr))
    }
    if all.count > 1 {
        print(String(format: "mean over %d prompts: tau %.2f, baseline %.1f tok/s, speculative %.1f tok/s",
                     all.count, all.map(\.1).reduce(0, +) / Double(all.count), all.map(\.2).reduce(0, +) / Double(all.count),
                     all.map(\.3).reduce(0, +) / Double(all.count)))
    }
}

/// `embla-bench dgemm <model dir> <drafter.safetensors>`: the drafter's matrices at 8 tokens through each GEMM
/// kernel: dgemv (drafter.metal), the simdgroup-matrix GEMM and the neural accelerators' (32 and 64 token
/// tiles), GPU µs per call, chained over the drafter's 4 layers so the weights come from memory.
func runDGEMM(_ args: [String]) throws {
    let engine = try Engine(modelDirectory: URL(fileURLWithPath: args[0]), maxContext: 4096)
    let dr = try Drafter(engine: engine, url: URL(fileURLWithPath: args[1]))
    let ctx = engine.ctx
    let shapes: [(String, [String])] = [
        ("q 2048x2048", (0 ..< 4).map { "layers.\($0).q" }), ("o 2048x2048", (0 ..< 4).map { "layers.\($0).o" }),
        ("fc 1600x2048", (0 ..< 4).map { "layers.\($0).fc" }), ("proj 2048x1600", (0 ..< 4).map { "layers.\($0).proj" }),
        ("corr 256x2048", (0 ..< 4).map { "layers.\($0).conv_a.corr" }), ("kv_b 2560x256", (1 ..< 4).map { "layers.\($0).kv_blk_b" }),
    ]
    let xf = ctx.buffer([Float](repeating: 0.01, count: 8 * 2048)), xb = ctx.buffer([UInt16](repeating: BF16.bits(0.01), count: 32 * 2048))
    let y = ctx.buffer(Float.self, count: 64 * 4096)
    let nax = try ctx.pipeline("gemm_nax", source: "#define NT bfloat\n" + (try Engine.naxSource("gemm_nax")), macros: ["EPI": 4])
    let nax32 = try ctx.pipeline("gemm_nax", source: "#define NT bfloat\n" + (try Engine.naxSource("gemm_nax")), macros: ["EPI": 4, "NBM": 32])
    let simd = try ctx.pipeline("gemm", source: try Engine.kernelSource("gemm"), macros: ["EPI": 4, "BM": 16])
    let naxk4 = try ctx.pipeline("gemm_nax", source: "#define NT bfloat\n" + (try Engine.naxSource("gemm_nax")), macros: ["EPI": 4, "NBM": 32, "KSPLIT": 4])
    let naxk8 = try ctx.pipeline("gemm_nax", source: "#define NT bfloat\n" + (try Engine.naxSource("gemm_nax")), macros: ["EPI": 4, "NBM": 32, "KSPLIT": 8])
    let naxk16 = try ctx.pipeline("gemm_nax", source: "#define NT bfloat\n" + (try Engine.naxSource("gemm_nax")), macros: ["EPI": 4, "NBM": 32, "KSPLIT": 16])
    struct GP { var T, O, ldx, ldy, K, p0, p1, p2: Int32; var ew = SIMD3<UInt64>(0, 0, 0) }
    for (name, mats) in shapes {
        let ms = try mats.map { try dr.mat($0) }
        let m0 = ms[0]
        let bytes = Double(m0.O * m0.K / 2 + m0.O * m0.K / 16)
        var line = String(format: "%-16@ ideal %6.1f µs |", name as NSString, bytes / (bandwidth * 1e3))
        for k in ["gemv", "gemm8"] {
            dr.kernel = k
            let a = gpuMicros(ctx, n: 64) { enc, i in
                let m = ms[i % ms.count]
                let e = DEnc(enc)
                dr.dgemv(e, m, x: xf, ldx: m.K, y: y, ldy: m.O, T: 8)
            }
            line += String(format: " %@ %7.1f", k, a)
        }
        for (label, pipe, _, tn) in [("simd16", simd, 16, 64), ("nax32", nax32, 32, 128), ("nax64", nax, 64, 64),
                                      ("nax32k4", naxk4, 32, 128), ("nax32k8", naxk8, 32, 128), ("nax32k16", naxk16, 32, 128)] {
            let us = gpuMicros(ctx, n: 64) { enc, i in
                let m = ms[i % ms.count]
                enc.setComputePipelineState(pipe)
                enc.setBuffer(dr.weights.buffer, offset: 0, index: 0)
                var wo = SIMD3<UInt64>(m.w, m.s, m.b)
                enc.setBytes(&wo, length: 32, index: 1)
                enc.setBuffer(xb, offset: 0, index: 2)
                enc.setBuffer(y, offset: 0, index: 3)
                var p = GP(T: 8, O: Int32(m.O), ldx: Int32(m.K), ldy: Int32(m.O), K: Int32(m.K), p0: 0, p1: 0, p2: 0)
                enc.setBytes(&p, length: MemoryLayout<GP>.stride, index: 4)
                enc.setBuffer(y, offset: 0, index: 5)
                enc.setBuffer(y, offset: 0, index: 6)
                enc.setBuffer(y, offset: 0, index: 7)
                let ks = label.hasSuffix("k4") ? 4 : label.hasSuffix("k8") ? 8 : label.hasSuffix("k16") ? 16 : 1
                enc.dispatchThreadgroups(MTLSize(width: (m.O + tn - 1) / tn, height: ks, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: label == "simd16" ? 256 : 128, height: 1, depth: 1))
            }
            line += String(format: " %@ %7.1f", label, us)
        }
        print(line)
    }
}

/// `embla-bench draftcheck <model dir> <drafter.safetensors> <sequences file> [max sequences]`: the drafter teacher-
/// forced over token sequences (a line each: prompt length, a thinking flag, then the prompt's and the generation's
/// ids), anchors in the generations, as offline validation scores it: tau (1 + the expected run of agreeing drafts),
/// the agreement at each draft position given the earlier ones, and (a confidence head) its predicted conditional
/// acceptance and expected tokens against the measured ones.
func runDraftCheck(_ args: [String]) throws {
    let engine = try Engine(modelDirectory: URL(fileURLWithPath: args[0]), maxContext: 4096)
    engine.prefixCaching = false
    let drafter = try Drafter(engine: engine, url: URL(fileURLWithPath: args[1]))
    let lines = try String(contentsOfFile: args[2], encoding: .utf8).split(separator: "\n")
    let maxN = args.count > 3 ? Int(args[3])! : lines.count
    var groups: [String: [(hits: [Bool], conf: [Float], terms: [[Float]])]] = [:]
    var perSeq: [[(hits: [Bool], conf: [Float], terms: [[Float]])]] = []
    for line in lines.prefix(maxN) {
        let v = line.split(separator: " ").map { Int($0)! }
        var seq = Array(v[2...])
        // EMBLA_DRAFTCHECK_GREEDY=1: the target's own greedy continuation of the prompt (as long as the given one) in
        // place of the given generation, so the walk's path is the labels' context (a sampled generation is not)
        if ProcessInfo.processInfo.environment["EMBLA_DRAFTCHECK_GREEDY"] == "1" {
            // EMBLA_DRAFTCHECK_NEW: the continuation's length (default: the given generation's)
            let prompt = Array(seq.prefix(v[0]))
            let n = Int(ProcessInfo.processInfo.environment["EMBLA_DRAFTCHECK_NEW"] ?? "") ?? (seq.count - v[0])
            seq = prompt + engine.generate(prompt: prompt, count: n).tokens
        }
        let r = try engine.teacherForcedDraft(seq, from: v[0], drafter: drafter)
        groups[v[1] == 1 ? "thinking" : "no thinking", default: []] += r
        groups["all", default: []] += r
        perSeq.append(r)
    }
    if let out = ProcessInfo.processInfo.environment["EMBLA_CONF_REFIT"], perSeq.count >= 3 {
        try refitConfidence(perSeq, out: out, current: drafter)
    }
    for name in ["all", "thinking", "no thinking"] {
        guard let r = groups[name], !r.isEmpty else { continue }
        var tau = 0.0, reach = [Double](repeating: 0, count: 7), hit = [Double](repeating: 0, count: 7)
        var cm = [Double](repeating: 0, count: 7), ex = 0.0
        for (h, c, _) in r {
            var run = 1.0
            for k in 0 ..< 7 {
                if run > 0 { reach[k] += 1; if h[k] { hit[k] += 1 }; if !c.isEmpty { cm[k] += Double(c[k]) } }
                run *= h[k] ? 1 : 0
                tau += run
            }
            if !c.isEmpty { var a = 1.0; for k in 0 ..< 7 { a *= Double(c[k]); ex += a } }
        }
        let n = Double(r.count)
        print(String(format: "%@: %d anchors, tau %.3f, agree1 %.3f", name, r.count, 1 + tau / n, hit[0] / max(1, reach[0])))
        print("  conditional acceptance by position: " + (0 ..< 7).map { String(format: "%.3f", hit[$0] / max(1, reach[$0])) }.joined(separator: " "))
        if r.first!.conf.count == 7 {
            print("  confidence (mean, same draws):      " + (0 ..< 7).map { String(format: "%.3f", cm[$0] / max(1, reach[$0])) }.joined(separator: " "))
            print(String(format: "  tokens a block: expected by the confidences %.3f, measured %.3f", 1 + ex / n, 1 + tau / n))
        }
    }
}

/// The confidence head's per-position refit: for drafted position k, a logistic regression over its terms (w_h·rms(h),
/// w_g·g, the 4 scalars, a bias) on the anchors whose earlier drafts all agreed, by IRLS (Newton steps, a little L2).
/// Fitted on two thirds of the sequences and scored on the rest (tokens a block expected against measured, and the
/// expected run's error per anchor), then refitted on all of them and written with the scores.
func refitConfidence(_ seqs: [[(hits: [Bool], conf: [Float], terms: [[Float]])]], out: String, current: Drafter) throws {
    // the trained head as the start: 1 on the two projections, its scalar weights, its bias
    let ws = try current.weights.tensor("conf.w_s"), wb = try current.weights.tensor("conf.bias")
    let wsv = (0 ..< 4).map { Double(current.weights.buffer.contents().load(fromByteOffset: ws.offset + 4 * $0, as: Float.self)) }
    let wbv = (0 ..< 8).map { Double(current.weights.buffer.contents().load(fromByteOffset: wb.offset + 4 * $0, as: Float.self)) }
    func fit(_ data: [(hits: [Bool], conf: [Float], terms: [[Float]])]) -> [[Double]] {
        (0 ..< 7).map { k -> [Double] in
            var X: [[Double]] = [], y: [Double] = []
            for r in data where (0 ..< k).allSatisfy({ r.hits[$0] }) {
                X.append(r.terms[k].map(Double.init) + [1]); y.append(r.hits[k] ? 1 : 0)
            }
            let n = 7
            var w = [1, 1] + wsv + [wbv[k + 1]]
            let lam = 1e-2 * Double(max(1, X.count)) / 1000
            func loss(_ w: [Double]) -> Double {
                var l = 0.0
                for (x, t) in zip(X, y) {
                    var z = 0.0
                    for j in 0 ..< n { z += w[j] * x[j] }
                    l += t > 0.5 ? log(1 + exp(-z)) : log(1 + exp(z))
                }
                return l + 0.5 * lam * w.reduce(0) { $0 + $1 * $1 }
            }
            var cur = loss(w)
            for _ in 0 ..< 30 {
                var g = [Double](repeating: 0, count: n), H = [[Double]](repeating: [Double](repeating: 0, count: n), count: n)
                for (x, t) in zip(X, y) {
                    var z = 0.0
                    for j in 0 ..< n { z += w[j] * x[j] }
                    let p = 1 / (1 + exp(-z)), s = max(p * (1 - p), 1e-6)
                    for j in 0 ..< n { g[j] += (p - t) * x[j]; for l in 0 ..< n { H[j][l] += s * x[j] * x[l] } }
                }
                for j in 0 ..< n { g[j] += lam * w[j]; H[j][j] += lam }
                // solve H d = g (Gaussian elimination, n = 7)
                var A = H, b = g
                for c in 0 ..< n {
                    let piv = (c ..< n).max { abs(A[$0][c]) < abs(A[$1][c]) }!
                    A.swapAt(c, piv); b.swapAt(c, piv)
                    for r2 in c + 1 ..< n { let f = A[r2][c] / A[c][c]; for l in c ..< n { A[r2][l] -= f * A[c][l] }; b[r2] -= f * b[c] }
                }
                var d = [Double](repeating: 0, count: n)
                for c in stride(from: n - 1, through: 0, by: -1) { var v = b[c]; for l in c + 1 ..< n { v -= A[c][l] * d[l] }; d[c] = v / A[c][c] }
                // damped: halve the step until the loss goes down (plain Newton steps diverge on some positions)
                var t = 1.0, moved = false
                while t > 1e-4 {
                    let cand = (0 ..< n).map { w[$0] - t * d[$0] }
                    let l = loss(cand)
                    if l.isFinite && l < cur { w = cand; cur = l; moved = true; break }
                    t *= 0.5
                }
                if !moved { break }
            }
            return w
        }
    }
    func score(_ data: [(hits: [Bool], conf: [Float], terms: [[Float]])], _ w: [[Double]]?) -> (Double, Double, Double) {
        var ex = 0.0, got = 0.0, err = 0.0
        for r in data {
            var a = 1.0, e = 0.0, run = 1.0, g = 0.0
            for k in 0 ..< 7 {
                let c: Double
                if let w { var z = w[k][6]; for j in 0 ..< 6 { z += w[k][j] * Double(r.terms[k][j]) }; c = 1 / (1 + exp(-z)) } else { c = Double(r.conf[k]) }
                a *= c; e += a
                run *= r.hits[k] ? 1 : 0; g += run
            }
            ex += e; got += g; err += abs(e - g)
        }
        let n = Double(data.count)
        return (1 + ex / n, 1 + got / n, err / n)
    }
    let cut = seqs.count * 2 / 3
    let train = Array(seqs[..<cut].joined()), hold = Array(seqs[cut...].joined())
    let w = fit(train)
    let (e0, g0, d0) = score(hold, nil), (e1, g1, d1) = score(hold, w)
    print(String(format: "  refit, held out (%d anchors): tokens a block expected %.3f -> %.3f, measured %.3f; |expected - run| a block %.3f -> %.3f",
                 hold.count, e0, e1, g0, d0, d1))
    _ = g1
    let all = fit(Array(seqs.joined()))
    let js = try JSONSerialization.data(withJSONObject: ["positions": all, "anchors": seqs.reduce(0) { $0 + $1.count },
        "terms": ["w_h·rms(h)", "w_g·g", "max log p_sel", "entropy", "u_0", "u_0 - u_1", "bias"],
        "held_out": ["expected_before": e0, "expected_after": e1, "measured": g0, "abs_err_before": d0, "abs_err_after": d1]],
        options: [.prettyPrinted])
    try js.write(to: URL(fileURLWithPath: out))
}
