import Foundation
import Metal
import QuartzCore

/// What one speculative generation did.
public struct SpecStats: Sendable {
    /// Blocks drafted and verified.
    public var blocks = 0
    /// Drafted tokens the target accepted, per block (0 ... 7).
    public var accepted: [Int] = []
    /// GPU seconds per block: the drafter's forward, the target's verification chunk.
    public var draftGPU: [Double] = [], verifyGPU: [Double] = []
    /// Wall seconds per block: the drafter's (encode to done), the verification's (tokens handed over to
    /// its picks read, the CPU's engram reads included).
    public var draftWall: [Double] = [], verifyWall: [Double] = []
    /// Wall seconds from the first new token to the last.
    public var wall = 0.0
    /// Seconds of the prompt (its prefill and its last token's verification).
    public var prompt = 0.0
    /// Tokens made after the first.
    public var made = 0
    /// Per draft position (1 ... 7): blocks that reached it, and accepted it.
    public var reached = [Int](repeating: 0, count: 7), hit = [Int](repeating: 0, count: 7)

    /// Scheduled blocks (a confidence head): drafts verified per block, and the tokens the confidences expected.
    public var verified: [Int] = [], expected: [Double] = []
    /// Scheduled blocks that verified no draft (the anchor ran as a decode step), and blocks whose tail was encoded ahead.
    public var zeroDraft = 0, preHit = 0
    /// Pipelined blocks' timeline, seconds summed over the blocks (host clock; the GPU's times are on it too):
    /// "encode draft" (CPU), "draft GPU", "wake" (draft done -> CPU awake), "encode rest" (CPU, after the decision),
    /// "rows+signal" (engram rows read, the chunk released), "layer0 GPU" (the chunk's first buffer), "rest GPU" (from
    /// the release to the chunk's end), "after" (chunk done -> the block's tokens handed over), "block" (the whole).
    public var timeline: [String: Double] = [:], timelineBlocks = 0

    /// Tokens made by plain decode steps (the adaptive fallback), and how many times it fell back.
    public var decodeSteps = 0, fallbacks = 0
    /// Wall seconds of those decode steps.
    public var decodeWall = 0.0

    public var tau: Double { blocks == 0 ? 0 : 1 + Double(accepted.reduce(0, +)) / Double(blocks) }
}

extension Engine {
    /// Drafted tokens a block that the target verifies (EMBLA_SPEC_K, 1 ... 7; default 7): fewer make a cheaper
    /// chunk (fewer distinct routed experts) and fewer tokens a block.
    static let specK = min(7, max(1, Int(ProcessInfo.processInfo.environment["EMBLA_SPEC_K"] ?? "") ?? 7))
    /// Fall back to decode steps while speculation is slower than them (EMBLA_SPEC_ADAPT=0: always speculate):
    /// decided after every block from running estimates; a fallback runs this many steps (EMBLA_SPEC_ADAPT_STEPS),
    /// doubled after each probe block that still loses, up to adaptMax.
    static let adapt = ProcessInfo.processInfo.environment["EMBLA_SPEC_ADAPT"] != "0"
    static let adaptSteps = Int(ProcessInfo.processInfo.environment["EMBLA_SPEC_ADAPT_STEPS"] ?? "") ?? 8
    /// Blocks before the first fallback (a reply's first blocks are often its worst; EMBLA_SPEC_ADAPT_MIN).
    static let adaptMin = Int(ProcessInfo.processInfo.environment["EMBLA_SPEC_ADAPT_MIN"] ?? "") ?? 2
    static let adaptMax = 256
    /// The tokens a block expected before any is measured (the drafter's validation tau is about 4.3), and how
    /// much each block moves the running estimate (EMBLA_SPEC_ADAPT_RATE).
    static let tauPrior = 4.0
    static let adaptRate = Double(ProcessInfo.processInfo.environment["EMBLA_SPEC_ADAPT_RATE"] ?? "") ?? 0.35
    /// Confidence-scheduled verification (EMBLA_SPEC_SCHED=0: off): with a drafter that has a confidence head, each
    /// block verifies the drafts that maximise the block's expected tokens a second, E(L) / (draft + chunk(L + 1)),
    /// E(L) = 1 + Σ_{k ≤ L} c_1 ⋯ c_k, from chunk costs measured on the device (`calibrateVerify`): a chunk's cost grows
    /// with its tokens (each verified token's routed experts), so an unlikely tail is not verified; with no draft worth
    /// a chunk the anchor runs as a decode step.
    static let specSched = ProcessInfo.processInfo.environment["EMBLA_SPEC_SCHED"] != "0"
    /// Scheduled blocks: verification tails encoded ahead while the GPU drafts (EMBLA_SPEC_PRE, default 3; 0: encode
    /// the chosen one after the decision), for the lengths chosen most often lately.
    static let specPre = Int(ProcessInfo.processInfo.environment["EMBLA_SPEC_PRE"] ?? "") ?? 3

    /// Measures `verifyCost` (a verification chunk of 1 ... 8 tokens at the current position; the caches after it
    /// are overwritten): once an engine, on the first scheduled generation.
    public func calibrateVerify(reps: Int = 3) {
        // every length with each of its kernel choices: the dense 2048-input matrices as GEMVs or on simdgroup matrices,
        // the shared expert fused (sparse down over the chunk's live neurons) or as two GEMMs; the fastest is that
        // length's from here on (EMBLA_PREFILL=SHARED8T=.. / GV=..: that choice fixed)
        let pf = prefiller, env = Engine.envMacros("EMBLA_PREFILL")
        let sharedOpts = env["SHARED8T"] == nil ? [false, true] : [nil], gvOpts = env["GV"] == nil ? [false, true] : [nil]
        var best = [(Double, Bool?, Bool?)](repeating: (.infinity, nil, nil), count: 9)
        var tables: [String: [Double]] = [:]
        for sh in sharedOpts {
            for gv in gvOpts {
                if let sh { pf.fuseSharedAt = (0 ... 16).map { _ in sh } } else { pf.fuseSharedAt = (0 ... 16).map { $0 <= Prefill.shared8T } }
                if let gv { pf.gvAt = (0 ... 16).map { _ in gv } } else { pf.gvAt = (0 ... 16).map { $0 <= Prefill.gvMax } }
                let t = timeVerify(sizes: Array(1 ... 8), reps: reps).map { $0.1 / 1e3 }
                tables[(gv.map { $0 ? "gemv" : "gemm8r" } ?? "gv fixed") + " + " + (sh.map { $0 ? "shared fused" : "shared dense" } ?? "shared fixed")] = t
                for T in 1 ... 8 where t[T - 1] < best[T].0 { best[T] = (t[T - 1], sh, gv) }
            }
        }
        pf.fuseSharedAt = (0 ... 16).map { T in T >= 1 && T <= 8 ? (best[T].1 ?? (T <= Prefill.shared8T)) : T <= Prefill.shared8T }
        pf.gvAt = (0 ... 16).map { T in T >= 1 && T <= 8 ? (best[T].2 ?? (T <= Prefill.gvMax)) : T <= Prefill.gvMax }
        verifyCost = [0] + (1 ... 8).map { best[$0].0 }
        verifyTables = tables
        verifyOverhead = 0
    }

    /// The drafts to verify (0 ... 7) given their confidences and the draft's seconds, and the tokens expected. 0: a
    /// decode step instead of a chunk (`decode` seconds; a chunk of one token costs more than a step).
    func scheduleDrafts(_ c: [Float], draft: Double, decode: Double) -> (Int, Double) {
        var a = 1.0, e = 1.0, best = 0, bestE = 1.0
        var bestRate = 1.0 / (draft + min(decode, verifyCost[1] + verifyOverhead))
        for k in 1 ... 7 {
            a *= Double(c[k - 1])
            e += a
            let r = e / (draft + verifyCost[k + 1] + verifyOverhead)
            if r > bestRate { (best, bestE, bestRate) = (k, e, r) }
        }
        return (best, bestE)
    }

    /// Reads positions p0 + from ..< p0 + n's engram rows into half 0 of the prefill's `e` (their tokens in `known`):
    /// every row of every position in one parallel read (the rows are random reads into a table mostly paged out).
    func readChunkRows(_ p0: Int, _ n: Int, from: Int = 0) {
        guard n > from else { return }
        let pf = prefiller
        let e = pf.e.contents().assumingMemoryBound(to: UInt16.self)
        func tok(_ q: Int) -> UInt64 { q < 0 ? UInt64(config.vocab) : UInt64(known[q]) }
        var rows: [Int] = []
        for j in from ..< n {
            let q = p0 + j
            rows += table.rows([tok(q - 2), tok(q - 1), tok(q)])
        }
        table.read(rows: rows, into: e + from * config.hidden)
    }

    /// The target over positions p0 ..< p0 + tokens.count (the caches before p0 filled), every layer for
    /// every token: returns each position's greedy next token and the chunk's GPU seconds. Each position's
    /// normed final hidden state is left in the prefill's `inp` ([tok][mixSlots · D], bf16).
    func verifyChunk(p0: Int, tokens new: [Int]) -> (next: [Int], gpu: Double) {
        let pf = prefiller, T = new.count
        let t = tokens.contents().assumingMemoryBound(to: UInt32.self)
        for (j, id) in new.enumerated() { t[p0 + j] = UInt32(id) }
        known.removeLast(max(0, known.count - p0))
        known += new
        prefillRowsValue += 1
        let before = pf.committed.count
        let cb = pf.encode(p0: p0, tokens: T, half: 0, wait: (prefillRows, prefillRowsValue), full: true)
        cb.commit()
        readChunkRows(p0, T)
        prefillRows.signaledValue = prefillRowsValue
        cb.waitUntilCompleted()
        if let err = cb.error { fatalError("verify failed: \(err)") }
        let out = pf.verifyTokens.contents().assumingMemoryBound(to: UInt32.self)
        // the chunk's GPU span: from its first command buffer's start (its embedding and layer 0) to the last's end
        let start = pf.committed.count > before ? pf.committed[before].gpuStartTime : cb.gpuStartTime
        return ((0 ..< T).map { Int(out[$0]) }, cb.gpuEndTime - start)
    }

    /// Testing: teacher-forced verification chunks of `seq` (a prompt and its greedy continuation, whose keys
    /// and values the caches hold, as right after `generate`): chunks of 8 from position `from`, each
    /// position's greedy pick against seq's next token. Returns (position, agrees) for every checked position.
    public func checkVerify(_ seq: [Int], from: Int) -> [(pos: Int, agrees: Bool)] {
        var out: [(Int, Bool)] = []
        var p0 = from
        while p0 + 8 < seq.count {
            known = Array(seq.prefix(p0))
            let next = verifyChunk(p0: p0, tokens: Array(seq[p0 ..< p0 + 8])).next
            for j in 0 ..< 8 { out.append((p0 + j, next[j] == seq[p0 + j + 1])) }
            p0 += 8
        }
        known = Array(seq.prefix(p0))
        return out
    }

    /// Testing: the drafter teacher-forced over `seq` (as offline validation scores it): the target runs `seq` in
    /// verification chunks of 8 from position 0 (its greedy next token at every position), and at every anchor
    /// position a >= `from` (with 7 positions after it) the drafter drafts from the true prefix and the target's final
    /// state at a - 1. Returns per anchor each draft's agreement with the target's greedy pick there, and the drafter's
    /// confidences (empty without a confidence head).
    public func teacherForcedDraft(_ seq: [Int], from: Int, drafter: Drafter) throws -> [(hits: [Bool], conf: [Float], terms: [[Float]])] {
        reset()
        engramBase = engramReady.signaledValue
        known = []
        var next = [Int](repeating: -1, count: seq.count)
        var drafts: [Int: ([Int], [Float], [[Float]])] = [:]
        var p0 = 0
        while p0 < seq.count {
            let T = min(8, seq.count - p0)
            let v = verifyChunk(p0: p0, tokens: Array(seq[p0 ..< p0 + T])).next
            for j in 0 ..< T { next[p0 + j] = v[j] }
            for a in max(from, p0 + 1) ..< max(from, p0 + 1, p0 + T + 1) where a + 7 < seq.count {
                let enc = DEnc(ctx.queue.makeCommandBuffer()!, queue: ctx.queue)
                enc.setComputePipelineState(drafter.pCvt)
                enc.setBuffer(prefiller.inp, offset: (a - 1 - p0) * config.mixSlots * config.hidden * 2, index: 0)
                enc.setBuffer(drafter.PF, offset: 0, index: 1)
                enc.dispatchThreads(MTLSize(width: config.hidden, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                try drafter.encode(enc, anchor: seq[a], pos: a)
                enc.end()
                enc.cb.commit()
                enc.cb.waitUntilCompleted()
                drafts[a] = (drafter.drafted, drafter.confidences ?? [], drafter.layout.confHead ? drafter.confTerms : [])
            }
            p0 += T
        }
        return drafts.keys.sorted().map { a in
            let (d, c, z) = drafts[a]!
            return ((0 ..< 7).map { d[$0] == next[a + $0] }, c, z)
        }
    }

    /// Profiling: GPU ms of a verification chunk of each length in `sizes` at the current position (the caches
    /// after it are overwritten), and the routed experts the last layer's tiles held.
    public func timeVerify(sizes: [Int], reps: Int = 5) -> [(Int, Double, Int)] {
        let p0 = position
        return sizes.map { T in
            var best = Double.infinity
            for _ in 0 ..< reps {
                let toks = (0 ..< T).map { (known.count > p0 - 1 - $0 && p0 - 1 - $0 >= 0) ? known[max(0, p0 - 1 - $0)] : 13 }
                best = min(best, verifyChunk(p0: p0, tokens: toks).gpu)
                known.removeLast(known.count - p0)
            }
            let nt = Int(prefiller.ntiles.contents().assumingMemoryBound(to: Int32.self)[0])
            return (T, best * 1e3, nt)
        }
    }

    /// Profiling: GPU µs a verification chunk of `T` tokens spends in each part (every dependent group of
    /// dispatches its own timestamped encoder, so the total runs slower than the real chunk), averaged over `n`.
    public func profileVerify(T: Int, n: Int = 4) throws -> (parts: [(String, Double)], gaps: Double, total: Double) {
        let p = try Profiler(device: ctx.device)
        prefiller.profiler = p
        defer { prefiller.profiler = nil }
        let (c0, g0) = ctx.device.sampleTimestamps()
        let p0 = position
        for _ in 0 ..< n {
            let toks = (0 ..< T).map { known[max(0, min(known.count - 1, p0 - 1 - $0))] }
            _ = verifyChunk(p0: p0, tokens: toks)
            known.removeLast(known.count - p0)
        }
        let (c1, g1) = ctx.device.sampleTimestamps()
        let ratio = g1 > g0 ? Double(c1 - c0) / Double(g1 - g0) : 1
        return p.report(steps: n, ticksToNs: ratio)
    }

    /// The verification experts' counters (EMBLA_EXPERTS8=STATS=1): slices, live neurons, entries.
    public var expertStats: (UInt32, UInt32, UInt32) {
        let p = prefiller.expertStats.contents().assumingMemoryBound(to: UInt32.self)
        return (p[0], p[1], p[2])
    }

    /// Greedy speculative decoding of `count` new tokens after `prompt` with `drafter`: each block the drafter
    /// drafts 7 tokens after the anchor, the target runs the anchor and them as one chunk, and keeps the drafts
    /// up to the first it would not have picked, plus its own pick there. The same tokens as greedy decoding
    /// (up to the batched chunk's arithmetic, which differs from a decode step's in the low bits).
    /// Past the sparse layers' selection (sparse_topk + sparse_recent keys) each token of a verification chunk
    /// selects its own keys, as a decode step does.
    ///
    /// `onToken` gets each new token in order as its block is accepted; returning false stops after that block
    /// (the tokens after it in the block are dropped). A prompt that starts like the live sequence or a stored
    /// one takes that start from the prefix cache, as `generate` does, and the sequence is stored at the end.
    public func generateSpeculative(prompt: [Int], count: Int, drafter: Drafter,
                                    onToken: (Int) -> Bool = { _ in true }) throws -> (tokens: [Int], stats: SpecStats) {
        precondition(!prompt.isEmpty && count > 0)
        let P = prompt.count
        precondition(P + count + 8 <= maxContext, "speculative decoding runs up to maxContext tokens")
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
        var stats = SpecStats()
        let t0 = CACurrentMediaTime()
        let tk = tokens.contents().assumingMemoryBound(to: UInt32.self)
        for (i, id) in prompt.enumerated() { tk[i] = UInt32(id) }
        known = prompt
        // the prompt: the prefill half for all but its last token, then the last as a decode step (whose final
        // normed state, in hs, the first draft reads)
        if P - 1 > reuse { finishPrefill(prefill(from: reuse, upTo: P - 1)) }
        position = P - 1
        // its engram rows read before it is committed, so its GPU time is a decode step's alone: the estimate of a
        // pipelined decode step the adaptive mode starts from (then measured by the fallback runs)
        readEngram(P - 1)
        promptEnd = P + 1
        let (c0, c1) = encodeStep(pos: P - 1)
        c0.commit(); c1.commit()
        c1.waitUntilCompleted()
        var anchor = Int(greedy.contents().assumingMemoryBound(to: UInt32.self)[P])
        position = P
        var decodeTime = (c0.gpuEndTime - c0.gpuStartTime) + (c1.gpuEndTime - c1.gpuStartTime) + 50e-6
        var out = [anchor]
        // the new tokens handed to onToken so far; stopped: it returned false
        var emitted = 0, stopped = false
        func emit() {
            while !stopped && emitted < min(out.count, count) {
                if !onToken(out[emitted]) { stopped = true }
                emitted += 1
            }
        }
        emit()
        var pos = P, n = 0   // the anchor at pos; the final state of pos - 1: inp's row n, or hs after a decode step
        var pfFromStep = true
        stats.prompt = CACurrentMediaTime() - t0
        let start = CACurrentMediaTime()
        let inp = prefiller.inp
        // adaptive (EMBLA_SPEC_ADAPT, on): after every block, speculation's expected tokens a second (running
        // estimates of the tokens a block and a block's seconds) against a decode step's; while it loses, a run of
        // decode steps, then one probe block decides again
        var decodeRate = 1 / decodeTime, decodeLeft = 0
        func decodeSteps(_ k0: Int) {
            // pipelined as `generate`: step p + 1 encoded while step p runs, its engram rows read once p's token is
            // known; each token handed to onToken as it comes, and a stop ends the run there
            let k = min(k0, count - out.count)
            guard k > 0 else { return }
            let s0 = CACurrentMediaTime()
            let t = tokens.contents().assumingMemoryBound(to: UInt32.self)
            t[pos] = UInt32(anchor)
            known.append(anchor)
            promptEnd = pos
            var cbs: [(MTLCommandBuffer, MTLCommandBuffer)] = []
            let c0 = encodeStep(pos: pos)
            c0.0.commit(); c0.1.commit()
            cbs.append(c0)
            readEngram(pos)
            var ran = k
            for p in pos ..< pos + k {
                if p + 1 < pos + k {
                    let c = encodeStep(pos: p + 1)
                    c.0.commit(); c.1.commit()
                    cbs.append(c)
                }
                known.append(awaitStep(p, cbs[p - pos].1))
                out.append(known[p + 1])
                emit()
                // the next step, if already committed, waits for its engram rows: read them either way
                if p + 1 < pos + k { readEngram(p + 1) }
                if stopped { ran = p - pos + 1; break }
            }
            cbs.last!.1.waitUntilCompleted()
            anchor = known[pos + ran]
            pos += ran
            known.removeLast(known.count - pos)   // the new anchor is not in the caches yet
            position = pos
            decodeTime = 0.5 * decodeTime + 0.5 * (CACurrentMediaTime() - s0) / Double(ran)
            decodeRate = 1 / decodeTime
            stats.decodeSteps += ran
            stats.decodeWall += CACurrentMediaTime() - s0
            pfFromStep = true
        }
        let scheduled = Self.specSched && drafter.layout.confHead && drafter.useSelector
        if scheduled && verifyCost.isEmpty {
            calibrateVerify()
            known.removeLast(max(0, known.count - pos))
        }
        var tauEst = Self.tauPrior, blockEst = 0.0   // blockEst 0: no block measured yet
        var lenScore = [Double](repeating: 0, count: 9)   // recent chunk lengths (decayed counts), for the tails ahead
        var run = Self.adaptSteps                    // the next fallback's decode steps
        // the fallback's runs of decode steps are for drafters without a confidence head: a scheduled block already
        // decides for itself (no draft worth a chunk: a decode step), and blind runs lose to it on the phone
        // (iPhone 18 Pro, 4 chat prompts: 1.17-1.49x without them, 1.09-1.42x with); EMBLA_SPEC_ADAPT=1 forces them
        let adaptive = Self.adapt && (!scheduled || ProcessInfo.processInfo.environment["EMBLA_SPEC_ADAPT"] == "1")
        while out.count < count && !stopped {
            if adaptive && decodeLeft > 0 {
                decodeSteps(decodeLeft)
                decodeLeft = 0
                continue
            }
            // the drafter: the target's state before the anchor (inp row n), then the block
            let d0 = CACurrentMediaTime()
            // pipelined (not profiling; all 7 drafts verified, or scheduled): the draft and the verification chunk's
            // embedding and layer 0 are queued back to back on the GPU (the drafter writes its tokens into `tokens`); the
            // CPU reads the drafts and their engram rows while layer 0 runs
            let pipelined = !drafter.profiling && (Self.specK == 7 || scheduled)
            tokens.contents().assumingMemoryBound(to: UInt32.self)[pos] = UInt32(anchor)
            let enc = DEnc(pipelined ? chainedCommandBuffer() : ctx.queue.makeCommandBuffer()!, queue: ctx.queue, profiling: drafter.profiling)
            let t0 = drafter.profiling ? enc.times : [:]
            enc.label = "init"
            enc.setComputePipelineState(drafter.pCvt)
            enc.setBuffer(pfFromStep ? hs : inp, offset: pfFromStep ? 0 : n * config.mixSlots * config.hidden * 2, index: 0)
            enc.setBuffer(drafter.PF, offset: 0, index: 1)
            enc.dispatchThreads(MTLSize(width: config.hidden, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            try drafter.encode(enc, anchor: anchor, pos: pos)
            enc.end()
            let cb = enc.cb
            if pipelined { endChained(cb) }
            if !drafter.profiling { cb.commit() }
            let tCommit = CACurrentMediaTime()
            var tAwake = 0.0, tEncoded = 0.0, tSignaled = 0.0
            var rest: MTLCommandBuffer? = nil
            // scheduled: the chunk's embedding and layer 0 run for all 8 tokens; once the draft is done its
            // confidences choose how many drafts the rest of the chunk verifies (and so its kernels)
            var nv = Self.specK, expect = 0.0, anchorRead = false, asStep = false
            if pipelined && scheduled {
                // the head (embedding, layer 0) behind the draft; the likeliest tails encoded while both run; then the
                // decision, and the chosen tail committed at once (encoded now if it was not among them)
                prefillRowsValue += 1
                let rows = (prefillRows, prefillRowsValue)
                _ = prefiller.encode(p0: pos, tokens: 8, half: 0, wait: rows, full: true, piece: .head)
                let (cw, cs) = (chainValue, chainValue + 1)
                // the anchor's engram rows need no draft: read them now, while the GPU drafts
                known.removeLast(max(0, known.count - pos))
                known.append(anchor)
                readChunkRows(pos, 1)
                anchorRead = true
                var tails: [Int: MTLCommandBuffer] = [:]
                let likely = (2 ... 8).sorted { lenScore[$0] > lenScore[$1] }.prefix(Self.specPre)
                for t in likely where cb.status != .completed {   // only while the draft runs: never delay the decision
                    tails[t] = prefiller.encode(p0: pos, tokens: t, half: 0, wait: rows, full: true, piece: .tail(wait: cw, signal: cs))
                }
                cb.waitUntilCompleted()
                tAwake = CACurrentMediaTime()
                (nv, expect) = scheduleDrafts(drafter.confidences!, draft: cb.gpuEndTime - cb.gpuStartTime, decode: decodeTime)
                // no draft worth a chunk, and a decode step the cheaper way to the anchor's next token: a step
                asStep = nv == 0 && decodeTime < verifyCost[1] + verifyOverhead
                if !asStep {
                    let t = nv + 1
                    for k in 1 ... 8 { lenScore[k] *= 0.9 }
                    lenScore[t] += 1
                    rest = tails[t] ?? prefiller.encode(p0: pos, tokens: t, half: 0, wait: rows, full: true, piece: .tail(wait: cw, signal: cs))
                    chainValue = cs
                    rest!.commit()
                    stats.preHit += tails[t] != nil ? 1 : 0
                } else {
                    // an empty tail in its place (nothing waits on it)
                    rest = ctx.queue.makeCommandBuffer()!
                    rest!.commit()
                }
                tEncoded = CACurrentMediaTime()
            } else if pipelined {
                prefillRowsValue += 1
                rest = prefiller.encode(p0: pos, tokens: 8, half: 0, wait: (prefillRows, prefillRowsValue), full: true)
                rest!.commit()
                tEncoded = CACurrentMediaTime()
            }
            let layer0 = pipelined ? prefiller.committed.last : nil
            cb.waitUntilCompleted()
            if drafter.profiling { for (k, v) in enc.times { drafter.profile[k, default: 0] += v - (t0[k] ?? 0) } }
            if let err = cb.error { fatalError("draft failed: \(err)") }
            stats.draftGPU.append(cb.gpuEndTime - cb.gpuStartTime)
            stats.draftWall.append(CACurrentMediaTime() - d0)
            let drafts = Array(drafter.drafted.prefix(nv))
            if scheduled { stats.verified.append(nv); stats.expected.append(expect) }
            // the target on the anchor and the drafts
            let w0 = CACurrentMediaTime()
            let v: (next: [Int], gpu: Double)
            if let rest, asStep {
                // no draft verified: the empty rest of the chunk, then the anchor as a decode step
                known.removeLast(max(0, known.count - pos))
                prefillRows.signaledValue = prefillRowsValue
                rest.waitUntilCompleted()
                stats.zeroDraft += 1
                decodeSteps(1)
                continue
            }
            if let rest {
                known.removeLast(max(0, known.count - pos))
                known += [anchor] + drafts
                readChunkRows(pos, drafts.count + 1, from: anchorRead ? 1 : 0)
                prefillRows.signaledValue = prefillRowsValue
                tSignaled = CACurrentMediaTime()
                rest.waitUntilCompleted()
                if let err = rest.error { fatalError("verify failed: \(err)") }
                let o = prefiller.verifyTokens.contents().assumingMemoryBound(to: UInt32.self)
                v = ((0 ... drafts.count).map { Int(o[$0]) }, rest.gpuEndTime - cb.gpuEndTime)
                if scheduled {
                    // what a scheduled block costs past the calibrated chunk (its rest encoded after the draft)
                    verifyOverhead = 0.8 * verifyOverhead + 0.2 * max(0, v.gpu - verifyCost[drafts.count + 1])
                }
            } else {
                v = verifyChunk(p0: pos, tokens: [anchor] + drafts)
            }
            stats.verifyGPU.append(v.gpu)
            stats.verifyWall.append(CACurrentMediaTime() - w0)
            var a = 0
            while a < drafts.count && drafts[a] == v.next[a] { a += 1 }
            stats.blocks += 1
            stats.accepted.append(a)
            for j in 0 ..< drafts.count {
                if j <= a { stats.reached[j] += 1 }
                if j < a { stats.hit[j] += 1 }
            }
            out += Array(drafts[..<a]) + [v.next[a]]
            emit()
            if let rest, let layer0, tSignaled > 0 {
                let tEnd = CACurrentMediaTime()
                if tAwake == 0 { tAwake = tEncoded }
                for (k, x) in [("encode draft", tCommit - d0), ("draft GPU", cb.gpuEndTime - cb.gpuStartTime),
                               ("wake", tAwake - cb.gpuEndTime), ("encode rest", tEncoded - tAwake),
                               ("rows+signal", tSignaled - tEncoded), ("layer0 GPU", layer0.gpuEndTime - layer0.gpuStartTime),
                               ("rest GPU", rest.gpuEndTime - max(tSignaled, layer0.gpuEndTime)), ("after", tEnd - rest.gpuEndTime),
                               ("block", tEnd - d0)] {
                    stats.timeline[k, default: 0] += x
                }
                stats.timelineBlocks += 1
            }
            // positions pos ..< pos + a + 1 hold the anchor and the accepted drafts; the next anchor is the
            // target's pick after them
            n = a
            pfFromStep = false
            anchor = v.next[a]
            pos += a + 1
            known.removeLast(known.count - pos)
            let dt = CACurrentMediaTime() - d0, r = Self.adaptRate
            blockEst = blockEst == 0 ? dt : (1 - r) * blockEst + r * dt
            tauEst = (1 - r) * tauEst + r * Double(a + 1)
            if adaptive && stats.blocks >= Self.adaptMin && tauEst / blockEst < decodeRate {
                // losing: decode steps, each probe that still loses doubling the next run
                decodeLeft = run
                run = min(2 * run, Self.adaptMax)
                stats.fallbacks += 1
            } else {
                run = Self.adaptSteps
            }
        }
        stats.wall = CACurrentMediaTime() - start
        stats.made = out.count - 1
        // the caches hold positions 0 ..< pos (the last anchor is not run): the prompt and the new tokens before it
        position = pos
        known = Array(prompt + out.dropLast()).prefix(pos).map { $0 }
        if prefixCaching && !noWait { saveToStore(turnEnds: [P, position]) }
        return (Array(out.prefix(stopped ? emitted : count)), stats)
    }
}
