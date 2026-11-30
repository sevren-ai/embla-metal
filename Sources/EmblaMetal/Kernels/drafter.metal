// The DFlash block drafter: from the anchor (the last token the target emitted) and the target's caches,
// one forward drafts the 8 positions of a block together. Every weight matrix is read once a block for all 8 positions (dgemv: 8 token rows a weight row).
// Activations are f32 [8][D] rows. Drafter weights live in their own buffer (drafter.safetensors).
//
// The target's caches the drafter reads (its drafter_config.json's layer_sources): full layers' K / V (int8 rows,
// keys RMS-normed per head as cached; ``full:<l>`` is the cache of l's kv_sources owner) and sliding layers' rings
// (bf16, keys normed and rotated as cached; ``swa:<l>.2`` the loop's second-pass ring).

constant constexpr int B8 = 8;            // block positions
constant constexpr int NH = 16;           // drafter query heads
constant constexpr float QEPS = 1e-6f;    // QKNorm's eps
constant constexpr int WIN = 128;         // the sliding layers' window (the phone's ring of 128)
constant constexpr int SRING = 4096;      // the engine's sliding rings (positions)

// ---------------------------------------------------------------------------------------------- dgemv
// Y[t][o] (epi) Σ_k X[t][k] W[o][k], t < T <= 8: a 4-bit MLX matrix (words [O][K/8] low nibble first,
// bf16 scales / biases [O][K/64]), K a multiple of 64. A simdgroup owns DNR rows; per block of 256 inputs a
// lane holds 8 inputs of every token in registers (pre-scaled by 16^-n for nibble n, as GemvRows) and
// reads one word of each of its rows: the weight bytes are read once for all T tokens.
// EPI 0: y = acc, 1: y = relu(acc)², 2: y += acc, 3: y += acc · gate[t], 4: y = cap · tanh(acc / cap).

#ifndef DNR
#define DNR 4
#endif
#ifndef DEPI
#define DEPI 0
#endif

struct DG {
    ulong w, s, b;     // byte offsets of the words, scales and biases in Wb
    int O, K, T;       // rows, inputs, tokens
    int ldx, ldy;      // row strides of X and Y (floats)
    int rowmap;        // 1: weight row of output o is map[o]
    float cap;         // EPI 4
    int pad;
};

kernel void dgemv(
    device const uchar* Wb   [[buffer(0)]],
    constant DG&        p    [[buffer(1)]],
    device const float* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    device const int*   map  [[buffer(4)]],
    device const float* gate [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int o0 = (int(tg) * int(nsg) + int(sg)) * DNR;
    if (o0 >= p.O) return;
    const int K = p.K, T = p.T, KW = K / 8, KG = K / 64;
    device const uint* W = (device const uint*)(Wb + p.w);
    device const bfloat* S = (device const bfloat*)(Wb + p.s);
    device const bfloat* Bi = (device const bfloat*)(Wb + p.b);
    int row[DNR];
    for (int u = 0; u < DNR; u++) {
        const int o = min(o0 + u, p.O - 1);
        row[u] = p.rowmap ? map[o] : o;
    }
    float acc[DNR][B8];
    for (int u = 0; u < DNR; u++) for (int t = 0; t < B8; t++) acc[u][t] = 0.0f;
    for (int kb = 0; kb < KW; kb += 32) {
        const int w = kb + int(lane);
        const bool on = w < KW;
        uint wv[DNR];
        float sc[DNR], bs[DNR];
        for (int u = 0; u < DNR; u++) {
            const size_t r = size_t(row[u]);
            wv[u] = on ? W[r * KW + w] : 0u;
            sc[u] = on ? float(S[r * KG + w / 8]) : 0.0f;
            bs[u] = on ? float(Bi[r * KG + w / 8]) : 0.0f;
        }
        float xr[B8][8], xs[B8];
        for (int t = 0; t < B8; t++) {
            xs[t] = 0.0f;
            for (int n = 0; n < 8; n++) xr[t][n] = 0.0f;
            if (t < T && on) {
                device const float4* xp = (device const float4*)(X + size_t(t) * p.ldx + w * 8);
                const float4 a = xp[0], b = xp[1];
                const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                float f = 1.0f;
                for (int n = 0; n < 8; n++) {
                    xr[t][n] = v[n] * f;
                    xs[t] += v[n];
                    f *= 1.0f / 16.0f;
                }
            }
        }
        for (int u = 0; u < DNR; u++) {
            float qn[8];
            for (int n = 0; n < 8; n++) qn[n] = float(wv[u] & (0xFu << (4 * n)));
            for (int t = 0; t < B8; t++) {
                float dq = 0.0f;
                for (int n = 0; n < 8; n++) dq += qn[n] * xr[t][n];
                acc[u][t] += sc[u] * dq + bs[u] * xs[t];
            }
        }
    }
    for (int u = 0; u < DNR; u++) {
        const int o = o0 + u;
        for (int t = 0; t < B8; t++) {
            const float a = simd_sum(acc[u][t]);
            if (lane == 0 && t < T && o < p.O) {
                device float* y = Y + size_t(t) * p.ldy + o;
#if DEPI == 0
                *y = a;
#elif DEPI == 1
                const float r = max(a, 0.0f);
                *y = r * r;
#elif DEPI == 2
                *y += a;
#elif DEPI == 3
                *y += a * gate[t];
#else
                *y = p.cap * precise::tanh(a / p.cap);
#endif
            }
        }
    }
}

// dgemm8: the same product on 8x8 simdgroup matrices, split over K. A threadgroup owns 32 rows (4 blocks of
// 8); its 8 simdgroups each take an eighth of the inputs (8-input tiles): per tile a lane dequantizes its 2
// elements of the 8 rows x 8 inputs weight tile straight into the fragment (MLX's fragment layout), loads
// its 2 elements of the 8 inputs x 8 tokens X tile, and one multiply-accumulate adds them; the 8 partial
// 8 x 8 results of each block are summed through threadgroup memory. Grid (ceil(O / 32)), 256 threads.
#include <metal_simdgroup_matrix>
#ifndef GSG
#define GSG 8
#endif
#ifndef DRB
#define DRB 2
#endif
kernel void dgemm8(
    device const uchar* Wb   [[buffer(0)]],
    constant DG&        p    [[buffer(1)]],
    device const float* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    device const int*   map  [[buffer(4)]],
    device const float* gate [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // DRB blocks of 8 rows a threadgroup; its GSG simdgroups split K by whole quantization groups (8 tiles of 8
    // inputs): per group a lane loads its row's 8 words (two uint4), the group's scale and bias once
    const int K = p.K, T = p.T, KW = K / 8, KG = K / 64;
    device const uint* W = (device const uint*)(Wb + p.w);
    device const bfloat* S = (device const bfloat*)(Wb + p.s);
    device const bfloat* Bi = (device const bfloat*)(Wb + p.b);
    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short(lane / 2) % 4, fn = (qid & 2) * 2 + short(lane % 2) * 2;
    const int ng = KG, g0 = int(sg) * ng / GSG, g1 = (int(sg) + 1) * ng / GSG;
    const int o0 = int(tg) * 8 * DRB;
    const bool t0 = fn < T, t1 = fn + 1 < T;
    device const float* x0 = X + size_t(t0 ? fn : 0) * p.ldx + fm;
    device const float* x1 = X + size_t(t1 ? fn + 1 : 0) * p.ldx + fm;
    device const uint4* wr[DRB];
    device const bfloat* sr[DRB];
    device const bfloat* br[DRB];
    for (int r = 0; r < DRB; r++) {
        const int o = min(o0 + 8 * r + fm, p.O - 1);
        const size_t row = size_t(p.rowmap ? map[o] : o);
        wr[r] = (device const uint4*)(W + row * KW);
        sr[r] = S + row * KG;
        br[r] = Bi + row * KG;
    }
    simdgroup_float8x8 c[DRB];
    for (int r = 0; r < DRB; r++) c[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int g = g0; g < g1; g++) {
        float va[8], vb[8];
        for (int u = 0; u < 8; u++) {
            va[u] = t0 ? x0[(g * 8 + u) * 8] : 0.0f;
            vb[u] = t1 ? x1[(g * 8 + u) * 8] : 0.0f;
        }
        for (int r = 0; r < DRB; r++) {
            const uint4 q0 = wr[r][g * 2], q1 = wr[r][g * 2 + 1];
            const float s = float(sr[r][g]), b = float(br[r][g]);
            const uint wv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            for (int u = 0; u < 8; u++) {
                simdgroup_float8x8 a, x;
                a.thread_elements()[0] = s * float((wv[u] >> (4 * fn)) & 0xFu) + b;
                a.thread_elements()[1] = s * float((wv[u] >> (4 * (fn + 1))) & 0xFu) + b;
                x.thread_elements()[0] = va[u];
                x.thread_elements()[1] = vb[u];
                simdgroup_multiply_accumulate(c[r], a, x, c[r]);
            }
        }
    }
    threadgroup float part[GSG][DRB][8][9];
    for (int r = 0; r < DRB; r++) {
        part[sg][r][fm][fn] = c[r].thread_elements()[0];
        part[sg][r][fm][fn + 1] = c[r].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(t); e < DRB * 64; e += 32 * GSG) {
        const int r = e / 64, row = (e / 8) % 8, tok = e % 8, oo = o0 + 8 * r + row;
        if (tok >= T || oo >= p.O) continue;
        float acc = 0.0f;
        for (int g = 0; g < GSG; g++) acc += part[g][r][row][tok];
        device float* y = Y + size_t(tok) * p.ldy + oo;
#if DEPI == 0
        *y = acc;
#elif DEPI == 1
        const float rr = max(acc, 0.0f);
        *y = rr * rr;
#elif DEPI == 2
        *y += acc;
#elif DEPI == 3
        *y += acc * gate[tok];
#else
        *y = p.cap * precise::tanh(acc / p.cap);
#endif
    }
}

// ---------------------------------------------------------------------------------------------- MoE
// v3 BlockMoE: beside each layer's dense MLP (the shared expert) E routed ReLU² experts, k of them a block:
// the router of the block's mean MLP input (= the mean of the 8 positions' router logits L [8][E], the router
// being linear), softmax, top-k, gates renormalised over the chosen. Two kernels on dgemm8's tiles, each
// routing for itself (192 logits, no routing step between): d_moe_fc the chosen experts' fc (grid y = the
// k experts) into MFC [k][8][H] as gate · relu(.)², and d_moe_proj the dense proj plus the experts' proj as
// one product over the concatenated inputs [FC | MFC_0 | ... | MFC_k-1] into Y. The experts' weights come
// from the layer's table PT ([E][2] DG, 256-byte slots: fc, proj).
constant constexpr int DGSLOT = 256;
struct DMoe {
    ulong tab;               // byte offset of the layer's table in PT
    ulong dw, ds, db;        // the dense proj (d_moe_proj)
    int dK, E, k, H;         // dense proj inputs (= its X's row stride), experts, chosen, expert width
};

// the block's top-k experts and gates into threadgroup memory (simdgroup 0; E <= 32, k <= 4)
inline void moe_route(device const float* L, int E, int k, threadgroup int* idx, threadgroup float* gate,
                      ushort sg, ushort lane) {
    if (sg == 0) {
        const int e = int(lane);
        const bool on = e < E;
        float z = 0.0f;
        if (on) for (int t = 0; t < B8; t++) z += L[t * E + e];
        z = on ? z / float(B8) : -INFINITY;
        const float m = simd_max(z);
        float pr = on ? exp(z - m) : 0.0f;
        pr /= simd_sum(pr);
        bool taken = !on;
        float tot = 0.0f;
        for (int j = 0; j < k; j++) {
            const float v = taken ? -1.0f : pr;
            const float best = simd_max(v);
            const int id = simd_min(v == best ? e : 1 << 20);        // the lowest index among ties
            if (e == id) taken = true;
            tot += best;
            if (lane == 0) { idx[j] = id; gate[j] = best; }
        }
        if (lane == 0) for (int j = 0; j < k; j++) gate[j] /= tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// dgemm8's inner product of one segment: c[r] += W[o0 + 8r + .][:] · X[t][:] over this simdgroup's groups
inline void moe_seg(thread simdgroup_float8x8* c, device const uchar* Wb, ulong w, ulong s, ulong b, int K,
                    device const float* X, int ldx, int O, int T, int o0, ushort sg, ushort lane) {
    const int KW = K / 8, KG = K / 64;
    device const uint* Wq = (device const uint*)(Wb + w);
    device const bfloat* S = (device const bfloat*)(Wb + s);
    device const bfloat* Bi = (device const bfloat*)(Wb + b);
    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short(lane / 2) % 4, fn = (qid & 2) * 2 + short(lane % 2) * 2;
    const int g0 = int(sg) * KG / GSG, g1 = (int(sg) + 1) * KG / GSG;
    const bool t0 = fn < T, t1 = fn + 1 < T;
    device const float* x0 = X + size_t(t0 ? fn : 0) * ldx + fm;
    device const float* x1 = X + size_t(t1 ? fn + 1 : 0) * ldx + fm;
    device const uint4* wr[DRB];
    device const bfloat* sr[DRB];
    device const bfloat* br[DRB];
    for (int r = 0; r < DRB; r++) {
        const size_t row = size_t(min(o0 + 8 * r + fm, O - 1));
        wr[r] = (device const uint4*)(Wq + row * KW);
        sr[r] = S + row * KG;
        br[r] = Bi + row * KG;
    }
    for (int g = g0; g < g1; g++) {
        float va[8], vb[8];
        for (int u = 0; u < 8; u++) {
            va[u] = t0 ? x0[(g * 8 + u) * 8] : 0.0f;
            vb[u] = t1 ? x1[(g * 8 + u) * 8] : 0.0f;
        }
        for (int r = 0; r < DRB; r++) {
            const uint4 q0 = wr[r][g * 2], q1 = wr[r][g * 2 + 1];
            const float sc = float(sr[r][g]), bs = float(br[r][g]);
            const uint wv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            for (int u = 0; u < 8; u++) {
                simdgroup_float8x8 a, x;
                a.thread_elements()[0] = sc * float((wv[u] >> (4 * fn)) & 0xFu) + bs;
                a.thread_elements()[1] = sc * float((wv[u] >> (4 * (fn + 1))) & 0xFu) + bs;
                x.thread_elements()[0] = va[u];
                x.thread_elements()[1] = vb[u];
                simdgroup_multiply_accumulate(c[r], a, x, c[r]);
            }
        }
    }
}

// the simdgroups' partial tiles summed: lane e of the threadgroup gets (row, tok, acc) per element it owns
#define MOE_REDUCE(EPILOGUE)                                                                          \
    threadgroup float part[GSG][DRB][8][9];                                                           \
    {                                                                                                 \
        const short qid = short(lane / 4);                                                            \
        const short fm = (qid & 4) + short(lane / 2) % 4, fn = (qid & 2) * 2 + short(lane % 2) * 2;   \
        for (int r = 0; r < DRB; r++) {                                                               \
            part[sg][r][fm][fn] = c[r].thread_elements()[0];                                          \
            part[sg][r][fm][fn + 1] = c[r].thread_elements()[1];                                      \
        }                                                                                             \
    }                                                                                                 \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                  \
    for (int el = int(t); el < DRB * 64; el += 32 * GSG) {                                            \
        const int r = el / 64, row = (el / 8) % 8, tok = el % 8, oo = o0 + 8 * r + row;              \
        if (tok >= B8 || oo >= O) continue;                                                           \
        float acc = 0.0f;                                                                             \
        for (int g = 0; g < GSG; g++) acc += part[g][r][row][tok];                                    \
        EPILOGUE                                                                                      \
    }

struct DGT { ulong w, s, b; int O, K; };   // the leading fields of a DG slot

kernel void d_moe_fc(
    device const uchar* Wb  [[buffer(0)]],
    constant DMoe&      p   [[buffer(1)]],
    device const float* X   [[buffer(2)]],    // the MLP input [8][D]
    device float*       MFC [[buffer(3)]],    // [k][8][H]
    device const float* L   [[buffer(4)]],    // router logits [8][E]
    device const uchar* PT  [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  t   [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup int idx[4];
    threadgroup float gate[4];
    moe_route(L, p.E, p.k, idx, gate, sg, lane);
    const int j = int(tg.y), O = p.H, o0 = int(tg.x) * 8 * DRB;
    const DGT f = *(device const DGT*)(PT + p.tab + size_t(idx[j] * 2) * DGSLOT);
    simdgroup_float8x8 c[DRB];
    for (int r = 0; r < DRB; r++) c[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    moe_seg(c, Wb, f.w, f.s, f.b, f.K, X, f.K, O, B8, o0, sg, lane);
    const float gj = gate[j];
    MOE_REDUCE(const float rr = max(acc, 0.0f); MFC[(size_t(j) * B8 + tok) * O + oo] = gj * rr * rr;)
}

kernel void d_moe_proj(
    device const uchar* Wb  [[buffer(0)]],
    constant DMoe&      p   [[buffer(1)]],
    device const float* FC  [[buffer(2)]],    // the dense MLP's hidden [8][dK]
    device float*       Y   [[buffer(3)]],    // [8][D]
    device const float* L   [[buffer(4)]],
    device const uchar* PT  [[buffer(5)]],
    device const float* MFC [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  t   [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup int idx[4];
    threadgroup float gate[4];
    moe_route(L, p.E, p.k, idx, gate, sg, lane);
    const int O = 2048, o0 = int(tg.x) * 8 * DRB;
    simdgroup_float8x8 c[DRB];
    for (int r = 0; r < DRB; r++) c[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    moe_seg(c, Wb, p.dw, p.ds, p.db, p.dK, FC, p.dK, O, B8, o0, sg, lane);
    for (int j = 0; j < p.k; j++) {
        const DGT f = *(device const DGT*)(PT + p.tab + size_t(idx[j] * 2 + 1) * DGSLOT);
        moe_seg(c, Wb, f.w, f.s, f.b, f.K, MFC + size_t(j) * B8 * p.H, p.H, O, B8, o0, sg, lane);
    }
    MOE_REDUCE(Y[size_t(tok) * O + oo] = acc;)
}


// bf16 -> f32 (the target's final normed state before the anchor, from the verify chunk). Grid D threads.
kernel void d_cvt(device const bfloat* in [[buffer(0)]], device float* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = float(in[i]);
}

// ---------------------------------------------------------------------------------------------- init
// The block input: position 0 the anchor's normed embedding, the others the mask embedding; plus (rank > 0,
// Embla 1's drafter) the target's state before the anchor through the rank-12 map (prev_up · pd, pd = prev_down ·
// prev_final, from dgemv) times a per-position gate, plus the position embedding. Writes X (the partial sum) and
// source 1 (the block input); with pfsrc (Embla 1.1's drafter) also source 2, the target's anchor state as an
// attention-residual source of its own: prev_gate_j · prev_final ⊙ (1 + pf_mod_j) (pf_mod 0 without pf_horizon).
// Grid (8), 256 threads.
struct DInit {
    ulong wte_w, wte_s, wte_b;   // the target's embedding (engine weights)
    ulong mask_emb, prev_up, prev_gate, block_pos, pf_mod;   // drafter weights (f32)
    int anchor;
    int rank;     // the prev_up route's rank (0: none)
    int pfsrc;    // 1: write source 2, 2: and with pf_mod
    int pad;
};

kernel void d_init(
    device const uchar* Wt   [[buffer(0)]],   // the target's weights
    device const uchar* Wd   [[buffer(1)]],   // the drafter's
    constant DInit&     p    [[buffer(2)]],
    device const float* pd   [[buffer(3)]],   // [rank]
    device float*       X    [[buffer(4)]],   // [8][D]
    device float*       src1 [[buffer(5)]],   // [8][D], then (pfsrc) source 2's [8][D]
    device const float* pf   [[buffer(6)]],   // [D] the target's final normed state before the anchor
    uint j    [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[8];
    float v[8];
    if (j == 0) {
        const size_t row = size_t(p.anchor);
        const uint word = ((device const uint*)(Wt + p.wte_w))[row * (D / 8) + t];
        const float sc = float(((device const bfloat*)(Wt + p.wte_s))[row * (D / 64) + t / 8]);
        const float bs = float(((device const bfloat*)(Wt + p.wte_b))[row * (D / 64) + t / 8]);
        float ss = 0.0f;
        for (int n = 0; n < 8; n++) {
            v[n] = bf(float((word >> (4 * n)) & 0xFu) * sc + bs);
            ss += v[n] * v[n];
        }
        const float r = precise::rsqrt(block_sum<256>(ss, buf, lane, sg) / D + EPS);
        for (int n = 0; n < 8; n++) v[n] *= r;
    } else {
        device const float* me = (device const float*)(Wd + p.mask_emb);
        for (int n = 0; n < 8; n++) v[n] = me[t * 8 + n];
    }
    device const float* pu = (device const float*)(Wd + p.prev_up);
    const float g = ((device const float*)(Wd + p.prev_gate))[j];
    device const float* bp = (device const float*)(Wd + p.block_pos) + j * D;
    device const float* pm = (device const float*)(Wd + p.pf_mod) + j * D;
    for (int n = 0; n < 8; n++) {
        const int d = int(t) * 8 + n;
        float e = 0.0f;
        for (int r = 0; r < p.rank; r++) e += pu[d * p.rank + r] * pd[r];
        const float x = v[n] + e * g + bp[d];
        X[j * D + d] = x;
        src1[j * D + d] = x;
        if (p.pfsrc) src1[(B8 + j) * D + d] = pf[d] * g * (p.pfsrc == 2 ? 1.0f + pm[d] : 1.0f);
    }
}

// ---------------------------------------------------------------------------------------------- mix
// Embla 1's attention-residual mixer, signed ReLU² weights with a √D sink, over N sources [N][8][D]
// (source 0 the partial sum X): z_n = rms(src_n), s_n = q · z_n / √D + 1, w_n = s_n |s_n|,
// p_n = w_n / (√D + Σ |w|), out = Σ p_n z_n (1 + gain_n). Grid (8), 1024 threads.
struct DMix { ulong qw, qs, qb, gain; int N, srcStride; };

kernel void d_mix(
    device const uchar* Wd   [[buffer(0)]],
    constant DMix&      p    [[buffer(1)]],
    device const float* X    [[buffer(2)]],   // source 0
    device const float* srcs [[buffer(3)]],   // sources 1 ..: [n - 1][8][D] at srcStride floats apart
    device float*       out  [[buffer(4)]],   // [8][D]
    uint j    [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    constexpr int TG = 1024, E = D / TG;
    threadgroup float buf[32];
    threadgroup float red[2][16];
    device const uint* qw = (device const uint*)(Wd + p.qw);
    device const bfloat* qs = (device const bfloat*)(Wd + p.qs);
    device const bfloat* qb = (device const bfloat*)(Wd + p.qb);
    float q[E];
    for (int e = 0; e < E; e++) {
        const int d = int(t) + e * TG;
        q[e] = float((qw[d / 8] >> (4 * (d % 8))) & 0xFu) * float(qs[d / 64]) + float(qb[d / 64]);
    }
    for (int n = 0; n < p.N; n++) {
        device const float* s = n == 0 ? X + j * D : srcs + size_t(n - 1) * p.srcStride + j * D;
        float ss = 0.0f, dq = 0.0f;
        for (int e = 0; e < E; e++) {
            const float v = s[int(t) + e * TG];
            ss += v * v;
            dq += q[e] * v;
        }
        ss = block_sum<TG>(ss, buf, lane, sg);
        dq = block_sum<TG>(dq, buf, lane, sg);
        if (t == 0) {
            const float r = precise::rsqrt(ss / D + EPS);
            red[0][n] = r;
            const float u = dq * r / sqrt(float(D)) + 1.0f;
            red[1][n] = u * fabs(u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float den = sqrt(float(D));
    for (int n = 0; n < p.N; n++) den += fabs(red[1][n]);
    device const float* gain = (device const float*)(Wd + p.gain);
    for (int e = 0; e < E; e++) {
        const int d = int(t) + e * TG;
        float m = 0.0f;
        for (int n = 0; n < p.N; n++) {
            device const float* s = n == 0 ? X + j * D : srcs + size_t(n - 1) * p.srcStride + j * D;
            m += red[1][n] / den * red[0][n] * s[d] * (1.0f + gain[n * D + d]);
        }
        out[j * D + d] = m;
    }
}

// ---------------------------------------------------------------------------------------------- conv
// DFlash 2's two-tap conv over the block: y_t = (1 + k0_t) ⊙ x_t + k1_t ⊙ x_{t-1}, k = base + corr(x_t)
// (corr from dgemv: [8][2 · D/16], one value per 16 channels). ADD: also X += y (a sublayer's output: y
// is the new source). Grid (8), 256 threads.
struct DConv { ulong base; int add, pad; };

kernel void d_conv(
    device const uchar* Wd  [[buffer(0)]],
    constant DConv&     p   [[buffer(1)]],
    device const float* in  [[buffer(2)]],   // [8][D]
    device const float* cr  [[buffer(3)]],   // [8][256]
    device float*       out [[buffer(4)]],   // [8][D]
    device float*       X   [[buffer(5)]],
    uint j [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]])
{
    device const float* base = (device const float*)(Wd + p.base);
    for (int e = 0; e < D / 256; e++) {
        const int d = int(t) + e * 256;
        const float k0 = base[d] + cr[j * 256 + d / 16], k1 = base[D + d] + cr[j * 256 + 128 + d / 16];
        float y = (1.0f + k0) * in[j * D + d];
        if (j > 0) y += k1 * in[(j - 1) * D + d];
        out[j * D + d] = y;
        if (p.add) X[j * D + d] += y;
    }
}

// ---------------------------------------------------------------------------------------------- attention
// One drafter layer's attention for query head h and block position j (grid (16, 8), NS simdgroups that
// split the keys): softmax over the context keys before the anchor (a window head: the last 128 of them)
// and the block's 8 keys (bidirectional), the query normed with per-head gains, rotated at the
// position (window heads), scaled by exp(q_scale). The successor reads (span 2) use the same scores over
// the context with values k positions later, the context cut at the anchor - k: three online softmaxes in
// one pass over the keys. out = a0 (1 - g1 - g2) + g1 a1 + g2 a2, g = tanh(succ_gate).
struct KVSrc { ulong k, v; int kind, head; };   // kind 0: full int8 rows (maxS a head), 1: sliding ring
struct DAttn {
    KVSrc src[10];
    ulong qg, kg, qscale;   // drafter f32: q_norm [16][128], k_norm [Hkv][128], q_scale [16]
    int Hkv, anchor, maxS, span;
};

#ifndef ANS
#define ANS 16
#endif
#ifndef ATTN2
#define ATTN2 0
#endif
#ifndef TOPK1
#define TOPK1 0
#endif

inline void dhead_norm(thread float* v, device const float* g, uint lane) {
    float ss = 0.0f;
    for (int i = 0; i < 4; i++) ss += v[i] * v[i];
    const float r = precise::rsqrt(simd_sum(ss) / HD + QEPS);
    for (int i = 0; i < 4; i++) v[i] *= r * (1.0f + g[lane + 32 * i]);
}

kernel void d_attn(
    device const uchar* Wd    [[buffer(0)]],
    constant DAttn&     p     [[buffer(1)]],
    device const char*  cache [[buffer(2)]],
    device const float* Q     [[buffer(3)]],   // [8][16·128] raw
    device const float* KV    [[buffer(4)]],   // [8][2][Hkv][128] raw block k, v
    device const float* G     [[buffer(5)]],   // [8][2·16] succ gate logits
    device float*       out   [[buffer(6)]],   // [8][16·128]
    uint2 tg  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg.x), j = int(tg.y), Hkv = p.Hkv, kvh = h * Hkv / NH, a = p.anchor;
    const KVSrc s = p.src[kvh];
    device const float* qg = (device const float*)(Wd + p.qg) + h * HD;
    device const float* kg = (device const float*)(Wd + p.kg) + kvh * HD;
    const float qsc = precise::exp(((device const float*)(Wd + p.qscale))[h]);
    float q[4];
    for (int i = 0; i < 4; i++) q[i] = Q[j * D + h * HD + lane + 32 * i];
    dhead_norm(q, qg, lane);
    if (s.kind == 1) rope(q, a + j, lane);
    for (int i = 0; i < 4; i++) q[i] *= qsc;
    const float scale = rsqrt(float(HD));
    constexpr int P = 3;
    float m[P], l[P], acc[P][4];
    for (int k = 0; k < P; k++) {
        m[k] = NEG; l[k] = 0.0f;
        for (int i = 0; i < 4; i++) acc[k][i] = 0.0f;
    }
    // the context: keys t in [lo, a), pass k uses t < a - k with v[t + k]
    const int lo = s.kind == 1 ? max(0, a - WIN - p.span) : 0;
    device const char* kb8 = cache + s.k + size_t(s.head) * p.maxS * HD;
    device const char* vb8 = cache + s.v + size_t(s.head) * p.maxS * HD;
    device const float* ks = (device const float*)(cache + s.k + 2 * size_t(p.maxS) * HD) + s.head * p.maxS;
    device const float* vs = (device const float*)(cache + s.v + 2 * size_t(p.maxS) * HD) + s.head * p.maxS;
    device const bfloat* kr = (device const bfloat*)(cache + s.k) + size_t(s.head) * SRING * HD;
    device const bfloat* vr = (device const bfloat*)(cache + s.v) + size_t(s.head) * SRING * HD;
    for (int t = lo + int(sg); t < a; t += ANS) {
        float kk[4], dot = 0.0f, ss = 0.0f;
        if (s.kind == 0) {
            const float sk = ks[t];
            for (int i = 0; i < 4; i++) {
                kk[i] = float(kb8[size_t(t) * HD + lane + 32 * i]) * sk;
                ss += kk[i] * kk[i];
                dot += q[i] * kk[i] * (1.0f + kg[lane + 32 * i]);
            }
            dot *= precise::rsqrt(simd_sum(ss) / HD + QEPS);
        } else {
            for (int i = 0; i < 4; i++) dot += q[i] * float(kr[size_t(t % SRING) * HD + lane + 32 * i]);
        }
        const float sc = simd_sum(dot) * scale;
        for (int k = 0; k < P && k <= p.span; k++) {
            const int lok = s.kind == 1 ? max(0, a - k - WIN) : 0;
            if (t >= a - k || t < lok) continue;
            const int u = t + k;
            float vv[4];
            if (s.kind == 0) {
                const float sv = vs[u];
                for (int i = 0; i < 4; i++) vv[i] = float(vb8[size_t(u) * HD + lane + 32 * i]) * sv;
            } else {
                for (int i = 0; i < 4; i++) vv[i] = float(vr[size_t(u % SRING) * HD + lane + 32 * i]);
            }
            const float mn = max(m[k], sc), c = precise::exp(m[k] - mn), w = precise::exp(sc - mn);
            l[k] = l[k] * c + w;
            for (int i = 0; i < 4; i++) acc[k][i] = acc[k][i] * c + w * vv[i];
            m[k] = mn;
        }
    }
    // the block's own keys (every pass)
    for (int i0 = int(sg); i0 < B8; i0 += ANS) {
        float kk[4], vv[4];
        for (int i = 0; i < 4; i++) {
            kk[i] = KV[i0 * 2 * Hkv * HD + kvh * HD + lane + 32 * i];
            vv[i] = KV[i0 * 2 * Hkv * HD + (Hkv + kvh) * HD + lane + 32 * i];
        }
        dhead_norm(kk, kg, lane);
        if (s.kind == 1) rope(kk, a + i0, lane);
        float dot = 0.0f;
        for (int i = 0; i < 4; i++) dot += q[i] * kk[i];
        const float sc = simd_sum(dot) * scale;
        for (int k = 0; k < P && k <= p.span; k++) {
            const float mn = max(m[k], sc), c = precise::exp(m[k] - mn), w = precise::exp(sc - mn);
            l[k] = l[k] * c + w;
            for (int i = 0; i < 4; i++) acc[k][i] = acc[k][i] * c + w * vv[i];
            m[k] = mn;
        }
    }
    threadgroup float tm[P][ANS], tl[P][ANS], ta[P][ANS][HD];
    for (int k = 0; k < P; k++) {
        if (lane == 0) { tm[k][sg] = m[k]; tl[k][sg] = l[k]; }
        for (int i = 0; i < 4; i++) ta[k][sg][lane + 32 * i] = acc[k][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float r[P][4];
        for (int k = 0; k <= p.span && k < P; k++) {
            float M = NEG;
            for (int g = 0; g < ANS; g++) M = max(M, tm[k][g]);
            float L = 0.0f, f[ANS];
            for (int g = 0; g < ANS; g++) { f[g] = precise::exp(tm[k][g] - M); L += tl[k][g] * f[g]; }
            for (int i = 0; i < 4; i++) {
                float v = 0.0f;
                for (int g = 0; g < ANS; g++) v += ta[k][g][lane + 32 * i] * f[g];
                r[k][i] = v / L;
            }
        }
        float o[4];
        for (int i = 0; i < 4; i++) o[i] = r[0][i];
        if (p.span > 0) {
            float gs = 0.0f, g[P];
            for (int k = 1; k <= p.span; k++) {
                g[k] = precise::tanh(G[j * (p.span * NH) + (k - 1) * NH + h]);
                gs += g[k];
            }
            for (int i = 0; i < 4; i++) {
                o[i] = r[0][i] * (1.0f - gs);
                for (int k = 1; k <= p.span; k++) o[i] += g[k] * r[k][i];
            }
        }
        for (int i = 0; i < 4; i++) out[j * D + h * HD + lane + 32 * i] = o[i];
    }
}

#if ATTN2
// Two adjacent block positions in one threadgroup. The context K/V reads and full-source K norm are shared;
// each position keeps its own three online softmaxes. Eight simdgroups keep both reductions below 32 KiB.
// Grid (16, 4), 256 threads.
kernel void d_attn2(
    device const uchar* Wd    [[buffer(0)]],
    constant DAttn&     p     [[buffer(1)]],
    device const char*  cache [[buffer(2)]],
    device const float* Q     [[buffer(3)]],
    device const float* KV    [[buffer(4)]],
    device const float* G     [[buffer(5)]],
    device float*       out   [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int NS = 8, P = 3;
    const int h = int(tg.x), j0 = 2 * int(tg.y), Hkv = p.Hkv, kvh = h * Hkv / NH, a = p.anchor;
    const KVSrc s = p.src[kvh];
    device const float* qg = (device const float*)(Wd + p.qg) + h * HD;
    device const float* kg = (device const float*)(Wd + p.kg) + kvh * HD;
    const float qsc = precise::exp(((device const float*)(Wd + p.qscale))[h]);
    float q[2][4];
    for (int n = 0; n < 2; n++) {
        for (int i = 0; i < 4; i++) q[n][i] = Q[(j0 + n) * D + h * HD + lane + 32 * i];
        dhead_norm(q[n], qg, lane);
        if (s.kind == 1) rope(q[n], a + j0 + n, lane);
        for (int i = 0; i < 4; i++) q[n][i] *= qsc;
    }
    const float scale = rsqrt(float(HD));
    float m[2][P], l[2][P], acc[2][P][4];
    for (int n = 0; n < 2; n++) for (int k = 0; k < P; k++) {
        m[n][k] = NEG; l[n][k] = 0.0f;
        for (int i = 0; i < 4; i++) acc[n][k][i] = 0.0f;
    }
    const int lo = s.kind == 1 ? max(0, a - WIN - p.span) : 0;
    device const char* kb8 = cache + s.k + size_t(s.head) * p.maxS * HD;
    device const char* vb8 = cache + s.v + size_t(s.head) * p.maxS * HD;
    device const float* ks = (device const float*)(cache + s.k + 2 * size_t(p.maxS) * HD) + s.head * p.maxS;
    device const float* vs = (device const float*)(cache + s.v + 2 * size_t(p.maxS) * HD) + s.head * p.maxS;
    device const bfloat* kr = (device const bfloat*)(cache + s.k) + size_t(s.head) * SRING * HD;
    device const bfloat* vr = (device const bfloat*)(cache + s.v) + size_t(s.head) * SRING * HD;
    for (int t = lo + int(sg); t < a; t += NS) {
        float kk[4], dot[2] = {0.0f, 0.0f}, ss = 0.0f;
        if (s.kind == 0) {
            const float sk = ks[t];
            for (int i = 0; i < 4; i++) {
                kk[i] = float(kb8[size_t(t) * HD + lane + 32 * i]) * sk;
                ss += kk[i] * kk[i];
                const float gain = 1.0f + kg[lane + 32 * i];
                for (int n = 0; n < 2; n++) dot[n] += q[n][i] * kk[i] * gain;
            }
            const float r = precise::rsqrt(simd_sum(ss) / HD + QEPS);
            for (int n = 0; n < 2; n++) dot[n] *= r;
        } else {
            for (int i = 0; i < 4; i++) {
                kk[i] = float(kr[size_t(t % SRING) * HD + lane + 32 * i]);
                for (int n = 0; n < 2; n++) dot[n] += q[n][i] * kk[i];
            }
        }
        float sc[2];
        for (int n = 0; n < 2; n++) sc[n] = simd_sum(dot[n]) * scale;
        for (int k = 0; k < P && k <= p.span; k++) {
            const int lok = s.kind == 1 ? max(0, a - k - WIN) : 0;
            if (t >= a - k || t < lok) continue;
            const int u = t + k;
            float vv[4];
            if (s.kind == 0) {
                const float sv = vs[u];
                for (int i = 0; i < 4; i++) vv[i] = float(vb8[size_t(u) * HD + lane + 32 * i]) * sv;
            } else {
                for (int i = 0; i < 4; i++) vv[i] = float(vr[size_t(u % SRING) * HD + lane + 32 * i]);
            }
            for (int n = 0; n < 2; n++) {
                const float mn = max(m[n][k], sc[n]), c = precise::exp(m[n][k] - mn), w = precise::exp(sc[n] - mn);
                l[n][k] = l[n][k] * c + w;
                for (int i = 0; i < 4; i++) acc[n][k][i] = acc[n][k][i] * c + w * vv[i];
                m[n][k] = mn;
            }
        }
    }
    for (int i0 = int(sg); i0 < B8; i0 += NS) {
        float kk[4], vv[4], dot[2] = {0.0f, 0.0f};
        for (int i = 0; i < 4; i++) {
            kk[i] = KV[i0 * 2 * Hkv * HD + kvh * HD + lane + 32 * i];
            vv[i] = KV[i0 * 2 * Hkv * HD + (Hkv + kvh) * HD + lane + 32 * i];
        }
        dhead_norm(kk, kg, lane);
        if (s.kind == 1) rope(kk, a + i0, lane);
        for (int i = 0; i < 4; i++) for (int n = 0; n < 2; n++) dot[n] += q[n][i] * kk[i];
        float sc[2];
        for (int n = 0; n < 2; n++) sc[n] = simd_sum(dot[n]) * scale;
        for (int k = 0; k < P && k <= p.span; k++) {
            for (int n = 0; n < 2; n++) {
                const float mn = max(m[n][k], sc[n]), c = precise::exp(m[n][k] - mn), w = precise::exp(sc[n] - mn);
                l[n][k] = l[n][k] * c + w;
                for (int i = 0; i < 4; i++) acc[n][k][i] = acc[n][k][i] * c + w * vv[i];
                m[n][k] = mn;
            }
        }
    }
    threadgroup float tm[2][P][NS], tl[2][P][NS], ta[2][P][NS][HD];
    for (int n = 0; n < 2; n++) for (int k = 0; k < P; k++) {
        if (lane == 0) { tm[n][k][sg] = m[n][k]; tl[n][k][sg] = l[n][k]; }
        for (int i = 0; i < 4; i++) ta[n][k][sg][lane + 32 * i] = acc[n][k][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float r[2][P][4];
        for (int n = 0; n < 2; n++) for (int k = 0; k <= p.span && k < P; k++) {
            float M = NEG;
            for (int g = 0; g < NS; g++) M = max(M, tm[n][k][g]);
            float L = 0.0f, f[NS];
            for (int g = 0; g < NS; g++) { f[g] = precise::exp(tm[n][k][g] - M); L += tl[n][k][g] * f[g]; }
            for (int i = 0; i < 4; i++) {
                float v = 0.0f;
                for (int g = 0; g < NS; g++) v += ta[n][k][g][lane + 32 * i] * f[g];
                r[n][k][i] = v / L;
            }
        }
        for (int n = 0; n < 2; n++) {
            float o[4];
            for (int i = 0; i < 4; i++) o[i] = r[n][0][i];
            if (p.span > 0) {
                float gs = 0.0f, g[P];
                for (int k = 1; k <= p.span; k++) {
                    g[k] = precise::tanh(G[(j0 + n) * (p.span * NH) + (k - 1) * NH + h]);
                    gs += g[k];
                }
                for (int i = 0; i < 4; i++) {
                    o[i] = r[n][0][i] * (1.0f - gs);
                    for (int k = 1; k <= p.span; k++) o[i] += g[k] * r[n][k][i];
                }
            }
            for (int i = 0; i < 4; i++) out[(j0 + n) * D + h * HD + lane + 32 * i] = o[i];
        }
    }
}
#endif

// ---------------------------------------------------------------------------------------------- readout
// RMS norm of T rows (no gains). Grid (T), 256 threads.
kernel void d_rms(
    device const float* in  [[buffer(0)]],
    device float*       out [[buffer(1)]],
    uint j    [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[8];
    float v[8], ss = 0.0f;
    for (int e = 0; e < 8; e++) { v[e] = in[j * D + int(t) + 256 * e]; ss += v[e] * v[e]; }
    const float r = precise::rsqrt(block_sum<256>(ss, buf, lane, sg) / D + EPS);
    for (int e = 0; e < 8; e++) out[j * D + int(t) + 256 * e] = v[e] * r;
}

// The readout exchange (blk_mix, bidirectional): z = W rms(x) [8][64], 4 heads of 16, s = z_j · z_i / 4 +
// bias[h][j - i + 7], softmax over i, read_j = Σ_i s z_i. Grid (1), 32 threads (lane = (head, position)).
kernel void d_bmix(
    device const uchar* Wd   [[buffer(0)]],
    constant ulong&     bias [[buffer(1)]],   // [4][15] f32
    device const float* Z    [[buffer(2)]],   // [8][64]
    device float*       R    [[buffer(3)]],   // [8][64]
    uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(lane) / 8, j = int(lane) % 8;
    device const float* bs = (device const float*)(Wd + bias) + h * 15;
    float s[8], M = NEG;
    for (int i = 0; i < 8; i++) {
        float d = 0.0f;
        for (int e = 0; e < 16; e++) d += Z[j * 64 + h * 16 + e] * Z[i * 64 + h * 16 + e];
        s[i] = d / 4.0f + bs[j - i + 7];
        M = max(M, s[i]);
    }
    float L = 0.0f;
    for (int i = 0; i < 8; i++) { s[i] = precise::exp(s[i] - M); L += s[i]; }
    for (int e = 0; e < 16; e++) {
        float r = 0.0f;
        for (int i = 0; i < 8; i++) r += s[i] * Z[i * 64 + h * 16 + e];
        R[j * 64 + h * 16 + e] = r / L;
    }
}

// The readout read of full layer 24 (ro_ctx): query head h (one per cached kv head), block position j; q
// and k normed (one gain row each), both rotated (q at the horizon's position, k at its own), softmax over
// t < anchor. Grid (2, 8), ANS simdgroups.
struct DRo { ulong k, v, qg, kg; int anchor, maxS; };

kernel void d_roattn(
    device const uchar* Wd    [[buffer(0)]],
    constant DRo&       p     [[buffer(1)]],
    device const char*  cache [[buffer(2)]],
    device const float* Q     [[buffer(3)]],   // [8][256]
    device float*       out   [[buffer(4)]],   // [8][256]
    uint2 tg  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg.x), j = int(tg.y), a = p.anchor;
    device const float* qg = (device const float*)(Wd + p.qg);
    device const float* kg = (device const float*)(Wd + p.kg);
    float q[4];
    for (int i = 0; i < 4; i++) q[i] = Q[j * 256 + h * HD + lane + 32 * i];
    dhead_norm(q, qg, lane);
    rope(q, a + j, lane);
    device const char* kb8 = cache + p.k + size_t(h) * p.maxS * HD;
    device const char* vb8 = cache + p.v + size_t(h) * p.maxS * HD;
    device const float* ks = (device const float*)(cache + p.k + 2 * size_t(p.maxS) * HD) + h * p.maxS;
    device const float* vs = (device const float*)(cache + p.v + 2 * size_t(p.maxS) * HD) + h * p.maxS;
    const float scale = rsqrt(float(HD));
    float m = NEG, l = 0.0f, acc[4] = {0, 0, 0, 0};
    for (int t = int(sg); t < a; t += ANS) {
        float kk[4];
        const float sk = ks[t];
        for (int i = 0; i < 4; i++) kk[i] = float(kb8[size_t(t) * HD + lane + 32 * i]) * sk;
        dhead_norm(kk, kg, lane);
        rope(kk, t, lane);
        float dot = 0.0f;
        for (int i = 0; i < 4; i++) dot += q[i] * kk[i];
        const float sc = simd_sum(dot) * scale;
        const float sv = vs[t];
        const float mn = max(m, sc), c = precise::exp(m - mn), w = precise::exp(sc - mn);
        l = l * c + w;
        for (int i = 0; i < 4; i++) acc[i] = acc[i] * c + w * float(vb8[size_t(t) * HD + lane + 32 * i]) * sv;
        m = mn;
    }
    threadgroup float tm[ANS], tl[ANS], ta[ANS][HD];
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    for (int i = 0; i < 4; i++) ta[sg][lane + 32 * i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = NEG;
        for (int g = 0; g < ANS; g++) M = max(M, tm[g]);
        float L = 0.0f, f[ANS];
        for (int g = 0; g < ANS; g++) { f[g] = precise::exp(tm[g] - M); L += tl[g] * f[g]; }
        for (int i = 0; i < 4; i++) {
            float v = 0.0f;
            for (int g = 0; g < ANS; g++) v += ta[g][lane + 32 * i] * f[g];
            out[j * 256 + h * HD + lane + 32 * i] = L > 0.0f ? v / L : 0.0f;
        }
    }
}

// The end of the readout: x += pf (1 + pf_scale) · pf_gate[j], then the drafter's hidden h = rms(x).
// Grid (8), 256 threads.
struct DFin { ulong pf_scale, pf_gate; };
kernel void d_final(
    device const uchar* Wd  [[buffer(0)]],
    constant DFin&      p   [[buffer(1)]],
    device const float* pf  [[buffer(2)]],   // [D] the target's final normed state before the anchor
    device float*       X   [[buffer(3)]],
    device float*       HN  [[buffer(4)]],
    uint j    [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[8];
    device const float* sc = (device const float*)(Wd + p.pf_scale);
    const float g = ((device const float*)(Wd + p.pf_gate))[j];
    float v[8], ss = 0.0f;
    for (int e = 0; e < 8; e++) {
        const int d = int(t) + 256 * e;
        v[e] = X[j * D + d] + pf[d] * (1.0f + sc[d]) * g;
        ss += v[e] * v[e];
    }
    const float r = precise::rsqrt(block_sum<256>(ss, buf, lane, sg) / D + EPS);
    for (int e = 0; e < 8; e++) HN[j * D + int(t) + 256 * e] = v[e] * r;
}

// ---------------------------------------------------------------------------------------------- head
// Per drafted position: the log-softmax over the draft vocabulary's softcapped logits, and its top 16
// (values, vocabulary indices), best first. Grid (7), 1024 threads.
kernel void d_topk(
    device const float* logits [[buffer(0)]],   // [7][V]
    constant int&       V      [[buffer(1)]],
    device float*       u      [[buffer(2)]],   // [7][16]
    device int*         top    [[buffer(3)]],   // [7][16]
    uint j    [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[32];
    threadgroup float bv[32];
    threadgroup int bi[32];
    threadgroup int chosen[16];
    device const float* L = logits + size_t(j) * V;
#if TOPK1
    // One LOG read: maintain this thread's online log-sum-exp and sorted top 16 together. Rescaling each
    // thread's sum by its local maximum before the block reduction gives the same global log-sum-exp.
    float mx = NEG, se = 0.0f;
    float lv[16];
    int li[16];
    for (int q = 0; q < 16; q++) { lv[q] = NEG; li[q] = 0x7fffffff; }
    for (int i = int(t); i < V; i += 1024) {
        const float c = L[i];
        if (c > mx) {
            se = se * precise::exp(mx - c) + 1.0f;
            mx = c;
        } else {
            se += precise::exp(c - mx);
        }
        if (c > lv[15]) {
            int q = 15;
            while (q > 0 && c > lv[q - 1]) { lv[q] = lv[q - 1]; li[q] = li[q - 1]; q--; }
            lv[q] = c; li[q] = i;
        }
    }
    const float localMx = mx;
    mx = simd_max(mx);
    if (lane == 0) buf[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = simd_max(buf[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    se *= precise::exp(localMx - mx);
    const float lse = mx + precise::log(block_sum<1024>(se, buf, lane, sg));
    // A round takes every thread's next candidate.
#else
    float mx = NEG;
    for (int i = int(t); i < V; i += 1024) mx = max(mx, L[i]);
    mx = simd_max(mx);
    if (lane == 0) buf[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = simd_max(buf[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float se = 0.0f;
    for (int i = int(t); i < V; i += 1024) se += precise::exp(L[i] - mx);
    const float lse = mx + precise::log(block_sum<1024>(se, buf, lane, sg));
    // each thread's own top 16 of its V / 1024 values, sorted; a round takes every thread's next one
    float lv[16];
    int li[16];
    for (int q = 0; q < 16; q++) { lv[q] = NEG; li[q] = 0x7fffffff; }
    for (int i = int(t); i < V; i += 1024) {
        const float c = L[i];
        if (c > lv[15]) {
            int q = 15;
            while (q > 0 && c > lv[q - 1]) { lv[q] = lv[q - 1]; li[q] = li[q - 1]; q--; }
            lv[q] = c; li[q] = i;
        }
    }
#endif
    int head = 0;
    for (int r = 0; r < 16; r++) {
        float best = head < 16 ? lv[head] : NEG;
        int idx = head < 16 ? li[head] : 0x7fffffff;
        for (int off = 16; off > 0; off /= 2) {
            const float ob = simd_shuffle_down(best, ushort(off));
            const int oi = simd_shuffle_down(idx, ushort(off));
            if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
        }
        if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            best = bv[lane]; idx = bi[lane];
            for (int off = 16; off > 0; off /= 2) {
                const float ob = simd_shuffle_down(best, ushort(off));
                const int oi = simd_shuffle_down(idx, ushort(off));
                if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
            }
            if (lane == 0) {
                chosen[r] = idx;
                u[j * 16 + r] = best - lse;
                top[j * 16 + r] = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (head < 16 && li[head] == chosen[r]) head++;
    }
}

// ---------------------------------------------------------------------------------------------- selector
// DFlash 2's path selector, walked greedily from the anchor: at draft position p the candidates' score is
// u + <G_p ⊙ H(h_p), B(b)>, G_p = A(a_p) + O(path attention) + O2(pair) + O3(summary) over the path's tokens
// a_0 = anchor .. a_p. A(embed(token)) and B(embed(vocab)) come from tables (sel_atab [65536][256],
// sel_btab [32768][256], bf16); Qh(h) and H(h) for every position from dgemv. One threadgroup of 256 threads:
// thread r owns rank-component r. Writes the 7 drafted token ids.
struct DSel {
    ulong atab, btab, vocab, pathpos;
    ulong Qa[3], K[3], V[3], O[3], N1[3], N2[3], O2[3], Sg[3], Sw[3], O3[3];   // 4-bit 256 x 256 (w, s, b)
    int anchor, greedy;
};

inline float mv256(device const uchar* Wd, constant ulong* m, threadgroup const float* x, int r, int part) {
    // 4 threads a row: thread `part` takes inputs 64 part .. (one quantization group, 8 words); the quad sums
    device const uint* w = (device const uint*)(Wd + m[0]) + r * 32 + part * 8;
    const float s = float(((device const bfloat*)(Wd + m[1]))[r * 4 + part]);
    const float b = float(((device const bfloat*)(Wd + m[2]))[r * 4 + part]);
    float dq = 0.0f, xs = 0.0f;
    for (int k = 0; k < 8; k++) {
        const uint wv = w[k];
        for (int n = 0; n < 8; n++) {
            const float xv = x[part * 64 + k * 8 + n];
            dq += float((wv >> (4 * n)) & 0xFu) * xv;
            xs += xv;
        }
    }
    float acc = s * dq + b * xs;
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    return acc;
}

kernel void d_walk(
    device const uchar* Wd   [[buffer(0)]],
    constant DSel&      p    [[buffer(1)]],
    device const float* u    [[buffer(2)]],   // [7][16]
    device const int*   top  [[buffer(3)]],   // [7][16]
    device const float* QH   [[buffer(4)]],   // [7][256] Qh(h)
    device const float* HH   [[buffer(5)]],   // [7][256] H(h)
    device uint*        out  [[buffer(6)]],   // [7] drafted token ids
    device uint*        tout [[buffer(7)]],   // and the engine's token ids from the anchor's next position on
    device float*       gout [[buffer(8)]],   // [7][256] each position's gate G ⊙ H(h) (the confidence head's)
    device float*       cs   [[buffer(9)]],   // [7][4] its score features: max log p_sel, entropy, u_0, u_0 - u_1
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    // 1024 threads: rank component r = tid / 4 (its 4 threads hold the same values), quad member `part`
    const int r = int(tid) / 4, part = int(tid) % 4;
    const bool w0 = part == 0;
    device const bfloat* atab = (device const bfloat*)(Wd + p.atab);
    device const bfloat* btab = (device const bfloat*)(Wd + p.btab);
    device const int* vocab = (device const int*)(Wd + p.vocab);
    device const float* pp = (device const float*)(Wd + p.pathpos);
    threadgroup float A[8][256], Kp[8][256], Vp[8][256];
    threadgroup float tmp[256], g[256], scr[8][32];
    threadgroup int pick;
    float s = 0.0f;   // the summary's running state (component r)
    int tok = p.anchor;
    for (int pos = 0; pos < 7; pos++) {
        if (w0) A[pos][r] = float(atab[size_t(tok) * 256 + r]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.greedy) {
            if (tid == 0) pick = 0;
        } else {
            // the path attention: keys K(A_i + path_pos_i), values V(A_i), query Qh(h_p) + Qa(A_p)
            if (w0) tmp[r] = A[pos][r] + pp[min(pos, 7) * 256 + r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float kv = mv256(Wd, p.K, tmp, r, part);
            const float vv = mv256(Wd, p.V, A[pos], r, part);
            const float tq = QH[pos * 256 + r] + mv256(Wd, p.Qa, A[pos], r, part);
            if (w0) { Kp[pos][r] = kv; Vp[pos][r] = vv; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // 4 heads of 64 components: head hd = r / 64; scores over the path tokens 0 .. pos
            const int hd = r / 64;
            for (int i = 0; i <= pos; i++) {
                float d = w0 ? tq * Kp[i][r] : 0.0f;
                d = simd_sum(d);   // a simdgroup covers 8 components (32 threads / 4)
                if (lane == 0) scr[i][sg] = d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc[8], M = NEG;
            for (int i = 0; i <= pos; i++) {
                float d = 0.0f;
                for (int q = 0; q < 8; q++) d += scr[i][hd * 8 + q];   // 8 simdgroups a head
                sc[i] = d / 8.0f;
                M = max(M, sc[i]);
            }
            float L = 0.0f, att = 0.0f;
            for (int i = 0; i <= pos; i++) { const float e = precise::exp(sc[i] - M); L += e; att += e * Vp[i][r]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (w0) tmp[r] = att / L;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float ga = A[pos][r] + mv256(Wd, p.O, tmp, r, part);
            // the pair feature: relu(N1 A_p + N2 A_{p-1})
            float pr = mv256(Wd, p.N1, A[pos], r, part);
            if (pos > 0) pr += mv256(Wd, p.N2, A[pos - 1], r, part);
            // the summary: s = σ(Sg A_p) s + (1 - σ(Sg A_p)) tanh(Sw A_p)
            const float gg = 1.0f / (1.0f + precise::exp(-mv256(Wd, p.Sg, A[pos], r, part)));
            const float ww = precise::tanh(mv256(Wd, p.Sw, A[pos], r, part));
            s = ww + gg * (s - ww);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (w0) tmp[r] = max(pr, 0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ga += mv256(Wd, p.O2, tmp, r, part);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (w0) tmp[r] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ga += mv256(Wd, p.O3, tmp, r, part);
            if (w0) { g[r] = ga * HH[pos * 256 + r]; gout[pos * 256 + r] = g[r]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // score the 16 candidates: 2 simdgroups a candidate
            {
                const int c = int(sg) / 2;
                const int vi = top[pos * 16 + c];
                float d = 0.0f;
                for (int e = (int(sg) % 2) * 128 + int(lane); e < (int(sg) % 2) * 128 + 128; e += 32)
                    d += float(btab[size_t(vi) * 256 + e]) * g[e];
                d = simd_sum(d);
                if (lane == 0) scr[0][sg] = d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                int b = 0;
                float bs = NEG, sv[16];
                for (int c = 0; c < 16; c++) {
                    sv[c] = u[pos * 16 + c] + scr[0][2 * c] + scr[0][2 * c + 1];
                    if (sv[c] > bs) { bs = sv[c]; b = c; }
                }
                pick = b;
                // the confidence head's scalars: the selector's log-softmax over its candidates (its pick's log-prob
                // and its entropy) and the drafter's own top-1 log-prob and top-1 / top-2 margin
                float z = 0.0f;
                for (int c = 0; c < 16; c++) z += precise::exp(sv[c] - bs);
                const float lse = bs + precise::log(z);
                float ent = 0.0f;
                for (int c = 0; c < 16; c++) { const float l = sv[c] - lse; ent -= precise::exp(l) * l; }
                cs[pos * 4 + 0] = bs - lse;
                cs[pos * 4 + 1] = ent;
                cs[pos * 4 + 2] = u[pos * 16];
                cs[pos * 4 + 3] = u[pos * 16] - u[pos * 16 + 1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tok = vocab[top[pos * 16 + pick]];
        if (tid == 0) { out[pos] = uint(tok); tout[pos] = uint(tok); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------- confidence head
// DSpark's confidence head (the drafter's conf.*), for the greedy verifier: per drafted position p (block position
// p + 1), c_p = σ(w_h · rms(h) + w_g · g + w_s · scalars + bias[p + 1]), the probability that the target accepts
// the walk's pick there given every earlier draft accepted. h the drafter's normed final state (HN), g the walk's
// gate, the scalars its score features (cs). Grid (7), 256 threads.
struct DConf { ulong wh, wg, ws, bias; };

kernel void d_conf(
    device const uchar* Wd  [[buffer(0)]],
    constant DConf&     p   [[buffer(1)]],
    device const float* HN  [[buffer(2)]],   // [8][D]
    device const float* G   [[buffer(3)]],   // [7][256]
    device const float* cs  [[buffer(4)]],   // [7][4]
    device float*       out [[buffer(5)]],   // [7] c_p
    device float*       comp [[buffer(6)]],  // [7][6] its terms: w_h · rms(h), w_g · g, the 4 scalars (a refit's features)
    uint j    [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[8];
    device const float* wh = (device const float*)(Wd + p.wh);
    device const float* wg = (device const float*)(Wd + p.wg);
    device const float* h = HN + (j + 1) * D;
    float ss = 0.0f, dh = 0.0f;
    for (int e = 0; e < 8; e++) {
        const int d = int(t) + 256 * e;
        ss += h[d] * h[d];
        dh += h[d] * wh[d];
    }
    ss = block_sum<256>(ss, buf, lane, sg);
    dh = block_sum<256>(dh, buf, lane, sg);
    const float dg = block_sum<256>(G[j * 256 + t] * wg[t], buf, lane, sg);
    if (t == 0) {
        device const float* ws = (device const float*)(Wd + p.ws);
        const float zh = dh * precise::rsqrt(ss / D + 1e-6f);
        float z = zh + dg + ((device const float*)(Wd + p.bias))[j + 1];
        for (int k = 0; k < 4; k++) z += ws[k] * cs[j * 4 + k];
        out[j] = 1.0f / (1.0f + precise::exp(-z));
        comp[j * 6 + 0] = zh;
        comp[j * 6 + 1] = dg;
        for (int k = 0; k < 4; k++) comp[j * 6 + 2 + k] = cs[j * 4 + k];
    }
}
