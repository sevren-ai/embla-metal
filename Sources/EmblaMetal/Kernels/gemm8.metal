// Y = X Wᵀ for up to 8 tokens (a speculative block's verification chunk): gemm.metal's interface (X bf16,
// the same EPI, EXPERTS and GATHER), on 8x8 simdgroup matrices split over K as the drafter's dgemm8. A
// threadgroup owns 8 rows of W; its GSG simdgroups each take a share of the 8-input tiles: a lane dequantizes
// its 2 elements of the 8 rows x 8 inputs tile into the fragment and loads its 2 elements of the 8 inputs x
// 8 tokens X tile, one multiply-accumulate a tile; the partial sums meet in threadgroup memory. A routed
// expert's tile has at most 8 entries here (each token routes to an expert at most once).
// Grid (ceil(O / 8), 1 or the expert tiles), 32 · GSG threads.
//
// EPI: 0 y = bf16, 1 y = relu(bf16)² as bf16, 2 y (f32) += bf16, 3 y = bf16 as f32, 4 y = f32.

#include <metal_simdgroup_matrix>

#ifndef EPI
#define EPI 0
#endif
#ifndef EXPERTS
#define EXPERTS 0
#endif
#ifndef GATHER
#define GATHER 0
#endif
#ifndef GSG
#define GSG 8
#endif

struct GemmParams {
    int T, O, ldx, ldy, K, pad0, pad1, pad2;
    ulong3 ew;
};

kernel void gemm8(
    device const uchar*  W      [[buffer(0)]],
    constant ulong3&     wo     [[buffer(1)]],
    device const bfloat* X      [[buffer(2)]],
    device void*         Y      [[buffer(3)]],
    constant GemmParams& gp     [[buffer(4)]],
    device const int4*   tiles  [[buffer(5)]],
    device const int*    ntiles [[buffer(6)]],
    device const int*    xrow   [[buffer(7)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  t   [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const int O = gp.O, K = gp.K, KW = K / 8, KG = K / 64;
    int m0 = 0, T = gp.T;
    ulong3 off = wo;
#if EXPERTS
    if (int(tg.y) >= ntiles[0]) return;
    const int4 tile = tiles[tg.y];
    off += ulong(tile.x) * gp.ew;
    m0 = tile.y;
    T = tile.y + tile.z;
#endif
    device const uint*   w  = (device const uint*)(W + off.x);
    device const bfloat* sc = (device const bfloat*)(W + off.y);
    device const bfloat* bs = (device const bfloat*)(W + off.z);
    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short(lane / 2) % 4, fn = (qid & 2) * 2 + short(lane % 2) * 2;
    const int n0 = int(tg.x) * 8, n = min(n0 + fm, O - 1);
    const int i0 = int(sg) * KW / GSG, i1 = (int(sg) + 1) * KW / GSG;
    const int ma = m0 + fn, mb = m0 + fn + 1;
    const bool ta = ma < T, tb = mb < T;
    const int xa = GATHER ? (ta ? xrow[ma] : 0) : (ta ? ma : 0);
    const int xb = GATHER ? (tb ? xrow[mb] : 0) : (tb ? mb : 0);
    device const bfloat* x0 = X + size_t(xa) * gp.ldx + fm;
    device const bfloat* x1 = X + size_t(xb) * gp.ldx + fm;
    device const uint* wr = w + size_t(n) * KW;
    device const bfloat* sr = sc + size_t(n) * KG;
    device const bfloat* br = bs + size_t(n) * KG;
    simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    int i = i0;
    for (; i + 4 <= i1; i += 4) {
        uint wv[4];
        float s[4], b[4], va[4], vb[4];
        for (int u = 0; u < 4; u++) {
            wv[u] = wr[i + u];
            s[u] = float(sr[(i + u) / 8]);
            b[u] = float(br[(i + u) / 8]);
            va[u] = ta ? float(x0[(i + u) * 8]) : 0.0f;
            vb[u] = tb ? float(x1[(i + u) * 8]) : 0.0f;
        }
        for (int u = 0; u < 4; u++) {
            simdgroup_float8x8 a, x;
            a.thread_elements()[0] = s[u] * float((wv[u] >> (4 * fn)) & 0xFu) + b[u];
            a.thread_elements()[1] = s[u] * float((wv[u] >> (4 * (fn + 1))) & 0xFu) + b[u];
            x.thread_elements()[0] = va[u];
            x.thread_elements()[1] = vb[u];
            simdgroup_multiply_accumulate(c, a, x, c);
        }
    }
    for (; i < i1; i++) {
        const uint word = wr[i];
        const float s = float(sr[i / 8]), b = float(br[i / 8]);
        simdgroup_float8x8 a, x;
        a.thread_elements()[0] = s * float((word >> (4 * fn)) & 0xFu) + b;
        a.thread_elements()[1] = s * float((word >> (4 * (fn + 1))) & 0xFu) + b;
        x.thread_elements()[0] = ta ? float(x0[i * 8]) : 0.0f;
        x.thread_elements()[1] = tb ? float(x1[i * 8]) : 0.0f;
        simdgroup_multiply_accumulate(c, a, x, c);
    }
    threadgroup float part[GSG][8][9];
    part[sg][fm][fn] = c.thread_elements()[0];
    part[sg][fm][fn + 1] = c.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= 64) return;
    const int row = int(t) / 8, tok = int(t) % 8, m = m0 + tok, nn = n0 + row;
    if (m >= T || nn >= O) return;
    float v = 0.0f;
    for (int g = 0; g < GSG; g++) v += part[g][row][tok];
    const size_t at = size_t(m) * gp.ldy + nn;
#if EPI == 0
    ((device bfloat*)Y)[at] = bfloat(v);
#elif EPI == 1
    const float u = max(bf(v), 0.0f);
    ((device bfloat*)Y)[at] = bfloat(u * u);
#elif EPI == 2
    ((device float*)Y)[at] += bf(v);
#elif EPI == 3
    ((device float*)Y)[at] = bf(v);
#else
    ((device float*)Y)[at] = v;
#endif
}

// The stacked q/k/v segments of a layer (gemv.metal's Seg: each a 4-bit matrix of 2048 inputs with its own
// input columns of X and output columns of Y) as one gemm8 dispatch, Y bf16. Grid (rows / 8).
struct Seg {
    ulong w, s, b;
    uint end, x, y, pad;
};

kernel void gemm8_seg(
    device const uchar*  W    [[buffer(0)]],
    constant Seg*        segs [[buffer(1)]],
    device const bfloat* X    [[buffer(2)]],
    device bfloat*       Y    [[buffer(3)]],
    constant int4&       p    [[buffer(4)]],   // T, segments, ldx, ldy
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int K = 2048, KW = K / 8, KG = K / 64;
    const int T = p.x, r0 = int(tg) * 8;
    int si = 0, start = 0;
    while (si < p.y && r0 >= int(segs[si].end)) { start = int(segs[si].end); si++; }
    const Seg sgm = segs[si];
    device const uint*   w  = (device const uint*)(W + sgm.w);
    device const bfloat* sc = (device const bfloat*)(W + sgm.s);
    device const bfloat* bs = (device const bfloat*)(W + sgm.b);
    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short(lane / 2) % 4, fn = (qid & 2) * 2 + short(lane % 2) * 2;
    const int n = r0 - start + fm;
    const int i0 = int(sg) * KW / GSG, i1 = (int(sg) + 1) * KW / GSG;
    const bool ta = fn < T, tb = fn + 1 < T;
    device const bfloat* x0 = X + size_t(ta ? fn : 0) * p.z + sgm.x + fm;
    device const bfloat* x1 = X + size_t(tb ? fn + 1 : 0) * p.z + sgm.x + fm;
    device const uint* wr = w + size_t(n) * KW;
    device const bfloat* sr = sc + size_t(n) * KG;
    device const bfloat* br = bs + size_t(n) * KG;
    simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int i = i0; i < i1; i += 4) {
        uint wv[4];
        float s[4], b[4], va[4], vb[4];
        for (int u = 0; u < 4; u++) {
            wv[u] = wr[i + u];
            s[u] = float(sr[(i + u) / 8]);
            b[u] = float(br[(i + u) / 8]);
            va[u] = ta ? float(x0[(i + u) * 8]) : 0.0f;
            vb[u] = tb ? float(x1[(i + u) * 8]) : 0.0f;
        }
        for (int u = 0; u < 4; u++) {
            simdgroup_float8x8 a, x;
            a.thread_elements()[0] = s[u] * float((wv[u] >> (4 * fn)) & 0xFu) + b[u];
            a.thread_elements()[1] = s[u] * float((wv[u] >> (4 * (fn + 1))) & 0xFu) + b[u];
            x.thread_elements()[0] = va[u];
            x.thread_elements()[1] = vb[u];
            simdgroup_multiply_accumulate(c, a, x, c);
        }
    }
    threadgroup float part[GSG][8][9];
    part[sg][fm][fn] = c.thread_elements()[0];
    part[sg][fm][fn + 1] = c.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= 64) return;
    const int row = int(t) / 8, tok = int(t) % 8;
    if (tok >= T) return;
    float v = 0.0f;
    for (int g = 0; g < GSG; g++) v += part[g][row][tok];
    Y[size_t(tok) * p.w + sgm.y + (r0 - start) + row] = bfloat(v);
}

// gemvt: the decode step's GEMV (common.metal's GemvRows: a row's words loaded once, coalesced, before x
// is read) for up to 8 tokens: the rows stay in registers while every token's input is dotted with them.
// K = 2048. Plain (gemm.metal's interface, EPI) and stacked segments (gemvt_seg, bf16 out).
// Grid (O / (8 · GVR)), 256 threads.
#ifndef GVR
#define GVR 4
#endif
kernel void gemvt(
    device const uchar*  W      [[buffer(0)]],
    constant ulong3&     wo     [[buffer(1)]],
    device const bfloat* X      [[buffer(2)]],
    device void*         Y      [[buffer(3)]],
    constant GemmParams& gp     [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int r0 = (int(tg) * 8 + int(sg)) * GVR;
    if (r0 >= gp.O) return;
    GemvRows<GVR> rows;
    rows.load((device const uint4*)(W + wo.x), (device const bfloat*)(W + wo.y), (device const bfloat*)(W + wo.z), r0, lane);
    for (int t = 0; t < gp.T; t++) {
        float acc[GVR];
        rows.dot((device const bfloat4*)(X + size_t(t) * gp.ldx), lane, acc);
        if (lane == 0) {
            for (int u = 0; u < GVR; u++) {
                const size_t at = size_t(t) * gp.ldy + r0 + u;
                const float v = acc[u];
#if EPI == 0
                ((device bfloat*)Y)[at] = bfloat(v);
#elif EPI == 1
                const float q = max(bf(v), 0.0f);
                ((device bfloat*)Y)[at] = bfloat(q * q);
#elif EPI == 2
                ((device float*)Y)[at] += bf(v);
#elif EPI == 3
                ((device float*)Y)[at] = bf(v);
#else
                ((device float*)Y)[at] = v;
#endif
            }
        }
    }
}

kernel void gemvt_seg(
    device const uchar*  W    [[buffer(0)]],
    constant Seg*        segs [[buffer(1)]],
    device const bfloat* X    [[buffer(2)]],
    device bfloat*       Y    [[buffer(3)]],
    constant int4&       p    [[buffer(4)]],   // T, segments, ldx, ldy
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int row0 = (int(tg) * 8 + int(sg)) * GVR;
    int si = 0, start = 0;
    while (si < p.y && row0 >= int(segs[si].end)) { start = int(segs[si].end); si++; }
    if (si >= p.y) return;
    const Seg s = segs[si];
    const int r0 = row0 - start;
    GemvRows<GVR> rows;
    rows.load((device const uint4*)(W + s.w), (device const bfloat*)(W + s.s), (device const bfloat*)(W + s.b), r0, lane);
    for (int t = 0; t < p.x; t++) {
        float acc[GVR];
        rows.dot((device const bfloat4*)(X + size_t(t) * p.z + s.x), lane, acc);
        if (lane == 0) for (int u = 0; u < GVR; u++) Y[size_t(t) * p.w + s.y + r0 + u] = bfloat(acc[u]);
    }
}

// gemvt with the rows dequantized once: a lane's 64 inputs of each of its GVR rows as floats (s q + b) in
// registers, then one FMA a weight a token. The words are loaded as GemvRows does (coalesced uint4s).
template <int R>
struct DqRows {
    float w[R][64];
    void load(device const uint4* wq, device const bfloat* sc, device const bfloat* bs, int r0, uint lane) {
        for (int u = 0; u < R; u++) {
            const size_t r = size_t(r0 + u);
            for (int j = 0; j < 2; j++) {
                const int c = int(lane) + 32 * j;
                const uint4 q = wq[r * 64 + c];
                const float a = float(sc[r * 32 + c / 2]), b = float(bs[r * 32 + c / 2]);
                const uint v[4] = {q.x, q.y, q.z, q.w};
                for (int k = 0; k < 4; k++)
                    for (int n = 0; n < 8; n++) w[u][32 * j + 8 * k + n] = a * float((v[k] >> (4 * n)) & 0xFu) + b;
            }
        }
    }
    void dot(device const bfloat4* x4, uint lane, thread float* acc) {
        for (int u = 0; u < R; u++) acc[u] = 0.0f;
        for (int j = 0; j < 2; j++) {
            for (int e = 0; e < 8; e++) {
                const float4 xv = float4(x4[(int(lane) + 32 * j) * 8 + e]);
                for (int u = 0; u < R; u++) {
                    acc[u] += w[u][32 * j + 4 * e] * xv.x + w[u][32 * j + 4 * e + 1] * xv.y
                            + w[u][32 * j + 4 * e + 2] * xv.z + w[u][32 * j + 4 * e + 3] * xv.w;
                }
            }
        }
        for (int u = 0; u < R; u++) acc[u] = simd_sum(acc[u]);
    }
};

kernel void gemvd(
    device const uchar*  W      [[buffer(0)]],
    constant ulong3&     wo     [[buffer(1)]],
    device const bfloat* X      [[buffer(2)]],
    device void*         Y      [[buffer(3)]],
    constant GemmParams& gp     [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int r0 = (int(tg) * 8 + int(sg)) * GVR;
    if (r0 >= gp.O) return;
    DqRows<GVR> rows;
    rows.load((device const uint4*)(W + wo.x), (device const bfloat*)(W + wo.y), (device const bfloat*)(W + wo.z), r0, lane);
    for (int t = 0; t < gp.T; t++) {
        float acc[GVR];
        rows.dot((device const bfloat4*)(X + size_t(t) * gp.ldx), lane, acc);
        if (lane == 0) {
            for (int u = 0; u < GVR; u++) {
                const size_t at = size_t(t) * gp.ldy + r0 + u;
                const float v = acc[u];
#if EPI == 0
                ((device bfloat*)Y)[at] = bfloat(v);
#elif EPI == 1
                const float q = max(bf(v), 0.0f);
                ((device bfloat*)Y)[at] = bfloat(q * q);
#elif EPI == 2
                ((device float*)Y)[at] += bf(v);
#elif EPI == 3
                ((device float*)Y)[at] = bf(v);
#else
                ((device float*)Y)[at] = v;
#endif
            }
        }
    }
}

kernel void gemvd_seg(
    device const uchar*  W    [[buffer(0)]],
    constant Seg*        segs [[buffer(1)]],
    device const bfloat* X    [[buffer(2)]],
    device bfloat*       Y    [[buffer(3)]],
    constant int4&       p    [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int row0 = (int(tg) * 8 + int(sg)) * GVR;
    int si = 0, start = 0;
    while (si < p.y && row0 >= int(segs[si].end)) { start = int(segs[si].end); si++; }
    if (si >= p.y) return;
    const Seg s = segs[si];
    const int r0 = row0 - start;
    DqRows<GVR> rows;
    rows.load((device const uint4*)(W + s.w), (device const bfloat*)(W + s.s), (device const bfloat*)(W + s.b), r0, lane);
    for (int t = 0; t < p.x; t++) {
        float acc[GVR];
        rows.dot((device const bfloat4*)(X + size_t(t) * p.z + s.x), lane, acc);
        if (lane == 0) for (int u = 0; u < GVR; u++) Y[size_t(t) * p.w + s.y + r0 + u] = bfloat(acc[u]);
    }
}

// gemvt with the tokens' inputs staged in threadgroup memory, 4 tokens at a time (16 KB), shared by the
// threadgroup's 8 simdgroups: each input is read from device memory once a threadgroup, not once a simdgroup.
template <int R>
inline void gemvs_rows(GemvRows<R> rows, device const bfloat* X, int ldx, int T, threadgroup bfloat (*xs)[D],
                       uint t, uint lane, thread float (*acc)[8]) {
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int n = min(4, T - t0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(t); i < n * (D / 4); i += 256) {
            const int k = i / (D / 4), c = i % (D / 4);
            ((threadgroup bfloat4*)xs[k])[c] = ((device const bfloat4*)(X + size_t(t0 + k) * ldx))[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < n; k++) {
            float a[R];
            rows.dot((threadgroup const bfloat4*)xs[k], lane, a);
            for (int u = 0; u < R; u++) acc[u][t0 + k] = a[u];
        }
    }
}

kernel void gemvs(
    device const uchar*  W      [[buffer(0)]],
    constant ulong3&     wo     [[buffer(1)]],
    device const bfloat* X      [[buffer(2)]],
    device void*         Y      [[buffer(3)]],
    constant GemmParams& gp     [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat xs[4][D];
    const int r0 = (int(tg) * 8 + int(sg)) * GVR;
    GemvRows<GVR> rows;
    rows.load((device const uint4*)(W + wo.x), (device const bfloat*)(W + wo.y), (device const bfloat*)(W + wo.z), min(r0, gp.O - GVR), lane);
    float acc[GVR][8];
    gemvs_rows<GVR>(rows, X, gp.ldx, gp.T, xs, t, lane, acc);
    if (lane != 0 || r0 >= gp.O) return;
    for (int tk = 0; tk < gp.T; tk++) {
        for (int u = 0; u < GVR; u++) {
            const size_t at = size_t(tk) * gp.ldy + r0 + u;
            const float v = acc[u][tk];
#if EPI == 0
            ((device bfloat*)Y)[at] = bfloat(v);
#elif EPI == 1
            const float q = max(bf(v), 0.0f);
            ((device bfloat*)Y)[at] = bfloat(q * q);
#elif EPI == 2
            ((device float*)Y)[at] += bf(v);
#elif EPI == 3
            ((device float*)Y)[at] = bf(v);
#else
            ((device float*)Y)[at] = v;
#endif
        }
    }
}

kernel void gemvs_seg(
    device const uchar*  W    [[buffer(0)]],
    constant Seg*        segs [[buffer(1)]],
    device const bfloat* X    [[buffer(2)]],
    device bfloat*       Y    [[buffer(3)]],
    constant int4&       p    [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // a threadgroup's 8 · GVR rows lie in one segment (segment ends are multiples of 512)
    threadgroup bfloat xs[4][D];
    const int row0 = (int(tg) * 8 + int(sg)) * GVR;
    int si = 0, start = 0;
    while (si < p.y - 1 && row0 >= int(segs[si].end)) { start = int(segs[si].end); si++; }
    const Seg s = segs[si];
    const int r0 = row0 - start;
    GemvRows<GVR> rows;
    rows.load((device const uint4*)(W + s.w), (device const bfloat*)(W + s.s), (device const bfloat*)(W + s.b), r0, lane);
    float acc[GVR][8];
    gemvs_rows<GVR>(rows, X + s.x, p.z, p.x, xs, t, lane, acc);
    if (lane != 0) return;
    for (int tk = 0; tk < p.x; tk++)
        for (int u = 0; u < GVR; u++) Y[size_t(tk) * p.w + s.y + r0 + u] = bfloat(acc[u][tk]);
}

// gemm8 with RB blocks of 8 rows a simdgroup: one load of the X tile feeds RB multiplies.
#ifndef RB
#define RB 2
#endif
#ifndef FOLD
#define FOLD 1
#endif
inline void mm8_rows(thread simdgroup_float8x8* c, device const uint* w, device const bfloat* sc, device const bfloat* bs,
                     int KW, int KG, int n0, int O, device const bfloat* x0, device const bfloat* x1, bool ta, bool tb,
                     int i0, int i1, short fm, short fn) {
    // a step is one quantization group (8 tiles of 8 inputs): a lane loads its row's 8 words as two uint4 and
    // the group's scale and bias once, then 8 multiply-accumulates a row block
    device const uint4* wr[RB];
    device const bfloat* sr[RB];
    device const bfloat* br[RB];
    for (int r = 0; r < RB; r++) {
        const int n = min(n0 + 8 * r + fm, O - 1);
        wr[r] = (device const uint4*)(w + size_t(n) * KW);
        sr[r] = sc + size_t(n) * KG;
        br[r] = bs + size_t(n) * KG;
    }
    for (int i = i0; i < i1; i += 8) {
        float va[8], vb[8];
        for (int u = 0; u < 8; u++) {
            va[u] = ta ? float(x0[(i + u) * 8]) : 0.0f;
            vb[u] = tb ? float(x1[(i + u) * 8]) : 0.0f;
        }
#if FOLD
        // the codes multiplied raw; each row's scale and bias applied once a group: c += s (Q X) + b Σ_k X.
        // The group's input sums of tokens fn, fn + 1: this lane's 8 inputs, summed over the 8 lanes of each
        // token (lane bits 1, 2 and 4 select the input row fm)
        float sa = 0.0f, sb = 0.0f;
        for (int u = 0; u < 8; u++) { sa += va[u]; sb += vb[u]; }
        sa += simd_shuffle_xor(sa, 2); sa += simd_shuffle_xor(sa, 4); sa += simd_shuffle_xor(sa, 16);
        sb += simd_shuffle_xor(sb, 2); sb += simd_shuffle_xor(sb, 4); sb += simd_shuffle_xor(sb, 16);
        simdgroup_float8x8 xf[8];
        for (int u = 0; u < 8; u++) {
            xf[u].thread_elements()[0] = va[u];
            xf[u].thread_elements()[1] = vb[u];
        }
        for (int r = 0; r < RB; r++) {
            const uint4 q0 = wr[r][i / 4], q1 = wr[r][i / 4 + 1];
            // rows fm's scale and bias: C's elements (row fm, tokens fn, fn + 1) are this lane's
            const float s = float(sr[r][i / 8]), b = float(br[r][i / 8]);
            const uint wv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            simdgroup_float8x8 tq = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int u = 0; u < 8; u++) {
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float((wv[u] >> (4 * fn)) & 0xFu);
                a.thread_elements()[1] = float((wv[u] >> (4 * (fn + 1))) & 0xFu);
                simdgroup_multiply_accumulate(tq, a, xf[u], tq);
            }
            c[r].thread_elements()[0] += s * tq.thread_elements()[0] + b * sa;
            c[r].thread_elements()[1] += s * tq.thread_elements()[1] + b * sb;
        }
#else
        for (int r = 0; r < RB; r++) {
            const uint4 q0 = wr[r][i / 4], q1 = wr[r][i / 4 + 1];
            const float s = float(sr[r][i / 8]), b = float(br[r][i / 8]);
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
#endif
    }
}

kernel void gemm8r(
    device const uchar*  W      [[buffer(0)]],
    constant ulong3&     wo     [[buffer(1)]],
    device const bfloat* X      [[buffer(2)]],
    device void*         Y      [[buffer(3)]],
    constant GemmParams& gp     [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int O = gp.O, K = gp.K, KW = K / 8, KG = K / 64, T = gp.T;
    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short(lane / 2) % 4, fn = (qid & 2) * 2 + short(lane % 2) * 2;
    const int n0 = int(tg) * 8 * RB;
    // K split into GSG ranges of whole 4-tile steps
    const int steps = KW / 8, i0 = int(sg) * steps / GSG * 8, i1 = (int(sg) + 1) * steps / GSG * 8;
    const bool ta = fn < T, tb = fn + 1 < T;
    device const bfloat* x0 = X + size_t(ta ? fn : 0) * gp.ldx + fm;
    device const bfloat* x1 = X + size_t(tb ? fn + 1 : 0) * gp.ldx + fm;
    simdgroup_float8x8 c[RB];
    for (int r = 0; r < RB; r++) c[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    mm8_rows(c, (device const uint*)(W + wo.x), (device const bfloat*)(W + wo.y), (device const bfloat*)(W + wo.z),
             KW, KG, n0, O, x0, x1, ta, tb, i0, i1, fm, fn);
    threadgroup float part[GSG][RB][8][9];
    for (int r = 0; r < RB; r++) {
        part[sg][r][fm][fn] = c[r].thread_elements()[0];
        part[sg][r][fm][fn + 1] = c[r].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(t); e < RB * 64; e += 32 * GSG) {
        const int r = e / 64, row = (e / 8) % 8, tok = e % 8, nn = n0 + 8 * r + row;
        if (tok >= T || nn >= O) continue;
        float v = 0.0f;
        for (int g = 0; g < GSG; g++) v += part[g][r][row][tok];
        const size_t at = size_t(tok) * gp.ldy + nn;
#if EPI == 0
        ((device bfloat*)Y)[at] = bfloat(v);
#elif EPI == 1
        const float q = max(bf(v), 0.0f);
        ((device bfloat*)Y)[at] = bfloat(q * q);
#elif EPI == 2
        ((device float*)Y)[at] += bf(v);
#elif EPI == 3
        ((device float*)Y)[at] = bf(v);
#else
        ((device float*)Y)[at] = v;
#endif
    }
}

kernel void gemm8r_seg(
    device const uchar*  W    [[buffer(0)]],
    constant Seg*        segs [[buffer(1)]],
    device const bfloat* X    [[buffer(2)]],
    device bfloat*       Y    [[buffer(3)]],
    constant int4&       p    [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int K = 2048, KW = K / 8, KG = K / 64;
    const int T = p.x, row0 = int(tg) * 8 * RB;
    int si = 0, start = 0;
    while (si < p.y - 1 && row0 >= int(segs[si].end)) { start = int(segs[si].end); si++; }
    const Seg s = segs[si];
    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short(lane / 2) % 4, fn = (qid & 2) * 2 + short(lane % 2) * 2;
    const int steps = KW / 8, i0 = int(sg) * steps / GSG * 8, i1 = (int(sg) + 1) * steps / GSG * 8;
    const bool ta = fn < T, tb = fn + 1 < T;
    device const bfloat* x0 = X + size_t(ta ? fn : 0) * p.z + s.x + fm;
    device const bfloat* x1 = X + size_t(tb ? fn + 1 : 0) * p.z + s.x + fm;
    simdgroup_float8x8 c[RB];
    for (int r = 0; r < RB; r++) c[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    mm8_rows(c, (device const uint*)(W + s.w), (device const bfloat*)(W + s.s), (device const bfloat*)(W + s.b),
             KW, KG, row0 - start, 1 << 30, x0, x1, ta, tb, i0, i1, fm, fn);
    threadgroup float part[GSG][RB][8][9];
    for (int r = 0; r < RB; r++) {
        part[sg][r][fm][fn] = c[r].thread_elements()[0];
        part[sg][r][fm][fn + 1] = c[r].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(t); e < RB * 64; e += 32 * GSG) {
        const int r = e / 64, row = (e / 8) % 8, tok = e % 8;
        if (tok >= T) continue;
        float v = 0.0f;
        for (int g = 0; g < GSG; g++) v += part[g][r][row][tok];
        Y[size_t(tok) * p.w + s.y + (row0 - start) + 8 * r + row] = bfloat(v);
    }
}
