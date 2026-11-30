#include <metal_simdgroup_matrix>
// Prefill: the per-token pieces of the prefill half (layers 0 to 15, layer 16's K/V) for a chunk
// of T prompt tokens at positions p0 .. p0 + T - 1, a threadgroup row per token. The matrices go
// through gemm.metal; these kernels are batched counterparts of the decode ones.

constant constexpr int RING = 4096, HRING = 4096, E = 96, TOPK = 8, F = 512;
#ifndef TILE_ENTRIES
#define TILE_ENTRIES 32   // entries of an expert tile: the GEMM's BM
#endif

// The tokens' embedding rows, RMS-normed, into each token's source 0. Grid (1, T), 256 threads.
kernel void embed_b(
    device const uchar*  W     [[buffer(0)]],
    constant ulong3&     off   [[buffer(1)]],
    device const uint*   token [[buffer(2)]],
    device bfloat*       state [[buffer(3)]],   // [T][NSRC][D]
    constant int&        p0    [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[8];
    const size_t row = token[p0 + int(tg.y)];
    const uint word = ((device const uint*)(W + off.x))[row * (D / 8) + t];
    const float sc = float(((device const bfloat*)(W + off.y))[row * (D / 64) + t / 8]);
    const float bs = float(((device const bfloat*)(W + off.z))[row * (D / 64) + t / 8]);
    float v[8], ss = 0.0f;
    for (int n = 0; n < 8; n++) {
        v[n] = bf(float((word >> (4 * n)) & 0xFu) * sc + bs);
        ss += v[n] * v[n];
    }
    const float r = precise::rsqrt(block_sum<256>(ss, buf, lane, sg) / D + EPS);
    for (int n = 0; n < 8; n++) state[size_t(tg.y) * NSRC * D + t * 8 + n] = bfloat(v[n] * r);
}

// Engram, first half: the gate and g·W_v e (to gated) and its RMS norm (to the history ring at the
// token's position). Grid (1, T), 1024 threads.
kernel void engram_gate_b(
    device const bfloat* kv    [[buffer(0)]],   // [T][2][D]: W_k e, W_v e
    device const bfloat* he    [[buffer(1)]],   // [T][3][D]: the engram mix (not normed)
    device bfloat*       gated [[buffer(2)]],   // [T][D]
    device bfloat*       hist  [[buffer(3)]],   // [HRING][D]
    constant int&        p0    [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    constexpr int TG = 1024, E2 = D / TG;
    threadgroup float buf[32];
    const int tok = int(tg.y), pos = p0 + tok;
    kv += size_t(tok) * 2 * D;
    he += size_t(tok) * NMIX * D;
    float key[E2], val[E2], kk = 0.0f, xx = 0.0f, kx = 0.0f;
    for (int e = 0; e < E2; e++) {
        const int d = int(t) + e * TG;
        key[e] = float(kv[d]);
        val[e] = float(kv[D + d]);
        const float h = float(he[d]);
        kk += key[e] * key[e];
        xx += h * h;
        kx += key[e] * h;
    }
    kk = block_sum<TG>(kk, buf, lane, sg);
    xx = block_sum<TG>(xx, buf, lane, sg);
    kx = block_sum<TG>(kx, buf, lane, sg);
    const float z = kx * precise::rsqrt(kk / D + EPS32) * precise::rsqrt(xx / D + EPS32) / precise::sqrt(float(D));
    const float a = sign(z) * precise::sqrt(fabs(z) + 1e-6f);
    const float g = bf(1.0f / (1.0f + precise::exp(-a)));
    float gv[E2], ss = 0.0f;
    for (int e = 0; e < E2; e++) {
        gv[e] = bf(g * val[e]);
        ss += gv[e] * gv[e];
    }
    const float r = precise::rsqrt(block_sum<TG>(ss, buf, lane, sg) / D + EPS32);
    for (int e = 0; e < E2; e++) {
        const int d = int(t) + e * TG;
        gated[size_t(tok) * D + d] = bfloat(gv[e]);
        hist[size_t(pos % HRING) * D + d] = bfloat(bf(gv[e] * r));
    }
}

// Engram, second half: gated + silu(conv) over the history ring, into source 1. Grid (D / 256, T).
kernel void engram_conv_b(
    device const bfloat* gated [[buffer(0)]],
    device const bfloat* hist  [[buffer(1)]],
    device const bfloat* convw [[buffer(2)]],   // [D, 4]
    device bfloat*       state [[buffer(3)]],   // [T][NSRC][D]
    constant int&        p0    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int d = int(gid.x), tok = int(gid.y), pos = p0 + tok;
    float conv = 0.0f;
    for (int i = 0; i < 4; i++) {
        const int tp = pos - (3 - i) * 3;
        const float v = tp >= 0 ? float(hist[size_t(tp % HRING) * D + d]) : 0.0f;
        conv = conv + v * float(convw[d * 4 + i]);
    }
    const float silu = bf(conv / (1.0f + precise::exp(-conv)));
    state[size_t(tok) * NSRC * D + D + d] = bfloat(float(gated[size_t(tok) * D + d]) + silu);
}

// The sliding layers' new keys (normed with the k gains, rotated) and values into the ring. Grid
// (4 kv heads, T), 32 threads.
kernel void kv_sliding_b(
    device const bfloat* qkv [[buffer(0)]],   // [T][4096]: q, k (at 2048), v (at 2560)
    device const bfloat* kg  [[buffer(1)]],
    device bfloat*       kc  [[buffer(2)]],   // [4][RING][128]
    device bfloat*       vc  [[buffer(3)]],
    constant int&        p0  [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int kvh = int(tg.x), tok = int(tg.y), pos = p0 + tok, slot = pos % RING;
    device const bfloat* row = qkv + size_t(tok) * 4096;
    float k[4];
    for (int i = 0; i < 4; i++) k[i] = float(row[16 * HD + kvh * HD + lane + 32 * i]);
    head_norm(k, kg, kg, 1, lane);
    rope(k, pos, lane);
    for (int i = 0; i < 4; i++) {
        const int d = int(lane) + 32 * i;
        kc[(kvh * RING + slot) * HD + d] = bfloat(k[i]);
        vc[(kvh * RING + slot) * HD + d] = row[20 * HD + kvh * HD + d];
    }
}

// Sliding attention of each token over its last 128 positions (all in the ring by now). Grid
// (16 heads, T), 128 threads: as attn_sliding.
kernel void attn_sliding_b(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* qg  [[buffer(1)]],
    device const bfloat* kc  [[buffer(2)]],
    device const bfloat* vc  [[buffer(3)]],
    device bfloat*       o   [[buffer(4)]],   // [T][D]
    constant int&        p0  [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int W = 128, NS = 4;
    const int h = int(tg.x), tok = int(tg.y), pos = p0 + tok, kvh = h / 4;
    float q[4];
    for (int i = 0; i < 4; i++) q[i] = float(qkv[size_t(tok) * 4096 + h * HD + lane + 32 * i]);
    head_norm(q, qg, qg, 1, lane);
    rope(q, pos, lane);
    for (int i = 0; i < 4; i++) q[i] = bf(q[i]);
    const int n = min(pos + 1, W);
    const float scale = rsqrt(float(HD));
    float m = NEG, l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = int(sg); i < n; i += NS) {
        const int slot = (pos - i) % RING;
        float dot = 0.0f, vv[4];
        for (int e = 0; e < 4; e++) {
            const int d = int(lane) + 32 * e;
            dot += q[e] * float(kc[(kvh * RING + slot) * HD + d]);
            vv[e] = float(vc[(kvh * RING + slot) * HD + d]);
        }
        const float s = simd_sum(dot) * scale;
        const float mn = max(m, s), c = exp(m - mn), p = exp(s - mn);
        l = l * c + p;
        for (int e = 0; e < 4; e++) acc[e] = acc[e] * c + p * vv[e];
        m = mn;
    }
    threadgroup float tm[NS], tl[NS], ta[NS][HD];
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    for (int e = 0; e < 4; e++) ta[sg][lane + 32 * e] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = NEG;
        for (int s = 0; s < NS; s++) M = max(M, tm[s]);
        float L = 0.0f, f[NS];
        for (int s = 0; s < NS; s++) { f[s] = exp(tm[s] - M); L += tl[s] * f[s]; }
        for (int e = 0; e < 4; e++) {
            const int d = int(lane) + 32 * e;
            float r = 0.0f;
            for (int s = 0; s < NS; s++) r += ta[s][d] * f[s];
            o[size_t(tok) * D + h * HD + d] = bfloat(r / L);
        }
    }
}

// The full layers' new keys (normed, no gains) and values. Grid (2 · jobs, T), 32 threads.
struct KVJob { uint k, v; uint kc, vc; };
kernel void kv_append_b(
    device const bfloat* qkv   [[buffer(0)]],
    device kv_t*         cache [[buffer(1)]],
    constant KVJob*      jobs  [[buffer(2)]],
    constant int2&       pm    [[buffer(3)]],   // p0, maxS
    uint2 tg  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const KVJob job = jobs[tg.x / 2];
    const int head = int(tg.x % 2), tok = int(tg.y), pos = pm.x + tok;
    device const bfloat* row = qkv + size_t(tok) * 4096;
    float k[4], v[4];
    for (int i = 0; i < 4; i++) {
        k[i] = float(row[job.k + head * HD + lane + 32 * i]);
        v[i] = float(row[job.v + head * HD + lane + 32 * i]);
    }
    head_norm(k, nullptr, nullptr, 0, lane);
    const size_t r = size_t(head) * pm.y + pos;
#if KV8
    write_row8(cache + job.kc, r, pm.y, k, lane);
    write_row8(cache + job.vc, r, pm.y, v, lane);
#else
    for (int i = 0; i < 4; i++) {
        const int d = int(lane) + 32 * i;
        cache[job.kc + r * HD + d] = bfloat(k[i]);
        cache[job.vc + r * HD + d] = bfloat(v[i]);
    }
#endif
}

// ReLU² attention of each token over positions 0 .. its own (layer 7). Grid (C, 2, T), 256
// threads: a threadgroup is (chunk of CH keys, kv head, token), its 8 simdgroups the query heads;
// each (token, kv head)'s last threadgroup adds the chunks. Chunks past a token's position add 0.
struct AttnB { int p0, CH, C, maxS; };
kernel void attn_full_b(
    device const bfloat* qkv     [[buffer(0)]],
    device const bfloat* g1      [[buffer(1)]],
    device const bfloat* g2      [[buffer(2)]],
    device const kv_t*   kc      [[buffer(3)]],
    device const kv_t*   vc      [[buffer(4)]],
    coherent(device) device float* part [[buffer(5)]],   // [T][C][16][HD + 1]
    device atomic_uint*  counter [[buffer(6)]],   // [T][2]
    device bfloat*       o       [[buffer(7)]],   // [T][D]
    constant AttnB&      p       [[buffer(8)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  t    [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const int c = int(tg.x), kvh = int(tg.y), tok = int(tg.z), h = kvh * 8 + int(sg);
    const int S = p.p0 + tok + 1;
    float q[4];
    for (int i = 0; i < 4; i++) q[i] = float(qkv[size_t(tok) * 4096 + h * HD + lane + 32 * i]);
    head_norm(q, g1, g2, 2, lane);
    for (int i = 0; i < 4; i++) q[i] = bf(q[i]);
    device const kv_t* kb = kc + size_t(kvh) * p.maxS * HD;
    device const kv_t* vb = vc + size_t(kvh) * p.maxS * HD;
    const int j0 = c * p.CH, j1 = min(S, j0 + p.CH);
    const float scale = rsqrt(float(HD));
    float psum = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if KV8
    device const float* ks = kv_scales(kc, p.maxS) + kvh * p.maxS;
    device const float* vs = kv_scales(vc, p.maxS) + kvh * p.maxS;
    for (int j = j0; j < j1; j++) {
        float dot = 0.0f;
        for (int i = 0; i < 4; i++) dot += q[i] * float(kb[size_t(j) * HD + lane + 32 * i]);
        const float a = max(simd_sum(dot) * ks[j] * scale, 0.0f), w = a * a;
        if (w != 0.0f) {
            psum += w;
            const float wv = w * vs[j];
            for (int i = 0; i < 4; i++) acc[i] += wv * float(vb[size_t(j) * HD + lane + 32 * i]);
        }
    }
#else
    for (int j = j0; j < j1; j++) {
        float dot = 0.0f;
        for (int i = 0; i < 4; i++) dot += q[i] * float(kb[size_t(j) * HD + lane + 32 * i]);
        const float a = max(simd_sum(dot) * scale, 0.0f), w = a * a;
        if (w != 0.0f) {
            psum += w;
            for (int i = 0; i < 4; i++) acc[i] += w * float(vb[size_t(j) * HD + lane + 32 * i]);
        }
    }
#endif
    coherent(device) device float* pp = part + ((size_t(tok) * p.C + c) * 16 + h) * (HD + 1);
    for (int i = 0; i < 4; i++) pp[lane + 32 * i] = acc[i];
    if (lane == 0) pp[HD] = psum;

    threadgroup bool last;
    if (!arrive_last(counter + tok * 2 + kvh, uint(p.C), t, &last)) return;
    const int hh = kvh * 8 + int(t) / 32, d0 = (int(t) % 32) * 4;
    float den = sqrt(float(HD)), num[4] = {0, 0, 0, 0};
    for (int cc = 0; cc < p.C; cc++) {
        coherent(device) device const float* q2 = part + ((size_t(tok) * p.C + cc) * 16 + hh) * (HD + 1);
        den += q2[HD];
        for (int n = 0; n < 4; n++) num[n] += q2[d0 + n];
    }
    for (int n = 0; n < 4; n++) o[size_t(tok) * D + hh * HD + d0 + n] = bfloat(num[n] / den);
}

// Router logits of each token (bf16 weights, f32 sums). Grid (12, T), 256 threads.
kernel void router_b(
    device const bfloat* w      [[buffer(0)]],   // [E][D]
    device const bfloat* x      [[buffer(1)]],   // [T][3][D]: the MLP input mix
    device float*        logits [[buffer(2)]],   // [T][E]
    uint2 tg  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int row = int(tg.x) * 8 + int(sg), tok = int(tg.y);
    device const bfloat4* wp = (device const bfloat4*)(w + row * D);
    device const bfloat4* xp = (device const bfloat4*)(x + size_t(tok) * NMIX * D);
    float acc = 0.0f;
    for (int i = 0; i < 16; i++) acc += dot(float4(wp[i * 32 + lane]), float4(xp[i * 32 + lane]));
    acc = simd_sum(acc);
    if (lane == 0) logits[tok * E + row] = acc;
}

// Routing of each token (as moe_router's last threadgroup): route [T][8] experts, gates [T][8].
// Grid T simdgroups (32 threads each).
kernel void route_b(
    device const float*  logits [[buffer(0)]],
    device const bfloat* bias   [[buffer(1)]],
    device int*          experts [[buffer(2)]],
    device float*        gates  [[buffer(3)]],
    uint tok  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int RR = E / 32;
    float score[RR], biased[RR];
    for (int i = 0; i < RR; i++) {
        const int e = int(lane) + 32 * i;
        const float l = logits[tok * E + e];
        const float y = 1.0f / (1.0f + precise::exp(fabs(l)));
        score[i] = l < 0 ? y : 1.0f - y;
        biased[i] = score[i] + float(bias[e]);
    }
    float wk[TOPK], total = 0.0f;
    for (int k = 0; k < TOPK; k++) {
        float best = NEG;
        int best_e = E;
        for (int i = 0; i < RR; i++) {
            const int e = int(lane) + 32 * i;
            if (biased[i] > best || (biased[i] == best && e < best_e)) { best = biased[i]; best_e = e; }
        }
        const float top = simd_max(best);
        const int winner = simd_min(best == top ? best_e : E);
        float sc = 0.0f;
        for (int i = 0; i < RR; i++) {
            if (int(lane) + 32 * i == winner) { sc = score[i]; biased[i] = NEG; }
        }
        wk[k] = simd_sum(sc);
        if (lane == 0) experts[tok * TOPK + k] = winner;
    }
    for (int k = 0; k < TOPK; k++) total = wk[k] + total;
    if (lane == 0) {
        for (int k = 0; k < TOPK; k++) gates[tok * TOPK + k] = bf(wk[k] / total);
    }
}

// The routed (token, slot) entries grouped by expert, in token order within an expert: entry_tok
// [T·8] (the X row of each entry), slot_entry [T·8] (where (token, slot) went), tiles of up to
// TILE_ENTRIES entries of one expert (for gemm EXPERTS) and their count. One threadgroup of 128 threads; thread
// e < 96 owns expert e.
kernel void group_b(
    device const int* experts    [[buffer(0)]],   // [T][8]
    device int*       entry_tok  [[buffer(1)]],
    device int*       slot_entry [[buffer(2)]],
    device int4*      tiles      [[buffer(3)]],
    device int*       ntiles     [[buffer(4)]],
    constant int&     T          [[buffer(5)]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup int count[E], start[E], tstart[E];
    const int n = T * TOPK;
    if (int(t) < E) {
        int c = 0;
        for (int i = 0; i < n; i++) c += experts[i] == int(t);
        count[t] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        int s = 0, ts = 0;
        for (int e = 0; e < E; e++) {
            start[e] = s;
            tstart[e] = ts;
            s += count[e];
            ts += (count[e] + TILE_ENTRIES - 1) / TILE_ENTRIES;
        }
        ntiles[0] = ts;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) < E) {
        int at = start[t];
        for (int i = 0; i < n; i++) {
            if (experts[i] == int(t)) {
                entry_tok[at] = i / TOPK;
                slot_entry[i] = at;
                at++;
            }
        }
        for (int j = 0; j < (count[t] + TILE_ENTRIES - 1) / TILE_ENTRIES; j++)
            tiles[tstart[t] + j] = int4(int(t), start[t] + TILE_ENTRIES * j, min(TILE_ENTRIES, count[t] - TILE_ENTRIES * j), 0);
    }
}

// x += bf16(shared + Σ gate · expert output) for each token, the experts' outputs in bf16 as the reference
// rounds them. Grid (D / 256, T).
kernel void moe_combine_b(
    device const bfloat* ysh       [[buffer(0)]],   // [T][D] shared expert
    device const bfloat* yex       [[buffer(1)]],   // [T·8][D] by entry
    device const float* gates      [[buffer(2)]],   // [T][8]
    device const int*   slot_entry [[buffer(3)]],
    device float*       x          [[buffer(4)]],   // [T][D]
    uint2 gid [[thread_position_in_grid]])
{
    const int d = int(gid.x), tok = int(gid.y);
    float s = float(ysh[size_t(tok) * D + d]);
    for (int k = 0; k < TOPK; k++) s += gates[tok * TOPK + k] * float(yex[size_t(slot_entry[tok * TOPK + k]) * D + d]);
    x[size_t(tok) * D + d] += bf(s);
}

// The full layer's queries for attn_nax: normed with both gains, rounded to bf16, head-major
// [16][T][128]. Grid (16, T), 32 threads.
kernel void q_prep_b(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* g1  [[buffer(1)]],
    device const bfloat* g2  [[buffer(2)]],
    device bfloat*       qn  [[buffer(3)]],
    constant int&        T   [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int h = int(tg.x), tok = int(tg.y);
    float q[4];
    for (int i = 0; i < 4; i++) q[i] = float(qkv[size_t(tok) * 4096 + h * HD + lane + 32 * i]);
    head_norm(q, g1, g2, 2, lane);
#if QK8   // measurement (attn_nax.metal): int8 rows [16][T][128], then their scales [16][T]
    write_row8((device char*)qn, size_t(h) * T + tok, 8 * T, q, lane);
#else
    for (int i = 0; i < 4; i++) qn[(size_t(h) * T + tok) * HD + lane + 32 * i] = bfloat(q[i]);
#endif
}

// attn_sliding_b on simdgroup matrices: a threadgroup takes one kv head and two consecutive tokens,
// so its 8 query rows (row r: head 4 · kvh + r % 4, token tok0 + r / 4) share the 129-key window,
// read once (one threadgroup a query head and token read it 8 times over). As attn_sparse8: Q's
// head dims permuted (qperm) so a lane loads its share of 8 keys as contiguous runs, S = Q Kᵀ and
// O += W V over 8 keys at a time with an online softmax in the fragments, each row masked to its own
// window, the simdgroups' (max, sum, O) merged at the end. Grid (4, ceil(T / 2)), 128 threads.
inline short2 frag_coord_b(uint lane) {
    const short qid = short(lane / 4);
    return short2((qid & 4) + short(lane / 2) % 4, (qid & 2) * 2 + short(lane % 2) * 2);
}

kernel void attn_sliding8_b(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* qg  [[buffer(1)]],
    device const bfloat* kc  [[buffer(2)]],   // [4][RING][128]
    device const bfloat* vc  [[buffer(3)]],
    device bfloat*       o   [[buffer(4)]],   // [T][D]
    constant int&        p0  [[buffer(5)]],
    constant int&        T   [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  t    [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int W = 128, NSG = 4;
    const int kvh = int(tg.x), tok0 = 2 * int(tg.y), pos0 = p0 + tok0;
    threadgroup float qs[8][HD];
    threadgroup float ot[NSG][8][HD];
    threadgroup float msg[NSG][8], lsg[NSG][8];
    for (int r = int(sg); r < 8; r += NSG) {
        const int tok = min(tok0 + r / 4, T - 1), h = kvh * 4 + r % 4;
        float q[4];
        for (int i = 0; i < 4; i++) q[i] = float(qkv[size_t(tok) * 4096 + h * HD + lane + 32 * i]);
        head_norm(q, qg, qg, 1, lane);
        rope(q, p0 + tok, lane);
        for (int i = 0; i < 4; i++) qs[r][qperm(int(lane) + 32 * i)] = bf(q[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Q[16], O[16];
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < 16; k++) {
        simdgroup_load(Q[k], &qs[0][8 * k], HD);
        O[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const short2 fc = frag_coord_b(lane);
    const int fm = fc.x, fn = fc.y;
    // the window of the pair: keys lo ..= pos0 + 1; row fm's own: its position - 127 ..= its position
    const int lo = max(0, pos0 - (W - 1)), hi = pos0 + 1, nk = hi - lo + 1;
    const int rpos = pos0 + fm / 4;
    device const bfloat* kb = kc + size_t(kvh) * RING * HD;
    device const bfloat* vb = vc + size_t(kvh) * RING * HD;
    const float scale = rsqrt(float(HD));
    float m = NEG, l = 0.0f;
    for (int b = 8 * int(sg); b < nk; b += 8 * NSG) {
        const int pa = lo + b + fn, pb = pa + 1;
        const bool va_ = pa <= rpos && pa > rpos - W && b + fn < nk;
        const bool vb_ = pb <= rpos && pb > rpos - W && b + fn + 1 < nk;
        // K rows of keys pa and pb, dims 16 fm .. 16 fm + 15 (Q's slice k holds dims 16 fm + k)
        device const uint4* ka = (device const uint4*)(kb + size_t(min(pa, hi) % RING) * HD + 16 * fm);
        device const uint4* kbp = (device const uint4*)(kb + size_t(min(pb, hi) % RING) * HD + 16 * fm);
        const uint4 a0 = ka[0], a1 = ka[1], b0 = kbp[0], b1 = kbp[1];
        // V row of key b + fm, dims (fn / 2) · 32 .. + 31 (O's slice n column c: dim (c / 2) · 32 + 2n + c % 2)
        const int pv = min(lo + b + fm, hi);
        device const uint4* vr = (device const uint4*)(vb + size_t(pv % RING) * HD + (fn / 2) * 32);
        const uint4 v0 = vr[0], v1 = vr[1], v2 = vr[2], v3 = vr[3];
        simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < 16; k++) {
            const uint4 qa = k < 8 ? a0 : a1, qb = k < 8 ? b0 : b1;
            const uint wa = qa[(k % 8) / 2], wb = qb[(k % 8) / 2];
            simdgroup_float8x8 KT;
            KT.thread_elements()[0] = float(as_type<bfloat2>(wa)[k % 2]);
            KT.thread_elements()[1] = float(as_type<bfloat2>(wb)[k % 2]);
            simdgroup_multiply_accumulate(S, Q[k], KT, S);
        }
        const float s0 = va_ ? S.thread_elements()[0] * scale : NEG;
        const float s1 = vb_ ? S.thread_elements()[1] * scale : NEG;
        float bm = max(s0, s1);
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 8));
        const float mn = max(m, bm), cf = exp(m - mn);
        const float w0 = va_ ? exp(s0 - mn) : 0.0f, w1 = vb_ ? exp(s1 - mn) : 0.0f;
        l = l * cf + w0 + w1;
        m = mn;
        simdgroup_float8x8 Wm;
        Wm.thread_elements()[0] = w0;
        Wm.thread_elements()[1] = w1;
        const uint vw[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        _Pragma("clang loop unroll(full)")
        for (int n = 0; n < 16; n++) {
            O[n].thread_elements()[0] *= cf;
            O[n].thread_elements()[1] *= cf;
            const bfloat2 b2 = as_type<bfloat2>(vw[n]);
            simdgroup_float8x8 V;
            V.thread_elements()[0] = float(b2[0]);
            V.thread_elements()[1] = float(b2[1]);
            simdgroup_multiply_accumulate(O[n], Wm, V, O[n]);
        }
    }
    l += simd_shuffle_xor(l, 1);
    l += simd_shuffle_xor(l, 8);
    if ((lane & 9) == 0) {
        msg[sg][fm] = m;
        lsg[sg][fm] = l;
    }
    _Pragma("clang loop unroll(full)")
    for (int n = 0; n < 16; n++) simdgroup_store(O[n], &ot[sg][0][8 * n], HD);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // merged: thread t takes row t / 16, dims (t % 16) · 8 ..
    const int r = int(t) / 16, d0 = (int(t) % 16) * 8, tok = tok0 + r / 4, h = kvh * 4 + r % 4;
    if (tok >= T) return;
    float M = NEG;
    for (int g = 0; g < NSG; g++) M = max(M, msg[g][r]);
    float L = 0.0f, num[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = 0; g < NSG; g++) {
        const float f = exp(msg[g][r] - M);
        L += lsg[g][r] * f;
        for (int e = 0; e < 8; e++) num[e] += ot[g][r][ocol(d0 + e)] * f;
    }
    for (int e = 0; e < 8; e++) o[size_t(tok) * D + h * HD + d0 + e] = bfloat(num[e] / L);
}

// --------------------------------------------------------------------------- verification chunks
// A sparse layer's attention for a chunk (a speculative block's verification), without key selection:
// softmax over every key of the block's full layer up to the token's own position, as attn_sparse_short
// does for one token. Grid (16, T), NS simdgroups.
#ifndef VNS
#define VNS 16
#endif
kernel void attn_sparse_b(
    device const bfloat* qkv   [[buffer(0)]],   // [T][4096]
    device const bfloat* g1    [[buffer(1)]],
    device const bfloat* g2    [[buffer(2)]],
    device const kv_t*   kc    [[buffer(3)]],
    device const kv_t*   vc    [[buffer(4)]],
    device bfloat*       o     [[buffer(5)]],   // [T][D]
    constant int2&       pm    [[buffer(6)]],   // p0, maxS
    device const uint*   idx   [[buffer(7)]],   // [T][2][SEL_TOPK + SEL_RECENT]: a selecting token's rows
    uint2 tg  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int NSEL = SEL_TOPK + SEL_RECENT;
    const int h = int(tg.x), tok = int(tg.y), kvh = h / 8, keys = pm.x + tok + 1, maxS = pm.y;
    // past NSEL keys, the token's selected rows (select_keys_b), as a decode step's attn_sparse with SEL
    const bool selecting = keys > NSEL;
    const int S = selecting ? NSEL : keys;
    device const uint* rows = idx + (size_t(tok) * 2 + kvh) * NSEL;
    float q[4];
    for (int i = 0; i < 4; i++) q[i] = float(qkv[size_t(tok) * 4096 + h * HD + lane + 32 * i]);
    head_norm(q, g1, g2, 2, lane);
    for (int i = 0; i < 4; i++) q[i] = bf(q[i]);
    device const kv_t* kb = kc + size_t(kvh) * maxS * HD;
    device const kv_t* vb = vc + size_t(kvh) * maxS * HD;
#if KV8
    device const float* ks = kv_scales((device const char*)kc, maxS) + kvh * maxS;
    device const float* vs = kv_scales((device const char*)vc, maxS) + kvh * maxS;
#endif
    const float scale = rsqrt(float(HD));
    float m = NEG, l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int jj = int(sg); jj < S; jj += VNS) {
        const int j = selecting ? int(rows[jj]) : jj;
        float dot = 0.0f, vv[4];
        for (int i = 0; i < 4; i++) {
            dot += q[i] * float(kb[size_t(j) * HD + lane + 32 * i]);
            vv[i] = float(vb[size_t(j) * HD + lane + 32 * i]);
        }
#if KV8
        const float s = simd_sum(dot) * ks[j] * scale;
        const float sv = vs[j];
#else
        const float s = simd_sum(dot) * scale;
        const float sv = 1.0f;
#endif
        const float mn = max(m, s), cf = exp(m - mn), w = exp(s - mn);
        l = l * cf + w;
        const float wv = w * sv;
        for (int i = 0; i < 4; i++) acc[i] = acc[i] * cf + wv * vv[i];
        m = mn;
    }
    threadgroup float tm[VNS], tl[VNS], ta[VNS][HD];
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    for (int i = 0; i < 4; i++) ta[sg][lane + 32 * i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = NEG;
        for (int g = 0; g < VNS; g++) M = max(M, tm[g]);
        float L = 0.0f, f[VNS];
        for (int g = 0; g < VNS; g++) { f[g] = exp(tm[g] - M); L += tl[g] * f[g]; }
        for (int i = 0; i < 4; i++) {
            const int d = int(lane) + 32 * i;
            float r = 0.0f;
            for (int g = 0; g < VNS; g++) r += ta[g][d] * f[g];
            o[size_t(tok) * D + h * HD + d] = bfloat(r / L);
        }
    }
}

#if KV8
// Key selection for a verification chunk past SEL_TOPK + SEL_RECENT keys: each token's score of every key
// older than its recent ones (the max over the full layer's 8 query heads of q·k, the int8 key's scale
// applied: attn_full8's SCORES) into scores[tok][kv head][maxS]. Grid (keys / 32, 2), 256 threads: a
// simdgroup is a token, a lane a key; the tokens' normed queries in threadgroup memory.
kernel void score_keys_b(
    device const bfloat* qkv    [[buffer(0)]],   // [T][4096]
    device const bfloat* g1     [[buffer(1)]],
    device const bfloat* g2     [[buffer(2)]],
    device const char*   kc     [[buffer(3)]],
    device float*        scores [[buffer(4)]],   // [T][2][maxS]
    constant int4&       pm     [[buffer(5)]],   // p0, maxS, T
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const int kvh = int(tg.y), T = pm.z, maxS = pm.y;
    threadgroup bfloat qs[8][8][HD];   // [token][head][dim]
    for (int r = int(sg); r < 8 * T; r += 8) {
        const int tok = r / 8, h = kvh * 8 + r % 8;
        float q[4];
        for (int i = 0; i < 4; i++) q[i] = float(qkv[size_t(tok) * 4096 + h * HD + lane + 32 * i]);
        head_norm(q, g1, g2, 2, lane);
        for (int i = 0; i < 4; i++) qs[tok][r % 8][lane + 32 * i] = bfloat(q[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tok = int(sg), j = int(tg.x) * 32 + int(lane);
    if (tok >= T || j >= pm.x + tok + 1 - SEL_RECENT) return;
    device const uint4* kr = (device const uint4*)(kc + (size_t(kvh) * maxS + j) * HD);
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = 0; c < 8; c++) {
        const uint4 w = kr[c];
        for (int b = 0; b < 16; b++) {
            const float kv = float(as_type<char4>(w[b / 4])[b % 4]);
            for (int hh = 0; hh < 8; hh++) s[hh] += float(qs[tok][hh][c * 16 + b]) * kv;
        }
    }
    float m = s[0];
    for (int hh = 1; hh < 8; hh++) m = max(m, s[hh]);
    scores[(size_t(tok) * 2 + kvh) * maxS + j] = m * kv_scales(kc, maxS)[kvh * maxS + j];
}
#endif

// Each selecting token's rows from its scores (select_rows, as a decode step's select_keys). Grid (2, T),
// SELT threads; a token with at most SEL_TOPK + SEL_RECENT keys attends them all and selects nothing.
kernel void select_keys_b(
    device const float* scores [[buffer(0)]],   // [T][2][maxS]
    device uint*        idx    [[buffer(1)]],   // [T][2][SEL_TOPK + SEL_RECENT]
    constant int2&      pm     [[buffer(2)]],   // p0, maxS
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  t    [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const int kvh = int(tg.x), tok = int(tg.y), S = pm.x + tok + 1;
    if (S <= SEL_TOPK + SEL_RECENT) return;
    threadgroup atomic_uint hist[256];
    threadgroup uint buf[33];
    threadgroup uint sel[2];
    const size_t r = size_t(tok) * 2 + kvh;
    select_rows(scores + r * pm.y, idx + r * (SEL_TOPK + SEL_RECENT), S, hist, buf, sel, t, lane, sg);
}

#if KV8
// KV8 verification attention on the eight-row layout of attn_sliding8_b: four query heads of one
// kv head and two tokens a threadgroup. The four simdgroups take eight keys at a time over the full
// causal history, with each row masked at its own position. K/V rows are shared by all eight query
// rows; their per-key scales are applied to S and W as in attn_sparse_b. Two threadgroups cover a
// kv head's eight query heads. Grid (4, ceil(T / 2)), 128 threads. Selected only for small
// verification chunks by EMBLA_PREFILL=SPARSE8=1.
kernel void attn_sparse8_b(
    device const bfloat* qkv   [[buffer(0)]],   // [T][4096]
    device const bfloat* g1    [[buffer(1)]],
    device const bfloat* g2    [[buffer(2)]],
    device const char*   kc    [[buffer(3)]],
    device const char*   vc    [[buffer(4)]],
    device bfloat*       o     [[buffer(5)]],   // [T][D]
    constant int2&       pm    [[buffer(6)]],   // p0, maxS
    constant int&        T     [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  t    [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int NSG = 4;
    const int kvh = int(tg.x) / 2, h0 = 4 * (int(tg.x) % 2);
    const int tok0 = 2 * int(tg.y), pos0 = pm.x + tok0, maxS = pm.y;
    const int S = pm.x + min(tok0 + 2, T);
    threadgroup float qs[8][HD];
    threadgroup float ot[NSG][8][HD];
    threadgroup float msg[NSG][8], lsg[NSG][8];
    for (int r = int(sg); r < 8; r += NSG) {
        const int tok = min(tok0 + r / 4, T - 1), h = kvh * 8 + h0 + r % 4;
        float q[4];
        for (int i = 0; i < 4; i++) q[i] = float(qkv[size_t(tok) * 4096 + h * HD + lane + 32 * i]);
        head_norm(q, g1, g2, 2, lane);
        for (int i = 0; i < 4; i++) qs[r][qperm(int(lane) + 32 * i)] = bf(q[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Q[16], O[16];
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < 16; k++) {
        simdgroup_load(Q[k], &qs[0][8 * k], HD);
        O[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const short2 fc = frag_coord_b(lane);
    const int fm = fc.x, fn = fc.y, rpos = pos0 + fm / 4;
    device const char* kb = kc + size_t(kvh) * maxS * HD;
    device const char* vb = vc + size_t(kvh) * maxS * HD;
    device const float* ks = kv_scales(kc, maxS) + kvh * maxS;
    device const float* vs = kv_scales(vc, maxS) + kvh * maxS;
    const float scale = rsqrt(float(HD));
    float m = NEG, l = 0.0f;
    for (int b = 8 * int(sg); b < S; b += 8 * NSG) {
        const int ja = b + fn, jb = ja + 1;
        const int na = ja < S ? ja : -1, nb = jb < S ? jb : -1;
        const bool ca = na >= 0 && ja <= rpos, cb = nb >= 0 && jb <= rpos;
        const uint4 ra = na >= 0 ? *(device const uint4*)(kb + size_t(na) * HD + fm * 16) : uint4(0);
        const uint4 rb = nb >= 0 ? *(device const uint4*)(kb + size_t(nb) * HD + fm * 16) : uint4(0);
        const float ka = na >= 0 ? ks[na] * scale : 0.0f, kbs = nb >= 0 ? ks[nb] * scale : 0.0f;
        const float va = na >= 0 ? vs[na] : 0.0f, vbs = nb >= 0 ? vs[nb] : 0.0f;
        const int jv = b + fm;
        const int nv = jv < S ? jv : -1;
        uint4 v0 = uint4(0), v1 = uint4(0);
        if (nv >= 0) {
            device const uint4* vr = (device const uint4*)(vb + size_t(nv) * HD + (fn / 2) * 32);
            v0 = vr[0];
            v1 = vr[1];
        }
        simdgroup_float8x8 S8 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < 16; k++) {
            simdgroup_float8x8 KT;
            KT.thread_elements()[0] = float(as_type<char4>(ra[k / 4])[k % 4]);
            KT.thread_elements()[1] = float(as_type<char4>(rb[k / 4])[k % 4]);
            simdgroup_multiply_accumulate(S8, Q[k], KT, S8);
        }
        const float s0 = ca ? S8.thread_elements()[0] * ka : NEG;
        const float s1 = cb ? S8.thread_elements()[1] * kbs : NEG;
        float bm = max(s0, s1);
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 8));
        const float mn = max(m, bm), cf = exp(m - mn);
        const float w0 = ca ? exp(s0 - mn) : 0.0f, w1 = cb ? exp(s1 - mn) : 0.0f;
        l = l * cf + w0 + w1;
        m = mn;
        simdgroup_float8x8 W;
        W.thread_elements()[0] = w0 * va;
        W.thread_elements()[1] = w1 * vbs;
        _Pragma("clang loop unroll(full)")
        for (int n = 0; n < 16; n++) {
            O[n].thread_elements()[0] *= cf;
            O[n].thread_elements()[1] *= cf;
            const uint wd = n < 8 ? v0[n / 2] : v1[(n - 8) / 2];
            const char4 b4 = as_type<char4>(wd);
            simdgroup_float8x8 V;
            V.thread_elements()[0] = float(b4[(n % 2) * 2]);
            V.thread_elements()[1] = float(b4[(n % 2) * 2 + 1]);
            simdgroup_multiply_accumulate(O[n], W, V, O[n]);
        }
    }
    l += simd_shuffle_xor(l, 1);
    l += simd_shuffle_xor(l, 8);
    if ((lane & 9) == 0) {
        msg[sg][fm] = m;
        lsg[sg][fm] = l;
    }
    _Pragma("clang loop unroll(full)")
    for (int n = 0; n < 16; n++) simdgroup_store(O[n], &ot[sg][0][8 * n], HD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r = int(t) / 16, d0 = (int(t) % 16) * 8, tok = tok0 + r / 4, h = kvh * 8 + h0 + r % 4;
    if (tok >= T) return;
    float M = NEG;
    for (int g = 0; g < NSG; g++) M = max(M, msg[g][r]);
    float L = 0.0f, num[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = 0; g < NSG; g++) {
        const float f = exp(msg[g][r] - M);
        L += lsg[g][r] * f;
        for (int e = 0; e < 8; e++) num[e] += ot[g][r][ocol(d0 + e)] * f;
    }
    for (int e = 0; e < 8; e++) o[size_t(tok) * D + h * HD + d0 + e] = bfloat(num[e] / L);
}
#endif

// Each token's greedy pick from the LM head's logits (softcapped as misc.metal's argmax). Grid (T), 1024
// threads.
kernel void argmax_b(
    device const float* logits [[buffer(0)]],   // [T][65536]
    device uint*        out    [[buffer(1)]],
    uint tok  [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    constexpr int V = 65536;
    threadgroup float bv[32];
    threadgroup uint bi[32];
    device const float* L = logits + size_t(tok) * V;
    float best = NEG;
    uint idx = 0;
    for (int i = int(t); i < V; i += 1024) {
        const float c = bf(bf(precise::tanh(bf(bf(L[i]) / 15.0f))) * 15.0f);
        if (c > best) { best = c; idx = uint(i); }
    }
    for (int off = 16; off > 0; off /= 2) {
        const float ob = simd_shuffle_down(best, ushort(off));
        const uint oi = simd_shuffle_down(idx, ushort(off));
        if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = bv[lane];
        idx = bi[lane];
        for (int off = 16; off > 0; off /= 2) {
            const float ob = simd_shuffle_down(best, ushort(off));
            const uint oi = simd_shuffle_down(idx, ushort(off));
            if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
        }
        if (lane == 0) out[tok] = idx;
    }
}

// A verification chunk's routed experts as the decode step's fused MoE (moe.metal's moe_fused), for the
// few entries (tokens) of each expert: a threadgroup takes a slice of 64 neurons of one expert tile (up to
// 8 entries), loads each up row once and dots it with every entry's input (GemvRows), ReLU², then reads the
// neuron-major down rows of the neurons live in any entry, each once for all entries. Writes each entry's
// ungated partial output of its slice: part [entry][8 slices][D] (f32); moe_combine8_b sums the slices.
// Grid (8, tiles), 256 threads.
#ifndef MR
#define MR 1
#endif
#ifndef UNR
#define UNR 8
#endif
#ifndef EMAX
#define EMAX 2
#endif
#ifndef DENSEDOWN
#define DENSEDOWN 0
#endif
#ifndef STATS
#define STATS 0
#endif
#ifndef ESL
#define ESL 64   // neurons a slice (a threadgroup) of moe_experts_b: 32 or 64
#endif
#ifndef UPO
#define UPO 0      // unpack once: inputs split in halves, entries in pairs
#endif
#ifndef UP1
#define UP1 0      // UPO: a dedicated single-entry path (no duplicate second entry)
#endif
#ifndef UPH
#define UPH 0      // tiles of up to 2 entries in packed half precision (half2): off, slower (phone experts 11.6 -> 12.5 ms)
#endif
#ifndef UP2
#define UP2 0      // tiles of up to 2 entries: their inputs in registers, each weight converted once for both
#endif
#ifndef EATOMIC
#define EATOMIC 0  // the slices' partial outputs added atomically into one sum an entry
#endif
#ifndef DOWNZ
#define DOWNZ 0    // EMAX=1: skip nibble conversion and arithmetic for an entry's dead neurons
#endif
#ifndef UPMMA
#define UPMMA 0  // the up projection on 8x8 simdgroup matrices (entries as the tokens)
#endif
struct ExpertW { ulong fc_w, fc_s, fc_b, pw, ps, pb; };

kernel void moe_experts_b(
    device const uchar*  W        [[buffer(0)]],
    device const uchar*  NM       [[buffer(1)]],
    constant ExpertW&    mw       [[buffer(2)]],
    device const bfloat* x        [[buffer(3)]],   // [T][NMIX][D]: the MLP input mixes
    device const int*    entryTok [[buffer(4)]],
    device const int4*   tiles    [[buffer(5)]],
    device const int*    ntiles   [[buffer(6)]],
    device float*        part     [[buffer(7)]],   // [entries][8][D]; SHARED: [T][16][D]
    constant int&        ntok     [[buffer(8)]],   // SHARED: the chunk's tokens (the entries)
    device atomic_uint*  stat     [[buffer(9)]],   // STATS: [slices, live neurons, entries]
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgi  [[simdgroup_index_in_threadgroup]])
{
    constexpr int SL = ESL, KW = D / 8;
#if SHARED
    // the shared expert: every token an entry, slices of its 1024 neurons
    const int e = 0, first = 0, cnt = min(ntok, 8), sl = int(tg.x), r0s = sl * SL, NSL = 1024 / SL;
#else
    if (int(tg.y) >= ntiles[0]) return;
    const int4 tile = tiles[tg.y];
    const int e = tile.x, first = tile.y, sl = int(tg.x), r0s = sl * SL, NSL = F / SL;
#if ONEENTRY
    const int cnt = 1;   // measurement: one entry an expert (the output is wrong, the time is not)
#else
    const int cnt = min(tile.z, 8);
#endif
#endif
    threadgroup float hs[8][SL];
    threadgroup uchar live[SL];
    threadgroup int nlive;
    const size_t row = size_t(e) * F + r0s;
    device const uint* uw = (device const uint*)(W + mw.fc_w) + row * KW;
    device const bfloat* us = (device const bfloat*)(W + mw.fc_s) + row * (D / 64);
    device const bfloat* ub = (device const bfloat*)(W + mw.fc_b) + row * (D / 64);
    device const uint* dw = (device const uint*)(NM + mw.pw) + row * KW;
    device const bfloat* ds = (device const bfloat*)(NM + mw.ps) + (size_t(e) * (F / 64) + r0s / 64) * D;
    device const bfloat* db = (device const bfloat*)(NM + mw.pb) + (size_t(e) * (F / 64) + r0s / 64) * D;

#if UPMMA
    // ---- up on 8x8 simdgroup matrices: the slice's SL / 8 blocks of 8 rows x the tile's (up to 8) entries,
    // the 8 simdgroups each a share of the 32 quantization groups of the inputs (a lane loads its row's 8
    // words of a group as two uint4), the partial sums met in threadgroup memory
    {
        constexpr int RBS = SL / 8, KG = D / 64;
        const short qid = short(lane / 4);
        const short fm = (qid & 4) + short(lane / 2) % 4, fn = (qid & 2) * 2 + short(lane % 2) * 2;
        const bool ta = fn < cnt, tb = fn + 1 < cnt;
#if SHARED
        const int tka = ta ? fn : 0, tkb = tb ? fn + 1 : 0;
#else
        const int tka = ta ? entryTok[first + fn] : 0, tkb = tb ? entryTok[first + fn + 1] : 0;
#endif
        device const bfloat* x0 = x + size_t(tka) * NMIX * D + fm;
        device const bfloat* x1 = x + size_t(tkb) * NMIX * D + fm;
        simdgroup_float8x8 cu[RBS];
        for (int r = 0; r < RBS; r++) cu[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const int g0 = int(sgi) * KG / 8, g1 = (int(sgi) + 1) * KG / 8;
        for (int g = g0; g < g1; g++) {
            float va[8], vb[8];
            for (int u = 0; u < 8; u++) {
                va[u] = ta ? float(x0[(g * 8 + u) * 8]) : 0.0f;
                vb[u] = tb ? float(x1[(g * 8 + u) * 8]) : 0.0f;
            }
            for (int r = 0; r < RBS; r++) {
                const int rr = 8 * r + fm;
                device const uint4* wq = (device const uint4*)(uw + size_t(rr) * KW);
                const uint4 q0 = wq[g * 2], q1 = wq[g * 2 + 1];
                const float sc = float(us[size_t(rr) * KG + g]), bs = float(ub[size_t(rr) * KG + g]);
                const uint wv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                for (int u = 0; u < 8; u++) {
                    simdgroup_float8x8 a, xm;
                    a.thread_elements()[0] = sc * float((wv[u] >> (4 * fn)) & 0xFu) + bs;
                    a.thread_elements()[1] = sc * float((wv[u] >> (4 * (fn + 1))) & 0xFu) + bs;
                    xm.thread_elements()[0] = va[u];
                    xm.thread_elements()[1] = vb[u];
                    simdgroup_multiply_accumulate(cu[r], a, xm, cu[r]);
                }
            }
        }
        threadgroup float upart[8][RBS][8][9];
        for (int r = 0; r < RBS; r++) {
            upart[sgi][r][fm][fn] = cu[r].thread_elements()[0];
            upart[sgi][r][fm][fn + 1] = cu[r].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // thread: (row block, row, entry)
        for (int e2 = int(tid); e2 < RBS * 64; e2 += 256) {
            const int r = e2 / 64, row = (e2 / 8) % 8, k = e2 % 8;
            if (k >= cnt) continue;
            float v = 0.0f;
            for (int q = 0; q < 8; q++) v += upart[q][r][row][k];
            v = max(bf(v), 0.0f);
            hs[k][8 * r + row] = bf(v * v);
        }
    }
#else
    // ---- up: each row's words loaded once, dotted with every entry's input
#if UPO
    {
        // unpack once: the inputs split in two halves (simdgroup sgi & 1), a lane 32 of them (its uint4 of a
        // row's words); entries taken in pairs, both pre-scaled inputs in registers (64 floats), each nibble
        // converted once for both; the halves summed in threadgroup memory
        threadgroup float uph[2][2][SL];
        const int h = int(sgi) & 1, rg = int(sgi) >> 1, c4 = h * 32 + int(lane);
#if UP1
        if (cnt == 1) {
            // Singleton tiles need no paired input registers, second dot or second reduction.
#if SHARED
            const int ta = 0;
#else
            const int ta = entryTok[first];
#endif
            device const bfloat4* xa4 = (device const bfloat4*)(x + size_t(ta) * NMIX * D) + c4 * 8;
            float xa[32], sa = 0.0f;
            for (int e8 = 0; e8 < 8; e8++) {
                const float4 va = float4(xa4[e8]);
                const float f = (e8 % 2) ? 1.0f / 65536.0f : 1.0f;
                xa[4 * e8 + 0] = va.x * f;
                xa[4 * e8 + 1] = va.y * f * (1.0f / 16.0f);
                xa[4 * e8 + 2] = va.z * f * (1.0f / 256.0f);
                xa[4 * e8 + 3] = va.w * f * (1.0f / 4096.0f);
                sa += (va.x + va.y) + (va.z + va.w);
            }
            for (int r0 = rg * MR; r0 < SL; r0 += 4 * MR) {
                uint4 q[MR]; float a[MR], b[MR];
                for (int u = 0; u < MR; u++) {
                    const size_t r = size_t(r0 + u);
                    q[u] = ((device const uint4*)uw)[r * 64 + c4];
                    a[u] = float(us[r * 32 + c4 / 2]);
                    b[u] = float(ub[r * 32 + c4 / 2]);
                }
                for (int u = 0; u < MR; u++) {
                    const uint wv[4] = {q[u].x, q[u].y, q[u].z, q[u].w};
                    float da = 0.0f;
                    for (int k = 0; k < 4; k++) {
                        for (int n = 0; n < 8; n++) da += float(wv[k] & (0xFu << (4 * n))) * xa[8 * k + n];
                    }
                    const float ra = simd_sum(a[u] * da + b[u] * sa);
                    if (lane == 0) uph[h][0][r0 + u] = ra;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r = int(tid); r < SL; r += 256) {
                const float v = max(bf(uph[0][0][r] + uph[1][0][r]), 0.0f);
                hs[0][r] = bf(v * v);
            }
        } else
#endif
        for (int p = 0; p < cnt; p += 2) {
            const bool two = p + 1 < cnt;
#if SHARED
            const int ta = p, tb = two ? p + 1 : p;
#else
            const int ta = entryTok[first + p], tb = two ? entryTok[first + p + 1] : ta;
#endif
            device const bfloat4* xa4 = (device const bfloat4*)(x + size_t(ta) * NMIX * D) + c4 * 8;
            device const bfloat4* xb4 = (device const bfloat4*)(x + size_t(tb) * NMIX * D) + c4 * 8;
            float xa[32], xb[32], sa = 0.0f, sb = 0.0f;
            for (int e8 = 0; e8 < 8; e8++) {
                const float4 va = float4(xa4[e8]), vb = float4(xb4[e8]);
                const float f = (e8 % 2) ? 1.0f / 65536.0f : 1.0f;
                xa[4 * e8 + 0] = va.x * f;  xb[4 * e8 + 0] = vb.x * f;
                xa[4 * e8 + 1] = va.y * f * (1.0f / 16.0f);  xb[4 * e8 + 1] = vb.y * f * (1.0f / 16.0f);
                xa[4 * e8 + 2] = va.z * f * (1.0f / 256.0f);  xb[4 * e8 + 2] = vb.z * f * (1.0f / 256.0f);
                xa[4 * e8 + 3] = va.w * f * (1.0f / 4096.0f);  xb[4 * e8 + 3] = vb.w * f * (1.0f / 4096.0f);
                sa += (va.x + va.y) + (va.z + va.w);
                sb += (vb.x + vb.y) + (vb.z + vb.w);
            }
            if (p > 0) threadgroup_barrier(mem_flags::mem_threadgroup);   // the last pair's sums read
            for (int r0 = rg * MR; r0 < SL; r0 += 4 * MR) {
                uint4 q[MR]; float a[MR], b[MR];
                for (int u = 0; u < MR; u++) {
                    const size_t r = size_t(r0 + u);
                    q[u] = ((device const uint4*)uw)[r * 64 + c4];
                    a[u] = float(us[r * 32 + c4 / 2]);
                    b[u] = float(ub[r * 32 + c4 / 2]);
                }
                for (int u = 0; u < MR; u++) {
                    const uint wv[4] = {q[u].x, q[u].y, q[u].z, q[u].w};
                    float da = 0.0f, db = 0.0f;
                    for (int k = 0; k < 4; k++) {
                        for (int n = 0; n < 8; n++) {
                            const float qv = float(wv[k] & (0xFu << (4 * n)));
                            da += qv * xa[8 * k + n];
                            db += qv * xb[8 * k + n];
                        }
                    }
                    const float ra = simd_sum(a[u] * da + b[u] * sa);
                    const float rb = simd_sum(a[u] * db + b[u] * sb);
                    if (lane == 0) { uph[h][0][r0 + u] = ra; uph[h][1][r0 + u] = rb; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < 2 * SL; i += 256) {
                const int k = i / SL, r = i % SL;
                if (p + k < cnt) {
                    const float v = max(bf(uph[0][k][r] + uph[1][k][r]), 0.0f);
                    hs[p + k][r] = bf(v * v);
                }
            }
        }
    }
#else
#if UPH
    if (cnt <= 2) {
        // up to 2 entries (most tiles), in packed half precision: each entry's inputs held as half2 pairs
        // (32 registers an entry), a word's nibbles turned into exact half2 pairs (OR'ed into a half's
        // mantissa: 1024 + n, then - 1024), two products an instruction; each word's 8 products summed in
        // half, everything after in f32
#if SHARED
        const int ta = 0, tb = cnt > 1 ? 1 : 0;
#else
        const int ta = entryTok[first], tb = cnt > 1 ? entryTok[first + 1] : ta;
#endif
        device const bfloat4* xa4 = (device const bfloat4*)(x + size_t(ta) * NMIX * D);
        device const bfloat4* xb4 = (device const bfloat4*)(x + size_t(tb) * NMIX * D);
        half2 xa[2][4][4], xb[2][4][4];   // [j][word][pair]: inputs (8k + p, 8k + 4 + p)
        float sa[2], sb[2];
        for (int j = 0; j < 2; j++) {
            float s1 = 0.0f, s2 = 0.0f;
            for (int k = 0; k < 4; k++) {
                const int c = (int(lane) + 32 * j) * 8 + 2 * k;   // the word's 8 inputs as two bfloat4
                const float4 a0 = float4(xa4[c]), a1 = float4(xa4[c + 1]);
                const float4 b0 = float4(xb4[c]), b1 = float4(xb4[c + 1]);
                xa[j][k][0] = half2(a0.x, a1.x); xa[j][k][1] = half2(a0.y, a1.y);
                xa[j][k][2] = half2(a0.z, a1.z); xa[j][k][3] = half2(a0.w, a1.w);
                xb[j][k][0] = half2(b0.x, b1.x); xb[j][k][1] = half2(b0.y, b1.y);
                xb[j][k][2] = half2(b0.z, b1.z); xb[j][k][3] = half2(b0.w, b1.w);
                s1 += (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                s2 += (b0.x + b0.y + b0.z + b0.w) + (b1.x + b1.y + b1.z + b1.w);
            }
            sa[j] = s1; sb[j] = s2;
        }
        const half2 off = half2(1024.0h, 1024.0h);
        for (int r0 = int(sgi) * MR; r0 < SL; r0 += 8 * MR) {
            GemvRows<MR> rows;
            rows.load((device const uint4*)uw, us, ub, r0, lane);
            for (int u = 0; u < MR; u++) {
                float ra = 0.0f, rb = 0.0f;
                for (int j = 0; j < 2; j++) {
                    const uint wv[4] = {rows.q[u][j].x, rows.q[u][j].y, rows.q[u][j].z, rows.q[u][j].w};
                    float da = 0.0f, db = 0.0f;
                    for (int k = 0; k < 4; k++) {
                        half2 pa = half2(0.0h), pb = half2(0.0h);
                        for (int p = 0; p < 4; p++) {
                            const half2 q = as_type<half2>(((wv[k] >> (4 * p)) & 0x000F000Fu) | 0x64006400u) - off;
                            pa = fma(q, xa[j][k][p], pa);
                            pb = fma(q, xb[j][k][p], pb);
                        }
                        da += float(pa.x) + float(pa.y);
                        db += float(pb.x) + float(pb.y);
                    }
                    ra += rows.a[u][j] * da + rows.b[u][j] * sa[j];
                    rb += rows.a[u][j] * db + rows.b[u][j] * sb[j];
                }
                ra = simd_sum(ra);
                rb = simd_sum(rb);
                if (lane == 0) {
                    const float va = max(bf(ra), 0.0f), vb = max(bf(rb), 0.0f);
                    hs[0][r0 + u] = bf(va * va);
                    if (cnt > 1) hs[1][r0 + u] = bf(vb * vb);
                }
            }
        }
    } else
#endif
#if UP2
    if (cnt <= 2) {
        // up to 2 entries (most tiles): both entries' inputs pre-scaled once (16^-n for nibble n, as GemvRows)
        // and kept in registers for every row, each weight's nibble converted once for both
#if SHARED
        const int ta = 0, tb = cnt > 1 ? 1 : 0;
#else
        const int ta = entryTok[first], tb = cnt > 1 ? entryTok[first + 1] : ta;
#endif
        device const bfloat4* xa4 = (device const bfloat4*)(x + size_t(ta) * NMIX * D);
        device const bfloat4* xb4 = (device const bfloat4*)(x + size_t(tb) * NMIX * D);
        float xa[64], xb[64], sa[2], sb[2];
        for (int j = 0; j < 2; j++) {
            float s1 = 0.0f, s2 = 0.0f;
            for (int e8 = 0; e8 < 8; e8++) {
                const float4 va = float4(xa4[(int(lane) + 32 * j) * 8 + e8]), vb = float4(xb4[(int(lane) + 32 * j) * 8 + e8]);
                const float f = (e8 % 2) ? 1.0f / 65536.0f : 1.0f;
                xa[32 * j + 4 * e8 + 0] = va.x * f;  xb[32 * j + 4 * e8 + 0] = vb.x * f;
                xa[32 * j + 4 * e8 + 1] = va.y * f * (1.0f / 16.0f);  xb[32 * j + 4 * e8 + 1] = vb.y * f * (1.0f / 16.0f);
                xa[32 * j + 4 * e8 + 2] = va.z * f * (1.0f / 256.0f);  xb[32 * j + 4 * e8 + 2] = vb.z * f * (1.0f / 256.0f);
                xa[32 * j + 4 * e8 + 3] = va.w * f * (1.0f / 4096.0f);  xb[32 * j + 4 * e8 + 3] = vb.w * f * (1.0f / 4096.0f);
                s1 += (va.x + va.y) + (va.z + va.w);
                s2 += (vb.x + vb.y) + (vb.z + vb.w);
            }
            sa[j] = s1; sb[j] = s2;
        }
        for (int r0 = int(sgi) * MR; r0 < SL; r0 += 8 * MR) {
            GemvRows<MR> rows;
            rows.load((device const uint4*)uw, us, ub, r0, lane);
            for (int u = 0; u < MR; u++) {
                float ra = 0.0f, rb = 0.0f;
                for (int j = 0; j < 2; j++) {
                    const uint wv[4] = {rows.q[u][j].x, rows.q[u][j].y, rows.q[u][j].z, rows.q[u][j].w};
                    float da = 0.0f, db = 0.0f;
                    for (int k = 0; k < 4; k++) {
                        for (int n = 0; n < 8; n++) {
                            const float qv = float(wv[k] & (0xFu << (4 * n)));
                            da += qv * xa[32 * j + 8 * k + n];
                            db += qv * xb[32 * j + 8 * k + n];
                        }
                    }
                    ra += rows.a[u][j] * da + rows.b[u][j] * sa[j];
                    rb += rows.a[u][j] * db + rows.b[u][j] * sb[j];
                }
                ra = simd_sum(ra);
                rb = simd_sum(rb);
                if (lane == 0) {
                    const float va = max(bf(ra), 0.0f), vb = max(bf(rb), 0.0f);
                    hs[0][r0 + u] = bf(va * va);
                    if (cnt > 1) hs[1][r0 + u] = bf(vb * vb);
                }
            }
        }
    } else
#endif
    for (int r0 = int(sgi) * MR; r0 < SL; r0 += 8 * MR) {
        GemvRows<MR> rows;
        rows.load((device const uint4*)uw, us, ub, r0, lane);
        for (int k = 0; k < cnt; k++) {
            float acc[MR];
#if SHARED
            const int tokk = k;
#else
            const int tokk = entryTok[first + k];
#endif
            rows.dot((device const bfloat4*)(x + size_t(tokk) * NMIX * D), lane, acc);
            if (lane == 0) {
                for (int u = 0; u < MR; u++) {
                    const float v = max(bf(acc[u]), 0.0f);
                    hs[k][r0 + u] = bf(v * v);
                }
            }
        }
    }
#endif
#endif
    const float4 s0 = float4(*(device const bfloat4*)(ds + 8 * tid)), s1 = float4(*(device const bfloat4*)(ds + 8 * tid + 4));
    const float4 c0 = float4(*(device const bfloat4*)(db + 8 * tid)), c1 = float4(*(device const bfloat4*)(db + 8 * tid + 4));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- the neurons live in any entry, compacted by simdgroup 0
    if (sgi == 0) {
        const uint below = (1u << lane) - 1u;
        uint base = 0;
        for (int c0 = 0; c0 < SL; c0 += 32) {
            bool a = false;
            for (int k = 0; k < cnt; k++) a |= hs[k][c0 + lane] != 0.0f;
#if DENSEDOWN
            a = true;   // every neuron of the slice (a dead one adds zero): the rows stream contiguously
#endif
            const uint m = uint((simd_vote::vote_t)simd_ballot(a));
            if (a) live[base + popcount(m & below)] = uchar(c0 + lane);
            base += popcount(m);
        }
        if (lane == 0) nlive = int(base);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if STATS
    if (tid == 0) {
        atomic_fetch_add_explicit(stat, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(stat + 1, uint(nlive), memory_order_relaxed);
        atomic_fetch_add_explicit(stat + 2, uint(cnt), memory_order_relaxed);
    }
#endif

    // ---- sparse down: thread tid owns word tid (outputs 8·tid ..), UNR live neurons in flight
#ifdef SKIPDOWN
    // measurement: the up phase alone (its results kept live)
    if (tid < SL) part[(size_t(first) * NSL + sl) * D + tid] = hs[0][tid] + hs[cnt - 1][tid] + float(nlive);
    return;
    const int n = 0;
#else
    const int n = nlive;
#endif
    const float sc[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const float bs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    // EMAX entries at a time (an expert with more re-reads its live rows; few do): fewer registers, more
    // threadgroups resident, more loads in flight
    for (int k0 = 0; k0 < cnt; k0 += EMAX) {
        const int kc = min(EMAX, cnt - k0);
        float acc[EMAX][8], hsum[EMAX];
        for (int k = 0; k < EMAX; k++) { hsum[k] = 0.0f; for (int o = 0; o < 8; o++) acc[k][o] = 0.0f; }
        for (int j0 = 0; j0 < n; j0 += UNR) {
            uint qw[UNR];
            int ii[UNR];
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < UNR; u++) {
                const bool v = j0 + u < n;
                ii[u] = v ? int(live[j0 + u]) : -1;
                qw[u] = v ? dw[size_t(ii[u]) * KW + tid] : 0u;
            }
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < UNR; u++) {
                if (ii[u] < 0) continue;
#if DOWNZ && EMAX == 1
                // The union has rows live in another entry too: avoid all work where this entry is dead.
                const float hv = hs[k0][ii[u]];
                if (hv == 0.0f) continue;
                float q[8];
                for (int o = 0; o < 8; o++) q[o] = float((qw[u] >> (4 * o)) & 0xFu);
                hsum[0] += hv;
                for (int o = 0; o < 8; o++) acc[0][o] += hv * q[o];
#else
                float q[8];
                for (int o = 0; o < 8; o++) q[o] = float((qw[u] >> (4 * o)) & 0xFu);
                for (int k = 0; k < EMAX; k++) {
                    if (k >= kc) break;
                    const float hv = hs[k0 + k][ii[u]];
                    hsum[k] += hv;
                    for (int o = 0; o < 8; o++) acc[k][o] += hv * q[o];
                }
#endif
            }
        }
        for (int k = 0; k < kc; k++) {
            float o[8];
            for (int q = 0; q < 8; q++) o[q] = n == 0 ? 0.0f : sc[q] * acc[k][q] + bs[q] * hsum[k];
#if EATOMIC
            // one sum an entry: the slices add into it (moe_combine8_b reads it and zeroes it again)
            if (n > 0) {
                device atomic_float* op = (device atomic_float*)(part + size_t(first + k0 + k) * D + 8 * tid);
                for (int q = 0; q < 8; q++) atomic_fetch_add_explicit(op + q, o[q], memory_order_relaxed);
            }
#else
            device float4* op = (device float4*)(part + (size_t(first + k0 + k) * NSL + sl) * D + 8 * tid);
            op[0] = float4(o[0], o[1], o[2], o[3]);
            op[1] = float4(o[4], o[5], o[6], o[7]);
#endif
        }
    }
}

// moe_combine_b for moe_experts_b's partials: x += bf16(shared + Σ gate · bf16(Σ_slices part)).
// Grid (D, T) threads.
#ifndef SHSL
#define SHSL 1
#endif
kernel void moe_combine8_b(
    device const void*   ysh       [[buffer(0)]],   // SHSL: [T][16][D] f32, the shared expert's slices; else [T][D] bf16
    device float*        part      [[buffer(1)]],   // [entries][slices][D], EATOMIC: [entries][D]
    device const float*  gates     [[buffer(2)]],
    device const int*    slot_entry [[buffer(3)]],
    device float*        x         [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int d = int(gid.x), tok = int(gid.y);
#if SHSL
    float sh = 0.0f;
    for (int sl = 0; sl < 1024 / ESL; sl++) sh += ((device const float*)ysh)[(size_t(tok) * (1024 / ESL) + sl) * D + d];
    float s = bf(sh);
#else
    float s = float(((device const bfloat*)ysh)[size_t(tok) * D + d]);
#endif
    for (int k = 0; k < TOPK; k++) {
        const size_t en = size_t(slot_entry[tok * TOPK + k]);
        float y = 0.0f;
#if EATOMIC
        y = part[en * D + d];
        part[en * D + d] = 0.0f;
#else
        for (int sl = 0; sl < F / ESL; sl++) y += part[(en * (F / ESL) + sl) * D + d];
#endif
        s += gates[tok * TOPK + k] * bf(y);
    }
    x[size_t(tok) * D + d] += bf(s);
}
