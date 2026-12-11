/* Franok Echo decoder: gated-delta (G), sliding-window attention (S), Echo, Plan and Sense.
 * Built twice: baseline SIMD128 and relaxed SIMD (i32x4.relaxed_dot_i8x16_i7x16_add).
 *
 * Quantized matrices are rows of groups of 32 along the input dimension:
 *   Q4: f32 scale, 16 bytes (byte j holds code j in the low nibble, code j+16 in the high one; value = scale*(code-8))
 *   Q8: f32 scale, 32 int8 codes in [-127,127]
 * Activations are quantized per group of 32 to int8 in [-127,127].
 *
 * Relaxed dot, exactness: every product pair is a*b with a in [-128,127] and b in [0,127], so a pair sum is
 * within [-32512,32258] and the i16 intermediate never saturates; x86 and ARM lowerings then agree bit for bit.
 * The pair sums stay in i16 (i16x8.relaxed_dot) and are added there only while the true sum fits in i16:
 *   Q4: b = unsigned nibble (0..15), the activation is the signed operand. sum(a*(code-8)) = sum(a*code) - 8*sum(a);
 *       -8*sum(a) per lane is precomputed per group and enters as the accumulator seed. A pair sum is at most
 *       2*127*15 = 3810, so the low-nibble and high-nibble pair sums add to at most 7620 in i16.
 *   Q8: b would need a sign, so the weights are the signed operand and the activation is split into
 *       a = a+ - a- with a+ = max(a,0), a- = max(-a,0), both in 0..127: sum(w*a) = sum(w*a+) - sum(w*a-). The
 *       pair sums of both halves are at most 32258 in magnitude and their difference is the true pair sum of
 *       w*a, which also fits, so the wrapping i16 subtraction is exact.
 * Compute threads and blocked prefill: see "compute threads" and forward(). Neither changes any result bit.
 * All float code avoids fused multiply-add (-ffp-contract=off) so results are identical on every engine. */
#include <wasm_simd128.h>
typedef signed char i8;
typedef unsigned char u8;
typedef short i16;
typedef unsigned short u16;
typedef int i32;
typedef unsigned u32;
typedef unsigned long long u64;
typedef double f64;
#define EXPORT(n) __attribute__((export_name(n)))
#define INLINE static inline __attribute__((always_inline))
#ifdef PROFILE
__attribute__((import_module("env"), import_name("tick"))) void tick(u32);
#define TICK(id) tick(id)
#else
#define TICK(id) ((void)0)
#endif
enum { P_EMBED, P_NORMQ, P_G_IN, P_G_CONV, P_G_DELTA, P_G_POST, P_G_OUT, P_S_IN, P_S_PREP, P_S_ATT, P_S_OUT, P_E_IN, P_E_ATT,
       P_E_OUT, P_F_UP, P_F_ACT, P_F_DOWN, P_FINAL, P_LOGITS };

enum { F32 = 32, Q4 = 4, Q8 = 8, MAX_LAYERS = 64, MAX_ORDERS = 4, MAX_SLOTS = 16, HEAD_PAD = 128, PB = 16 };
enum { C_VOCAB, C_D, C_LAYERS, C_FFN, C_GH, C_GD, C_SH, C_SKV, C_SD, C_WIN, C_EH, C_ED, C_NORD, C_MATCH, C_BUCKETS,
       C_CAP, C_BODY, C_EMBED, C_ORD, C_PLAN_FROM = C_ORD + MAX_ORDERS, C_PLAN_WIDTH, C_SENSE_WIDTH, C_SENSE_TOKENS, C_PLAN_PICK,
       C_SINK_TOKENS, C_VAULT_HEADS, C_VAULT_KV_HEADS, C_VAULT_DIM, C_VAULT_CHUNK, C_VAULT_TOPK, C_LORA_ADAPTERS, C_LORA_RANK, C_LORA_ALPHA_X100, C_HELM };
enum { T_NORM1, T_NORM2, T_UP, T_DOWN, T_IN, T_OUT, T_BA, T_CONV, T_ALOG, T_DT, T_NORM_A, T_NORM_B,
       T_ENORM, T_EIN, T_EQN, T_EKN, T_ESLOT, T_EDIST, T_ENULL, T_EOUT,
       T_VNORM, T_VQ, T_VKV, T_VSAL, T_VQN, T_VKN, T_VNULL, T_VGIST, T_VOUT, T_LORA_UA, T_LORA_UB, T_LORA_DA, T_LORA_DB, TS };
enum { KIND_S = 1, KIND_ECHO = 2, KIND_VAULT = 4 };
enum { MAX_VAULT_CHUNKS = 2048, MAX_VAULT_TOPK = 32, MAX_LORA_ADAPTERS = 16, MAX_CTRL_RECENT = 4096 };
enum { END = 2, USER = 3, ASSISTANT = 4, FIRST_TEXT = 16, MAX_PLAN_HEADS = 8, HELM_TURN_HEADS = 7, HELM_MODE_HEAD = 7, MAX_PLAN_CLASSES = 64, PICK_CAP = 1024 };
enum { P_NORM_A, P_NORM_M, P_TRUNK, P_HEAD, S_SALIENCE = P_HEAD + 2 * MAX_PLAN_HEADS, S_PROJECT, S_LANG, S_BIAS,
       P_PICK_NORM, P_PICK_WEIGHT, P_PICK_BIAS, P_STEER, P_GATE = P_STEER + MAX_LAYERS,
       P_MODE_NORM = P_GATE + MAX_LAYERS, P_MODE_WEIGHT, P_MODE_BIAS };
static u32 plan_sizes[MAX_PLAN_HEADS], plan_classes;

static u32 cfg[48];
static u32 circuits[P_MODE_BIAS + 1];
static u8 kinds[MAX_LAYERS];
static u32 tab[MAX_LAYERS * TS + 2];
static f64 inv_freq[HEAD_PAD];

typedef struct { u32 pos, doc, pad[2]; } Run;
typedef struct {
    u32 n;
    u32 slot[MAX_SLOTS], position[MAX_SLOTS];
    float weight[MAX_SLOTS];
    float null_weight;
} EchoInfo;

typedef struct {
    float probabilities[MAX_PLAN_CLASSES], reg[MAX_PLAN_CLASSES];
    u32 forced[MAX_PLAN_HEADS], valid, active, seen_user, count, pending[MAX_PLAN_HEADS];
} PlanState;
typedef struct { u32 count; u8 tags[PICK_CAP]; } PickState;

typedef struct { u32 layers, chunk, topk, num_chunks, cur_len, max_chunks, last_n; u32 top_chunks[MAX_VAULT_TOPK]; float top_scores[MAX_VAULT_TOPK]; float null_weight, gist_weight, fine_weight; } VaultInfo;
typedef struct { u32 adapters, rank; float alpha; float weights[MAX_LORA_ADAPTERS]; } LoraInfo;
static VaultInfo vinfo;
static LoraInfo linfo;
static u32 n_vault, vault_start, vault_cap, vault_meta_bytes, vault_chunk_bytes, sense_valid;
static float *v_gist_logits, *v_coarse, *v_scores, *v_top_score, *v_sal_w, *v_kg_tmp, *v_k_gists, *lora_h;
static u32 *v_top_idx;
static float lora_w[MAX_LORA_ADAPTERS];
static u8 lora_roles[MAX_LORA_ADAPTERS] = {0,1,2,3,255,255,255,255,255,255,255,255,255,255,255,255};
static float *ctrl_work, *ctrl_cand_p, ctrl_stats[6];
static u32 *ctrl_cand_id, ctrl_recent[MAX_CTRL_RECENT];
static u16 *ctrl_match;
static float ctrl_tau=5, ctrl_min_p=0.05f, ctrl_dry_mult=0, ctrl_dry_base=1.75f, ctrl_temp=1, ctrl_top_p=1, ctrl_mu=10;
static u32 ctrl_seed=1;
EXPORT("ctrl_reset") void ctrl_reset(void);
static Run *run;
static EchoInfo info;
static PlanState *plan;
static f64 *plan_sum;
static float *plan_input, *plan_hidden, *plan_steer, *helm_gate;
static float plan_changes[PB][MAX_PLAN_CLASSES];
static PickState *pick;
static u32 *sense_ids;
static float *sense_row, *sense_pool, *sense_mean, *sense_out;
static u32 top, persist_start, persist_end, kv_start, bucket_bits;
static float *gstate[MAX_LAYERS], *gconv[MAX_LAYERS], *kring[MAX_LAYERS], *vring[MAX_LAYERS];
/* x, u, big and gout hold one row per token of the block, d, d, bs and gs floats apart. */
static float *x, *u, *big, *gout, *scores, *logits, *a_scale, *rope_c, *rope_s;
static u32 blk[PB], pos0, bs, gs, kstride, ags;
static i8 *a_main, *a_pos, *a_neg;
static i16 *a16;
static i32 *a_corr;
static const float *psrc;
static u32 pstride;
static u16 *tokens, *kv;
static u32 *prev[MAX_ORDERS], *bucket[MAX_ORDERS];
static u32 found_slot[PB][MAX_SLOTS], found_at[PB][MAX_SLOTS], found_n[PB];
static u32 kv_stride;
static u32 *prev_all, *bucket_all;

EXPORT("config") u32 *config_ptr(void) { return cfg; }
EXPORT("kinds") u8 *kinds_ptr(void) { return kinds; }
EXPORT("tensors") u32 *tensors_ptr(void) { return tab; }
EXPORT("circuit_tensors") u32 *circuit_tensors(void) { return circuits; }
EXPORT("circuit_capacity") u32 circuit_capacity(void) { return sizeof circuits / sizeof circuits[0]; }
EXPORT("plan_info") PlanState *plan_info(void) { return plan; }
EXPORT("plan_sizes") u32 *plan_sizes_ptr(void) { return plan_sizes; }
EXPORT("pick_info") const PickState *pick_info(void) { return pick; }
EXPORT("plan_force") u32 plan_force(u32 head, u32 index) {
    if (!plan || head >= MAX_PLAN_HEADS || index > plan_sizes[head]) return 0;
    plan->pending[head] = index;
    return 1;
}
EXPORT("frequencies") f64 *frequencies_ptr(void) { return inv_freq; }
EXPORT("echo_info") EchoInfo *echo_info_ptr(void) { return &info; }
EXPORT("position") u32 position(void) { return run->pos; }
#ifdef __wasm_relaxed_simd__
EXPORT("relaxed") u32 relaxed(void) { return 1; }
#else
EXPORT("relaxed") u32 relaxed(void) { return 0; }
#endif

static void *take(u32 bytes) {
    top = (top + 63) & ~63u;
    void *p = (void *)top;
    top += bytes;
    return p;
}

INLINE float lane_sum(v128_t v) {
    return (wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1)) +
           (wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3));
}

/* exp for x in [-87, 80]: reduce by ln2, evaluate through the sixth-order term, scale by 2^n. */
INLINE v128_t exp4(v128_t v) {
    v = wasm_f32x4_min(wasm_f32x4_max(v, wasm_f32x4_splat(-87.0f)), wasm_f32x4_splat(80.0f));
    v128_t n = wasm_f32x4_nearest(wasm_f32x4_mul(v, wasm_f32x4_splat(1.44269504089f)));
    v128_t r = wasm_f32x4_sub(v, wasm_f32x4_mul(n, wasm_f32x4_splat(0.693359375f)));
    r = wasm_f32x4_sub(r, wasm_f32x4_mul(n, wasm_f32x4_splat(-0.00021219444f)));
    v128_t p = wasm_f32x4_splat(1.0f / 720);
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.0f / 120));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.0f / 24));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.0f / 6));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(0.5f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.0f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.0f));
    v128_t bits = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127));
    return wasm_f32x4_mul(p, wasm_i32x4_shl(bits, 23));
}
static float expf1(float v) { return wasm_f32x4_extract_lane(exp4(wasm_f32x4_splat(v)), 0); }

INLINE v128_t sigmoid4(v128_t v) {
    v128_t one = wasm_f32x4_splat(1.0f);
    v128_t z = exp4(wasm_f32x4_neg(wasm_f32x4_abs(v)));
    v128_t top = wasm_v128_bitselect(one, z, wasm_f32x4_ge(v, wasm_f32x4_splat(0)));
    return wasm_f32x4_div(top, wasm_f32x4_add(one, z));
}

static void silu(float *v, u32 n) {
    for (u32 i = 0; i < n; i += 4) {
        v128_t a = wasm_v128_load(v + i);
        wasm_v128_store(v + i, wasm_f32x4_mul(a, sigmoid4(a)));
    }
}

/* log(1+z) for z in [0,1] through 2*atanh(z/(2+z)). */
static float log1p_unit(float z) {
    float w = z / (2.0f + z), w2 = w * w;
    float p = 1.0f / 15;
    p = p * w2 + 1.0f / 13;
    p = p * w2 + 1.0f / 11;
    p = p * w2 + 1.0f / 9;
    p = p * w2 + 1.0f / 7;
    p = p * w2 + 1.0f / 5;
    p = p * w2 + 1.0f / 3;
    p = p * w2 + 1.0f;
    return 2.0f * w * p;
}
static float softplus(float v) {
    float a = v < 0 ? -v : v;
    return (v > 0 ? v : 0.0f) + log1p_unit(expf1(-a));
}

static void rms(const float *src, const float *g, float *out, u32 n) {
    v128_t acc = wasm_f32x4_splat(0);
    for (u32 i = 0; i < n; i += 4) {
        v128_t a = wasm_v128_load(src + i);
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(a, a));
    }
    v128_t s = wasm_f32x4_splat(1.0f / __builtin_sqrtf(lane_sum(acc) / (float)n + 1e-5f));
    for (u32 i = 0; i < n; i += 4)
        wasm_v128_store(out + i, wasm_f32x4_mul(wasm_v128_load(g + i), wasm_f32x4_mul(wasm_v128_load(src + i), s)));
}

/* ---- f16 storage for Echo keys and values ---- */
static u16 to_half(float f) {
    u32 b;
    __builtin_memcpy(&b, &f, 4);
    u32 sign = (b >> 16) & 0x8000, e = (b >> 23) & 0xff, m = b & 0x7fffff;
    if (e >= 143) return sign | 0x7bff;
    if (e >= 113) {
        u32 h = ((e - 112) << 10) | (m >> 13), rem = m & 0x1fff;
        h += rem > 0x1000 || (rem == 0x1000 && (h & 1));
        return sign | (h >= 0x7c00 ? 0x7bff : h);
    }
    if (e < 102) return sign;
    u32 m24 = m | 0x800000, shift = 126 - e, h = m24 >> shift, rem = m24 & ((1u << shift) - 1), half = 1u << (shift - 1);
    h += rem > half || (rem == half && (h & 1));
    return sign | h;
}
INLINE v128_t half4(v128_t w) {
    v128_t sign = wasm_i32x4_shl(wasm_v128_and(w, wasm_i32x4_splat(0x8000)), 16);
    v128_t mag = wasm_i32x4_shl(wasm_v128_and(w, wasm_i32x4_splat(0x7fff)), 13);
    return wasm_v128_or(sign, wasm_f32x4_mul(mag, wasm_f32x4_splat(5.192296858534828e33f)));
}
/* Dot product of a float vector with n f16 values (n % 8 == 0). */
static float dot_half(const float *a, const u16 *h, u32 n) {
    v128_t acc = wasm_f32x4_splat(0);
    for (u32 i = 0; i < n; i += 8) {
        v128_t w = wasm_v128_load(h + i);
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(a + i), half4(wasm_u32x4_extend_low_u16x8(w))));
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(a + i + 4), half4(wasm_u32x4_extend_high_u16x8(w))));
    }
    return lane_sum(acc);
}
static void axpy_half(float *out, float a, const u16 *h, u32 n) {
    v128_t s = wasm_f32x4_splat(a);
    for (u32 i = 0; i < n; i += 8) {
        v128_t w = wasm_v128_load(h + i);
        wasm_v128_store(out + i, wasm_f32x4_add(wasm_v128_load(out + i), wasm_f32x4_mul(s, half4(wasm_u32x4_extend_low_u16x8(w)))));
        wasm_v128_store(out + i + 4, wasm_f32x4_add(wasm_v128_load(out + i + 4), wasm_f32x4_mul(s, half4(wasm_u32x4_extend_high_u16x8(w)))));
    }
}

/* ---- activation quantization ---- */
/* Vector v of a block owns slice v of every activation buffer (strides kstride and ags). */
static void quantize_vector(const float *src, u32 K, u32 fmt, u32 v) {
    float *scale = a_scale + (u64)v * ags;
#ifdef __wasm_relaxed_simd__
    i8 *main = a_main + (u64)v * kstride, *pos = a_pos + (u64)v * kstride, *neg = a_neg + (u64)v * kstride;
    i32 *corr = a_corr + (u64)v * 4 * ags;
#else
    i16 *wide = a16 + (u64)v * kstride;
#endif
    for (u32 g = 0; g < K / 32; g++) {
        const float *p = src + 32 * g;
        v128_t m[8], peak = wasm_f32x4_splat(0);
        for (int i = 0; i < 8; i++) {
            m[i] = wasm_v128_load(p + 4 * i);
            peak = wasm_f32x4_max(peak, wasm_f32x4_abs(m[i]));
        }
        peak = wasm_f32x4_max(peak, wasm_i32x4_shuffle(peak, peak, 2, 3, 0, 1));
        peak = wasm_f32x4_max(peak, wasm_i32x4_shuffle(peak, peak, 1, 0, 3, 2));
        float hi = wasm_f32x4_extract_lane(peak, 0);
        hi = hi > 1e-12f ? hi : 1e-12f;
        scale[g] = hi / 127.0f;
        v128_t inv = wasm_f32x4_splat(127.0f / hi), c[8];
        for (int i = 0; i < 8; i++) c[i] = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(m[i], inv)));
        v128_t lo = wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(c[0], c[1]), wasm_i16x8_narrow_i32x4(c[2], c[3]));
        v128_t up = wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(c[4], c[5]), wasm_i16x8_narrow_i32x4(c[6], c[7]));
        lo = wasm_i8x16_max(lo, wasm_i8x16_splat(-127));
        up = wasm_i8x16_max(up, wasm_i8x16_splat(-127));
#ifdef __wasm_relaxed_simd__
        if (fmt == Q4) {
            wasm_v128_store(main + 32 * g, lo);
            wasm_v128_store(main + 32 * g + 16, up);
            v128_t sum = wasm_i32x4_add(wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_extadd_pairwise_i8x16(lo)),
                                        wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_extadd_pairwise_i8x16(up)));
            wasm_v128_store(corr + 4 * g, wasm_i32x4_neg(wasm_i32x4_shl(sum, 3)));
        } else {
            /* Store |a| in [0, 127] and its sign mask (0x00 or 0xff) so dot_q8 needs 2 DOT16s instead of 4. */
            wasm_v128_store(pos + 32 * g, wasm_i8x16_abs(lo));
            wasm_v128_store(pos + 32 * g + 16, wasm_i8x16_abs(up));
            wasm_v128_store(neg + 32 * g, wasm_i8x16_shr(lo, 7));
            wasm_v128_store(neg + 32 * g + 16, wasm_i8x16_shr(up, 7));
        }
#else
        (void)fmt;
        wasm_v128_store(wide + 32 * g, wasm_i16x8_extend_low_i8x16(lo));
        wasm_v128_store(wide + 32 * g + 8, wasm_i16x8_extend_high_i8x16(lo));
        wasm_v128_store(wide + 32 * g + 16, wasm_i16x8_extend_low_i8x16(up));
        wasm_v128_store(wide + 32 * g + 24, wasm_i16x8_extend_high_i8x16(up));
#endif
    }
}

/* Quantizes nb vectors of K floats, `sstride` apart. F32 bodies keep the floats and read them in place. */
static void prepare(const float *src, u32 sstride, u32 K, u32 fmt, u32 nb) {
    psrc = src;
    pstride = sstride;
    if (fmt == F32) return;
    for (u32 v = 0; v < nb; v++) quantize_vector(src + (u64)v * sstride, K, fmt, v);
}

/* ---- matrix products ---- */
/* A tile is R rows against V vectors. Each weight group is unpacked once and dotted with all V activation groups, so a
 * block of prompt tokens reads every weight row once. The accumulation order per (row, vector) is the same for every R
 * and V, so single-token and blocked results are identical bit for bit. */
#ifndef DECODE_ROWS
#define DECODE_ROWS 4
#endif
#ifndef BLOCK_ROWS
#define BLOCK_ROWS 2
#endif
#ifndef BLOCK_VECS
#define BLOCK_VECS 4
#endif
typedef struct { v128_t a, b; } Wg;
#ifdef __wasm_relaxed_simd__
#define DOT16(a, b) wasm_i16x8_relaxed_dot_i8x16_i7x16(a, b)
INLINE Wg wload_q4(const u8 *p) {
    v128_t c = wasm_v128_load(p + 4);
    return (Wg){wasm_v128_and(c, wasm_i8x16_splat(15)), wasm_u8x16_shr(c, 4)};
}
INLINE Wg wload_q8(const u8 *p) { return (Wg){wasm_v128_load(p + 4), wasm_v128_load(p + 20)}; }
INLINE v128_t dot_q4(Wg w, u32 v, u32 g) {
    const i8 *a = a_main + (u64)v * kstride + 32 * g;
    v128_t pairs = wasm_i16x8_add(DOT16(wasm_v128_load(a), w.a), DOT16(wasm_v128_load(a + 16), w.b));
    return wasm_i32x4_add(wasm_i32x4_extadd_pairwise_i16x8(pairs), wasm_v128_load(a_corr + 4 * ((u64)v * ags + g)));
}
INLINE v128_t dot_q8(Wg w, u32 v, u32 g) {
    const i8 *aa = a_pos + (u64)v * kstride + 32 * g, *sg = a_neg + (u64)v * kstride + 32 * g;
    v128_t s0 = wasm_v128_load(sg), s1 = wasm_v128_load(sg + 16);
    v128_t lo = DOT16(wasm_i8x16_sub_sat(wasm_v128_xor(w.a, s0), s0), wasm_v128_load(aa));
    v128_t hi = DOT16(wasm_i8x16_sub_sat(wasm_v128_xor(w.b, s1), s1), wasm_v128_load(aa + 16));
    return wasm_i32x4_add(wasm_i32x4_extadd_pairwise_i16x8(lo), wasm_i32x4_extadd_pairwise_i16x8(hi));
}
#else
INLINE v128_t dot_pair(v128_t w, const i16 *a) {
    return wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w), wasm_v128_load(a)),
                          wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w), wasm_v128_load(a + 8)));
}
INLINE Wg wload_q4(const u8 *p) {
    v128_t c = wasm_v128_load(p + 4), eight = wasm_i8x16_splat(8);
    return (Wg){wasm_i8x16_sub(wasm_v128_and(c, wasm_i8x16_splat(15)), eight), wasm_i8x16_sub(wasm_u8x16_shr(c, 4), eight)};
}
INLINE Wg wload_q8(const u8 *p) { return (Wg){wasm_v128_load(p + 4), wasm_v128_load(p + 20)}; }
INLINE v128_t dot_q4(Wg w, u32 v, u32 g) {
    const i16 *a = a16 + (u64)v * kstride + 32 * g;
    return wasm_i32x4_add(dot_pair(w.a, a), dot_pair(w.b, a + 16));
}
#define dot_q8 dot_q4
#endif

INLINE void tile(const u8 *w, u32 stride, u32 groups, float *y, u32 ys, u32 v0, int add, u32 fmt, const int R, const int V) {
    u32 bytes = fmt == Q4 ? 20 : 36;
    v128_t acc[4][4];
    for (int i = 0; i < R; i++)
        for (int j = 0; j < V; j++) acc[i][j] = wasm_f32x4_splat(0);
    for (u32 g = 0; g < groups; g++) {
        v128_t sa[4];
        for (int j = 0; j < V; j++) sa[j] = wasm_f32x4_splat(a_scale[(u64)(v0 + j) * ags + g]);
        for (int i = 0; i < R; i++) {
            const u8 *p = w + (u64)i * stride + (u64)g * bytes;
            Wg wg = fmt == Q4 ? wload_q4(p) : wload_q8(p);
            v128_t ws = wasm_v128_load32_splat(p);
            for (int j = 0; j < V; j++) {
                v128_t d = fmt == Q4 ? dot_q4(wg, v0 + j, g) : dot_q8(wg, v0 + j, g);
                v128_t s = wasm_f32x4_mul(ws, sa[j]);
                acc[i][j] = wasm_f32x4_add(acc[i][j], wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d), s));
            }
        }
    }
    for (int i = 0; i < R; i++)
        for (int j = 0; j < V; j++) {
            float *out = y + (u64)(v0 + j) * ys + i;
            *out = (add ? *out : 0.0f) + lane_sum(acc[i][j]);
        }
}

INLINE void quant_rows(const u8 *w, u32 rows, u32 K, float *y, u32 ys, int add, u32 fmt, u32 nb) {
    u32 groups = K / 32, stride = groups * (fmt == Q4 ? 20 : 36);
    if (nb == 1) {
        for (u32 r = 0; r < rows; r += DECODE_ROWS) tile(w + (u64)r * stride, stride, groups, y + r, ys, 0, add, fmt, DECODE_ROWS, 1);
        return;
    }
    for (u32 r = 0; r < rows; r += BLOCK_ROWS)
        for (u32 v0 = 0; v0 < nb; v0 += BLOCK_VECS) {
            const u8 *wr = w + (u64)r * stride;
            switch (nb - v0 < BLOCK_VECS ? nb - v0 : BLOCK_VECS) {
            case 1: tile(wr, stride, groups, y + r, ys, v0, add, fmt, BLOCK_ROWS, 1); break;
            case 2: tile(wr, stride, groups, y + r, ys, v0, add, fmt, BLOCK_ROWS, 2); break;
            case 3: tile(wr, stride, groups, y + r, ys, v0, add, fmt, BLOCK_ROWS, 3); break;
            default: tile(wr, stride, groups, y + r, ys, v0, add, fmt, BLOCK_ROWS, 4); break;
            }
        }
}
static void run_rows(u32 fmt, const u8 *w, u32 rows, u32 K, float *y, u32 ys, int add, u32 nb) {
    if (fmt == Q4) quant_rows(w, rows, K, y, ys, add, Q4, nb);
    else quant_rows(w, rows, K, y, ys, add, Q8, nb);
}
static void rows_f32(const float *w, u32 rows, u32 K, const float *vec, float *y, int add) {
    for (u32 r = 0; r < rows; r++, w += K) {
        v128_t acc = wasm_f32x4_splat(0);
        u32 end = K & ~3u;
        for (u32 j = 0; j < end; j += 4) acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(w + j), wasm_v128_load(vec + j)));
        float dot = lane_sum(acc);
        for (u32 j = end; j < K; j++) dot += w[j] * vec[j];
        y[r] = (add ? y[r] : 0.0f) + dot;
    }
}


/* ---- compute threads ---- */
/* The caller of matvec splits the rows of one product into chunks. Helper threads (helper_run, one web worker each, all
 * sharing this memory) and the caller claim chunks from one 64-bit word: generation | chunk count | next chunk. A claim is a
 * compare-and-swap on the whole word, so a thread that wakes late can only claim a chunk of the job it read. Each row is
 * computed by exactly one thread with the same kernel, so results do not depend on the thread count. Without atomics
 * (the single-thread builds) the product runs in the caller. */
#ifdef __wasm_atomics__
enum { MAX_HELPERS = 7, HELPER_STACK = 65536, HELPER_SPIN = 1 << 19, CALLER_SPIN = 1 << 17 };
typedef struct { const u8 *w; float *y; u32 fmt, rows, K, ys, add, nb, chunk; } Job;
static struct {
    u64 claim __attribute__((aligned(64)));
    u32 bell __attribute__((aligned(64)));
    u32 sleepers;
    u32 pending __attribute__((aligned(64)));
    u32 threads, generation;
    Job job;
} pool __attribute__((aligned(64)));
static u8 helper_stacks[MAX_HELPERS][HELPER_STACK] __attribute__((aligned(16)));

static void do_chunk(const Job *j, u32 idx) {
    u32 r0 = idx * j->chunk, r1 = r0 + j->chunk < j->rows ? r0 + j->chunk : j->rows;
    u32 stride = j->K / 32 * (j->fmt == Q4 ? 20 : 36);
    run_rows(j->fmt, j->w + (u64)r0 * stride, r1 - r0, j->K, j->y + r0, j->ys, j->add, j->nb);
}
static void drain(void) {
    for (;;) {
        u64 c = __atomic_load_n(&pool.claim, __ATOMIC_ACQUIRE);
        u32 idx = (u32)c & 0xffff, total = ((u32)c >> 16) & 0xffff;
        if (idx >= total) return;
        if (!__atomic_compare_exchange_n(&pool.claim, &c, c + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
        /* The claimed chunk keeps pending above zero, so the caller cannot publish another job while the job is copied. */
        Job j = pool.job;
        do_chunk(&j, idx);
        if (__atomic_sub_fetch(&pool.pending, 1, __ATOMIC_ACQ_REL) == 0) __builtin_wasm_memory_atomic_notify((int *)&pool.pending, 1);
    }
}
static void parallel_rows(u32 fmt, const u8 *w, u32 rows, u32 K, float *y, u32 ys, int add, u32 nb) {
    u32 n = pool.threads, chunk = ((rows + 4 * n - 1) / (4 * n) + 15) & ~15u;
    if (n < 2 || rows < 128 || chunk >= rows) return run_rows(fmt, w, rows, K, y, ys, add, nb);
    u32 total = (rows + chunk - 1) / chunk;
    pool.job = (Job){w, y, fmt, rows, K, ys, add, nb, chunk};
    __atomic_store_n(&pool.pending, total, __ATOMIC_RELAXED);
    __atomic_store_n(&pool.claim, ((u64)++pool.generation << 32) | ((u64)total << 16), __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&pool.bell, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&pool.sleepers, __ATOMIC_SEQ_CST)) __builtin_wasm_memory_atomic_notify((int *)&pool.bell, ~0u);
    drain();
    for (u32 i = 0; i < CALLER_SPIN; i++)
        if (!__atomic_load_n(&pool.pending, __ATOMIC_ACQUIRE)) return;
    for (u32 p; (p = __atomic_load_n(&pool.pending, __ATOMIC_ACQUIRE));) __builtin_wasm_memory_atomic_wait32((int *)&pool.pending, (int)p, -1);
}
/* Top of the private stack of helper `id` (1..MAX_HELPERS); the host sets the stack pointer to it before helper_run. */
EXPORT("helper_stack") u32 helper_stack(u32 id) { return (u32)helper_stacks[id - 1] + HELPER_STACK; }
/* Serves matrix jobs until the host terminates the thread; sleeps on the bell after a short spin. */
EXPORT("helper_run") void helper_run(void) {
    u32 seen = __atomic_load_n(&pool.bell, __ATOMIC_ACQUIRE);
    for (;;) {
        u32 bell, spins = 0;
        while ((bell = __atomic_load_n(&pool.bell, __ATOMIC_ACQUIRE)) == seen) {
            if (++spins < HELPER_SPIN) continue;
            __atomic_add_fetch(&pool.sleepers, 1, __ATOMIC_SEQ_CST);
            __builtin_wasm_memory_atomic_wait32((int *)&pool.bell, (int)seen, -1);
            __atomic_sub_fetch(&pool.sleepers, 1, __ATOMIC_SEQ_CST);
            spins = 0;
        }
        seen = bell;
        drain();
    }
}
/* Compute threads including the caller; 1 runs every product in the caller. */
EXPORT("set_threads") void set_threads(u32 n) { pool.threads = n < 1 ? 1 : n > MAX_HELPERS + 1 ? MAX_HELPERS + 1 : n; }
EXPORT("threaded") u32 threaded(void) { return 1; }
#else
static void parallel_rows(u32 fmt, const u8 *w, u32 rows, u32 K, float *y, u32 ys, int add, u32 nb) { run_rows(fmt, w, rows, K, y, ys, add, nb); }
EXPORT("set_threads") void set_threads(u32 n) { (void)n; }
EXPORT("threaded") u32 threaded(void) { return 0; }
#endif

/* y[v*ys + r] (+)= row r of the matrix times vector v, for rows r < rows and the nb vectors given to prepare(). */
static void matvec(u32 fmt, u32 w, u32 rows, u32 K, float *y, u32 ys, int add, u32 nb) {
    if (fmt == F32) {
        for (u32 v = 0; v < nb; v++) rows_f32((const float *)w, rows, K, psrc + (u64)v * pstride, y + (u64)v * ys, add);
        return;
    }
    parallel_rows(fmt, (const u8 *)w, rows, K, y, ys, add, nb);
}

static void embed_row(u32 token, float *out) {
    u32 d = cfg[C_D], fmt = cfg[C_EMBED], w = tab[cfg[C_LAYERS] * TS];
    if (fmt == F32) {
        __builtin_memcpy(out, (const float *)w + (u64)token * d, 4 * d);
        return;
    }
    u32 bytes = fmt == Q4 ? 20 : 36;
    const u8 *p = (const u8 *)w + (u64)token * (d / 32) * bytes;
    for (u32 g = 0; g < d / 32; g++, p += bytes, out += 32) {
        float s;
        __builtin_memcpy(&s, p, 4);
        if (fmt == Q4) {
            for (int k = 0; k < 16; k++) {
                out[k] = s * (float)((p[4 + k] & 15) - 8);
                out[k + 16] = s * (float)((p[4 + k] >> 4) - 8);
            }
        } else {
            for (int k = 0; k < 32; k++) out[k] = s * (float)((const i8 *)(p + 4))[k];
        }
    }
}

/* ---- Plan and Sense ---- */
static void softmax(float *v, const float *bias, u32 n) {
    float peak = v[0] += bias[0];
    for (u32 i = 1; i < n; i++) {
        v[i] += bias[i];
        if (v[i] > peak) peak = v[i];
    }
    float sum = 0;
    for (u32 i = 0; i < n; i++) sum += (v[i] = expf1(v[i] - peak));
    for (u32 i = 0; i < n; i++) v[i] /= sum;
}

static void plan_reply(const float *row, float *reg) {
    u32 d = cfg[C_D], width = cfg[C_PLAN_WIDTH];
    float *mean = plan_input + d;
    for (u32 i = 0; i < d; i++) mean[i] = plan->count ? (float)(plan_sum[i] / (f64)plan->count) : 0;
    rms(row, (const float *)circuits[P_NORM_A], plan_input, d);
    rms(mean, (const float *)circuits[P_NORM_M], mean, d);
    rows_f32((const float *)circuits[P_TRUNK], width, 2 * d, plan_input, plan_hidden, 0);
    silu(plan_hidden, width);
    for (u32 h = 0, off = 0; h < (cfg[C_HELM] ? HELM_TURN_HEADS : MAX_PLAN_HEADS) && plan_sizes[h]; off += plan_sizes[h++]) {
        float *p = plan->probabilities + off;
        rows_f32((const float *)circuits[P_HEAD + 2 * h], plan_sizes[h], width, plan_hidden, p, 0);
        softmax(p, (const float *)circuits[P_HEAD + 2 * h + 1], plan_sizes[h]);
        u32 forced = plan->forced[h] = plan->pending[h];
        plan->pending[h] = 0;
        for (u32 i = 0; i < plan_sizes[h]; i++) reg[off + i] = forced ? i + 1 == forced : p[i];
    }
    __builtin_memcpy(plan->reg, reg, 4 * (plan_classes - (cfg[C_HELM] ? plan_sizes[HELM_MODE_HEAD] : 0)));
    plan->active = plan->valid = 1;
}

static void pick_tag(const float *row, u32 d) {
    u32 n = cfg[C_PLAN_PICK], best = 0;
    float logits[MAX_PLAN_CLASSES];
    const float *bias = (const float *)circuits[P_PICK_BIAS];
    rms(row, (const float *)circuits[P_PICK_NORM], plan_input, d);
    rows_f32((const float *)circuits[P_PICK_WEIGHT], n, d, plan_input, logits, 0);
    float high = logits[0] + bias[0];
    for (u32 i = 1; i < n; i++) {
        float score = logits[i] + bias[i];
        if (score > high) { high = score; best = i; }
    }
    pick->tags[pick->count++] = (u8)best;
}

/* Read the lower residuals in token order. Each upper layer then replays only the register changes. */
static void plan_read(u32 nb) {
    u32 d = cfg[C_D];
    for (u32 b = 0; b < nb; b++) {
        if (cfg[C_HELM]) {
            const float *row = x + (u64)b * d;
            u32 token = blk[b], mode_off = plan_classes - plan_sizes[HELM_MODE_HEAD], modes = plan_sizes[HELM_MODE_HEAD];
            if (pick && token != USER && plan->seen_user && pick->count < PICK_CAP) pick_tag(row, d);
            if (token == ASSISTANT) plan_reply(row, plan_changes[b]);
            if (token == END) { plan->active = 0; plan->pending[HELM_MODE_HEAD] = 0; }
            if (token == USER) {
                plan->seen_user = 1; plan->count = 0;
                if (pick) __builtin_memset(pick, 0, sizeof *pick);
                __builtin_memset(plan_sum, 0, sizeof(*plan_sum) * d);
            } else if (token != ASSISTANT && plan->seen_user) {
                for (u32 i = 0; i < d; i++) plan_sum[i] += row[i];
                plan->count++;
            }
            rms(row, (const float *)circuits[P_MODE_NORM], plan_input, d);
            float *p = plan->probabilities + mode_off;
            rows_f32((const float *)circuits[P_MODE_WEIGHT], modes, d, plan_input, p, 0);
            softmax(p, (const float *)circuits[P_MODE_BIAS], modes);
            u32 forced = plan->forced[HELM_MODE_HEAD] = plan->pending[HELM_MODE_HEAD];
            for (u32 i = 0; i < modes; i++) plan->reg[mode_off+i] = forced ? i+1 == forced : p[i];
            if (plan->active) __builtin_memcpy(plan_changes[b], plan->reg, 4 * plan_classes);
            else {
                __builtin_memset(plan->reg, 0, 4 * plan_classes);
                __builtin_memset(plan_changes[b], 0, 4 * plan_classes);
            }
            continue;
        }
        const float *row = x + (u64)b * d;
        if (pick && blk[b] != USER && plan->seen_user && pick->count < PICK_CAP) pick_tag(row, d);
        if (blk[b] == ASSISTANT) {
            plan_reply(row, plan_changes[b]);
            continue;
        }
        if (blk[b] == END) {
            plan->active = 0;
            __builtin_memset(plan->reg, 0, sizeof plan->reg);
        }
        if (blk[b] == USER) {
            plan->seen_user = 1;
            plan->count = 0;
            if (pick) __builtin_memset(pick, 0, sizeof *pick);
            __builtin_memset(plan_sum, 0, sizeof(*plan_sum) * d);
        } else if (plan->seen_user) {
            for (u32 i = 0; i < d; i++) plan_sum[i] += row[i];
            plan->count++;
        }
    }
}

static void plan_apply(u32 l, u32 nb, u32 active) {
    u32 d = cfg[C_D], from = cfg[C_PLAN_FROM];
    float *steer = plan_steer + (u64)(l - from) * d;
    const float *w = (const float *)circuits[P_STEER + l];
    for (u32 b = 0; b < nb; b++) {
        if (cfg[C_HELM]) {
            rows_f32(w, d, plan_classes, plan_changes[b], steer, 0);
            float *row = x + (u64)b * d;
            for (u32 i = 0; i < d; i++) row[i] += steer[i];
            continue;
        }
        if (blk[b] == ASSISTANT) {
            rows_f32(w, d, plan_classes, plan_changes[b], steer, 0);
            active = 1;
        } else if (blk[b] == END) active = 0;
        if (!active) continue;
        float *row = x + (u64)b * d;
        for (u32 i = 0; i < d; i += 4) {
            v128_t a = wasm_v128_load(row + i), s = wasm_v128_load(steer + i);
            wasm_v128_store(row + i, wasm_v128_bitselect(a, wasm_f32x4_add(a, s), wasm_f32x4_eq(s, wasm_f32x4_splat(0))));
        }
    }
}

EXPORT("sense_ids") u32 *sense_ids_ptr(void) { return sense_ids; }
EXPORT("sense") float *sense(u32 n) {
    u32 d = cfg[C_D], width = cfg[C_SENSE_WIDTH], count = 0;
    if (!width || n > cfg[C_SENSE_TOKENS]) return 0;
    for (u32 i = 0; i < n; i++) if (sense_ids[i] >= cfg[C_VOCAB]) return 0;
    sense_valid = 1;
    __builtin_memset(sense_pool, 0, 4 * d);
    __builtin_memset(sense_mean, 0, 4 * d);
    const float *salience = (const float *)circuits[S_SALIENCE];
    /* Softplus weights can differ by many orders of magnitude. Keep their sum in f64. */
    f64 total = 0;
    for (u32 i = 0; i < n; i++) {
        u32 id = sense_ids[i];
        if (id < FIRST_TEXT) continue;
        embed_row(id, sense_row);
        float a = softplus(salience[id]);
        total += a;
        count++;
        for (u32 j = 0; j < d; j++) {
            sense_pool[j] += a * sense_row[j];
            sense_mean[j] += sense_row[j];
        }
    }
    float *lang = sense_out + width;
    if (!count) {
        __builtin_memset(sense_out, 0, 4 * width);
        lang[0] = lang[1] = 0.5f;
        return sense_out;
    }
    total = total < 1e-30 ? 1e-30 : total;
    for (u32 j = 0; j < d; j++) {
        sense_pool[j] = (float)(sense_pool[j] / total);
        sense_mean[j] /= (float)count;
    }
    rows_f32((const float *)circuits[S_PROJECT], width, d, sense_pool, sense_out, 0);
    float sq = 0;
    for (u32 j = 0; j < width; j++) sq += sense_out[j] * sense_out[j];
    float norm = 1.0f / __builtin_sqrtf(sq + 1e-6f);
    for (u32 j = 0; j < width; j++) sense_out[j] *= norm;
    rows_f32((const float *)circuits[S_LANG], 2, d, sense_mean, lang, 0);
    softmax(lang, (const float *)circuits[S_BIAS], 2);
    return sense_out;
}

/* ---- f64 sine and cosine (fdlibm kernels) for rotary angles ---- */
static void sincos64(f64 v, float *s, float *c) {
    f64 n = __builtin_nearbyint(v * 6.36619772367581382433e-01);
    f64 r = (v - n * 1.57079632673412561417e+00) - n * 6.07710050650619224932e-11, z = r * r;
    f64 sn = r + r * z * (-1.66666666666666324348e-01 + z * (8.33333333332248946124e-03 + z * (-1.98412698298579493134e-04 +
             z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))));
    f64 cs = 1.0 - 0.5 * z + z * z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (2.48015872894767294178e-05 +
             z * (-2.75573143513906633035e-07 + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))));
    int q = (int)((long long)n & 3);
    f64 a = q & 1 ? cs : sn, b = q & 1 ? -sn : cs;
    *s = (float)(q & 2 ? -a : a);
    *c = (float)(q & 2 ? -b : b);
}

static void rope(float *v, u32 heads, u32 dim, const float *rope_c, const float *rope_s) {
    for (u32 h = 0; h < heads; h++, v += dim)
        for (u32 j = 0; j < dim / 2; j++) {
            float e = v[2 * j], o = v[2 * j + 1];
            v[2 * j] = e * rope_c[j] - o * rope_s[j];
            v[2 * j + 1] = e * rope_s[j] + o * rope_c[j];
        }
}

/* Per-head RMSNorm with a shared weight, in place. */
static void head_norm(float *v, const float *g, u32 heads, u32 dim) {
    for (u32 h = 0; h < heads; h++, v += dim) rms(v, g, v, dim);
}

static void unit_heads(float *v, u32 heads, u32 dim) {
    for (u32 h = 0; h < heads; h++, v += dim) {
        v128_t acc = wasm_f32x4_splat(0);
        for (u32 i = 0; i < dim; i += 4) acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(v + i), wasm_v128_load(v + i)));
        v128_t s = wasm_f32x4_splat(1.0f / __builtin_sqrtf(lane_sum(acc) + 1e-6f));
        for (u32 i = 0; i < dim; i += 4) wasm_v128_store(v + i, wasm_f32x4_mul(wasm_v128_load(v + i), s));
    }
}

/* ---- G layer ---- */
/* One head of the gated delta rule on S [dk][dv]. The decayed S^T k equals alpha * (S^T k) of the old S, so a
 * single sweep per 16-column strip reads S^T k and S^T q, then rewrites the strip: S = alpha*S + k v'^T and
 * S^T q = alpha*(S_old^T q) + (q.k) v'. */
static void delta_head(float *S, const float *q, const float *k, const float *v, float alpha, float beta, float *o, u32 dk, u32 dv) {
    v128_t qk = wasm_f32x4_splat(0);
    for (u32 i = 0; i < dk; i += 4) qk = wasm_f32x4_add(qk, wasm_f32x4_mul(wasm_v128_load(q + i), wasm_v128_load(k + i)));
    v128_t qkv = wasm_f32x4_splat(lane_sum(qk)), va = wasm_f32x4_splat(alpha), vb = wasm_f32x4_splat(beta);
    v128_t scale = wasm_f32x4_splat(1.0f / __builtin_sqrtf((float)dk));
    for (u32 j = 0; j < dv; j += 16) {
        v128_t ak[4], aq[4];
        for (int t = 0; t < 4; t++) ak[t] = aq[t] = wasm_f32x4_splat(0);
        for (u32 i = 0; i < dk; i++) {
            v128_t kk = wasm_f32x4_splat(k[i]), qq = wasm_f32x4_splat(q[i]);
            const float *row = S + (u64)i * dv + j;
            for (int t = 0; t < 4; t++) {
                v128_t s = wasm_v128_load(row + 4 * t);
                ak[t] = wasm_f32x4_add(ak[t], wasm_f32x4_mul(kk, s));
                aq[t] = wasm_f32x4_add(aq[t], wasm_f32x4_mul(qq, s));
            }
        }
        v128_t vp[4];
        for (int t = 0; t < 4; t++) {
            vp[t] = wasm_f32x4_mul(vb, wasm_f32x4_sub(wasm_v128_load(v + j + 4 * t), wasm_f32x4_mul(va, ak[t])));
            wasm_v128_store(o + j + 4 * t, wasm_f32x4_mul(wasm_f32x4_add(wasm_f32x4_mul(va, aq[t]), wasm_f32x4_mul(qkv, vp[t])), scale));
        }
        for (u32 i = 0; i < dk; i++) {
            v128_t kk = wasm_f32x4_splat(k[i]);
            float *row = S + (u64)i * dv + j;
            for (int t = 0; t < 4; t++)
                wasm_v128_store(row + 4 * t, wasm_f32x4_add(wasm_f32x4_mul(va, wasm_v128_load(row + 4 * t)), wasm_f32x4_mul(kk, vp[t])));
        }
    }
}

/* ---- G layer ---- */
static void g_layer(u32 l, u32 nb) {
    u32 d = cfg[C_D], H = cfg[C_GH], dim = cfg[C_GD], inner = H * dim, body = cfg[C_BODY];
    const u32 *t = tab + l * TS;
    for (u32 b = 0; b < nb; b++) rms(x + (u64)b * d, (const float *)t[T_NORM1], u + (u64)b * d, d);
    prepare(u, d, d, body, nb);
    TICK(P_NORMQ);
    matvec(body, t[T_IN], 4 * inner, d, big, bs, 0, nb);
    TICK(P_G_IN);
    u32 ch = 3 * inner;
    const float *cw = (const float *)t[T_CONV], *alog = (const float *)t[T_ALOG], *dt = (const float *)t[T_DT];
    float *state = gconv[l];
    for (u32 b = 0; b < nb; b++) {
        float *row = big + (u64)b * bs, *ba = row + 4 * inner, *go = gout + (u64)b * gs;
        rows_f32((const float *)t[T_BA], 2 * H, d, u + (u64)b * d, ba, 0);
        for (u32 c = 0; c < ch; c += 4) {
            v128_t in = wasm_v128_load(row + c), s0 = wasm_v128_load(state + c), s1 = wasm_v128_load(state + ch + c), s2 = wasm_v128_load(state + 2 * ch + c);
            v128_t acc = wasm_f32x4_mul(wasm_v128_load(cw + c), s0);
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(cw + ch + c), s1));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(cw + 2 * ch + c), s2));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(cw + 3 * ch + c), in));
            wasm_v128_store(state + c, s1);
            wasm_v128_store(state + ch + c, s2);
            wasm_v128_store(state + 2 * ch + c, in);
            wasm_v128_store(row + c, acc);
        }
        silu(row, ch);
        float *q = row, *k = row + inner, *v = row + 2 * inner, *gate = row + 3 * inner;
        unit_heads(q, H, dim);
        unit_heads(k, H, dim);
        TICK(P_G_CONV);
        for (u32 h = 0; h < H; h++) {
            float beta = wasm_f32x4_extract_lane(sigmoid4(wasm_f32x4_splat(ba[h])), 0);
            float decay = -expf1(alog[h]) * softplus(ba[H + h] + dt[h]);
            delta_head(gstate[l] + (u64)h * dim * dim, q + h * dim, k + h * dim, v + h * dim, expf1(decay), beta, go + h * dim, dim, dim);
        }
        TICK(P_G_DELTA);
        head_norm(go, (const float *)t[T_NORM_A], H, dim);
        silu(gate, inner);
        for (u32 i = 0; i < inner; i += 4) wasm_v128_store(go + i, wasm_f32x4_mul(wasm_v128_load(go + i), wasm_v128_load(gate + i)));
        TICK(P_G_POST);
    }
    prepare(gout, gs, inner, body, nb);
    TICK(P_NORMQ);
    matvec(body, t[T_OUT], d, inner, x, d, 1, nb);
    TICK(P_G_OUT);
}

/* ---- S layer ---- */
/* Windowed attention for the query heads in q: ring slots 0..n-1 hold the live keys and values (softmax does not depend on
 * their order). Up to four query heads that share a KV head go through each key and value together; scores are kept
 * as [slot][head] vectors so the lane sums, the exponentials and the division run four heads at a time. The score of one
 * head is summed exactly as lane_sum does (lane pairs 0+1 and 2+3, then both). */
static void attend(u32 l, const float *q, float *gout, u32 n, u32 group, u32 KV, u32 dim) {
    u32 kvw = KV * dim;
    v128_t vnorm = wasm_f32x4_splat(1.0f / __builtin_sqrtf((float)dim));
    for (u32 kh = 0; kh < KV; kh++)
        for (u32 c0 = 0; c0 < group; c0 += 4) {
            u32 heads = group - c0 < 4 ? group - c0 : 4;
            const float *qh[4];
            for (u32 i = 0; i < 4; i++) qh[i] = q + ((u64)kh * group + c0 + (i < heads ? i : 0)) * dim;
            v128_t peak = wasm_f32x4_splat(-1e30f);
            for (u32 j = 0; j < n; j++) {
                const float *key = kring[l] + (u64)j * kvw + kh * dim;
                v128_t a0 = wasm_f32x4_splat(0), a1 = a0, a2 = a0, a3 = a0;
                for (u32 i = 0; i < dim; i += 4) {
                    v128_t kk = wasm_v128_load(key + i);
                    a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(qh[0] + i), kk));
                    a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(qh[1] + i), kk));
                    a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(wasm_v128_load(qh[2] + i), kk));
                    a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(wasm_v128_load(qh[3] + i), kk));
                }
                v128_t e = wasm_f32x4_add(wasm_i32x4_shuffle(a0, a1, 0, 2, 4, 6), wasm_i32x4_shuffle(a0, a1, 1, 3, 5, 7));
                v128_t f = wasm_f32x4_add(wasm_i32x4_shuffle(a2, a3, 0, 2, 4, 6), wasm_i32x4_shuffle(a2, a3, 1, 3, 5, 7));
                v128_t sc = wasm_f32x4_mul(wasm_f32x4_add(wasm_i32x4_shuffle(e, f, 0, 2, 4, 6), wasm_i32x4_shuffle(e, f, 1, 3, 5, 7)), vnorm);
                wasm_v128_store(scores + 4 * j, sc);
                peak = wasm_f32x4_max(peak, sc);
            }
            v128_t total = wasm_f32x4_splat(0);
            for (u32 j = 0; j < n; j++) {
                v128_t w = exp4(wasm_f32x4_sub(wasm_v128_load(scores + 4 * j), peak));
                wasm_v128_store(scores + 4 * j, w);
                total = wasm_f32x4_add(total, w);
            }
            for (u32 j = 0; j < n; j++) wasm_v128_store(scores + 4 * j, wasm_f32x4_div(wasm_v128_load(scores + 4 * j), total));
            for (u32 hh = 0; hh < heads; hh++) {
                float *out = gout + ((u64)kh * group + c0 + hh) * dim;
                for (u32 d0 = 0; d0 < dim; d0 += 32) {
                    const float *val = vring[l] + (u64)kh * dim + d0;
                    if (dim - d0 >= 32) {
                        v128_t acc[8];
                        for (int i = 0; i < 8; i++) acc[i] = wasm_f32x4_splat(0);
                        for (u32 j = 0; j < n; j++) {
                            v128_t w = wasm_v128_load32_splat(scores + 4 * j + hh);
                            for (int i = 0; i < 8; i++) acc[i] = wasm_f32x4_add(acc[i], wasm_f32x4_mul(w, wasm_v128_load(val + (u64)j * kvw + 4 * i)));
                        }
                        for (int i = 0; i < 8; i++) wasm_v128_store(out + d0 + 4 * i, acc[i]);
                    } else {
                        for (u32 i = d0; i < dim; i++) out[i] = 0;
                        for (u32 j = 0; j < n; j++) {
                            v128_t w = wasm_v128_load32_splat(scores + 4 * j + hh);
                            for (u32 i = 0; i < dim - d0; i += 4)
                                wasm_v128_store(out + d0 + i, wasm_f32x4_add(wasm_v128_load(out + d0 + i), wasm_f32x4_mul(w, wasm_v128_load(val + (u64)j * kvw + i))));
                        }
                    }
                }
            }
        }
}

static void s_layer(u32 l, u32 nb) {
    u32 d = cfg[C_D], H = cfg[C_SH], KV = cfg[C_SKV], dim = cfg[C_SD], W = cfg[C_WIN], body = cfg[C_BODY], kvw = KV * dim;
    const u32 *t = tab + l * TS;
    for (u32 b = 0; b < nb; b++) rms(x + (u64)b * d, (const float *)t[T_NORM1], u + (u64)b * d, d);
    prepare(u, d, d, body, nb);
    TICK(P_NORMQ);
    matvec(body, t[T_IN], (H + 2 * KV) * dim, d, big, bs, 0, nb);
    TICK(P_S_IN);
    for (u32 b = 0; b < nb; b++) {
        float *q = big + (u64)b * bs, *k = q + H * dim, *v = k + KV * dim;
        head_norm(q, (const float *)t[T_NORM_A], H, dim);
        head_norm(k, (const float *)t[T_NORM_B], KV, dim);
        rope(q, H, dim, rope_c + (u64)b * HEAD_PAD, rope_s + (u64)b * HEAD_PAD);
        rope(k, KV, dim, rope_c + (u64)b * HEAD_PAD, rope_s + (u64)b * HEAD_PAD);
        TICK(P_S_PREP);
        u32 pos = pos0 + b, S = cfg[C_SINK_TOKENS], slot, n;
        if (!S) { slot = pos % W; n = pos + 1 < W ? pos + 1 : W; }
        else if (pos < S) { slot = pos; n = pos + 1; }
        else { slot = S + (pos - S) % W; n = pos + 1 < S + W ? pos + 1 : S + W; }
        __builtin_memcpy(kring[l] + (u64)slot * kvw, k, 4 * kvw);
        __builtin_memcpy(vring[l] + (u64)slot * kvw, v, 4 * kvw);
        attend(l, q, gout + (u64)b * gs, n, H / KV, KV, dim);
        TICK(P_S_ATT);
    }
    prepare(gout, gs, H * dim, body, nb);
    TICK(P_NORMQ);
    matvec(body, t[T_OUT], d, H * dim, x, d, 1, nb);
    TICK(P_S_OUT);
}

/* ---- Echo ---- */
static u32 hash_code(const u16 *ring, u32 t, u32 n, u32 bits) {
    u64 code = 0, base = 1, ringsize = cfg[C_CAP] + 4;
    for (u32 i = 0; i < n; i++, base *= cfg[C_VOCAB]) code += ring[(t - i) % ringsize] * base;
    return (u32)((code * 0x9E3779B97F4A7C15ull) >> (64 - bits));
}

/* Finds, for each order, the most recent earlier positions holding the same n-gram, then indexes position t. */
static void echo_index(u32 t, u32 token, u32 b) {
    u32 cap = cfg[C_CAP], ringsize = cap + 4, nord = cfg[C_NORD], matches = cfg[C_MATCH];
    tokens[t % ringsize] = (u16)token;
    if (token == 1) run->doc = t;
    u32 nfound = 0;
    for (u32 oi = 0; oi < nord; oi++) {
        u32 n = cfg[C_ORD + oi];
        if (t + 1 < n + run->doc) continue;
        u32 h = hash_code(tokens, t, n, bucket_bits), s = bucket[oi][h], r = 0;
        while (s && r < matches) {
            s--;
            if (s < run->doc || t - s >= cap) break;
            u32 same = 1;
            for (u32 i = 0; i < n && same; i++) same = tokens[(s - i) % ringsize] == tokens[(t - i) % ringsize];
            if (same) {
                found_slot[b][nfound] = oi * matches + r++;
                found_at[b][nfound++] = s;
            }
            s = prev[oi][s % cap];
        }
        prev[oi][t % cap] = bucket[oi][h];
        bucket[oi][h] = t + 1;
    }
    found_n[b] = nfound;
}

static u32 log_bucket(u32 delta, u32 buckets) {
    u32 b = 31 - __builtin_clz(delta);
    return b < buckets - 1 ? b : buckets - 1;
}

static float dot_f32(const float *a, const float *b, u32 n);
static void e_layer(u32 l, u32 index, u32 nb) {
    u32 d = cfg[C_D], H = cfg[C_EH], dim = cfg[C_ED], inner = H * dim, body = cfg[C_BODY], cap = cfg[C_CAP];
    u32 slots = cfg[C_NORD] * cfg[C_MATCH], buckets = cfg[C_BUCKETS];
    const u32 *tt = tab + l * TS;
    for (u32 b = 0; b < nb; b++) rms(x + (u64)b * d, (const float *)tt[T_ENORM], u + (u64)b * d, d);
    prepare(u, d, d, body, nb);
    TICK(P_NORMQ);
    matvec(body, tt[T_EIN], 3 * inner, d, big, bs, 0, nb);
    TICK(P_E_IN);
    const float *slot_bias = (const float *)tt[T_ESLOT], *dist_bias = (const float *)tt[T_EDIST], *null_bias = (const float *)tt[T_ENULL];
    float scale = 1.0f / __builtin_sqrtf((float)dim);
    for (u32 b = 0; b < nb; b++) {
        u32 t = pos0 + b, nfound = found_n[b];
        const u32 *fslot = found_slot[b], *fat = found_at[b];
        float *qe = big + (u64)b * bs, *ke = qe + inner, *ve = ke + inner, *go = gout + (u64)b * gs;
        head_norm(qe, (const float *)tt[T_EQN], H, dim);
        head_norm(ke, (const float *)tt[T_EKN], H, dim);
        u32 factor = cfg[C_HELM] ? 2 : 1;
        u16 *mine = kv + (u64)(t % cap) * kv_stride + (u64)index * 2 * inner * factor;
        if (cfg[C_HELM]) {
            float *full = (float *)mine;
            for (u32 i = 0; i < inner; i++) { full[i] = ke[i]; full[inner + i] = ve[i]; }
        } else for (u32 i = 0; i < inner; i++) {
            mine[i] = to_half(ke[i]);
            mine[inner + i] = to_half(ve[i]);
        }
        float weights[MAX_SLOTS + 1], mean[MAX_SLOTS + 1] = {0};
        for (u32 h = 0; h < H; h++) {
            weights[0] = null_bias[h];
            float peak = weights[0];
            for (u32 c = 0; c < nfound; c++) {
                u32 s = fat[c];
                const u16 *key = kv + (u64)(s % cap) * kv_stride + ((u64)index * 2 * inner + h * dim) * factor;
                float dot = cfg[C_HELM] ? dot_f32(qe + h * dim, (const float *)key, dim) : dot_half(qe + h * dim, key, dim);
                weights[c + 1] = dot * scale + slot_bias[h * slots + fslot[c]] + dist_bias[h * buckets + log_bucket(t - s, buckets)];
                peak = weights[c + 1] > peak ? weights[c + 1] : peak;
            }
            float total = 0;
            for (u32 c = 0; c <= nfound; c++) {
                weights[c] = expf1(weights[c] - peak);
                total += weights[c];
            }
            float *out = go + h * dim;
            for (u32 i = 0; i < dim; i++) out[i] = 0;
            for (u32 c = 0; c <= nfound; c++) {
                weights[c] /= total;
                mean[c] += weights[c] / (float)H;
            }
            for (u32 c = 0; c < nfound; c++) {
                const u16 *value = kv + (u64)((fat[c] + 1) % cap) * kv_stride + ((u64)index * 2 * inner + inner + h * dim) * factor;
                if (cfg[C_HELM]) {
                    const float *v = (const float *)value;
                    for (u32 i = 0; i < dim; i++) out[i] += weights[c + 1] * v[i];
                } else axpy_half(out, weights[c + 1], value, dim);
            }
        }
        info.n = nfound;
        info.null_weight = mean[0];
        for (u32 c = 0; c < nfound; c++) {
            info.slot[c] = fslot[c];
            info.position[c] = fat[c] + 1;
            info.weight[c] = mean[c + 1];
        }
        TICK(P_E_ATT);
    }
    prepare(gout, gs, inner, body, nb);
    TICK(P_NORMQ);
    matvec(body, tt[T_EOUT], d, inner, x, d, 1, nb);
    TICK(P_E_OUT);
}

/* Vault storage is chunk-major; the current partial chunk is in the metadata. */
static u32 vault_cap_for_pos(u32 pos) {
    if (!n_vault) return 0;
    u32 chunks = cfg[C_VAULT_CHUNK] ? pos / cfg[C_VAULT_CHUNK] : 0, cap = 16;
    if (chunks > MAX_VAULT_CHUNKS) chunks = MAX_VAULT_CHUNKS;
    while (cap < chunks) cap *= 2;
    return cap;
}
EXPORT("vault_ptr") u32 vault_ptr(void) { return vault_start; }
EXPORT("vault_bytes_at") u32 vault_bytes_at(u32 pos) { return n_vault ? vault_meta_bytes + vault_cap_for_pos(pos)*vault_chunk_bytes : 0; }
EXPORT("vault_bytes") u32 vault_bytes(void) { return n_vault ? vault_meta_bytes + vault_cap*vault_chunk_bytes : 0; }
EXPORT("vault_prepare") void vault_prepare(u32 pos) {
    vault_cap = vault_cap_for_pos(pos);
    kv_start = vault_start + (n_vault ? vault_meta_bytes + vault_cap*vault_chunk_bytes : 0);
    kv = (u16 *)kv_start;
}
static void vault_ensure_cap(u32 pos) {
    u32 cap = vault_cap_for_pos(pos);
    if (cap <= vault_cap) return;
    u32 dest = vault_start + vault_meta_bytes + cap*vault_chunk_bytes;
    u32 live = run->pos < cfg[C_CAP] ? run->pos : cfg[C_CAP];
    __builtin_memmove((void *)dest, kv, (u64)live*2*kv_stride);
    kv_start = dest; kv = (u16 *)dest; vault_cap = cap;
}
static float *vault_chunk(u32 chunk, u32 index) {
    return (float *)(vault_start + vault_meta_bytes + (u64)chunk*vault_chunk_bytes + (u64)index*(vault_chunk_bytes/n_vault));
}
static void vault_info_clear(void) {
    __builtin_memset(&vinfo, 0, sizeof vinfo);
    vinfo.layers=n_vault; vinfo.chunk=cfg[C_VAULT_CHUNK]; vinfo.topk=cfg[C_VAULT_TOPK]; vinfo.max_chunks=MAX_VAULT_CHUNKS;
}
EXPORT("vault_info") VaultInfo *vault_info(void) { return &vinfo; }
static float dot_f32(const float *a, const float *b, u32 n) {
    float x=0; for (u32 i=0;i<n;i++) x+=a[i]*b[i]; return x;
}
static void vault_layer(u32 l, u32 idx, u32 nb) {
    u32 d=cfg[C_D], H=cfg[C_VAULT_HEADS], KV=cfg[C_VAULT_KV_HEADS], D=cfg[C_VAULT_DIM], C=cfg[C_VAULT_CHUNK];
    u32 inner=H*D, vk=KV*D, group=H/KV, body=cfg[C_BODY], *t=tab+l*TS;
    u32 *counts=(u32 *)vault_start, *lengths=counts+MAX_LAYERS;
    float *cur=(float *)(lengths+MAX_LAYERS)+(u64)idx*(2*C*vk+C), *ck=cur, *cv=ck+C*vk, *cs=cv+C*vk;
    for (u32 b=0;b<nb;b++) rms(x+(u64)b*d,(const float *)t[T_VNORM],u+(u64)b*d,d);
    prepare(u,d,d,body,nb); matvec(body,t[T_VQ],inner,d,big,bs,0,nb);
    matvec(body,t[T_VKV],2*vk,d,big+inner,bs,0,nb);
    float scale=1.0f/__builtin_sqrtf((float)D);
    for (u32 b=0;b<nb;b++) {
        float *q=big+(u64)b*bs, *k=q+inner, *v=k+vk, *go=gout+(u64)b*gs, sal;
        head_norm(q,(const float *)t[T_VQN],H,D); head_norm(k,(const float *)t[T_VKN],KV,D);
        rows_f32((const float *)t[T_VSAL],1,d,u+(u64)b*d,&sal,0);
        u32 N=counts[idx], M=cfg[C_VAULT_TOPK]<N?cfg[C_VAULT_TOPK]:N;
        __builtin_memset(go,0,4*inner); vinfo.last_n=M; vinfo.null_weight=0; vinfo.gist_weight=0; vinfo.fine_weight=0;
        if (!N) vinfo.null_weight=1;
        else {
            for (u32 c=0;c<N;c++) {
                float sum=0; const float *kg=v_k_gists+((u64)idx*MAX_VAULT_CHUNKS+c)*vk;
                for (u32 h=0;h<H;h++) { float z=dot_f32(q+h*D,kg+(h/group)*D,D)*scale; v_gist_logits[(u64)h*MAX_VAULT_CHUNKS+c]=z; sum+=z; }
                v_coarse[c]=sum/(float)H;
            }
            for (u32 j=0;j<M;j++) {
                u32 best=0; float high=-1e30f;
                for (u32 c=0;c<N;c++) if (v_coarse[c]>high) { high=v_coarse[c]; best=c; }
                v_top_idx[j]=best; v_top_score[j]=high; v_coarse[best]=-1e30f;
                vinfo.top_chunks[j]=best; vinfo.top_scores[j]=high;
            }
            for (u32 h=0;h<H;h++) {
                u32 kh=h/group, total_n=1+N+M*C; float *out=go+h*D;
                v_scores[0]=((const float *)t[T_VNULL])[h];
                for (u32 c=0;c<N;c++) v_scores[1+c]=v_gist_logits[(u64)h*MAX_VAULT_CHUNKS+c]+((const float *)t[T_VGIST])[h];
                for (u32 j=0;j<M;j++) { const float *ch=vault_chunk(v_top_idx[j],idx); const float *keys=ch+2*vk;
                    for (u32 z=0;z<C;z++) v_scores[1+N+j*C+z]=dot_f32(q+h*D,keys+(u64)z*vk+kh*D,D)*scale;
                }
                float peak=v_scores[0], sum=0;
                for (u32 z=1;z<total_n;z++) if (v_scores[z]>peak) peak=v_scores[z];
                for (u32 z=0;z<total_n;z++) sum+=(v_scores[z]=expf1(v_scores[z]-peak));
                for (u32 z=0;z<total_n;z++) v_scores[z]/=sum;
                vinfo.null_weight+=v_scores[0]/H;
                for (u32 c=0;c<N;c++) { const float *vg=vault_chunk(c,idx)+vk+kh*D; float w=v_scores[1+c]; vinfo.gist_weight+=w/H; for (u32 z=0;z<D;z++) out[z]+=w*vg[z]; }
                for (u32 j=0;j<M;j++) { const float *vals=vault_chunk(v_top_idx[j],idx)+2*vk+C*vk;
                    for (u32 z=0;z<C;z++) { float w=v_scores[1+N+j*C+z]; vinfo.fine_weight+=w/H; for (u32 a=0;a<D;a++) out[a]+=w*vals[(u64)z*vk+kh*D+a]; }
                }
            }
        }
        u32 len=lengths[idx];
        if (len<C) { __builtin_memcpy(ck+(u64)len*vk,k,4*vk); __builtin_memcpy(cv+(u64)len*vk,v,4*vk); cs[len++]=sal; }
        if (len==C && N<MAX_VAULT_CHUNKS) {
            float peak=cs[0], sum=0; for (u32 z=1;z<C;z++) if (cs[z]>peak) peak=cs[z];
            for (u32 z=0;z<C;z++) sum+=(v_sal_w[z]=expf1(cs[z]-peak));
            for (u32 z=0;z<C;z++) v_sal_w[z]/=sum;
            float *ch=vault_chunk(N,idx), *vg=ch+vk;
            __builtin_memset(v_kg_tmp,0,4*vk); __builtin_memset(vg,0,4*vk);
            for (u32 z=0;z<C;z++) for (u32 a=0;a<vk;a++) { v_kg_tmp[a]+=v_sal_w[z]*ck[(u64)z*vk+a]; vg[a]+=v_sal_w[z]*cv[(u64)z*vk+a]; }
            head_norm(v_kg_tmp,(const float *)t[T_VKN],KV,D);
            __builtin_memcpy(ch,v_kg_tmp,4*vk); __builtin_memcpy(ch+2*vk,ck,4*C*vk); __builtin_memcpy(ch+2*vk+C*vk,cv,4*C*vk);
            __builtin_memcpy(v_k_gists+((u64)idx*MAX_VAULT_CHUNKS+N)*vk,ch,4*vk); counts[idx]=++N; len=0;
        }
        lengths[idx]=len; vinfo.num_chunks=N; vinfo.cur_len=len;
    }
    prepare(gout,gs,inner,body,nb); matvec(body,t[T_VOUT],d,inner,x,d,1,nb);
}
EXPORT("lora_weights_ptr") float *lora_weights_ptr(void) { return lora_w; }
EXPORT("lora_roles_ptr") u8 *lora_roles_ptr(void) { return lora_roles; }
EXPORT("lora_set_weights") u32 lora_set_weights(u32 k) {
    if (k > cfg[C_LORA_ADAPTERS] || k > MAX_LORA_ADAPTERS) return 0;
    for (u32 i = k; i < MAX_LORA_ADAPTERS; i++) lora_w[i] = 0;
    return 1;
}
EXPORT("lora_info") LoraInfo *lora_info(void) {
    linfo.adapters=cfg[C_LORA_ADAPTERS]; linfo.rank=cfg[C_LORA_RANK]; linfo.alpha=cfg[C_LORA_ALPHA_X100]*0.01f;
    __builtin_memcpy(linfo.weights,lora_w,sizeof lora_w); return &linfo;
}
static float route_pick(const float *p,u32 head,u32 index) {
    if (!p || head>=MAX_PLAN_HEADS || index>=plan_sizes[head]) return 0;
    u32 off=0; for (u32 i=0;i<head;i++) off+=plan_sizes[i]; return p[off+index];
}
EXPORT("lora_route_from_plan") float *lora_route_from_plan(void) {
    u32 K=cfg[C_LORA_ADAPTERS]; if (!K || K>MAX_LORA_ADAPTERS) return lora_w;
    const float *p=plan ? (plan->active ? plan->reg : (plan->valid ? plan->probabilities : 0)) : 0;
    float scores[4]={0};
    const u32 gi[]={0,1,2,7,8,9,11}; for (u32 i=0;i<7;i++) scores[0]+=route_pick(p,0,gi[i]);
    for (u32 i=3;i<=6;i++) scores[1]+=0.5f*route_pick(p,0,i);
    scores[1]+=0.3f*(route_pick(p,1,1)+route_pick(p,1,8))+0.2f*(route_pick(p,2,2)+route_pick(p,2,4));
    scores[2]=0.5f*(route_pick(p,0,10)+route_pick(p,1,2));
    scores[3]=sense_valid ? 0.85f*sense_out[cfg[C_SENSE_WIDTH]+1]+0.15f*route_pick(p,1,5) : route_pick(p,1,5);
    u32 gen=0; for (u32 i=0;i<K;i++) if (lora_roles[i]==0) { gen=i; break; }
    __builtin_memset(lora_w,0,sizeof lora_w); if (K==1) { lora_w[0]=1; return lora_w; }
    u32 best=gen==0?1:0; float bestv=0;
    for (u32 i=0;i<K;i++) if (i!=gen) { float v=lora_roles[i]<4?scores[lora_roles[i]]:0; if (v>bestv) { bestv=v; best=i; } }
    float g=lora_roles[gen]<4?scores[lora_roles[gen]]:0; if (g<0) g=0;
    float wg=0.2f+0.8f*((g+bestv)>1e-8f?g/(g+bestv):1.0f); lora_w[gen]=wg; lora_w[best]=1-wg;
    return lora_w;
}
static float logf1(float x) {
    if (x<=0) return -1e30f;
    u32 bits; __builtin_memcpy(&bits,&x,4);
    if ((bits & 0x7f800000u)==0) { x*=8388608.0f; __builtin_memcpy(&bits,&x,4); int e=(int)((bits>>23)&255)-127-23; bits=(bits&0x7fffffu)|0x3f800000u; __builtin_memcpy(&x,&bits,4); return e*0.6931471805599453f+log1p_unit(x-1); }
    int e=(int)((bits>>23)&255)-127; bits=(bits&0x7fffffu)|0x3f800000u; __builtin_memcpy(&x,&bits,4);
    return e*0.6931471805599453f+log1p_unit(x-1);
}
EXPORT("ctrl_reset") void ctrl_reset(void) { ctrl_mu=2*ctrl_tau; __builtin_memset(ctrl_stats,0,sizeof ctrl_stats); ctrl_stats[2]=ctrl_mu; }
EXPORT("ctrl_configure") void ctrl_configure(float tau,float minp,float mult,float base,float temp,float topp,u32 seed) {
    ctrl_mu=2*tau; ctrl_tau=tau; ctrl_min_p=minp; ctrl_dry_mult=mult; ctrl_dry_base=base; ctrl_temp=temp; ctrl_top_p=topp; ctrl_seed=seed?seed:1;
}
EXPORT("ctrl_recent_ptr") u32 *ctrl_recent_ptr(void) { return ctrl_recent; }
EXPORT("ctrl_stats_ptr") float *ctrl_stats_ptr(void) { return ctrl_stats; }
static float ctrl_softmax(u32 V, float temperature, float *maxp) {
    float peak=-1e30f, sum=0, H=0; for (u32 i=0;i<V;i++) if (ctrl_work[i]>peak) peak=ctrl_work[i];
    for (u32 i=0;i<V;i++) sum+=(ctrl_cand_p[i]=expf1((ctrl_work[i]-peak)/temperature));
    *maxp=0; for (u32 i=0;i<V;i++) { float p=ctrl_cand_p[i]/sum; ctrl_cand_p[i]=p; if (p>*maxp) *maxp=p; if (p>0) H-=p*logf1(p); } return H;
}
/* Max heap of candidate indices, ordered by descending probability and then token ID. */
static int ctrl_greater(u32 a,u32 b) { return ctrl_cand_p[a]>ctrl_cand_p[b] || (ctrl_cand_p[a]==ctrl_cand_p[b] && a<b); }
static void ctrl_sift(u32 n,u32 i) { for (;;) { u32 a=2*i+1; if (a>=n) break; u32 b=a+1; if (b<n && ctrl_greater(ctrl_cand_id[b],ctrl_cand_id[a])) a=b; if (!ctrl_greater(ctrl_cand_id[a],ctrl_cand_id[i])) break; u32 t=ctrl_cand_id[i];ctrl_cand_id[i]=ctrl_cand_id[a];ctrl_cand_id[a]=t;i=a; } }
EXPORT("ctrl_sample") u32 ctrl_sample(u32 recent_n) {
    u32 V=cfg[C_VOCAB]; if (!V) return 0; if (recent_n>MAX_CTRL_RECENT) recent_n=MAX_CTRL_RECENT;
    __builtin_memcpy(ctrl_work,logits,4*V); __builtin_memset(ctrl_match,0,2*V);
    for (u32 i=0;i<V && i<16;i++) if (i!=END) ctrl_work[i]=-1e30f;
    u32 hits=0, deg=0;
    for (u32 end=2;end<recent_n;end++) { u32 id=ctrl_recent[end]; if (id>=V || id==END) continue; u32 len=0;
        while (len<32 && len<end && len<recent_n && ctrl_recent[end-1-len]==ctrl_recent[recent_n-1-len]) len++;
        if (len>=2 && len>ctrl_match[id]) ctrl_match[id]=(u16)len;
    }
    for (u32 i=0;i<V;i++) if (ctrl_match[i]>=2) { float p=ctrl_dry_mult; for (u32 j=2;j<ctrl_match[i];j++) p*=ctrl_dry_base; ctrl_work[i]-=p; hits++; }
    for (u32 p=2;p<=8;p++) if (recent_n>=2*p) { u32 same=1; for (u32 j=0;j<p;j++) if (ctrl_recent[recent_n-p+j]!=ctrl_recent[recent_n-2*p+j]) same=0;
        if (same) { u32 id=ctrl_recent[recent_n-p]; deg=1; if (id<V && id!=END) ctrl_work[id]-=100; }
    }
    if (recent_n>=3 && ctrl_recent[recent_n-1]==ctrl_recent[recent_n-2] && ctrl_recent[recent_n-2]==ctrl_recent[recent_n-3]) { u32 id=ctrl_recent[recent_n-1]; deg=1; if (id<V && id!=END) ctrl_work[id]-=100; }
    u32 best=END; for (u32 i=16;i<V;i++) if (ctrl_work[i]>ctrl_work[best]) best=i;
    float maxp=1, H=0, surprise=0; u32 chosen=best;
    if (ctrl_temp>1e-4f) {
        H=ctrl_softmax(V,ctrl_temp,&maxp);
        if (H<0.7f) { float factor=1+2*(0.7f-H); for (u32 i=0;i<V;i++) ctrl_work[i]*=factor; H=ctrl_softmax(V,ctrl_temp,&maxp); }
        u32 n=0; for (u32 i=0;i<V;i++) if (ctrl_cand_p[i]>=ctrl_min_p*maxp && (i>=16 || i==END)) ctrl_cand_id[n++]=i;
        if (!n) ctrl_cand_id[n++]=best;
        for (u32 i=n/2;i>0;i--) ctrl_sift(n,i-1);
        float cumulative=0, mass=0; u32 count=0;
        while (n) { u32 id=ctrl_cand_id[0]; ctrl_cand_id[0]=ctrl_cand_id[--n]; ctrl_sift(n,0); float p=ctrl_cand_p[id];
            if (count && (cumulative>=ctrl_top_p || -logf1(p>1e-30f?p:1e-30f)>ctrl_mu)) break;
            ctrl_work[count++]=(float)id; cumulative+=p; mass+=p;
        }
        ctrl_seed ^= ctrl_seed<<13; ctrl_seed ^= ctrl_seed>>17; ctrl_seed ^= ctrl_seed<<5;
        float draw=((float)(ctrl_seed>>8)/16777216.0f)*mass; chosen=(u32)ctrl_work[count-1];
        for (u32 i=0;i<count;i++) { u32 id=(u32)ctrl_work[i]; draw-=ctrl_cand_p[id]; if (draw<=0) { chosen=id; break; } }
        float pc=ctrl_cand_p[chosen];
        surprise=-logf1(pc>1e-30f?pc:1e-30f); ctrl_mu-=0.1f*(surprise-ctrl_tau); if (ctrl_mu<0.1f) ctrl_mu=0.1f; if (ctrl_mu>20) ctrl_mu=20;
    }
    ctrl_stats[0]=H;ctrl_stats[1]=surprise;ctrl_stats[2]=ctrl_mu;ctrl_stats[3]=maxp;ctrl_stats[4]=(float)hits;ctrl_stats[5]=(float)deg; return chosen;
}

static void ffn(u32 l, u32 nb) {
    u32 d = cfg[C_D], f = cfg[C_FFN], body = cfg[C_BODY];
    const u32 *t = tab + l * TS;
    for (u32 b = 0; b < nb; b++) rms(x + (u64)b * d, (const float *)t[T_NORM2], u + (u64)b * d, d);
    prepare(u, d, d, body, nb);
    TICK(P_NORMQ);
    matvec(body, t[T_UP], 2 * f, d, big, bs, 0, nb);
    TICK(P_F_UP);
    u32 K = cfg[C_LORA_ADAPTERS], R = cfg[C_LORA_RANK];
    float scale = R ? (float)cfg[C_LORA_ALPHA_X100] * 0.01f / (float)R : 0;
    for (u32 b = 0; b < nb; b++) for (u32 k = 0; k < K; k++) if (__builtin_fabsf(lora_w[k]) > 1e-4f) {
        rows_f32((const float *)t[T_LORA_UA] + (u64)k*R*d, R, d, u+(u64)b*d, lora_h, 0);
        for (u32 j=0;j<R;j++) lora_h[j] *= lora_w[k]*scale;
        rows_f32((const float *)t[T_LORA_UB] + (u64)k*2*f*R, 2*f, R, lora_h, big+(u64)b*bs, 1);
    }
    for (u32 b = 0; b < nb; b++) {
        float *row = big + (u64)b * bs;
        silu(row, f);
        for (u32 i = 0; i < f; i += 4) wasm_v128_store(row + i, wasm_f32x4_mul(wasm_v128_load(row + i), wasm_v128_load(row + f + i)));
        if (cfg[C_HELM] && l >= cfg[C_PLAN_FROM] && circuits[P_GATE + l]) {
            rows_f32((const float *)circuits[P_GATE + l], f, plan_classes, plan_changes[b], helm_gate, 0);
            for (u32 i = 0; i < f; i++) {
                float v = helm_gate[i], e = expf1(-2.0f * __builtin_fabsf(v));
                float t = (1.0f - e) / (1.0f + e);
                row[i] *= 1.0f + (v < 0 ? -t : t);
            }
        }
    }
    TICK(P_F_ACT);
    prepare(big, bs, f, body, nb);
    TICK(P_NORMQ);
    matvec(body, t[T_DOWN], d, f, x, d, 1, nb);
    for (u32 b = 0; b < nb; b++) for (u32 k = 0; k < K; k++) if (__builtin_fabsf(lora_w[k]) > 1e-4f) {
        rows_f32((const float *)t[T_LORA_DA] + (u64)k*R*f, R, f, big+(u64)b*bs, lora_h, 0);
        for (u32 j=0;j<R;j++) lora_h[j] *= lora_w[k]*scale;
        rows_f32((const float *)t[T_LORA_DB] + (u64)k*d*R, d, R, lora_h, x+(u64)b*d, 1);
    }
    TICK(P_F_DOWN);
}

#ifdef PROFILE
/* Kernel microbenchmark: `reps` repeated products of a rows x K matrix at `w` with the vector the caller wrote through bench_vector. */
EXPORT("bench_vector") float *bench_vector(void) { return u; }
EXPORT("bench_matvec") float bench_matvec(u32 fmt, u32 w, u32 rows, u32 K, u32 reps) {
    prepare(u, K, K, fmt, 1);
    for (u32 r = 0; r < reps; r++) matvec(fmt, w, rows, K, big, rows, 0, 1);
    return big[0];
}
#endif

/* Runs the tokens in blk[0..nb) through every layer, one layer at a time for the whole block: the matrix products see all
 * nb vectors at once, while the recurrences (G state, S window, Echo index) advance token by token in order, so the result
 * equals nb single steps. Returns the logits of the last token when `want` is set. */
static float *forward(u32 nb, u32 want) {
    u32 L = cfg[C_LAYERS], d = cfg[C_D], pos = run->pos, echoes = 0, vaults = 0;
    vault_ensure_cap(pos + nb);
    pos0 = pos;
    for (u32 b = 0; b < nb; b++) {
        if (cfg[C_NORD]) echo_index(pos + b, blk[b], b);
        for (u32 j = 0; j < cfg[C_SD] / 2; j++) sincos64((f64)(pos + b) * inv_freq[j], rope_s + (u64)b * HEAD_PAD + j, rope_c + (u64)b * HEAD_PAD + j);
        embed_row(blk[b], x + (u64)b * d);
    }
    TICK(P_EMBED);
    u32 from = cfg[C_PLAN_FROM], active = plan ? plan->active : 0;
    for (u32 l = 0; l < L; l++) {
        if (from && l >= from) plan_apply(l, nb, active);
        if (kinds[l] & KIND_S) s_layer(l, nb);
        else g_layer(l, nb);
        if ((kinds[l] & KIND_VAULT) && n_vault) vault_layer(l, vaults++, nb);
        if (kinds[l] & KIND_ECHO) e_layer(l, echoes++, nb);
        ffn(l, nb);
        if (l + 1 == from) plan_read(nb);
    }
    run->pos = pos + nb;
    if (!want) return 0;
    rms(x + (u64)(nb - 1) * d, (const float *)tab[L * TS + 1], u, d);
    prepare(u, d, d, cfg[C_EMBED], 1);
    TICK(P_FINAL);
    matvec(cfg[C_EMBED], tab[L * TS], cfg[C_VOCAB], d, logits, cfg[C_VOCAB], 0, 1);
    TICK(P_LOGITS);
    return logits;
}

EXPORT("step") float *step(u32 token, u32 want) {
    blk[0] = token;
    return forward(1, want);
}
/* Processes the n <= BLOCK tokens the host wrote through block_ptr. */
EXPORT("prefill") float *prefill(u32 n, u32 want) { return n >= 1 && n <= PB ? forward(n, want) : 0; }
EXPORT("block_ptr") u32 *block_ptr(void) { return blk; }
EXPORT("block_max") u32 block_max(void) { return PB; }
EXPORT("logits_ptr") float *logits_ptr(void) { return logits; }
/* First G layer's first state matrix, for the architecture explainer. */
EXPORT("gstate_ptr") float *gstate_ptr(u32 l) { return gstate[l]; }

/* ---- state ---- */
static void clear_index(void) {
    __builtin_memset(bucket_all, 0, 4u * cfg[C_NORD] * (1u << bucket_bits));
}

EXPORT("reset") void reset(void) {
    __builtin_memset(run, 0, persist_end - persist_start);
    clear_index();
    __builtin_memset(&info, 0, sizeof info);
    vault_prepare(0);
    if (n_vault) __builtin_memset((void *)vault_start, 0, vault_meta_bytes);
    vault_info_clear();
    __builtin_memset(lora_w, 0, sizeof lora_w);
    sense_valid = 0;
    ctrl_reset();
}

/* Reinserts every live position after a snapshot restore. */
EXPORT("rebuild") void rebuild(void) {
    if (plan && plan->active) {
        u32 from = cfg[C_PLAN_FROM], d = cfg[C_D];
        for (u32 l = from; l < cfg[C_LAYERS]; l++)
            rows_f32((const float *)circuits[P_STEER + l], d, plan_classes, plan->reg, plan_steer + (u64)(l - from) * d, 0);
    }
    if (n_vault) {
        u32 *counts = (u32 *)vault_start, vk = cfg[C_VAULT_KV_HEADS] * cfg[C_VAULT_DIM];
        for (u32 i=0;i<n_vault;i++) for (u32 c=0;c<counts[i] && c<MAX_VAULT_CHUNKS;c++)
            __builtin_memcpy(v_k_gists + ((u64)i*MAX_VAULT_CHUNKS+c)*vk, vault_chunk(c,i), 4*vk);
        vault_info_clear();
    }
    clear_index();
    __builtin_memset(&info, 0, sizeof info); /* matches of the session that was in the engine before do not describe the restored one */
    u32 cap = cfg[C_CAP], pos = run->pos, start = pos > cap ? pos - cap + 1 : 0;
    start = start > run->doc ? start : run->doc;
    for (u32 t = start; t < pos; t++)
        for (u32 oi = 0; oi < cfg[C_NORD]; oi++) {
            u32 n = cfg[C_ORD + oi];
            if (t + 1 < n + run->doc) continue;
            u32 h = hash_code(tokens, t, n, bucket_bits);
            prev[oi][t % cap] = bucket[oi][h];
            bucket[oi][h] = t + 1;
        }
}

/* Lays out state after `base` and returns the first byte past the fixed state; the caller grows memory, then calls reset. */
EXPORT("setup") u32 setup(u32 base) {
    u32 d = cfg[C_D], L = cfg[C_LAYERS], cap = cfg[C_CAP], f = cfg[C_FFN];
    u32 inner_g = cfg[C_GH] * cfg[C_GD], inner_s = cfg[C_SH] * cfg[C_SD], kvw = cfg[C_SKV] * cfg[C_SD], inner_e = cfg[C_EH] * cfg[C_ED];
    n_vault = 0;
    if (cfg[C_VAULT_HEADS]) for (u32 l=0;l<L;l++) if (kinds[l] & KIND_VAULT) n_vault++;
    u32 vi = n_vault ? cfg[C_VAULT_HEADS]*cfg[C_VAULT_DIM] : 0;
    u32 vk = n_vault ? cfg[C_VAULT_KV_HEADS]*cfg[C_VAULT_DIM] : 0;
    u32 C = n_vault ? cfg[C_VAULT_CHUNK] : 0;
    top = base;
    run = take(sizeof(Run));
    persist_start = (u32)run;
    u32 from = cfg[C_PLAN_FROM], width = cfg[C_SENSE_WIDTH];
    plan = from ? take(sizeof(PlanState)) : 0;
    plan_sum = from ? take(sizeof(*plan_sum) * d) : 0;
    pick = from && cfg[C_PLAN_PICK] ? take(sizeof(PickState)) : 0;
    plan_classes = 0;
    u32 plan_heads = 0;
    for (; plan_heads < MAX_PLAN_HEADS && plan_sizes[plan_heads]; plan_heads++) {
        if (plan_sizes[plan_heads] > MAX_PLAN_CLASSES - plan_classes) return 0;
        plan_classes += plan_sizes[plan_heads];
    }
    if (cfg[C_HELM] && (plan_heads != HELM_TURN_HEADS + 1 || HELM_MODE_HEAD >= plan_heads ||
        plan_sizes[HELM_MODE_HEAD] > plan_classes || plan_classes > MAX_PLAN_CLASSES)) return 0;
    for (u32 l = 0; l < L; l++) {
        if (kinds[l] & KIND_S) {
            kring[l] = take(4 * (cfg[C_WIN] + cfg[C_SINK_TOKENS]) * kvw);
            vring[l] = take(4 * (cfg[C_WIN] + cfg[C_SINK_TOKENS]) * kvw);
        } else {
            gstate[l] = take(4 * cfg[C_GH] * cfg[C_GD] * cfg[C_GD]);
            gconv[l] = take(4 * 9 * inner_g);
        }
    }
    persist_end = top;
    if (from) {
        plan_input = take(8 * d);
        plan_hidden = take(4 * cfg[C_PLAN_WIDTH]);
        plan_steer = take(4 * d * (L - from));
        if (cfg[C_HELM]) helm_gate = take(4 * f);
    }
    if (width) {
        sense_ids = take(4 * cfg[C_SENSE_TOKENS]);
        sense_row = take(4 * d);
        sense_pool = take(4 * d);
        sense_mean = take(4 * d);
        sense_out = take(4 * (width + 2));
    }
    u32 widest = 4 * inner_g + 2 * cfg[C_GH];
    widest = widest > 2 * f ? widest : 2 * f;
    widest = widest > inner_s + 2 * kvw ? widest : inner_s + 2 * kvw;
    widest = widest > 3 * inner_e ? widest : 3 * inner_e;
    widest = widest > vi + 2*vk ? widest : vi + 2*vk;
    u32 kmax = d > f ? d : f;
    kmax = kmax > vi ? kmax : vi;
    kmax = kmax > inner_g ? kmax : inner_g;
    kmax = kmax > inner_s ? kmax : inner_s;
    kmax = kmax > inner_e ? kmax : inner_e;
    kstride = (kmax + 31) & ~31u;
    ags = kstride / 32 + 1;
    bs = (widest + 16 + 15) & ~15u;
    gs = inner_g > inner_s ? inner_g : inner_s;
    gs = gs > inner_e ? gs : inner_e;
    gs = gs > vi ? gs : vi;
    x = take(4 * d * PB);
    u = take(4 * d * PB);
    big = take(4 * bs * PB);
    gout = take(4 * gs * PB);
    scores = take(16 * (cfg[C_WIN] + cfg[C_SINK_TOKENS])); /* four query heads per slot */
    logits = take(4 * cfg[C_VOCAB]);
    ctrl_work = take(4*cfg[C_VOCAB]); ctrl_cand_id = take(4*cfg[C_VOCAB]); ctrl_cand_p = take(4*cfg[C_VOCAB]); ctrl_match = take(2*cfg[C_VOCAB]);
    lora_h = take(4*cfg[C_LORA_RANK]);
    if (n_vault) {
        v_gist_logits=take(4*MAX_VAULT_CHUNKS*cfg[C_VAULT_HEADS]); v_coarse=take(4*MAX_VAULT_CHUNKS);
        v_scores=take(4*(1+MAX_VAULT_CHUNKS+cfg[C_VAULT_TOPK]*C)); v_top_idx=take(4*cfg[C_VAULT_TOPK]);
        v_top_score=take(4*cfg[C_VAULT_TOPK]); v_sal_w=take(4*C); v_kg_tmp=take(4*vk);
        v_k_gists=take(4*n_vault*MAX_VAULT_CHUNKS*vk);
    }
    rope_c = take(4 * HEAD_PAD * PB);
    rope_s = take(4 * HEAD_PAD * PB);
    a_scale = take(4 * ags * PB);
    a_main = take(kstride * PB);
    a_pos = take(kstride * PB);
    a_neg = take(kstride * PB);
    a16 = take(2 * kstride * PB);
    a_corr = take(16 * ags * PB);
    bucket_bits = 6;
    while ((1u << bucket_bits) < cap && bucket_bits < 18) bucket_bits++;
    u32 nord = cfg[C_NORD];
    if (nord) {
        bucket_all = take(4 * nord * (1u << bucket_bits));
        prev_all = take(4 * nord * cap);
        for (u32 oi = 0; oi < nord; oi++) {
            bucket[oi] = bucket_all + (u64)oi * (1u << bucket_bits);
            prev[oi] = prev_all + (u64)oi * cap;
        }
        tokens = take(2 * (cap + 4));
    }
    kv_stride = 0;
    for (u32 l = 0; l < L; l++) kv_stride += (kinds[l] & KIND_ECHO) ? 2 * inner_e * (cfg[C_HELM] ? 2 : 1) : 0;
    vault_start = (u32)take(0);
    vault_meta_bytes = n_vault ? (8*MAX_LAYERS + n_vault*(2*C*vk+C)*4 + 63)&~63u : 0;
    vault_chunk_bytes = n_vault*(2*vk+2*C*vk)*4;
    vault_prepare(0);
    vault_info_clear();
    return kv_start;
}

/* Memory end needed to hold Echo keys and values for `positions` positions. */
EXPORT("kv_end") u32 kv_end(u32 positions) {
    u32 cap = cfg[C_CAP];
    u32 vc = vault_cap_for_pos(positions); if (vc < vault_cap) vc = vault_cap;
    u64 end = (u64)vault_start + (n_vault ? (u64)vault_meta_bytes + (u64)vc*vault_chunk_bytes : 0) + 2ull * kv_stride * (positions < cap ? positions : cap);
    return end > 0xffff0000ull ? 0xffff0000u : (u32)end; /* beyond the 4 GB address space: the host's grow then fails */
}
EXPORT("persist_ptr") u32 persist_ptr(void) { return persist_start; }
EXPORT("persist_bytes") u32 persist_bytes(void) { return persist_end - persist_start; }
EXPORT("tokens_ptr") u32 tokens_ptr(void) { return (u32)tokens; }
EXPORT("kv_ptr") u32 kv_ptr(void) { return kv_start; }
EXPORT("kv_bytes_per_position") u32 kv_bytes_per_position(void) { return 2 * kv_stride; }

