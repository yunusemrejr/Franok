// Pure core-WGSL WebGPU inference engine for Franok-1-255M-L3-A215M-MTP-Instruct.
// Contract: franok1-webgpu-q4-soa-v1 (no f16 or subgroup extensions required).

const PREFILL_BATCH = 16;
const DEFAULT_MAX_CTX = 4096;
const Q4_GROUP_SIZE = 32;
const F16_MAX = 65504.0;

// ---------------------------------------------------------------------------
// Core WGSL compute shaders (strict WebGPU 1.0 core WGSL, zero extensions)
// ---------------------------------------------------------------------------

const WGSL_EMBED_Q4 = /* wgsl */ `
struct StepParams {
  tok_id: u32,
  pos: u32,
  max_ctx: u32,
  rope_theta: f32,
};

struct EmbedParams {
  vocab_size: u32,
  d_model: u32,
  groups: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> step: StepParams;
@group(0) @binding(4) var<uniform> ep: EmbedParams;

@compute @workgroup_size(32)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let g = wid.x;
  let k = lid.x;
  if (g >= ep.groups) { return; }
  let tok = min(step.tok_id, ep.vocab_size - 1u);
  let idx = tok * ep.groups + g;
  let q = qs[idx];
  let s = scales[idx];
  let wi = k >> 3u;
  var word = q.x;
  if (wi == 1u) {
    word = q.y;
  } else if (wi == 2u) {
    word = q.z;
  } else if (wi == 3u) {
    word = q.w;
  }
  let nib = (word >> ((k & 7u) * 4u)) & 0xFu;
  out_buf[g * 32u + k] = (f32(nib) - 8.0) * s;
}
`;

const WGSL_RMSNORM = /* wgsl */ `
struct NormParams {
  n: u32,
  eps: f32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<uniform> p: NormParams;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var ss: f32 = 0.0;
  for (var i = tid; i < p.n; i += 256u) {
    let v = x_in[i];
    ss += v * v;
  }
  sh[tid] = ss;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      sh[tid] += sh[tid + s];
    }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(sh[0] / f32(p.n) + p.eps);
  for (var i = tid; i < p.n; i += 256u) {
    y_out[i] = x_in[i] * inv_rms * weight[i];
  }
}
`;

const WGSL_Q4_MATVEC = /* wgsl */ `
struct MatVecParams {
  m: u32,
  k: u32,
  groups: u32,
  add: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: MatVecParams;

var<workgroup> x_sh: array<f32, 2048>;
var<workgroup> p_sh: array<f32, 64>;

fn dot_u32_8(w: u32, base: u32) -> f32 {
  let lo = vec4<f32>(
    f32(w & 0xFu),
    f32((w >> 4u) & 0xFu),
    f32((w >> 8u) & 0xFu),
    f32((w >> 12u) & 0xFu)
  ) - vec4<f32>(8.0);
  let hi = vec4<f32>(
    f32((w >> 16u) & 0xFu),
    f32((w >> 20u) & 0xFu),
    f32((w >> 24u) & 0xFu),
    f32((w >> 28u) & 0xFu)
  ) - vec4<f32>(8.0);
  let xlo = vec4<f32>(x_sh[base], x_sh[base + 1u], x_sh[base + 2u], x_sh[base + 3u]);
  let xhi = vec4<f32>(x_sh[base + 4u], x_sh[base + 5u], x_sh[base + 6u], x_sh[base + 7u]);
  return dot(lo, xlo) + dot(hi, xhi);
}

@compute @workgroup_size(16, 4)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let lx = lid.x;
  let ly = lid.y;
  let tid = ly * 16u + lx;

  for (var i = tid; i < p.k; i += 64u) {
    x_sh[i] = x_in[i];
  }
  workgroupBarrier();

  let row = wid.x * 4u + ly;
  var acc: f32 = 0.0;
  if (row < p.m) {
    let row_off = row * p.groups;
    for (var g = lx; g < p.groups; g += 16u) {
      let idx = row_off + g;
      let q = qs[idx];
      let base = g * 32u;
      let gd = dot_u32_8(q.x, base)
             + dot_u32_8(q.y, base + 8u)
             + dot_u32_8(q.z, base + 16u)
             + dot_u32_8(q.w, base + 24u);
      acc += gd * scales[idx];
    }
  }
  p_sh[tid] = acc;
  workgroupBarrier();

  if (lx == 0u && row < p.m) {
    let off = ly * 16u;
    var sum: f32 = 0.0;
    for (var j = 0u; j < 16u; j += 1u) {
      sum += p_sh[off + j];
    }
    if (p.add != 0u) {
      out_buf[row] += sum;
    } else {
      out_buf[row] = sum;
    }
  }
}
`;

const WGSL_Q4_MATVEC_EXPERT = /* wgsl */ `
struct MatVecParams {
  m: u32,
  k: u32,
  groups: u32,
  add: u32,
};

struct RouteResult {
  expert_idx: u32,
  expert_weight: f32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> route: RouteResult;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: MatVecParams;

var<workgroup> x_sh: array<f32, 2048>;
var<workgroup> p_sh: array<f32, 64>;

fn dot_u32_8(w: u32, base: u32) -> f32 {
  let lo = vec4<f32>(
    f32(w & 0xFu),
    f32((w >> 4u) & 0xFu),
    f32((w >> 8u) & 0xFu),
    f32((w >> 12u) & 0xFu)
  ) - vec4<f32>(8.0);
  let hi = vec4<f32>(
    f32((w >> 16u) & 0xFu),
    f32((w >> 20u) & 0xFu),
    f32((w >> 24u) & 0xFu),
    f32((w >> 28u) & 0xFu)
  ) - vec4<f32>(8.0);
  let xlo = vec4<f32>(x_sh[base], x_sh[base + 1u], x_sh[base + 2u], x_sh[base + 3u]);
  let xhi = vec4<f32>(x_sh[base + 4u], x_sh[base + 5u], x_sh[base + 6u], x_sh[base + 7u]);
  return dot(lo, xlo) + dot(hi, xhi);
}

@compute @workgroup_size(16, 4)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let lx = lid.x;
  let ly = lid.y;
  let tid = ly * 16u + lx;

  for (var i = tid; i < p.k; i += 64u) {
    x_sh[i] = x_in[i];
  }
  workgroupBarrier();

  let row = wid.x * 4u + ly;
  var acc: f32 = 0.0;
  if (row < p.m) {
    let row_off = (route.expert_idx * p.m + row) * p.groups;
    for (var g = lx; g < p.groups; g += 16u) {
      let idx = row_off + g;
      let q = qs[idx];
      let base = g * 32u;
      let gd = dot_u32_8(q.x, base)
             + dot_u32_8(q.y, base + 8u)
             + dot_u32_8(q.z, base + 16u)
             + dot_u32_8(q.w, base + 24u);
      acc += gd * scales[idx];
    }
  }
  p_sh[tid] = acc;
  workgroupBarrier();

  if (lx == 0u && row < p.m) {
    let off = ly * 16u;
    var sum: f32 = 0.0;
    for (var j = 0u; j < 16u; j += 1u) {
      sum += p_sh[off + j];
    }
    if (p.add != 0u) {
      out_buf[row] += sum * route.expert_weight;
    } else {
      out_buf[row] = sum;
    }
  }
}
`;

const WGSL_CONV1D_SILU = /* wgsl */ `
struct MambaSlotParams {
  slot: u32,
  d_inner: u32,
  conv_dim: u32,
  n_heads: u32,
};

@group(0) @binding(0) var<storage, read> proj: array<f32>;
@group(0) @binding(1) var<storage, read> conv_w: array<f32>;
@group(0) @binding(2) var<storage, read> conv_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> conv_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> conv_out: array<f32>;
@group(0) @binding(5) var<uniform> p: MambaSlotParams;

fn silu(v: f32) -> f32 {
  if (v >= 0.0) {
    return v / (1.0 + exp(-v));
  }
  let e = exp(v);
  return v * e / (1.0 + e);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.conv_dim) { return; }
  let s_base = (p.slot * p.conv_dim + c) * 3u;
  let s0 = conv_state[s_base];
  let s1 = conv_state[s_base + 1u];
  let s2 = conv_state[s_base + 2u];
  let x_new = proj[p.d_inner + c];
  let w_base = c * 4u;
  let val = conv_b[c]
          + s0 * conv_w[w_base]
          + s1 * conv_w[w_base + 1u]
          + s2 * conv_w[w_base + 2u]
          + x_new * conv_w[w_base + 3u];
  conv_state[s_base] = s1;
  conv_state[s_base + 1u] = s2;
  conv_state[s_base + 2u] = x_new;
  conv_out[c] = silu(val);
}
`;

// Internal ssm_state layout is [slot, h, n, p] so threads p=0..63 access 64 contiguous f32s per n.
const WGSL_MAMBA_SSM_STEP = /* wgsl */ `
struct MambaSlotParams {
  slot: u32,
  d_inner: u32,
  conv_dim: u32,
  n_heads: u32,
};

@group(0) @binding(0) var<storage, read> proj: array<f32>;
@group(0) @binding(1) var<storage, read> conv_out: array<f32>;
@group(0) @binding(2) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(3) var<storage, read> a_log: array<f32>;
@group(0) @binding(4) var<storage, read> d_skip: array<f32>;
@group(0) @binding(5) var<storage, read_write> ssm_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_gated: array<f32>;
@group(0) @binding(7) var<uniform> mp: MambaSlotParams;

var<workgroup> b_sh: array<f32, 64>;
var<workgroup> c_sh: array<f32, 64>;

fn silu(v: f32) -> f32 {
  if (v >= 0.0) {
    return v / (1.0 + exp(-v));
  }
  let e = exp(v);
  return v * e / (1.0 + e);
}

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let h = wid.x;
  let p = lid.x;
  if (h >= mp.n_heads) { return; }

  b_sh[p] = conv_out[mp.d_inner + p];
  c_sh[p] = conv_out[mp.d_inner + 64u + p];
  workgroupBarrier();

  let dt_in = proj[mp.d_inner + mp.conv_dim + h] + dt_bias[h];
  let dt = select(log(1.0 + exp(dt_in)), dt_in, dt_in > 20.0);
  let dA = exp(dt * (-exp(a_log[h])));

  let ch = h * 64u + p;
  let x_hp = conv_out[ch];
  let x_dt = x_hp * dt;
  let head_base = (mp.slot * mp.n_heads + h) * 4096u;

  var acc: f32 = 0.0;
  for (var n = 0u; n < 64u; n += 1u) {
    let idx = head_base + n * 64u + p;
    let s = ssm_state[idx] * dA + x_dt * b_sh[n];
    ssm_state[idx] = s;
    acc += s * c_sh[n];
  }

  let y_raw = acc + x_hp * d_skip[h];
  y_gated[ch] = y_raw * silu(proj[ch]);
}
`;

// Half-rotated NeoX RoPE on all n_head Q heads + 1 K head, and pack K/V as (v[j], v[j+32]) via pack2x16float.
const WGSL_MQA_ROPE_KV = /* wgsl */ `
struct StepParams {
  tok_id: u32,
  pos: u32,
  max_ctx: u32,
  rope_theta: f32,
};

struct AttnSlotParams {
  slot: u32,
  n_head: u32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_buf: array<f32>;
@group(0) @binding(2) var<storage, read> v_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> kv_k: array<u32>;
@group(0) @binding(4) var<storage, read_write> kv_v: array<u32>;
@group(0) @binding(5) var<uniform> step: StepParams;
@group(0) @binding(6) var<uniform> ap: AttnSlotParams;

@compute @workgroup_size(32)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let j = lid.x;
  let inv_freq = pow(step.rope_theta, -f32(2u * j) / 64.0);
  let angle = f32(step.pos) * inv_freq;
  let cs = cos(angle);
  let sn = sin(angle);

  if (wid.x < ap.n_head) {
    let base = wid.x * 64u;
    let x0 = q_buf[base + j];
    let x1 = q_buf[base + j + 32u];
    q_buf[base + j] = x0 * cs - x1 * sn;
    q_buf[base + j + 32u] = x1 * cs + x0 * sn;
  } else if (wid.x == ap.n_head) {
    let k0 = k_buf[j];
    let k1 = k_buf[j + 32u];
    let rk0 = clamp(k0 * cs - k1 * sn, -65504.0, 65504.0);
    let rk1 = clamp(k1 * cs + k0 * sn, -65504.0, 65504.0);
    let v0 = clamp(v_buf[j], -65504.0, 65504.0);
    let v1 = clamp(v_buf[j + 32u], -65504.0, 65504.0);
    let dst = (ap.slot * step.max_ctx + step.pos) * 32u + j;
    kv_k[dst] = pack2x16float(vec2<f32>(rk0, rk1));
    kv_v[dst] = pack2x16float(vec2<f32>(v0, v1));
  }
}
`;

// Tiled online-softmax MQA attention over t = 0..pos (64 keys per tile, coalesced K/V loads).
const WGSL_MQA_ATTN = /* wgsl */ `
struct StepParams {
  tok_id: u32,
  pos: u32,
  max_ctx: u32,
  rope_theta: f32,
};

struct AttnSlotParams {
  slot: u32,
  n_head: u32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> kv_k: array<u32>;
@group(0) @binding(2) var<storage, read> kv_v: array<u32>;
@group(0) @binding(3) var<storage, read_write> attn_out: array<f32>;
@group(0) @binding(4) var<uniform> step: StepParams;
@group(0) @binding(5) var<uniform> ap: AttnSlotParams;

var<workgroup> q_sh: array<f32, 64>;
var<workgroup> k_sh: array<u32, 2048>;
var<workgroup> scores_sh: array<f32, 64>;
var<workgroup> red_sh: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
  let h = wid.x;
  let lid = lid_v.x;
  if (h >= ap.n_head) { return; }

  q_sh[lid] = q_buf[h * 64u + lid] * 0.125;
  workgroupBarrier();

  let slot_base = ap.slot * step.max_ctx * 32u;
  let total_len = step.pos + 1u;
  let is_hi = lid >= 32u;
  let j_half = lid & 31u;

  var m_run: f32 = -1e30;
  var l_run: f32 = 0.0;
  var out_d: f32 = 0.0;

  for (var t_base = 0u; t_base < total_len; t_base += 64u) {
    let tile_len = min(64u, total_len - t_base);
    let n_words = tile_len * 32u;
    let k_off = slot_base + t_base * 32u;
    for (var i = lid; i < n_words; i += 64u) {
      k_sh[i] = kv_k[k_off + i];
    }
    workgroupBarrier();

    var score: f32 = -1e30;
    if (lid < tile_len) {
      var dot_qk: f32 = 0.0;
      let kw_base = lid * 32u;
      for (var j = 0u; j < 32u; j += 1u) {
        let kv = unpack2x16float(k_sh[kw_base + j]);
        dot_qk += q_sh[j] * kv.x + q_sh[j + 32u] * kv.y;
      }
      score = dot_qk;
    }
    scores_sh[lid] = score;
    red_sh[lid] = score;
    workgroupBarrier();

    for (var s = 32u; s > 0u; s >>= 1u) {
      if (lid < s) {
        red_sh[lid] = max(red_sh[lid], red_sh[lid + s]);
      }
      workgroupBarrier();
    }

    let m_tile = red_sh[0];
    let m_new = max(m_run, m_tile);
    let alpha = select(exp(m_run - m_new), 0.0, l_run == 0.0);
    let w = select(0.0, exp(scores_sh[lid] - m_new), lid < tile_len);
    workgroupBarrier();

    scores_sh[lid] = w;
    red_sh[lid] = w;
    workgroupBarrier();

    for (var s = 32u; s > 0u; s >>= 1u) {
      if (lid < s) {
        red_sh[lid] += red_sh[lid + s];
      }
      workgroupBarrier();
    }

    l_run = l_run * alpha + red_sh[0];
    m_run = m_new;
    out_d = out_d * alpha;

    for (var k = 0u; k < tile_len; k += 1u) {
      let pv = unpack2x16float(kv_v[k_off + k * 32u + j_half]);
      let v_d = select(pv.x, pv.y, is_hi);
      out_d += scores_sh[k] * v_d;
    }
    workgroupBarrier();
  }

  attn_out[h * 64u + lid] = out_d / max(l_run, 1e-30);
}
`;

const WGSL_ROUTE_TOP1 = /* wgsl */ `
struct RouterParams {
  n_experts: u32,
  d_model: u32,
  _p0: u32,
  _p1: u32,
};

struct RouteResult {
  expert_idx: u32,
  expert_weight: f32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> router_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> route_out: RouteResult;
@group(0) @binding(3) var<uniform> rp: RouterParams;

var<workgroup> p_sh: array<f32, 64>;
var<workgroup> logits_sh: array<f32, 4>;

@compute @workgroup_size(16, 4)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let lx = lid.x;
  let ly = lid.y;
  let tid = ly * 16u + lx;
  var acc: f32 = 0.0;
  if (ly < rp.n_experts) {
    let base = ly * rp.d_model;
    for (var k = lx; k < rp.d_model; k += 16u) {
      acc += router_w[base + k] * x_in[k];
    }
  }
  p_sh[tid] = acc;
  workgroupBarrier();

  if (lx == 0u && ly < rp.n_experts) {
    let off = ly * 16u;
    var s: f32 = 0.0;
    for (var j = 0u; j < 16u; j += 1u) {
      s += p_sh[off + j];
    }
    logits_sh[ly] = s;
  }
  workgroupBarrier();

  if (tid == 0u) {
    var best_e: u32 = 0u;
    var best_v: f32 = logits_sh[0];
    for (var e = 1u; e < rp.n_experts; e += 1u) {
      let v = logits_sh[e];
      if (v > best_v) {
        best_v = v;
        best_e = e;
      }
    }
    var sum_exp: f32 = 0.0;
    for (var e = 0u; e < rp.n_experts; e += 1u) {
      sum_exp += exp(logits_sh[e] - best_v);
    }
    let top_p = 1.0 / sum_exp;
    let w = top_p / max(top_p, 6.103515625e-5);
    route_out.expert_idx = best_e;
    route_out.expert_weight = w;
  }
}
`;

const WGSL_SWIGLU_SPLIT = /* wgsl */ `
struct SwigluParams {
  half_dim: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> in_gu: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_act: array<f32>;
@group(0) @binding(2) var<uniform> p: SwigluParams;

fn silu(v: f32) -> f32 {
  if (v >= 0.0) {
    return v / (1.0 + exp(-v));
  }
  let e = exp(v);
  return v * e / (1.0 + e);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.half_dim) { return; }
  out_act[i] = silu(in_gu[i]) * in_gu[i + p.half_dim];
}
`;

const WGSL_UNCERTAINTY = /* wgsl */ `
struct UncParams {
  d_model: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_in: array<f32>;
@group(0) @binding(2) var<storage, read> b_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_prob: array<f32>;
@group(0) @binding(4) var<uniform> p: UncParams;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var acc: f32 = 0.0;
  for (var i = tid; i < p.d_model; i += 256u) {
    acc += x_in[i] * w_in[i];
  }
  sh[tid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      sh[tid] += sh[tid + s];
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let logit = sh[0] + b_in[0];
    var prob: f32;
    if (logit >= 0.0) {
      prob = 1.0 / (1.0 + exp(-logit));
    } else {
      let e = exp(logit);
      prob = e / (1.0 + e);
    }
    out_prob[0] = prob;
  }
}
`;

// ---------------------------------------------------------------------------
// Adapter probing & validation helpers
// ---------------------------------------------------------------------------

async function extractAdapterInfo(adapter) {
  if (!adapter) return null;
  let raw = adapter.info || null;
  if (!raw && typeof adapter.requestAdapterInfo === 'function') {
    raw = await adapter.requestAdapterInfo().catch(() => null);
  }
  return {
    vendor: raw?.vendor || '',
    architecture: raw?.architecture || '',
    device: raw?.device || '',
    description: raw?.description || '',
    isFallbackAdapter: Boolean(adapter.isFallbackAdapter ?? raw?.isFallbackAdapter),
  };
}

export async function probeWebGPU() {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return { supported: false, info: null, reason: 'navigator.gpu is unavailable' };
  let adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
  if (!adapter) adapter = await gpu.requestAdapter().catch(() => null);
  if (!adapter) return { supported: false, info: null, reason: 'No WebGPU adapter available' };
  const info = await extractAdapterInfo(adapter);
  return { supported: true, info };
}

function align4(n) {
  return (n + 3) & ~3;
}

function requireTensor(shardMeta, shardKey, name, kind, expectedElements) {
  const t = shardMeta?.tensors?.[name];
  if (!t || typeof t !== 'object') {
    throw new Error(`Manifest shard "${shardKey}" is missing tensor "${name}".`);
  }
  if (kind === 'q4') {
    const { qsOffset, scalesOffset } = t;
    if (!Number.isInteger(qsOffset) || !Number.isInteger(scalesOffset)) {
      throw new Error(`Q4 tensor "${shardKey}.${name}" must define integer qsOffset and scalesOffset.`);
    }
    if ((qsOffset & 255) !== 0 || (scalesOffset & 255) !== 0) {
      throw new Error(`Q4 tensor "${shardKey}.${name}" offsets must be 256-byte aligned.`);
    }
    const qsBytes = Number.isInteger(t.qsBytes) ? t.qsBytes : expectedElements.groups * 16;
    const scalesBytes = Number.isInteger(t.scalesBytes) ? t.scalesBytes : expectedElements.groups * 4;
    return { qsOffset, qsBytes, scalesOffset, scalesBytes };
  }
  const offset = t.offset;
  if (!Number.isInteger(offset) || (offset & 255) !== 0) {
    throw new Error(`F32 tensor "${shardKey}.${name}" must define a 256-byte aligned offset.`);
  }
  const bytes = Number.isInteger(t.bytes) ? t.bytes : expectedElements * 4;
  return { offset, bytes };
}

function validateConfig(cfg, shardsMeta = null) {
  if (!cfg || typeof cfg !== 'object') throw new Error('Manifest is missing config.');
  const vocabSize = cfg.vocab_size ?? 16384;
  const dModel = cfg.d_model ?? 960;
  const rmsNormEps = cfg.rms_norm_eps ?? 1e-5;
  const mambaExpand = cfg.mamba_expand ?? 2;
  const dInner = mambaExpand * dModel;
  const mambaNHeads = cfg.mamba_n_heads ?? 30;
  const mambaDHead = cfg.mamba_d_head ?? 64;
  const mambaDState = cfg.mamba_d_state ?? 64;
  const mambaDConv = cfg.mamba_d_conv ?? 4;
  const mambaNGroups = cfg.mamba_n_groups ?? 1;
  const nHead = cfg.n_head ?? 15;
  const nKvHead = cfg.n_kv_head ?? 1;
  const headDim = cfg.head_dim ?? 64;
  const ropeTheta = cfg.rope_theta ?? 500000.0;
  const maxPositionEmbeddings = cfg.max_position_embeddings ?? 16384;
  const numLocalExperts = cfg.num_local_experts ?? 4;
  const numExpertsPerTok = cfg.num_experts_per_tok ?? 1;
  const dExp = cfg.d_exp ?? 1792;
  const dShared = cfg.d_shared ?? 896;
  const virtualLayers = Array.isArray(cfg.virtual_layers)
    ? cfg.virtual_layers
    : [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7];
  let layerTypes;
  if (Array.isArray(cfg.layer_types)) {
    layerTypes = cfg.layer_types;
  } else if (
    Array.isArray(cfg.entry_layer_types) &&
    Array.isArray(cfg.core_layer_types) &&
    Array.isArray(cfg.exit_layer_types)
  ) {
    layerTypes = [...cfg.entry_layer_types, ...cfg.core_layer_types, ...cfg.exit_layer_types];
  } else if (shardsMeta) {
    const inferred = [];
    for (let i = 0; shardsMeta[`layer-${i}`]; i++) {
      inferred.push(shardsMeta[`layer-${i}`].type);
    }
    layerTypes = inferred.length
      ? inferred
      : ['mamba', 'mamba', 'mamba', 'mamba', 'mamba', 'attention', 'mamba', 'attention'];
  } else {
    layerTypes = ['mamba', 'mamba', 'mamba', 'mamba', 'mamba', 'attention', 'mamba', 'attention'];
  }

  if (dModel % Q4_GROUP_SIZE !== 0 || dInner % Q4_GROUP_SIZE !== 0 || dExp % Q4_GROUP_SIZE !== 0 || dShared % Q4_GROUP_SIZE !== 0) {
    throw new Error('All Q4 matrix inner dimensions must be multiples of 32.');
  }
  if (Math.max(dModel, dInner, dExp, dShared) > 2048) {
    throw new Error('Max matvec K exceeds shared-memory tile limit (2048).');
  }
  if (mambaDHead !== 64 || mambaDState !== 64 || mambaDConv !== 4 || mambaNGroups !== 1) {
    throw new Error('Unsupported Mamba kernel geometry (expected d_head=64, d_state=64, d_conv=4, n_groups=1).');
  }
  if (dInner !== mambaNHeads * mambaDHead) {
    throw new Error(`d_inner (${dInner}) must equal mamba_n_heads * mamba_d_head.`);
  }
  if (headDim !== 64 || nKvHead !== 1 || dModel !== nHead * headDim) {
    throw new Error('Unsupported MQA attention geometry (expected head_dim=64, n_kv_head=1, d_model=n_head*64).');
  }
  if (numLocalExperts < 1 || numLocalExperts > 4 || numExpertsPerTok !== 1) {
    throw new Error('Unsupported MoE geometry (expected 1..4 experts, top-1 routing).');
  }

  return {
    vocabSize,
    dModel,
    rmsNormEps,
    mambaExpand,
    dInner,
    mambaNHeads,
    mambaDHead,
    mambaDState,
    mambaDConv,
    mambaNGroups,
    convDim: dInner + 2 * mambaNGroups * mambaDState,
    inProjDim: 2 * dInner + 2 * mambaNGroups * mambaDState + mambaNHeads,
    nHead,
    nKvHead,
    headDim,
    ropeTheta,
    maxPositionEmbeddings,
    numLocalExperts,
    numExpertsPerTok,
    dExp,
    dShared,
    virtualLayers,
    layerTypes,
    bosTokenId: cfg.bos_token_id ?? 1,
    eosTokenId: cfg.eos_token_id ?? 2,
    abstainTokenId: cfg.abstain_token_id ?? 10,
  };
}

async function compilePipeline(device, label, code) {
  const module = device.createShaderModule({ label, code });
  if (typeof module.getCompilationInfo === 'function') {
    const info = await module.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length) {
      const detail = errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join('; ');
      throw new Error(`WGSL compilation failed in ${label}: ${detail}`);
    }
  }
  return device.createComputePipelineAsync({
    label: `${label}-pipeline`,
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });
}

function makeUniform(device, label, values) {
  const buf = device.createBuffer({
    label,
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    mappedAtCreation: true,
  });
  const dv = new DataView(buf.getMappedRange());
  for (let i = 0; i < 4; i++) {
    const v = values[i] ?? 0;
    if (typeof v === 'object' && v.f32 !== undefined) {
      dv.setFloat32(i * 4, v.f32, true);
    } else {
      dv.setUint32(i * 4, v >>> 0, true);
    }
  }
  buf.unmap();
  return buf;
}

function makeStorage(device, label, bytes, extraUsage = 0) {
  return device.createBuffer({
    label,
    size: align4(Math.max(4, bytes)),
    usage: GPUBufferUsage.STORAGE | extraUsage,
  });
}

// Polish v1 stores packed f16 weights; unpack to f32 for accumulation without
// requiring the optional shader-f16 feature on adapters that can run the base.
const POLISH_D = 960;
const POLISH_H = 2048;
const POLISH_MAX_BLOCKS = 8;
const POLISH_EPS = 1e-5;
const polishBytes = (blocks) => blocks * (3 * POLISH_D * POLISH_H * 2 + 2048 + 256);

const WGSL_POLISH_NORM = /* wgsl */ `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> u: array<vec2<f32>>;
var<workgroup> squares: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32) {
  var sum = 0.0;
  for (var i = lane; i < ${POLISH_D}u; i += 128u) { sum += x[i] * x[i]; }
  squares[lane] = sum;
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    workgroupBarrier();
    if (lane < stride) { squares[lane] += squares[lane + stride]; }
  }
  workgroupBarrier();
  let inv_rms = inverseSqrt(squares[0] / ${POLISH_D}.0 + ${POLISH_EPS});
  for (var j = lane; j < ${POLISH_D / 2}u; j += 128u) {
    let pair = vec2<f32>(x[j * 2u], x[j * 2u + 1u]);
    u[j] = (pair * inv_rms) * unpack2x16float(w[j]);
  }
}`;

const WGSL_POLISH_GATE_UP = /* wgsl */ `
@group(0) @binding(0) var<storage, read> u: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> gate: array<u32>;
@group(0) @binding(2) var<storage, read> up: array<u32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;
var<workgroup> partial: array<vec2<f32>, 128>;
@compute @workgroup_size(32, 4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let row = wg.x * 4u + local.y;
  let lane = local.x;
  let slot = local.y * 32u + lane;
  let offset = row * ${POLISH_D / 2}u;
  var g = 0.0;
  var v = 0.0;
  for (var i = lane; i < ${POLISH_D / 2}u; i += 32u) {
    let x = u[i];
    g += dot(x, unpack2x16float(gate[offset + i]));
    v += dot(x, unpack2x16float(up[offset + i]));
  }
  partial[slot] = vec2<f32>(g, v);
  for (var stride = 16u; stride > 0u; stride >>= 1u) {
    workgroupBarrier();
    if (lane < stride) { partial[slot] += partial[slot + stride]; }
  }
  if (lane == 0u) {
    let gv = partial[slot];
    act[row] = (gv.x / (1.0 + exp(-gv.x))) * gv.y;
  }
}`;

const WGSL_POLISH_DOWN = /* wgsl */ `
@group(0) @binding(0) var<storage, read> act: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> down: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> alpha: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> partial: array<f32, 128>;
@compute @workgroup_size(32, 4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let row = wg.x * 4u + local.y;
  let lane = local.x;
  let slot = local.y * 32u + lane;
  let offset = row * ${POLISH_H / 2}u;
  var sum = 0.0;
  for (var i = lane; i < ${POLISH_H / 2}u; i += 32u) {
    sum += dot(act[i], unpack2x16float(down[offset + i]));
  }
  partial[slot] = sum;
  for (var stride = 16u; stride > 0u; stride >>= 1u) {
    workgroupBarrier();
    if (lane < stride) { partial[slot] += partial[slot + stride]; }
  }
  if (lane == 0u) { out[row] = x[row] + unpack2x16float(alpha[0]).x * partial[slot]; }
}`;

export function validatePolishManifest(manifest) {
  const { config, bytes, sha256, file, tensors } = manifest || {};
  if (manifest?.format !== 'franok1-polish-v1' || config?.d_model !== POLISH_D ||
      config.hidden !== POLISH_H || !Number.isInteger(config.blocks) || config.blocks < 1 || config.blocks > POLISH_MAX_BLOCKS || config.eps !== POLISH_EPS) {
    throw new Error('Unsupported Franok-1 Polish manifest or config.');
  }
  if (bytes !== polishBytes(config.blocks) || typeof sha256 !== 'string' || !/^[0-9a-f]{64}$/i.test(sha256) || file !== 'polish.bin') {
    throw new Error('Invalid Franok-1 Polish file size, SHA-256, or filename.');
  }
  const shapes = {
    'norm.weight': [POLISH_D], 'gate.weight': [POLISH_H, POLISH_D],
    'up.weight': [POLISH_H, POLISH_D], 'down.weight': [POLISH_D, POLISH_H], alpha: [1],
  };
  const ranges = [];
  for (let i = 0; i < config.blocks; i++) {
    for (const [suffix, shape] of Object.entries(shapes)) {
      const name = `blocks.${i}.${suffix}`;
      const t = tensors?.[name];
      const size = 2 * shape.reduce((a, b) => a * b);
      if (t?.dtype !== 'f16' || t.bytes !== size || !Array.isArray(t.shape) ||
          t.shape.length !== shape.length || !shape.every((n, j) => t.shape[j] === n) ||
          !Number.isSafeInteger(t.offset) || t.offset < 0 || t.offset % 256 !== 0 || t.offset + align4(size) > bytes) {
        throw new Error(`Invalid Franok-1 Polish tensor ${name}.`);
      }
      ranges.push([t.offset, t.offset + align4(size)]);
    }
  }
  ranges.sort((a, b) => a[0] - b[0]);
  if (ranges.some(([start], i) => i > 0 && start < ranges[i - 1][1])) {
    throw new Error('Franok-1 Polish tensors overlap.');
  }
  return manifest;
}

async function createPolishPass(device, manifest, bytes, input, own) {
  validatePolishManifest(manifest);
  if (!(bytes instanceof Uint8Array) || bytes.byteLength !== manifest.bytes) {
    throw new Error('Franok-1 Polish binary length is invalid.');
  }
  const [norm, gateUp, down] = await Promise.all([
    compilePipeline(device, 'polish-rmsnorm', WGSL_POLISH_NORM),
    compilePipeline(device, 'polish-gate-up', WGSL_POLISH_GATE_UP),
    compilePipeline(device, 'polish-down', WGSL_POLISH_DOWN),
  ]);
  const weights = own(device.createBuffer({ label: 'polish-weights', size: bytes.byteLength,
    usage: GPUBufferUsage.STORAGE, mappedAtCreation: true }));
  new Uint8Array(weights.getMappedRange()).set(bytes);
  weights.unmap();
  const u = own(makeStorage(device, 'polish-u', POLISH_D * 4));
  const activation = own(makeStorage(device, 'polish-activation', POLISH_H * 4));
  // Blocks ping-pong between two buffers: a block never writes the buffer it reads.
  const pingPong = [own(makeStorage(device, 'polish-residual', POLISH_D * 4)), own(makeStorage(device, 'polish-output', POLISH_D * 4))];
  const buf = (buffer) => ({ buffer });
  const bind = (pipeline, resources) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
    entries: resources.map((resource, binding) => ({ binding, resource })) });
  const blocks = Array.from({ length: manifest.config.blocks }, (_, i) => {
    const w = (suffix) => {
      const { offset, bytes: size } = manifest.tensors[`blocks.${i}.${suffix}`];
      return { buffer: weights, offset, size: align4(size) };
    };
    const x = buf(i === 0 ? input : pingPong[(i - 1) % 2]);
    const out = buf(pingPong[i % 2]);
    return [
      bind(norm, [x, w('norm.weight'), buf(u)]),
      bind(gateUp, [buf(u), w('gate.weight'), w('up.weight'), buf(activation)]),
      bind(down, [buf(activation), w('down.weight'), x, w('alpha'), out]),
    ];
  });
  return { output: pingPong[(manifest.config.blocks - 1) % 2], encode(pass) {
    for (const [normBg, gateUpBg, downBg] of blocks) {
      pass.setPipeline(norm);
      pass.setBindGroup(0, normBg);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(gateUp);
      pass.setBindGroup(0, gateUpBg);
      pass.dispatchWorkgroups(POLISH_H / 4);
      pass.setPipeline(down);
      pass.setBindGroup(0, downBg);
      pass.dispatchWorkgroups(POLISH_D / 4);
    }
  } };
}

// ---------------------------------------------------------------------------
// Franok1WebGPU engine
// ---------------------------------------------------------------------------

export class Franok1WebGPU {
  constructor(internals) {
    Object.assign(this, internals);
    this.pos = 0;
    this._busy = false;
    this._disposed = false;
    this._lostError = null;
    this._stepBatchData = new ArrayBuffer(PREFILL_BATCH * 16);
    this._stepBatchView = new DataView(this._stepBatchData);
    this.device.lost.then((info) => {
      if (!this._disposed) {
        this._lostError = Object.assign(
          new Error(`WebGPU device lost (${info.reason || 'unknown'}): ${info.message || ''}`),
          { code: 'device-lost' },
        );
      }
    });
  }

  /**
   * Create and initialize the WebGPU engine from a `franok1-webgpu-q4-soa-v1` manifest.
   * @param {object} manifest - Parsed model-q4.json manifest.
   * @param {(shardKey: string, shardMeta: object) => Promise<ArrayBuffer|Uint8Array>} loadShardBytes
   * @param {{ maxCtx?: number, concurrency?: number, adapter?: GPUAdapter, device?: GPUDevice }} [options]
   */
  static async create(manifest, loadShardBytes, options = {}) {
    const cfg = validateConfig(manifest?.config, manifest?.shards);
    const shardsMeta = manifest?.shards;
    if (!shardsMeta || typeof shardsMeta !== 'object') {
      throw new Error('Manifest is missing shards map.');
    }
    const shardKeys = ['global', ...cfg.layerTypes.map((_, i) => `layer-${i}`)];
    for (const key of shardKeys) {
      if (!shardsMeta[key]) throw new Error(`Manifest is missing shard "${key}".`);
    }

    // Acquire WebGPU adapter + device
    let device = options.device || null;
    let adapterInfo = null;
    if (!device) {
      const gpu = globalThis.navigator?.gpu;
      if (!gpu) {
        const err = new Error('WebGPU is not available in this browser environment.');
        err.code = 'no-webgpu';
        throw err;
      }
      let adapter = options.adapter || await gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
      if (!adapter) adapter = await gpu.requestAdapter().catch(() => null);
      if (!adapter) {
        const err = new Error('No WebGPU adapter found.');
        err.code = 'no-webgpu';
        throw err;
      }
      adapterInfo = await extractAdapterInfo(adapter);
      const maxShardBytes = Math.max(...shardKeys.map((k) => shardsMeta[k].bytes || 0));
      const requiredLimits = {};
      if (maxShardBytes > 128 * 1024 * 1024) {
        requiredLimits.maxStorageBufferBindingSize = Math.min(maxShardBytes, adapter.limits.maxStorageBufferBindingSize);
      }
      if (maxShardBytes > 256 * 1024 * 1024) {
        requiredLimits.maxBufferSize = Math.min(maxShardBytes, adapter.limits.maxBufferSize);
      }
      device = await adapter.requestDevice({ requiredLimits });
    }

    const maxCtx = Math.max(
      64,
      Math.min(cfg.maxPositionEmbeddings, Math.floor(options.maxCtx || DEFAULT_MAX_CTX)),
    );
    const concurrency = Math.max(1, Math.min(4, Math.floor(options.concurrency || 2)));

    // Track created buffers so partial failures clean up cleanly.
    const ownedBuffers = [];
    let kvKBuf = null;
    let kvVBuf = null;
    const track = (b) => {
      ownedBuffers.push(b);
      return b;
    };

    let failed = false;
    const uploadAbort = new AbortController();
    try {
      // Compile all compute pipelines in parallel while loading shards.
      const pipelinesPromise = Promise.all([
        compilePipeline(device, 'embed_q4', WGSL_EMBED_Q4),
        compilePipeline(device, 'rmsnorm', WGSL_RMSNORM),
        compilePipeline(device, 'q4_matvec', WGSL_Q4_MATVEC),
        compilePipeline(device, 'q4_matvec_expert', WGSL_Q4_MATVEC_EXPERT),
        compilePipeline(device, 'conv1d_silu', WGSL_CONV1D_SILU),
        compilePipeline(device, 'mamba_ssm_step', WGSL_MAMBA_SSM_STEP),
        compilePipeline(device, 'mqa_rope_kv', WGSL_MQA_ROPE_KV),
        compilePipeline(device, 'mqa_attn', WGSL_MQA_ATTN),
        compilePipeline(device, 'route_top1', WGSL_ROUTE_TOP1),
        compilePipeline(device, 'swiglu_split', WGSL_SWIGLU_SPLIT),
        compilePipeline(device, 'uncertainty_step', WGSL_UNCERTAINTY),
      ]).then(([
        embedQ4, rmsnorm, q4Matvec, q4MatvecExpert, conv1dSilu,
        mambaSsm, mqaRopeKv, mqaAttn, routeTop1, swigluSplit, uncertainty,
      ]) => ({
        embedQ4, rmsnorm, q4Matvec, q4MatvecExpert, conv1dSilu,
        mambaSsm, mqaRopeKv, mqaAttn, routeTop1, swigluSplit, uncertainty,
      }));

      // Download & upload shards with bounded concurrency; release each JS ArrayBuffer immediately.
      const shardBuffers = new Map();
      let nextIdx = 0;
      const uploadOne = async () => {
        while (nextIdx < shardKeys.length) {
          if (failed) return;
          const key = shardKeys[nextIdx++];
          const meta = shardsMeta[key];
          const raw = await loadShardBytes(key, meta, uploadAbort.signal);
          if (failed) return;
          const u8 = raw instanceof Uint8Array
            ? raw
            : ArrayBuffer.isView(raw)
              ? new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength)
              : new Uint8Array(raw);
          if (Number.isInteger(meta.bytes) && u8.byteLength !== meta.bytes) {
            throw new Error(`Shard "${key}" byte length mismatch: got ${u8.byteLength}, expected ${meta.bytes}.`);
          }
          const buf = track(device.createBuffer({
            label: `shard-${key}`,
            size: align4(Math.max(4, u8.byteLength)),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            mappedAtCreation: true,
          }));
          new Uint8Array(buf.getMappedRange(), 0, u8.byteLength).set(u8);
          buf.unmap();
          shardBuffers.set(key, buf);
        }
      };

      const [pipelines] = await Promise.all([
        pipelinesPromise,
        Promise.all(Array.from({ length: Math.min(concurrency, shardKeys.length) }, uploadOne)),
      ]);

      // Count Mamba & Attention virtual slots.
      let numMambaSlots = 0;
      let numAttnSlots = 0;
      const schedule = cfg.virtualLayers.map((u, v) => {
        const type = cfg.layerTypes[u];
        if (type !== 'mamba' && type !== 'attention') {
          throw new Error(`Invalid layer_type "${type}" for unique layer ${u}.`);
        }
        return type === 'mamba'
          ? { v, u, type, slot: numMambaSlots++ }
          : { v, u, type, slot: numAttnSlots++ };
      });

      // Allocate activation & state buffers.
      const xBuf = track(makeStorage(device, 'x', cfg.dModel * 4));
      const xnBuf = track(makeStorage(device, 'xn', cfg.dModel * 4, GPUBufferUsage.COPY_DST));
      const projBuf = track(makeStorage(device, 'mamba-proj', cfg.inProjDim * 4));
      const convOutBuf = track(makeStorage(device, 'mamba-conv-out', cfg.convDim * 4));
      const yGatedBuf = track(makeStorage(device, 'mamba-y-gated', cfg.dInner * 4));
      const yNormBuf = track(makeStorage(device, 'mamba-y-norm', cfg.dInner * 4));
      const qBuf = track(makeStorage(device, 'attn-q', cfg.dModel * 4));
      const kBuf = track(makeStorage(device, 'attn-k', cfg.headDim * 4));
      const vBuf = track(makeStorage(device, 'attn-v', cfg.headDim * 4));
      const attnOutBuf = track(makeStorage(device, 'attn-out', cfg.dModel * 4));
      const routeBuf = track(makeStorage(device, 'moe-route', 16));
      const shGuBuf = track(makeStorage(device, 'shared-gu', 2 * cfg.dShared * 4));
      const shActBuf = track(makeStorage(device, 'shared-act', cfg.dShared * 4));
      const exGuBuf = track(makeStorage(device, 'expert-gu', 2 * cfg.dExp * 4));
      const exActBuf = track(makeStorage(device, 'expert-act', cfg.dExp * 4));
      const logitsBuf = track(makeStorage(device, 'logits', cfg.vocabSize * 4, GPUBufferUsage.COPY_SRC));
      const uProbBuf = track(makeStorage(device, 'u-prob', 4, GPUBufferUsage.COPY_SRC));

      const readbackBytes = cfg.vocabSize * 4 + 4;
      const readbackBuf = track(device.createBuffer({
        label: 'readback',
        size: align4(readbackBytes),
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }));

      // Recurrent Mamba states (zero-initialized by WebGPU spec; cleared on reset()).
      const convStateBuf = track(makeStorage(
        device,
        'conv-state',
        numMambaSlots * cfg.convDim * (cfg.mambaDConv - 1) * 4,
        GPUBufferUsage.COPY_DST,
      ));
      const ssmStateBuf = track(makeStorage(
        device,
        'ssm-state',
        numMambaSlots * cfg.mambaNHeads * cfg.mambaDState * cfg.mambaDHead * 4,
        GPUBufferUsage.COPY_DST,
      ));

      // Attention packed-f16 KV caches (managed separately so growKvCache can swap them).
      const kvSlotBytes = maxCtx * (cfg.headDim / 2) * 4;
      kvKBuf = makeStorage(device, 'kv-k', numAttnSlots * kvSlotBytes, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      kvVBuf = makeStorage(device, 'kv-v', numAttnSlots * kvSlotBytes, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);

      // Step uniform & batched prefill staging buffer.
      const curStepUniform = track(device.createBuffer({
        label: 'step-uniform',
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }));
      const prefillParamsBuf = track(device.createBuffer({
        label: 'prefill-params',
        size: PREFILL_BATCH * 16,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      }));

      // Static parameter uniforms.
      const uEmbed = track(makeUniform(device, 'u-embed', [cfg.vocabSize, cfg.dModel, cfg.dModel / 32, 0]));
      const uNormModel = track(makeUniform(device, 'u-norm-model', [cfg.dModel, { f32: cfg.rmsNormEps }, 0, 0]));
      const uNormInner = track(makeUniform(device, 'u-norm-inner', [cfg.dInner, { f32: cfg.rmsNormEps }, 0, 0]));
      const uRouter = track(makeUniform(device, 'u-router', [cfg.numLocalExperts, cfg.dModel, 0, 0]));
      const uSwigluShared = track(makeUniform(device, 'u-swiglu-sh', [cfg.dShared, 0, 0, 0]));
      const uSwigluExp = track(makeUniform(device, 'u-swiglu-ex', [cfg.dExp, 0, 0, 0]));
      const uUnc = track(makeUniform(device, 'u-unc', [cfg.dModel, 0, 0, 0]));

      const uMvInProj = track(makeUniform(device, 'u-mv-inproj', [cfg.inProjDim, cfg.dModel, cfg.dModel / 32, 0]));
      const uMvOutProj = track(makeUniform(device, 'u-mv-outproj', [cfg.dModel, cfg.dInner, cfg.dInner / 32, 1]));
      const uMvQ = track(makeUniform(device, 'u-mv-q', [cfg.dModel, cfg.dModel, cfg.dModel / 32, 0]));
      const uMvKV = track(makeUniform(device, 'u-mv-kv', [cfg.headDim, cfg.dModel, cfg.dModel / 32, 0]));
      const uMvO = track(makeUniform(device, 'u-mv-o', [cfg.dModel, cfg.dModel, cfg.dModel / 32, 1]));
      const uMvSharedIn = track(makeUniform(device, 'u-mv-shin', [2 * cfg.dShared, cfg.dModel, cfg.dModel / 32, 0]));
      const uMvSharedOut = track(makeUniform(device, 'u-mv-shout', [cfg.dModel, cfg.dShared, cfg.dShared / 32, 1]));
      const uMvMoeIn = track(makeUniform(device, 'u-mv-moein', [2 * cfg.dExp, cfg.dModel, cfg.dModel / 32, 0]));
      const uMvMoeOut = track(makeUniform(device, 'u-mv-moeout', [cfg.dModel, cfg.dExp, cfg.dExp / 32, 1]));
      const uMvLmHead = track(makeUniform(device, 'u-mv-lmhead', [cfg.vocabSize, cfg.dModel, cfg.dModel / 32, 0]));

      const mambaSlotUniforms = Array.from({ length: numMambaSlots }, (_, s) =>
        track(makeUniform(device, `u-mslot-${s}`, [s, cfg.dInner, cfg.convDim, cfg.mambaNHeads])),
      );
      const attnSlotUniforms = Array.from({ length: numAttnSlots }, (_, s) =>
        track(makeUniform(device, `u-aslot-${s}`, [s, cfg.nHead, 0, 0])),
      );

      // Bind group builders.
      const bg = (pipeline, entries, label) => device.createBindGroup({
        label,
        layout: pipeline.getBindGroupLayout(0),
        entries: entries.map((resource, binding) => ({ binding, resource })),
      });
      const bufRes = (buffer, offset, size) => ({ buffer, offset, size });

      // Global shard bind groups.
      const gMeta = shardsMeta.global;
      const gBuf = shardBuffers.get('global');
      const tEmbed = requireTensor(gMeta, 'global', 'embed_tokens', 'q4', { groups: cfg.vocabSize * (cfg.dModel / 32) });
      const tNorm = requireTensor(gMeta, 'global', 'norm', 'f32', cfg.dModel);
      const tUncW = requireTensor(gMeta, 'global', 'uncertainty_weight', 'f32', cfg.dModel);
      const tUncB = requireTensor(gMeta, 'global', 'uncertainty_bias', 'f32', 1);

      const bgEmbed = bg(pipelines.embedQ4, [
        bufRes(gBuf, tEmbed.qsOffset, tEmbed.qsBytes),
        bufRes(gBuf, tEmbed.scalesOffset, tEmbed.scalesBytes),
        { buffer: xBuf },
        { buffer: curStepUniform },
        { buffer: uEmbed },
      ], 'bg-embed');

      const bgFinalNorm = bg(pipelines.rmsnorm, [
        { buffer: xBuf },
        bufRes(gBuf, tNorm.offset, tNorm.bytes),
        { buffer: xnBuf },
        { buffer: uNormModel },
      ], 'bg-final-norm');

      const makeLmHead = (input) => bg(pipelines.q4Matvec, [
        { buffer: input },
        bufRes(gBuf, tEmbed.qsOffset, tEmbed.qsBytes),
        bufRes(gBuf, tEmbed.scalesOffset, tEmbed.scalesBytes),
        { buffer: logitsBuf },
        { buffer: uMvLmHead },
      ], 'bg-lm-head');
      const bgLmHead = makeLmHead(xnBuf);

      const bgUnc = bg(pipelines.uncertainty, [
        { buffer: xnBuf },
        bufRes(gBuf, tUncW.offset, tUncW.bytes),
        bufRes(gBuf, tUncB.offset, tUncB.bytes),
        { buffer: uProbBuf },
        { buffer: uUnc },
      ], 'bg-unc');

      const bgSharedSwiglu = bg(pipelines.swigluSplit, [
        { buffer: shGuBuf },
        { buffer: shActBuf },
        { buffer: uSwigluShared },
      ], 'bg-swiglu-sh');

      const bgMoeSwiglu = bg(pipelines.swigluSplit, [
        { buffer: exGuBuf },
        { buffer: exActBuf },
        { buffer: uSwigluExp },
      ], 'bg-swiglu-ex');

      // Per-unique-layer bind groups & tensor descriptors.
      const uniqueLayers = cfg.layerTypes.map((type, u) => {
        const key = `layer-${u}`;
        const meta = shardsMeta[key];
        const lBuf = shardBuffers.get(key);

        const tInNorm = requireTensor(meta, key, 'input_norm', 'f32', cfg.dModel);
        const tPostNorm = requireTensor(meta, key, 'post_norm', 'f32', cfg.dModel);
        const tRouter = requireTensor(meta, key, 'router', 'f32', cfg.numLocalExperts * cfg.dModel);
        const tMoeIn = requireTensor(meta, key, 'moe_in', 'q4', { groups: cfg.numLocalExperts * 2 * cfg.dExp * (cfg.dModel / 32) });
        const tMoeOut = requireTensor(meta, key, 'moe_out', 'q4', { groups: cfg.numLocalExperts * cfg.dModel * (cfg.dExp / 32) });
        const tShIn = requireTensor(meta, key, 'shared_in', 'q4', { groups: 2 * cfg.dShared * (cfg.dModel / 32) });
        const tShOut = requireTensor(meta, key, 'shared_out', 'q4', { groups: cfg.dModel * (cfg.dShared / 32) });

        const entry = {
          type,
          bgInputNorm: bg(pipelines.rmsnorm, [{ buffer: xBuf }, bufRes(lBuf, tInNorm.offset, tInNorm.bytes), { buffer: xnBuf }, { buffer: uNormModel }], `l${u}-innorm`),
          bgPostNorm: bg(pipelines.rmsnorm, [{ buffer: xBuf }, bufRes(lBuf, tPostNorm.offset, tPostNorm.bytes), { buffer: xnBuf }, { buffer: uNormModel }], `l${u}-postnorm`),
          bgRouter: bg(pipelines.routeTop1, [{ buffer: xnBuf }, bufRes(lBuf, tRouter.offset, tRouter.bytes), { buffer: routeBuf }, { buffer: uRouter }], `l${u}-router`),
          bgSharedIn: bg(pipelines.q4Matvec, [{ buffer: xnBuf }, bufRes(lBuf, tShIn.qsOffset, tShIn.qsBytes), bufRes(lBuf, tShIn.scalesOffset, tShIn.scalesBytes), { buffer: shGuBuf }, { buffer: uMvSharedIn }], `l${u}-shin`),
          bgSharedOut: bg(pipelines.q4Matvec, [{ buffer: shActBuf }, bufRes(lBuf, tShOut.qsOffset, tShOut.qsBytes), bufRes(lBuf, tShOut.scalesOffset, tShOut.scalesBytes), { buffer: xBuf }, { buffer: uMvSharedOut }], `l${u}-shout`),
          bgMoeIn: bg(pipelines.q4MatvecExpert, [{ buffer: xnBuf }, bufRes(lBuf, tMoeIn.qsOffset, tMoeIn.qsBytes), bufRes(lBuf, tMoeIn.scalesOffset, tMoeIn.scalesBytes), { buffer: routeBuf }, { buffer: exGuBuf }, { buffer: uMvMoeIn }], `l${u}-moein`),
          bgMoeOut: bg(pipelines.q4MatvecExpert, [{ buffer: exActBuf }, bufRes(lBuf, tMoeOut.qsOffset, tMoeOut.qsBytes), bufRes(lBuf, tMoeOut.scalesOffset, tMoeOut.scalesBytes), { buffer: routeBuf }, { buffer: xBuf }, { buffer: uMvMoeOut }], `l${u}-moeout`),
        };

        if (type === 'mamba') {
          const tInProj = requireTensor(meta, key, 'in_proj', 'q4', { groups: cfg.inProjDim * (cfg.dModel / 32) });
          const tOutProj = requireTensor(meta, key, 'out_proj', 'q4', { groups: cfg.dModel * (cfg.dInner / 32) });
          const tConvW = requireTensor(meta, key, 'conv_w', 'f32', cfg.convDim * cfg.mambaDConv);
          const tConvB = requireTensor(meta, key, 'conv_b', 'f32', cfg.convDim);
          const tDtBias = requireTensor(meta, key, 'dt_bias', 'f32', cfg.mambaNHeads);
          const tALog = requireTensor(meta, key, 'A_log', 'f32', cfg.mambaNHeads);
          const tD = requireTensor(meta, key, 'D', 'f32', cfg.mambaNHeads);
          const tMNorm = requireTensor(meta, key, 'mamba_norm', 'f32', cfg.dInner);

          entry.bgInProj = bg(pipelines.q4Matvec, [{ buffer: xnBuf }, bufRes(lBuf, tInProj.qsOffset, tInProj.qsBytes), bufRes(lBuf, tInProj.scalesOffset, tInProj.scalesBytes), { buffer: projBuf }, { buffer: uMvInProj }], `l${u}-inproj`);
          entry.bgMambaNorm = bg(pipelines.rmsnorm, [{ buffer: yGatedBuf }, bufRes(lBuf, tMNorm.offset, tMNorm.bytes), { buffer: yNormBuf }, { buffer: uNormInner }], `l${u}-mnorm`);
          entry.bgOutProj = bg(pipelines.q4Matvec, [{ buffer: yNormBuf }, bufRes(lBuf, tOutProj.qsOffset, tOutProj.qsBytes), bufRes(lBuf, tOutProj.scalesOffset, tOutProj.scalesBytes), { buffer: xBuf }, { buffer: uMvOutProj }], `l${u}-outproj`);
          entry.mambaResources = {
            convW: bufRes(lBuf, tConvW.offset, tConvW.bytes),
            convB: bufRes(lBuf, tConvB.offset, tConvB.bytes),
            dtBias: bufRes(lBuf, tDtBias.offset, tDtBias.bytes),
            aLog: bufRes(lBuf, tALog.offset, tALog.bytes),
            dSkip: bufRes(lBuf, tD.offset, tD.bytes),
          };
        } else {
          const tQ = requireTensor(meta, key, 'q_proj', 'q4', { groups: cfg.dModel * (cfg.dModel / 32) });
          const tK = requireTensor(meta, key, 'k_proj', 'q4', { groups: cfg.headDim * (cfg.dModel / 32) });
          const tV = requireTensor(meta, key, 'v_proj', 'q4', { groups: cfg.headDim * (cfg.dModel / 32) });
          const tO = requireTensor(meta, key, 'o_proj', 'q4', { groups: cfg.dModel * (cfg.dModel / 32) });

          entry.bgQProj = bg(pipelines.q4Matvec, [{ buffer: xnBuf }, bufRes(lBuf, tQ.qsOffset, tQ.qsBytes), bufRes(lBuf, tQ.scalesOffset, tQ.scalesBytes), { buffer: qBuf }, { buffer: uMvQ }], `l${u}-q`);
          entry.bgKProj = bg(pipelines.q4Matvec, [{ buffer: xnBuf }, bufRes(lBuf, tK.qsOffset, tK.qsBytes), bufRes(lBuf, tK.scalesOffset, tK.scalesBytes), { buffer: kBuf }, { buffer: uMvKV }], `l${u}-k`);
          entry.bgVProj = bg(pipelines.q4Matvec, [{ buffer: xnBuf }, bufRes(lBuf, tV.qsOffset, tV.qsBytes), bufRes(lBuf, tV.scalesOffset, tV.scalesBytes), { buffer: vBuf }, { buffer: uMvKV }], `l${u}-v`);
          entry.bgOProj = bg(pipelines.q4Matvec, [{ buffer: attnOutBuf }, bufRes(lBuf, tO.qsOffset, tO.qsBytes), bufRes(lBuf, tO.scalesOffset, tO.scalesBytes), { buffer: xBuf }, { buffer: uMvO }], `l${u}-o`);
        }

        return entry;
      });

      // Per-virtual-layer slot bind groups.
      const virtualSteps = schedule.map(({ v, u, type, slot }) => {
        const layer = uniqueLayers[u];
        if (type === 'mamba') {
          const mr = layer.mambaResources;
          return {
            v,
            u,
            type,
            slot,
            layer,
            bgConv: bg(pipelines.conv1dSilu, [
              { buffer: projBuf },
              mr.convW,
              mr.convB,
              { buffer: convStateBuf },
              { buffer: convOutBuf },
              { buffer: mambaSlotUniforms[slot] },
            ], `v${v}-conv`),
            bgSsm: bg(pipelines.mambaSsm, [
              { buffer: projBuf },
              { buffer: convOutBuf },
              mr.dtBias,
              mr.aLog,
              mr.dSkip,
              { buffer: ssmStateBuf },
              { buffer: yGatedBuf },
              { buffer: mambaSlotUniforms[slot] },
            ], `v${v}-ssm`),
          };
        }
        return {
          v,
          u,
          type,
          slot,
          layer,
          bgRopeKv: null,
          bgAttn: null,
        };
      });

      const engine = new Franok1WebGPU({
        config: cfg,
        device,
        ownsDevice: !options.device,
        adapterInfo,
        pipelines,
        ownedBuffers,
        kvKBuf,
        kvVBuf,
        maxCtx,
        numAttnSlots,
        convStateBuf,
        ssmStateBuf,
        qBuf,
        kBuf,
        vBuf,
        attnOutBuf,
        logitsBuf,
        uProbBuf,
        readbackBuf,
        curStepUniform,
        prefillParamsBuf,
        attnSlotUniforms,
        bgEmbed,
        bgFinalNorm,
        xnBuf,
        makeLmHead,
        bgLmHead,
        polish: null,
        bgUnc,
        bgSharedSwiglu,
        bgMoeSwiglu,
        virtualSteps,
        wgInProj: Math.ceil(cfg.inProjDim / 4),
        wgOutProj: Math.ceil(cfg.dModel / 4),
        wgQ: Math.ceil(cfg.dModel / 4),
        wgKV: Math.ceil(cfg.headDim / 4),
        wgO: Math.ceil(cfg.dModel / 4),
        wgSharedIn: Math.ceil((2 * cfg.dShared) / 4),
        wgSharedOut: Math.ceil(cfg.dModel / 4),
        wgMoeIn: Math.ceil((2 * cfg.dExp) / 4),
        wgMoeOut: Math.ceil(cfg.dModel / 4),
        wgLmHead: Math.ceil(cfg.vocabSize / 4),
        wgConv: Math.ceil(cfg.convDim / 64),
        wgSwigluShared: Math.ceil(cfg.dShared / 64),
        wgSwigluExp: Math.ceil(cfg.dExp / 64),
        wgEmbed: cfg.dModel / 32,
      });
      engine._rebuildAttnBindGroups();
      return engine;
    } catch (err) {
      failed = true;
      uploadAbort.abort();
      for (const b of ownedBuffers) b.destroy();
      try { kvKBuf?.destroy(); } catch {}
      try { kvVBuf?.destroy(); } catch {}
      if (!options.device) device.destroy();
      throw err;
    }
  }

  _rebuildAttnBindGroups() {
    const { device, pipelines, qBuf, kBuf, vBuf, kvKBuf, kvVBuf, attnOutBuf, curStepUniform, attnSlotUniforms } = this;
    const mk = (pipeline, entries, label) => device.createBindGroup({
      label,
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((resource, binding) => ({ binding, resource })),
    });
    for (const vs of this.virtualSteps) {
      if (vs.type !== 'attention') continue;
      vs.bgRopeKv = mk(pipelines.mqaRopeKv, [
        { buffer: qBuf },
        { buffer: kBuf },
        { buffer: vBuf },
        { buffer: kvKBuf },
        { buffer: kvVBuf },
        { buffer: curStepUniform },
        { buffer: attnSlotUniforms[vs.slot] },
      ], `v${vs.v}-rope-kv`);
      vs.bgAttn = mk(pipelines.mqaAttn, [
        { buffer: qBuf },
        { buffer: kvKBuf },
        { buffer: kvVBuf },
        { buffer: attnOutBuf },
        { buffer: curStepUniform },
        { buffer: attnSlotUniforms[vs.slot] },
      ], `v${vs.v}-attn`);
    }
  }

  _ensureReady() {
    if (this._disposed) throw new Error('Franok1WebGPU engine has been disposed.');
    if (this._lostError) throw this._lostError;
  }

  get deviceLost() {
    return Boolean(this._lostError);
  }

  _ensureCapacity(neededPos) {
    if (neededPos <= this.maxCtx) return;
    const limit = this.config.maxPositionEmbeddings;
    if (neededPos > limit) {
      throw new Error(`Context length ${neededPos} exceeds maximum ${limit} tokens.`);
    }
    let nextMaxCtx = this.maxCtx;
    while (nextMaxCtx < neededPos) nextMaxCtx = Math.min(limit, nextMaxCtx * 2);

    const wordsPerPos = this.config.headDim / 2;
    const bytesPerPos = wordsPerPos * 4;
    const oldMaxCtx = this.maxCtx;
    const newK = makeStorage(this.device, 'kv-k', this.numAttnSlots * nextMaxCtx * bytesPerPos, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    const newV = makeStorage(this.device, 'kv-v', this.numAttnSlots * nextMaxCtx * bytesPerPos, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);

    if (this.pos > 0) {
      const enc = this.device.createCommandEncoder({ label: 'kv-grow' });
      const copyBytes = this.pos * bytesPerPos;
      for (let s = 0; s < this.numAttnSlots; s++) {
        enc.copyBufferToBuffer(this.kvKBuf, s * oldMaxCtx * bytesPerPos, newK, s * nextMaxCtx * bytesPerPos, copyBytes);
        enc.copyBufferToBuffer(this.kvVBuf, s * oldMaxCtx * bytesPerPos, newV, s * nextMaxCtx * bytesPerPos, copyBytes);
      }
      this.device.queue.submit([enc.finish()]);
    }

    const oldK = this.kvKBuf;
    const oldV = this.kvVBuf;
    this.kvKBuf = newK;
    this.kvVBuf = newV;
    this.maxCtx = nextMaxCtx;
    this._rebuildAttnBindGroups();
    oldK.destroy();
    oldV.destroy();
  }

  reset() {
    this._ensureReady();
    if (this._busy) throw new Error('Cannot reset while an inference step is in flight.');
    const enc = this.device.createCommandEncoder({ label: 'reset-state' });
    enc.clearBuffer(this.convStateBuf);
    enc.clearBuffer(this.ssmStateBuf);
    this.device.queue.submit([enc.finish()]);
    this.pos = 0;
  }

  async mountPolish(manifest, bytes) {
    this._ensureReady();
    if (this.config.dModel !== POLISH_D || this._busy || this.polish) {
      throw new Error('Cannot mount Polish on this engine.');
    }
    const buffers = [];
    const device = this.device;
    const filters = ['validation', 'out-of-memory', 'internal'];
    for (const filter of filters) device.pushErrorScope(filter);
    let polish;
    let failure;
    try {
      polish = await createPolishPass(device, manifest, bytes, this.xnBuf, (b) => { buffers.push(b); return b; });
      polish.bgLmHead = this.makeLmHead(polish.output);
    } catch (error) {
      failure = error;
    } finally {
      const errors = await Promise.allSettled(filters.map(() => device.popErrorScope()));
      failure ??= errors.flatMap((r) => r.status === 'fulfilled' ? [r.value] : [r.reason]).find(Boolean);
      if (failure || this._disposed) for (const buffer of buffers) buffer.destroy();
    }
    if (failure) throw new Error(`Polish GPU setup failed: ${failure.message || failure}`);
    this._ensureReady();
    this.ownedBuffers.push(...buffers);
    this.polish = polish;
  }

  _encodeHeads(pass, usePolish) {
    const polish = usePolish ? this.polish : null;
    if (polish) polish.encode(pass);
    pass.setPipeline(this.pipelines.q4Matvec);
    pass.setBindGroup(0, polish?.bgLmHead ?? this.bgLmHead);
    pass.dispatchWorkgroups(this.wgLmHead);

    pass.setPipeline(this.pipelines.uncertainty);
    pass.setBindGroup(0, this.bgUnc);
    pass.dispatchWorkgroups(1);
  }

  _encodeTokenPasses(encoder, needLogits, usePolish) {
    const p = this.pipelines;
    const pass = encoder.beginComputePass();

    // 1. Token embedding lookup
    pass.setPipeline(p.embedQ4);
    pass.setBindGroup(0, this.bgEmbed);
    pass.dispatchWorkgroups(this.wgEmbed);

    // 2. 16 virtual layers (12 Mamba-2 + 4 MQA + shared & top-1 MoE SwiGLU)
    for (let i = 0; i < this.virtualSteps.length; i++) {
      const vs = this.virtualSteps[i];
      const L = vs.layer;

      pass.setPipeline(p.rmsnorm);
      pass.setBindGroup(0, L.bgInputNorm);
      pass.dispatchWorkgroups(1);

      if (vs.type === 'mamba') {
        pass.setPipeline(p.q4Matvec);
        pass.setBindGroup(0, L.bgInProj);
        pass.dispatchWorkgroups(this.wgInProj);

        pass.setPipeline(p.conv1dSilu);
        pass.setBindGroup(0, vs.bgConv);
        pass.dispatchWorkgroups(this.wgConv);

        pass.setPipeline(p.mambaSsm);
        pass.setBindGroup(0, vs.bgSsm);
        pass.dispatchWorkgroups(this.config.mambaNHeads);

        pass.setPipeline(p.rmsnorm);
        pass.setBindGroup(0, L.bgMambaNorm);
        pass.dispatchWorkgroups(1);

        pass.setPipeline(p.q4Matvec);
        pass.setBindGroup(0, L.bgOutProj);
        pass.dispatchWorkgroups(this.wgOutProj);
      } else {
        pass.setPipeline(p.q4Matvec);
        pass.setBindGroup(0, L.bgQProj);
        pass.dispatchWorkgroups(this.wgQ);

        pass.setBindGroup(0, L.bgKProj);
        pass.dispatchWorkgroups(this.wgKV);

        pass.setBindGroup(0, L.bgVProj);
        pass.dispatchWorkgroups(this.wgKV);

        pass.setPipeline(p.mqaRopeKv);
        pass.setBindGroup(0, vs.bgRopeKv);
        pass.dispatchWorkgroups(this.config.nHead + 1);

        pass.setPipeline(p.mqaAttn);
        pass.setBindGroup(0, vs.bgAttn);
        pass.dispatchWorkgroups(this.config.nHead);

        pass.setPipeline(p.q4Matvec);
        pass.setBindGroup(0, L.bgOProj);
        pass.dispatchWorkgroups(this.wgO);
      }

      // Post-mixer norm + router + shared SwiGLU + top-1 routed SwiGLU
      pass.setPipeline(p.rmsnorm);
      pass.setBindGroup(0, L.bgPostNorm);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(p.routeTop1);
      pass.setBindGroup(0, L.bgRouter);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(p.q4Matvec);
      pass.setBindGroup(0, L.bgSharedIn);
      pass.dispatchWorkgroups(this.wgSharedIn);

      pass.setPipeline(p.swigluSplit);
      pass.setBindGroup(0, this.bgSharedSwiglu);
      pass.dispatchWorkgroups(this.wgSwigluShared);

      pass.setPipeline(p.q4Matvec);
      pass.setBindGroup(0, L.bgSharedOut);
      pass.dispatchWorkgroups(this.wgSharedOut);

      pass.setPipeline(p.q4MatvecExpert);
      pass.setBindGroup(0, L.bgMoeIn);
      pass.dispatchWorkgroups(this.wgMoeIn);

      pass.setPipeline(p.swigluSplit);
      pass.setBindGroup(0, this.bgMoeSwiglu);
      pass.dispatchWorkgroups(this.wgSwigluExp);

      pass.setPipeline(p.q4MatvecExpert);
      pass.setBindGroup(0, L.bgMoeOut);
      pass.dispatchWorkgroups(this.wgMoeOut);
    }

    // Polish changes only the tied head input; uncertainty still reads xnBuf.
    if (needLogits) {
      pass.setPipeline(p.rmsnorm);
      pass.setBindGroup(0, this.bgFinalNorm);
      pass.dispatchWorkgroups(1);
      this._encodeHeads(pass, usePolish);
    }

    pass.end();
  }

  async _runBatch(tokenIds, needLogits, usePolish) {
    const count = tokenIds.length;
    if (count === 0) return null;
    if (count > PREFILL_BATCH) throw new Error(`Batch size ${count} exceeds ${PREFILL_BATCH}.`);
    this._ensureReady();
    if (this._busy) throw new Error('Another inference step is already running.');
    this._busy = true;

    try {
      this._ensureCapacity(this.pos + count);
      const dv = this._stepBatchView;
      const startPos = this.pos;
      const vocab = this.config.vocabSize;
      for (let i = 0; i < count; i++) {
        const tok = tokenIds[i];
        if (!Number.isInteger(tok) || tok < 0 || tok >= vocab) {
          throw new Error(`Invalid token id ${tok} (vocab_size=${vocab}).`);
        }
        const off = i * 16;
        dv.setUint32(off, tok >>> 0, true);
        dv.setUint32(off + 4, (startPos + i) >>> 0, true);
        dv.setUint32(off + 8, this.maxCtx >>> 0, true);
        dv.setFloat32(off + 12, this.config.ropeTheta, true);
      }

      this.device.queue.writeBuffer(this.prefillParamsBuf, 0, this._stepBatchData, 0, count * 16);
      const encoder = this.device.createCommandEncoder({ label: count > 1 ? 'prefill-batch' : 'decode-step' });
      for (let i = 0; i < count; i++) {
        encoder.copyBufferToBuffer(this.prefillParamsBuf, i * 16, this.curStepUniform, 0, 16);
        this._encodeTokenPasses(encoder, needLogits && i === count - 1, usePolish);
      }

      if (needLogits) {
        encoder.copyBufferToBuffer(this.logitsBuf, 0, this.readbackBuf, 0, vocab * 4);
        encoder.copyBufferToBuffer(this.uProbBuf, 0, this.readbackBuf, vocab * 4, 4);
      }

      this.device.queue.submit([encoder.finish()]);
      this.pos += count;

      if (!needLogits) {
        await this.device.queue.onSubmittedWorkDone();
        this._ensureReady();
        return null;
      }

      await this.readbackBuf.mapAsync(GPUMapMode.READ);
      try {
        this._ensureReady();
        const mapped = this.readbackBuf.getMappedRange();
        const logits = new Float32Array(vocab);
        logits.set(new Float32Array(mapped, 0, vocab));
        const uncertainty = new DataView(mapped).getFloat32(vocab * 4, true);
        return { logits, uncertainty };
      } finally {
        this.readbackBuf.unmap();
      }
    } catch (error) {
      // Map/readback can reject as the device is being lost. Scheduler-facing
      // callers need the stable error code to recreate the engine on next use.
      throw this._lostError || error;
    } finally {
      this._busy = false;
    }
  }

  async step(tokenId, needLogits = true, usePolish = true) {
    return this._runBatch([tokenId], Boolean(needLogits), usePolish);
  }

  async prefill(tokenIds, needLogits = true, onChunk = null, usePolish = true) {
    if (!tokenIds || tokenIds.length === 0) return null;
    this._ensureReady();
    this._ensureCapacity(this.pos + tokenIds.length);
    let result = null;
    const total = tokenIds.length;
    for (let at = 0; at < total; at += PREFILL_BATCH) {
      const end = Math.min(at + PREFILL_BATCH, total);
      const isLast = end === total;
      const slice = Array.isArray(tokenIds) ? tokenIds.slice(at, end) : Array.from(tokenIds.subarray(at, end));
      result = await this._runBatch(slice, Boolean(needLogits) && isLast, usePolish);
      if (onChunk) {
        const keepGoing = await onChunk(end, total);
        if (keepGoing === false) break;
      }
    }
    return result;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    for (const b of this.ownedBuffers) {
      try { b.destroy(); } catch {}
    }
    this.ownedBuffers.length = 0;
    try { this.kvKBuf?.destroy(); } catch {}
    try { this.kvVBuf?.destroy(); } catch {}
    if (this.ownsDevice) {
      try { this.device?.destroy(); } catch {}
    }
  }
}

export { PREFILL_BATCH, DEFAULT_MAX_CTX, F16_MAX };
