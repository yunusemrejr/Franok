// Incremental Franok decoder over runtime/echo.c. One engine holds one live session state;
// snapshot() and restore() move it in and out of memory as plain bytes.
const FORMATS = new Set(['franok-echo-v1', 'franok-echo-v2', 'franok-echo-v3', 'franok-echo-v4']);
const BITS = { q4: 4, q8: 8, f16: 32, f32: 32 };
const HALF = new Float32Array(65536);
const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
for (let i = 0; i < HALF.length; i++) {
  const sign = i & 0x8000 ? -1 : 1, exp = (i >>> 10) & 31, frac = i & 1023;
  HALF[i] = exp === 31 ? (frac ? NaN : sign * Infinity) : exp === 0 ? sign * frac * 2 ** -24 : sign * (1 + frac / 1024) * 2 ** (exp - 15);
}
const MAGIC = 0x31434546;
const SNAPSHOT_VERSION = 2;
const SNAPSHOT_V3 = 3;
const HEADER = 32;
const HEADER_V3 = 40;
export const PLAN_CLASSES = Object.freeze({
  intent: Object.freeze(['chat', 'identity', 'fact', 'explain', 'howto', 'math', 'code', 'write', 'transform', 'advice', 'recall', 'other']),
  decision: Object.freeze(['answer', 'compute', 'recall', 'clarify', 'decline', 'language', 'chart', 'design', 'convert', 'timer']),
  format: Object.freeze(['line', 'paragraph', 'steps', 'list', 'code', 'value']),
  length: Object.freeze(['brief', 'short', 'medium', 'long']),
  tone: Object.freeze(['warm', 'cool', 'earth', 'night', 'vivid', 'soft']),
  pick: Object.freeze(['none', 'label', 'value', 'topic']),
});
const PLAN_HEADS = Object.keys(PLAN_CLASSES).filter((head) => head !== 'pick');
const HELM_HEADS = ['intent', 'decision', 'format', 'length', 'tone', 'level', 'reasoning'];
const PLAN_CLASS_COUNTS = new Map(PLAN_HEADS.map((head) => [head, PLAN_CLASSES[head].length]));
const MAX_PLAN_HEADS = 8, MAX_PLAN_CLASSES = 64, PICK_CAP = 1024;
const PLAN_TENSORS = { head: 3, sense: 3 + 2 * MAX_PLAN_HEADS };
PLAN_TENSORS.pick = PLAN_TENSORS.sense + 4;
PLAN_TENSORS.steer = PLAN_TENSORS.pick + 3;
PLAN_TENSORS.gate = PLAN_TENSORS.steer + 64;
PLAN_TENSORS.mode = PLAN_TENSORS.gate + 64;

export function checkPlanForce(force = {}, sizes = PLAN_CLASS_COUNTS) {
  if (!force || typeof force !== 'object' || Array.isArray(force)) throw Error('Plan force must be an object.');
  for (const [head, index] of Object.entries(force)) {
    if (!sizes.has(head) || !Number.isInteger(index) || index < 0 || index >= sizes.get(head))
      throw Error('Invalid forced Plan class for ' + head + '.');
  }
  return force;
}
const CONFIG = {
  vocab: 0, width: 1, layers: 2, ffn: 3, g_heads: 4, g_dim: 5, s_heads: 6, s_kv_heads: 7, s_dim: 8, window: 9,
  echo_heads: 10, echo_dim: 11, orders: 12, matches: 13, buckets: 14, echo_cap: 15, body: 16, embed: 17, order: 18,
  planFrom: 22, plan_width: 23, sense_width: 24, sense_tokens: 25, plan_pick: 26,
  sink_tokens: 27, vault_heads: 28, vault_kv_heads: 29, vault_dim: 30, vault_chunk: 31, vault_topk: 32,
  lora_adapters: 33, lora_rank: 34, lora_alpha_x100: 35, helm: 36,
};
const SLOTS = {
  norm1: 0, norm2: 1, 'ffn.up': 2, 'ffn.down': 3, in: 4, out: 5, ba: 6, conv: 7, a_log: 8, dt_bias: 9, norm: 10, qnorm: 10,
  knorm: 11, 'e.norm': 12, 'e.in': 13, 'e.qnorm': 14, 'e.knorm': 15, 'e.slot_bias': 16, 'e.dist_bias': 17,
  'e.null_bias': 18, 'e.out': 19,
  'vault.norm': 20, 'vault.q_proj': 21, 'vault.kv_proj': 22, 'vault.sal_proj': 23, 'vault.qnorm': 24, 'vault.knorm': 25,
  'vault.null_bias': 26, 'vault.gist_bias': 27, 'vault.out': 28,
  'lora.up_A': 29, 'lora.up_B': 30, 'lora.down_A': 31, 'lora.down_B': 32,
};
const PER_LAYER = 33;
const MAX_ECHO_CAP = 1 << 20;
const MAX_CTRL_RECENT = 4096;
const LORA_ROLE_MAP = { general: 0, reason: 1, memory: 2, turkish: 3 };
const GROUP_BYTES = { q4: 20, q8: 36 };
const LAYER_TENSORS = {
  G: ['g.in', 'g.out', 'g.ba', 'g.conv', 'g.a_log', 'g.dt_bias', 'g.norm'],
  S: ['s.in', 's.out', 's.qnorm', 's.knorm'],
  E: ['e.norm', 'e.in', 'e.out', 'e.qnorm', 'e.knorm', 'e.slot_bias', 'e.dist_bias', 'e.null_bias'],
  V: ['vault.norm', 'vault.q_proj', 'vault.kv_proj', 'vault.sal_proj', 'vault.qnorm', 'vault.knorm', 'vault.null_bias', 'vault.gist_bias', 'vault.out'],
  L: ['lora.up_A', 'lora.up_B', 'lora.down_A', 'lora.down_B'],
};
const ECHO_FIELDS = { n: 0, slot: 1, position: 17, weight: 33, nullWeight: 49 };

export const parameterCount = (manifest) =>
  Object.values(manifest.tensors).reduce((n, t) => n + t.shape.reduce((a, b) => a * b, 1), 0);

class Engine {
  constructor(instance, memory, manifest, bytes, options) {
    if (!FORMATS.has(manifest.format)) throw Error('Unsupported model format ' + manifest.format + '.');
    if (!Object.hasOwn(BITS, manifest.weights) || !Object.hasOwn(BITS, manifest.embed)) throw Error('Unknown weight format.');
    if (bytes.byteLength !== manifest.bytes) throw Error('Incomplete model file.');
    const w = (this.w = memory ? { ...instance.exports, memory } : instance.exports);
    const legacy = manifest.format === 'franok-echo-v1';
    const raw = legacy ? { ...manifest.config, plan_layer: -1, plan_pick: 0, sense_width: 0 } : manifest.config;
    const c = (this.c = {
      sink_tokens: 0, vault_layers: [], vault_heads: 4, vault_kv_heads: 2, vault_dim: 64, vault_chunk: 32, vault_topk: 8,
      lora_adapters: 0, lora_rank: 16, lora_alpha: 16.0, lora_names: [],
      ...raw,
    });
    if (!Number.isInteger(c.layers) || c.layers < 1 || c.layers > 64) throw Error('Invalid layer count.');
    if (!Number.isInteger(c.plan_layer) || c.plan_layer < -1 || (c.plan_layer >= 0 && c.plan_layer >= c.layers - 1)) throw Error('Invalid Plan layer.');
    const dimension = (n) => Number.isInteger(n) && n >= 1 && n <= 65536;
    if (!legacy && (!dimension(c.plan_width) || c.plan_width % 4 || !Array.isArray(c.plan_heads) ||
        c.plan_heads.length < 1 || c.plan_heads.length > MAX_PLAN_HEADS ||
        [...c.plan_heads].some((n) => !dimension(n) || n > MAX_PLAN_CLASSES) ||
        c.plan_heads.reduce((sum, n) => sum + n, 0) > MAX_PLAN_CLASSES))
      throw Error('Invalid Plan dimensions.');
    if (!Number.isInteger(c.plan_pick) || c.plan_pick < 0 || c.plan_pick > MAX_PLAN_CLASSES || (c.plan_pick && c.plan_layer < 0))
      throw Error('Invalid Pick dimensions.');
    if ((!legacy && !dimension(c.sense_tokens)) || (c.sense_width !== 0 && !dimension(c.sense_width)))
      throw Error('Invalid Sense dimensions.');
    if (!legacy && (!w.circuit_tensors || !w.sense || !w.plan_sizes || !w.plan_info || !w.pick_info))
      throw Error('This runtime does not support this Franok Echo v2 manifest.');
    if (!Number.isInteger(c.sink_tokens) || c.sink_tokens < 0) throw Error('Invalid sink_tokens.');
    if (!Array.isArray(c.vault_layers) || c.vault_layers.some((l) => !Number.isInteger(l) || l < 0 || l >= c.layers))
      throw Error('Invalid vault_layers.');
    this.hasVault = c.vault_layers.length > 0;
    if (this.hasVault && (!dimension(c.vault_heads) || !dimension(c.vault_kv_heads) || c.vault_heads % c.vault_kv_heads ||
        !dimension(c.vault_dim) || c.vault_dim % 4 || !dimension(c.vault_chunk) || !dimension(c.vault_topk) || c.vault_topk > 32))
      throw Error('Invalid Vault dimensions.');
    if (!Number.isInteger(c.lora_adapters) || c.lora_adapters < 0 || c.lora_adapters > 16)
      throw Error('Invalid lora_adapters.');
    this.hasLora = c.lora_adapters > 0;
    if (this.hasLora && (!dimension(c.lora_rank) || !(typeof c.lora_alpha === 'number' && c.lora_alpha > 0)))
      throw Error('Invalid LoRA dimensions.');
    if ((manifest.format === 'franok-echo-v3' || this.hasVault || this.hasLora || c.sink_tokens > 0) &&
        (!w.vault_ptr || !w.lora_weights_ptr || !w.ctrl_sample))
      throw Error('This runtime does not support this Franok Echo v3 manifest.');
    this.hasPlan = c.plan_layer >= 0;
    this.hasHelm = !!c.helm && typeof c.helm === 'object';
    const extraHeads = this.hasPlan && c.plan_heads.length > PLAN_HEADS.length ? Object.keys(manifest.tensors)
      .map((name) => /^plan\.([a-z][a-z0-9_]*)\.bias$/.exec(name)?.[1])
      .filter((name) => name && !Object.hasOwn(PLAN_CLASSES, name) && !['forced', 'register', 'active'].includes(name))
      .sort((a, b) => manifest.tensors[`plan.${a}.bias`].offset - manifest.tensors[`plan.${b}.bias`].offset) : [];
    if (this.hasHelm) {
      const turnHeads = c.helm.turn_heads;
      if (!turnHeads || typeof turnHeads !== 'object' || Array.isArray(turnHeads)) throw Error('Invalid Helm turn_heads.');
      const missing = HELM_HEADS.filter((head) => !Object.hasOwn(turnHeads, head));
      const unknown = Object.keys(turnHeads).filter((head) => !HELM_HEADS.includes(head));
      if (missing.length || unknown.length) throw Error(`Invalid Helm turn_heads: missing [${missing.join(', ')}], unknown [${unknown.join(', ')}].`);
      for (const head of HELM_HEADS) {
        if (!Array.isArray(turnHeads[head]) || !turnHeads[head].length || turnHeads[head].some(v => typeof v !== 'string' || !v.trim()))
          throw Error('Invalid Helm turn_heads.' + head + ': expected a non-empty array of non-empty strings.');
      }
      if (!Array.isArray(c.helm.mode) || !c.helm.mode.length || c.helm.mode.some(v => typeof v !== 'string' || !v.trim()))
        throw Error('Invalid Helm mode: expected a non-empty array of non-empty strings.');
      const maxSlot = PLAN_TENSORS.mode + 2;
      if (typeof w.circuit_capacity !== 'function' || w.circuit_capacity() <= maxSlot)
        throw Error('This runtime is incompatible with v4 Helm circuit slots.');
    }
    const heads = this.hasHelm ? HELM_HEADS : [...PLAN_HEADS, ...extraHeads];
    if (this.hasPlan && heads.length < c.plan_heads.length) throw Error('Model file lacks names for its Plan heads.');
    this.planSizes = new Map(this.hasPlan ? (this.hasHelm ? heads.map((h) => [h, c.helm.turn_heads[h].length]).concat([['mode', c.helm.mode.length]]) : c.plan_heads.map((n, i) => [heads[i], n])) : []);
    this.planNames = [...this.planSizes.keys()];
    if (this.hasHelm && (heads.length !== 7 || this.planSizes.get('mode') !== 4 || [...this.planSizes.values()].some(n => !Number.isInteger(n) || n < 1) || [...this.planSizes.values()].reduce((a,b) => a+b, 0) > MAX_PLAN_CLASSES)) throw Error('Invalid Helm dimensions.');
    this.planSize = [...this.planSizes.values()].reduce((sum, n) => sum + n, 0);
    this.senseWidth = c.sense_width;
    this.vocab = c.vocab;
    this.window = c.window;
    this.cap = c.echo_cap;
    this.hash = parseInt(manifest.sha256.slice(0, 8), 16) >>> 0;
    this.info = {
      format: manifest.weights,
      embed: manifest.embed,
      relaxed: w.relaxed() === 1,
      params: parameterCount(manifest),
      bytes: manifest.bytes,
      config: c,
      threads: 1,
    };
    this.block = Math.max(1, Math.min(w.block_max(), options.block ?? w.block_max()));
    this.helpers = [];
    this.view();
    this.configure(manifest);
    const align = (n, size) => Math.ceil(n / size) * size;
    const base = align(Number(w.__heap_base.value), 16);
    const source = bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const compact = manifest.weights === 'f16' || Object.values(manifest.tensors).some(t => t.type === 'f16');
    let endWeights = compact ? base : base + bytes.byteLength;
    this.widened = new Map();
    if (compact) for (const [name, t] of Object.entries(manifest.tensors)) {
      if (!Array.isArray(t.shape) || !Number.isSafeInteger(t.offset) || t.offset < 0 || t.offset % 16 ||
          !Number.isSafeInteger(t.bytes) || t.bytes <= 0 || t.offset + t.bytes > source.byteLength)
        throw Error('Invalid tensor ' + name + '.');
      const n = t.shape.reduce((a, b) => a * b, 1);
      if (t.type === 'f16' && (!Number.isSafeInteger(n) || n < 1 || t.bytes !== n * 2))
        throw Error('Invalid f16 tensor ' + name + '.');
      endWeights = align(endWeights, 16);
      this.widened.set(name, endWeights);
      endWeights += t.type === 'f16' ? n * 4 : t.bytes;
      if (!Number.isSafeInteger(endWeights) || endWeights > 0xffffffff) throw Error('Model tensors exceed WASM memory.');
    }
    this.ensure(endWeights);
    if (!compact) this.u8.set(source, base);
    else for (const [name, dest] of this.widened) {
      const t = manifest.tensors[name];
      if (t.type !== 'f16') { this.u8.set(source.subarray(t.offset, t.offset + t.bytes), dest); continue; }
      const n = t.bytes / 2, byteOffset = source.byteOffset + t.offset;
      const out = new Float32Array(w.memory.buffer, dest, n);
      if (LITTLE_ENDIAN && (byteOffset & 1) === 0) {
        const input = new Uint16Array(source.buffer, byteOffset, n);
        for (let i = 0; i < n; i++) out[i] = HALF[input[i]];
      } else {
        const input = new DataView(source.buffer, byteOffset, t.bytes);
        for (let i = 0; i < n; i++) out[i] = HALF[input.getUint16(i * 2, true)];
      }
    }
    this.bindTensors(manifest, base);
    const end = w.setup(align(endWeights, 64)) >>> 0;
    if (!end) throw Error('Invalid runtime Plan dimensions.');
    this.ensure(end);
    w.reset();
    this.kvBytes = w.kv_bytes_per_position();
    this.echoed = this.kvBytes > 0;
    this.ensure(this.kvEnd(1024));
  }
  view() {
    const buffer = this.w.memory.buffer;
    this.u8 = new Uint8Array(buffer);
    this.u32 = new Uint32Array(buffer);
    this.f32 = new Float32Array(buffer);
  }
  kvEnd(positions) {
    return this.w.kv_end(positions) >>> 0;
  }
  ensure(end) {
    const missing = end - this.w.memory.buffer.byteLength;
    if (missing <= 0) return;
    this.w.memory.grow(Math.ceil(missing / 65536));
    this.view();
  }
  configure(manifest) {
    const { w, c } = this;
    const cfg = new Uint32Array(w.memory.buffer, w.config(), w.logits_ptr ? 48 : 32);
    for (const [key, at] of Object.entries(CONFIG)) if (key in c) cfg[at] = c[key];
    const echoes = c.echo_layers.length > 0;
    cfg[CONFIG.orders] = echoes ? c.orders.length : 0;
    cfg[CONFIG.body] = BITS[manifest.weights];
    cfg[CONFIG.embed] = BITS[manifest.embed];
    cfg[CONFIG.planFrom] = c.plan_layer + 1;
    cfg[CONFIG.helm] = this.hasHelm ? 1 : 0;
    cfg[CONFIG.sink_tokens] = c.sink_tokens;
    cfg[CONFIG.vault_heads] = c.vault_heads;
    cfg[CONFIG.vault_kv_heads] = c.vault_kv_heads;
    cfg[CONFIG.vault_dim] = c.vault_dim;
    cfg[CONFIG.vault_chunk] = c.vault_chunk;
    cfg[CONFIG.vault_topk] = c.vault_topk;
    cfg[CONFIG.lora_adapters] = c.lora_adapters;
    cfg[CONFIG.lora_rank] = c.lora_rank;
    cfg[CONFIG.lora_alpha_x100] = Math.round(c.lora_alpha * 100);
    if (this.hasLora && w.lora_roles_ptr) {
      const roles = new Uint8Array(w.memory.buffer, w.lora_roles_ptr(), 16);
      const names = c.lora_names?.length ? c.lora_names : ['general', 'reason', 'memory', 'turkish'];
      roles.fill(255);
      for (let i = 0; i < c.lora_adapters; i++) {
        const name = names[i] ?? `adapter_${i}`;
        roles[i] = Object.hasOwn(LORA_ROLE_MAP, name) ? LORA_ROLE_MAP[name] : 255;
      }
    }
    if (this.hasPlan) new Uint32Array(w.memory.buffer, w.plan_sizes(), MAX_PLAN_HEADS).set([...this.planSizes.values()]);
    if (!(c.echo_cap >= 1 && c.echo_cap <= MAX_ECHO_CAP)) throw Error('Echo capacity outside 1..' + MAX_ECHO_CAP + '.');
    if (c.orders.length > 4 || c.orders.length * c.matches > 16) throw Error('Too many Echo orders.');
    c.orders.forEach((n, i) => (cfg[CONFIG.order + i] = n));
    const kinds = new Uint8Array(w.memory.buffer, w.kinds(), 64);
    [...c.kinds].forEach((k, i) => (kinds[i] = (k === 'S' ? 1 : 0) | (c.echo_layers.includes(i) ? 2 : 0) | (c.vault_layers.includes(i) ? 4 : 0)));
    const freq = new Float64Array(w.memory.buffer, w.frequencies(), 128);
    for (let j = 0; j < c.s_dim / 2; j++) freq[j] = 10000 ** ((-2 * j) / c.s_dim);
  }
  bindTensors(manifest, base) {
    const { w, c } = this;
    const stride = w.logits_ptr ? PER_LAYER : 20;
    const table = new Uint32Array(w.memory.buffer, w.tensors(), c.layers * stride + 2);
    const at = (name, shape) => {
      const t = manifest.tensors[name];
      if (!t || !Number.isSafeInteger(t.offset) || t.offset < 0 || t.offset % 16 ||
          !Number.isSafeInteger(t.bytes) || t.bytes <= 0 || t.offset + t.bytes > manifest.bytes)
        throw Error('Model file has missing or invalid tensor ' + name + '.');
      if (shape && (!['f32', 'f16'].includes(t.type) || t.bytes !== (t.type === 'f16' ? 2 : 4) * shape.reduce((n, d) => n * d, 1) ||
          t.shape.length !== shape.length || shape.some((d, i) => t.shape[i] !== d)))
        throw Error('Tensor ' + name + ' must be f32 with shape ' + shape.join(' × ') + '.');
      return this.widened.get(name) ?? base + t.offset;
    };
    // The kernels work on tiles of 4 rows and groups of 32 columns; a matrix that is not a multiple would read past its end.
    for (const [name, t] of Object.entries(manifest.tensors)) {
      if (!(t.type in GROUP_BYTES)) continue;
      const [rows, cols] = t.shape;
      if (t.shape.length !== 2 || rows % 4 || cols % 32 || t.bytes < (rows * cols / 32) * GROUP_BYTES[t.type])
        throw Error('Tensor ' + name + ' has a shape the runtime cannot read (rows must be a multiple of 4, columns of 32).');
    }
    table[c.layers * stride] = at('embed');
    table[c.layers * stride + 1] = at('norm');
    for (let l = 0; l < c.layers; l++) {
      const names = ['norm1', 'norm2', 'ffn.up', 'ffn.down', ...LAYER_TENSORS[c.kinds[l]]];
      if (c.echo_layers.includes(l)) names.push(...LAYER_TENSORS.E);
      if (c.vault_layers.includes(l)) names.push(...LAYER_TENSORS.V);
      if (this.hasLora) names.push(...LAYER_TENSORS.L);
      for (const name of names) {
        table[l * stride + SLOTS[/^[gs]\./.test(name) ? name.slice(2) : name]] = at('blocks.' + l + '.' + name);
      }
    }
    if (this.hasPlan || this.senseWidth) {
      const { head: headAt, sense, pick, steer } = PLAN_TENSORS;
      const circuits = new Uint32Array(w.memory.buffer, w.circuit_tensors(), this.hasHelm ? PLAN_TENSORS.mode + 3 : steer + c.layers);
      const d = c.width;
      if ((this.hasPlan || this.senseWidth) && (!Number.isInteger(d) || d <= 0 || d % 4)) throw Error('Invalid circuit input width.');
      if (this.hasPlan) {
        const prefix = this.hasHelm ? 'helm.' : 'plan.';
        circuits[0] = at(prefix + 'norm_a.weight', [d]);
        circuits[1] = at(prefix + 'norm_m.weight', [d]);
        circuits[2] = at(prefix + 'trunk.weight', [c.plan_width, 2 * d]);
        let offset = headAt;
        for (const [head, n] of this.planSizes) {
          if (head === 'mode') continue;
          circuits[offset++] = at(prefix + head + '.weight', [n, c.plan_width]);
          circuits[offset++] = at(prefix + head + '.bias', [n]);
        }
        for (let l = c.plan_layer + 1; l < c.layers; l++) circuits[steer + l] = at(prefix + 'steer.' + l + '.weight', [d, this.planSize]);
        if (this.hasHelm) {
          const mode = PLAN_TENSORS.mode;
          circuits[mode] = at('helm.mode_norm.weight', [d]);
          circuits[mode + 1] = at('helm.mode.weight', [this.planSizes.get('mode'), d]);
          circuits[mode + 2] = at('helm.mode.bias', [this.planSizes.get('mode')]);
          if (c.helm.gate) for (let l = c.plan_layer + 1; l < c.layers; l++) circuits[PLAN_TENSORS.gate + l] = at('helm.gate.' + l + '.weight', [c.ffn, this.planSize]);
        }
        if (c.plan_pick) {
          circuits[pick] = at(prefix + 'pick_norm.weight', [d]);
          circuits[pick + 1] = at(prefix + 'pick.weight', [c.plan_pick, d]);
          circuits[pick + 2] = at(prefix + 'pick.bias', [c.plan_pick]);
        }
      }
      if (this.senseWidth) {
        circuits[sense] = at('sense.salience', [c.vocab]);
        circuits[sense + 1] = at('sense.project.weight', [c.sense_width, d]);
        circuits[sense + 2] = at('sense.lang.weight', [2, d]);
        circuits[sense + 3] = at('sense.lang.bias', [2]);
      }
    }
  }
  get position() {
    return this.w.position();
  }
  reset() {
    this.w.reset();
  }
  step(id, wantLogits = true) {
    if (!Number.isInteger(id) || id < 0 || id >= this.vocab) throw Error('Token outside the vocabulary: ' + id);
    if (this.echoed || this.hasVault) this.ensure(this.kvEnd(this.position + 1));
    const at = this.w.step(id, wantLogits ? 1 : 0);
    return wantLogits ? new Float32Array(this.w.memory.buffer, at, this.vocab) : null;
  }
  // Feeds the tokens in blocks so each weight row is read once per block. Returns the last token's logits when asked.
  feed(ids, wantLogits = false) {
    const { w } = this;
    let logits = null;
    for (let at = 0; at < ids.length; ) {
      const n = Math.min(this.block, ids.length - at);
      for (let i = 0; i < n; i++) {
        const id = ids[at + i];
        if (!Number.isInteger(id) || id < 0 || id >= this.vocab) throw Error('Token outside the vocabulary: ' + id);
      }
      if (this.echoed || this.hasVault) this.ensure(this.kvEnd(this.position + n));
      this.u32.set(ids.slice(at, at + n), w.block_ptr() >> 2);
      at += n;
      const want = wantLogits && at === ids.length;
      const out = w.prefill(n, want ? 1 : 0);
      if (want) logits = new Float32Array(w.memory.buffer, out, this.vocab);
    }
    return logits;
  }
  setPlanForce(force) {
    const checked = checkPlanForce(force, this.planSizes);
    let i = 0;
    for (const head of this.planSizes.keys()) {
      if (!this.w.plan_force(i++, Object.hasOwn(checked, head) ? checked[head] + 1 : 0))
        throw Error('The runtime rejected the Plan override.');
    }
  }
  lastPlan() {
    if (!this.hasPlan) return null;
    const at = this.w.plan_info() >>> 2;
    const register = at + MAX_PLAN_CLASSES, overrides = register + MAX_PLAN_CLASSES;
    const flags = overrides + MAX_PLAN_HEADS;
    if (!this.u32[flags]) return null;
    const result = { forced: {}, register: Array.from(this.f32.subarray(register, register + this.planSize)), active: !!this.u32[flags + 1] };
    let start = at, i = 0;
    for (const [head, n] of this.planSizes) {
      const p = Array.from(this.f32.subarray(start, start + n));
      Object.defineProperty(result, head, { value: { top: p.reduce((best, v, j) => v > p[best] ? j : best, 0), p, forced: this.u32[overrides + i] ? this.u32[overrides + i] - 1 : null }, enumerable: true });
      const forced = this.u32[overrides + i++];
      if (forced) Object.defineProperty(result.forced, head, { value: forced - 1, enumerable: true });
      start += n;
    }
    return result;
  }
  lastPick() {
    if (!this.c.plan_pick) return [];
    const at = this.w.pick_info() >>> 0;
    return Array.from(this.u8.subarray(at + 4, at + 4 + Math.min(PICK_CAP, this.u32[at >>> 2])));
  }
  sense(ids) {
    if (!this.senseWidth) throw Error('The loaded model does not support Sense.');
    if (!Array.isArray(ids)) throw Error('Each Sense row must be a list of token ids.');
    const { w } = this, at = w.sense_ids() >>> 2;
    let n = 0;
    for (const id of ids) {
      if (!Number.isInteger(id) || id < 0 || id >= this.vocab) throw Error('Sense token outside the vocabulary: ' + id);
      if (id >= 16 && n < this.c.sense_tokens) this.u32[at + n++] = id;
    }
    const out = w.sense(n) >>> 2;
    if (!out) throw Error('Sense could not process the row.');
    return { vector: this.f32.slice(out, out + this.senseWidth), lang: this.f32.slice(out + this.senseWidth, out + this.senseWidth + 2) };
  }
  // Mean absolute value of the first gated-delta state matrix in 16 x 16 tiles, row-major (8 x 8 tiles for 128 x 128).
  deltaTiles(tile = 16) {
    const { c, w } = this;
    const first = c.kinds.indexOf('G');
    if (first < 0) return null;
    const n = c.g_dim, side = n / tile;
    const state = new Float32Array(w.memory.buffer, w.gstate_ptr(first), n * n);
    const sums = new Float64Array(side * side);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) sums[Math.floor(i / tile) * side + Math.floor(j / tile)] += Math.abs(state[i * n + j]);
    return Array.from(sums, (v) => v / (tile * tile));
  }
  // Stops the compute threads; the engine keeps working on the calling thread.
  dispose() {
    this.w.set_threads(1);
    this.info.threads = 1;
    for (const helper of this.helpers.splice(0)) helper.terminate();
  }
  lastEcho() {
    const e = new Uint32Array(this.w.memory.buffer, this.w.echo_info(), 52);
    const weights = new Float32Array(e.buffer, e.byteOffset, 52);
    return Array.from({ length: e[ECHO_FIELDS.n] }, (_, i) => ({
      slot: e[ECHO_FIELDS.slot + i],
      position: e[ECHO_FIELDS.position + i],
      weight: weights[ECHO_FIELDS.weight + i],
    }));
  }
  get echoNull() {
    return new Float32Array(this.w.memory.buffer, this.w.echo_info(), 52)[ECHO_FIELDS.nullWeight];
  }
  vaultInfo() {
    if (!this.hasVault || !this.w.vault_info) return null;
    const base = this.w.vault_info() >>> 2;
    const u = this.u32, f = this.f32;
    const lastN = u[base + 6];
    return {
      layers: u[base],
      chunk: u[base + 1],
      topk: u[base + 2],
      numChunks: u[base + 3],
      curLen: u[base + 4],
      maxChunks: u[base + 5],
      topChunks: Array.from(u.subarray(base + 7, base + 7 + lastN)),
      topScores: Array.from(f.subarray(base + 39, base + 39 + lastN)),
      nullWeight: f[base + 71],
      gistWeight: f[base + 72],
      fineWeight: f[base + 73],
    };
  }
  loraInfo() {
    if (!this.hasLora || !this.w.lora_info) return null;
    const base = this.w.lora_info() >>> 2;
    const adapters = this.u32[base];
    const names = this.c.lora_names?.length ? this.c.lora_names.slice(0, adapters) : Array.from({ length: adapters }, (_, i) => `adapter_${i}`);
    return {
      adapters,
      rank: this.u32[base + 1],
      alpha: this.f32[base + 2],
      names,
      weights: Array.from(this.f32.subarray(base + 3, base + 3 + adapters)),
    };
  }
  setLoraWeights(weights) {
    if (!this.hasLora) throw Error('The loaded model has no Multi-LoRA bank.');
    const n = this.c.lora_adapters;
    if (!weights || weights.length !== n) throw Error(`Expected ${n} LoRA weights.`);
    const at = this.w.lora_weights_ptr() >>> 2;
    for (let i = 0; i < n; i++) this.f32[at + i] = Number(weights[i]) || 0;
    if (!this.w.lora_set_weights(n)) throw Error('The runtime rejected the LoRA weights.');
  }
  routeLoraFromPlan() {
    if (!this.hasLora) return null;
    const at = this.w.lora_route_from_plan() >>> 2;
    return Array.from(this.f32.subarray(at, at + this.c.lora_adapters));
  }
  ctrlReset() {
    this.w.ctrl_reset?.();
  }
  ctrlConfigure(targetTau = 3.0, minP = 0.05, dryMult = 0.8, dryBase = 1.75, temp = 0.8, topP = 0.9, seed = 123) {
    if (!this.w.ctrl_configure) throw Error('This runtime does not support the in-binary controller.');
    if (targetTau && typeof targetTau === 'object') {
      const o = targetTau;
      this.w.ctrl_configure(
        o.targetTau ?? o.target_tau ?? 3.0,
        o.minP ?? o.min_p ?? 0.05,
        o.dryMult ?? o.dry_mult ?? 0.8,
        o.dryBase ?? o.dry_base ?? 1.75,
        o.temp ?? o.temperature ?? 0.8,
        o.topP ?? o.top_p ?? 0.9,
        (o.seed ?? 123) >>> 0,
      );
      return;
    }
    this.w.ctrl_configure(targetTau, minP, dryMult, dryBase, temp, topP, seed >>> 0);
  }
  ctrlSample(recentTokens = []) {
    if (!this.w.ctrl_sample) throw Error('This runtime does not support the in-binary controller.');
    const n = Math.min(recentTokens.length, MAX_CTRL_RECENT);
    if (n > 0) {
      const start = recentTokens.length - n;
      const at = this.w.ctrl_recent_ptr() >>> 2;
      for (let i = 0; i < n; i++) this.u32[at + i] = recentTokens[start + i] >>> 0;
    }
    return this.w.ctrl_sample(n) >>> 0;
  }
  ctrlInfo() {
    if (!this.w.ctrl_stats_ptr) return new Float32Array(6);
    const at = this.w.ctrl_stats_ptr() >>> 2;
    return this.f32.slice(at, at + 6);
  }
  layout(position) {
    const { w } = this;
    const header = this.hasVault ? HEADER_V3 : HEADER;
    const persist = w.persist_bytes();
    const tokens = this.echoed ? Math.min(position, this.cap + 4) * 2 : 0;
    const kv = Math.min(position, this.cap) * this.kvBytes;
    const vault = this.hasVault ? (w.vault_bytes_at ? w.vault_bytes_at(position) >>> 0 : w.vault_bytes() >>> 0) : 0;
    const tokensAt = header + persist;
    const kvAt = tokensAt + ((tokens + 7) & ~7);
    const vaultAt = kvAt + kv;
    return { header, persist, tokens, kv, vault, tokensAt, kvAt, vaultAt, total: vaultAt + vault };
  }
  snapshot() {
    const { w } = this;
    const pos = this.position;
    const l = this.layout(pos);
    const out = new Uint8Array(l.total);
    const head = new Uint32Array(out.buffer, 0, l.header >> 2);
    head.set([MAGIC, this.hasVault ? SNAPSHOT_V3 : SNAPSHOT_VERSION, pos, l.persist, l.tokens, l.kv, this.kvBytes, this.hash]);
    if (this.hasVault) head[8] = l.vault;
    out.set(this.u8.subarray(w.persist_ptr(), w.persist_ptr() + l.persist), l.header);
    if (this.echoed) {
      out.set(this.u8.subarray(w.tokens_ptr(), w.tokens_ptr() + l.tokens), l.tokensAt);
      out.set(this.u8.subarray(w.kv_ptr(), w.kv_ptr() + l.kv), l.kvAt);
    }
    if (this.hasVault && l.vault) {
      out.set(this.u8.subarray(w.vault_ptr(), w.vault_ptr() + l.vault), l.vaultAt);
    }
    return out.buffer;
  }
  // Tokens a snapshot has processed, or null when the ring no longer holds them all.
  tokensOf(buffer) {
    const h = new Uint32Array(buffer.slice(0, HEADER));
    if (!this.echoed || h[2] > this.cap + 4) return null;
    const l = this.layout(h[2]);
    return Array.from(new Uint16Array(buffer.slice(l.tokensAt, l.tokensAt + l.tokens)));
  }
  restore(buffer) {
    const { w } = this;
    const foreign = Error('This snapshot does not belong to the loaded model.');
    const headerSize = this.hasVault ? HEADER_V3 : HEADER;
    if (buffer.byteLength < headerSize) throw foreign;
    const h = new Uint32Array(buffer.slice(0, headerSize));
    const expectedVersion = this.hasVault ? SNAPSHOT_V3 : SNAPSHOT_VERSION;
    if (h[0] === MAGIC && h[1] !== expectedVersion) throw Error('Unsupported snapshot version ' + h[1] + ' (expected ' + expectedVersion + ').');
    const l = this.layout(h[2]);
    if (h[0] !== MAGIC || h[7] !== this.hash || h[6] !== this.kvBytes || h[3] !== l.persist ||
        h[4] !== l.tokens || h[5] !== l.kv || (this.hasVault && h[8] !== l.vault) || buffer.byteLength !== l.total)
      throw foreign;
    const bytes = new Uint8Array(buffer);
    if (this.echoed || this.hasVault) this.ensure(this.kvEnd(h[2]));
    if (this.hasVault) w.vault_prepare(h[2]);
    this.u8.set(bytes.subarray(l.header, l.header + l.persist), w.persist_ptr());
    if (this.echoed) {
      this.u8.set(bytes.subarray(l.tokensAt, l.tokensAt + l.tokens), w.tokens_ptr());
      this.u8.set(bytes.subarray(l.kvAt, l.kvAt + l.kv), w.kv_ptr());
    }
    if (this.hasVault && l.vault) {
      this.u8.set(bytes.subarray(l.vaultAt, l.vaultAt + l.vault), w.vault_ptr());
    }
    if (this.position !== h[2]) throw Error('Snapshot position does not match its state.');
    if (this.echoed || this.hasPlan || this.hasVault) w.rebuild();
  }
}

const listen = (worker, type, fn) =>
  worker.on
    ? worker.on(type, fn)
    : worker.addEventListener(type, (e) => fn(type === 'message' ? e.data : Error(e.message || 'A compute thread failed.')));

// Shared memory reserves address space for its maximum, so smaller maxima are tried when the largest is refused.
function sharedMemory() {
  for (let pages = 65535; pages >= 8192; pages >>= 1) {
    try {
      return new WebAssembly.Memory({ initial: 32, maximum: pages, shared: true });
    } catch {}
  }
  throw Error('Shared memory is unavailable.');
}

async function startHelpers(engine, module, memory, count) {
  const Node = globalThis.Worker ? null : (await import('node:worker_threads')).Worker;
  const url = new URL('./threads.mjs', import.meta.url);
  const started = await Promise.all(
    Array.from({ length: count }, (_, i) => {
      const worker = Node ? new Node(url) : new Worker(url, { type: 'module', name: 'franok-compute-' + (i + 1) });
      worker.unref?.();
      return new Promise((resolve) => {
        const fail = () => (clearTimeout(timer), worker.terminate(), resolve(null));
        const timer = setTimeout(fail, 10000);
        listen(worker, 'message', (m) => (m?.ready ? (clearTimeout(timer), resolve(worker)) : fail()));
        listen(worker, 'error', fail);
        worker.postMessage({ module, memory, id: i + 1 });
      });
    }),
  );
  engine.helpers = started.filter(Boolean);
  engine.w.set_threads(1 + engine.helpers.length);
  engine.info.threads = 1 + engine.helpers.length;
}

// wasm: the single-thread runtime bytes. options.threaded: the matching threads runtime; options.threads: compute threads
// wanted, caller included. Without shared memory (page not cross-origin isolated) the single-thread runtime is used.
export async function createEngine(wasm, manifest, bytes, options = {}) {
  const wanted = Math.min(8, Math.floor(options.threads ?? 1));
  const shared = typeof SharedArrayBuffer !== 'undefined' && globalThis.crossOriginIsolated !== false;
  let threadFallback = null;
  if (wanted > 1 && options.threaded && shared) {
    let threadedEngine = null;
    try {
      const memory = sharedMemory();
      const module = await WebAssembly.compile(options.threaded);
      const instance = await WebAssembly.instantiate(module, { env: { memory } });
      threadedEngine = new Engine(instance, memory, manifest, bytes, options);
      await startHelpers(threadedEngine, module, memory, wanted - 1);
      return threadedEngine;
    } catch (err) {
      threadedEngine?.dispose?.();
      // No shared memory or no compute thread: the single-thread runtime below serves the same results.
      threadFallback = err?.message || 'unavailable';
    }
  }
  const { instance } = await WebAssembly.instantiate(wasm);
  const engine = new Engine(instance, null, manifest, bytes, options);
  if (threadFallback) engine.info.threadFallback = threadFallback;
  return engine;
}
