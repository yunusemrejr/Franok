// Incremental Franok 0.6 decoder over runtime/echo.c. One engine holds one live session state;
// snapshot() and restore() move it in and out of memory as plain bytes.
const FORMAT = 'franok-echo-v1';
const BITS = { q4: 4, q8: 8, f32: 32 };
const MAGIC = 0x31434546;
const HEADER = 32;
const CONFIG = {
  vocab: 0, width: 1, layers: 2, ffn: 3, g_heads: 4, g_dim: 5, s_heads: 6, s_kv_heads: 7, s_dim: 8, window: 9,
  echo_heads: 10, echo_dim: 11, orders: 12, matches: 13, buckets: 14, echo_cap: 15, body: 16, embed: 17, order: 18,
};
const SLOTS = {
  norm1: 0, norm2: 1, 'ffn.up': 2, 'ffn.down': 3, in: 4, out: 5, ba: 6, conv: 7, a_log: 8, dt_bias: 9, norm: 10, qnorm: 10,
  knorm: 11, 'e.norm': 12, 'e.in': 13, 'e.qnorm': 14, 'e.knorm': 15, 'e.slot_bias': 16, 'e.dist_bias': 17,
  'e.null_bias': 18, 'e.out': 19,
};
const PER_LAYER = 20;
const MAX_ECHO_CAP = 1 << 20;
const GROUP_BYTES = { q4: 20, q8: 36 };
const LAYER_TENSORS = {
  G: ['g.in', 'g.out', 'g.ba', 'g.conv', 'g.a_log', 'g.dt_bias', 'g.norm'],
  S: ['s.in', 's.out', 's.qnorm', 's.knorm'],
  E: ['e.norm', 'e.in', 'e.out', 'e.qnorm', 'e.knorm', 'e.slot_bias', 'e.dist_bias', 'e.null_bias'],
};
const ECHO_FIELDS = { n: 0, slot: 1, position: 17, weight: 33, nullWeight: 49 };

export const parameterCount = (manifest) =>
  Object.values(manifest.tensors).reduce((n, t) => n + t.shape.reduce((a, b) => a * b, 1), 0);

class Engine {
  constructor(instance, memory, manifest, bytes, options) {
    if (manifest.format !== FORMAT) throw Error('Unsupported model format ' + manifest.format + '.');
    if (!(manifest.weights in BITS) || !(manifest.embed in BITS)) throw Error('Unknown weight format.');
    if (bytes.byteLength !== manifest.bytes) throw Error('Incomplete model file.');
    const w = (this.w = memory ? { ...instance.exports, memory } : instance.exports);
    const c = (this.c = manifest.config);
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
    const base = (Number(w.__heap_base.value) + 15) & ~15;
    this.ensure(base + bytes.byteLength);
    const source = bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.u8.set(source, base);
    this.bindTensors(manifest, base);
    const end = w.setup((base + bytes.byteLength + 63) & ~63) >>> 0;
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
    const cfg = new Uint32Array(w.memory.buffer, w.config(), 32);
    for (const [key, at] of Object.entries(CONFIG)) if (key in c) cfg[at] = c[key];
    const echoes = c.echo_layers.length > 0;
    cfg[CONFIG.orders] = echoes ? c.orders.length : 0;
    cfg[CONFIG.body] = BITS[manifest.weights];
    cfg[CONFIG.embed] = BITS[manifest.embed];
    if (!(c.echo_cap >= 1 && c.echo_cap <= MAX_ECHO_CAP)) throw Error('Echo capacity outside 1..' + MAX_ECHO_CAP + '.');
    if (c.orders.length > 4 || c.orders.length * c.matches > 16) throw Error('Too many Echo orders.');
    c.orders.forEach((n, i) => (cfg[CONFIG.order + i] = n));
    const kinds = new Uint8Array(w.memory.buffer, w.kinds(), 64);
    [...c.kinds].forEach((k, i) => (kinds[i] = (k === 'S' ? 1 : 0) | (c.echo_layers.includes(i) ? 2 : 0)));
    const freq = new Float64Array(w.memory.buffer, w.frequencies(), 128);
    for (let j = 0; j < c.s_dim / 2; j++) freq[j] = 10000 ** ((-2 * j) / c.s_dim);
  }
  bindTensors(manifest, base) {
    const { w, c } = this;
    const table = new Uint32Array(w.memory.buffer, w.tensors(), c.layers * PER_LAYER + 2);
    const at = (name) => {
      const t = manifest.tensors[name];
      if (!t || t.offset + t.bytes > manifest.bytes) throw Error('Model file lacks ' + name + '.');
      return base + t.offset;
    };
    // The kernels work on tiles of 4 rows and groups of 32 columns; a matrix that is not a multiple would read past its end.
    for (const [name, t] of Object.entries(manifest.tensors)) {
      if (!(t.type in GROUP_BYTES)) continue;
      const [rows, cols] = t.shape;
      if (t.shape.length !== 2 || rows % 4 || cols % 32 || t.bytes < (rows * cols / 32) * GROUP_BYTES[t.type])
        throw Error('Tensor ' + name + ' has a shape the runtime cannot read (rows must be a multiple of 4, columns of 32).');
    }
    table[c.layers * PER_LAYER] = at('embed');
    table[c.layers * PER_LAYER + 1] = at('norm');
    for (let l = 0; l < c.layers; l++) {
      const names = ['norm1', 'norm2', 'ffn.up', 'ffn.down', ...LAYER_TENSORS[c.kinds[l]]];
      if (c.echo_layers.includes(l)) names.push(...LAYER_TENSORS.E);
      for (const name of names) {
        table[l * PER_LAYER + SLOTS[/^[gs]\./.test(name) ? name.slice(2) : name]] = at('blocks.' + l + '.' + name);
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
    if (this.echoed) this.ensure(this.kvEnd(this.position + 1));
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
      if (this.echoed) this.ensure(this.kvEnd(this.position + n));
      this.u32.set(ids.slice(at, at + n), w.block_ptr() >> 2);
      at += n;
      const want = wantLogits && at === ids.length;
      const out = w.prefill(n, want ? 1 : 0);
      if (want) logits = new Float32Array(w.memory.buffer, out, this.vocab);
    }
    return logits;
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
  layout(position) {
    const { w } = this;
    const tokens = this.echoed ? Math.min(position, this.cap + 4) * 2 : 0;
    const kv = Math.min(position, this.cap) * this.kvBytes;
    return { persist: w.persist_bytes(), tokens, kv, tokensAt: HEADER + w.persist_bytes(), kvAt: HEADER + w.persist_bytes() + ((tokens + 7) & ~7) };
  }
  snapshot() {
    const { w } = this;
    const pos = this.position;
    const l = this.layout(pos);
    const out = new Uint8Array(l.kvAt + l.kv);
    new Uint32Array(out.buffer, 0, 8).set([MAGIC, 1, pos, l.persist, l.tokens, l.kv, this.kvBytes, this.hash]);
    out.set(this.u8.subarray(w.persist_ptr(), w.persist_ptr() + l.persist), HEADER);
    if (this.echoed) {
      out.set(this.u8.subarray(w.tokens_ptr(), w.tokens_ptr() + l.tokens), l.tokensAt);
      out.set(this.u8.subarray(w.kv_ptr(), w.kv_ptr() + l.kv), l.kvAt);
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
    if (buffer.byteLength < HEADER) throw foreign;
    const h = new Uint32Array(buffer.slice(0, HEADER));
    const l = this.layout(h[2]);
    if (h[0] !== MAGIC || h[1] !== 1 || h[7] !== this.hash || h[6] !== this.kvBytes || h[3] !== l.persist ||
        h[4] !== l.tokens || h[5] !== l.kv || buffer.byteLength !== l.kvAt + l.kv)
      throw foreign;
    const bytes = new Uint8Array(buffer);
    if (this.echoed) this.ensure(this.kvEnd(h[2]));
    this.u8.set(bytes.subarray(HEADER, HEADER + l.persist), w.persist_ptr());
    if (this.echoed) {
      this.u8.set(bytes.subarray(l.tokensAt, l.tokensAt + l.tokens), w.tokens_ptr());
      this.u8.set(bytes.subarray(l.kvAt, l.kvAt + l.kv), w.kv_ptr());
      w.rebuild();
    }
    if (this.position !== h[2]) throw Error('Snapshot position does not match its state.');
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
  if (wanted > 1 && options.threaded && shared) {
    try {
      const memory = sharedMemory();
      const module = await WebAssembly.compile(options.threaded);
      const instance = await WebAssembly.instantiate(module, { env: { memory } });
      const engine = new Engine(instance, memory, manifest, bytes, options);
      await startHelpers(engine, module, memory, wanted - 1);
      return engine;
    } catch {
      // No shared memory or no compute thread: the single-thread runtime below serves the same results.
    }
  }
  const { instance } = await WebAssembly.instantiate(wasm);
  return new Engine(instance, null, manifest, bytes, options);
}
