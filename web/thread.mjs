// Thread: the browser and Node port of training/thread/model.py (format `franok-thread-v1`).
// One pass over the recent conversation reads the act of the latest message, a carry logit for every
// token and a bag-of-words distribution for the reply. Plain Float32Array maths, no dependencies; the
// outputs match PyTorch to about 1e-5. Matrices are dequantized once at load, except the embedding, which
// stays int8 with one scale per row and is read row by row.
const FORMAT = 'franok-thread-v1';
const BOS = 1, END = 2, USER = 3, ASSISTANT = 4;
const SEGMENTS = 3;
const LN_EPS = 1e-5;
const TILE = 64; // outputs per matmul tile
const GELU_SCALE = Math.sqrt(2 / Math.PI);
const SIZES = ['VOCAB', 'EMBED', 'WIDTH', 'LAYERS', 'HEADS', 'FFN', 'MAX_LEN', 'HISTORY_TURNS', 'USER_TOKENS', 'ASSISTANT_TOKENS', 'MESSAGE_TOKENS'];

const fail = (message) => { throw Error('Thread: ' + message); };

function readConfig(manifest) {
  if (!manifest || typeof manifest !== 'object') fail('the manifest must be an object.');
  if (manifest.format !== FORMAT) fail(`unsupported format ${JSON.stringify(manifest.format)}, expected ${FORMAT}.`);
  const c = manifest.config;
  if (!c || typeof c !== 'object') fail('the manifest has no config.');
  for (const key of SIZES) {
    if (!Number.isSafeInteger(c[key]) || c[key] < 1) fail(`config.${key} must be a positive integer, got ${JSON.stringify(c[key])}.`);
  }
  if (c.WIDTH % c.HEADS) fail(`config.WIDTH ${c.WIDTH} must be a multiple of config.HEADS ${c.HEADS}.`);
  if (!Array.isArray(c.ACTS) || !c.ACTS.length || c.ACTS.some((a) => typeof a !== 'string') || new Set(c.ACTS).size !== c.ACTS.length)
    fail('config.ACTS must be a non-empty list of distinct names.');
  return Object.freeze({ ...Object.fromEntries(SIZES.map((key) => [key, c[key]])), ACTS: Object.freeze([...c.ACTS]) });
}

// Every tensor the model needs: [name, shape, type]. Matrices are int8 with row scales, the rest f32.
function tensorSpecs(c) {
  const { VOCAB, EMBED, WIDTH: W, LAYERS, FFN, MAX_LEN } = c;
  const specs = [
    ['embed.weight', [VOCAB, EMBED], 'i8'], ['proj.weight', [W, EMBED], 'i8'], ['pos.weight', [MAX_LEN, W], 'f32'],
    ['seg.weight', [SEGMENTS, W], 'f32'], ['norm0.weight', [W], 'f32'], ['norm0.bias', [W], 'f32'],
  ];
  for (let i = 0; i < LAYERS; i++) {
    const p = `blocks.${i}.`;
    specs.push([p + 'norm1.weight', [W], 'f32'], [p + 'norm1.bias', [W], 'f32'],
      [p + 'qkv.weight', [3 * W, W], 'i8'], [p + 'qkv.bias', [3 * W], 'f32'],
      [p + 'out.weight', [W, W], 'i8'], [p + 'out.bias', [W], 'f32'],
      [p + 'norm2.weight', [W], 'f32'], [p + 'norm2.bias', [W], 'f32'],
      [p + 'up.weight', [FFN, W], 'i8'], [p + 'up.bias', [FFN], 'f32'],
      [p + 'down.weight', [W, FFN], 'i8'], [p + 'down.bias', [W], 'f32']);
  }
  specs.push(['norm.weight', [W], 'f32'], ['norm.bias', [W], 'f32'],
    ['act1.weight', [W, 2 * W], 'i8'], ['act1.bias', [W], 'f32'],
    ['act2.weight', [c.ACTS.length, W], 'i8'], ['act2.bias', [c.ACTS.length], 'f32'],
    ['carry.weight', [1, W], 'i8'], ['carry.bias', [1], 'f32'],
    ['bow.weight', [EMBED, 2 * W], 'i8'], ['bow.bias', [EMBED], 'f32'], ['bow_bias', [VOCAB], 'f32']);
  return specs;
}

function bytesOf(buffer) {
  if (buffer instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && buffer instanceof SharedArrayBuffer)) return buffer;
  if (!ArrayBuffer.isView(buffer)) fail('the weights must be an ArrayBuffer or a typed array.');
  const { byteOffset, byteLength } = buffer;
  return buffer.buffer.slice(byteOffset, byteOffset + byteLength);
}

// Copies of the weights, so nothing keeps the caller's buffer alive or breaks when it is transferred.
function loadWeights(c, manifest, buffer) {
  const bytes = bytesOf(buffer);
  if (manifest.bytes !== undefined && manifest.bytes !== bytes.byteLength)
    fail(`the manifest lists ${manifest.bytes} bytes but the weights hold ${bytes.byteLength}.`);
  const tensors = manifest.tensors;
  if (!tensors || typeof tensors !== 'object') fail('the manifest has no tensors.');
  const place = (name, offset, size) => {
    if (!Number.isSafeInteger(offset) || offset < 0 || offset % 4 || offset + size > bytes.byteLength)
      fail(`${name} lies outside the weights (offset ${offset}, ${size} bytes of ${bytes.byteLength}).`);
    return offset;
  };
  const weights = {};
  for (const [name, shape, type] of tensorSpecs(c)) {
    const entry = tensors[name];
    if (!entry) fail(`tensor ${name} is missing.`);
    if (entry.type !== type || !Array.isArray(entry.shape) || entry.shape.join() !== shape.join())
      fail(`tensor ${name} should be ${type} [${shape}], the manifest says ${entry.type} [${entry.shape}].`);
    const count = shape.reduce((a, b) => a * b, 1);
    if (type === 'f32') {
      weights[name] = new Float32Array(bytes, place(name, entry.offset, count * 4), count).slice();
      continue;
    }
    const [rows, cols] = shape;
    const offset = place(name, entry.offset, count);
    const scales = new Float32Array(bytes, place(name + ' scales', entry.scales, rows * 4), rows).slice();
    const q = new Int8Array(bytes, offset, count);
    if (name === 'embed.weight') {
      weights[name] = { q: q.slice(), scales };
      continue;
    }
    const w = new Float32Array(count);
    for (let r = 0, i = 0; r < rows; r++) for (let k = 0; k < cols; k++, i++) w[i] = q[i] * scales[r];
    weights[name] = w;
  }
  return weights;
}

function checkIds(ids, what, vocab) {
  if (!Array.isArray(ids) && !ArrayBuffer.isView(ids)) fail(`${what} must be an array of token ids.`);
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (!Number.isInteger(id) || id < 0 || id >= vocab) fail(`${what}[${i}] must be an integer in [0, ${vocab}), got ${id}.`);
  }
}

// model.layout: BOS, the last HISTORY_TURNS turns (role, capped text, END), then USER, the capped message, END.
// Segments: 0 = BOS and older turns, 1 = the last exchange, 2 = the latest message.
function buildLayout(c, history, message) {
  if (!Array.isArray(history)) fail('the history must be an array of { role, ids }.');
  const first = Math.max(0, history.length - c.HISTORY_TURNS);
  const turns = history.slice(first);
  const ids = [BOS], seg = [0], hist = [false];
  turns.forEach((turn, i) => {
    const where = `history[${first + i}]`;
    if (!turn || (turn.role !== 'user' && turn.role !== 'assistant')) fail(`${where}.role must be 'user' or 'assistant'.`);
    checkIds(turn.ids, where + '.ids', c.VOCAB);
    const user = turn.role === 'user';
    const body = Array.prototype.slice.call(turn.ids, 0, user ? c.USER_TOKENS : c.ASSISTANT_TOKENS);
    const s = i >= turns.length - 2 ? 1 : 0;
    ids.push(user ? USER : ASSISTANT, ...body, END);
    for (let n = body.length + 2; n--;) seg.push(s);
    hist.push(false, ...body.map(() => true), false);
  });
  checkIds(message, 'message', c.VOCAB);
  const body = Array.prototype.slice.call(message, 0, c.MESSAGE_TOKENS);
  ids.push(USER, ...body, END);
  for (let n = body.length + 2; n--;) { seg.push(2); hist.push(false); }
  return { ids, seg, hist };
}

// y[t * ys + o] = bias[o] + sum_k x[t * xs + k] * w[o * ws + k] for every row t and output o (bias may be null).
// Blocks of 4 rows by 2 outputs keep eight sums in registers and read each weight once per four rows; the
// outputs go in tiles so that the weights of a tile stay in cache while all rows pass over them.
function matmul(x, xs, rows, inn, w, ws, outn, bias, y, ys) {
  const fullRows = rows - rows % 4, fullOuts = outn - outn % 2;
  for (let tile = 0; tile < fullOuts; tile += TILE) {
    const end = Math.min(fullOuts, tile + TILE);
    for (let t = 0; t < fullRows; t += 4) {
      const x0 = t * xs, x1 = x0 + xs, x2 = x1 + xs, x3 = x2 + xs, y0 = t * ys, y1 = y0 + ys, y2 = y1 + ys, y3 = y2 + ys;
      for (let o = tile; o < end; o += 2) {
        const w0 = o * ws, w1 = w0 + ws;
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0, k = 0;
        for (; k + 2 <= inn; k += 2) {
          const p = w[w0 + k], q = w[w1 + k], u0 = x[x0 + k], u1 = x[x1 + k], u2 = x[x2 + k], u3 = x[x3 + k];
          a0 += p * u0; a1 += p * u1; a2 += p * u2; a3 += p * u3;
          b0 += q * u0; b1 += q * u1; b2 += q * u2; b3 += q * u3;
          const p2 = w[w0 + k + 1], q2 = w[w1 + k + 1], v0 = x[x0 + k + 1], v1 = x[x1 + k + 1], v2 = x[x2 + k + 1], v3 = x[x3 + k + 1];
          a0 += p2 * v0; a1 += p2 * v1; a2 += p2 * v2; a3 += p2 * v3;
          b0 += q2 * v0; b1 += q2 * v1; b2 += q2 * v2; b3 += q2 * v3;
        }
        if (k < inn) {
          const p = w[w0 + k], q = w[w1 + k], u0 = x[x0 + k], u1 = x[x1 + k], u2 = x[x2 + k], u3 = x[x3 + k];
          a0 += p * u0; a1 += p * u1; a2 += p * u2; a3 += p * u3;
          b0 += q * u0; b1 += q * u1; b2 += q * u2; b3 += q * u3;
        }
        const ba = bias ? bias[o] : 0, bb = bias ? bias[o + 1] : 0;
        y[y0 + o] = a0 + ba; y[y1 + o] = a1 + ba; y[y2 + o] = a2 + ba; y[y3 + o] = a3 + ba;
        y[y0 + o + 1] = b0 + bb; y[y1 + o + 1] = b1 + bb; y[y2 + o + 1] = b2 + bb; y[y3 + o + 1] = b3 + bb;
      }
    }
  }
  // what the blocks leave: the last rows, and the last output when there is an odd number
  for (let t = 0; t < rows; t++) {
    for (let o = t < fullRows ? fullOuts : 0; o < outn; o++) {
      let a = 0;
      for (let k = 0, xr = t * xs, wr = o * ws; k < inn; k++) a += x[xr + k] * w[wr + k];
      y[t * ys + o] = a + (bias ? bias[o] : 0);
    }
  }
}

const linear = (x, rows, inn, w, outn, bias, y) => matmul(x, inn, rows, inn, w, inn, outn, bias, y, outn);

// Row-wise LayerNorm (biased variance); `x` and `y` may be the same array.
function layerNorm(x, rows, width, gamma, beta, y) {
  for (let t = 0, base = 0; t < rows; t++, base += width) {
    let mean = 0;
    for (let k = 0; k < width; k++) mean += x[base + k];
    mean /= width;
    let variance = 0;
    for (let k = 0; k < width; k++) { const d = x[base + k] - mean; variance += d * d; }
    const scale = 1 / Math.sqrt(variance / width + LN_EPS);
    for (let k = 0; k < width; k++) y[base + k] = (x[base + k] - mean) * scale * gamma[k] + beta[k];
  }
}

// GELU, tanh form, in place; tanh(u) = 1 - 2 / (exp(2u) + 1).
function gelu(v, count) {
  for (let i = 0; i < count; i++) {
    const x = v[i];
    v[i] = 0.5 * x * (2 - 2 / (Math.exp(2 * GELU_SCALE * (x + 0.044715 * x * x * x)) + 1));
  }
}

function softmax(logits) {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < out.length; i++) sum += out[i] = Math.exp(logits[i] - max);
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

export function createThread(manifest, buffer) {
  const c = readConfig(manifest);
  const weights = loadWeights(c, manifest, buffer);
  const { VOCAB, EMBED, WIDTH, LAYERS, HEADS, FFN, MAX_LEN, ACTS } = c;
  const HEAD = WIDTH / HEADS, QKV = 3 * WIDTH;
  const blocks = Array.from({ length: LAYERS }, (_, i) => {
    const p = `blocks.${i}.`, get = (name) => weights[p + name];
    return {
      norm1: [get('norm1.weight'), get('norm1.bias')], qkv: [get('qkv.weight'), get('qkv.bias')],
      out: [get('out.weight'), get('out.bias')], norm2: [get('norm2.weight'), get('norm2.bias')],
      up: [get('up.weight'), get('up.bias')], down: [get('down.weight'), get('down.bias')],
    };
  });
  const embed = weights['embed.weight'];

  // Scratch reused by every read: activations, the embedded rows, Q K V, attention output, the FFN hidden layer.
  const x = new Float32Array(MAX_LEN * WIDTH), n = new Float32Array(MAX_LEN * WIDTH);
  const qkv = new Float32Array(MAX_LEN * QKV), att = new Float32Array(MAX_LEN * WIDTH);
  const ffn = new Float32Array(MAX_LEN * FFN), emb = new Float32Array(MAX_LEN * EMBED);
  const scores = new Float32Array(MAX_LEN * MAX_LEN), valueT = new Float32Array(HEAD * MAX_LEN);
  const pooled = new Float32Array(2 * WIDTH), hidden = new Float32Array(WIDTH), mixed = new Float32Array(EMBED);

  // Softmax attention over all T positions; no mask, one unpadded sequence. Per head: scores = Q K^T,
  // softmax per row, then the weighted sum of V, with V turned so that its rows run along the positions.
  function attend(T) {
    const scale = 1 / Math.sqrt(HEAD);
    for (let h = 0; h < HEADS; h++) {
      const qo = h * HEAD, ko = WIDTH + qo, vo = 2 * WIDTH + qo;
      for (let s = 0; s < T; s++) for (let d = 0; d < HEAD; d++) valueT[d * T + s] = qkv[s * QKV + vo + d];
      matmul(qkv.subarray(qo), QKV, T, HEAD, qkv.subarray(ko), QKV, T, null, scores, T);
      for (let t = 0, row = 0; t < T; t++, row += T) {
        let max = -Infinity;
        for (let s = 0; s < T; s++) if (scores[row + s] > max) max = scores[row + s];
        let sum = 0;
        for (let s = 0; s < T; s++) sum += scores[row + s] = Math.exp((scores[row + s] - max) * scale);
        const inv = 1 / sum;
        for (let s = 0; s < T; s++) scores[row + s] *= inv;
      }
      matmul(scores, T, T, T, valueT, T, HEAD, null, att.subarray(qo), WIDTH);
    }
  }

  function forward(ids, seg) {
    const T = ids.length;
    const proj = weights['proj.weight'], pos = weights['pos.weight'], segment = weights['seg.weight'];
    for (let t = 0; t < T; t++) {
      const row = ids[t] * EMBED, scale = embed.scales[ids[t]];
      for (let k = 0; k < EMBED; k++) emb[t * EMBED + k] = embed.q[row + k] * scale;
    }
    linear(emb, T, EMBED, proj, WIDTH, null, x);
    for (let t = 0; t < T; t++) {
      const p = t * WIDTH, s = seg[t] * WIDTH;
      for (let k = 0; k < WIDTH; k++) x[p + k] += pos[p + k] + segment[s + k];
    }
    layerNorm(x, T, WIDTH, weights['norm0.weight'], weights['norm0.bias'], x);
    for (const b of blocks) {
      layerNorm(x, T, WIDTH, b.norm1[0], b.norm1[1], n);
      linear(n, T, WIDTH, b.qkv[0], QKV, b.qkv[1], qkv);
      attend(T);
      linear(att, T, WIDTH, b.out[0], WIDTH, b.out[1], n);
      for (let i = 0, end = T * WIDTH; i < end; i++) x[i] += n[i];
      layerNorm(x, T, WIDTH, b.norm2[0], b.norm2[1], n);
      linear(n, T, WIDTH, b.up[0], FFN, b.up[1], ffn);
      gelu(ffn, T * FFN);
      linear(ffn, T, FFN, b.down[0], WIDTH, b.down[1], n);
      for (let i = 0, end = T * WIDTH; i < end; i++) x[i] += n[i];
    }
    layerNorm(x, T, WIDTH, weights['norm.weight'], weights['norm.bias'], x);
  }

  // Heads on the encoded sequence in `x`: BOS vector and the mean of the latest message, act, carry, bow.
  function heads(seg) {
    const T = seg.length;
    pooled.set(x.subarray(0, WIDTH));
    pooled.fill(0, WIDTH);
    let current = 0;
    for (let t = 0; t < T; t++) {
      if (seg[t] !== 2) continue;
      current++;
      for (let k = 0; k < WIDTH; k++) pooled[WIDTH + k] += x[t * WIDTH + k];
    }
    for (let k = 0; k < WIDTH; k++) pooled[WIDTH + k] /= Math.max(current, 1);

    linear(pooled, 1, 2 * WIDTH, weights['act1.weight'], WIDTH, weights['act1.bias'], hidden);
    gelu(hidden, WIDTH);
    const act = new Float32Array(ACTS.length);
    linear(hidden, 1, WIDTH, weights['act2.weight'], ACTS.length, weights['act2.bias'], act);

    const carry = new Float32Array(T), cw = weights['carry.weight'], cb = weights['carry.bias'][0];
    for (let t = 0; t < T; t++) {
      let a = 0;
      for (let k = 0, p = t * WIDTH; k < WIDTH; k++) a += cw[k] * x[p + k];
      carry[t] = a + cb;
    }

    // bow logits: (bow(pooled) @ embedding^T) + bias, the dot read straight from int8 with the row scale.
    linear(pooled, 1, 2 * WIDTH, weights['bow.weight'], EMBED, weights['bow.bias'], mixed);
    const bow = new Float32Array(VOCAB), bias = weights.bow_bias, { q, scales } = embed;
    for (let v = 0, row = 0; v < VOCAB; v++, row += EMBED) {
      let a = 0, b = 0, k = 0;
      for (; k + 2 <= EMBED; k += 2) { a += q[row + k] * mixed[k]; b += q[row + k + 1] * mixed[k + 1]; }
      if (k < EMBED) a += q[row + k] * mixed[k];
      bow[v] = (a + b) * scales[v] + bias[v];
    }
    return { act, carry, bow };
  }

  function layout(history, message) {
    return buildLayout(c, history, message);
  }

  function read({ history = [], message } = {}) {
    const { ids, seg, hist } = buildLayout(c, history, message);
    if (ids.length > MAX_LEN) fail(`the conversation takes ${ids.length} positions, the model holds ${MAX_LEN}; shorten the recent turns.`);
    forward(ids, seg);
    const { act, carry, bow } = heads(seg);
    const probs = softmax(act);
    let best = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
    return { ids, seg, hist, act, probs, top: ACTS[best], carry, bow };
  }

  // bowBias: the reply-independent part of every bow logit (a shared array: read it, do not write it).
  return { config: c, acts: c.ACTS, bowBias: weights.bow_bias, layout, read };
}
