// WebGPU download & inference worker + reusable main-thread controller for Franok-1.
import { Franok1WebGPU, probeWebGPU, DEFAULT_MAX_CTX } from './franok1-webgpu.mjs';
import { Franok1Tokenizer } from './franok1-tokenizer.mjs';

const CACHE_NAME = 'franok-webgpu-v1';
const SHARD_CONCURRENCY = 2;
const DEFAULT_REPEAT_PENALTY = 1.1;
const DEFAULT_ABSTAIN_THRESHOLD = 0.5;
const DEFAULT_ABSTAIN_BIAS_SCALE = 10.0;
const REPEAT_WINDOW = 128;

// Special token IDs in Franok-1 tokenizer (0..15):
// 0=pad, 1=bos, 2=end, 3=user, 4=assistant, 5=en, 6=tr, 7=system,
// 8=<think>, 9=</think>, 10=<|abstain|>, 11..15=reserved.
const BOS_ID = 1;
const EOS_ID = 2;
const USER_ID = 3;
const STOP_IDS = new Set([BOS_ID, EOS_ID, USER_ID]);
const DISALLOWED_SPECIAL_IDS = new Set([0, 4, 5, 6, 7, 11, 12, 13, 14, 15]);

const startsWith = (arr, prefix) =>
  prefix.length <= arr.length && prefix.every((v, i) => arr[i] === v);

async function sha256Hex(buffer) {
  if (!globalThis.crypto?.subtle) return null;
  const digest = await globalThis.crypto.subtle.digest('SHA-256', buffer);
  const bytes = new Uint8Array(digest);
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, '0');
  }
  return out;
}

function resolveUrl(rel, base) {
  const href = base || globalThis.location?.href || import.meta.url;
  return href ? new URL(rel, href).href : rel;
}

function normalizeBaseUrl(baseUrl, manifestUrl) {
  if (baseUrl) {
    const resolved = resolveUrl(baseUrl);
    return resolved.endsWith('/') ? resolved : resolved + '/';
  }
  return resolveUrl(manifestUrl);
}

async function fetchJson(url, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${label} failed with HTTP ${res.status}.`);
  return res.json();
}

async function openShardCache() {
  if (typeof caches === 'undefined') return null;
  return caches.open(CACHE_NAME).catch(() => null);
}

function cacheKeyFor(url, sha256) {
  if (!sha256) return url;
  return url + (url.includes('?') ? '&' : '?') + 'sha256=' + sha256.toLowerCase();
}

async function streamDownload(response, expectedBytes, onBytes) {
  const body = response.body;
  if (!body || typeof body.getReader !== 'function') {
    const ab = await response.arrayBuffer();
    if (Number.isInteger(expectedBytes) && expectedBytes > 0 && ab.byteLength !== expectedBytes) {
      throw new Error(`Shard size mismatch: got ${ab.byteLength}, expected ${expectedBytes}.`);
    }
    onBytes(ab.byteLength);
    return new Uint8Array(ab);
  }

  const reader = body.getReader();
  const hasSize = Number.isInteger(expectedBytes) && expectedBytes > 0;
  let out = hasSize ? new Uint8Array(expectedBytes) : null;
  const chunks = hasSize ? null : [];
  let loaded = 0;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (hasSize) {
      if (loaded + value.byteLength > expectedBytes) {
        await reader.cancel().catch(() => {});
        throw new Error(`Shard download exceeded expected ${expectedBytes} bytes.`);
      }
      out.set(value, loaded);
    } else {
      chunks.push(value);
    }
    loaded += value.byteLength;
    onBytes(loaded);
  }

  if (hasSize) {
    if (loaded !== expectedBytes) {
      throw new Error(`Incomplete shard download: got ${loaded} of ${expectedBytes} bytes.`);
    }
    return out;
  }

  out = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

function createStreamDecoder(tokenizer) {
  const hasPieces = Array.isArray(tokenizer?.pieces);
  const textDecoder = hasPieces ? new TextDecoder('utf-8') : null;
  const ids = [];
  let emittedText = '';

  return {
    push(id) {
      if (hasPieces) {
        const piece = tokenizer.pieces[id];
        if (piece instanceof Uint8Array) {
          const chunk = textDecoder.decode(piece, { stream: true });
          emittedText += chunk;
          return chunk;
        }
        if (typeof piece === 'string') {
          emittedText += piece;
          return piece;
        }
      }
      ids.push(id);
      if (typeof tokenizer?.decode === 'function') {
        const full = tokenizer.decode(ids, { skipSpecialTokens: false });
        // Hold back incomplete trailing UTF-8 replacement character until next byte arrives.
        const safeFull = full.endsWith('\uFFFD') ? full.slice(0, -1) : full;
        if (safeFull.length > emittedText.length && safeFull.startsWith(emittedText)) {
          const delta = safeFull.slice(emittedText.length);
          emittedText = safeFull;
          return delta;
        }
      }
      return '';
    },
    flush() {
      if (hasPieces) {
        const tail = textDecoder.decode();
        emittedText += tail;
        return tail;
      }
      if (typeof tokenizer?.decode === 'function' && ids.length) {
        const full = tokenizer.decode(ids, { skipSpecialTokens: false });
        if (full.length > emittedText.length && full.startsWith(emittedText)) {
          const delta = full.slice(emittedText.length);
          emittedText = full;
          return delta;
        }
      }
      return '';
    },
    get text() {
      return emittedText;
    },
  };
}

function sampleNextToken(logits, generated, {
  temperature = 0.6,
  topP = 0.9,
  repeatPenalty = DEFAULT_REPEAT_PENALTY,
  uncertainty = 0,
  abstainThreshold = DEFAULT_ABSTAIN_THRESHOLD,
  abstainBiasScale = DEFAULT_ABSTAIN_BIAS_SCALE,
  abstainTokenId = 10,
} = {}) {
  const vocab = logits.length;

  // 1. Uncertainty abstain logit bias (parity with training/franok1/model.py). `<|abstain|>` is trained as a single
  //    prefix token that opens a reply, so the bias applies to the first reply token only; applied at every step it
  //    wins every time and the model emits invisible abstain tokens until the token limit.
  if (
    generated.length === 0 &&
    Number.isFinite(abstainThreshold) &&
    abstainThreshold < 1.0 &&
    Number.isFinite(uncertainty) &&
    uncertainty > abstainThreshold &&
    abstainTokenId >= 0 &&
    abstainTokenId < vocab
  ) {
    const shift = abstainBiasScale * (uncertainty - abstainThreshold) / Math.max(1.0 - abstainThreshold, 1e-6);
    logits[abstainTokenId] += shift;
  }

  // 2. Repetition penalty over recent generated non-special tokens
  if (Number.isFinite(repeatPenalty) && repeatPenalty > 1.0 && generated.length > 0) {
    const start = Math.max(0, generated.length - REPEAT_WINDOW);
    const seen = new Set();
    for (let i = start; i < generated.length; i++) {
      const id = generated[i];
      if (id >= 16 && id < vocab && !seen.has(id)) {
        seen.add(id);
        logits[id] = logits[id] > 0 ? logits[id] / repeatPenalty : logits[id] * repeatPenalty;
      }
    }
  }

  // 3. Mask disallowed control/reserved special tokens
  for (const id of DISALLOWED_SPECIAL_IDS) {
    if (id < vocab) logits[id] = -Infinity;
  }
  if (generated.length > 0 && abstainTokenId >= 0 && abstainTokenId < vocab) logits[abstainTokenId] = -Infinity;

  // 4. Find argmax (and maxLogit)
  let maxIdx = EOS_ID;
  let maxVal = -Infinity;
  for (let i = 0; i < vocab; i++) {
    const v = logits[i];
    if (v > maxVal) {
      maxVal = v;
      maxIdx = i;
    }
  }

  const temp = Math.max(0, Number.isFinite(temperature) ? temperature : 0.6);
  if (temp <= 1e-4 || !Number.isFinite(maxVal)) return maxIdx;

  // 5. Softmax + top-p (nucleus) sampling
  const invTemp = 1.0 / temp;
  const pCut = Math.min(1.0, Math.max(1e-4, Number.isFinite(topP) ? topP : 0.9));
  let sumExp = 0.0;
  const probs = new Float32Array(vocab);
  for (let i = 0; i < vocab; i++) {
    const v = logits[i];
    if (v === -Infinity) continue;
    const e = Math.exp((v - maxVal) * invTemp);
    probs[i] = e;
    sumExp += e;
  }
  if (!(sumExp > 0)) return maxIdx;

  if (pCut >= 0.9999) {
    let r = Math.random() * sumExp;
    for (let i = 0; i < vocab; i++) {
      r -= probs[i];
      if (r <= 0) return i;
    }
    return maxIdx;
  }

  // Filter negligible tail (< 1e-7 of total mass) before sorting for fast O(k log k) nucleus selection.
  const floor = sumExp * 1e-7;
  const candidates = [];
  for (let i = 0; i < vocab; i++) {
    if (probs[i] > floor || i === maxIdx) candidates.push(i);
  }
  candidates.sort((a, b) => probs[b] - probs[a]);

  const target = sumExp * pCut;
  let cum = 0.0;
  let keep = 0;
  while (keep < candidates.length && cum < target) {
    cum += probs[candidates[keep++]];
  }
  if (keep === 0) return maxIdx;

  let draw = Math.random() * cum;
  for (let i = 0; i < keep; i++) {
    const id = candidates[i];
    draw -= probs[id];
    if (draw <= 0) return id;
  }
  return candidates[0];
}

// ---------------------------------------------------------------------------
// Reusable Franok-1 controller (runs in Worker OR on main thread)
// ---------------------------------------------------------------------------

export function createFranok1Controller(emit) {
  let engine = null;
  let tokenizer = null;
  let loadedKey = null;
  let loadedReadyPayload = null;
  let loadGen = 0;
  let busy = false;
  let stopped = false;

  let liveSession = null;
  let liveTokens = [];
  let lastLogits = null;
  let lastUncertainty = 0;

  const resetSessionState = () => {
    liveSession = null;
    liveTokens = [];
    lastLogits = null;
    lastUncertainty = 0;
  };

  async function handleLoad(data) {
    if (busy) throw new Error('Cannot load while generation is active.');
    const manifestUrl = resolveUrl(data.manifestUrl || './franok1/model-q4.json');
    const tokenizerUrl = resolveUrl(data.tokenizerUrl || './franok1/tokenizer.json');
    const baseUrl = normalizeBaseUrl(data.baseUrl, manifestUrl);
    const maxCtxReq = data.maxCtx || DEFAULT_MAX_CTX;
    const key = `${manifestUrl}|${tokenizerUrl}|${baseUrl}|${maxCtxReq}`;

    if (engine && !data.force && loadedKey === key && loadedReadyPayload) {
      emit('ready', loadedReadyPayload);
      return;
    }

    const gen = ++loadGen;
    const isStale = () => gen !== loadGen;

    // 1. Check WebGPU availability up front so callers can cleanly fall back.
    const probe = await probeWebGPU();
    if (isStale()) return;
    if (!probe.supported) {
      emit('error', {
        code: 'no-webgpu',
        message: probe.reason || 'WebGPU is not available in this browser.',
      });
      return;
    }

    // Release previous engine before allocating new GPU buffers.
    engine?.dispose();
    engine = null;
    tokenizer = null;
    loadedKey = null;
    loadedReadyPayload = null;
    resetSessionState();

    // 2. Fetch manifest, tokenizer spec, and open Cache API in parallel.
    const [manifest, tokSpec, cache] = await Promise.all([
      fetchJson(manifestUrl, 'Model manifest'),
      fetchJson(tokenizerUrl, 'Tokenizer'),
      openShardCache(),
    ]);
    if (isStale()) return;

    const nextTokenizer = new Franok1Tokenizer(tokSpec);
    const shardsMeta = manifest.shards || {};
    const shardEntries = Object.entries(shardsMeta);
    const totalBytes = shardEntries.reduce((sum, [, s]) => sum + (s.bytes || 0), 0);
    const loadedByShard = new Map(shardEntries.map(([k]) => [k, 0]));
    let lastPct = -1;
    let lastEmitAt = 0;

    const reportProgress = (force = false) => {
      if (isStale()) return;
      let loadedBytes = 0;
      for (const n of loadedByShard.values()) loadedBytes += n;
      const pct = totalBytes > 0 ? Math.min(100, Math.floor((100 * loadedBytes) / totalBytes)) : 100;
      const now = performance.now();
      if (force || pct !== lastPct || now - lastEmitAt >= 80) {
        lastPct = pct;
        lastEmitAt = now;
        emit('download', { pct, loadedBytes, totalBytes });
      }
    };

    const loadShardBytes = async (shardKey, shardMeta, signal) => {
      if (isStale()) throw new Error('Model load was superseded.');
      const shardUrl = resolveUrl(shardMeta.file, baseUrl);
      const expectedSha = typeof shardMeta.sha256 === 'string' && /^[0-9a-f]{64}$/i.test(shardMeta.sha256)
        ? shardMeta.sha256.toLowerCase()
        : '';
      const expectedBytes = shardMeta.bytes;
      const cacheKey = cacheKeyFor(shardUrl, expectedSha);

      // Try Cache API first, verifying byte length and SHA-256.
      if (cache) {
        const hit = await cache.match(cacheKey).catch(() => null);
        if (hit) {
          const ab = await hit.arrayBuffer();
          const sizeOk = !Number.isInteger(expectedBytes) || ab.byteLength === expectedBytes;
          const actualSha = expectedSha ? await sha256Hex(ab) : null;
          const shaOk = !expectedSha || !actualSha || actualSha === expectedSha;
          if (sizeOk && shaOk) {
            loadedByShard.set(shardKey, ab.byteLength);
            reportProgress(false);
            return new Uint8Array(ab);
          }
          await cache.delete(cacheKey).catch(() => {});
        }
      }

      if (isStale()) throw new Error('Model load was superseded.');
      const res = await fetch(shardUrl, { signal });
      if (!res.ok) throw new Error(`Shard "${shardKey}" download failed with HTTP ${res.status}.`);
      const bytes = await streamDownload(res, expectedBytes, (n) => {
        loadedByShard.set(shardKey, n);
        reportProgress(false);
      });
      if (isStale()) throw new Error('Model load was superseded.');

      if (expectedSha) {
        const actualSha = await sha256Hex(bytes);
        if (actualSha && actualSha !== expectedSha) {
          throw new Error(`SHA-256 mismatch for shard "${shardKey}": expected ${expectedSha.slice(0, 12)}..., got ${actualSha.slice(0, 12)}...`);
        }
      }

      if (cache) {
        // Put a copy in Cache API asynchronously without blocking GPU upload.
        const copy = bytes.slice();
        cache.put(cacheKey, new Response(copy, { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {});
      }
      return bytes;
    };

    reportProgress(true);
    const nextEngine = await Franok1WebGPU.create(manifest, loadShardBytes, {
      maxCtx: maxCtxReq,
      concurrency: SHARD_CONCURRENCY,
    });
    if (isStale()) {
      nextEngine.dispose();
      return;
    }

    reportProgress(true);
    engine = nextEngine;
    tokenizer = nextTokenizer;
    loadedKey = key;
    loadedReadyPayload = {
      backend: 'webgpu',
      adapter: nextEngine.adapterInfo || probe.info,
      totalBytes,
      maxCtx: nextEngine.maxCtx,
    };
    emit('ready', loadedReadyPayload);
  }

  async function handleGenerate(data) {
    if (!engine || !tokenizer) {
      throw new Error('Model is not loaded yet.');
    }
    if (busy) {
      throw new Error('The model is currently busy generating.');
    }

    busy = true;
    stopped = false;
    const tStart = performance.now();

    try {
      const session = data.session ?? 'default';
      const promptIds = Array.isArray(data.ids)
        ? data.ids.slice()
        : tokenizer.buildPrompt(data.turns || []);

      if (!Array.isArray(promptIds) || promptIds.length === 0) {
        throw new Error('Prompt tokenized to an empty token sequence.');
      }

      const maxTokens = Math.max(1, Math.min(4096, Math.floor(Number(data.maxTokens) || 256)));
      const temperature = data.temperature !== undefined ? Number(data.temperature) : 0.6;
      const topP = data.topP !== undefined ? Number(data.topP) : 0.9;
      const repeatPenalty = data.repeatPenalty !== undefined ? Number(data.repeatPenalty) : DEFAULT_REPEAT_PENALTY;
      const abstainThreshold = data.abstainThreshold != null ? Number(data.abstainThreshold) : DEFAULT_ABSTAIN_THRESHOLD;
      const abstainBiasScale = data.abstainBiasScale !== undefined ? Number(data.abstainBiasScale) : DEFAULT_ABSTAIN_BIAS_SCALE;
      const eosId = engine.config.eosTokenId ?? EOS_ID;
      const abstainId = engine.config.abstainTokenId ?? 10;

      // Prefix reuse when continuing the same live session.
      let reused = 0;
      let logits = null;
      let uncertainty = 0;

      if (
        session === liveSession &&
        liveTokens.length > 0 &&
        liveTokens.length === engine.pos &&
        startsWith(promptIds, liveTokens)
      ) {
        reused = liveTokens.length;
        if (reused === promptIds.length && lastLogits) {
          logits = Float32Array.from(lastLogits);
          uncertainty = lastUncertainty;
        } else if (reused === promptIds.length) {
          // Exact prefix without retained logits: must replay cleanly.
          reused = 0;
          engine.reset();
          liveTokens = [];
        }
      } else {
        engine.reset();
        liveSession = session;
        liveTokens = [];
      }
      lastLogits = null;

      const toPrefill = promptIds.slice(reused);
      const totalPrefill = toPrefill.length;
      let prefilled = 0;

      if (totalPrefill > 0 && !stopped) {
        const res = await engine.prefill(toPrefill, true, (done, total) => {
          const added = toPrefill.slice(prefilled, done);
          for (let i = 0; i < added.length; i++) liveTokens.push(added[i]);
          prefilled = done;
          emit('prefill', { done, total });
          return !stopped;
        });
        if (res && !stopped) {
          logits = res.logits;
          uncertainty = res.uncertainty;
        }
      } else if (totalPrefill === 0) {
        emit('prefill', { done: 0, total: 0 });
      }

      const decoder = createStreamDecoder(tokenizer);
      const generated = [];
      const tDecodeStart = performance.now();
      let ttftMs = null;
      let reason = stopped ? 'stop' : 'limit';

      if (!stopped && logits) {
        for (let stepIdx = 0; stepIdx < maxTokens; stepIdx++) {
          if (stopped) {
            reason = 'stop';
            break;
          }

          const tokId = sampleNextToken(logits, generated, {
            temperature,
            topP,
            repeatPenalty,
            uncertainty,
            abstainThreshold,
            abstainBiasScale,
            abstainTokenId: abstainId,
          });

          if (STOP_IDS.has(tokId) || tokId === eosId) {
            if (tokId === eosId) {
              await engine.step(tokId, false);
              liveTokens.push(tokId);
            }
            reason = 'end';
            break;
          }

          generated.push(tokId);
          const piece = decoder.push(tokId);
          if (ttftMs === null) ttftMs = performance.now() - tStart;
          emit('token', { id: tokId, text: piece });

          const isLast = stepIdx + 1 === maxTokens || stopped;
          const next = await engine.step(tokId, !isLast);
          liveTokens.push(tokId);

          if (stopped) {
            reason = 'stop';
            break;
          }
          if (!isLast && next) {
            logits = next.logits;
            uncertainty = next.uncertainty;
          }
        }
      }

      const tail = decoder.flush();
      if (tail) emit('token', { id: -1, text: tail });

      const now = performance.now();
      const elapsedMs = now - tStart;
      if (ttftMs === null) ttftMs = elapsedMs;
      const decodeMs = Math.max(0, now - tDecodeStart);
      const tokensPerSecond = generated.length > 0 && decodeMs > 0
        ? generated.length / (decodeMs / 1000)
        : 0;

      emit('done', {
        text: decoder.text,
        generated: generated.length,
        prefilled,
        reused,
        ttftMs,
        elapsedMs,
        tokensPerSecond,
        position: engine?.pos ?? 0,
        reason,
        uncertainty,
      });
    } finally {
      busy = false;
    }
  }

  function handleStop() {
    stopped = true;
  }

  function handleDispose() {
    loadGen++;
    stopped = true;
    engine?.dispose();
    engine = null;
    tokenizer = null;
    loadedKey = null;
    loadedReadyPayload = null;
    resetSessionState();
  }

  async function handleMessage(data) {
    if (!data || typeof data !== 'object') return;
    if (data.type === 'stop') {
      handleStop();
      return;
    }
    if (data.type === 'dispose') {
      handleDispose();
      return;
    }
    let operationGen = loadGen;
    try {
      if (data.type === 'load') {
        const loading = handleLoad(data);
        operationGen = loadGen;
        await loading;
      } else if (data.type === 'generate') {
        await handleGenerate(data);
      } else {
        throw new Error(`Unknown request type "${data.type}".`);
      }
    } catch (err) {
      if (operationGen !== loadGen) return;
      emit('error', {
        code: err?.code || 'runtime-error',
        message: err?.message || String(err),
      });
    }
  }

  return {
    handleMessage,
    stop: handleStop,
    dispose: handleDispose,
  };
}

// ---------------------------------------------------------------------------
// Client helper: Dedicated Worker with transparent main-thread WebGPU fallback
// ---------------------------------------------------------------------------

export function createFranok1Client({ workerUrl, mode = 'auto' } = {}) {
  let onmessageHandler = null;
  let onerrorHandler = null;
  let worker = null;
  let localController = null;
  let activeMode = null;
  let lastLoadMsg = null;
  let terminated = false;

  const dispatchMessage = (data) => {
    if (terminated) return;
    onmessageHandler?.({ data });
  };

  const startMainThread = () => {
    if (worker) {
      try { worker.terminate(); } catch {}
      worker = null;
    }
    activeMode = 'main';
    localController = createFranok1Controller((type, payload = {}) => {
      queueMicrotask(() => dispatchMessage({ type, ...payload }));
    });
  };

  const startWorker = () => {
    const url = workerUrl || new URL('./franok1-worker.mjs', import.meta.url);
    worker = new Worker(url, { type: 'module' });
    activeMode = 'worker';
    worker.onerror = (ev) => {
      if (terminated) return;
      onerrorHandler?.(ev);
    };
    worker.onmessage = ({ data }) => {
      if (terminated) return;
      // Seamless fallback if Worker lacks navigator.gpu while main window exposes it.
      if (
        mode === 'auto' &&
        data?.type === 'error' &&
        data?.code === 'no-webgpu' &&
        lastLoadMsg &&
        typeof globalThis.navigator?.gpu !== 'undefined'
      ) {
        const replay = lastLoadMsg;
        lastLoadMsg = null;
        startMainThread();
        localController.handleMessage(replay);
        return;
      }
      if (data?.type === 'ready') lastLoadMsg = null;
      dispatchMessage(data);
    };
  };

  if (mode === 'main' || typeof Worker === 'undefined') {
    startMainThread();
  } else {
    startWorker();
  }

  return {
    get mode() {
      return activeMode;
    },
    get onmessage() {
      return onmessageHandler;
    },
    set onmessage(fn) {
      onmessageHandler = fn;
    },
    get onerror() {
      return onerrorHandler;
    },
    set onerror(fn) {
      onerrorHandler = fn;
    },
    postMessage(msg) {
      if (terminated) return;
      if (msg?.type === 'load') lastLoadMsg = msg;
      if (worker) {
        worker.postMessage(msg);
      } else if (localController) {
        localController.handleMessage(msg);
      }
    },
    terminate() {
      terminated = true;
      if (worker) {
        try { worker.postMessage({ type: 'dispose' }); } catch {}
        try { worker.terminate(); } catch {}
        worker = null;
      }
      if (localController) {
        localController.dispose();
        localController = null;
      }
    },
  };
}

// ---------------------------------------------------------------------------
// Dedicated Web Worker entrypoint (only activates inside a WorkerGlobalScope)
// ---------------------------------------------------------------------------

const isWorkerScope =
  typeof WorkerGlobalScope !== 'undefined' &&
  typeof self !== 'undefined' &&
  self instanceof WorkerGlobalScope;

if (isWorkerScope) {
  const controller = createFranok1Controller((type, payload = {}) => {
    self.postMessage({ type, ...payload });
  });
  self.onmessage = ({ data }) => {
    controller.handleMessage(data);
  };
}
