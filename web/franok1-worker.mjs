// WebGPU download & inference worker + reusable main-thread controller for Franok-1.
import { Franok1WebGPU, probeWebGPU, DEFAULT_MAX_CTX, validatePolishManifest } from './franok1-webgpu.mjs';
import { Franok1Tokenizer } from './franok1-tokenizer.mjs';

const CACHE_NAME = 'franok-webgpu-v1';
const SHARD_CONCURRENCY = 2;
const DEFAULT_REPEAT_PENALTY = 1.1;
// The uncertainty head does not separate answerable from unanswerable prompts: on a dev split every threshold that
// abstains on 90% of unanswerable prompts also abstains on ~77% of answerable ones (work/v9/STATE.md). Bias off by default.
const DEFAULT_ABSTAIN_THRESHOLD = 1.0;
const DEFAULT_ABSTAIN_BIAS_SCALE = 0;
const REPEAT_WINDOW = 128;
const LOOP_WINDOW = 24;
const DEFAULT_TEMPERATURE = 0.4;
const DEFAULT_TOP_P = 0.9;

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

async function fetchJson(url, label, signal) {
  const res = await fetch(url, { signal });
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

export function createReplyDecoder(tokenizer, guards = true) {
  const decoder = tokenizer.createStreamDecoder();
  let prefix = '';
  let text = '';
  const append = (piece) => {
    if (guards && !text) {
      if (!/[^\s`]/u.test(piece)) {
        prefix += piece;
        return '';
      }
      piece = prefix + piece;
      prefix = '';
    }
    text += piece;
    return piece;
  };
  return { push: (id) => append(decoder.push(id)), flush: () => append(decoder.flush()), get text() { return text; } };
}

export function isReplyLoop(generated) {
  return generated.length >= LOOP_WINDOW && new Set(generated.slice(-LOOP_WINDOW)).size <= 3;
}

export function sampleNextToken(logits, generated, {
  temperature = DEFAULT_TEMPERATURE,
  topP = DEFAULT_TOP_P,
  guards = true,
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

  if (guards) {
    if (Number.isFinite(repeatPenalty) && repeatPenalty > 1.0) {
      const seen = new Set();
      for (let i = generated.length - 1, count = 0; i >= 0 && count < REPEAT_WINDOW; i--) {
        const id = generated[i];
        if (id < 16 || id >= vocab) continue;
        count++;
        if (seen.has(id)) continue;
        seen.add(id);
        logits[id] = logits[id] > 0 ? logits[id] / repeatPenalty : logits[id] * repeatPenalty;
      }
    }
    const suffix = generated.length - 2;
    for (let i = 0; i < suffix; i++) {
      if (generated[i] === generated[suffix] && generated[i + 1] === generated[suffix + 1]) {
        logits[generated[i + 2]] = -Infinity;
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

  const temp = Math.max(0, Number.isFinite(temperature) ? temperature : DEFAULT_TEMPERATURE);
  if (temp <= 1e-4 || !Number.isFinite(maxVal)) return maxIdx;

  // 5. Softmax + top-p (nucleus) sampling
  const invTemp = 1.0 / temp;
  const pCut = Math.min(1.0, Math.max(1e-4, Number.isFinite(topP) ? topP : DEFAULT_TOP_P));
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
      if (probs[i] === 0) continue;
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
  let loadAbort = null;
  let loadGen = 0;
  let busy = false;
  let stopped = false;

  let liveSession = null;
  let liveTokens = [];
  const resetSessionState = () => {
    liveSession = null;
    liveTokens = [];
  };

  async function handleLoad(data) {
    if (busy) throw new Error('Cannot load while generation is active.');
    const manifestUrl = resolveUrl(data.manifestUrl || './franok1/model-q4.json');
    const tokenizerUrl = resolveUrl(data.tokenizerUrl || './franok1/tokenizer.json');
    const baseUrl = normalizeBaseUrl(data.baseUrl, manifestUrl);
    const maxCtxReq = data.maxCtx || DEFAULT_MAX_CTX;
    const key = JSON.stringify([manifestUrl, tokenizerUrl, baseUrl, maxCtxReq, data.polishUrl, data.polish]);

    if (engine && !engine.deviceLost && !data.force && loadedKey === key && loadedReadyPayload) {
      emit('ready', loadedReadyPayload);
      return;
    }

    const gen = ++loadGen;
    loadAbort?.abort();
    const abort = new AbortController();
    loadAbort = abort;
    const { signal: loadSignal } = abort;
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
      fetchJson(manifestUrl, 'Model manifest', loadSignal),
      fetchJson(tokenizerUrl, 'Tokenizer', loadSignal),
      openShardCache(),
    ]);
    if (isStale()) return;

    const nextTokenizer = new Franok1Tokenizer(tokSpec);
    const shardsMeta = manifest.shards || {};
    const shardEntries = Object.entries(shardsMeta);
    const polishSpec = data.polishUrl ?? data.polish ?? manifest.polish;
    const baseBytes = shardEntries.reduce((sum, [, s]) => sum + (s.bytes || 0), 0);
    let totalBytes = baseBytes;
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

    const loadShardBytes = async (shardKey, shardMeta, signal, shardBase = baseUrl, strictSha = false) => {
      const shardSignal = signal ? AbortSignal.any([signal, loadSignal]) : loadSignal;
      shardSignal.throwIfAborted();
      const shardUrl = resolveUrl(shardMeta.file, shardBase);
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
          shardSignal.throwIfAborted();
          const shaOk = !expectedSha || actualSha === expectedSha || (!strictSha && !actualSha);
          if (sizeOk && shaOk) {
            loadedByShard.set(shardKey, ab.byteLength);
            reportProgress(false);
            return new Uint8Array(ab);
          }
          await cache.delete(cacheKey).catch(() => {});
        }
      }

      shardSignal.throwIfAborted();
      const res = await fetch(shardUrl, { signal: shardSignal });
      if (!res.ok) throw new Error(`Shard "${shardKey}" download failed with HTTP ${res.status}.`);
      const bytes = await streamDownload(res, expectedBytes, (n) => {
        loadedByShard.set(shardKey, n);
        reportProgress(false);
      });
      shardSignal.throwIfAborted();

      if (expectedSha) {
        const actualSha = await sha256Hex(bytes);
        if (strictSha && !actualSha) throw new Error(`SHA-256 verification is unavailable for ${shardKey}.`);
        if (actualSha && actualSha !== expectedSha) throw new Error(`SHA-256 mismatch for shard "${shardKey}".`);
      }

      if (cache) {
        // Response snapshots the bytes, so GPU upload can proceed without an extra JS copy.
        cache.put(cacheKey, new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {});
      }
      return bytes;
    };

    const polishAbort = new AbortController();
    let polishError = null;
    const polishFailed = (error) => {
      polishError = error?.message || String(error);
      loadedByShard.delete('polish');
      totalBytes = baseBytes;
      reportProgress();
    };
    const loadPolish = async () => {
      if (!polishSpec) return null;
      const signal = AbortSignal.any([loadSignal, polishAbort.signal, AbortSignal.timeout(120_000)]);
      const path = typeof polishSpec === 'string' ? polishSpec : polishSpec.manifest;
      const inline = polishSpec.format === 'franok1-polish-v1';
      if (!inline && (typeof path !== 'string' || !path)) throw new Error('Polish manifest URL is missing.');
      const polishUrl = inline ? baseUrl : resolveUrl(path, baseUrl);
      const meta = validatePolishManifest(inline ? polishSpec : await fetchJson(polishUrl, 'Polish manifest', signal));
      if ((polishSpec.bytes != null && polishSpec.bytes !== meta.bytes) ||
          (polishSpec.sha256 != null && String(polishSpec.sha256).toLowerCase() !== meta.sha256.toLowerCase())) {
        throw new Error('Polish metadata does not match the release.');
      }
      totalBytes += meta.bytes;
      reportProgress();
      const bytes = await loadShardBytes('polish', meta, signal, polishUrl, true);
      return { meta, bytes };
    };
    reportProgress(true);
    const pendingPolish = loadPolish().catch((error) => { polishFailed(error); return null; });
    let nextEngine;
    try {
      nextEngine = await Franok1WebGPU.create(manifest, loadShardBytes, {
        maxCtx: maxCtxReq,
        concurrency: SHARD_CONCURRENCY,
      });
      if (isStale()) return;
      const polish = await pendingPolish;
      if (isStale()) return;
      if (polish) {
        try { await nextEngine.mountPolish(polish.meta, polish.bytes); }
        catch (error) { polishFailed(error); }
      }
      if (isStale()) return;
    } finally {
      polishAbort.abort();
      if (isStale()) nextEngine?.dispose();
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
      contextLimit: nextEngine.config.maxPositionEmbeddings,
      polish: Boolean(nextEngine.polish),
      ...(polishError && { polishError }),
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
    const generation = loadGen;
    const current = engine;
    const codec = tokenizer;

    try {
      const session = data.session ?? 'default';
      const contextLimit = current.config.maxPositionEmbeddings;
      const maxTokens = Math.max(1, Math.min(4096, contextLimit - 2, Math.floor(Number(data.maxTokens) || 256)));
      const maxInputTokens = contextLimit - maxTokens;
      const { ids: promptIds, droppedTurns } = Array.isArray(data.ids)
        ? { ids: data.ids, droppedTurns: 0 }
        : codec.packPrompt(data.turns, { maxInputTokens, system: data.system });
      const promptStats = { inputTokens: promptIds.length, droppedTurns, contextLimit };

      if (!promptIds.length) {
        throw new Error('Prompt tokenized to an empty token sequence.');
      }
      if (promptIds.length > maxInputTokens) {
        throw Object.assign(new Error(`The prompt exceeds the ${maxInputTokens}-token input budget.`), { code: 'context-length' });
      }

      const temperature = data.temperature !== undefined ? Number(data.temperature) : DEFAULT_TEMPERATURE;
      const topP = data.topP !== undefined ? Number(data.topP) : DEFAULT_TOP_P;
      const guards = data.guards !== false;
      const usePolish = data.polish !== false && Boolean(current.polish);
      const repeatPenalty = data.repeatPenalty !== undefined ? Number(data.repeatPenalty) : DEFAULT_REPEAT_PENALTY;
      const abstainThreshold = data.abstainThreshold != null ? Number(data.abstainThreshold) : DEFAULT_ABSTAIN_THRESHOLD;
      const abstainBiasScale = data.abstainBiasScale !== undefined ? Number(data.abstainBiasScale) : DEFAULT_ABSTAIN_BIAS_SCALE;
      const eosId = current.config.eosTokenId ?? EOS_ID;
      const abstainId = current.config.abstainTokenId ?? 10;

      // Prefix reuse when continuing the same live session.
      let reused = 0;
      let logits = null;
      let uncertainty = 0;

      if (
        session === liveSession &&
        liveTokens.length > 0 &&
        liveTokens.length < promptIds.length &&
        liveTokens.length === current.pos &&
        startsWith(promptIds, liveTokens)
      ) {
        reused = liveTokens.length;
      } else {
        current.reset();
        liveSession = session;
        liveTokens = [];
      }
      const toPrefill = promptIds.slice(reused);
      const totalPrefill = toPrefill.length;
      let prefilled = 0;

      if (totalPrefill > 0 && !stopped) {
        const res = await current.prefill(toPrefill, true, (done, total) => {
          if (generation !== loadGen) return false;
          const added = toPrefill.slice(prefilled, done);
          for (let i = 0; i < added.length; i++) liveTokens.push(added[i]);
          prefilled = done;
          emit('prefill', { done, total, reused, ...promptStats });
          return !stopped;
        }, usePolish);
        if (generation !== loadGen) return;
        if (res && !stopped) {
          logits = res.logits;
          uncertainty = res.uncertainty;
        }
      } else if (totalPrefill === 0) {
        emit('prefill', { done: 0, total: 0, reused, ...promptStats });
      }

      const decoder = createReplyDecoder(codec, guards);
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
            guards,
            repeatPenalty,
            uncertainty,
            abstainThreshold,
            abstainBiasScale,
            abstainTokenId: abstainId,
          });

          if (STOP_IDS.has(tokId) || tokId === eosId) {
            if (tokId === eosId) {
              await current.step(tokId, false);
              if (generation !== loadGen) return;
              liveTokens.push(tokId);
            }
            reason = 'end';
            break;
          }

          generated.push(tokId);
          const piece = decoder.push(tokId);
          if (piece && ttftMs === null) ttftMs = performance.now() - tStart;
          emit('token', { id: tokId, text: piece });

          const looping = guards && isReplyLoop(generated);
          const isLast = stepIdx + 1 === maxTokens || stopped || looping;
          const next = await current.step(tokId, !isLast, usePolish);
          if (generation !== loadGen) return;
          liveTokens.push(tokId);

          if (stopped) {
            reason = 'stop';
            break;
          }
          if (looping) {
            reason = 'loop';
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
        ...promptStats,
        ttftMs,
        elapsedMs,
        tokensPerSecond,
        position: current.pos,
        reason,
        uncertainty,
        polish: usePolish,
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
    loadAbort?.abort();
    loadAbort = null;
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
      if (data.type === 'load') loadAbort?.abort();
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
