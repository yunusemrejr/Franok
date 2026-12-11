import { createEngine } from './engine.mjs';
import { resolveModel, weightFormat } from './config.mjs';
import { Tokenizer } from './tokenizer.mjs';
import { Runner, planClasses } from './runner.mjs';

let engine, runner, loadedMeta = null, loadedKey = null;
let loading, loadGen = 0, busy = false;
const tell = (type, values = {}, transfer = []) => postMessage({ type, ...values }, transfer);

const yieldTurn = (() => {
  const { port1, port2 } = new MessageChannel();
  return () => new Promise((resolve) => ((port2.onmessage = resolve), port1.postMessage(0)));
})();
let lastYield = 0;
const breathe = async () => {
  if (performance.now() - lastYield < 12) return;
  await yieldTurn();
  lastYield = performance.now();
};

function assetFileName(asset, format) {
  const candidate = asset?.publicUrl || asset?.url || '';
  const base = candidate.split('/').pop()?.split('?')[0] || '';
  return /^model\.[a-z0-9]+$/i.test(base) ? base : 'model.' + format;
}

async function read(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw Error(label + ' returned HTTP ' + r.status + '.');
  return r;
}
const hex = async (bytes) =>
  Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), (x) => x.toString(16).padStart(2, '0')).join('');

// Compute threads need shared memory, which the page only gets when it is cross-origin isolated.
const computeThreads = () =>
  globalThis.crossOriginIsolated === true && typeof SharedArrayBuffer !== 'undefined'
    ? Math.min(4, (navigator.hardwareConcurrency || 1) - 1)
    : 1;

async function runtime() {
  const get = async (name) => (await read('./' + name, 'Runtime')).arrayBuffer();
  const threads = computeThreads();
  const [fast, fastThreaded] = await Promise.all([
    get('franok-relaxed.wasm'),
    threads > 1 ? get('franok-relaxed-threads.wasm').catch(() => null) : Promise.resolve(null),
  ]);
  const relaxed = WebAssembly.validate(fast);
  if (relaxed) return { single: fast, threaded: fastThreaded, threads };
  const [single, threaded] = await Promise.all([
    get('franok.wasm'),
    threads > 1 ? get('franok-threads.wasm').catch(() => null) : Promise.resolve(null),
  ]);
  return { single, threaded, threads };
}

async function download(response, size) {
  const reader = response.body.getReader(), bytes = new Uint8Array(size);
  let at = 0, last = -1;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > size) throw Error('Unexpected model length.');
    bytes.set(value, at);
    at += value.length;
    const pct = Math.floor((100 * at) / size);
    if (pct !== last) tell('download', { pct: (last = pct) });
  }
  if (at !== size) throw Error('Incomplete model download. Please retry.');
  return bytes.buffer;
}

function cacheKeyFor(url, sha256) {
  return sha256 ? url + (url.includes('?') ? '&' : '?') + 'sha256=' + sha256 : url;
}

async function openWeightCache(native) {
  if (native || typeof caches === 'undefined') return null;
  const cache = await caches.open('franok-weights-v2').catch(() => null);
  if (cache) caches.delete('franok-weights-v1').catch(() => {});
  return cache;
}

async function loadWeights(url, expectedSha, expectedBytes, cache) {
  const key = cacheKeyFor(url, expectedSha);
  const hit = await cache?.match(key);
  if (hit) return { bytes: await hit.arrayBuffer(), hit: true, key };
  const response = await read(url, 'Model download');
  if (Number.isInteger(expectedBytes) && expectedBytes > 0) {
    return { bytes: await download(response, expectedBytes), hit: false, key };
  }
  return { response, hit: false, key };
}

async function fetchModel(requestedModel, requestedFormat, gen) {
  const stale = () => gen !== loadGen;
  const release = await (await read('./release.json', 'Release manifest')).json();
  if (stale()) return;
  const resolved = resolveModel(release, requestedModel);
  const format = release.native && requestedFormat && resolved.formats?.[requestedFormat]
    ? requestedFormat
    : weightFormat(release, globalThis.navigator, resolved.id, requestedFormat);
  const asset = resolved.formats?.[format];
  if (!asset) throw Error('Model format ' + format + ' is not available.');
  // Release previous weights and helper threads before fetching/allocating the next model.
  engine?.dispose?.();
  engine = null;
  runner = null;
  loadedMeta = null;
  const tokenizerUrl = resolved.tokenizer || release.tokenizer || './tokenizer.json';
  const url = new URL(asset.url, location.href).href;
  const knownSha = typeof asset.sha256 === 'string' && /^[0-9a-f]{64}$/i.test(asset.sha256) ? asset.sha256.toLowerCase() : '';
  const cachePromise = openWeightCache(release.native);
  const speculativePromise = knownSha
    ? cachePromise.then((cache) => loadWeights(url, knownSha, asset.bytes, cache)).then(
        (result) => ({ ok: true, result }),
        (error) => ({ ok: false, error }),
      )
    : Promise.resolve(null);
  const [manifest, spec, build, cache, speculative] = await Promise.all([
    read(asset.manifest, 'Model manifest').then((r) => r.json()),
    read(tokenizerUrl, 'Tokenizer').then((r) => r.json()),
    runtime(),
    cachePromise,
    speculativePromise,
  ]);
  if (stale()) {
    if (speculative?.ok && speculative.result.response) speculative.result.response.body?.cancel?.().catch(() => {});
    throw Error('Model load was superseded.');
  }
  const manifestSha = typeof manifest.sha256 === 'string' ? manifest.sha256.toLowerCase() : '';
  let bytes, hit = false, cacheKey = cacheKeyFor(url, manifestSha);
  const shaMatches = Boolean(knownSha && manifestSha && knownSha === manifestSha);
  if (speculative && shaMatches) {
    if (speculative.ok) {
      ({ hit, key: cacheKey } = speculative.result);
      if (speculative.result.bytes) {
        if (speculative.result.bytes.byteLength === manifest.bytes) {
          bytes = speculative.result.bytes;
        } else if (hit) {
          await cache?.delete(cacheKey);
        }
      } else if (speculative.result.response) {
        bytes = await download(speculative.result.response, manifest.bytes);
      }
    } else if (asset.bytes === manifest.bytes || !asset.bytes) {
      throw speculative.error;
    }
  } else if (speculative?.ok) {
    if (speculative.result.response) speculative.result.response.body?.cancel?.().catch(() => {});
    if (speculative.result.bytes) {
      // Reuse speculative buffer if its actual SHA-256 matches manifestSha; otherwise release it before re-downloading.
      if (speculative.result.bytes.byteLength === manifest.bytes && (await hex(speculative.result.bytes)) === manifestSha) {
        bytes = speculative.result.bytes;
        hit = false;
      } else {
        speculative.result.bytes = null;
      }
    }
  }
  if (!bytes) {
    if (stale()) throw Error('Model load was superseded.');
    const loaded = await loadWeights(url, manifestSha, manifest.bytes, cache);
    if (stale()) { loaded.response?.body?.cancel?.().catch(() => {}); throw Error('Model load was superseded.'); }
    ({ hit, key: cacheKey } = loaded);
    bytes = loaded.bytes ?? await download(loaded.response, manifest.bytes);
  }
  if (stale()) throw Error('Model load was superseded.');
  if ((await hex(bytes)) !== manifestSha) {
    await cache?.delete(cacheKey);
    throw Error('Weight checksum mismatch. Please retry.');
  }
  if (!hit && cache) await cache.put(cacheKey, new Response(bytes)).catch(() => {});
  if (stale()) throw Error('Model load was superseded.');
  const nextEngine = await createEngine(build.single, manifest, bytes, { threads: build.threads, threaded: build.threaded });
  if (stale()) { nextEngine.dispose?.(); throw Error('Model load was superseded.'); }
  engine?.dispose?.();
  engine = nextEngine;
  const ctrl = manifest.format === 'franok-echo-v3' || manifest.format === 'franok-echo-v4';
  runner = new Runner(engine, new Tokenizer(spec), tell, { ctrl, yieldTurn: breathe });
  loadedMeta = {
    id: resolved.id,
    name: resolved.name,
    role: resolved.role,
    format,
    file: assetFileName(asset, format),
    manifest: asset.manifest,
    bytes: manifest.bytes,
    parameters: resolved.parameters ?? engine.info.params,
  };
}
function load(model, format, reload = false) {
  const key = (model || '') + ':' + (format || '');
  if (loading && (!reload || loadedKey === key)) return loading;
  const gen = ++loadGen;
  loadedKey = key;
  const prev = loading ? loading.catch(() => {}) : Promise.resolve();
  const next = prev.then(() => {
    if (gen !== loadGen) throw Error('Model load was superseded.');
    return fetchModel(model, format, gen);
  }).catch((e) => {
    if (loading === next) { loading = null; loadedKey = null; }
    throw e;
  });
  loading = next;
  return next;
}

onmessage = async ({ data }) => {
  if (data.type === 'stop') {
    if (runner) runner.stopped = true;
    return;
  }
  let owned = false;
  try {
    const wantsReload = data.type === 'load' && Boolean(loading) && loadedKey !== ((data.model || '') + ':' + (data.format || ''));
    if (wantsReload && busy) throw Error('The model is busy.');
    await load(data.model, data.format, wantsReload);
    if (!engine) throw Error('Model load was superseded.');
    const { info } = engine;
    if (data.type === 'load') return tell('ready', {
      format: loadedMeta?.format || info.format,
      relaxed: info.relaxed,
      threads: info.threads,
      ...(info.threadFallback ? { threadFallback: info.threadFallback } : {}),
      params: info.params,
      parameters: loadedMeta?.parameters ?? info.params,
      bytes: info.bytes,
      plan: planClasses(engine),
      hasHelm: !!engine.hasHelm,
      planNames: engine.planNames,
      model: loadedMeta?.id,
      modelName: loadedMeta?.name,
      modelRole: loadedMeta?.role,
      file: loadedMeta?.file,
      sense: !!engine.senseWidth,
    });
    if (data.type === 'sense') return runner.sense(data);
    if (busy) throw Error('The model is busy.');
    owned = busy = true;
    runner.stopped = false;
    if (data.type === 'generate') await runner.generate(data);
    else if (data.type === 'snapshot') runner.snapshot(data.session);
    else if (data.type === 'restore') runner.restore(data.session, data.bytes);
    else if (data.type === 'predict') runner.predict(data);
    else if (data.type === 'trace') runner.trace(data);
    else throw Error('Unknown request ' + data.type + '.');
  } catch (e) {
    tell('error', { message: e.message || String(e), ...(data?.type === 'sense' ? { id: data.id } : {}) });
  } finally {
    if (owned) busy = false;
  }
};
