import { createEngine } from './engine.mjs';
import { resolveModel, weightFormat } from './config.mjs';
import { Tokenizer } from './tokenizer.mjs';
import { Runner, planClasses } from './runner.mjs';

let engine, runner, loadedMeta = null, loadedKey = null;
let loading, busy = false;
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
  const fast = await get('franok-relaxed.wasm');
  const relaxed = WebAssembly.validate(fast);
  const threads = computeThreads();
  const threaded = threads > 1 ? await get(relaxed ? 'franok-relaxed-threads.wasm' : 'franok-threads.wasm').catch(() => null) : null;
  return { single: relaxed ? fast : await get('franok.wasm'), threaded, threads };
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

async function fetchModel(requestedModel, requestedFormat) {
  const release = await (await read('./release.json', 'Release manifest')).json();
  const resolved = resolveModel(release, requestedModel);
  const format = release.native && requestedFormat && resolved.formats?.[requestedFormat]
    ? requestedFormat
    : weightFormat(release, globalThis.navigator, resolved.id, requestedFormat);
  const asset = resolved.formats?.[format];
  if (!asset) throw Error('Model format ' + format + ' is not available.');
  const tokenizerUrl = resolved.tokenizer || release.tokenizer || './tokenizer.json';
  const [manifest, spec, build] = await Promise.all([
    read(asset.manifest, 'Model manifest').then((r) => r.json()),
    read(tokenizerUrl, 'Tokenizer').then((r) => r.json()),
    runtime(),
  ]);
  const url = new URL(asset.url, location.href).href;
  const cacheKey = manifest.sha256 ? url + (url.includes('?') ? '&' : '?') + 'sha256=' + manifest.sha256 : url;
  const cache = release.native || typeof caches === 'undefined' ? null : await caches.open('franok-weights-v2').catch(() => null);
  if (cache) caches.delete('franok-weights-v1').catch(() => {});
  const hit = await cache?.match(cacheKey);
  const bytes = hit ? await hit.arrayBuffer() : await download(await read(url, 'Model download'), manifest.bytes);
  if ((await hex(bytes)) !== manifest.sha256) {
    await cache?.delete(cacheKey);
    throw Error('Weight checksum mismatch. Please retry.');
  }
  if (!hit && cache) await cache.put(cacheKey, new Response(bytes)).catch(() => {});
  engine?.dispose?.();
  runner = null;
  engine = await createEngine(build.single, manifest, bytes, { threads: build.threads, threaded: build.threaded });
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
  loadedKey = key;
  loading = fetchModel(model, format).catch((e) => ((loading = null), (loadedKey = null), Promise.reject(e)));
  return loading;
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
    const { info } = engine;
    if (data.type === 'load') return tell('ready', {
      format: loadedMeta?.format || info.format,
      relaxed: info.relaxed,
      threads: info.threads,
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
