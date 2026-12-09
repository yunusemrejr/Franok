import { checkPlanForce, createEngine, PLAN_CLASSES } from './engine.mjs';
import { resolveModel, weightFormat } from './config.mjs';
import { Tokenizer } from './tokenizer.mjs';
import { sampleToken } from './sampling.mjs';

const END = 2, USER = 3, ASSISTANT = 4;
const ECHO_THRESHOLD = 0.3;
const KEPT_SESSIONS = 3;
const PREFILL_CHUNK = 16;
let engine, tok, hasCtrl = false, loadedMeta = null, loadedKey = null;
let loading, busy = false, stopped = false;
let live = null; // { session, tokens } describes the state inside the engine
const stored = new Map(); // session -> up to two { tokens, snap }, the newest last; sessions in order of use
const tell = (type, values = {}, transfer = []) => postMessage({ type, ...values }, transfer);

function buildPlanClasses(eng) {
  if (eng?.hasHelm && eng.c?.helm) {
    return {
      ...eng.c.helm.turn_heads,
      mode: eng.c.helm.mode,
      pick: PLAN_CLASSES.pick,
    };
  }
  return PLAN_CLASSES;
}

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
  live = null;
  stored.clear();
  engine = await createEngine(build.single, manifest, bytes, { threads: build.threads, threaded: build.threaded });
  hasCtrl = (manifest.format === 'franok-echo-v3' || manifest.format === 'franok-echo-v4') &&
    typeof engine.ctrlSample === 'function' && Boolean(engine.w?.ctrl_sample);
  tok = new Tokenizer(spec);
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

const startsWith = (ids, prefix) => prefix.length <= ids.length && prefix.every((id, i) => id === ids[i]);

function remember(session, tokens, snap, held) {
  const older = (stored.get(session) ?? []).filter((e) => e.tokens.length < tokens.length && startsWith(tokens, e.tokens)).slice(-1);
  stored.delete(session);
  stored.set(session, [...older, { tokens, snap, held }]);
  while (stored.size > KEPT_SESSIONS) stored.delete(stored.keys().next().value);
}
// Keeps whatever the engine holds for its session before the engine is reused.
function park() {
  if (live?.tokens && engine.position) remember(live.session, live.tokens.slice(), engine.snapshot(), live.held);
  live = null;
}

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

function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function checkIds(ids) {
  if (!Array.isArray(ids) || !ids.length || ids.some((id) => !Number.isInteger(id) || id < 0 || id >= engine.vocab))
    throw Error('The prompt contains an invalid token.');
}

function checkHold(hold) {
  if (hold === undefined) return;
  const count = engine.hasPlan ? (engine.planSizes.get('decision') ?? 0) : PLAN_CLASSES.decision.length;
  if (!hold || !Array.isArray(hold.decision) || !Number.isFinite(hold.min) || hold.min < 0 || hold.min > 1 ||
      [...hold.decision].some((i) => !Number.isInteger(i) || i < 0 || i >= count))
    throw Error('Invalid Plan hold condition.');
}

// A held prompt owns the logits for its final ASSISTANT, even when its session is parked.
function resume(session, ids, force) {
  const current = live?.session === session ? live : null;
  const entries = stored.get(session) ?? [];
  const exactHeld = (e) => e?.held && e.tokens?.length === ids.length && startsWith(ids, e.tokens);
  const held = exactHeld(current) ? current : entries.findLast(exactHeld);
  const sameForce = held && [...engine.planSizes.keys()].every((head) => held.held.plan.forced[head] === force[head]);
  if (sameForce && held === current) return ids.length;
  if (!held && current?.tokens && current.tokens.length < ids.length && startsWith(ids, current.tokens)) return current.tokens.length;
  // When an override changes, replay the prompt exactly as a fresh run, without inheriting earlier overrides.
  const entry = sameForce ? held : held ? null : entries.findLast((e) => e.tokens.length < ids.length && startsWith(ids, e.tokens));
  if (!current) park();
  live = null;
  if (entry) {
    engine.restore(entry.snap);
    live = { session, tokens: entry.tokens.slice(), held: sameForce ? entry.held : undefined };
    return entry.tokens.length;
  }
  engine.reset();
  live = { session, tokens: [] };
  return 0;
}

async function generate({ session, ids, maxTokens, temperature, topP, seed, force, hold }) {
  checkIds(ids);
  const overrides = checkPlanForce(force, engine.hasPlan ? engine.planSizes : undefined);
  checkHold(hold);
  if (Object.keys(overrides).length && (!engine.hasPlan || ids.at(-1) !== ASSISTANT))
    throw Error('Plan overrides require a Plan model and a prompt ending in ASSISTANT.');
  const options = { temperature: Math.min(1.5, Math.max(0, +temperature || 0)), topP: Math.min(1, Math.max(0.15, +topP || 0.89)) };
  const controller = hasCtrl ? { ...options, targetTau: 2.5, minP: 0.05, dryMult: 0.8, dryBase: 1.75, seed: Number.isFinite(seed) ? seed : Math.floor(Math.random() * 4294967296) } : null;
  const limit = Math.max(1, Math.min(4096, Math.floor(+maxTokens) || 80));
  const random = Number.isFinite(seed) ? seeded(seed) : Math.random;
  const reused = resume(session, ids, overrides);
  const total = ids.length - reused;
  const tail = ids.length - 1;
  // Only an exact continuation may use retained logits; a longer prompt gets a new final ASSISTANT.
  const retained = total === 0 ? live.held : null;
  live.held = undefined;
  let logits = retained?.logits;
  for (let at = reused; at < tail && !stopped; ) {
    const to = Math.min(at + PREFILL_CHUNK, tail);
    engine.feed(ids.slice(at, to));
    live.tokens.push(...ids.slice(at, to));
    at = to;
    tell('prefill', { done: at - reused, total });
    await breathe();
  }
  if (total && !stopped) {
    // Kept without the final token, so a regenerated or extended prompt resumes from it.
    if (tail > reused) remember(session, live.tokens.slice(), engine.snapshot());
    engine.setPlanForce(overrides);
    logits = engine.feed([ids[tail]], true);
    live.tokens.push(ids[tail]);
    tell('prefill', { done: total, total });
  }
  let plan = retained?.plan;
  if (!stopped && !plan && ids[tail] === ASSISTANT) {
    const current = engine.lastPlan();
    if (current) {
      const { register, active, forced, ...heads } = current;
      const event = { forced };
      for (const [head, value] of Object.entries(heads)) {
        event[head] = value && typeof value === 'object' ? { top: value.top, p: value.p } : value;
      }
      const user = ids.lastIndexOf(USER);
      plan = { ...event, pick: user < 0 ? [] : engine.lastPick().slice(0, tail - user - 1) };
      const selected = plan.forced?.decision ?? plan.decision?.top;
      const decisionNames = buildPlanClasses(engine).decision || PLAN_CLASSES.decision;
      if (['chart', 'design', 'convert', 'timer', 'compute'].includes(decisionNames[selected]) &&
          Number.isFinite(plan.decision?.p?.[plan.decision.top]) && plan.decision.p[plan.decision.top] < 0.45) plan.lowConfidence = true;
    }
  }
  if (!stopped && ids[tail] === ASSISTANT) {
    if (engine.hasLora && typeof engine.routeLoraFromPlan === 'function') engine.routeLoraFromPlan();
    if (hasCtrl) {
      if (typeof engine.ctrlReset === 'function') engine.ctrlReset();
      if (typeof engine.ctrlConfigure === 'function') engine.ctrlConfigure(controller);
    }
  }
  const telemetry = () => {
    const lora = engine.hasLora && typeof engine.loraInfo === 'function' ? engine.loraInfo() : null;
    const vault = engine.hasVault && typeof engine.vaultInfo === 'function' ? engine.vaultInfo() : null;
    const ctrl = hasCtrl && typeof engine.ctrlInfo === 'function' ? engine.ctrlInfo() : null;
    return {
      ...(lora ? { lora: lora.names.map((name, i) => ({ name, weight: lora.weights[i] })).filter((a) => a.weight > 0) } : {}),
      ...(vault ? { vault: { chunks: vault.numChunks, topChunks: vault.topChunks, nullWeight: vault.nullWeight } } : {}),
      ...(ctrl ? { ctrl: Object.fromEntries(['entropy', 'surprise', 'mirostatMu', 'maxProb', 'dryHits', 'degeneracy'].map((key, i) => [key, ctrl[i]])) } : {}),
    };
  };
  if (!stopped && plan) tell('plan', { ...plan, ...telemetry() });
  const decision = plan?.decision;
  const shouldHold = decision && hold?.decision.includes(decision.top) && decision.p[decision.top] >= hold.min;
  const decoder = new TextDecoder();
  const generated = [];
  const began = performance.now();
  let reason = 'limit';
  if (stopped) {
    reason = 'stop';
    live.held = retained ?? undefined;
  } else if (shouldHold) {
    reason = 'held';
    live.held = retained ?? { logits: Float32Array.from(logits), echo: engine.lastEcho(), plan };
  } else
    for (let i = 0; i < limit; i++) {
      const id = sampleToken(logits, generated, hasCtrl ? controller : options, random, hasCtrl ? engine : null);
      const echo = (i === 0 && retained ? retained.echo : engine.lastEcho()).reduce((best, e) => (!best || e.weight > best.weight ? e : best), null);
      if (id === END) {
        engine.step(id, false);
        live.tokens.push(id);
        reason = 'end';
        break;
      }
      generated.push(id);
      tell('token', {
        id,
        text: decoder.decode(tok.pieces[id], { stream: true }),
        ...telemetry(),
        ...(echo && echo.weight >= ECHO_THRESHOLD && live.tokens[echo.position] === id ? { echo: { position: echo.position, weight: echo.weight } } : {}),
      });
      const last = i + 1 === limit;
      logits = engine.step(id, !last);
      live.tokens.push(id);
      if (stopped) {
        reason = 'stop';
        break;
      }
      await breathe();
    }
  const ms = performance.now() - began;
  tell('done', {
    reason,
    generated: generated.length,
    prefilled: total,
    reused,
    ms,
    tokPerSec: generated.length > 1 ? (generated.length * 1000) / ms : 0,
    position: engine.position,
    ...telemetry(),
  });
}

function snapshot(session) {
  let snap;
  if (live?.session === session) {
    snap = engine.snapshot();
    if (live.tokens) remember(session, live.tokens.slice(), snap.slice(0), live.held);
  } else if (stored.get(session)) snap = stored.get(session).at(-1).snap.slice(0);
  else throw Error('This session has no state to save.');
  tell('snapshot', { session, bytes: snap, position: new Uint32Array(snap, 0, 3)[2] }, [snap]);
}

function restore(session, bytes) {
  if (!(bytes instanceof ArrayBuffer)) throw Error('A snapshot must be an ArrayBuffer.');
  park();
  engine.restore(bytes);
  const tokens = engine.tokensOf(bytes);
  live = { session, tokens };
  if (tokens) remember(session, tokens.slice(), bytes);
  tell('restored', { session, position: engine.position });
}

function stepAll(ids, onStep) {
  checkIds(ids);
  park();
  engine.reset();
  if (!onStep) return engine.feed(ids, true);
  let logits;
  ids.forEach((id, i) => {
    logits = engine.step(id, i === ids.length - 1);
    onStep(i);
  });
  return logits;
}

function predict({ ids, target }) {
  const logits = stepAll(ids);
  let peak = -Infinity;
  for (const v of logits) peak = Math.max(peak, v);
  let sum = 0;
  for (const v of logits) sum += Math.exp(v - peak);
  const p = (id) => Math.exp(logits[id] - peak) / sum;
  const top = Array.from(logits.keys())
    .sort((a, b) => logits[b] - logits[a])
    .slice(0, 5)
    .map((id) => ({ id, text: tok.decode([id]), p: p(id) }));
  const hit = Number.isInteger(target) && target >= 0 && target < logits.length;
  tell('predicted', { top, target: { p: hit ? p(target) : 0, loss: hit ? Math.log(sum) - (logits[target] - peak) : Infinity } });
}

function trace({ ids }) {
  const steps = [];
  stepAll(ids, () => steps.push({ echo: engine.lastEcho(), null: engine.echoNull, delta: engine.deltaTiles() }));
  tell('traced', { steps });
}

function sense({ id, rows }) {
  const width = engine.senseWidth;
  if (!width) throw Error('The loaded model does not support Sense.');
  if (!Array.isArray(rows)) throw Error('Sense rows must be a list.');
  const vectors = new Float32Array(rows.length * width), lang = new Float32Array(rows.length * 2);
  for (let i = 0; i < rows.length; i++) {
    const row = engine.sense(rows[i]);
    vectors.set(row.vector, i * width);
    lang.set(row.lang, i * 2);
  }
  tell('sensed', { id, width, vectors, lang }, [vectors.buffer, lang.buffer]);
}

onmessage = async ({ data }) => {
  if (data.type === 'stop') {
    stopped = true;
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
      plan: buildPlanClasses(engine),
      hasHelm: !!engine.hasHelm,
      planNames: engine.planNames,
      model: loadedMeta?.id,
      modelName: loadedMeta?.name,
      modelRole: loadedMeta?.role,
      file: loadedMeta?.file,
      sense: !!engine.senseWidth,
    });
    if (data.type === 'sense') return sense(data);
    if (busy) throw Error('The model is busy.');
    owned = busy = true;
    stopped = false;
    if (data.type === 'generate') await generate(data);
    else if (data.type === 'snapshot') snapshot(data.session);
    else if (data.type === 'restore') restore(data.session, data.bytes);
    else if (data.type === 'predict') predict(data);
    else if (data.type === 'trace') trace(data);
    else throw Error('Unknown request ' + data.type + '.');
  } catch (e) {
    tell('error', { message: e.message || String(e), ...(data?.type === 'sense' ? { id: data.id } : {}) });
  } finally {
    if (owned) busy = false;
  }
};
