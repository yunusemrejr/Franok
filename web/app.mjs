import { createLexicon, dictionaryRequest } from './lexicon.mjs';
import { passageEvidence } from './passages.mjs';
import { recallEvidence, edgeEvidence } from './evidence.mjs';
import { checkedFact, isFactPrompt, loadFactHead } from './franok1-fact-head.mjs';
import { calculate } from './calculator.mjs';
import { blot } from './blot.mjs';
import { signature } from './signature.mjs';
import { pointsAtOtherLanguage } from './language.mjs';
import { bindDiagram } from './diagram.mjs';
import { buildPrompt, retrieve, recallMessage, excerpt } from './session.mjs';
import { renderReply } from './reply.mjs';
import { readPlan, planBars, bars, picked, note, keys } from './planview.mjs';
import { render as renderMade, wholeWords } from './make.mjs';
import { respond, consult, loadKnowledge, understand } from './mind/mind.mjs';
import { fold, guessLanguage } from './mind/text.mjs';
import { act, holdable } from './mind/tools.mjs';
import { createMeaningSearch, senseIds } from './semantic.mjs';
import { Tokenizer } from './tokenizer.mjs';
import { defaults, settings, releaseModels, resolveModel, availableFormats, weightFormat } from './config.mjs';
import { loadSessions, saveSession, saveDraft, removeSession, activeId, setActive, loadState, saveState } from './store.mjs';

const $ = (id) => document.getElementById(id);
const resting = blot(signature);
$('welcome').prepend(resting.el);
const make = () => ({ id: crypto.randomUUID(), lang: 'en', turns: [], draft: '', options: {}, updated: Date.now() });
const title = (s) => s.name || s.turns.find((t) => t.role === 'user')?.text.slice(0, 60) || 'New conversation';
const sessions = await loadSessions();
let current = sessions.find((s) => s.id === activeId()) || sessions[0] || make();
let view, worker, pending, ready, tokenizerPromise, tokenizerUrl, job, tok, meaning, senseCalls = 0, loadedInfo = null;
// Class names of the Plan/Helm heads, sent by the runtime once the weights are loaded; kept so saved plans draw before that.
let planNames = null;
try { planNames = JSON.parse(localStorage.getItem('franok.plan')); } catch { /* Discard a damaged cache. */ }
const mounted = new Map();
const scratch = 'franok-scratch';
const sessionState = new Set();
const release = await fetch('./release.json').then((r) => r.ok ? r.json() : {}).catch(() => ({}));
const models = releaseModels(release);
const primaryWebModel = models.find((m) => m.id === 'v2' || m.id === 'franok-2') || models.find((m) => m.id === release.defaultModel) || models[0] || null;
const logicWebModel = models.find((m) => m.id === 'v2-logic' || m.id === 'franok-2-logic' || /\blogic\b/i.test(m.name || '')) || null;
const defaultEdge = release.edgeModels?.find(m => m.id === release.defaultEdgeModel) || release.edgeModels?.[0] || null;
let canGPU = Boolean(defaultEdge?.webgpu && navigator.gpu);
if (canGPU && !release.localEdge?.available) {
  try { canGPU = Boolean(await navigator.gpu.requestAdapter()); } catch { canGPU = false; }
}
const edgeAvailable = () => Boolean(release.localEdge?.available || canGPU);
const defaultEdgeId = release.defaultEdgeModel || defaultEdge?.id || '';
const savedModel = localStorage.getItem('franok.model.v3') || '';
const savedFormat = localStorage.getItem('franok.format') || '';
let activeModel = resolveModel(release, savedModel);
let activeFormat = weightFormat(release, activeModel.id, savedFormat);
let activeEdge = Boolean(defaultEdgeId && edgeAvailable() && (!savedModel || savedModel === defaultEdgeId));
let activeLocalEdge = Boolean(activeEdge && release.localEdge?.available);
let localEdgeWarm = 'idle', localEdgeWarmPromise = null;
let activeAsset, modelKey, firstRun;
let franok1Client = null, franok1Ready = false;
const polishRelease = defaultEdge?.webgpu?.polish;
const franok1Polish = polishRelease?.manifest && Number.isSafeInteger(polishRelease.bytes) &&
  polishRelease.bytes > 0 && /^[0-9a-f]{64}$/i.test(polishRelease.sha256) ? polishRelease : undefined;
const franok1Backend = () => franok1Ready?.polish ? 'WebGPU + Polish' : 'WebGPU';
const sessionSettings = (raw) => settings(activeEdge
  ? { temperature: 0.4, topP: 0.9, ...raw, calculator:true } : raw);
const preferences = () => sessionSettings(activeEdge ? current.edgeOptions ?? {enterSends:current.options?.enterSends} : current.options);
const number = new Intl.NumberFormat('en', { maximumFractionDigits: 1 });
const dates = new Intl.DateTimeFormat('en', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
const sizeLabel = (bytes) => Number.isFinite(bytes) && bytes > 0 ? number.format(bytes / 1e6) + ' MB' : '';
const published = (value) => typeof value === 'string' && value && value !== 'TODO';
const https = (value) => {
  try { const url = new URL(value); return url.protocol === 'https:' ? url.href : null; }
  catch { return null; }
};
const formatNotes = { q4: 'Smaller download', q8: 'Higher precision', f16: 'Full precision' };
function modelFileName(asset, fmt, modelId) {
  const candidate = asset?.publicUrl || asset?.url || '';
  const base = candidate.split('/').pop()?.split('?')[0] || '';
  const file = /^model\.[a-z0-9]+$/i.test(base) ? base : 'model.' + fmt;
  return modelId && modelId !== 'default' ? modelId + '/' + file : file;
}
function loadedLabel() {
  if (activeEdge && defaultEdge) return 'Franok-1 · ' + (activeLocalEdge ? 'Q4 GGUF' : franok1Backend());
  const name = loadedInfo?.modelName || activeModel.name || 'Franok';
  const modelId = loadedInfo?.model || (release.models ? activeModel.id : '');
  const file = loadedInfo?.file ? (modelId && !loadedInfo.file.includes('/') ? modelId + '/' + loadedInfo.file : loadedInfo.file) : modelFileName(activeAsset, activeFormat, modelId);
  return name + ' · ' + file;
}
function runtimeTag(info) {
  if (!info) return '';
  const simd = info.relaxed ? 'Relaxed' : 'SIMD';
  const threads = Number.isInteger(info.threads) && info.threads > 0 ? info.threads + 'T' : '';
  return [simd, threads].filter(Boolean).join(' · ');
}
function warmupLocalEdge() {
  if (!activeLocalEdge || localEdgeWarm === 'server' || localEdgeWarmPromise) return;
  localEdgeWarm = 'warming';
  localEdgeWarmPromise = fetch('./api/franok1/warmup', { method: 'POST' })
    .then(async (resp) => {
      if (!resp.ok) { localEdgeWarm = 'cli'; return; }
      const data = await resp.json().catch(() => ({}));
      const isCli = data?.backend === 'llama-cli' || data?.ok === false || data?.available === false;
      localEdgeWarm = isCli ? 'cli' : 'server';
    })
    .catch(() => { localEdgeWarm = 'cli'; })
    .finally(() => {
      localEdgeWarmPromise = null;
      syncModelInfo();
    });
}
function syncModelInfo() {
  activeLocalEdge = Boolean(activeEdge && release.localEdge?.available);
  activeAsset = activeModel.formats?.[activeFormat];
  modelKey = activeEdge
    ? defaultEdgeId + (activeLocalEdge ? ':gguf' : ':webgpu')
    : [release.version, release.revision, ...(release.models ? [activeModel.id] : []), activeFormat, activeAsset?.sha256].join(':');
  const defaultSize = sizeLabel(activeAsset?.bytes);
  const edgeBytes = (defaultEdge?.webgpu?.bytes || 0) + (franok1Polish?.bytes || 0);
  const readyNow = activeLocalEdge ? localEdgeWarm === 'server' : activeEdge ? Boolean(franok1Ready) : Boolean(ready);
  const backend = activeLocalEdge ? 'llama.cpp' : activeEdge ? franok1Backend() : 'WebAssembly';
  const size = activeLocalEdge ? '' : activeEdge ? sizeLabel(edgeBytes) : defaultSize;
  firstRun = activeLocalEdge ? 'GGUF on this computer · 16K context'
    : readyNow ? 'Ready on this device.' : size ? 'First model use may download ' + size + '. Your messages stay here.' : 'Messages stay on this device.';
  const badge = $('loaded-model');
  badge.textContent = [backend, readyNow ? 'Ready' : activeLocalEdge ? (localEdgeWarm === 'warming' ? 'Starting…' : 'Local GGUF') : size].filter(Boolean).join(' · ');
  badge.title = [loadedLabel(), activeEdge ? franok1Ready?.polishError && 'Polish unavailable' : runtimeTag(loadedInfo)].filter(Boolean).join(' · ');
  badge.dataset.state = readyNow ? 'loaded' : 'idle';
  $('platform-detail').textContent = backend;
  $('architecture-title').textContent = 'Inside ' + (activeEdge ? 'Franok-1' : activeModel.name);
  $('classic-intro').hidden = activeEdge;
  for (const el of $('inside').children) if (el.tagName !== 'HEADER') el.hidden = el.id === 'edge-guide' ? !activeEdge : activeEdge;
  $('edge-runtime').textContent = activeLocalEdge ? 'This computer runs the Q4_K_M model with llama.cpp.'
    : !franok1Polish ? 'Your browser runs the Q4 model with WebGPU. The instruction adapter is built into the weights.'
    : franok1Ready?.polishError ? 'WebGPU is using the base weights. Polish could not load.'
    : 'WebGPU uses shared Q4 weights. It also tries to load Polish, a trained layer that adjusts the model’s output before decoding.';
  const getNav = document.querySelector('.rail [data-view="get"]');
  if (getNav) getNav.hidden = false;
  const facts = [];
  const params = activeEdge ? defaultEdge?.parametersUnique : (loadedInfo?.parameters ?? activeModel.parameters ?? release.parameters);
  if (Number.isFinite(params) && params > 0) facts.push(number.format(params / 1e6) + ' million parameters');
  if (!activeEdge && activeModel.id === release.defaultModel && Number.isFinite(release.benchmark?.tokensPerSecond) && published(release.benchmark.device)) facts.push(number.format(release.benchmark.tokensPerSecond) + ' tokens/s on ' + release.benchmark.device);
  $('model-facts').textContent = facts.join(' · ');
  $('model-facts').hidden = !facts.length;
}
function renderSwitcher() {
  const modelBox = $('model-switch'), select = $('model-select'), fmtBox = $('format-switch');
  const fmts = availableFormats(release, activeModel.id);
  const allOptions = [];
  if (defaultEdge) {
    allOptions.push({
      id: defaultEdge.id,
      label: 'Franok-1' + (edgeAvailable() ? '' : ' · unavailable'),
    });
  }
  for (const m of models) {
    allOptions.push({
      id: m.id,
      label: m.name,
    });
  }
  if (select) {
    select.replaceChildren();
    for (const opt of allOptions) {
      const el = document.createElement('option');
      el.value = opt.id;
      el.textContent = opt.label;
      el.disabled = opt.id === defaultEdgeId && !edgeAvailable();
      select.append(el);
    }
    select.value = activeEdge && defaultEdge ? defaultEdge.id : activeModel.id;
    select.disabled = Boolean(job);
    select.onchange = () => switchSelection(select.value, activeFormat);
  }
  modelBox.hidden = allOptions.length <= 1;
  fmtBox.replaceChildren();
  if (!activeEdge && fmts.length > 1) {
    for (const fmt of fmts) {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.format = fmt;
      const asset = activeModel.formats?.[fmt];
      const sz = sizeLabel(asset?.bytes);
      b.textContent = [fmt.toUpperCase(), sz].filter(Boolean).join(' · ');
      b.title = [fmt.toUpperCase(), formatNotes[fmt], sz].filter(Boolean).join(' · ');
      b.setAttribute('aria-pressed', String(fmt === activeFormat));
      b.disabled = Boolean(job);
      b.onclick = () => switchSelection(activeModel.id, fmt);
      fmtBox.append(b);
    }
  }
  fmtBox.hidden = activeEdge || fmts.length <= 1;
  $('modelbar').hidden = view === 'get';
  $('model-list').replaceChildren();
  for (const opt of allOptions) {
    const edge = opt.id === defaultEdgeId, m = models.find(x => x.id === opt.id);
    const row = document.createElement('button');
    row.type = 'button';
    row.disabled = edge && !edgeAvailable();
    row.setAttribute('aria-pressed', String(select.value === opt.id));
    const heading = document.createElement('strong'), desc = document.createElement('span'), detail = document.createElement('small');
    heading.textContent = opt.label;
    desc.textContent = edge ? 'Longer chats, source lookup and drafts in English and Turkish'
      : m === logicWebModel ? 'Maths, logic and code with adjustable reply format' : 'English and Turkish conversation, charts, posters and timers';
    detail.textContent = edge ? release.localEdge?.available ? '16K context · llama.cpp · ' + (release.localEdge.previous ? 'previous weights' : 'local GGUF')
      : canGPU ? '16K context · WebGPU · ' + sizeLabel(defaultEdge.webgpu.bytes + (franok1Polish?.bytes || 0))
      : 'Requires WebGPU or llama.cpp with the local GGUF'
      : 'WebAssembly · ' + availableFormats(release,m.id).map(f => f.toUpperCase() + ' ' + sizeLabel(m.formats[f].bytes)).join(' / ');
    row.append(heading,desc,detail);
    row.onclick = () => { $('models-dialog').close(); switchSelection(opt.id,activeFormat); };
    $('model-list').append(row);
  }
  $('install-edge').hidden = !release.localEdge?.canInstall;
  $('install-edge').textContent = (release.localEdge?.previous ? 'Update CPU weights · ' : 'Download CPU weights · ') + sizeLabel(release.localEdge?.downloadBytes);

}
function applyBrowserModel(nextModelId, nextFormat) {
  const wasEdge = activeEdge;
  activeEdge = false;
  if (wasEdge) { franok1Client?.dispose(); franok1Client = null; franok1Ready = false; }
  const resolved = resolveModel(release, nextModelId);
  const fmt = weightFormat(release, resolved.id, nextFormat);
  if (!wasEdge && resolved.id === activeModel.id && fmt === activeFormat) return false;
  const prevTokUrl = activeModel.tokenizer || release.tokenizer || './tokenizer.json';
  activeModel = resolved;
  activeFormat = fmt;
  localStorage.setItem('franok.model.v3', activeModel.id);
  localStorage.setItem('franok.format', activeFormat);
  const nextTokUrl = activeModel.tokenizer || release.tokenizer || './tokenizer.json';
  if (nextTokUrl !== prevTokUrl) { tokenizerPromise = null; tokenizerUrl = null; tok = null; }
  discardWorker(Error('Switched model.'));
  syncModelInfo();
  renderSwitcher();
  return true;
}
async function switchAndSend(modelId, fallbackIndex) {
  if (job) return;
  const prevTurn = current.turns[fallbackIndex - 1]?.role === 'user'
    ? current.turns[fallbackIndex - 1]
    : current.turns.slice(0, fallbackIndex).findLast((x) => x.role === 'user');
  if (!prevTurn?.text) { await switchSelection(modelId, activeFormat); return; }
  const isLast = fallbackIndex === current.turns.length - 1;
  if (isLast && current.turns[fallbackIndex]?.route === 'edge-info') current.turns.splice(fallbackIndex, 1);
  if (!isLast) current.turns.push({ role: 'user', text: prevTurn.text, at: Date.now() });
  applyBrowserModel(modelId, activeFormat);
  const answer = { role: 'assistant', text: '', at: Date.now() };
  current.turns.push(answer);
  save();
  paint();
  generate(current, answer, preferences());
}
function switchSelection(nextModelId, nextFormat) {
  if (job) return;
  if (defaultEdge && nextModelId === defaultEdge.id) {
    if (activeEdge || !edgeAvailable()) return;
    discardWorker(Error('Switched model.'));
    activeEdge = true;
    localStorage.setItem('franok.model.v3', defaultEdge.id);
    syncModelInfo();
    renderSwitcher();
    if (activeLocalEdge) warmupLocalEdge();
  } else if (!applyBrowserModel(nextModelId, nextFormat)) return;
  $('inside').scrollTop = 0;
  $('readout').hidden = true;
  $('readInfo').textContent = '';
  $('traceText').dispatchEvent(new Event('input'));
  const top = $('stream').scrollTop;
  paint();
  $('stream').scrollTop = top;
  status(current,firstRun);
}
$('compare').onclick = () => $('models-dialog').showModal();
$('install-edge').onclick = async () => {
  if (job) return;
  const button = $('install-edge'), info = $('install-status');
  job = {installing:true}; flags();
  button.disabled = true;
  info.textContent = 'Downloading and verifying Franok-1…';
  try {
    const response = await fetch('./api/franok1/install', {method:'POST'});
    const data = await response.json();
    if (!response.ok || !data.available) throw Error(data.error || 'Could not verify the GGUF file.');
    localEdgeWarm = 'idle';
    Object.assign(release.localEdge, data, {canInstall:false});
    info.textContent = 'CPU weights verified. Select Franok-1 to use them.';
    if (activeEdge) { franok1Client?.dispose(); franok1Client = null; franok1Ready = false; }
    syncModelInfo(); renderSwitcher(); strip();
  } catch (e) { info.textContent = e.message; }
  finally { job = null; button.disabled = false; flags(); }
};
$('platform-name').textContent = location.protocol === 'franok:' ? 'Ubuntu desktop' : 'On this device';

const windowSize = release.architectureWindow ?? 512;
for (const node of document.querySelectorAll('[data-window]')) node.textContent = windowSize;
syncModelInfo();
if (activeLocalEdge) warmupLocalEdge();
const pkg = release.installer;
if (https(pkg?.url) && published(pkg.file)) {
  $('downloaddeb').href = https(pkg.url);
  $('packageinfo').textContent = ['Ubuntu · amd64', published(pkg.version) && pkg.version, sizeLabel(pkg.bytes)].filter(Boolean).join(' · ');
  $('debsha').textContent = /^[0-9a-f]{64}$/i.test(pkg.sha256) ? pkg.sha256 : '';
  $('debsha').parentElement.hidden = !$('debsha').textContent;
} else {
  $('downloaddeb').textContent = 'See available releases ↗';
  $('installhelp').textContent = 'The Ubuntu installer for this version is not available yet.';
}
for (const m of models) {
  const names = ['q4', 'q8', 'f16'].filter((fmt) => m.formats?.[fmt]);
  for (const name of (names.length ? names : ['q4', 'q8'])) {
    const asset = m.formats?.[name], url = https(asset?.publicUrl) || https(asset?.url);
    const row = document.createElement(url ? 'a' : 'div');
    if (url) row.href = url;
    const label = models.length > 1
      ? [m.name, formatNotes[name] || ''].filter(Boolean).join(' · ')
      : (formatNotes[name] || name.toUpperCase());
    for (const [tag, value] of [['strong', name.toUpperCase()], ['span', label], ['small', sizeLabel(asset?.bytes) || 'Size pending']]) {
      const el = document.createElement(tag); el.textContent = value; row.append(el);
    }
    $('weightfiles').append(row);
  }
}
const edgeModels = Array.isArray(release.edgeModels) ? release.edgeModels : [];
if (edgeModels.length && $('edgesection')) {
  const primary = edgeModels[0];
  $('edgedesc').textContent = primary.summary || '';
  for (const em of edgeModels) {
    const links = [
      ['Q4', 'GGUF · llama.cpp', https(em.gguf?.url), sizeLabel(em.gguf?.bytes) || ''],
      ['BF16', 'Chat model · PyTorch', https(em.huggingfaceUrl), sizeLabel(em.nativeBytes) || ''],
      ['BF16', 'English and Turkish base · PyTorch', https(em.continuation?.url), sizeLabel(em.continuation?.bytes) || ''],
    ];
    for (const [badge, label, url, meta] of links) {
      if (!url) continue;
      const row = document.createElement('a');
      row.href = url;
      for (const [tag, value] of [['strong', badge], ['span', label], ['small', meta]]) {
        const el = document.createElement(tag); el.textContent = value; row.append(el);
      }
      $('edgefiles').append(row);
    }
  }
  if ($('edgehflink') && https(primary.huggingfaceUrl)) $('edgehflink').href = https(primary.huggingfaceUrl);
  if ($('edgemslink') && https(primary.modelscopeUrl)) $('edgemslink').href = https(primary.modelscopeUrl);
  if (/^[0-9a-f]{64}$/i.test(primary.gguf?.sha256 || '')) {
    $('edgesha').textContent = primary.gguf.sha256;
    $('edgecmd').textContent = primary.command || '';
    $('edgeverify').hidden = false;
  }
  document.querySelectorAll('.edgecopy').forEach((btn) => {
    btn.onclick = async () => {
      const target = $(btn.dataset.copy);
      if (!target?.textContent) return;
      try {
        await navigator.clipboard.writeText(target.textContent);
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
      } catch { /* clipboard unavailable */ }
    };
  });
  $('edgesection').hidden = false;
}
function tokenizer() {
  const url = activeModel.tokenizer || release.tokenizer || './tokenizer.json';
  if (tokenizerUrl !== url) { tokenizerPromise = null; tokenizerUrl = url; }
  if (!tokenizerPromise) {
    // A cold optional download may finish after the user switches models.
    const request = fetch(url).then(async (r) => {
      if (!r.ok) throw Error('Could not open the tokenizer.');
      const loaded = new Tokenizer(await r.json());
      if (tokenizerPromise === request) tok = loaded;
      return loaded;
    }).catch((error) => {
      if (tokenizerPromise === request) tokenizerPromise = null;
      throw error;
    });
    tokenizerPromise = request;
  }
  return tokenizerPromise;
}
// The built-in facts and notes, fetched once, the first time a reply needs them.
let knowledgePromise;
const knowledge = () => knowledgePromise ??= loadKnowledge(async (name) => {
  const r = await fetch('./mind/knowledge/' + name + '.json');
  if (!r.ok) throw Error('Missing knowledge table ' + name + '.');
  return r.json();
}).catch((error) => { knowledgePromise = null; throw error; });
const dictionary = createLexicon(async (spec, signal) => {
  const response = await fetch(spec.file, {signal});
  if (!response.ok) throw Error('Dictionary download failed.');
  return new Uint8Array(await response.arrayBuffer());
});
// Only Franok-1 requests the optional specialist. A failed load leaves
// built-in lookups usable and is retried on the next relevant question.
let factHeadPromise;
async function localFactHead() {
  const spec = defaultEdge?.factHead;
  if (!spec) return null;
  factHeadPromise ??= (async () => {
    const response = await fetch(spec.file, {signal:AbortSignal.timeout(5500)});
    if (!response.ok) throw Error('Fact head unavailable');
    const bytes = new Uint8Array(await response.arrayBuffer());
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    const sha = Array.from(new Uint8Array(digest), n=>n.toString(16).padStart(2,'0')).join('');
    if (bytes.length !== spec.bytes || sha !== spec.sha256) throw Error('Fact head verification failed');
    return loadFactHead(bytes);
  })().catch(error => {
    factHeadPromise = null;
    console.warn('Skipping Franok-1 specialist.', error.message);
    return null;
  });
  return factHeadPromise;
}
// The Thread layer (3.6M parameters, any Franok model) reads each follow-up in its own worker. Optional: when it
// cannot load, replies are made without it.
let threadPromise;
const threadLayer = () => threadPromise ??= new Promise((resolve) => {
  const spec = release.thread;
  if (!spec?.manifest || !spec?.weights || typeof Worker !== 'function') return resolve(null);
  const worker = new Worker(new URL('./thread-worker.mjs', import.meta.url), { type: 'module' });
  const pending = new Map();
  let next = 0, dead = false;
  // A layer that fails, or does not load in time, is dropped: every later read is refused at once, so the reply
  // is made without Thread instead of waiting on a stopped worker.
  const fail = () => {
    dead = true; clearTimeout(loading); worker.terminate();
    for (const p of pending.values()) p.reject(Error('Thread stopped.'));
    pending.clear(); resolve(null);
  };
  const loading = setTimeout(fail, 20000);
  worker.onerror = fail;
  worker.onmessage = ({ data }) => {
    if (data?.type === 'ready') { clearTimeout(loading); resolve({
      config: data.config, bowBias: data.bowBias,
      read: ({ history, message }) => new Promise((ok, reject) => {
        if (dead) return reject(Error('Thread stopped.'));
        const id = ++next;
        const timer = setTimeout(() => { pending.delete(id); reject(Error('Thread took too long.')); }, 8000);
        pending.set(id, { resolve: (v) => { clearTimeout(timer); ok(v); }, reject: (e) => { clearTimeout(timer); reject(e); } });
        worker.postMessage({ type: 'read', id, history, message });
      }),
    }); }
    else if (data?.type === 'read') { pending.get(data.id)?.resolve(data.read); pending.delete(data.id); }
    else if (data?.type === 'error' && data.id) { pending.get(data.id)?.reject(Error(data.message)); pending.delete(data.id); }
    else if (data?.type === 'error') fail();
  };
  worker.postMessage({ type: 'load', manifest: new URL(spec.manifest, document.baseURI).href, weights: new URL(spec.weights, document.baseURI).href });
});
function status(session, text) {
  if (job?.session === session) job.status = text;
  if (session === current && text) $('status').textContent = text;
}
async function save(s = current) {
  if (!sessions.includes(s)) sessions.unshift(s);
  try {
    if (s === current) setActive(s.id);
    await saveSession(s);
    if (s === current) setActive(s.id);
    return true;
  } catch { status(s, 'Could not save this transcript. Export it to keep a copy.'); return false; }
}
function menu(open, refocus = false) {
  document.body.classList.toggle('menu', open);
  $('menu').setAttribute('aria-expanded', String(open));
  $('shade').hidden = !open;
  if (open) $('filter').focus();
  else if (refocus) $('menu').focus();
}
const views = ['chat', 'inside', 'get'];
function changeView(name, replace = false) {
  name = { about: 'inside', architecture: 'inside', downloads: 'get' }[name] || name;
  view = views.includes(name) ? name : 'chat';
  document.body.dataset.view = view;
  for (const key of views) $(key).hidden = key !== view;
  document.querySelectorAll('.rail [data-view]').forEach((b) => {
    if (b.dataset.view === view) b.setAttribute('aria-current', 'page');
    else b.removeAttribute('aria-current');
  });
  $('viewname').textContent = view === 'chat' ? title(current) : view === 'inside' ? 'Inside' : 'Get';
  $('find').hidden = $('actions').hidden = view !== 'chat';
  renderSwitcher();
  menu(false);
  if (location.hash !== '#' + view) window.history[replace ? 'replaceState' : 'pushState'](null, '', '#' + view);
}
function history() {
  const list = $('sessions'), filter = $('filter').value.trim().toLowerCase();
  list.replaceChildren();
  for (const s of sessions.filter((s) => title(s).toLowerCase().includes(filter)).sort((a, b) => b.updated - a.updated)) {
    const b = document.createElement('button'), span = document.createElement('span');
    span.textContent = title(s); b.title = span.textContent; b.append(span);
    if (s === current) b.setAttribute('aria-current', 'true');
    b.onclick = () => { current = s; setActive(s.id); changeView('chat'); paint(); $('draft').focus(); };
    list.append(b);
  }
  if (!list.children.length) {
    const p = document.createElement('p'); p.className = 'nohistory';
    p.textContent = filter ? 'No matching sessions.' : 'Your saved conversations appear here.'; list.append(p);
  }
}
function highlight(i) {
  const el = $('turn-' + i);
  if (!el) return;
  el.focus({ preventScroll: true });
  el.scrollIntoView({ block: 'start' });
}
const labels = { dictionary: 'Dictionary', capability: 'Selected model', specialist: 'Franok-1 · Local fact', noted: 'This conversation', missing: 'No source', notes: 'Local notes', revision: 'Edited from chat', solve: 'Solved exactly', know: 'Built-in facts', calculator: 'Calculator', language: 'Language notice', recall: 'Session search', chart: 'Chart', design: 'Design', convert: 'Converter', timer: 'Timer', user: 'You', assistant: 'Franok' };
const author = (turn) => (Object.hasOwn(labels, turn.tool) ? labels[turn.tool] : turn.modelName || labels[turn.role]) || 'Franok';
// The message as the tokens the model read, so the Pick tags can be laid over its words.
function split(text) {
  const ids = tok.encode(text), decoder = new TextDecoder();
  return { ids, pieces: ids.map((id) => decoder.decode(tok.pieces[id], { stream: true })) };
}
const tags = (plan, pieces) => plan?.pick?.length === pieces.length + 1 ? wholeWords(pieces, plan.pick.slice(0, pieces.length)) : null;
function showTelemetry(box, plan) {
  const parts = [];
  if (plan.lora?.length) parts.push('LoRA ' + plan.lora.map((a) => a.name + ' ' + a.weight.toFixed(2)).join(', '));
  if (plan.vault?.chunks) parts.push('Vault ' + plan.vault.chunks + ' chunks');
  const checked = (plan.checks || []).map(checkWord).filter(Boolean);
  if (checked.length) parts.push('Checked: ' + [...new Set(checked)].join(', '));
  let line = box.querySelector('[data-telemetry]');
  if (!parts.length) { line?.remove(); return; }
  if (!line) { line = document.createElement('p'); line.dataset.telemetry = ''; box.append(line); }
  line.textContent = parts.join(' · ');
}
// What the reply check did, as the margin says it.
const CHECK_WORDS = { 'removed repetition': 'removed a repeated sentence', 'removed unfinished sentence': 'cut an unfinished sentence',
  'used the built-in fact': 'replaced the reply with the built-in fact', 'closed code': 'closed the code block',
  'flagged: off topic': 'may not answer the question', 'flagged: tautology': 'repeats the question', 'flagged: language': 'wrong language',
  'flagged: empty': 'empty reply', 'flagged: dropped fact': 'left out the fact it read' };
const checkWord = (c) => CHECK_WORDS[c] ?? null;
function groundLine(t) {
  const line = document.createElement('p'); line.className = 'grounds';
  if (t.grounds?.length) line.textContent = (t.route === 'ground-fact' ? 'Read a built-in fact: ' : 'Read built-in notes: ') + t.grounds.join(', ');
  if (t.unsure) { const mark = document.createElement('b'); mark.textContent = 'Unsure, check this.'; line.append(t.grounds?.length ? ' ' : '', mark); }
  return line;
}
// How Thread read the message, in the margin beside the reply; a fresh question needs no line.
const THREAD_WORDS = { follow: (t) => 'Follow-up on ' + t, deeper: (t) => 'Going deeper into ' + t, simpler: (t) => 'Explaining ' + t + ' more simply',
  correct: (t) => 'Correcting the answer on ' + t };
// How the message was read, said only when the reply acted on it: a sure Thread reading or an exact rework.
const REWORKED = { shorter: 'Shortened the last reply', sentence: 'The last reply in one sentence', list: 'The last reply as a list' };
function threadLine(turn) {
  const reading = turn.thread, sure = reading?.confidence >= 0.5;
  const topic = reading?.topic ? String(reading.topic).slice(0, 60) : '';
  const text = turn.route === 'rework' ? REWORKED[turn.kind] ?? 'Reworked the last reply'
    : !sure ? '' : topic && THREAD_WORDS[reading.act] ? THREAD_WORDS[reading.act](topic)
      : reading.act === 'rewrite' ? 'Reworking the last reply' : reading.act === 'switch' ? 'New topic' : '';
  if (!text) return null;
  const line = document.createElement('p'); line.className = 'grounds thread'; line.textContent = text + '.';
  return line;
}
function planNote(plan) {
  const box = note(plan, planNames, current.lang);
  box.addEventListener('toggle', () => { if (box.open) showTelemetry(box, plan); });
  return box;
}
function writeBody(body, turn, live) {
  const short = turn.tool === 'calculator' || (turn.tool === 'solve' && !turn.text.includes('\n')) || (turn.plan?.format === 'value' && !live);
  renderReply(body, turn.text, { echoes: (turn.echoes || []).filter((e) => current.turns[e.turn]), freshFrom: live ? turn.fresh : undefined,
    live, figure: short, source: turn.source, onEcho: highlight });
}
function mount(turn, slot) {
  mounted.get(turn)?.stop();
  const lang = current.lang, session = current;
  mounted.set(turn, { slot, stop: renderMade(slot, turn.made, { lang, onChange: (made) => { turn.made = made; save(session); } }) });
}
function message(t, index) {
  const item = document.createElement('article'), margin = document.createElement('div'), body = document.createElement('div');
  item.className = 'message ' + t.role; item.id = 'turn-' + index; item.tabIndex = -1;
  item.setAttribute('aria-label', author(t)); margin.className = 'margin'; body.className = 'body';
  if (t.role === 'user') {
    if (Number.isFinite(t.at)) { const time = document.createElement('time'); time.textContent = dates.format(t.at); margin.append(time); }
    const plan = current.turns[index + 1]?.plan;
    if (tok && plan?.pick) { const { pieces } = split(t.text), pick = tags(plan, pieces); if (pick) body.append(picked(pieces, pick)); else body.textContent = t.text; }
    else body.textContent = t.text;
  } else {
    if (t.modelName && !t.tool) {
      const by = document.createElement('strong'); by.className = 'byline'; by.textContent = t.modelName; margin.append(by);
    }
    if (t.plan) margin.append(planNote(t.plan));
    else if (t.tool) margin.append(labels[t.tool]);
    const reading = threadLine(t);
    if (reading) margin.append(reading);
    if (t.grounds?.length || t.unsure) margin.append(groundLine(t));
    if (t.route === 'passage') body.textContent = t.text;
    else if (!t.made) writeBody(body, t, false);
  }
  item.append(margin, body);
  if (['specialist','dictionary'].includes(t.tool) && t.reference && t.citation) {
    const source = document.createElement('details');
    source.className = 'local-reference';
    const summary = document.createElement('summary');
    summary.textContent = t.tool === 'dictionary'
      ? (t.lang === 'tr' ? 'Kaynak · KeNet' : 'Source · Open English Wordnet')
      : (t.lang === 'tr' ? 'Yerel kaynağı göster' : 'Local reference');
    const heading = document.createElement('strong'), line = document.createElement('p');
    heading.textContent = t.reference;
    line.textContent = t.citation;
    source.append(summary, heading, line);
    source.addEventListener('toggle', () => {
      if (source.open) source.scrollIntoView({ block: 'nearest' });
    });
    body.append(source);
  }
  if (t.route === 'edge-info') {
    const actions = document.createElement('div');
    actions.className = 'edge-actions';
    if (primaryWebModel) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = 'Switch to ' + primaryWebModel.name + ' & send';
      b.disabled = Boolean(job);
      b.onclick = () => switchAndSend(primaryWebModel.id, index);
      actions.append(b);
    }
    if (logicWebModel && logicWebModel.id !== primaryWebModel?.id) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = 'Switch to ' + logicWebModel.name + ' & send';
      b.disabled = Boolean(job);
      b.onclick = () => switchAndSend(logicWebModel.id, index);
      actions.append(b);
    }
    const getBtn = document.createElement('button');
    getBtn.type = 'button';
    getBtn.className = 'edge-get';
    getBtn.textContent = 'Get GGUF / Desktop app';
    getBtn.onclick = () => changeView('get');
    actions.append(getBtn);
    item.append(actions);
  }
  if (t.route === 'missing' && !t.sources && index === current.turns.length - 1 && activeEdge && current.edgeMode !== 'sources' && current.edgeMode !== 'raw') {
    const retry = document.createElement('button');
    retry.className = 'source retry'; retry.textContent = 'Try Franok-1 without sources';
    retry.disabled = Boolean(job);
    retry.onclick = () => {
      if (job || !activeEdge || current.turns.at(-1) !== t) return;
      const answer = { role:'assistant', text:'', at:Date.now() };
      current.turns[index] = answer;
      paint(); generate(current,answer,{ ...preferences(), calculator:false, raw:true });
    };
    item.append(retry);
  }
  if (t.made) { const slot = document.createElement('div'); slot.className = 'slot'; body.hidden = true; item.append(slot); mount(t, slot); }
  if (t.tool === 'recall') for (const source of t.sources || []) {
    const b = document.createElement('button'); b.className = 'source'; b.textContent = 'Go to turn ' + (source + 1);
    b.onclick = () => highlight(source); item.append(b);
  }
  return item;
}
const showLang = keys($('keys-lang'), 'language', ['en', 'tr'], (name) => {
  if (current.languageChosen && current.lang === name) current.languageChosen = false;
  else { current.lang = name; current.languageChosen = true; }
  save(); strip();
});
const press = (head) => (name) => { current.force = { ...current.force, [head]: current.force?.[head] === name ? undefined : name }; save(); strip(); };
const showFormat = keys($('keys-format'), 'format', ['line', 'paragraph', 'steps', 'list', 'code', 'value'], press('format'));
const showLength = keys($('keys-length'), 'length', ['brief', 'short', 'medium', 'long'], press('length'));
// Tinted keys repeat the model's latest choice; ink keys are the ones locked for the next reply.
function strip() {
  const lastAnswer = current.turns.findLast((t) => t.role === 'assistant');
  const plan = !activeEdge && lastAnswer?.modelName === activeModel.name ? lastAnswer.plan : null;
  const lang = current.lang;
  $('keys-format').hidden = $('keys-length').hidden = $('keys-lang').hidden = activeEdge;
  $('edge-mode').hidden = !activeEdge;
  $('answer-mode').value = current.edgeMode || 'auto';
  $('mode-help').textContent = { auto:'Check local sources first', sources:'No free generation', raw:'Unverified generation' }[$('answer-mode').value];
  const name = activeEdge ? 'Franok-1' : activeModel.name;
  $('welcome').querySelector('h1').textContent = name;
  $('draft').placeholder = activeEdge && current.edgeMode === 'sources' ? 'Ask a question or paste a passage starting with “Source:”…' : 'Message ' + name + '…';
  $('capabilities').textContent = !activeEdge && !preferences().calculator ? 'Chat in English or Turkish using the selected model. Local tools are off in session controls.' : activeEdge
    ? current.edgeMode === 'raw' ? 'Generate text in English or Turkish with up to 16K tokens of context. Check facts before you rely on them.'
    : current.edgeMode === 'sources' ? 'Start a message with “Source:” to share a passage. Ask about it here or check a local fact.'
    : 'Search your messages, look up words or draft text in English or Turkish. Check generated answers.'
    : activeModel === logicWebModel || activeModel.id === logicWebModel?.id
    ? 'Work through maths, logic and code in English or Turkish. Choose the shape and length of the reply.'
    : 'Chat in English or Turkish. Turn your numbers into a chart, make a poster or start a timer.';
  renderStarts();
  showLang({ model: current.turns.length && !current.languageChosen ? current.lang : null, locked: current.languageChosen ? current.lang : null, lang });
  showFormat({ model: plan?.forced?.includes('format') ? null : plan?.format, locked: current.force?.format, lang });
  showLength({ model: plan?.forced?.includes('length') ? null : plan?.length, locked: current.force?.length, lang });
}
function readout(s) {
  if (s !== current) return;
  const m = s.memory?.model === modelKey ? s.memory : {};
  $('session-memory').hidden = !Number.isFinite(m.position);
  $('session-position').textContent = number.format(m.position || 0);
  $('session-speed').hidden = !Number.isFinite(m.speed);
  $('session-speed').textContent = Number.isFinite(m.speed) ? number.format(m.speed) + ' tokens/s' : '';
  $('snapshot-status').textContent = m.note || '';
}
function flags() {
  const own = job?.session === current;
  $('send').hidden = own; $('stop').hidden = !own;
  $('send').disabled = $('run-trace').disabled = Boolean(job);
  $('stop').disabled = !own || !job.generating || job.stopped || job.finishing;
  $('compare').disabled = Boolean(job && !job.installing);
  $('answer-mode').disabled = Boolean(job);
  for (const row of $('model-list').children) row.disabled = Boolean(job) || (row === $('model-list').firstElementChild && defaultEdge && !edgeAvailable());
  $('controls').disabled = own;
  for (const id of ['keys-lang', 'keys-format', 'keys-length']) $(id).disabled = own;
  if ($('model-select')) $('model-select').disabled = Boolean(job);
  for (const b of document.querySelectorAll('#model-switch button, #format-switch button, .edge-actions button:not(.edge-get)')) b.disabled = Boolean(job);
  for (const b of $('starts').querySelectorAll('button')) b.disabled = Boolean(job);
  $('actions').disabled = own || !sessions.includes(current);
}
function paint() {
  const empty = !current.turns.length;
  $('chat').classList.toggle('empty', empty); $('welcome').hidden = !empty;
  $('draft').value = current.draft || '';
  for (const { stop } of mounted.values()) stop?.();
  mounted.clear();
  const rows = document.createDocumentFragment();
  current.turns.forEach((turn, i) => rows.append(message(turn, i)));
  $('messages').replaceChildren(rows); $('stream').scrollTop = empty ? 0 : $('stream').scrollHeight;
  $('find').disabled = empty;
  if (view === 'chat') $('viewname').textContent = title(current);
  status(current, job?.session === current ? job.status
    : activeEdge && !activeLocalEdge && franok1Ready && defaultEdge ? 'Franok-1 ready on ' + franok1Backend() + '.'
    : !activeEdge && ready ? loadedLabel() + ' ready on this device.'
    : firstRun);
  readout(current); flags(); history(); strip();
}
function discardWorker(error) {
  worker?.terminate(); worker = null; ready = false; loadedInfo = null; meaning = null; sessionState.clear();
  const op = pending; pending = null; op?.reject(error);
}
function request(payload, expected, progress = () => {}) {
  if (pending) return Promise.reject(Error('The model is busy.'));
  if (!worker) {
    const instance = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
    worker = instance;
    instance.onerror = () => { if (worker === instance) discardWorker(Error('The local runtime could not start.')); };
    instance.onmessageerror = () => { if (worker === instance) discardWorker(Error('The local runtime returned an unreadable message.')); };
    instance.onmessage = ({ data }) => {
      if (worker !== instance || !pending) return;
      const kind = data.kind ?? data.type;
      if (kind === pending.expected || kind === 'error') {
        const op = pending; pending = null;
        if (kind === 'error') op.reject(Error(data.message || 'The local runtime could not finish.'));
        else op.resolve(data);
      } else pending.progress(kind, data);
    };
  }
  return new Promise((resolve, reject) => {
    pending = { expected, progress, resolve, reject };
    try { worker.postMessage(payload, payload.type === 'restore' ? [payload.bytes] : []); }
    catch (error) { pending = null; reject(error); }
  });
}
async function load(progress) {
  if (ready) return;
  const data = await request({ type: 'load', model: activeModel.id, format: activeFormat }, 'ready', (kind, d) => {
    if (kind === 'download' && Number.isFinite(d.pct)) { resting.pour(Math.max(0, Math.min(1, d.pct / 100))); progress('Downloading model · ' + number.format(d.pct) + '%'); }
  });
  ready = true;
  loadedInfo = data;
  resting.pour(null);
  syncModelInfo();
  if (data.plan?.decision) { planNames = data.plan; localStorage.setItem('franok.plan', JSON.stringify(planNames)); strip(); }
  if (data.sense) meaning = createMeaningSearch({ tokenizer: await tokenizer(), sense: (rows) => request({ type: 'sense', id: ++senseCalls, rows }, 'sensed') });
}
function stop() {
  if (job?.session !== current || !job.generating || job.finishing) return;
  job.stopped = true; flags(); status(current, 'Stopping…');
  if (job.cancelLoad) { job.cancelLoad(); resting.pour(null); return; }
  if (job.abort) job.abort.abort();
  if (job.franok1) job.franok1.stop();
  if (pending?.expected === 'done') worker?.postMessage({ type: 'stop' });
}
function promptMap(ids, turns) {
  const positions = new Map();
  let index = -1, turn;
  for (let pos = 0; pos < ids.length; pos++) {
    if (ids[pos] === 3 || ids[pos] === 4) turn = turns[++index];
    else if (ids[pos] === 2) turn = undefined;
    else if (ids[pos] >= 16 && turn !== undefined) positions.set(pos, turn);
  }
  return positions;
}
const classIndex = (head, name) => planNames?.[head]?.indexOf(name) ?? -1;
// A design gets one line written by the language model itself, streamed onto the sheet.
async function writeLine(session, answer, config) {
  const topic = answer.made.topic;
  const ask = session.lang === 'tr' ? topic + ' için kısa bir slogan yaz.' : 'Write a short slogan for ' + topic + '.';
  const { ids } = buildPrompt(tok, [{ role: 'user', text: ask }], session.lang, {});
  let line = '';
  await request({ type: 'generate', session: scratch, ids, maxTokens: 24, temperature: Math.max(config.temperature, 0.6), topP: config.topP,
    force: { format: classIndex('format', 'line'), length: classIndex('length', 'brief') } }, 'done', (kind, d) => {
    if (kind !== 'token' || typeof d.text !== 'string') return;
    line += d.text; answer.made = { ...answer.made, line: line.trim() };
    const slot = mounted.get(answer)?.slot;
    if (slot && session === current) mount(answer, slot);
  });
}
async function generateLocalEdge(session, answer, transcript, config, run) {
  const payload = JSON.stringify({
    system: config.system,
    turns: transcript.map((t) => ({ role: t.role, text: t.text })),
    maxTokens: config.maxNew || config.maxTokens || 160,
    temperature: config.temperature ?? 0.6,
    topP: config.topP ?? 0.9,
  });
  const readHttpError = async (res) => {
    const raw = await res.text().catch(() => '');
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof (parsed.error || parsed.message) === 'string') return parsed.error || parsed.message;
    } catch {}
    return raw.trim() || 'Local Franok-1 engine returned HTTP ' + res.status;
  };
  let count = 0, began = 0, ttftMs = null, nextReadout = 0, frame = 0, painted = 0, finished = false;
  const started = performance.now();
  const update = () => {
    frame = 0;
    if (session !== current) return;
    const stream = $('stream'), follow = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 100;
    const body = $('messages').lastElementChild?.querySelector('.body');
    answer.fresh = painted; painted = answer.text.length;
    if (body) writeBody(body, answer, true);
    if (follow) stream.scrollTop = stream.scrollHeight;
    readout(session);
  };
  run.abort = new AbortController();
  run.generating = true;
  flags();
  status(session, 'Running Franok-1 255M locally (llama.cpp)…');
  try {
    const resp = await fetch('./api/franok1/stream', {
      method: 'POST',
      headers: { 'content-type': 'application/json', accept: 'text/event-stream' },
      body: payload,
      signal: run.abort.signal,
    });
    const ctype = (resp.headers.get('content-type') || '').toLowerCase();
    if (resp.status === 404 || resp.status === 405 || (resp.ok && !ctype.includes('text/event-stream'))) {
      resp.body?.cancel?.().catch(() => {});
      const fallback = await fetch('./api/franok1', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: payload,
        signal: run.abort.signal,
      });
      if (!fallback.ok) throw Error(await readHttpError(fallback));
      const data = await fallback.json();
      answer.text = data.text || '';
      answer.route = 'local-gguf';
      if (Number.isFinite(data.tokensPerSecond) || Number.isFinite(data.position)) {
        session.memory = { model: modelKey, position: Number.isFinite(data.position) ? data.position : undefined, speed: Number.isFinite(data.tokensPerSecond) ? data.tokensPerSecond : undefined };
      }
      const spd = Number.isFinite(data.tokensPerSecond) ? ' · ' + number.format(data.tokensPerSecond) + ' tok/s' : '';
      status(session, 'Franok-1 255M (local GGUF)' + spd);
      return;
    }
    if (!resp.ok) throw Error(await readHttpError(resp));
    if (!resp.body) throw Error('Local Franok-1 stream returned no body.');
    const onSse = (eventName, d) => {
      if (eventName === 'error') throw Error(d?.message || d?.error || 'Local Franok-1 stream failed.');
      if (eventName === 'meta') {
        if (d?.backend === 'llama-server' && localEdgeWarm !== 'server') {
          localEdgeWarm = 'server';
          syncModelInfo();
        } else if (d?.backend === 'llama-cli' && localEdgeWarm !== 'cli') {
          localEdgeWarm = 'cli';
          syncModelInfo();
        }
        return;
      }
      if (eventName === 'token') {
        const piece = typeof d?.text === 'string' ? d.text : (typeof d?.content === 'string' ? d.content : '');
        if (!piece) return;
        const now = performance.now();
        if (!count) {
          began = now;
          ttftMs = Math.round(now - started);
          if (!run.stopped) status(session, 'Writing with Franok-1 255M…');
        }
        answer.text += piece;
        count++;
        if (now >= nextReadout) {
          const liveSpeed = Number.isFinite(d.tokensPerSecond)
            ? d.tokensPerSecond
            : (count > 1 && now > began ? (count - 1) * 1000 / (now - began) : undefined);
          const pos = Number.isFinite(d.position) ? d.position : (Number.isFinite(d.tokens) ? d.tokens : count);
          session.memory = { model: modelKey, position: pos, speed: liveSpeed };
          nextReadout = now + 120;
        }
        if (!frame) frame = requestAnimationFrame(update);
        return;
      }
      if (eventName === 'done') {
        finished = true;
        if (typeof d?.text === 'string' && (d.text || !answer.text)) answer.text = d.text;
        answer.route = 'local-gguf';
        const now = performance.now();
        const speed = Number.isFinite(d?.tokensPerSecond)
          ? d.tokensPerSecond
          : (count > 1 && now > began ? (count - 1) * 1000 / (now - began) : undefined);
        const ttft = Number.isFinite(d?.ttftMs) ? Math.round(d.ttftMs) : ttftMs;
        const cached = Number.isFinite(d?.tokensCached) ? d.tokensCached : (Number.isFinite(d?.cachedTokens) ? d.cachedTokens : 0);
        const evaluated = Number.isFinite(d?.tokensEvaluated) ? d.tokensEvaluated : (Number.isFinite(d?.promptTokens) ? d.promptTokens : null);
        const predicted = Number.isFinite(d?.tokensPredicted) ? d.tokensPredicted : (Number.isFinite(d?.generatedTokens) ? d.generatedTokens : null);
        const position = Number.isFinite(d?.position)
          ? d.position
          : Number.isFinite(d?.totalTokens)
            ? d.totalTokens
            : (evaluated !== null || predicted !== null || cached > 0)
              ? (cached || 0) + (evaluated || 0) + (predicted ?? count)
              : Number.isFinite(d?.tokens) ? d.tokens : count;
        const noteParts = [];
        if (d.droppedTurns) noteParts.push(d.droppedTurns + ' earlier messages outside context');
        if (Number.isFinite(ttft)) noteParts.push(ttft + ' ms TTFT');
        if (cached > 0) noteParts.push(cached + ' cached');
        else if (d?.cached === true || d?.promptCached === true) noteParts.push('KV cached');
        else if (typeof d?.note === 'string' && d.note) noteParts.push(d.note);
        session.memory = { model: modelKey, position, speed, note: noteParts.join(' · ') };
        if (d?.backend === 'llama-server' && localEdgeWarm !== 'server') {
          localEdgeWarm = 'server';
          syncModelInfo();
        } else if (d?.backend === 'llama-cli' && localEdgeWarm !== 'cli') {
          localEdgeWarm = 'cli';
          syncModelInfo();
        }
        const parts = ['Franok-1 255M'];
        if (Number.isFinite(speed)) parts.push(number.format(speed) + ' tok/s');
        if (Number.isFinite(ttft)) parts.push(ttft + ' ms TTFT');
        status(session, parts.join(' · '));
      }
    };
    const handleFrame = (rawFrame) => {
      if (!rawFrame.trim()) return;
      let eventName = 'message';
      const dataLines = [];
      for (const rawLine of rawFrame.split(/\r?\n/)) {
        if (!rawLine || rawLine.startsWith(':')) continue;
        const colon = rawLine.indexOf(':');
        const field = colon === -1 ? rawLine : rawLine.slice(0, colon);
        const val = colon === -1 ? '' : rawLine.slice(colon + 1).replace(/^ /, '');
        if (field === 'event') eventName = val;
        else if (field === 'data') dataLines.push(val);
      }
      if (!dataLines.length) return;
      const rawData = dataLines.join('\n');
      let parsed;
      try { parsed = JSON.parse(rawData); } catch { parsed = { text: rawData }; }
      onSse(eventName, parsed);
    };
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let match;
      while ((match = /\r?\n\r?\n/.exec(buffer))) {
        const rawFrame = buffer.slice(0, match.index);
        buffer = buffer.slice(match.index + match[0].length);
        handleFrame(rawFrame);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) handleFrame(buffer);
    if (!finished && !run.stopped) throw Error('The local stream ended early. The reply may be incomplete.');
    if (!finished) {
      answer.route = 'local-gguf';
      const now = performance.now();
      const speed = count > 1 && now > began ? (count - 1) * 1000 / (now - began) : undefined;
      session.memory = { model: modelKey, position: count, speed, note: Number.isFinite(ttftMs) ? ttftMs + ' ms TTFT' : '' };
      const parts = ['Franok-1 255M'];
      if (Number.isFinite(speed)) parts.push(number.format(speed) + ' tok/s');
      if (Number.isFinite(ttftMs)) parts.push(ttftMs + ' ms TTFT');
      status(session, parts.join(' · '));
    }
  } catch (err) {
    if (err?.name === 'AbortError' || run.stopped) {
      answer.route = 'local-gguf';
      status(session, 'Generation stopped.');
      return;
    }
    throw err;
  } finally {
    if (frame) cancelAnimationFrame(frame);
    delete answer.fresh;
    update();
  }
}
async function generateWebGpuEdge(session, answer, transcript, config, run) {
  const dropClient = () => {
    const c = franok1Client;
    franok1Client = null;
    franok1Ready = false;
    try { c?.dispose?.(); } catch {}
    syncModelInfo();
  };
  if (!franok1Client) {
    const { createFranok1Client } = await import('./franok1-worker.mjs');
    const transport = createFranok1Client();
    const request = (type, payload, onEvent) => new Promise((resolve, reject) => {
      let settled = false;
      const fail = (err) => {
        if (settled) return;
        settled = true;
        if (err?.code === 'device-lost' || type === 'load') dropClient();
        reject(err);
      };
      if (type === 'load') {
        run.generating = true;
        run.cancelLoad = () => fail(Error('Model download stopped.'));
        flags();
      }
      transport.onmessage = ({ data }) => {
        if (data.type === 'error') {
          const error = Error(data.message || 'WebGPU inference failed.');
          error.code = data.code;
          fail(error);
        } else if (data.type === (type === 'load' ? 'ready' : 'done')) {
          if (settled) return;
          settled = true;
          onEvent?.(data);
          resolve(data);
        } else onEvent?.(data);
      };
      transport.onerror = (event) => {
        dropClient();
        fail(Error(event?.message || 'WebGPU worker failed.'));
      };
      transport.postMessage({ type, ...payload });
    });
    franok1Client = {
      load: (payload, progress) => request('load', payload, progress),
      generate: (payload, event) => request('generate', payload, event),
      stop: () => transport.postMessage({ type: 'stop' }),
      dispose: () => transport.terminate(),
    };
  }
  try {
    if (!franok1Ready) {
      const gpu = defaultEdge.webgpu;
      franok1Ready = await franok1Client.load({ manifestUrl: new URL(gpu.manifest,document.baseURI).href, tokenizerUrl: new URL(gpu.tokenizer,document.baseURI).href, baseUrl: gpu.baseUrl, polish: franok1Polish }, (d) => {
        if (d.type === 'download') { resting.pour(d.pct / 100); status(session, 'Downloading Franok-1 WebGPU · ' + d.pct + '%'); }
      });
      delete run.cancelLoad;
      if (franok1Ready.polishError) console.warn('Franok-1 is using base WebGPU:', franok1Ready.polishError);
      resting.pour(null); syncModelInfo();
    }
  } catch (err) {
    resting.pour(null);
    dropClient();
    if (err?.code !== 'no-webgpu') throw err;
    answer.text = 'WebGPU is not available in this browser for Franok-1-255M-L3-A215M-MTP-Instruct. Use Chrome/Edge/Safari with WebGPU, run locally in the Franok desktop app / llama.cpp, or switch below to Franok 2 (WASM).';
    answer.route = 'edge-info';
    status(session, 'WebGPU unavailable — switch to Franok 2 (WASM) below.');
    return;
  }
  let frame = 0, painted = 0, count = 0, began = 0, position = 0, nextReadout = 0;
  const update = () => {
    frame = 0;
    if (session !== current) return;
    const stream = $('stream'), follow = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 100;
    const body = $('messages').lastElementChild?.querySelector('.body');
    answer.fresh = painted; painted = answer.text.length;
    if (body) writeBody(body, answer, true);
    if (follow) stream.scrollTop = stream.scrollHeight;
    readout(session);
  };
  run.generating = true; run.franok1 = franok1Client; flags();
  try {
    await franok1Client.generate({ session: session.id, system: config.system, turns: transcript.map(t => ({ role: t.role, text: t.text })), maxTokens: config.maxNew || 160, temperature: config.temperature, topP: config.topP }, (d) => {
      if (d.type === 'prefill') {
        position = (Number.isFinite(d.reused) ? d.reused : 0) + (Number.isFinite(d.done) ? d.done : 0);
        if (!run.stopped) status(session, 'Reading prompt · ' + d.done + ' / ' + d.total);
      }
      if (d.type === 'token') {
        const now = performance.now(); if (!count) began = now; count++;
        answer.text += d.text || '';
        if (now >= nextReadout) {
          const speed = count > 1 && now > began ? (count - 1) * 1000 / (now - began) : undefined;
          session.memory = { model: modelKey, position: position + count, speed };
          const runtime = 'Franok-1 255M (' + franok1Backend() + ')';
          if (!run.stopped) status(session, Number.isFinite(speed) ? runtime + ' · ' + number.format(speed) + ' tok/s' : 'Writing with ' + runtime + '…');
          nextReadout = now + 120;
        }
        if (!frame) frame = requestAnimationFrame(update);
      }
      if (d.type === 'done') {
        answer.route = 'webgpu';
        answer.text = d.text;
        const ttft = Number.isFinite(d.ttftMs) ? ' · ' + Math.round(d.ttftMs) + ' ms TTFT' : '';
        const spd = Number.isFinite(d.tokensPerSecond) ? ' · ' + number.format(d.tokensPerSecond) + ' tok/s' : '';
        const backend = franok1Backend();
        session.memory = { model: modelKey, speed: Number.isFinite(d.tokensPerSecond) ? d.tokensPerSecond : undefined, position: d.position, note: backend + ttft + (d.droppedTurns ? ' · ' + d.droppedTurns + ' earlier messages outside context' : '') };
        status(session, d.reason === 'stop' || run.stopped ? 'Generation stopped.' : 'Franok-1 255M (' + backend + ')' + spd + ttft);
        if (!answer.text.trim() && !run.stopped) {
          answer.text = 'Franok-1 255M did not write a readable reply this time. Ask again in other words, or switch below to Franok 2 (WASM).';
          answer.route = 'edge-info';
        }
      }
    });
  } finally { if (frame) cancelAnimationFrame(frame); delete answer.fresh; update(); }
}
async function generate(session, answer, config) {
  answer.modelName = activeEdge ? 'Franok-1' : activeModel.name;
  if (activeEdge && (config.raw || session.edgeMode === 'raw')) config = {...config, calculator:false, raw:true};
  const run = job = { session, status: 'Preparing your message…' };
  flags(); status(session, run.status);
  try {
    const transcript = session.turns.slice(0, -1), asked = transcript.at(-1).text;
    const firstTurn = transcript.length === 1;
    if (activeEdge || !session.languageChosen) session.lang = guessLanguage(asked) || session.lang;
    if (!config.raw && /^(?:what can you do|which model (?:are you|is selected)|what model are you|who are you|what is your name|sen kimsin|hangi model(?:sin| secili)|neler yapabilirsin|ne yapabilirsin)[?.! ]*$/.test(fold(asked.trim()))) {
      const tr = /^(?:sen|hangi|ne|neler)\b/.test(fold(asked.trim()));
      const backend = activeEdge ? (activeLocalEdge ? 'llama.cpp' : 'WebGPU') : 'WebAssembly';
      const name = activeEdge ? 'Franok-1' : activeModel.name;
      const about = activeEdge
        ? session.edgeMode === 'sources'
          ? (tr ? 'Yalnızca kaynaklar açık. Mesajlarından veya bir metinden alıntı yapabilir ve yerel kaynaklara bakabilirim.' : 'Sources only is on. I can quote messages and passages, check local references and solve calculations.')
          : (tr ? 'Mesajlarında arama yapabilir, Türkçe veya İngilizce taslak yazabilirim. Metin paylaşmak için mesajına “Kaynak:” ile başla.' : 'I can search this chat and draft text in English or Turkish. Start a message with “Source:” to ask about a passage. I can make mistakes.')
        : tr ? (activeModel.id === 'v2-logic' ? 'Türkçe ve İngilizce matematik, mantık ve kod sorularında yardımcı olabilirim.' : 'Türkçe ve İngilizce sohbet edebilir ve kısa metinler yazabilirim.')
        : $('capabilities').textContent;
      Object.assign(answer, { tool:'capability', route:'capability', text:name+' · '+backend+'\n\n'+about });
      status(session, 'Current model and answer mode.');
      return;
    }
    const priorTurns = transcript.slice(0,-1);
    const evidence = !config.raw && ((activeEdge && passageEvidence(asked, priorTurns, session.lang))
      || recallEvidence(asked, priorTurns, session.lang));
    if (evidence) {
      Object.assign(answer,evidence);
      if (evidence.value) answer.text = '“' + evidence.value + '”';
      session.mind = {};
      status(session, evidence.sources ? 'Quoted from your message.' : labels[evidence.tool]);
      return;
    }
    // Exact solvers and sure facts answer before the weights are loaded.
    // A complete expression needs neither reference tables nor the dialogue worker.
    const standaloneSum = config.calculator && calculate(asked, session.lang);
    const kb = config.calculator && !standaloneSum ? await knowledge().catch(() => null) : null;
    // A follow-up is read by Thread first for browser models, so the exact solvers and facts see what it refers back to.
    let thread = null;
    if (!config.raw && !standaloneSum && transcript.length > 1) {
      // Let an optional cold download finish in the background on slow connections.
      let timer;
      try {
        thread = await Promise.race([
          threadLayer().then(async layer => {
            if (layer && job === run) await tokenizer();
            return layer;
          }),
          new Promise(resolve => { timer = setTimeout(() => resolve(null), 1200); }),
        ]);
      } catch { thread = null; }
      finally { clearTimeout(timer); }
    }
    const understood = await understand({ text: asked, turns: transcript, lang: session.lang, tok, thread });
    // A request to rework the last reply is the model's job; everything else may be answered by a solver or a fact.
    const found = understood.kind ? { direct: null } : consult({ text: understood.asked, lang: session.lang, state: session.mind || {}, config, kb, force: activeEdge ? {} : session.force || {}, turns: transcript });
    if (found.direct) {
      Object.assign(answer, { text: found.direct.text, tool: found.direct.tool, source: found.direct.source, route: found.direct.route, ...(understood.told ? { thread: understood.told } : {}) });
      session.mind = found.direct.state || {};
      if (['personal','future'].includes(found.direct.kind)) answer.tool = 'missing';
      status(session, answer.tool === 'missing' ? 'No local source.' : found.direct.route === 'solve' ? 'Solved exactly.' : 'Answered from built-in facts.');
      return;
    }
    if (activeEdge && !config.raw) {
      let result = edgeEvidence(asked, session.lang, found, understood, session.edgeMode === 'sources');
      if (kb && !understood.kind && (!result || result.tool === 'missing' || result.tool === 'notes') && isFactPrompt(asked)) {
        status(session, 'Checking the local reference…');
        const fact = checkedFact(await localFactHead(), asked, kb);
        if (fact) result = { ...fact, route:'specialist', tool:'specialist', state:{ ask:asked } };
      }
      const query = !understood.kind && dictionaryRequest(asked, result, found, priorTurns.at(-1));
      if (query) {
        const abort = new AbortController();
        run.cancelLoad = () => abort.abort();
        run.generating = true;
        flags();
        status(session, query.clue
          ? (query.lang === 'tr' ? 'Tanımlar aranıyor…' : 'Searching definitions…')
          : (query.lang === 'tr' ? 'Türkçe sözlük açılıyor…' : 'Opening the English dictionary…'));
        try {
          const entry = await dictionary(query, AbortSignal.any([abort.signal, AbortSignal.timeout(30000)]));
          if (entry) result = entry;
          else if (!result) result = {tool:'missing', route:'missing', text:query.lang === 'tr'
            ? 'Sözlükte tam bir eşleşme bulamadım.' : 'I couldn’t find an exact dictionary match.'};
        } catch {
          if (!run.stopped) result = {tool:'missing',route:'missing', text:query.lang === 'tr'
            ? 'Sözlüğü açamadım. Bağlantını kontrol edip tekrar dene.'
            : 'I couldn’t open the dictionary. Check your connection and try again.'};
        } finally { delete run.cancelLoad; run.generating = false; flags(); }
        if (run.stopped) { status(session, 'Dictionary lookup stopped.'); return; }
      }
      session.mind = result?.state || {};
      if (result) {
        Object.assign(answer, result);
        status(session, labels[result.tool] + ' · on this device');
        return;
      }
    }
    if (activeEdge) {
      session.mind = {};
      answer.unsure = true;
    }
    if (activeLocalEdge && release.localEdge?.available) {
      await generateLocalEdge(session, answer, transcript, config, run);
      return;
    }
    if (activeEdge && !activeLocalEdge && defaultEdge?.webgpu) {
      await generateWebGpuEdge(session, answer, transcript, config, run);
      return;
    }
    if (activeEdge && !activeLocalEdge) {
      answer.text = 'Franok-1-255M-L3-A215M-MTP-Instruct runs natively on CPU via the local Franok desktop app or stock llama.cpp (download the Q4 GGUF in Get). To chat directly in this browser tab, switch the model dropdown above to Franok 2 or Franok 2 Logic.';
      answer.route = 'edge-info';
      status(session, 'Franok-1-255M runs locally via desktop app / llama.cpp.');
      return;
    }
    await tokenizer();
    run.generating = true;
    run.cancelLoad = () => discardWorker(Error('Model download stopped.'));
    flags();
    try { await load((value) => status(session, value)); }
    finally { delete run.cancelLoad; run.generating = false; flags(); }
    if (!session.languageChosen && firstTurn && meaning) {
      try { session.lang = await meaning.language(asked) || session.lang; } catch { /* The session keeps its language. */ }
      if (session === current) strip();
    }
    const id = session.id;
    if (!sessionState.has(id)) {
      try {
        const snap = await loadState(id, modelKey);
        if (snap && !run.stopped) {
          await request({ type: 'restore', session: id, bytes: snap.bytes }, 'restored');
          status(session, 'Model state restored.');
        }
      } catch {
        status(session, 'Model state could not be restored; reading the saved transcript.');
        await load((value) => status(session, value));
      }
    }
    if (run.stopped) { status(session, 'Generation stopped.'); return; }
    let positions = new Map(), promptLength = 0;
    let count = 0, began = 0, nextReadout = 0, frame = 0, painted = 0;
    answer.ids = []; answer.echoes = [];
    const update = () => {
      frame = 0;
      if (session !== current) return;
      const stream = $('stream'), follow = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 100;
      const body = $('messages').lastElementChild?.querySelector('.body');
      answer.fresh = painted; painted = answer.text.length;
      if (body) writeBody(body, answer, true);
      if (follow) stream.scrollTop = stream.scrollHeight; readout(session);
    };
    const onEvent = (kind, d) => {
      if (kind === 'prompt') { promptLength = d.ids.length; positions = promptMap(d.ids, transcript.flatMap((turn, i) => turn.text ? [i] : [])); return; }
      if (kind === 'prefill' && !run.stopped) status(session, 'Reading new tokens · ' + d.done + ' / ' + d.total);
      if (kind === 'restart') {
        answer.text = ''; answer.ids = []; answer.echoes = []; painted = 0;
        if (!run.stopped) status(session, 'Checking the reply and writing it again…');
        if (!frame) frame = requestAnimationFrame(update);
        return;
      }
      if (kind === 'plan') {
        answer.plan = readPlan(d, planNames);
        if (answer.plan && d.lowConfidence) answer.plan.lowConfidence = true;
        if (session !== current || !answer.plan) return;
        const inspector = planNote(answer.plan);
        inspector.blot.live(true); run.blot = inspector.blot;
        $('messages').lastElementChild?.querySelector('.margin')?.replaceChildren(inspector);
        const userBody = $('messages').lastElementChild?.previousElementSibling?.querySelector('.body');
        const { pieces } = split(asked), pick = tags(answer.plan, pieces);
        if (userBody && pick) userBody.replaceChildren(picked(pieces, pick));
        strip(); return;
      }
      if (kind !== 'token' || !Number.isInteger(d.id) || typeof d.text !== 'string') return;
      const now = performance.now();
      if (!count) { began = now; if (!run.stopped) status(session, 'Writing on this device…'); }
      answer.ids.push(d.id);
      const start = answer.text.length; answer.text += d.text;
      const source = positions.get(d.echo?.position);
      if (source !== undefined && d.text.trim()) answer.echoes.push({ start, end: answer.text.length, turn: source });
      count++;
      if (now >= nextReadout) {
        session.memory = { model: modelKey, position: promptLength + count, speed: count > 1 && now > began ? (count - 1) * 1000 / (now - began) : undefined };
        nextReadout = now + 120;
      }
      if (!frame) frame = requestAnimationFrame(update);
    };
    let result, done, made;
    try {
      run.generating = true; flags();
      result = await respond({
        text: asked, turns: transcript, lang: session.lang, state: session.mind || {}, force: session.force || {}, config, kb,
        tok, model: { request }, planNames, session: id, onEvent, holdMin: release.plan?.hold ?? 0.6, thread, understood,
        holdTools: config.calculator ? holdable(planNames, { language: pointsAtOtherLanguage(asked) }) : [],
        act: (event, text, lang) => act(event, text, lang, { tok, names: planNames }),
      });
      done = result.done || {};
      session.mind = result.state || {};
      if (result.route === 'tool') { made = result; Object.assign(answer, { text: result.text, tool: result.tool, source: result.source, ...(result.made ? { made: result.made } : {}) }); }
      else {
        // The checked reply replaces the streamed one; echo marks survive only where the text did not change.
        if (result.text !== answer.text) answer.echoes = answer.echoes.filter((e) => e.end <= result.text.length && result.text.slice(e.start, e.end) === answer.text.slice(e.start, e.end));
        answer.text = result.text;
        if (result.route === 'know') answer.tool = 'know';
        answer.route = result.route;
        if (result.kind) answer.kind = result.kind;
        if (result.grounds?.length) answer.grounds = result.grounds;
        if (result.thread) answer.thread = result.thread;
        if (result.checks?.length) answer.checks = result.checks;
        if (result.uncertain) answer.unsure = true;
        if (answer.plan && answer.checks) answer.plan.checks = answer.checks;
      }
    } finally { if (frame) cancelAnimationFrame(frame); delete answer.fresh; if (!made) update(); }
    sessionState.add(id); run.finishing = true; flags();
    session.memory = { model: modelKey, position: done.position, speed: made ? undefined : done.tokPerSec };
    if (made && session === current) paint();
    if (made?.made?.kind === 'design' && !run.stopped) {
      run.finishing = false; flags();
      try { await writeLine(session, answer, config); } catch { /* The design stands without its line. */ }
      run.finishing = true; flags();
    }
    status(session, made ? (made.tool === 'calculator' ? 'Calculated exactly.' : made.tool === 'language' ? 'Franok writes English and Turkish.' : 'Made locally.')
      : done.reason === 'stop' ? 'Generation stopped.' : !answer.text ? 'Franok ended its reply without text.'
      : answer.route?.startsWith('ground') ? 'Written from built-in notes.' : answer.checks?.length ? 'Ready · checked.' : 'Ready.');
    try {
      const snap = await request({ type: 'snapshot', session: id }, 'snapshot');
      if (snap.session !== id) throw Error('Snapshot session did not match.');
      await saveState(id, modelKey, snap.bytes, snap.position);
      session.memory.note = 'State cached';
    } catch { session.memory.note = 'Model state could not be saved'; }
  } catch (error) {
    status(session, error.message || 'The local model could not finish.');
  } finally {
    run.blot?.live(false);
    delete answer.fresh;
    if (!answer.text) {
      session.turns.pop();
      // Keep a stopped or failed request editable for retry without another copy in history.
      if (!session.draft && session.turns.at(-1)?.role === 'user') session.draft = session.turns.pop().text;
    }
    if (answer.route === 'edge-info') { delete answer.unsure; delete answer.modelName; }
    const last = run.status;
    const saved = await save(session);
    job = null;
    if (session === current) {
      const top = $('stream').scrollTop;
      const follow = $('stream').scrollHeight - top - $('stream').clientHeight < 100;
      paint(); if (!follow) $('stream').scrollTop = top;
      status(session, saved ? last : 'Could not save this transcript. Export it to keep a copy.');
    } else { flags(); history(); }
  }
}
bindDiagram({ tokenizer, windowSize, run: async (payload, progress) => {
  if (job) throw Error('Wait for the current model task to finish.');
  job = {}; flags();
  try { await load(progress); return await request(payload, payload.type === 'trace' ? 'traced' : 'predicted'); }
  finally { job = null; flags(); }
} });
$('composer').onsubmit = (event) => {
  event.preventDefault();
  const text = $('draft').value.trim();
  if (!text || job) return;
  const config = preferences(), recall = recallMessage(text, current.turns, current.lang);
  current.turns.push({ role: 'user', text, at: Date.now() }); current.draft = '';
  if (recall) {
    current.turns.push({ role: 'assistant', text: recall.text, sources: recall.sources, tool: 'recall', at: Date.now() });
    save(); paint(); status(current, 'Searched this session.');
    return;
  }
  const answer = { role: 'assistant', text: '', at: Date.now() };
  current.turns.push(answer); save(); paint(); generate(current, answer, config);
};
$('answer-mode').onchange = () => {
  current.edgeMode = $('answer-mode').value;
  if (sessions.includes(current)) save();
  paint();
};
function renderStarts() {
  const examples = (activeEdge && current.edgeMode === 'raw') || (!activeEdge && !preferences().calculator) ? [
    ['Draft','Write a short invitation to a picnic.'], ['Continue','Finish this sentence: The train arrived'], ['Try','Say hello in English.']
  ] : activeEdge ? [
    ['Read','Source: The night train leaves at 22:10. The day train leaves at 09:30.\nQuestion: When does the night train leave?', 'Ask about a passage'],
    ['Find a word','What do you call a person who makes maps?', 'A person who makes maps'],
    ['Calculate','18 × 24 + 7'], ['Türkçe','Kırağı ne demek?']
  ] : activeModel.id === logicWebModel?.id ? [
    ['Solve','Solve 3x + 7 = 22'], ['Code','What does Python print?\nprint(sum(range(5)))'], ['Calculate','18 × 24 + 7']
  ] : [
    ['Explain','Why is the sky blue?'], ['Türkçe','Kahve nasıl demlenir?'], ['Calculate','18 × 24 + 7'],
    ['Chart','Bar chart: tea 12, coffee 30, juice 7'], ['Design','Design a poster for a jazz night'],
    ['Convert','5 km to miles'], ['Timer','Set a timer for 3 minutes']
  ];
  $('starts').classList.toggle('many',examples.length > 4);
  $('starts').replaceChildren();
  for (const [kind,text,caption] of examples) {
    const li = document.createElement('li'), button = document.createElement('button'), tag = document.createElement('b'), line = document.createElement('span');
    tag.textContent = kind; line.textContent = caption || text; button.append(tag,line);
    button.disabled = Boolean(job);
    button.onclick = () => {
      if (current.draft?.trim()) {
        $('draft').focus(); status(current,'Clear your draft to use a starter.');
        return;
      }
      $('draft').value = current.draft = text;
      $('composer').requestSubmit();
    };
    li.append(button); $('starts').append(li);
  }
}
$('draft').oninput = () => {
  current.draft = $('draft').value;
  if (!sessions.includes(current)) { save(); history(); flags(); }
  else { const s = current; saveDraft(s).catch(() => status(s, 'Could not save this draft.')); }
};
$('draft').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && (preferences().enterSends || e.ctrlKey || e.metaKey)) {
    e.preventDefault(); $('composer').requestSubmit();
  }
};
$('stop').onclick = stop;
$('new').onclick = () => { current = make(); save(); changeView('chat'); paint(); $('draft').focus(); };
$('menu').onclick = () => menu(!document.body.classList.contains('menu'));
$('closemenu').onclick = $('shade').onclick = () => menu(false, true);
$('filter').oninput = history;
document.querySelectorAll('.rail [data-view], .brand').forEach((b) => {
  b.onclick = (e) => { e.preventDefault(); changeView(b.dataset.view || 'chat'); };
});
let searchTimer, sequence = 0, jump = null;
function showMatches(q, hits) {
  const list = $('matches'); list.replaceChildren();
  if (q && !hits.length) list.textContent = 'No matching turns.';
  for (const h of hits) {
    const turn = current.turns[h.index]; if (!turn) continue;
    const row = document.createElement('div'), b = document.createElement('button');
    row.className = 'matchrow';
    b.textContent = 'Turn ' + (h.index + 1) + (h.lexical === 0 ? ' · Related by meaning · ' : ' · ') + excerpt(turn.text, h.focus, current.lang, 150);
    b.onclick = () => { jump = h.index; $('search').close(); };
    row.append(b); list.append(row);
  }
}
function search() {
  const requestId = ++sequence, q = $('query').value.trim(); clearTimeout(searchTimer);
  showMatches(q, q ? retrieve(current.turns, q, 20, current.lang) : []);
  $('searchStatus').textContent = '';
  if (!q || !meaning || !$('semanticSearch').checked) return;
  $('searchStatus').textContent = 'Searching by meaning…';
  searchTimer = setTimeout(async () => {
    try {
      const hits = await meaning.search(current.turns, q, 20, current.lang);
      if (requestId !== sequence || !$('search').open) return;
      showMatches(q, hits); $('searchStatus').textContent = hits.length + ' results from this session.';
    } catch { if (requestId === sequence) $('searchStatus').textContent = 'The model is busy. Word matches are shown.'; }
  }, 160);
}
$('find').onclick = () => {
  $('semanticField').hidden = !meaning;
  $('query').value = ''; search(); $('search').showModal(); $('query').focus();
};
$('query').oninput = $('semanticSearch').onchange = search;
$('search').addEventListener('close', () => {
  ++sequence; clearTimeout(searchTimer);
  const target = jump;
  jump = null;
  if (target !== null) setTimeout(() => highlight(target), 0);
});
// Inside: read one message with the real circuits and show what each of them returned.
$('read-form').onsubmit = async (event) => {
  event.preventDefault();
  const text = $('readText').value.trim(), info = $('readInfo');
  if (!text) return;
  if (job) { info.textContent = 'Wait for the current model task to finish.'; return; }
  job = {}; flags(); info.textContent = 'Reading…';
  try {
    await tokenizer();
    await load((value) => { info.textContent = value; });
    if (!planNames || !meaning) throw Error('These weights carry no Plan and Sense circuits.');
    const sensed = await request({ type: 'sense', id: ++senseCalls, rows: [senseIds(tok, text)] }, 'sensed');
    const lang = sensed.lang[1] > sensed.lang[0] ? 'tr' : 'en';
    const { ids } = buildPrompt(tok, [{ role: 'user', text }], lang, {});
    let plan;
    await request({ type: 'generate', session: scratch, ids, maxTokens: 8, temperature: 0, topP: 1,
      hold: { decision: planNames.decision.map((_, i) => i), min: 0 } }, 'done', (kind, d) => { if (kind === 'plan') plan = readPlan(d, planNames); });
    if (!plan) throw Error('The model returned no plan.');
    const { pieces } = split(text);
    $('read-sense').replaceChildren(bars([{ head: 'language', title: lang === 'tr' ? 'dil' : 'language', names: ['english', 'turkish'], p: Array.from(sensed.lang), top: lang === 'tr' ? 'turkish' : 'english' }], lang));
    $('read-pick').replaceChildren(picked(pieces, tags(plan, pieces)));
    $('read-plan').replaceChildren(planBars({ ...plan, decision: plan.decision, p: plan.p }, planNames, lang));
    $('readout').hidden = false; info.textContent = '';
  } catch (error) { info.textContent = error.message || 'The local model could not finish.'; }
  finally { job = null; flags(); }
};
function fillPrefs(o) {
  $('sysprompt').value = o.system || (activeEdge ? '' : defaults[current.lang]);
  $('sysprompt').hidden = document.querySelector('label[for=sysprompt]').hidden = $('systemhint').hidden = activeEdge && current.edgeMode === 'sources';
  $('calc').closest('label').hidden = activeEdge;
  $('tokens').closest('label').hidden = $('temp').closest('label').hidden = $('topp').closest('label').hidden = activeEdge && current.edgeMode === 'sources';
  $('temp').value = o.temperature; $('topp').value = o.topP;
  $('tempout').value = o.temperature.toFixed(2); $('pout').value = o.topP.toFixed(2); $('tokens').value = o.maxNew;
  $('calc').checked = o.calculator; $('enter').checked = o.enterSends;
  $('systemhint').textContent = activeEdge ? 'Optional instructions for generated replies. Local lookups do not use this prompt.' : 'Changing the prompt means Franok has to read this conversation again.';
}
$('controls').onclick = () => { fillPrefs(preferences()); $('prefs').showModal(); };
$('temp').oninput = () => ($('tempout').value = Number($('temp').value).toFixed(2));
$('topp').oninput = () => ($('pout').value = Number($('topp').value).toFixed(2));
$('resetprefs').onclick = () => fillPrefs(sessionSettings());
$('prefsform').onsubmit = async (e) => {
  e.preventDefault();
  const sys = $('sysprompt').value.trim();
  current[activeEdge ? 'edgeOptions' : 'options'] = settings({ system: !activeEdge && sys === defaults[current.lang] ? '' : sys, temperature: $('temp').value, topP: $('topp').value, maxNew: $('tokens').value, calculator: $('calc').checked, enterSends: $('enter').checked });
  if (await save()) { strip(); $('prefs').close(); status(current, 'Session controls saved.'); }
};
$('actions').onclick = () => { $('rename').value = title(current); $('manage').showModal(); };
$('renameform').onsubmit = async (e) => { e.preventDefault(); current.name = $('rename').value.trim(); if (await save()) { paint(); $('manage').close(); } };
$('exportchat').onclick = () => {
  const text = current.turns.map((t) => author(t) + '\n' + t.text).join('\n\n');
  const a = document.createElement('a'), url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  a.href = url; a.download = 'franok-' + current.id + '.txt'; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000); $('manage').close();
};
$('deletechat').onclick = () => { $('manage').close(); $('confirmdelete').showModal(); };
$('reallydelete').onclick = async () => {
  try { await removeSession(current.id); }
  catch { $('confirmdelete').close(); status(current, 'Could not delete this session.'); return; }
  sessionState.delete(current.id); sessions.splice(sessions.indexOf(current), 1);
  current = sessions[0] || make(); setActive(current.id); $('confirmdelete').close(); paint();
};
document.querySelectorAll('[data-close]').forEach((b) => (b.onclick = () => b.closest('dialog').close()));
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && document.body.classList.contains('menu')) menu(false, true);
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k' && !document.querySelector('dialog[open]')) {
    e.preventDefault(); menu(true);
  }
});
function theme(value) {
  document.documentElement.dataset.theme = value;
  $('theme').setAttribute('aria-label', value === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  document.querySelector('meta[name=theme-color]').content = value === 'dark' ? '#1d1629' : '#fbfaf8';
}
theme(localStorage.getItem('franok.theme') || 'light');
$('theme').onclick = () => {
  const value = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  localStorage.setItem('franok.theme', value); theme(value);
};
window.addEventListener('popstate', () => changeView(location.hash.slice(1), true));
changeView(location.hash.slice(1), true); $('draft').disabled = false; paint();
