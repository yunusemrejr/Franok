import { unsupportedOutput, languageNotice, detectLanguage } from './language.mjs';
import { calculate } from './calculator.mjs';
import { bindDiagram } from './diagram.mjs';
import { buildPrompt, retrieve, recallMessage, excerpt } from './session.mjs';
import { Tokenizer } from './tokenizer.mjs';
import { defaults, settings, weightFormat } from './config.mjs';
import { loadSessions, saveSession, saveDraft, removeSession, activeId, setActive, loadState, saveState } from './store.mjs';

const $ = (id) => document.getElementById(id);
const make = () => ({ id: crypto.randomUUID(), lang: 'en', turns: [], draft: '', options: {}, updated: Date.now() });
const title = (s) => s.name || s.turns.find((t) => t.role === 'user')?.text.slice(0, 60) || 'New conversation';
const sessions = await loadSessions();
let current = sessions.find((s) => s.id === activeId()) || sessions[0] || make();
let view, worker, pending, ready, tokenizerPromise, job;
const sessionState = new Set();
const release = await fetch('./release.json').then((r) => r.ok ? r.json() : {}).catch(() => ({}));
const format = weightFormat(release);
const modelKey = [release.version, release.revision, format, release.formats?.[format]?.sha256].join(':');
const number = new Intl.NumberFormat('en', { maximumFractionDigits: 1 });
const dates = new Intl.DateTimeFormat('en', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
const sizeLabel = (bytes) => Number.isFinite(bytes) && bytes > 0 ? number.format(bytes / 1e6) + ' MB' : '';
const defaultSize = sizeLabel(release.formats?.[format]?.bytes);
const firstRun = defaultSize ? 'One ' + defaultSize + ' download before your first reply.' : 'Download the model once; replies run on this device.';
const published = (value) => typeof value === 'string' && value && value !== 'TODO';
const https = (value) => {
  try { const url = new URL(value); return url.protocol === 'https:' ? url.href : null; }
  catch { return null; }
};
let semanticSearchReady = false;
$('platform-name').textContent = location.protocol === 'franok:' ? 'Ubuntu desktop' : 'On this device';
$('platform-detail').textContent = 'WebAssembly';
$('precision').textContent = [release.version && 'v' + release.version, format.toUpperCase()].filter(Boolean).join(' · ');
const windowSize = release.architectureWindow ?? 512;
for (const node of document.querySelectorAll('[data-window]')) node.textContent = windowSize;
const facts = [];
if (Number.isFinite(release.parameters) && release.parameters > 0) facts.push(number.format(release.parameters / 1e6) + ' million parameters');
if (Number.isFinite(release.benchmark?.tokensPerSecond) && published(release.benchmark.device)) facts.push(number.format(release.benchmark.tokensPerSecond) + ' tokens/s on ' + release.benchmark.device);
$('model-facts').textContent = facts.join(' · ');
$('model-facts').hidden = !facts.length;
if (published(release.evaluation?.summary)) {
  $('eval-facts').hidden = false;
  $('eval-facts').textContent = release.evaluation.summary;
  const url = https(release.evaluation.url);
  if (url) { const a = document.createElement('a'); a.href = url; a.textContent = ' Read the evaluation ↗'; $('eval-facts').append(a); }
}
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
for (const [name, label] of [['q4', 'Smaller download'], ['q8', 'Higher precision']]) {
  const asset = release.formats?.[name], url = https(asset?.publicUrl) || https(asset?.url);
  const row = document.createElement(url ? 'a' : 'div');
  if (url) row.href = url;
  for (const [tag, value] of [['strong', name.toUpperCase()], ['span', label], ['small', sizeLabel(asset?.bytes) || 'Size pending']]) {
    const el = document.createElement(tag); el.textContent = value; row.append(el);
  }
  $('weightfiles').append(row);
}
function tokenizer() {
  tokenizerPromise ??= fetch(release.tokenizer || './tokenizer.json').then(async (r) => {
    if (!r.ok) throw Error('Could not open the tokenizer.');
    return new Tokenizer(await r.json());
  }).catch((error) => { tokenizerPromise = null; throw error; });
  return tokenizerPromise;
}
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
function changeView(name, replace = false) {
  view = ['chat', 'about', 'downloads'].includes(name) ? name : 'chat';
  for (const key of ['chat', 'about', 'downloads']) $(key).hidden = key !== view;
  document.querySelectorAll('.tabs [data-view]').forEach((b) => {
    if (b.dataset.view === view) b.setAttribute('aria-current', 'page');
    else b.removeAttribute('aria-current');
  });
  $('viewname').textContent = view === 'chat' ? title(current) : view === 'about' ? 'Architecture' : 'Downloads';
  $('find').hidden = $('actions').hidden = view !== 'chat';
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
const labels = { calculator: 'Calculator', language: 'Language setting', recall: 'Session search', user: 'You', assistant: 'Franok' };
const author = (turn) => (Object.hasOwn(labels, turn.tool) ? labels[turn.tool] : labels[turn.role]) || 'Franok';
function writeBody(body, turn) {
  if (!turn.echoes?.length) { body.textContent = turn.text; return; }
  body.replaceChildren();
  let end = 0;
  for (const echo of turn.echoes) {
    if (echo.start < end || echo.end > turn.text.length || !current.turns[echo.turn]) continue;
    body.append(turn.text.slice(end, echo.start));
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'echo-pointer';
    b.textContent = turn.text.slice(echo.start, echo.end);
    b.title = 'Copied from turn ' + (echo.turn + 1);
    b.setAttribute('aria-label', b.textContent + ' — copied from turn ' + (echo.turn + 1));
    b.onclick = () => highlight(echo.turn); body.append(b); end = echo.end;
  }
  body.append(turn.text.slice(end));
}
function message(t, index) {
  const item = document.createElement('article'), h = document.createElement('header'), body = document.createElement('div');
  item.className = 'message ' + t.role; item.id = 'turn-' + index; item.tabIndex = -1;
  h.textContent = author(t);
  if (Number.isFinite(t.at)) { const time = document.createElement('small'); time.textContent = dates.format(t.at); h.append(time); }
  body.className = 'body'; writeBody(body, t); item.append(h, body);
  if (t.tool === 'recall') for (const source of t.sources || []) {
    const b = document.createElement('button'); b.className = 'source'; b.textContent = 'Go to turn ' + (source + 1);
    b.onclick = () => highlight(source); item.append(b);
  }
  return item;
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
  $('stop').disabled = !own || job.stopped || job.finishing;
  $('lang').disabled = $('controls').disabled = own;
  $('actions').disabled = own || !sessions.includes(current);
}
function paint() {
  const empty = !current.turns.length;
  $('chat').classList.toggle('empty', empty); $('emptylinks').hidden = $('welcome').hidden = !empty;
  $('lang').value = current.lang; $('draft').value = current.draft || '';
  const rows = document.createDocumentFragment();
  current.turns.forEach((turn, i) => rows.append(message(turn, i)));
  $('messages').replaceChildren(rows); $('stream').scrollTop = $('stream').scrollHeight;
  $('find').disabled = empty;
  if (view === 'chat') $('viewname').textContent = title(current);
  status(current, job?.session === current ? job.status : ready ? 'Model ready on this device.' : firstRun);
  readout(current); flags(); history();
}
function discardWorker(error) {
  worker?.terminate(); worker = null; ready = false; sessionState.clear();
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
  await request({ type: 'load', format }, 'ready', (kind, d) => {
    if (kind === 'download' && Number.isFinite(d.pct)) progress('Downloading model · ' + number.format(d.pct) + '%');
  });
  ready = true;
}
function stop() {
  if (job?.session !== current || job.finishing) return;
  job.stopped = true; flags(); status(current, 'Stopping…');
  if (pending?.expected === 'done') worker.postMessage({ type: 'stop' });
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
async function generate(session, answer, config) {
  const run = job = { session, status: 'Preparing your message…' };
  flags(); status(session, run.status);
  try {
    const tok = await tokenizer();
    const transcript = session.turns.slice(0, -1);
    const { ids } = buildPrompt(tok, transcript, session.lang, config);
    if (!Array.isArray(ids) || ids.at(-1) !== 4 || ids.some((id) => !Number.isInteger(id))) throw Error('Could not prepare the conversation.');
    await load((value) => status(session, value));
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
    const positions = promptMap(ids, transcript.flatMap((turn, i) => turn.text ? [i] : []));
    let count = 0, began = 0, nextReadout = 0, frame = 0;
    answer.ids = []; answer.echoes = [];
    const update = () => {
      frame = 0;
      if (session !== current) return;
      const stream = $('stream'), follow = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 100;
      const body = $('messages').lastElementChild?.querySelector('.body');
      if (body) writeBody(body, answer);
      if (follow) stream.scrollTop = stream.scrollHeight; readout(session);
    };
    let done;
    try {
      done = await request({ type: 'generate', session: id, ids, maxTokens: config.maxNew, temperature: config.temperature, topP: config.topP }, 'done', (kind, d) => {
        if (kind === 'prefill' && !run.stopped) status(session, 'Reading new tokens · ' + d.done + ' / ' + d.total);
        if (kind !== 'token' || !Number.isInteger(d.id) || typeof d.text !== 'string') return;
        const now = performance.now();
        if (!count) { began = now; if (!run.stopped) status(session, 'Generating on this device…'); }
        answer.ids.push(d.id);
        const start = answer.text.length; answer.text += d.text;
        const source = positions.get(d.echo?.position);
        if (source !== undefined && d.text.trim()) answer.echoes.push({ start, end: answer.text.length, turn: source });
        count++;
        if (now >= nextReadout) {
          session.memory = { model: modelKey, position: ids.length + count, speed: count > 1 && now > began ? (count - 1) * 1000 / (now - began) : undefined };
          nextReadout = now + 120;
        }
        if (!frame) frame = requestAnimationFrame(update);
      });
    } finally { if (frame) cancelAnimationFrame(frame); update(); }
    sessionState.add(id); run.finishing = true; flags();
    session.memory = { model: modelKey, position: done.position, speed: done.tokPerSec };
    status(session, done.reason === 'stop' ? 'Generation stopped.' : answer.text ? 'Generated on this device.' : 'Franok ended its reply without text.');
    try {
      const snap = await request({ type: 'snapshot', session: id }, 'snapshot');
      if (snap.session !== id) throw Error('Snapshot session did not match.');
      await saveState(id, modelKey, snap.bytes, snap.position);
      session.memory.note = 'State saved on this device';
    } catch { session.memory.note = 'Model state could not be saved'; }
  } catch (error) {
    status(session, error.message || 'The local model could not finish.');
  } finally {
    if (!answer.text) session.turns.pop();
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
  if (!current.languageChosen && !current.turns.length) current.lang = detectLanguage(text) || current.lang;
  const config = settings(current.options), recall = recallMessage(text, current.turns, current.lang);
  current.turns.push({ role: 'user', text, at: Date.now() }); current.draft = '';
  const result = !recall && config.calculator ? calculate(text, current.lang) : null;
  if (recall || result || unsupportedOutput(text)) {
    const tool = recall ? 'recall' : result ? 'calculator' : 'language';
    current.turns.push({ role: 'assistant', text: recall?.text || result?.text || languageNotice[current.lang], sources: recall?.sources, tool, at: Date.now() });
    save(); paint(); status(current, result ? 'Calculated on this device.' : recall ? 'Searched this session.' : 'Response language setting.');
    return;
  }
  const answer = { role: 'assistant', text: '', at: Date.now() };
  current.turns.push(answer); save(); paint(); generate(current, answer, config);
};
$('draft').oninput = () => {
  current.draft = $('draft').value;
  if (!sessions.includes(current)) { save(); history(); flags(); }
  else { const s = current; saveDraft(s).catch(() => status(s, 'Could not save this draft.')); }
};
$('draft').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && (settings(current.options).enterSends || e.ctrlKey || e.metaKey)) {
    e.preventDefault(); $('composer').requestSubmit();
  }
};
$('stop').onclick = stop;
$('new').onclick = () => { current = make(); save(); changeView('chat'); paint(); $('draft').focus(); };
$('lang').onchange = () => { current.lang = $('lang').value; current.languageChosen = true; save(); };
$('menu').onclick = () => menu(!document.body.classList.contains('menu'));
$('closemenu').onclick = $('shade').onclick = () => menu(false, true);
$('filter').oninput = history;
document.querySelectorAll('[data-view], .brand').forEach((b) => {
  b.onclick = (e) => { e.preventDefault(); changeView(b.dataset.view || 'chat'); };
});
let searchWorker, searchTimer, sequence = 0, jump = null;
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
  if (!q || !semanticSearchReady || !$('semanticSearch').checked) return;
  $('searchStatus').textContent = 'Searching by meaning…';
  searchTimer = setTimeout(() => {
    if (!searchWorker) {
      searchWorker = new Worker(new URL('./search-worker.mjs', import.meta.url), { type: 'module' });
      const fail = () => { $('searchStatus').textContent = 'Meaning search is unavailable. Word matches are shown.'; };
      searchWorker.onerror = () => { fail(); searchWorker.terminate(); searchWorker = null; };
      searchWorker.onmessage = ({ data }) => {
        if (data.sequence !== sequence || !$('search').open) return;
        if (data.error) { fail(); return; }
        showMatches($('query').value.trim(), data.matches); $('searchStatus').textContent = data.matches.length + ' results from this session.';
      };
      searchWorker.postMessage({ turns: current.turns.map(({ text }) => ({ text })), spec: release.search });
    }
    searchWorker.postMessage({ sequence: requestId, query: q, lang: current.lang });
  }, 160);
}
$('find').onclick = () => {
  $('query').value = ''; search(); $('search').showModal(); $('query').focus();
  if (release.search && !semanticSearchReady) tokenizer().then((tok) => {
    semanticSearchReady = tok.pieces.length === release.search.vocab;
    $('semanticField').hidden = !semanticSearchReady;
  }).catch(() => { /* Word search does not need the tokenizer. */ });
};
$('query').oninput = $('semanticSearch').onchange = search;
$('search').addEventListener('close', () => {
  ++sequence; clearTimeout(searchTimer); searchWorker?.terminate(); searchWorker = null;
  const target = jump;
  jump = null;
  if (target !== null) setTimeout(() => highlight(target), 0);
});
function fillPrefs(o) {
  $('sysprompt').value = o.system || defaults[current.lang];
  $('temp').value = o.temperature; $('topp').value = o.topP;
  $('tempout').value = o.temperature.toFixed(2); $('pout').value = o.topP.toFixed(2); $('tokens').value = o.maxNew;
  $('calc').checked = o.calculator; $('enter').checked = o.enterSends;
  $('systemhint').textContent = 'Changing the prompt means Franok has to read this conversation again.';
}
$('controls').onclick = () => { fillPrefs(settings(current.options)); $('prefs').showModal(); };
$('temp').oninput = () => ($('tempout').value = Number($('temp').value).toFixed(2));
$('topp').oninput = () => ($('pout').value = Number($('topp').value).toFixed(2));
$('resetprefs').onclick = () => fillPrefs(settings());
$('prefsform').onsubmit = async (e) => {
  e.preventDefault();
  const sys = $('sysprompt').value.trim();
  current.options = settings({ system: sys === defaults[current.lang] ? '' : sys, temperature: $('temp').value, topP: $('topp').value, maxNew: $('tokens').value, calculator: $('calc').checked, enterSends: $('enter').checked });
  if (await save()) { $('prefs').close(); status(current, 'Session controls saved.'); }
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
    e.preventDefault(); if (innerWidth <= 650) menu(true); else $('filter').focus();
  }
});
function theme(value) {
  document.documentElement.dataset.theme = value;
  $('theme').setAttribute('aria-label', value === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
}
theme(localStorage.getItem('franok.theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
$('theme').onclick = () => {
  const value = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  localStorage.setItem('franok.theme', value); theme(value);
};
window.addEventListener('popstate', () => changeView(location.hash.slice(1), true));
changeView(location.hash.slice(1), true); $('draft').disabled = false; paint();
