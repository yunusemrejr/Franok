// Makers: what Franok builds instead of a text reply. The network decides the maker and tags the words;
// this module turns the tags into a plain JSON "made" and renders it as an interactive, on-device result.
import { parse as parseConversion, convert, parseNumber, parseDuration, formatNumber, unitName, unitSymbol, alternatives, UNITS, fold } from './convert.mjs';

export const MAKERS = ['chart', 'design', 'convert', 'timer'];
export const TONES = ['warm', 'cool', 'earth', 'night', 'vivid', 'soft'];
export const FORMS = ['poster', 'card', 'banner'];
const MAX_ROWS = 24;
const MAX_SECONDS = 359999;

const S = {
  en: {
    chart: 'Chart', design: 'Design', convert: 'Conversion', timer: 'Timer', view: 'View',
    bar: 'Bars', line: 'Line', donut: 'Donut', table: 'Table', label: 'Label', value: 'Value', total: 'Total',
    shuffle: 'Shuffle', save: 'Save HTML', saveFail: 'Could not save', tone: 'Tone', form: 'Form',
    start: 'Start', pause: 'Pause', reset: 'Reset', swap: 'Swap units', others: 'Other units', amount: 'Amount',
    done: 'Time is up', ends: 'Ends', share: 'Share',
    tones: { warm: 'Warm', cool: 'Cool', earth: 'Earth', night: 'Night', vivid: 'Vivid', soft: 'Soft' },
    forms: { poster: 'Poster', card: 'Card', banner: 'Banner' },
    admit: 'Admit one',
  },
  tr: {
    chart: 'Grafik', design: 'Tasarım', convert: 'Dönüşüm', timer: 'Zamanlayıcı', view: 'Görünüm',
    bar: 'Çubuk', line: 'Çizgi', donut: 'Halka', table: 'Tablo', label: 'Etiket', value: 'Değer', total: 'Toplam',
    shuffle: 'Karıştır', save: 'HTML kaydet', saveFail: 'Kaydedilemedi', tone: 'Ton', form: 'Biçim',
    start: 'Başlat', pause: 'Duraklat', reset: 'Sıfırla', swap: 'Birimleri değiştir', others: 'Diğer birimler', amount: 'Miktar',
    done: 'Süre doldu', ends: 'Biter', share: 'Pay',
    tones: { warm: 'Sıcak', cool: 'Soğuk', earth: 'Toprak', night: 'Gece', vivid: 'Canlı', soft: 'Yumuşak' },
    forms: { poster: 'Afiş', card: 'Kart', banner: 'Pankart' },
    admit: 'Giriş bileti',
  },
};

const esc = (s) => String(s).replace(/[&<>"'`]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;', '`': '&#96;' })[c]);
const hash = (s) => {
  let x = 2166136261;
  for (const ch of String(s)) x = Math.imul(x ^ ch.codePointAt(0), 16777619) >>> 0;
  return x >>> 0;
};
const upper = (s, lang) => String(s).toLocaleUpperCase(lang === 'tr' ? 'tr-TR' : 'en-US');
const L = (lang) => (lang === 'tr' ? 'tr' : 'en');

// ---------------------------------------------------------------------------------------------
// build: tags -> made
// ---------------------------------------------------------------------------------------------

// The network tags tokens, and a word can be several tokens. When part of a word is tagged label or topic,
// the rest of that word takes the tag, so "j|azz" reads as "jazz".
export function wholeWords(pieces, pick) {
  const out = pick.slice();
  const joins = (i) => i < pieces.length && /^[\p{L}\p{M}'’]/u.test(pieces[i]) && /[\p{L}\p{M}'’]$/u.test(pieces[i - 1]);
  for (let start = 0, i = 1; i <= pieces.length; i++) {
    if (joins(i)) continue;
    const tag = out.slice(start, i).find((t) => t === 'label' || t === 'topic');
    if (tag) for (let j = start; j < i; j++) if (out[j] === 'none' && /\p{L}/u.test(pieces[j])) out[j] = tag;
    start = i;
  }
  return out;
}

function tagGroups(pieces, pick) {
  const out = [];
  pieces.forEach((p, i) => {
    const tag = pick[i] || 'none';
    const last = out[out.length - 1];
    const blank = !String(p).trim();
    if (tag === 'none') {
      if (blank) { if (last) last.text += p; return; }
      // a "," or "." between two digits that the network left untagged still belongs to the number
      if (/^[.,]$/.test(p) && last && last.tag === 'value' && /\d$/.test(last.text) && /^\d/.test(pieces[i + 1] || '') && pick[i + 1] === 'value') {
        last.text += p;
        return;
      }
      out.push({ tag: 'none', text: p });
      return;
    }
    if (last && last.tag === tag) last.text += p;
    else if (blank && last) last.text += p;
    else out.push({ tag, text: p });
  });
  return out;
}

const cleanLabel = (s) =>
  String(s).replace(/\s+/g, ' ').replace(/^[\s:;,.\-–—()'"“”]+|[\s:;,.\-–—()'"“”]+$/g, '').slice(0, 40);
const cleanTopic = (s, max = 60) => {
  let t = String(s).replace(/\s+/g, ' ').replace(/^[\s:;,.\-–—()'"“”]+|[\s:;,.\-–—()'"“”]+$/g, '');
  if (t.length > max) {
    t = t.slice(0, max);
    const sp = t.lastIndexOf(' ');
    if (sp > max * 0.5) t = t.slice(0, sp);
  }
  return t;
};

function readValue(text, lang) {
  const t = String(text).replace(/[\s $€£₺]/g, '').replace(/[.,;:]+$/, '');
  const m = /^([-−–]?\d[\d.,]*)(%?)$/.exec(t);
  if (!m) return null;
  const v = parseNumber(m[1], lang);
  return Number.isFinite(v) ? { v, pct: m[2] === '%' } : null;
}

const MONTHS = 'january february march april may june july august september october november december|ocak subat mart nisan mayis haziran temmuz agustos eylul ekim kasim aralik'.split('|').map((s) => s.split(' '));
const DAYS = 'monday tuesday wednesday thursday friday saturday sunday|pazartesi sali carsamba persembe cuma cumartesi pazar'.split('|').map((s) => s.split(' '));
function orderIndex(label, lists) {
  const f = fold(label);
  for (const names of lists) {
    const i = names.findIndex((n) => f === n || (f.length >= 3 && n.startsWith(f.slice(0, 3)) && f.length <= n.length && n.startsWith(f.replace(/\.$/, ''))));
    if (i >= 0) return i;
  }
  return -1;
}
function looksOrdered(labels) {
  if (labels.length < 3) return false;
  for (const lists of [MONTHS, DAYS]) {
    const idx = labels.map((l) => orderIndex(l, lists));
    if (idx.every((i) => i >= 0) && idx.every((i, k) => k === 0 || i > idx[k - 1])) return true;
  }
  const nums = labels.map((l) => {
    const m = /(\d+)\s*$/.exec(l) || /^(\d+)/.exec(l);
    return m ? Number(m[1]) : NaN;
  });
  return nums.every(Number.isFinite) && nums.every((n, k) => k === 0 || n > nums[k - 1]);
}

export function chartViews(made) {
  const rows = made.rows;
  const views = ['bar'];
  if (rows.length >= 3) views.push('line');
  if (rows.length >= 2 && rows.length <= 6 && rows.every((r) => r.value > 0)) views.push('donut');
  views.push('table');
  return views;
}

function buildChart({ text, lang, pieces, pick }) {
  const groups = tagGroups(pieces, pick);
  const items = [];
  const topicParts = [];
  for (const g of groups) {
    if (g.tag === 'topic') topicParts.push(g.text);
    else if (g.tag === 'label') {
      const label = cleanLabel(g.text);
      if (label) items.push({ k: 'L', label });
    } else if (g.tag === 'value') {
      const v = readValue(g.text, lang);
      if (v) items.push({ k: 'V', ...v });
    }
  }
  const pairUp = (first, second) => {
    const out = [];
    for (let i = 0; i < items.length; i++) {
      if (items[i].k === first && items[i + 1] && items[i + 1].k === second) {
        const a = items[i];
        const b = items[i + 1];
        out.push({ label: (a.label ?? b.label), v: a.v ?? b.v, pct: !!(a.pct || b.pct) });
        i++;
      }
    }
    return out;
  };
  const lv = pairUp('L', 'V');
  const vl = pairUp('V', 'L');
  const pairs = vl.length > lv.length ? vl : lv;
  if (pairs.length < 2) return null;
  const rows = pairs.slice(0, MAX_ROWS).map((p) => ({ label: p.label, value: p.v }));
  const made = { kind: 'chart', title: cleanTopic(topicParts.join(' '), 60), rows, view: 'bar' };
  if (pairs.every((p) => p.pct)) made.unit = '%';
  const views = chartViews(made);
  const f = fold(text);
  const wantsPie = /\b(pie|donut|doughnut|share|breakdown|pasta|halka|dilim|dagilim|oran)\b/.test(f);
  const sum = rows.reduce((a, r) => a + r.value, 0);
  if (looksOrdered(rows.map((r) => r.label)) && views.includes('line')) made.view = 'line';
  else if (views.includes('donut') && (wantsPie || (made.unit === '%' && Math.abs(sum - 100) < 1.5))) made.view = 'donut';
  return made;
}

function buildDesign({ text, lang, pieces, pick, tone }) {
  const groups = tagGroups(pieces, pick);
  let topic = cleanTopic(groups.filter((g) => g.tag === 'topic').map((g) => g.text).join(' '));
  if (!topic) topic = cleanTopic(groups.filter((g) => g.tag === 'label').map((g) => g.text).join(' '));
  if (!topic) return null;
  // "a jazz night" names the subject as "jazz night": a leading article is not part of the title.
  topic = topic.replace(/^(?:an?|the|my|our|bir|benim|bizim)\s+(?=\S)/i, '');
  const f = fold(text);
  let form = 'poster';
  if (/\b(banner|pankart|kapak|header|baslik gorseli)\b/.test(f)) form = 'banner';
  else if (/\b(card|kart|kartvizit|ticket|bilet|davetiye|invitation)\b/.test(f)) form = 'card';
  return { kind: 'design', topic, tone: TONES.includes(tone) ? tone : 'vivid', form, variant: hash(topic) % 6 };
}

function buildTimer({ text, lang, pieces, pick }) {
  const seconds = parseDuration(text, lang);
  if (!seconds || seconds > MAX_SECONDS) return null;
  const label = cleanTopic(tagGroups(pieces, pick).filter((g) => g.tag === 'topic').map((g) => g.text).join(' '), 40);
  const made = { kind: 'timer', seconds, label, left: seconds };
  return made;
}

export function build(decision, { text, lang, pieces, pick, tone } = {}) {
  lang = L(lang);
  text = String(text ?? '');
  pieces = Array.isArray(pieces) ? pieces : [text];
  pick = Array.isArray(pick) ? pick : pieces.map(() => 'none');
  const ctx = { text, lang, pieces, pick, tone };
  try {
    switch (decision) {
      case 'chart': return buildChart(ctx);
      case 'design': return buildDesign(ctx);
      case 'convert': {
        const c = parseConversion(text, lang);
        return c ? { kind: 'convert', ...c } : null;
      }
      case 'timer': return buildTimer(ctx);
      default: return null;
    }
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------------------------
// describe
// ---------------------------------------------------------------------------------------------

export function fmtDuration(seconds) {
  const s = Math.max(0, Math.ceil(seconds - 1e-6));
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  return hh ? `${hh}:${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}` : `${mm}:${String(ss).padStart(2, '0')}`;
}

export function describe(made, lang) {
  lang = L(lang);
  const t = S[lang];
  switch (made && made.kind) {
    case 'chart': {
      const body = made.rows.map((r) => `${r.label} ${formatNumber(r.value, lang)}${made.unit || ''}`).join(', ');
      return `${t.chart}${made.title ? ` (${made.title})` : ''}: ${body}`;
    }
    case 'design':
      return `${t.design}: ${t.forms[made.form] || t.forms.poster}, ${made.topic}${made.line ? ` - ${made.line}` : ''}`;
    case 'convert':
      return `${t.convert}: ${formatNumber(made.value, lang)} ${unitSymbol(made.from)} = ${formatNumber(made.result, lang)} ${unitSymbol(made.to)}`;
    case 'timer':
      return `${t.timer}: ${fmtDuration(made.seconds)}${made.label ? ` (${made.label})` : ''}`;
    default:
      return '';
  }
}

// ---------------------------------------------------------------------------------------------
// DOM helpers
// ---------------------------------------------------------------------------------------------

const SVGNS = 'http://www.w3.org/2000/svg';
function h(tag, attrs, ...kids) {
  const svg = tag.startsWith('svg:');
  const n = svg ? document.createElementNS(SVGNS, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) n.setAttribute(k, v === true ? '' : String(v));
  for (const c of kids.flat()) if (c != null && c !== false) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}
const reduced = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
let uid = 0;
// Entrance animations play once per thing: a re-render of the same made (the app re-renders while it streams) stays still.
const SEEN = new Set();
function firstTime(key) {
  if (SEEN.has(key)) return false;
  SEEN.add(key);
  if (SEEN.size > 400) SEEN.delete(SEEN.values().next().value);
  return true;
}
const pct = (n, lang) => new Intl.NumberFormat(lang === 'tr' ? 'tr-TR' : 'en-US', { maximumFractionDigits: 1 }).format(n);
const fmtVal = (v, unit, lang) => `${formatNumber(v, lang)}${unit || ''}`;

function key(label, props = {}, onClick) {
  const b = h('button', { type: 'button', class: 'key', ...props }, label);
  if (onClick) b.addEventListener('click', onClick);
  return b;
}

// ---------------------------------------------------------------------------------------------
// render
// ---------------------------------------------------------------------------------------------

export function render(node, made, { lang, onChange, requestLine } = {}) {
  lang = L(lang);
  const root = h('div', { class: `made made-${made.kind}` });
  node.replaceChildren(root);
  const emit = (m) => { if (typeof onChange === 'function') onChange(m); };
  let off = () => {};
  try {
    const fn = { chart: renderChart, design: renderDesign, convert: renderConvert, timer: renderTimer }[made.kind];
    if (!fn) throw new Error('unknown maker');
    off = fn(root, made, { lang, onChange: emit, requestLine }) || off;
  } catch {
    root.replaceChildren(h('p', { class: 'made-fallback' }, describe(made, lang)));
  }
  return () => { off(); root.remove(); };
}

// ===== chart ================================================================================

function renderChart(root, made, { lang, onChange }) {
  const t = S[lang];
  const m = { ...made, rows: made.rows.map((r) => ({ ...r })) };
  const views = chartViews(m);
  if (!views.includes(m.view)) m.view = views[0];
  let animate = firstTime('chart:' + JSON.stringify([m.title, m.rows]));
  const label = m.title || t.chart;

  const sw = h('div', { class: 'made-switch', role: 'group', 'aria-label': t.view });
  const keys = new Map();
  for (const v of views) {
    const k = key(t[v], { 'aria-pressed': String(v === m.view) }, () => { if (m.view !== v) { m.view = v; sync(); onChange({ ...m }); } });
    keys.set(v, k);
    sw.append(k);
  }
  const head = h('div', { class: 'made-head' }, h('p', { class: 'mc-title' }, label), sw);
  const plot = h('div', { class: 'mc-plot' });
  root.append(head, plot);

  let sort = { by: 'order', dir: 1 };
  let drawn = 0;
  const cleanups = [];
  function draw() {
    cleanups.splice(0).forEach((f) => f());
    plot.replaceChildren();
    plot.className = `mc-plot mc-${m.view}${animate && !reduced() ? ' draw' : ''}`;
    const width = Math.round(plot.clientWidth) || 328;
    drawn = width;
    const args = { rows: m.rows, unit: m.unit, lang, label, width, cleanups };
    ({ bar: drawBars, line: drawLine, donut: drawDonut, table: drawTable }[m.view])(plot, args, sort, () => { draw(); });
  }
  function sync() {
    for (const [v, k] of keys) k.setAttribute('aria-pressed', String(v === m.view));
    animate = false;
    draw();
  }
  draw();
  animate = false;
  let ro;
  if (typeof ResizeObserver === 'function') {
    ro = new ResizeObserver(() => {
      const w = Math.round(plot.clientWidth);
      if (w && w !== drawn && (m.view === 'line' || m.view === 'bar')) draw();
    });
    ro.observe(plot);
  }
  return () => { ro && ro.disconnect(); cleanups.splice(0).forEach((f) => f()); };
}

function drawBars(plot, { rows, unit, lang, label }) {
  const vals = rows.map((r) => r.value);
  const lo = Math.min(0, ...vals);
  const hi = Math.max(0, ...vals) || 1;
  const span = hi - lo || 1;
  const longest = Math.max(...rows.map((r) => [...r.label].length));
  const horizontal = rows.length > 6 || longest > 9 || lo < 0;
  const list = h('div', { class: `mc-bars ${horizontal ? 'is-h' : 'is-v'}`, role: 'list', 'aria-label': label, style: `--n:${rows.length};--z:${(0 - lo) / span}` });
  rows.forEach((r, i) => {
    const a = (Math.min(0, r.value) - lo) / span;
    const w = (Math.max(0, r.value) - lo) / span - a;
    const text = fmtVal(r.value, unit, lang);
    const val = h('span', { class: 'mc-val' }, text);
    const lab = h('span', { class: 'mc-lab', title: r.label }, r.label);
    const fill = h('span', { class: 'mc-fill' });
    const track = h('span', { class: 'mc-track' }, fill);
    const item = h('div', { class: 'mc-item', role: 'listitem', tabindex: '0', 'aria-label': `${r.label}: ${text}`, style: `--i:${i};--a:${a};--w:${Math.max(w, 0.004)}` });
    if (horizontal) item.append(lab, val, track);
    else { track.append(val); item.append(track, lab); }
    list.append(item);
  });
  plot.append(list);
}

const niceStep = (range, n) => {
  const raw = range / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
};

function drawLine(plot, { rows, unit, lang, label, width }) {
  const n = rows.length;
  const vals = rows.map((r) => r.value);
  let lo = Math.min(0, ...vals);
  let hi = Math.max(0, ...vals);
  if (hi === lo) hi = lo + 1;
  const step = niceStep(hi - lo, 3);
  lo = Math.floor(lo / step) * step;
  hi = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let v = lo; v <= hi + step / 2; v += step) ticks.push(Number(v.toPrecision(12)));
  const tickText = ticks.map((v) => formatNumber(v, lang) + (unit || ''));
  const H = 230;
  const padL = 10 + Math.max(...tickText.map((s) => s.length)) * 6.6;
  const padR = 18;
  const padT = 22;
  const padB = 32;
  const W = Math.max(width, 240);
  const x = (i) => padL + (n === 1 ? 0.5 : i / (n - 1)) * (W - padL - padR);
  const y = (v) => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);
  const svg = h('svg:svg', { class: 'mc-svg', viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'group', 'aria-label': label });
  ticks.forEach((v, i) => {
    svg.append(h('svg:line', { class: v === 0 ? 'mc-zero' : 'mc-grid', x1: padL, x2: W - padR, y1: y(v), y2: y(v) }));
    svg.append(h('svg:text', { class: 'mc-tick', x: padL - 8, y: y(v) + 4, 'text-anchor': 'end' }, tickText[i]));
  });
  const maxLab = Math.max(...rows.map((r) => [...r.label].length));
  const each = Math.max(1, Math.ceil(((maxLab * 6.4 + 12) * n) / (W - padL - padR)));
  rows.forEach((r, i) => {
    if (i % each === 0 || i === n - 1 && (n - 1) % each === 0) {
      const lab = [...r.label].length > 10 ? [...r.label].slice(0, 9).join('') + '…' : r.label;
      svg.append(h('svg:text', { class: 'mc-xlab', x: x(i), y: H - 10, 'text-anchor': n > 1 && i === 0 ? 'start' : n > 1 && i === n - 1 ? 'end' : 'middle' }, lab));
    }
  });
  const pts = rows.map((r, i) => [x(i), y(r.value)]);
  svg.append(h('svg:path', { class: 'mc-path', d: pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(''), pathLength: 1 }));
  const maxI = vals.indexOf(Math.max(...vals));
  const direct = new Set([maxI, n - 1]);
  const dots = pts.map((p, i) => {
    const g = h('svg:g', { class: 'mc-pt', style: `--i:${i}` }, h('svg:circle', { class: 'mc-dot', cx: p[0], cy: p[1], r: 4 }));
    svg.append(g);
    return g;
  });
  direct.forEach((i) => {
    const anchor = pts[i][0] > W - padR - 30 ? 'end' : pts[i][0] < padL + 30 ? 'start' : 'middle';
    svg.append(h('svg:text', { class: 'mc-direct', x: pts[i][0], y: pts[i][1] - 11, 'text-anchor': anchor }, fmtVal(rows[i].value, unit, lang)));
  });
  const cross = h('svg:line', { class: 'mc-cross', y1: padT, y2: H - padB, x1: 0, x2: 0 });
  svg.append(cross);
  const tip = h('div', { class: 'mc-tip', role: 'status' });
  tip.hidden = true;
  let active = -1;
  const show = (i) => {
    if (i === active) return;
    active = i;
    dots.forEach((d, k) => d.classList.toggle('is-on', k === i));
    cross.setAttribute('x1', pts[i][0]);
    cross.setAttribute('x2', pts[i][0]);
    cross.style.opacity = 1;
    tip.replaceChildren(h('span', { class: 'mc-tip-l' }, rows[i].label), h('b', {}, fmtVal(rows[i].value, unit, lang)));
    tip.hidden = false;
    const w = tip.offsetWidth || 80;
    tip.style.left = `${Math.min(Math.max(pts[i][0] - w / 2, 0), W - w)}px`;
    tip.style.top = `${Math.max(pts[i][1] - 54, 0)}px`;
  };
  const hide = () => {
    active = -1;
    tip.hidden = true;
    cross.style.opacity = 0;
    dots.forEach((d) => d.classList.remove('is-on'));
  };
  pts.forEach((p, i) => {
    const hit = h('svg:circle', { class: 'mc-hit', cx: p[0], cy: p[1], r: 16, tabindex: '0', role: 'img', 'aria-label': `${rows[i].label}: ${fmtVal(rows[i].value, unit, lang)}` });
    hit.addEventListener('focus', () => show(i));
    hit.addEventListener('blur', hide);
    svg.append(hit);
  });
  svg.addEventListener('pointermove', (e) => {
    const box = svg.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    let best = 0;
    pts.forEach((p, i) => { if (Math.abs(p[0] - px) < Math.abs(pts[best][0] - px)) best = i; });
    show(best);
  });
  svg.addEventListener('pointerleave', hide);
  plot.append(svg, tip);
}

function drawDonut(plot, { rows, unit, lang, label }) {
  const total = rows.reduce((a, r) => a + r.value, 0);
  const R = 74;
  const C = 2 * Math.PI * R;
  const gap = 2.5;
  const id = `mcm${++uid}`;
  const svg = h('svg:svg', { class: 'mc-svg mc-ring', viewBox: '0 0 200 200', role: 'group', 'aria-label': label });
  const mask = h('svg:mask', { id }, h('svg:circle', { class: 'mc-reveal', cx: 100, cy: 100, r: R, pathLength: 1 }));
  const g = h('svg:g', { mask: `url(#${id})`, transform: 'rotate(-90 100 100)' });
  const centerV = h('svg:text', { class: 'mc-center-v', x: 100, y: 104, 'text-anchor': 'middle' });
  const centerL = h('svg:text', { class: 'mc-center-l', x: 100, y: 124, 'text-anchor': 'middle' });
  const legend = h('ul', { class: 'mc-legend' });
  const arcs = [];
  const lis = [];
  let cum = 0;
  const setCenter = (i) => {
    if (i < 0) {
      centerV.textContent = fmtVal(total, unit, lang);
      centerL.textContent = S[lang].total;
    } else {
      centerV.textContent = `${pct((rows[i].value / total) * 100, lang)}%`;
      centerL.textContent = [...rows[i].label].length > 16 ? [...rows[i].label].slice(0, 15).join('') + '…' : rows[i].label;
    }
    arcs.forEach((a, k) => a.classList.toggle('is-on', k === i));
    lis.forEach((a, k) => a.classList.toggle('is-on', k === i));
  };
  rows.forEach((r, i) => {
    const frac = r.value / total;
    const len = Math.max(frac * C - gap, 0.5);
    const text = fmtVal(r.value, unit, lang);
    const arc = h('svg:circle', { class: `mc-arc mc-s${i + 1}`, cx: 100, cy: 100, r: R, 'stroke-dasharray': `${len.toFixed(2)} ${(C - len).toFixed(2)}`, 'stroke-dashoffset': (-cum * C).toFixed(2), tabindex: '0', role: 'img', 'aria-label': `${r.label}: ${text}, ${pct(frac * 100, lang)}%` });
    cum += frac;
    arcs.push(arc);
    g.append(arc);
    const li = h('li', { class: 'mc-li', tabindex: '-1' }, h('span', { class: `mc-sw mc-f${i + 1}` }), h('span', { class: 'mc-lab', title: r.label }, r.label), h('span', { class: 'mc-val' }, text), h('span', { class: 'mc-pct' }, `${pct(frac * 100, lang)}%`));
    lis.push(li);
    legend.append(li);
    for (const el of [arc, li]) {
      el.addEventListener('pointerenter', () => setCenter(i));
      el.addEventListener('pointerleave', () => setCenter(-1));
    }
    arc.addEventListener('focus', () => setCenter(i));
    arc.addEventListener('blur', () => setCenter(-1));
  });
  svg.append(h('svg:defs', {}, mask), g, centerV, centerL);
  setCenter(-1);
  plot.append(svg, legend);
}

function drawTable(plot, { rows, unit, lang, label }, sort, redraw) {
  const t = S[lang];
  const max = Math.max(...rows.map((r) => Math.abs(r.value))) || 1;
  const idx = rows.map((r, i) => ({ ...r, i }));
  if (sort.by === 'label') idx.sort((a, b) => a.label.localeCompare(b.label, lang) * sort.dir);
  else if (sort.by === 'value') idx.sort((a, b) => (a.value - b.value) * sort.dir);
  const th = (by, text, cls) => {
    const b = key(text, { class: 'mc-sort' }, () => {
      sort.dir = sort.by === by ? -sort.dir : by === 'value' ? -1 : 1;
      sort.by = by;
      redraw();
    });
    return h('th', { scope: 'col', class: cls, 'aria-sort': sort.by === by ? (sort.dir > 0 ? 'ascending' : 'descending') : 'none' }, b);
  };
  const table = h('table', { class: 'mc-table' },
    h('caption', { class: 'sr-only' }, label),
    h('thead', {}, h('tr', {}, th('label', t.label, 'mc-th-l'), th('value', t.value, 'mc-th-v'))),
    h('tbody', {}, idx.map((r) => h('tr', {}, h('th', { scope: 'row' }, r.label), h('td', {}, h('span', { class: 'mc-mini', style: `--w:${Math.abs(r.value) / max}` }), h('span', { class: 'mc-num' }, fmtVal(r.value, unit, lang)))))));
  plot.append(table);
}

// ===== convert ==============================================================================

function renderConvert(root, made, { lang, onChange }) {
  const t = S[lang];
  const m = { ...made };
  const cleanups = [];
  const fig = h('span', { class: 'mv-fig' });
  const sym = h('span', { class: 'mv-sym' });
  const name = h('p', { class: 'mv-name' });
  const result = h('div', { class: 'mv-result', 'aria-live': 'polite', 'aria-atomic': 'true' }, h('p', { class: 'mv-line' }, fig, sym), name);
  const input = h('input', { class: 'mv-in', type: 'text', inputmode: 'decimal', autocomplete: 'off', spellcheck: 'false', 'aria-label': t.amount, value: formatNumber(m.value, lang).replace(/[  ]/g, '') });
  const srcName = h('span', { class: 'mv-src-name' });
  const swap = key(
    h('svg:svg', { viewBox: '0 0 20 20', width: 20, height: 20, 'aria-hidden': 'true' }, h('svg:path', { d: 'M3 7h13m0 0-3.5-3.5M16 7l-3.5 3.5M17 13H4m0 0 3.5-3.5M4 13l3.5 3.5', fill: 'none', stroke: 'currentColor', 'stroke-width': 2, 'stroke-linecap': 'square' })),
    { class: 'key mv-swap', 'aria-label': t.swap, title: t.swap },
    () => { const f = m.from; m.from = m.to; m.to = f; recalc(true); },
  );
  const source = h('div', { class: 'mv-source' }, input, srcName, swap);
  const alts = h('div', { class: 'mv-alts', role: 'group', 'aria-label': t.others });
  root.append(result, source, alts);

  let shown = null;
  let raf = 0;
  const fractionDigits = (s, n) => { const i = s.search(/[.,]\d+$/); return i < 0 ? 0 : s.length - i - 1; };
  function setFigure(target) {
    cancelAnimationFrame(raf);
    const finalText = formatNumber(target, lang);
    if (shown === null || reduced() || !Number.isFinite(shown) || Math.abs(shown - target) < 1e-12) {
      fig.textContent = finalText;
      shown = target;
      return;
    }
    const digits = fractionDigits(finalText);
    const from = shown;
    const nf = new Intl.NumberFormat(lang === 'tr' ? 'tr-TR' : 'en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
    const t0 = performance.now();
    const tick = (now) => {
      const p = Math.min(1, (now - t0) / 360);
      const e = 1 - (1 - p) ** 3;
      if (p < 1) { fig.textContent = nf.format(from + (target - from) * e); raf = requestAnimationFrame(tick); }
      else fig.textContent = finalText;
    };
    raf = requestAnimationFrame(tick);
    shown = target;
  }
  function paintAlts() {
    alts.replaceChildren(...[...alternatives(m.from)].map((id) => {
      const v = convert(m.value, m.from, id);
      return key([h('span', { class: 'mv-alt-u' }, unitSymbol(id)), h('span', { class: 'mv-alt-v' }, formatNumber(v, lang))], { class: 'key mv-alt', 'aria-pressed': String(id === m.to), title: unitName(id, lang, 2) }, () => { m.to = id; recalc(false); });
    }));
  }
  function recalc(updateInput) {
    const r = convert(m.value, m.from, m.to);
    m.result = r;
    setFigure(r);
    sym.textContent = unitSymbol(m.to);
    name.textContent = unitName(m.to, lang, r);
    srcName.textContent = unitName(m.from, lang, m.value);
    if (updateInput) input.value = formatNumber(m.value, lang).replace(/[  ]/g, '');
    input.removeAttribute('aria-invalid');
    paintAlts();
    onChange({ ...m });
  }
  input.addEventListener('input', () => {
    const v = parseNumber(input.value.replace(/\s/g, ''), lang);
    if (!Number.isFinite(v)) { input.setAttribute('aria-invalid', 'true'); return; }
    m.value = v;
    recalc(false);
  });
  // first paint without reporting a change
  m.result = convert(m.value, m.from, m.to);
  fig.textContent = formatNumber(m.result, lang);
  shown = m.result;
  sym.textContent = unitSymbol(m.to);
  name.textContent = unitName(m.to, lang, m.result);
  srcName.textContent = unitName(m.from, lang, m.value);
  paintAlts();
  return () => { cancelAnimationFrame(raf); cleanups.forEach((f) => f()); };
}

// ===== timer ================================================================================

let audioCtx = null;
function audio() {
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    audioCtx ||= new AC();
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    return audioCtx;
  } catch {
    return null;
  }
}
function chime() {
  const ctx = audio();
  if (!ctx) return;
  const now = ctx.currentTime;
  [0, 0.28, 0.56].forEach((d, i) => {
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = 'sine';
    o.frequency.value = i === 2 ? 1174.7 : 880;
    g.gain.setValueAtTime(0.0001, now + d);
    g.gain.exponentialRampToValueAtTime(0.22, now + d + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, now + d + 0.2);
    o.connect(g).connect(ctx.destination);
    o.start(now + d);
    o.stop(now + d + 0.22);
  });
}

function renderTimer(root, made, { lang, onChange }) {
  const t = S[lang];
  let m = { kind: 'timer', seconds: made.seconds, label: made.label || '' };
  if (made.endsAt) m.endsAt = made.endsAt;
  else m.left = typeof made.left === 'number' ? made.left : made.seconds;
  const remaining = () => (m.endsAt ? Math.max(0, (m.endsAt - Date.now()) / 1000) : Math.max(0, m.left ?? m.seconds));
  let wasRunning = !!m.endsAt && remaining() > 0;
  if (m.endsAt && remaining() <= 0) { m = { kind: 'timer', seconds: m.seconds, label: m.label, left: 0 }; }

  const digits = h('p', { class: 'mt-digits', role: 'timer', 'aria-label': t.timer });
  const fill = h('span', { class: 'mt-fill' });
  const ticks = h('span', { class: 'mt-ticks', 'aria-hidden': 'true' });
  const cells = m.seconds <= 1200 ? Math.max(2, Math.min(20, Math.round(m.seconds / 60))) : 10;
  for (let i = 1; i < cells; i++) ticks.append(h('i', { style: `left:${(i / cells) * 100}%` }));
  const tape = h('div', { class: 'mt-tape' }, fill, ticks);
  const status = h('p', { class: 'mt-status', role: 'status' });
  const go = key(t.start, { class: 'key key-primary' });
  const rst = key(t.reset);
  const label = m.label ? h('p', { class: 'mt-label' }, m.label) : null;
  root.append(...[label, digits, tape, h('div', { class: 'mt-bar' }, go, rst, status)].filter(Boolean));

  let timerId = 0;
  let lastText = '';
  const paint = () => {
    const left = remaining();
    const text = fmtDuration(left);
    if (text !== lastText) { digits.textContent = text; lastText = text; }
    fill.style.transform = `scaleX(${Math.min(1, left / m.seconds)})`;
    const done = left <= 0;
    root.classList.toggle('is-done', done);
    root.classList.toggle('is-running', !!m.endsAt && !done);
    if (done && m.endsAt) {
      m = { kind: 'timer', seconds: m.seconds, label: m.label, left: 0 };
      stopLoop();
      if (wasRunning) { chime(); wasRunning = false; }
      onChange({ ...m });
      paintButtons();
    }
  };
  const clock = (ms) => new Intl.DateTimeFormat(lang === 'tr' ? 'tr-TR' : 'en-US', { hour: '2-digit', minute: '2-digit' }).format(ms);
  function paintButtons() {
    const done = remaining() <= 0;
    const running = !!m.endsAt;
    go.textContent = running ? t.pause : t.start;
    go.disabled = done;
    go.classList.toggle('key-primary', !running);
    status.textContent = done ? t.done : running ? `${t.ends} ${clock(m.endsAt)}` : '';
    status.classList.toggle('is-alert', done);
    rst.disabled = !running && Math.abs(remaining() - m.seconds) < 0.001;
  }
  function loop() { stopLoop(); timerId = setInterval(paint, 100); }
  function stopLoop() { if (timerId) clearInterval(timerId); timerId = 0; }
  go.addEventListener('click', () => {
    if (m.endsAt) {
      m = { kind: 'timer', seconds: m.seconds, label: m.label, left: Math.round(remaining() * 1000) / 1000 };
      stopLoop();
      wasRunning = false;
    } else {
      audio();
      m = { kind: 'timer', seconds: m.seconds, label: m.label, endsAt: Date.now() + (m.left ?? m.seconds) * 1000 };
      wasRunning = true;
      loop();
    }
    paint();
    paintButtons();
    onChange({ ...m });
  });
  rst.addEventListener('click', () => {
    stopLoop();
    wasRunning = false;
    m = { kind: 'timer', seconds: m.seconds, label: m.label, left: m.seconds };
    paint();
    paintButtons();
    onChange({ ...m });
  });
  paint();
  paintButtons();
  if (m.endsAt) loop();
  return () => stopLoop();
}

// ===== design ===============================================================================

// Four-colour palettes per tone: paper (ground), ink (type), a and b (spot colours). Ink on paper is at least 7:1.
export const PALETTES = {
  warm: [
    { paper: '#ff7a24', ink: '#120704', a: '#ffd23f', b: '#fff1e2' },
    { paper: '#ffd23a', ink: '#1a1208', a: '#e8321a', b: '#fff8d8' },
    { paper: '#3b0d0d', ink: '#ffe2cc', a: '#ff6a2b', b: '#ffc233' },
  ],
  cool: [
    { paper: '#0f3fd1', ink: '#f2f6ff', a: '#7fd8ff', b: '#ffffff' },
    { paper: '#dff1ff', ink: '#0a1f44', a: '#1e6bff', b: '#0097c0' },
    { paper: '#0a2540', ink: '#eaf4ff', a: '#ffc933', b: '#6cb8ff' },
  ],
  earth: [
    { paper: '#46541f', ink: '#f6efd2', a: '#e6b93f', b: '#232b0e' },
    { paper: '#cdb98f', ink: '#241a0e', a: '#2f5a3a', b: '#1d3557' },
    { paper: '#2b2118', ink: '#ecdcb9', a: '#d19b3a', b: '#8fa352' },
  ],
  night: [
    { paper: '#07101f', ink: '#f2f6ff', a: '#ffd23a', b: '#ff5a3c' },
    { paper: '#18090c', ink: '#ffe9ee', a: '#ff3d6e', b: '#ffd0a8' },
    { paper: '#10141c', ink: '#e9eef7', a: '#ff9f1c', b: '#2ec4b6' },
  ],
  vivid: [
    { paper: '#ff7fa6', ink: '#0b0b0b', a: '#ffe600', b: '#ffffff' },
    { paper: '#19c25c', ink: '#06130a', a: '#fff200', b: '#ff2e93' },
    { paper: '#1d3fe0', ink: '#ffffff', a: '#ffe600', b: '#ff5a1f' },
  ],
  soft: [
    { paper: '#dfe9e3', ink: '#14302a', a: '#e8745f', b: '#f3c55b' },
    { paper: '#f2d9d9', ink: '#3a1420', a: '#2f5d8a', b: '#e9a14a' },
    { paper: '#dbe5f2', ink: '#14233b', a: '#e96f4d', b: '#f0c24b' },
  ],
};
export const FORM_RATIO = { poster: 0.75, card: 1.6, banner: 2.5 };
export const DIRECTIONS = ['kinetic', 'field', 'letter', 'ticket', 'rings', 'riso'];

function paletteOf(made) {
  const list = PALETTES[made.tone] || PALETTES.vivid;
  const shift = Math.floor((made.variant || 0) / 6);
  return list[(hash(made.topic) + shift) % list.length];
}

// Functions below run inside the sheet, in the app and in the saved file alike: they are stringified into the export,
// so they use nothing from this module.
function fit(root) {
  root.querySelectorAll('.fit').forEach((e) => {
    const f = parseFloat(e.dataset.f || '0.94');
    e.style.fontSize = '100px';
    const w = e.getBoundingClientRect().width;
    e.style.fontSize = '';
    if (w > 0) e.style.setProperty('--k', ((f * 10000) / w).toFixed(3));
  });
}
function field(cv, o) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = cv.clientWidth;
  const H = cv.clientHeight;
  if (!W || !H) return;
  cv.width = Math.round(W * dpr);
  cv.height = Math.round(H * dpr);
  const g = cv.getContext('2d');
  g.scale(dpr, dpr);
  let s = o.seed >>> 0;
  const rnd = () => {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const m = Math.min(W, H);
  g.fillStyle = o.paper;
  g.fillRect(0, 0, W, H);
  g.fillStyle = o.a;
  g.beginPath();
  g.arc(W * (0.25 + rnd() * 0.5), H * (0.2 + rnd() * 0.35), m * (0.22 + rnd() * 0.12), 0, 6.2832);
  g.fill();
  const fs = [0, 1, 2].map(() => ({ k: ((0.3 + rnd() * 0.9) / m) * 3, ph: rnd() * 6.28, dx: rnd() * 2 - 1, dy: rnd() * 2 - 1 }));
  const ang = (x, y) => {
    let a = 0;
    for (const q of fs) a += Math.sin((x * q.dx + y * q.dy) * q.k * 6.28 + q.ph);
    return a * 1.15;
  };
  const cols = [o.ink, o.ink, o.b, o.a, o.ink];
  g.lineCap = 'round';
  const n = Math.round((W * H) / 230);
  for (let i = 0; i < n; i++) {
    let x = rnd() * W;
    let y = rnd() * H;
    g.strokeStyle = cols[i % cols.length];
    g.globalAlpha = 0.5 + rnd() * 0.45;
    g.lineWidth = 0.6 + rnd() * 1.7;
    g.beginPath();
    g.moveTo(x, y);
    for (let j = 0; j < 70; j++) {
      const a = ang(x, y);
      x += Math.cos(a) * 3.2;
      y += Math.sin(a) * 3.2;
      if (x < 0 || y < 0 || x > W || y > H) break;
      g.lineTo(x, y);
    }
    g.stroke();
  }
  g.globalAlpha = 1;
}
function boot(sh, o) {
  const cv = sh.querySelector('canvas');
  let dead = false;
  const run = () => {
    if (dead) return;
    fit(sh);
    if (cv) field(cv, o);
  };
  run();
  const fonts = document.fonts
    ? Promise.all(['900 100px Archivo', '300 100px Archivo', '600 100px Newsreader'].map((f) => document.fonts.load(f))).catch(() => {})
    : Promise.resolve();
  fonts.then(run);
  let ro;
  let io;
  if (window.ResizeObserver) {
    let w = sh.clientWidth;
    ro = new ResizeObserver(() => {
      if (sh.clientWidth !== w) {
        w = sh.clientWidth;
        if (cv) field(cv, o);
      }
    });
    ro.observe(sh);
  }
  if (window.IntersectionObserver) {
    io = new IntersectionObserver((es) => sh.classList.toggle('off', !es[es.length - 1].isIntersecting));
    io.observe(sh);
  }
  return () => {
    dead = true;
    if (ro) ro.disconnect();
    if (io) io.disconnect();
  };
}

const lum = (hex) => {
  const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
};
export const contrast = (a, b) => {
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
};

// Break a topic into up to n lines of similar length without cutting words.
function splitLines(text, n) {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length <= 1 || n <= 1) return [words.join(' ')];
  n = Math.min(n, words.length);
  const total = words.join(' ').length;
  const goal = total / n;
  const lines = [];
  let cur = '';
  for (let i = 0; i < words.length; i++) {
    const next = cur ? `${cur} ${words[i]}` : words[i];
    const left = words.length - i - 1;
    if (cur && next.length > goal * 1.15 && lines.length < n - 1 && left >= 0) {
      lines.push(cur);
      cur = words[i];
    } else cur = next;
  }
  if (cur) lines.push(cur);
  return lines;
}

const BASE_CSS = `
:host{display:block}
*{box-sizing:border-box;margin:0;padding:0}
.sheet{position:relative;overflow:hidden;width:100%;aspect-ratio:var(--ar);container-type:size;background:var(--paper);color:var(--ink);font-family:Archivo,'Nimbus Sans',Arial,sans-serif;line-height:1;isolation:isolate;-webkit-font-smoothing:antialiased}
.sheet>*{position:absolute}
.line{font-family:Archivo,'Nimbus Sans',Arial,sans-serif;font-weight:600;overflow-wrap:anywhere;line-height:1.18}
.fit{display:inline-block;white-space:nowrap;--k:12;font-size:calc(var(--k) * 1cqw)}
@keyframes rise{from{transform:translateY(14%);opacity:0}}
@keyframes fromL{from{transform:translateX(-105%)}}
@keyframes fromR{from{transform:translateX(105%)}}
@keyframes fade{from{opacity:0}}
@keyframes drop{from{transform:translateY(-12%) rotate(-3deg);opacity:0}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes reg{from{opacity:0;transform:translate(var(--dx),var(--dy))}}
.still *:not(.amb){animation:none!important}
.off .amb{animation-play-state:paused!important}
@media (prefers-reduced-motion:reduce){.sheet *{animation:none!important}}
`;

const ls = (c, p, w) => (c.form === 'banner' ? '3.4cqw' : `${c.form === 'poster' ? p : w}cqmin`);

// Each direction returns { html, css }. c: topic (N), upper-cased topic (T), lines, form, line, lang, seed, date.
const DIRECTION = {
  // 1 kinetic type: the topic repeats row after row, every row fitted to the full width of the sheet
  kinetic(c) {
    const R = { poster: 5, card: 3, banner: 2 }[c.form];
    const base = splitLines(c.T, c.form === 'poster' ? 3 : 2);
    const rows = Array.from({ length: R }, (_, i) => base[i % base.length]);
    const styles = ['r0', 'r1', 'r2', 'r3'];
    const html = `<div class="k">${rows.map((r, i) => `<div class="r ${styles[i % 4]}"><span class="fit" data-f="${i % 2 ? '0.9' : '0.94'}" style="--i:${i};animation:${i % 2 ? 'fromR' : 'fromL'} .9s cubic-bezier(.2,.8,.2,1) ${i * 90}ms both">${esc(r)}</span></div>`).join('')}</div><p class="line" style="--i:9">${esc(c.line || '')}</p>`;
    const css = `.k{inset:0;display:flex;flex-direction:column}
.r{flex:1 1 0;min-height:0;display:flex;align-items:center;justify-content:center;overflow:hidden}
.r .fit{font-size:min(calc(var(--k) * 1cqw),calc(${(112 / R).toFixed(2)}cqh));line-height:.8;font-weight:900;font-variation-settings:'wdth' 125;letter-spacing:-.02em}
.r0{background:var(--paper);color:var(--ink)}.r1{background:var(--a);color:var(--ink)}.r2{background:var(--ink);color:var(--paper)}
.r3{background:var(--paper)}.r3 .fit{color:transparent;-webkit-text-stroke:.45cqmin var(--ink);font-weight:800}
.r1 .fit{font-weight:300;font-variation-settings:'wdth' 100}
.line{right:3cqmin;bottom:2.4cqmin;max-width:56cqw;text-align:right;font-size:${ls(c, 3.2, 3.2)};color:var(--ink);background:var(--paper);padding:.8cqmin 1.2cqmin;animation:fade .6s .9s both}`;
    return { html, css };
  },
  // 2 flow field: a generative canvas seeded from the topic, the title on knock-out plates
  field(c) {
    const chars = [...c.N].length;
    const fs = Math.min(17, Math.max(4.6, 96 / Math.sqrt(chars + 5)));
    const html = `<canvas class="cv" aria-hidden="true"></canvas><h1 class="ti"><span style="animation:rise .8s cubic-bezier(.2,.8,.2,1) .15s both">${esc(c.N)}</span></h1><p class="line">${esc(c.line || '')}</p>`;
    const css = `.cv{inset:0;width:100%;height:100%;animation:fade 1s both}
.ti{left:4cqmin;bottom:5cqmin;max-width:86cqw;font-weight:800;font-size:${fs.toFixed(2)}cqmin;line-height:1.08;letter-spacing:-.025em;font-variation-settings:'wdth' 112;${c.form === 'banner' ? 'bottom:4cqmin;max-width:70cqw;' : ''}}
.ti span{display:inline;background:var(--paper);color:var(--ink);padding:.04em .22em;box-decoration-break:clone;-webkit-box-decoration-break:clone}
.line{left:4cqmin;top:4cqmin;max-width:${c.form === 'poster' ? 62 : 44}cqw;font-size:${ls(c, 3.4, 3.4)};background:var(--paper);color:var(--ink);padding:.7cqmin 1.1cqmin;animation:fade .6s .8s both}
.line:empty{display:none}`;
    return { html, css };
  },
  // 3 cropped letterforms: one enormous letter bleeding off the sheet, the topic set small
  letter(c) {
    const chars = [...c.T].filter((ch) => /\p{L}|\p{N}/u.test(ch));
    const first = chars[0] || '·';
    const second = chars[1] || '';
    const wide = c.form !== 'poster';
    const html = `<span class="gh" aria-hidden="true" style="animation:rise 1s cubic-bezier(.2,.8,.2,1) both">${esc(second)}</span><span class="big" aria-hidden="true" style="animation:rise 1s cubic-bezier(.2,.8,.2,1) .12s both">${esc(first)}</span><h1 class="ti" style="animation:fade .8s .5s both">${esc(c.T)}</h1><p class="line">${esc(c.line || '')}</p>`;
    const css = `.big{left:${wide ? '-2' : '-5'}cqmin;bottom:${wide ? '-34' : '-30'}cqmin;font-size:${wide ? 185 : 170}cqmin;line-height:.8;font-weight:900;color:var(--a);font-variation-settings:'wdth' 100}
.gh{right:${wide ? '8' : '-6'}cqmin;top:${wide ? '-30' : '-20'}cqmin;font-size:${wide ? 150 : 110}cqmin;line-height:.8;font-weight:900;color:transparent;-webkit-text-stroke:.5cqmin var(--ink);font-variation-settings:'wdth' 125}
.ti{right:4.5cqmin;${wide ? 'bottom:4.5cqmin;max-width:46cqw;text-align:right' : 'top:4.5cqmin;max-width:46cqw;text-align:right'};font-size:${Math.min(wide ? 5.6 : 5.2, 40 / Math.sqrt([...c.T].length + 2)).toFixed(2)}cqmin;font-weight:800;line-height:1.05;letter-spacing:.01em;font-variation-settings:'wdth' 112;background:var(--paper);padding:.5cqmin 0 .5cqmin 1cqmin}
.line{left:4.5cqmin;${wide ? 'top:4.5cqmin;max-width:36cqw' : 'top:4.5cqmin;max-width:42cqw'};font-size:${ls(c, 3.1, 3.8)};background:var(--paper);padding:.6cqmin 1cqmin .6cqmin 0;animation:fade .6s .9s both}
.line:empty{display:none}`;
    return { html, css };
  },
  // 4 ticket: a perforated stub with a barcode drawn from the topic
  ticket(c) {
    const wide = c.form !== 'poster';
    const bars = Array.from({ length: 30 }, (_, i) => 1 + ((c.seed >>> (i % 24)) & 3) + ((i * 7 + c.seed) % 3 === 0 ? 2 : 0));
    const no = String(1000 + (c.seed % 9000));
    const chars = [...c.N].length;
    const fs = Math.min(wide ? 15 : 17, (wide ? 85 : 130) / Math.sqrt(chars + 4));
    const html = `<div class="tk" style="animation:drop .9s cubic-bezier(.2,.8,.2,1) both">
<div class="main"><div class="top"><span>${esc(c.admit)}</span><span>N&#186; ${no}</span></div><h1 class="ti">${esc(c.N)}</h1><p class="line">${esc(c.line || '')}</p><p class="dt">${esc(c.date)}</p></div>
<div class="stub"><div class="bc" aria-hidden="true">${bars.map((w) => `<i style="flex:${w}"></i>`).join('')}</div><span class="no">${no}</span></div>
<b class="n n1"></b><b class="n n2"></b></div>`;
    const css = `.sheet{background:var(--a)}
.tk{inset:${wide ? '5cqh 4cqw' : '4cqw'};display:grid;${wide ? 'grid-template-columns:1fr 24%' : 'grid-template-rows:1fr 20%'};background:var(--paper);color:var(--ink);border-radius:2cqmin}
.main{padding:${wide ? '5cqh 4cqw' : '6cqw'};display:flex;flex-direction:column;justify-content:space-between;gap:2cqmin;min-width:0;min-height:0}
.top{display:flex;justify-content:space-between;font-weight:700;font-size:${wide ? 4.4 : 3.2}cqmin;letter-spacing:.14em;text-transform:uppercase}
.ti{font-family:Newsreader,'C059',Georgia,serif;font-weight:600;font-size:${fs.toFixed(2)}cqmin;line-height:.98;letter-spacing:-.02em;overflow-wrap:anywhere}
.line{position:static;font-size:${ls(c, 3.2, 4.2)};color:var(--ink);max-width:100%;animation:fade .6s .8s both}
.line:empty{display:none}
.dt{font-weight:600;font-size:${wide ? 4 : 3}cqmin;color:var(--ink);opacity:.8}
.stub{position:relative;display:flex;${wide ? 'flex-direction:column;border-left:.5cqmin dashed var(--ink);padding:5cqh 3cqw' : 'border-top:.5cqmin dashed var(--ink);padding:3cqw 6cqw;align-items:stretch'};gap:2cqmin;min-width:0;min-height:0}
.bc{flex:1;display:flex;${wide ? 'flex-direction:column' : ''};gap:${wide ? '.5cqh' : '.5cqw'}}
.bc i{display:block;background:var(--ink);${wide ? 'min-height:1px' : 'min-width:1px'}}
.bc i:nth-child(even){background:transparent}
.no{font-weight:800;font-size:${wide ? 3.6 : 2.8}cqmin;letter-spacing:.12em;${wide ? 'text-align:center' : 'writing-mode:vertical-rl;align-self:center'}}
.n{position:absolute;width:5cqmin;height:5cqmin;border-radius:50%;background:var(--a)}
.n1{${wide ? 'left:calc(76% - 2.5cqmin);top:-2.5cqmin' : 'left:-2.5cqmin;top:calc(80% - 2.5cqmin)'}}
.n2{${wide ? 'left:calc(76% - 2.5cqmin);bottom:-2.5cqmin' : 'right:-2.5cqmin;top:calc(80% - 2.5cqmin)'}}`;
    return { html, css };
  },
  // 5 concentric typographic rings, turning slowly
  rings(c) {
    const vb = { poster: [100, 133.33], card: [160, 100], banner: [250, 100] }[c.form];
    const cx = c.form === 'poster' ? 50 : 50;
    const cy = 50;
    const R = 47;
    const text = c.T;
    const ring = (r, fs, wt, color, speed, dir, n) => {
      const circ = 2 * Math.PI * r;
      const per = Math.max(1, Math.round(circ / ([...text].length * fs * 0.78 + fs * 1.6)));
      const phrase = Array.from({ length: per }, () => text).join('  ·  ') + '  ·  ';
      return `<path id="p${n}" d="M${cx - r},${cy} a${r},${r} 0 1,1 ${2 * r},0 a${r},${r} 0 1,1 ${-2 * r},0" fill="none"/><g class="amb" style="transform-origin:${cx}px ${cy}px;animation:spin ${speed}s linear infinite ${dir}"><text font-size="${fs}" font-weight="${wt}" fill="${color}" textLength="${circ.toFixed(1)}" lengthAdjust="spacing"><textPath href="#p${n}" textLength="${circ.toFixed(1)}" lengthAdjust="spacing">${esc(phrase)}</textPath></text></g>`;
    };
    const first = [...c.T.replace(/[^\p{L}\p{N}]/gu, '')][0] || '·';
    const svg = `<svg viewBox="0 0 ${vb[0]} ${vb[1]}" width="100%" height="100%" preserveAspectRatio="xMinYMin meet" aria-hidden="true">
<g style="animation:fade 1s both"><circle cx="${cx}" cy="${cy}" r="${R + 2.6}" fill="var(--ink)"/>
${ring(R - 3, 7.2, 900, 'var(--paper)', 140, '', 1)}
<circle cx="${cx}" cy="${cy}" r="${R * 0.8 + 2}" fill="var(--a)"/>
${ring(R * 0.8 - 3, 6.2, 800, 'var(--ink)', 110, 'reverse', 2)}
<circle cx="${cx}" cy="${cy}" r="${R * 0.6 + 2}" fill="var(--paper)"/>
${ring(R * 0.6 - 2.6, 5.2, 300, 'var(--ink)', 90, '', 3)}
<circle cx="${cx}" cy="${cy}" r="${R * 0.4 + 1.8}" fill="var(--b)"/>
<text x="${cx}" y="${cy + 10.5}" text-anchor="middle" font-size="30" font-weight="900" fill="var(--ink)" style="font-variation-settings:'wdth' 100;animation:rise .9s .3s both">${esc(first)}</text></g></svg>`;
    const html = `${svg}<h1 class="ti" style="animation:rise .8s cubic-bezier(.2,.8,.2,1) .35s both">${esc(c.T)}</h1><p class="line">${esc(c.line || '')}</p>`;
    const chars = [...c.T].length;
    const wide = c.form !== 'poster';
    const css = `svg{position:absolute;inset:0;width:100%;height:100%}
.ti{${wide ? 'left:calc(' + ((cx + R + 5) / vb[0] * 100).toFixed(2) + '% );top:4cqh;max-width:' + (100 - (cx + R + 5) / vb[0] * 100 - 4).toFixed(1) + '%' : 'left:5cqw;right:5cqw;bottom:' + (c.line ? 12 : 6) + 'cqw'};font-weight:900;font-size:${Math.min(wide ? 12 : 8.5, (wide ? 80 : 74) / Math.sqrt(chars + 3)).toFixed(2)}cqmin;line-height:.98;letter-spacing:-.02em;font-variation-settings:'wdth' 118}
.line{${wide ? 'left:calc(' + ((cx + R + 5) / vb[0] * 100).toFixed(2) + '%);bottom:5cqh;max-width:' + (100 - (cx + R + 5) / vb[0] * 100 - 4).toFixed(1) + '%' : 'left:5cqw;right:5cqw;bottom:4.5cqw'};font-size:${ls(c, 3.1, 4.4)};animation:fade .6s .8s both}
.line:empty{display:none}`;
    return { html, css };
  },
  // 6 risograph overprint: two spot colours, a halftone disc, grain, slightly out of register
  riso(c) {
    const n = c.form === 'poster' ? 3 : c.form === 'card' ? 2 : 1;
    const lines = splitLines(c.T, n);
    const light = lum(c.pal.paper) > 0.3;
    const blend = light ? 'multiply' : 'screen';
    const layer = (cls, dx, dy, style) =>
      `<div class="ly ${cls}" style="--dx:${dx};--dy:${dy};animation:reg 1s cubic-bezier(.2,.8,.2,1) both;${style || ''}">${lines.map((l) => `<span class="fit" data-f="0.88">${esc(l)}</span>`).join('')}</div>`;
    const html = `<div class="dsc" style="animation:fade .9s both"></div>${layer('lb', '5cqmin', '-3cqmin', 'animation-delay:.12s')}${layer('la', '-5cqmin', '3cqmin')}<div class="gr"></div><p class="line">${esc(c.line || '')}</p>`;
    const grain = `url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 .9 0'/%3E%3C/filter%3E%3Crect width='160' height='160' filter='url(%23n)'/%3E%3C/svg%3E")`;
    const css = `.dsc{${c.form === 'poster' ? 'right:-12cqmin;top:-8cqmin;width:78cqmin;height:78cqmin' : 'right:-4cqmin;top:-14cqmin;width:92cqmin;height:92cqmin'};border-radius:50%;background:radial-gradient(circle,var(--a) 34%,transparent 36%) 0 0/2.6cqmin 2.6cqmin;mix-blend-mode:${blend}}
.ly{left:5cqmin;right:5cqmin;bottom:${c.form === 'poster' ? 6 : 4}cqmin;display:flex;flex-direction:column;align-items:flex-start;gap:.6cqmin;mix-blend-mode:${blend}}
.ly .fit{width:max-content;font-size:min(calc(var(--k) * .9cqw),${c.form === 'banner' ? 44 : c.form === 'card' ? 36 : 29}cqh);line-height:.84;font-weight:900;font-variation-settings:'wdth' 125;letter-spacing:-.03em}
.la{color:var(--ink)}.lb{color:var(--a)}
.gr{inset:0;background:${grain};opacity:${light ? 0.2 : 0.14};mix-blend-mode:${light ? 'multiply' : 'screen'};pointer-events:none}
.line{left:5cqmin;top:5cqmin;max-width:${c.form === 'poster' ? 50 : 40}cqw;font-size:${ls(c, 3.2, 3.6)};color:var(--ink);animation:fade .6s .9s both}
.line:empty{display:none}`;
    return { html, css };
  },
};

function sheetParts(made, lang) {
  const pal = paletteOf(made);
  const dir = DIRECTIONS[((made.variant || 0) % 6 + 6) % 6];
  const t = S[L(lang)];
  const c = {
    N: made.topic,
    T: upper(made.topic, lang),
    form: FORM_RATIO[made.form] ? made.form : 'poster',
    line: made.line ? String(made.line).slice(0, 220) : '',
    lang: L(lang),
    seed: (hash(made.topic) ^ (Math.floor((made.variant || 0) / 6) * 2654435761)) >>> 0,
    admit: t.admit,
    date: new Intl.DateTimeFormat(lang === 'tr' ? 'tr-TR' : 'en-GB', { day: 'numeric', month: 'long', year: 'numeric' }).format(new Date()),
    pal,
  };
  const part = DIRECTION[dir](c);
  return { dir, pal, ratio: FORM_RATIO[c.form], seed: c.seed >>> 0, ...part };
}

function sheetStyle(p) {
  return `--ar:${p.ratio};--paper:${p.pal.paper};--ink:${p.pal.ink};--a:${p.pal.a};--b:${p.pal.b}`;
}

function renderDesign(root, made, { lang, onChange, requestLine }) {
  const t = S[lang];
  let m = { ...made };
  m.tone = TONES.includes(m.tone) ? m.tone : 'vivid';
  m.form = FORMS.includes(m.form) ? m.form : 'poster';
  m.variant = Number.isFinite(m.variant) ? Math.trunc(m.variant) : 0;
  const host = h('div', { class: 'md-sheet', role: 'img', 'aria-label': `${t.design}: ${m.topic}` });
  const shadow = host.attachShadow({ mode: 'open' });
  let dispose = () => {};
  const paint = (animate) => {
    dispose();
    const p = sheetParts(m, lang);
    const key2 = `design:${m.topic}|${m.tone}|${m.form}|${m.variant}`;
    const still = !animate && !firstTime(key2) || (reduced());
    if (animate) SEEN.add(key2);
    host.dataset.form = m.form;
    shadow.innerHTML = `<style>${BASE_CSS}${p.css}</style><div class="sheet${still ? ' still' : ''}" lang="${lang}" style="${sheetStyle(p)}">${p.html}</div>`;
    dispose = boot(shadow.querySelector('.sheet'), { seed: p.seed, ...p.pal });
  };
  paint(false);

  const change = (patch) => { m = { ...m, ...patch }; paint(true); syncKeys(); onChange({ ...m }); };
  const toneKeys = TONES.map((tone) => {
    const pal = PALETTES[tone][0];
    const sw = h('span', { class: 'md-sw', 'aria-hidden': 'true', style: `--p:${pal.paper};--q:${pal.a};--r:${pal.ink}` });
    return key([sw, h('span', {}, t.tones[tone])], { class: 'key md-tone', 'aria-pressed': String(tone === m.tone), 'data-tone': tone }, () => change({ tone }));
  });
  const formKeys = FORMS.map((form) => key(t.forms[form], { 'aria-pressed': String(form === m.form), 'data-form': form }, () => change({ form })));
  const shuffle = key(t.shuffle, { class: 'key key-primary md-shuffle' }, () => change({ variant: m.variant + 1 }));
  const saveLabel = h('span', {}, t.save);
  const save = key(saveLabel, { class: 'key md-save' }, async () => {
    try {
      const html = await designDocument(m, lang, await fontCss(sheetParts(m, lang).dir === 'ticket'));
      const url = URL.createObjectURL(new Blob([html], { type: 'text/html' }));
      const a = h('a', { href: url, download: `${slug(m.topic)}.html` });
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
    } catch {
      saveLabel.textContent = t.saveFail;
      setTimeout(() => { saveLabel.textContent = t.save; }, 2200);
    }
  });
  function syncKeys() {
    toneKeys.forEach((k) => k.setAttribute('aria-pressed', String(k.dataset.tone === m.tone)));
    formKeys.forEach((k) => k.setAttribute('aria-pressed', String(k.dataset.form === m.form)));
  }
  const bar = h('div', { class: 'md-bar' },
    h('div', { class: 'md-group', role: 'group', 'aria-label': t.tone }, toneKeys),
    h('div', { class: 'md-group', role: 'group', 'aria-label': t.form }, formKeys),
    h('div', { class: 'md-group md-act' }, shuffle, save));
  root.append(h('div', { class: 'md-stage' }, host), bar);
  if (!m.line && typeof requestLine === 'function' && !ASKED.has(m.topic)) {
    ASKED.add(m.topic);
    requestLine(m.topic);
  }
  return () => dispose();
}
const ASKED = new Set();
const slug = (s) => fold(s).replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40) || 'franok-design';

const FONT_RANGES = {
  latin: 'U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215',
  ext: 'U+0100-0130,U+0132-0151,U+0154-02AF,U+1E00-1EFF,U+20A0-20AB,U+20AD-20C0',
};
let fontCache = null;
async function b64(file) {
  const buf = new Uint8Array(await (await fetch(new URL(`./fonts/${file}`, import.meta.url))).arrayBuffer());
  let bin = '';
  for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
  return btoa(bin);
}
// The exported file carries its own fonts, so it needs no network at all.
async function fontCss(serif) {
  fontCache ||= {};
  if (!fontCache.archivo) fontCache.archivo = await b64('archivo.woff2');
  let css = `@font-face{font-family:Archivo;src:url(data:font/woff2;base64,${fontCache.archivo}) format('woff2');font-weight:400 900;font-stretch:100% 125%}`;
  if (serif) {
    fontCache.nl ||= await b64('newsreader.woff2');
    fontCache.ne ||= await b64('newsreader-ext.woff2');
    css += `@font-face{font-family:Newsreader;src:url(data:font/woff2;base64,${fontCache.nl}) format('woff2');font-weight:200 800;unicode-range:${FONT_RANGES.latin}}`;
    css += `@font-face{font-family:Newsreader;src:url(data:font/woff2;base64,${fontCache.ne}) format('woff2');font-weight:200 800;unicode-range:${FONT_RANGES.ext}}`;
  }
  return css;
}

// One self-contained HTML file for the current design: no external request, topic and line escaped.
export function designDocument(made, lang, fonts = '') {
  lang = L(lang);
  const p = sheetParts(made, lang);
  const data = JSON.stringify({ seed: p.seed, ...p.pal });
  return `<!doctype html>
<html lang="${lang}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:; script-src 'unsafe-inline'">
<title>${esc(made.topic)}</title>
<style>${fonts}
html,body{margin:0;height:100%;background:${p.pal.paper}}
body{display:grid;place-items:center}
.sheet{width:min(100vw,calc(100vh * ${p.ratio}))!important}
${BASE_CSS}${p.css}</style></head>
<body><div class="sheet" lang="${lang}" style="${sheetStyle(p)}" data-o="${esc(data)}">${p.html}</div>
<script>
${fit}
${field}
${boot}
boot(document.querySelector('.sheet'), JSON.parse(document.querySelector('.sheet').dataset.o));
</script></body></html>`;
}
