// Shows what the Plan, Pick and Sense circuits decided: the note beside a reply, the probability bars,
// the tagged words of a message, and the key strip under the message box.
import { blot } from './blot.mjs';
const ns = 'http://www.w3.org/2000/svg';
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
export const HEADS = ['intent', 'decision', 'format', 'length', 'tone'];
const titles = { intent: 'intent', decision: 'decision', format: 'shape', length: 'size', tone: 'tone', language: 'language' };
const wording = { howto: 'how-to' };
export const word = (name) => wording[name] || name || '';
const glyphs = { format: 'f-', length: 'l-' };

export function icon(id) {
  const svg = document.createElementNS(ns, 'svg'), use = document.createElementNS(ns, 'use');
  use.setAttribute('href', '#' + id); svg.append(use); svg.setAttribute('aria-hidden', 'true');
  return svg;
}

// Turns the worker's plan event into what is saved with a reply. `names` is ready.plan.
export function readPlan(event, names) {
  const plan = { p: {}, forced: [], forcedAt: {} };
  for (const head of HEADS) {
    const list = names?.[head], read = event?.[head];
    if (!Array.isArray(list) || !read || !Array.isArray(read.p) && !ArrayBuffer.isView(read.p)) continue;
    plan.p[head] = Array.from(read.p, (v) => Math.round(v * 1000) / 1000);
    const forced = event.forced?.[head];
    if (Number.isInteger(forced) && list[forced]) { plan[head] = list[forced]; plan.forced.push(head); plan.forcedAt[head] = forced; }
    else plan[head] = list[read.top] ?? list[plan.p[head].indexOf(Math.max(...plan.p[head]))];
  }
  if (Array.isArray(event?.pick) && Array.isArray(names?.pick)) plan.pick = event.pick.map((c) => names.pick[c] || 'none');
  return plan.decision ? plan : null;
}

export function bars(groups) {
  const box = el('div', 'bars');
  for (const { title, names, p, top, locked } of groups) {
    if (!Array.isArray(p) || !Array.isArray(names) || p.length !== names.length) continue;
    const group = el('div', 'reading-head'), list = el('ol');
    group.dataset.head = title;
    const rows = names.map((name, i) => ({ name, p: Math.max(0, Math.min(1, Number(p[i]) || 0)) }));
    rows.sort((a, b) => (b.name === top) - (a.name === top) || b.p - a.p);
    let others = 0;
    for (const row of rows) {
      if (row.name !== top && (row.p < 0.05 || ++others > 2)) continue;
      const chosen = row.name === top, li = el('li', chosen ? (locked ? 'top locked' : 'top') : ''), drop = el('i');
      drop.style.width = drop.style.height = (10 + 30 * Math.sqrt(row.p)) + 'px';
      li.append(drop);
      if (chosen) li.append(el('b', '', title));
      li.append(el('span', '', word(row.name)), el('span', '', Math.round(row.p * 100) + '%'));
      list.append(li);
    }
    group.append(list); box.append(group);
  }
  return box;
}

export const planBars = (plan, names) => bars(HEADS
  .filter((head) => plan.p?.[head] && names?.[head])
  .map((head) => ({ title: titles[head], names: names[head], p: plan.p[head], top: plan[head], locked: plan.forced?.includes(head) })));

// The words of a message with the Pick circuit's tags.
export function picked(pieces, pick) {
  const p = el('p', 'picked');
  pieces.forEach((text, i) => {
    const tag = pick?.[i];
    if (!tag || tag === 'none' || !text.trim()) { p.append(text); return; }
    const lead = text.match(/^\s*/)[0], s = el('span', '', text.slice(lead.length));
    s.dataset.pick = tag; s.title = tag; p.append(lead, s);
  });
  return p;
}

// The margin note of a reply: what it was read as, what was decided, and the shape and size it took.
export function note(plan, names) {
  const box = el('details', 'plan'), summary = el('summary'), how = el('span', 'how');
  const figure = blot(plan);
  box.blot = figure;
  summary.append(figure.el, el('b', '', [word(plan.intent), word(plan.decision)].filter(Boolean).join(' → ')));
  for (const head of ['format', 'length']) {
    if (!plan[head]) continue;
    const part = el('span', plan.forced?.includes(head) ? 'turned' : '', plan[head]);
    part.title = plan.forced?.includes(head) ? 'Set by you' : 'Chosen by the model';
    how.append(icon(glyphs[head] + plan[head]), part);
  }
  summary.append(how); box.append(summary);
  box.addEventListener('toggle', () => { if (box.open && box.childElementCount === 1) box.append(planBars(plan, names)); });
  return box;
}

// A row of keys. A yellow key is the model's own choice, an ink key is locked by the user.
export function keys(field, head, options, onPress) {
  const legend = field.querySelector('legend b'), buttons = new Map();
  for (const name of options) {
    const b = el('button'); b.type = 'button'; b.dataset.value = name;
    if (glyphs[head]) b.append(icon(glyphs[head] + name)); else b.textContent = name.toUpperCase();
    b.title = word(name); b.onclick = () => onPress(name);
    field.append(b); buttons.set(name, b);
  }
  return ({ model, locked }) => {
    for (const [name, b] of buttons) {
      const state = name === locked ? 'locked' : name === model && !locked ? 'model' : '';
      if (state) b.dataset.state = state; else delete b.dataset.state;
      b.setAttribute('aria-pressed', String(name === locked));
      b.setAttribute('aria-label', titles[head] + ' ' + word(name) + (state === 'model' ? ', chosen by the model' : ''));
    }
    legend.textContent = word(locked || model || '');
  };
}
