// A blot is the figure Franok prints for a plan: five ink shapes on one axis, one per head, each pulled
// outward where its probabilities are. Both halves mirror each other, like a sheet folded on wet ink.
// A sure head is a small core with one pair of wings; an unsure one is round, with stray drops for the
// choices it also weighed. A head the user set is printed in black.
const ns = 'http://www.w3.org/2000/svg';
export const HEADS = ['intent', 'decision', 'format', 'length', 'tone'];
export const BOX = [240, 240];
const MID = BOX[0] / 2;
const SEAT = { intent: [70, 34], decision: [112, 46], format: [150, 36], length: [180, 30], tone: [204, 24] };
const SIZES = { intent: 12, decision: 10, format: 6, length: 4, tone: 6 };
const N = 64, TAU = Math.PI * 2;
const REST = 0.3, GAIN = 1.7, WIDE = 1.35, FAN = [0.14, 0.86];

const mulberry = (a) => () => {
  a = a + 0x6d2b79f5 | 0;
  let t = Math.imul(a ^ a >>> 15, 1 | a);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
  return ((t ^ t >>> 14) >>> 0) / 4294967296;
};

function odds(plan, head) {
  const p = plan?.p?.[head];
  if (Array.isArray(p) && p.length > 1) return p;
  return new Array(SIZES[head]).fill(1 / SIZES[head]);
}

function seedOf(plan) {
  let h = 2166136261;
  for (const head of HEADS) for (const v of odds(plan, head)) h = Math.imul(h ^ Math.round(v * 1000), 16777619);
  return h;
}

// The outline of one head as N radii around its seat (0 = straight up, clockwise), and its stray drops.
function shape(head, p, rand) {
  const n = p.length, kappa = 1.5 + n * 0.9, [cy, r0] = SEAT[head];
  const sway = [2, 3, 4, 5, 6].map((k) => (rand() - 0.5) * 0.11 / Math.sqrt(k - 1));
  const lobes = p.map((v, i) => [Math.PI * (FAN[0] + (FAN[1] - FAN[0]) * (i + 0.5) / n), Math.max(v, 0) ** 0.6]);
  const at = (phi) => {
    let s = 0, w = 0;
    for (const [a, weight] of lobes) s += weight * (Math.exp(kappa * (Math.cos(phi - a) - 1)) + Math.exp(kappa * (Math.cos(phi + a) - 1)));
    sway.forEach((a, k) => { w += a * Math.cos((k + 2) * phi); });
    return r0 * (REST + GAIN * Math.tanh(s)) * (1 + w);
  };
  const r = new Float32Array(N);
  for (let j = 0; j < N; j++) r[j] = at(TAU * j / N);
  const top = p.indexOf(Math.max(...p)), drops = [];
  if (p[top] >= 0.3) p.map((v, i) => [v, i]).filter(([v, i]) => i !== top && v >= 0.05).sort((a, b) => b[0] - a[0]).slice(0, 3).forEach(([v, i]) => {
    const a = lobes[i][0] + (rand() - 0.5) * 0.3, size = 1.6 + 9 * Math.sqrt(v), far = at(a) + size + 2 + 12 * rand();
    const x = far * Math.sin(a) * WIDE, y = cy - far * Math.cos(a);
    drops.push([MID + x, y, size], [MID - x, y, size]);
  });
  return { r, drops };
}

// Everything needed to draw a plan, with no document: used by the page, the logo script and the tests.
export function figure(plan = null) {
  const rand = mulberry(seedOf(plan)), out = {};
  for (const head of HEADS) {
    const yours = Boolean(plan?.forced?.includes(head));
    let p = odds(plan, head);
    if (yours && plan.p?.[head]) {
      const set = plan.forcedAt?.[head], at = Number.isInteger(set) && set >= 0 && set < p.length ? set : p.indexOf(Math.max(...p));
      p = p.map((_, i) => (i === at ? 1 : 0));
    }
    out[head] = { ...shape(head, p, rand), yours };
  }
  return out;
}

const f1 = (v) => (Math.round(v * 10) / 10).toString();

// A closed smooth curve through the N points of an outline.
export function outline(head, r) {
  const cy = SEAT[head][0], pts = [];
  for (let j = 0; j < N; j++) { const phi = TAU * j / N; pts.push([MID + r[j] * Math.sin(phi) * WIDE, cy - r[j] * Math.cos(phi)]); }
  let d = `M${f1(pts[0][0])} ${f1(pts[0][1])}`;
  for (let j = 0; j < N; j++) {
    const a = pts[(j + N - 1) % N], b = pts[j], c = pts[(j + 1) % N], e = pts[(j + 2) % N];
    d += `C${f1(b[0] + (c[0] - a[0]) / 6)} ${f1(b[1] + (c[1] - a[1]) / 6)} ${f1(c[0] - (e[0] - b[0]) / 6)} ${f1(c[1] - (e[1] - b[1]) / 6)} ${f1(c[0])} ${f1(c[1])}`;
  }
  return d + 'Z';
}

// A standalone SVG of a plan, for files that live outside the page (the logo, the wordmark).
export function markup(plan, { inks, box = `0 0 ${BOX[0]} ${BOX[1]}`, blend = 'multiply', drops = true, extra = '', attrs = '' } = {}) {
  const fig = figure(plan);
  const body = HEADS.map((head) => {
    const { r, drops: stray, yours } = fig[head];
    const dots = drops ? stray.map(([x, y, s]) => `<circle cx="${f1(x)}" cy="${f1(y)}" r="${f1(s)}"/>`).join('') : '';
    return `<g fill="${yours ? inks.yours : inks[head]}"${blend && !yours ? ` style="mix-blend-mode:${blend}"` : ''}><path d="${outline(head, r)}"/>${dots}</g>`;
  }).join('');
  return `<svg xmlns="${ns}" viewBox="${box}"${attrs}><g style="isolation:isolate">${body}</g>${extra}</svg>`;
}

let made = 0;
const still = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
const S = (tag, attrs = {}) => { const n = document.createElementNS(ns, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); return n; };

export function blot(plan = null) {
  const id = 'blot-' + (++made);
  const el = S('svg', { class: 'blot', viewBox: `0 0 ${BOX[0]} ${BOX[1]}`, 'aria-hidden': 'true', focusable: 'false' });
  const defs = S('defs'), clip = S('clipPath', { id }), level = S('rect', { x: -80, y: -40, width: BOX[0] + 160, height: BOX[1] + 80 });
  const ghost = S('g', { class: 'ghost' }), inks = S('g', { class: 'inks' }), parts = {};
  clip.append(level); defs.append(clip); ghost.style.display = 'none'; el.append(defs, ghost, inks);
  for (const head of HEADS) {
    const g = S('g', { class: 'ink ink-' + head }), path = S('path'), stray = S('g'), under = S('path');
    g.append(path, stray); inks.append(g); ghost.append(under);
    parts[head] = { g, path, stray, under };
  }
  let now = figure(plan), from = null, started = 0, alive = false, raf = 0, last = 0;
  const phase = HEADS.map((_, i) => i * 1.7);

  function draw(t, grow) {
    HEADS.forEach((head, h) => {
      const part = parts[head], to = now[head];
      let r = to.r;
      if (from || alive) {
        r = new Float32Array(N);
        const k = from ? grow : 1, a = from?.[head].r;
        for (let j = 0; j < N; j++) {
          const base = a ? a[j] + (to.r[j] - a[j]) * k : to.r[j], phi = TAU * j / N;
          const quiver = alive ? 0.028 * (Math.cos(3 * phi) * Math.sin(t * 0.0042 + phase[h]) + Math.cos(5 * phi) * Math.sin(t * 0.0067 + phase[h] * 2)) : 0;
          r[j] = base * (1 + quiver);
        }
      }
      const d = outline(head, r);
      part.path.setAttribute('d', d); part.under.setAttribute('d', d);
      part.g.classList.toggle('ink-yours', to.yours);
      const want = to.drops.length;
      while (part.stray.childElementCount > want) part.stray.lastElementChild.remove();
      while (part.stray.childElementCount < want) part.stray.append(S('circle'));
      to.drops.forEach(([x, y, s], i) => {
        const c = part.stray.children[i];
        c.setAttribute('cx', f1(x)); c.setAttribute('cy', f1(y)); c.setAttribute('r', f1(s * (from ? Math.max(0, grow) : 1)));
      });
    });
  }

  function frame(t) {
    raf = 0;
    if (!el.isConnected && (from || alive) && t - started > 2000) { from = null; alive = false; return; }
    if (alive && still()) alive = false;
    if (t - last < 30 && !from) { raf = requestAnimationFrame(frame); return; }
    last = t;
    let grow = 1;
    if (from) {
      const x = Math.min(1, (t - started) / 560), back = 1.5;
      grow = 1 + (back + 1) * (x - 1) ** 3 + back * (x - 1) ** 2;
      if (x >= 1) { from = null; grow = 1; }
    }
    draw(t, grow);
    if (from || alive) raf = requestAnimationFrame(frame);
  }
  const run = () => { if (!raf && typeof requestAnimationFrame === 'function') raf = requestAnimationFrame(frame); };

  draw(0, 1);
  return {
    el,
    set(next, { animate = true } = {}) {
      const before = now;
      now = figure(next);
      if (animate && !still() && typeof performance === 'object') { from = before; started = performance.now(); run(); } else { from = null; draw(0, 1); }
    },
    live(on) {
      alive = Boolean(on) && !still();
      if (alive) { started = started || performance.now(); run(); } else if (!from) draw(0, 1);
    },
    pour(part) {
      if (part === null || part === undefined || part >= 1) { inks.removeAttribute('clip-path'); ghost.style.display = 'none'; return; }
      const filled = Math.max(0, Math.min(1, part)) * BOX[1];
      level.setAttribute('y', f1(BOX[1] - filled)); level.setAttribute('height', f1(filled + 40));
      inks.setAttribute('clip-path', `url(#${id})`); ghost.style.display = '';
    },
  };
}
