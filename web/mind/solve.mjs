// Exact solvers for the app layer: arithmetic in words, equations, calculus, number theory and follow-ups.
// solve(text, { lang, state, now }) returns an answer object (see work/app/CONTRACT.md) or null.
// Solvers are plain functions tried in order; each returns null when the message is not its kind of question.
// Unexpected errors are not caught here: only AlgebraError and RangeError (a limit was hit) mean "not solvable".
import { normalize, fold, spelledNumbers, guessLanguage } from './text.mjs';
import { calculate } from '../calculator.mjs';
import * as A from './algebra.mjs';
import { problemSolver, logicSolver } from './problems.mjs';
import { schemaSolver } from './schemas.mjs';
import { dateSolver } from './dates.mjs';

const MAX_LENGTH = 400;
const T = (lang, en, tr) => (lang === 'tr' ? tr : en);
const minus = (s) => s.replace(/(^|[\s(=,;·×÷/∛√])-(?=[\d√πe(])/g, '$1−');
const par = (s) => (/^[-−]/.test(String(s)) ? `(${s})` : String(s));
const sup = (n) => String(n).replace(/\d/g, (c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]);
const parseNode = (s, L) => A.parse(s, L);
// Match result with its groups rearranged by `pick`, or null.
const remap = (m, pick) => (m ? pick(m) : null);
const cleanEnd = (s) => s.replace(/[\s?!.:;]+$/, '').replace(/\s*=\s*$/, '');
// Cue words: dropped when the rest of the message should be pure maths.
const dropCues = (f, cues) =>
  f.split(/\s+/).filter((tok) => !cues.has(tok.replace(/[?!.,:;]+$/, '').replace(/'[a-z]*$/, ''))).join(' ');

// ---------------------------------------------------------------- answer building

function reply(ctx, kind, o) {
  const steps = (o.steps ?? []).map(minus);
  const head = minus(o.text);
  // Worked steps end on the result: when the last one does not state the answer, the answer line closes them.
  const plain = (x) => String(x).replace(/[−–]/g, '-').toLowerCase();
  if (steps.length) {
    const last = plain(steps.at(-1));
    const tokens = plain(o.answer).replace(/^x = /, '').split(/[\s,]+/).filter(Boolean);
    const has = (tok) => new RegExp(`(?<![\\p{L}\\d])${tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?![\\p{L}\\d])`, 'iu').test(last);
    if (!tokens.every(has)) steps.push(head.split('\n')[0]);
  }
  const text = steps.length ? `${head}\n\n${steps.map((s, i) => `${i + 1}. ${s}`).join('\n')}` : head;
  const state = { source: 'solve', kind, ...(o.state ?? {}) };
  return {
    source: 'solve', kind, answer: String(o.answer).replace(/−/g, '-'), text, steps,
    facts: o.facts ?? [o.expression ? `${o.expression}: ${head.split('\n')[0]}` : head.split('\n')[0]],
    ...(o.expression ? { expression: o.expression } : {}),
    confidence: o.confidence ?? 1, state,
  };
}
const qState = (q) => ({ number: `${q.n}/${q.d}` });
const qFrom = (s) => {
  const [n, d] = s.split('/');
  return A.Q(BigInt(n), BigInt(d));
};
// Text for an exact value: integer, decimal, fraction with a decimal note.
const isRational = (node) => node.t === undefined || node.t === 'n';
function valueText(node, L) {
  if (isRational(node)) {
    const s = A.formatQ(node, L);
    return A.decimalOf(node) !== null ? s : `${s} ≈ ${A.formatFloat(A.qNum(node), L, 6)}`;
  }
  const x = A.evalNum(node);
  if (!Number.isFinite(x)) return null;
  return `${A.show(node, { lang: L })} ≈ ${A.formatFloat(x, L, 8)}`;
}
const plainValue = (node, L) => (isRational(node) ? A.formatQ(node, L) : valueText(node, L));

// ---------------------------------------------------------------- context

// Turkish case suffixes glued to a number, with or without an apostrophe ("100un", "240'ın"), are dropped.
const dropSuffixes = (w, L) => w.replace(/'[a-z]*/g, '').replace(L === 'tr' ? /(\d)(?:nin|nun|in|un|si|su|i|u|yi|yu|ya|ye|dan|den|tan|ten|e|a)(?=[\s?.,!]|$)/g : /$^/, '$1');

function makeContext(text, lang, now) {
  const raw = String(text ?? '');
  if (!raw.trim() || raw.length > MAX_LENGTH) return null;
  const t = normalize(raw).replace(/^\/calc\s+/i, '').replace(/[·∙⋅∗]/g, '*');
  const guess = guessLanguage(t);
  const L = guess ?? (lang === 'tr' ? 'tr' : 'en');
  // folded text with spelled-out numbers as digits; w and w0 also count a lone one/bir as 1, wb keeps it a word
  const spelledRaw = spelledNumbers(t, L);
  const w = fold(spelledRaw.replace(/\b(one|bir)\b/gi, '1'));
  return { t, f: fold(t), w, w0: dropSuffixes(w, L), wb: dropSuffixes(fold(spelledRaw), L), L, now };
}

// ---------------------------------------------------------------- arithmetic in words

const LEAD_EN = /^(?:(?:hey|hi|ok|okay|so|and|now|then|please)\s+)*(?:(?:can|could|would) you\s+(?:please\s+)?)?(?:(?:tell|show|give) me\s+)?(?:what(?:'s| is| are)?|whats|how much (?:is|are)|calculate|compute|evaluate|find|work out)?\s*(?:the\s+(?:value|result|answer)\s+of\s+)?/;
const LEAD_TR = /^(?:(?:peki|simdi|sonra|ve|lutfen)\s+)*(?:hesapla|bul)?\s*:?\s*/;
const TAIL = /\s*(?:\?|\bkac eder\b|\bkactir\b|\bkac\b|\bnedir\b|\beder\b|\bequals?\b|\bis\b|=)*\s*[?.]*$/;
const stripFrame = (s) => {
  let x = s.replace(LEAD_EN, '').replace(LEAD_TR, '');
  for (let i = 0; i < 3; i++) x = x.replace(TAIL, '');
  return x.trim();
};
const NUM = String.raw`(-?\d+(?:[.,]\d+)*)`;
const nq = (s, L) => {
  const n = parseNode(s, L);
  if (n.t !== 'n') throw new A.AlgebraError('not a number');
  return n;
};
const showQ = (q, L) => A.formatQ(q, L);

function numberList(s, L) {
  const parts = s.split(/\s*[;&]\s*|\s*,\s+|\s+(?:and|ve|ile)\s+|\s+/).filter(Boolean);
  const out = [];
  for (const p of parts) {
    if (!/^-?\d+(?:[.,]\d+)*$/.test(p)) return null;
    if (/^\d+(,\d+){2,}$/.test(p) && !/^\d{1,3}(,\d{3})+$/.test(p)) out.push(...p.split(',').map((x) => nq(x, L)));
    else out.push(nq(p, L));
  }
  return out;
}

function wordArithmetic(ctx) {
  const { w0, L } = ctx;
  let s = stripFrame(w0);
  let m;
  const done = (kind, q, expr, steps = [], conf = 0.92) =>
    reply(ctx, kind, { answer: showQ(q, L), text: `${expr} = ${valueText(q, L)}`.replace(' ≈ ', ' ≈ '), steps, confidence: conf, state: qState(q), expression: expr });

  // percentages
  if ((m = s.match(new RegExp(`^${NUM}\\s*(?:%|percent|per cent)\\s+of\\s+${NUM}$`))) ||
      (m = remap(s.match(new RegExp(`^${NUM}\\s+(?:in |un |nin )?yuzde\\s+${NUM}(?:\\s*si|\\s*i)?$`)), (m) => [m[0], m[2], m[1]])) ||
      (m = remap(s.match(new RegExp(`^(?:%|yuzde)\\s*${NUM}\\s*(?:i|si)?\\s+${NUM}$`)), (m) => [m[0], m[1], m[2]])) ||
      (m = remap(s.match(new RegExp(`^${NUM}\\s+(?:in |un |nin )?(?:%|yuzde)\\s*${NUM}$`)), (m) => [m[0], m[2], m[1]]))) {
    const p = nq(m[1], L), base = nq(m[2], L);
    const r = A.qmul(A.qmul(p, base), A.Q(1n, 100n));
    return reply(ctx, 'percent', {
      answer: showQ(r, L), text: L === 'tr' ? `%${showQ(p, L)} × ${showQ(base, L)} = ${valueText(r, L)}` : `${showQ(p, L)}% of ${showQ(base, L)} = ${valueText(r, L)}`,
      steps: [`${showQ(base, L)} × ${showQ(p, L)} ÷ 100 = ${showQ(r, L)}`], confidence: 0.95, state: qState(r),
    });
  }
  if ((m = s.match(new RegExp(`^${NUM}\\s+is\\s+what\\s+(?:percent|%)\\s+of\\s+${NUM}$`))) || (m = remap(s.match(new RegExp(`^what\\s+(?:percent|%)\\s+of\\s+${NUM}\\s+is\\s+${NUM}$`)), (x) => [x[0], x[2], x[1]])) ||
      (m = s.match(new RegExp(`^${NUM}\\s+(?:in |un |nin )?yuzde\\s+kaci$`)))) {
    const part = nq(m[1], L), whole = nq(m[2] ?? '0', L);
    if (whole.n === 0n) return null;
    const r = A.qmul(A.qmul(part, A.Q(100n)), A.qinv(whole));
    return reply(ctx, 'percent', {
      answer: showQ(r, L) + '%', text: `${showQ(part, L)} / ${showQ(whole, L)} = ${valueText(r, L)}%`, steps: [`${showQ(part, L)} ÷ ${showQ(whole, L)} × 100 = ${showQ(r, L)}%`],
      confidence: 0.95, state: qState(r),
    });
  }
  if ((m = s.match(new RegExp(`^(increase|decrease|raise|reduce)\\s+${NUM}\\s+by\\s+${NUM}\\s*(?:%|percent)$`)))) {
    const base = nq(m[2], L), p = nq(m[3], L);
    const up = m[1] === 'increase' || m[1] === 'raise';
    const factor = A.qadd(A.Q(1n), A.qmul(up ? p : A.qneg(p), A.Q(1n, 100n)));
    const r = A.qmul(base, factor);
    return reply(ctx, 'percent', { answer: showQ(r, L), text: `${showQ(base, L)} ${up ? '+' : '−'} ${showQ(p, L)}% = ${valueText(r, L)}`, steps: [`${showQ(base, L)} × ${showQ(factor, L)} = ${showQ(r, L)}`], confidence: 0.95, state: qState(r) });
  }

  // roots
  if ((m = s.match(new RegExp(`^(?:the\\s+)?(square|cube)\\s+root\\s+of\\s+${NUM}$`))) || (m = remap(s.match(new RegExp(`^(sqrt|cbrt)\\s*\\(?\\s*${NUM}\\s*\\)?$`)), (x) => [x[0], x[1] === 'cbrt' ? 'cube' : 'square', x[2]])) ||
      (m = remap(s.match(new RegExp(`^${NUM}\\s+(?:in\\s+|un\\s+|nin\\s+)?(kare|kup)\\s*koku?(?:\\s*kac)?$`)), (m) => [m[0], m[2] === 'kare' ? 'square' : 'cube', m[1]])) ||
      (m = remap(s.match(new RegExp(`^(kare|kup)\\s*koku?\\s+${NUM}$`)), (m) => [m[0], m[1] === 'kare' ? 'square' : 'cube', m[2]]))) {
    const x = nq(m[2], L), cube = m[1] === 'cube';
    const root = A.simplify(parseNode(`(${showQ(x.n < 0n ? A.qneg(x) : x, 'en')})^(${cube ? '1/3' : '1/2'})`, 'en'));
    const node = x.n < 0n ? A.simplify({ t: 'mul', a: [A.parse('-1'), root] }) : root;
    const sym = cube ? '∛' : '√';
    const val = valueText(node, L);
    if (!val || x.n < 0n && !cube) return null;
    const same = A.show(node, { lang: L }) === `${sym}${showQ(x, L)}`;
    return reply(ctx, 'root', { answer: plainValue(node, L), text: same ? val : `${sym}${showQ(x, L)} = ${val}`, confidence: 0.95, state: node.t === 'n' ? qState(node) : {} });
  }

  // fractions of a number: half of 50, a third of 90, double 7
  const FR = { half: [1, 2], third: [1, 3], quarter: [1, 4], double: [2, 1], twice: [2, 1], triple: [3, 1], yarisi: [1, 2], ucte: [1, 3], dortte: [1, 4], bestte: [1, 5] };
  if ((m = s.match(new RegExp(`^(?:a\\s+|one\\s+|1\\s+)?(half|third|quarter|double|twice|triple)\\s+(?:of\\s+)?${NUM}$`)))) {
    const [a, b] = FR[m[1]], x = nq(m[2], L);
    const r = A.qmul(x, A.Q(BigInt(a), BigInt(b)));
    return done('arithmetic', r, `${m[1] === 'half' ? '½' : m[1] === 'third' ? '⅓' : m[1] === 'quarter' ? '¼' : a + '×'} ${T(L, 'of', '·')} ${showQ(x, L)}`.replace(/ · /, ' '), []);
  }
  if ((m = s.match(new RegExp(`^${NUM}\\s+(?:in\\s+|un\\s+|nin\\s+)?(yarisi|ucte\\s+biri|dortte\\s+biri|bestte\\s+biri|iki\\s+kati|uc\\s+kati)(?:\\s+kac)?$`)))) {
    const x = nq(m[1], L), word = m[2].replace(/\s+/g, ' ');
    const mult = { yarisi: [1, 2], 'ucte biri': [1, 3], 'dortte biri': [1, 4], 'bestte biri': [1, 5], 'iki kati': [2, 1], 'uc kati': [3, 1] }[word];
    const r = A.qmul(x, A.Q(BigInt(mult[0]), BigInt(mult[1])));
    return done('arithmetic', r, `${showQ(x, L)} × ${mult[0]}${mult[1] > 1 ? '/' + mult[1] : ''}`, []);
  }

  // factorial
  if ((m = s.match(new RegExp(`^(?:factorial\\s+of\\s+|faktoriyel\\s+)?(\\d+)\\s*(?:factorial|faktoriyel\\w*|!)?$`))) && /factorial|faktoriyel|!/.test(s)) {
    const n = Number(m[1]);
    if (n > 300) return null;
    let r = 1n;
    for (let k = 2n; k <= BigInt(n); k++) r *= k;
    return reply(ctx, 'factorial', { answer: String(r), text: `${n}! = ${r}`, steps: n >= 2 && n <= 8 ? [Array.from({ length: n }, (_, i) => n - i).join(' × ') + ` = ${r}`] : [], confidence: 0.95, state: qState(A.Q(r)) });
  }

  // lists: sum, product, average of ...
  if ((m = s.match(/^(?:the\s+)?(sum|total|product|average|mean|median|largest|smallest|maximum|minimum)\s+(?:of|between)\s+(.+)$/)) ||
      (m = remap(s.match(/^(.+?)\s+(?:sayilarinin\s+|sayisinin\s+)?(toplami|carpimi|ortalamasi|medyani|ortancasi)$/), (m) => [m[0], { toplami: 'sum', carpimi: 'product', ortalamasi: 'average', medyani: 'median', ortancasi: 'median' }[m[2]], m[1]]))) {
    if (/\b(from|to|first|numbers|natural|integers|odd|even|squares)\b|\bkadar\b|\bilk\b|\bsayi/.test(m[2])) return seriesSum(ctx, s) ?? null;
    const xs = numberList(m[2], L);
    if (!xs || xs.length < 2 || xs.length > 60) return null;
    const kind = m[1];
    let r, how;
    const sum = xs.reduce((a, b) => A.qadd(a, b), A.Q(0n));
    if (kind === 'sum' || kind === 'total') { r = sum; how = xs.map((x) => showQ(x, L)).join(' + '); }
    else if (kind === 'product') { r = xs.reduce((a, b) => A.qmul(a, b), A.Q(1n)); how = xs.map((x) => showQ(x, L)).join(' × '); }
    else if (kind === 'average' || kind === 'mean') { r = A.qmul(sum, A.Q(1n, BigInt(xs.length))); how = `(${xs.map((x) => showQ(x, L)).join(' + ')}) ÷ ${xs.length}`; }
    else if (kind === 'median') {
      const sorted = [...xs].sort(A.qcmp), n = sorted.length;
      r = n % 2 ? sorted[(n - 1) / 2] : A.qmul(A.qadd(sorted[n / 2 - 1], sorted[n / 2]), A.Q(1n, 2n));
      how = sorted.map((x) => showQ(x, L)).join(', ');
    } else { const sorted = [...xs].sort(A.qcmp); r = /^(largest|maximum)/.test(kind) ? sorted.at(-1) : sorted[0]; how = xs.map((x) => showQ(x, L)).join(', '); }
    const label = { sum: T(L, 'Sum', 'Toplam'), total: T(L, 'Sum', 'Toplam'), product: T(L, 'Product', 'Çarpım'), average: T(L, 'Average', 'Ortalama'), mean: T(L, 'Average', 'Ortalama'), median: T(L, 'Median', 'Ortanca'), largest: T(L, 'Largest', 'En büyük'), maximum: T(L, 'Largest', 'En büyük'), smallest: T(L, 'Smallest', 'En küçük'), minimum: T(L, 'Smallest', 'En küçük') }[kind];
    return reply(ctx, 'arithmetic', { answer: showQ(r, L), text: `${label} = ${valueText(r, L)}`, steps: [`${how} = ${showQ(r, L)}`], confidence: 0.93, state: qState(r) });
  }
  if ((m = s.match(/^(?:the\s+)?(?:sum|total)\s+(?:of\s+)?(.+)$/)) || /\bkadar\b|\bilk\b/.test(s)) {
    const r = seriesSum(ctx, s);
    if (r) return r;
  }

  // verbs: multiply 6 by 7, divide 20 by 4, add 5 and 3, subtract 3 from 10
  let rewritten = s;
  if ((m = s.match(new RegExp(`^multiply\\s+${NUM}\\s+(?:by|with)\\s+${NUM}$`)))) rewritten = `${m[1]} * ${m[2]}`;
  else if ((m = s.match(new RegExp(`^divide\\s+${NUM}\\s+by\\s+${NUM}$`)))) rewritten = `${m[1]} / ${m[2]}`;
  else if ((m = s.match(new RegExp(`^add\\s+${NUM}\\s+(?:and|to|&)\\s+${NUM}$`)))) rewritten = `${m[1]} + ${m[2]}`;
  else if ((m = s.match(new RegExp(`^subtract\\s+${NUM}\\s+from\\s+${NUM}$`)))) rewritten = `${m[2]} - ${m[1]}`;
  else if ((m = s.match(new RegExp(`^square\\s+${NUM}$`)))) rewritten = `${m[1]} ^ 2`;
  else if ((m = s.match(new RegExp(`^cube\\s+${NUM}$`)))) rewritten = `${m[1]} ^ 3`;
  else {
    rewritten = s
      .replace(/(\d)\s*x\s*(\d)/g, '$1 * $2')
      .replace(/\b(?:multiplied by|times|carpi|kere)\b/g, ' * ')
      .replace(/\b(?:divided by|over|bolu)\b/g, ' / ')
      .replace(/\b(?:plus|arti)\b/g, ' + ')
      .replace(/\b(?:minus|eksi)\b/g, ' - ')
      .replace(/\b(?:to the power of|to the|raised to the power of|raised to|ussu|uzeri)\b/g, ' ^ ')
      .replace(/\b(?:squared|karesi)\b/g, ' ^ 2 ')
      .replace(/\b(?:cubed|kupu)\b/g, ' ^ 3 ')
      .replace(/\b(?:th|nd|rd|st)\s+power\b/g, ' ')
      .replace(/\b(?:factorial|faktoriyel\w*)\b/g, ' ! ')
      .replace(/(\d)\s*(?:in|un|nin)\s+(?=[\d(])/g, '$1 ');
  }
  rewritten = rewritten.replace(/\s+/g, ' ').trim();
  if (!/^[\d\s.,+\-*/^()!]+$/.test(rewritten) || !/[+\-*/^!]/.test(rewritten.replace(/^-/, ''))) return null;
  if (/^\d+\s*[-/]\s*\d+\s*[-/]\s*\d+$/.test(rewritten.replace(/\s/g, ''))) return null;
  let node;
  try {
    node = parseNode(rewritten, L);
  } catch (e) {
    if (!(e instanceof A.AlgebraError) || e.message !== 'division by zero') throw e;
    const msg = T(L, 'Division by zero is undefined.', 'Sıfıra bölme tanımsızdır.');
    return reply(ctx, 'arithmetic', { answer: msg, text: msg, confidence: 0.95 });
  }
  const shown = rewritten.replace(/\*\*/g, '^').replace(/\*/g, '×').replace(/ - /g, ' − ').replace(/\//g, '÷').replace(/\s*\^\s*(\d{1,2})(?!\d)/g, (_, d) => sup(d)).replace(/\^/g, '^').replace(/\s+!/g, '!');
  if (node.t !== 'n') return null;
  return done('arithmetic', node, shown.replace(/\s+/g, ' '), []);
}

function seriesSum(ctx, s) {
  const { L } = ctx;
  let m = s.match(/^(?:the\s+)?(?:sum|total)\s+of\s+(?:all\s+)?(?:the\s+)?(?:(integers|numbers|whole numbers|natural numbers|odd numbers|even numbers|squares)\s+)?(?:from\s+)?(-?\d+)\s+(?:to|through|and)\s+(-?\d+)$/);
  let a, b, step = 1n, kind = m?.[1] ?? 'numbers';
  if (m) [a, b] = [BigInt(m[2]), BigInt(m[3])];
  else if ((m = s.match(/^(?:the\s+)?(?:sum|total)\s+of\s+(?:the\s+)?first\s+(\d+)\s+(natural numbers|numbers|integers|odd numbers|even numbers|positive integers|squares)$/))) {
    const n = BigInt(m[1]);
    kind = m[2];
    if (/odd/.test(kind)) { a = 1n; b = 2n * n - 1n; step = 2n; }
    else if (/even/.test(kind)) { a = 2n; b = 2n * n; step = 2n; }
    else if (/squares/.test(kind)) { a = 1n; b = n; }
    else { a = 1n; b = n; }
  } else if ((m = s.match(/^(-?\d+)\s+(?:den|dan|ten|tan)?\s*(-?\d+)\s*(?:e|a|ye|ya)?\s*kadar(?:\s+(?:olan\s+)?)?(?:(?:dogal\s+)?(?:sayilarin|tek sayilarin|cift sayilarin|karelerinin))?\s*toplami$/)) ||
             (m = s.match(/^(-?\d+)\s*(?:den|dan)?\s+(-?\d+)\s*(?:e|a)?\s+kadar\s+(?:olan\s+)?(?:sayilarin\s+)?toplami$/))) {
    [a, b] = [BigInt(m[1]), BigInt(m[2])];
    if (/tek/.test(s)) { step = 2n; if (a % 2n === 0n) a += 1n; }
    else if (/cift/.test(s)) { step = 2n; if (a % 2n !== 0n) a += 1n; }
    else if (/kare/.test(s)) kind = 'squares';
  } else if ((m = s.match(/^ilk\s+(\d+)\s+(?:dogal\s+)?sayinin\s+toplami$/)) || (m = s.match(/^ilk\s+(\d+)\s+(?:dogal\s+)?sayi\s+toplami$/))) { a = 1n; b = BigInt(m[1]); }
  if (a === undefined || b < a || b - a > 1000000n) return null;
  let total, expr;
  const n = (b - a) / step + 1n;
  if (kind === 'squares') {
    let t = 0n;
    for (let k = a; k <= b; k++) t += k * k;
    total = t;
    expr = `${a}² + … + ${b}²`;
  } else {
    total = (n * (a + a + (n - 1n) * step)) / 2n;
    expr = step === 1n ? `${a} + … + ${b}` : `${a} + ${a + step} + … + ${b}`;
  }
  const steps = kind === 'squares' ? [T(L, `Add the squares from ${a} to ${b}: ${total}`, `${a} ile ${b} arasındaki karelerin toplamı: ${total}`)]
    : [T(L, `Number of terms: ${n}`, `Terim sayısı: ${n}`), T(L, `Sum = terms × (first + last) ÷ 2 = ${n} × (${a} + ${b}) ÷ 2 = ${total}`, `Toplam = terim sayısı × (ilk + son) ÷ 2 = ${n} × (${a} + ${b}) ÷ 2 = ${total}`)];
  return reply(ctx, 'arithmetic', { answer: String(total), text: `${expr} = ${total}`, steps, confidence: 0.93, state: qState(A.Q(total)) });
}

// A bare expression with functions, constants and powers: sqrt(16) + 3, 2^10, sin(pi/2), 5!
function bareExpression(ctx) {
  const e = cleanEnd(ctx.t).replace(/^(?:calculate|compute|hesapla)\s+/i, '');
  const date = /^\d{1,4}([-/])\d{1,2}\1\d{1,4}$/;
  if (!e || e.length > 150 || date.test(e)) return null;
  const c = calculate(e, ctx.L);
  if (c && c.text) {
    const m = c.text.match(/^-?\d+(?:[.,]\d+)?$|^-?\d+\/\d+$/);
    if (!m) return reply(ctx, 'arithmetic', { answer: c.text, text: c.text, confidence: 1 });
    const q = c.text.includes('/') ? qFrom(c.text) : nq(c.text, ctx.L);
    return reply(ctx, 'arithmetic', { answer: c.text, text: `${c.expression.replace(/\*/g, '×').replace(/\//g, '÷')} = ${c.text.includes('/') ? valueText(q, ctx.L) : c.text}`, confidence: 1, state: qState(q) });
  }
  if (!/[a-z]/i.test(e) && !/[\^!]|\*\*/.test(e)) return null;
  if (!/^[\p{L}\d\s.,+\-*/^()!]+$/u.test(e) || /^[\d\s.,]+$/.test(e)) return null;
  const node = parseNode(e, ctx.L);
  if (A.variablesOf(node).size || node.t === 'c') return null;
  if (!/[()^!+\-*/]|sqrt|sin|cos|tan|ln|log|exp|abs/.test(e)) return null;
  const val = valueText(node, ctx.L);
  if (!val) return null;
  const shown = e.replace(/\*\*/g, '^').replace(/\*/g, '×').replace(/\//g, '÷').replace(/\bpi\b/g, 'π');
  const norm = (x) => x.replace(/sqrt/g, '√').replace(/[\s()]/g, '');
  const symbolic = A.show(node, { lang: ctx.L });
  const text = node.t === 'n' || norm(symbolic) !== norm(shown) ? `${shown} = ${val}` : val;
  return reply(ctx, 'arithmetic', { answer: plainValue(node, ctx.L), text, confidence: 0.97, state: node.t === 'n' ? qState(node) : {} });
}

// ---------------------------------------------------------------- number theory

const isPrimeBig = (n) => {
  if (n < 2n) return false;
  for (const p of [2n, 3n, 5n, 7n, 11n, 13n, 17n, 19n, 23n, 29n, 31n, 37n]) {
    if (n === p) return true;
    if (n % p === 0n) return false;
  }
  let d = n - 1n, r = 0;
  while (d % 2n === 0n) [d, r] = [d / 2n, r + 1];
  const mulmod = (a, b) => (a * b) % n;
  const powmod = (b, e) => {
    let x = 1n;
    for (b %= n; e > 0n; e >>= 1n, b = mulmod(b, b)) if (e & 1n) x = mulmod(x, b);
    return x;
  };
  for (const a of [2n, 3n, 5n, 7n, 11n, 13n, 17n, 19n, 23n, 29n, 31n, 37n]) {
    let x = powmod(a, d);
    if (x === 1n || x === n - 1n) continue;
    let composite = true;
    for (let i = 1; i < r && composite; i++) {
      x = mulmod(x, x);
      if (x === n - 1n) composite = false;
    }
    if (composite) return false;
  }
  return true;
};
const MAX_PRIME_TEST = 10n ** 24n;
// Prime factors by trial division (n up to 1e12) with a Pollard rho fallback; null when it gives up.
function factorize(n) {
  const out = new Map();
  const add = (p) => out.set(p, (out.get(p) ?? 0) + 1);
  let rest = n;
  for (let p = 2n; p <= 1000n && p * p <= rest; p += p === 2n ? 1n : 2n) while (rest % p === 0n) { add(p); rest /= p; }
  const stack = rest > 1n ? [rest] : [];
  while (stack.length) {
    const m = stack.pop();
    if (m === 1n) continue;
    if (isPrimeBig(m)) { add(m); continue; }
    const f = rho(m);
    if (!f) return null;
    stack.push(f, m / f);
  }
  return [...out.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1));
}
function rho(n) {
  if (n % 2n === 0n) return 2n;
  for (let c = 1n; c < 30n; c++) {
    let x = 2n, y = 2n, d = 1n;
    for (let i = 0; i < 200000 && d === 1n; i++) {
      x = (x * x + c) % n;
      y = (y * y + c) % n;
      y = (y * y + c) % n;
      d = A.gcdB(x > y ? x - y : y - x, n);
    }
    if (d !== 1n && d !== n) return d;
  }
  return null;
}
const factorsText = (fs) => fs.map(([p, k]) => (k > 1 ? `${p}${sup(k)}` : `${p}`)).join(' × ');
const BASE_NAMES = [[2, /^(binary|ikili\w*|ikilik\w*)$/], [8, /^(octal|oktal\w*|sekizli\w*|sekizlik\w*)$/], [10, /^(decimal|ondalik\w*|onlu\w*|onluk\w*)$/], [16, /^(hex|hexadecimal|onaltili\w*|onaltilik\w*|hexa)$/]];
const baseOf = (word) => BASE_NAMES.find(([, re]) => re.test(word))?.[0] ?? null;
const BASE_LABEL = { 2: ['binary', 'ikilik'], 8: ['octal', 'sekizlik'], 10: ['decimal', 'onluk'], 16: ['hexadecimal', 'onaltılık'] };
const DIGITS = '0123456789abcdef';
const toBase = (n, base) => {
  if (n === 0n) return '0';
  let out = '', x = n < 0n ? -n : n;
  const b = BigInt(base);
  while (x > 0n) { out = DIGITS[Number(x % b)] + out; x /= b; }
  return (n < 0n ? '-' : '') + out;
};

const NT_CUES = new Set(['what', 'whats', 'is', 'are', 'the', 'of', 'find', 'calculate', 'compute', 'give', 'me', 'please', 'a', 'an', 'number', 'all', 'show', 'list', 'hesapla', 'bul', 'nedir', 'kactir', 'kac', 'sayisinin', 'sayisi', 'sayinin', 'tum', 'butun', 'ile', 've', 'and', 'in', 'to', 'into', 'as', 'by']);
function numberTheory(ctx) {
  const { w0, L } = ctx;
  const s = cleanEnd(w0.replace(/\s*\(\s*/g, ' ').replace(/\s*\)\s*/g, ' ').replace(/(\d)\.\s/g, '$1 '));
  let m;
  const ints = (str) => (str.match(/-?\d+/g) ?? []).map(BigInt);
  const bigOk = (n) => n >= 0n && n < MAX_PRIME_TEST;

  // gcd / lcm
  const g = s.match(/\b(gcd|hcf|greatest common (?:divisor|factor)|highest common factor|ebob\w*|obeb\w*|en buyuk ortak bolen\w*|lcm|least common multiple|lowest common multiple|ekok\w*|okek\w*|en kucuk ortak kat\w*)\b/);
  if (g) {
    const rest = s.replace(g[0], ' ');
    const others = dropCues(rest.replace(/[,;]/g, ' '), NT_CUES).trim();
    if (/^-?\d+(?:\s+-?\d+)*$/.test(others)) {
      const xs = ints(others);
      if (xs.length >= 2 && xs.length <= 8 && xs.every((x) => x > 0n && x < 10n ** 60n)) {
        const isGcd = /gcd|hcf|divisor|factor|ebob|obeb|bolen/.test(g[1]);
        const gcd = (a, b) => A.gcdB(a, b);
        const r = xs.reduce((a, b) => (isGcd ? gcd(a, b) : (a / gcd(a, b)) * b));
        const name = isGcd ? 'GCD' : 'LCM';
        const label = L === 'tr' ? (isGcd ? 'EBOB' : 'EKOK') : name;
        const steps = [];
        if (xs.length === 2 && xs.every((x) => x < 10n ** 12n)) {
          let [a, b] = xs;
          const trail = [];
          while (b) { trail.push(`${a} = ${a / b} × ${b} + ${a % b}`); [a, b] = [b, a % b]; }
          steps.push(...[T(L, 'Euclid\'s algorithm:', 'Öklid algoritması:') + ' ' + trail.join('; ')]);
          if (!isGcd) steps.push(`${xs[0]} × ${xs[1]} ÷ ${A.gcdB(xs[0], xs[1])} = ${r}`);
        }
        return reply(ctx, 'number-theory', { answer: String(r), text: `${label}(${xs.join(', ')}) = ${r}`, steps, confidence: 0.97, state: qState(A.Q(r)) });
      }
    }
    return null;
  }

  // prime test
  if ((m = s.match(/^(?:is|are)\s+(\d+)\s+(?:a\s+)?prime(?:\s+number)?$/)) || (m = s.match(/^(\d+)\s+(?:sayisi\s+)?asal(?:\s+sayi)?\s*m[iu]$/)) || (m = s.match(/^(?:is\s+)?(\d+)\s+prime$/))) {
    const n = BigInt(m[1]);
    if (!bigOk(n)) return null;
    const prime = isPrimeBig(n);
    const fs = !prime && n > 1n ? factorize(n) : null;
    const text = prime ? T(L, `Yes, ${n} is prime.`, `Evet, ${n} asaldır.`) : n < 2n ? T(L, `No, ${n} is not prime: primes start at 2.`, `Hayır, ${n} asal değildir: asal sayılar 2'den başlar.`)
      : T(L, `No, ${n} is not prime.`, `Hayır, ${n} asal değildir.`);
    const steps = fs ? [T(L, `${n} = ${factorsText(fs)}`, `${n} = ${factorsText(fs)}`)] : prime && n < 10n ** 12n ? [T(L, `No prime up to √${n} divides it.`, `√${n} değerine kadar hiçbir asal sayı onu bölmez.`)] : [];
    return reply(ctx, 'prime', { answer: prime ? (L === 'tr' ? 'Evet' : 'Yes') : (L === 'tr' ? 'Hayır' : 'No'), text, steps, confidence: 1, state: qState(A.Q(n)) });
  }

  // prime factorisation and divisors
  const factorCue = /^(?:(?:what is|what are|find|give me|show)\s+)?(?:the\s+)?(?:(prime)\s+)?(factori[sz]ation|factors|divisors|factorise|factorize|factor)\s+(?:of\s+)?(\d+)$/;
  if ((m = s.match(factorCue)) || (m = remap(s.match(/^(\d+)\s+(?:sayisinin\s+|sayisini\s+)?(asal\s+)?(carpanlarina ayir|carpanlarini bul|carpanlari|bolenleri|bolenlerini bul|bolenlerini)$/), (x) => [x[0], x[2] ? 'prime' : '', /bolen/.test(x[3]) || !x[2] ? 'divisors' : 'factorization', x[1]]))) {
    const n = BigInt(m[3]);
    const wantDivisors = /divisors/.test(m[2]) || (m[2] === 'factors' && !m[1]);
    if (n < 2n || n > 10n ** 15n) return null;
    const fs = factorize(n);
    if (!fs) return null;
    if (wantDivisors) {
      let divs = [1n];
      for (const [p, k] of fs) divs = divs.flatMap((d) => Array.from({ length: k + 1 }, (_, i) => d * p ** BigInt(i)));
      divs.sort((a, b) => (a < b ? -1 : 1));
      if (divs.length > 400) return null;
      return reply(ctx, 'number-theory', { answer: divs.join(', '), text: T(L, `The divisors of ${n} are ${divs.join(', ')}.`, `${n} sayısının bölenleri: ${divs.join(', ')}.`),
        steps: [T(L, `${n} has ${divs.length} divisors.`, `${n} sayısının ${divs.length} böleni var.`), `${n} = ${factorsText(fs)}`], confidence: 0.97 });
    }
    const text = `${n} = ${fs.length === 1 && fs[0][1] === 1 ? n + T(L, ' (prime)', ' (asal)') : factorsText(fs)}`;
    return reply(ctx, 'number-theory', { answer: factorsText(fs), text, steps: [], confidence: 0.97, state: qState(A.Q(n)) });
  }

  // Fibonacci
  if ((m = s.match(/^(?:the\s+)?(\d+)(?:st|nd|rd|th)?\s+fibonacci(?:\s+(?:number|sayisi))?$/)) || (m = s.match(/^fibonacci(?:\s+(?:number|sayisi))?\s*(?:of|no)?\s*(\d+)$/)) || (m = s.match(/^(\d+)\s+(?:inci|nci|uncu|uncu)?\s*fibonacci\s*sayisi?$/))) {
    const n = Number(m[1]);
    if (n > 1500) return null;
    let a = 0n, b = 1n;
    for (let i = 0; i < n; i++) [a, b] = [b, a + b];
    return reply(ctx, 'number-theory', { answer: String(a), text: T(L, `F(${n}) = ${a}`, `F(${n}) = ${a}`), steps: [T(L, 'Fibonacci numbers: 0, 1, 1, 2, 3, 5, 8, … each is the sum of the previous two; F(1) = F(2) = 1.', 'Fibonacci sayıları: 0, 1, 1, 2, 3, 5, 8, … her biri önceki ikisinin toplamıdır; F(1) = F(2) = 1.')], confidence: 0.95, state: qState(A.Q(a)) });
  }

  // remainder
  const percentMod = s.match(/^(?:what is\s+)?(\d+)\s*%\s*(\d+)$/);
  if (percentMod || /\b(?:mod|modulo|remainder|kalan\w*)\b/.test(s)) {
    const rest = dropCues((percentMod ? `${percentMod[1]} ${percentMod[2]}` : s).replace(/\b(?:mod|modulo|remainder|divided|division|kalan\w*|bolumunden|bolunce|bolundugunde|bolu|bolunur|bolundugu)\b/g, ' '), new Set([...NT_CUES, 'when', 'divide', 'divides', 'bolumu', 'ten', 'tan', 'den', 'dan', 'gelen', 'kalani', 'olarak', 'e', 'a']));
    if (/^-?\d+\s+-?\d+$/.test(rest.trim())) {
      const [a, b] = ints(rest);
      if (b === 0n) return null;
      const r = ((a % b) + (b < 0n ? -b : b)) % (b < 0n ? -b : b);
      return reply(ctx, 'number-theory', { answer: String(r), text: T(L, `${a} mod ${b} = ${r}`, `${a} mod ${b} = ${r}`), steps: [T(L, `${a} = ${(a - r) / b} × ${b} + ${r}`, `${a} = ${(a - r) / b} × ${b} + ${r}`)], confidence: 0.95, state: qState(A.Q(r)) });
    }
  }

  // even or odd, divisibility
  if ((m = s.match(/^(?:is|are)\s+(-?\d+)\s+(?:an?\s+)?(even|odd)(?:\s+number)?(?:\s+or\s+(?:even|odd))?$/)) || (m = s.match(/^(-?\d+)\s+(tek|cift)\s*m[iu](?:\s+(?:tek|cift)\s*m[iu])?$/)) || (m = s.match(/^(-?\d+)\s+(tek|cift)\s+mi\s+(?:yoksa\s+)?(?:tek|cift)\s*m[iu]$/))) {
    const n = BigInt(m[1]);
    const even = n % 2n === 0n;
    const asked = /even|cift/.test(m[2]);
    const text = L === 'tr' ? `${n} ${even ? 'çift' : 'tek'} sayıdır.` : `${n} is ${even ? 'even' : 'odd'}.`;
    const simple = /^(?:is|are)\s+\S+\s+(?:an?\s+)?(?:even|odd)\s+or\s+/.test(s) || / m[iu] \S+ m[iu]$/.test(s) || /\bmi (?:yoksa )?\S+ m[iu]$/.test(s);
    return reply(ctx, 'number-theory', { answer: even ? (L === 'tr' ? 'çift' : 'even') : (L === 'tr' ? 'tek' : 'odd'), text: simple || asked === even ? text : (L === 'tr' ? `Hayır, ${text}` : `No, ${text}`), steps: [T(L, `${n} ÷ 2 leaves remainder ${A.formatQ(A.Q(((n % 2n) + 2n) % 2n))}.`, `${n} ÷ 2 işleminden kalan ${((n % 2n) + 2n) % 2n}.`)], confidence: 1 });
  }
  if ((m = s.match(/^(?:is\s+)?(\d+)\s+divisible\s+by\s+(\d+)$/)) || (m = s.match(/^(\d+)\s+(\d+)\s+(?:e|a|ye|ya)?\s*bolunur\s*m[iu]$/))) {
    const a = BigInt(m[1]), b = BigInt(m[2]);
    if (b === 0n) return null;
    const yes = a % b === 0n;
    return reply(ctx, 'number-theory', { answer: yes ? T(L, 'Yes', 'Evet') : T(L, 'No', 'Hayır'), text: yes ? T(L, `Yes, ${a} = ${a / b} × ${b}.`, `Evet, ${a} = ${a / b} × ${b}.`) : T(L, `No, ${a} ÷ ${b} leaves remainder ${a % b}.`, `Hayır, ${a} ÷ ${b} işleminden kalan ${a % b}.`), steps: [], confidence: 0.95 });
  }

  // base conversion
  return baseConversion(ctx, s);
}

const BASE_CUES = new Set(['convert', 'change', 'write', 'express', 'what', 'whats', 'is', 'the', 'number', 'in', 'to', 'into', 'as', 'base', 'system', 'from', 'form', 'representation', 'notation', 'sayisini', 'sayisi', 'sayinin', 'cevir', 'yaz', 'kac', 'kactir', 'nedir', 'tabana', 'tabanda', 'tabaninda', 'sisteme', 'sistemde', 'karsiligi', 'olarak', 'ifade', 'et', 'eder', 'a', 'of', 'give', 'me', 'show', 'sayi', 'taban', 'tabani']);
function baseConversion(ctx, s) {
  const { L } = ctx;
  const toks = s.replace(/[?!.,:;]+$/, '').split(/\s+/).filter(Boolean);
  let token = null, bases = [], prefixBase = null, other = false;
  for (const raw of toks) {
    const tk = raw.replace(/[?!.,:;]+$/, '');
    if (BASE_CUES.has(tk)) continue;
    const b = baseOf(tk);
    if (b) { bases.push(b); continue; }
    if (/^0x[0-9a-f]+$/.test(tk)) { token = tk.slice(2); prefixBase = 16; continue; }
    if (/^0b[01]+$/.test(tk)) { token = tk.slice(2); prefixBase = 2; continue; }
    if (/^0o[0-7]+$/.test(tk)) { token = tk.slice(2); prefixBase = 8; continue; }
    if (/^[0-9a-f]+$/.test(tk) && token === null) { token = tk; continue; }
    other = true;
  }
  if (other || token === null || !bases.length || token.length > 64) return null;
  if (/[a-f]/.test(token) && !prefixBase && bases.length < 2 && !(bases.length && bases[0] === 16 && false)) { if (bases.length < 2) return null; }
  let from = prefixBase, to, assumed = false;
  if (bases.length >= 2) [from, to] = prefixBase ? [prefixBase, bases[bases.length - 1]] : [bases[0], bases[1]];
  else {
    to = bases[0];
    if (!from) {
      if (to === 10 && /^[01]{3,}$/.test(token)) { from = 2; assumed = true; }
      else from = 10;
    }
  }
  if (from === to) return null;
  const digits = DIGITS.slice(0, from);
  if (![...token].every((c) => digits.includes(c))) return null;
  let n = 0n;
  for (const c of token) n = n * BigInt(from) + BigInt(digits.indexOf(c));
  const out = toBase(n, to).toUpperCase();
  const lbl = (b) => BASE_LABEL[b][L === 'tr' ? 1 : 0];
  const steps = [];
  if (from !== 10 && token.length <= 12) {
    const terms = [...token].map((c, i) => `${digits.indexOf(c)}×${from}${sup(token.length - 1 - i)}`).join(' + ');
    steps.push(`${token.toUpperCase()}${subscript(from)} = ${terms} = ${n}`);
  }
  if (to !== 10 && n < 10n ** 12n) steps.push(T(L, `Divide ${n} by ${to} repeatedly and read the remainders from the last to the first: ${out}`, `${n} sayısını ${to} ile art arda bölüp kalanları sondan başa okuyun: ${out}`));
  if (assumed) steps.unshift(T(L, `${token} contains only 0 and 1, so it is read as binary.`, `${token} yalnızca 0 ve 1 içerdiği için ikilik sayı olarak okundu.`));
  return reply(ctx, 'base', {
    answer: out, text: `${token.toUpperCase()}${subscript(from)} = ${out}${subscript(to)} (${lbl(from)} → ${lbl(to)})`, steps, confidence: assumed ? 0.85 : 0.97, state: qState(A.Q(n)),
  });
}
const subscript = (b) => String(b).replace(/\d/g, (c) => '₀₁₂₃₄₅₆₇₈₉'[c]);

// ---------------------------------------------------------------- equations

const EQ_CUES = new Set(['solve', 'find', 'calculate', 'compute', 'determine', 'the', 'equation', 'equations', 'roots', 'root', 'solution', 'solutions', 'of', 'what', 'whats', 'is', 'are', 'value', 'if', 'when', 'where', 'given', 'please', 'positive', 'negative', 'larger', 'smaller', 'bigger', 'greater', 'lesser', 'other', 'for', 'in', 'denklemi', 'denklem', 'denklemin', 'denkleminin', 'denklemini', 'coz', 'cozun', 'bul', 'kok', 'koku', 'kokleri', 'koklerini', 'kokunu', 'pozitif', 'negatif', 'buyuk', 'kucuk', 'diger', 'kactir', 'nedir', 'kac', 'eger', 'ise', 'iken', 'icin', 'degeri', 'degerini', 'sistemi', 'system', 'following', 'sistemini', 'sonucu', 'cozumu', 'cozumunu', 'hesapla', 'sayisal', 'verilen', 'asagidaki', 'yukaridaki', 'this', 'that', 'it', 'following']);
const SPLIT_SYSTEM = /\s*;\s*|,\s+(?=[^=]*=)|\s+(?:and|ve|&)\s+(?=[^=]*=)/;

function equationSolver(ctx, state) {
  const { f, L } = ctx;
  if (!f.includes('=')) return null;
  let s = f.replace(/'[a-z]*/g, '').replace(/\b(?:what|whats)\s+(?:is|are)?\s*(?:the\s+value\s+of\s+)?([a-z])\s+(?:if|when|where|given)\b/, ' ').replace(/\b(?:solve|find|determine|calculate)\s+for\s+[a-z]\b/g, ' ').replace(/\b([a-z])\s+(?:kactir|kac|nedir)\b/g, ' ').replace(/\b(?:for|in|icin)\s+[a-z]\b/g, ' ');
  const qual = /\bpositive\b|\bpozitif\b/.test(f) ? 'positive' : /\bnegative\b|\bnegatif\b/.test(f) ? 'negative' : /\b(?:larger|bigger|greater|larger)\b|\bbuyuk\b/.test(f) ? 'larger' : /\b(?:smaller|lesser)\b|\bkucuk\b/.test(f) ? 'smaller' : null;
  s = dropCues(s.replace(/[:]/g, ' '), EQ_CUES).replace(/\s+/g, ' ').trim().replace(/[?!.,;]+$/, '');
  const parts = s.split(SPLIT_SYSTEM).map((x) => x.trim()).filter(Boolean);
  if (!parts.length || parts.length > 2 || parts.some((p) => (p.match(/=/g) ?? []).length !== 1)) return null;
  const sides = parts.map((p) => p.split('=').map((x) => parseNode(x.trim(), L)));
  if (parts.length === 1 && sides[0].every((n) => n.t === 'n' || n.t === 'v' || n.t === 'c')) return null;
  const diffs = sides.map(([l, r]) => A.simplify({ t: 'add', a: [l, { t: 'mul', a: [A.parse('-1'), r] }] }));
  const shown = sides.map(([l, r]) => `${A.show(l, { lang: L })} = ${A.show(r, { lang: L })}`);
  const vars = new Set();
  sides.flat().forEach((n) => A.variablesOf(n, vars));
  if (parts.length === 2) return linearSystem(ctx, diffs, shown, vars);
  if (vars.size !== 1) return null;
  const v = [...vars][0];
  return singleEquation(ctx, sides[0], diffs[0], shown[0], v, qual, state);
}

function singleEquation(ctx, [lhs, rhs], diff, shown, v, qual) {
  const { L } = ctx;
  const p = A.toPoly(diff, v);
  if (!p) return null;
  const deg = p.length - 1;
  const rawL = A.toPoly(lhs, v), rawR = A.toPoly(rhs, v);
  const qx = (q) => A.show(A.simplify({ t: 'n', ...q }), { lang: L });
  if (deg === 0) {
    const identity = p[0].n === 0n;
    return reply(ctx, 'equation', {
      answer: identity ? T(L, 'all real numbers', 'her gerçek sayı') : T(L, 'no solution', 'çözüm yok'),
      text: identity ? T(L, `Every value of ${v} works.`, `${v} her değer için sağlanır.`) : T(L, 'No solution.', 'Çözüm yok.'),
      steps: [T(L, `Both sides reduce to ${identity ? '0 = 0' : `${qx(p[0])} = 0`}.`, `İki taraf ${identity ? '0 = 0' : `${qx(p[0])} = 0`} biçimine iner.`)], expression: shown, confidence: 0.95,
    });
  }
  const roots = realRoots(p, v, L);
  if (!roots) return null;
  const steps = [];
  if (deg === 1 && rawL && rawR) {
    const a = A.qadd(rawL[1] ?? A.Q(0n), A.qneg(rawR[1] ?? A.Q(0n)));
    const c = A.qadd(rawR[0] ?? A.Q(0n), A.qneg(rawL[0] ?? A.Q(0n)));
    const ax = A.show(A.simplify({ t: 'mul', a: [{ t: 'n', ...a }, { t: 'v', name: v }] }), { lang: L });
    steps.push(T(L, `Collect ${v} on the left and numbers on the right: ${ax} = ${qx(c)}`, `${v} terimlerini sola, sayıları sağa toplayın: ${ax} = ${qx(c)}`));
    if (!(a.n === 1n && a.d === 1n)) steps.push(T(L, `Divide both sides by ${qx(a)}: ${v} = ${qx(roots.list[0].q)}`, `İki tarafı ${qx(a)} sayısına bölün: ${v} = ${qx(roots.list[0].q)}`));
  } else steps.push(...roots.steps);
  let picked = roots.list;
  let head;
  if (qual && roots.list.length) {
    const byQual = { positive: roots.list.filter((r) => r.value > 0), negative: roots.list.filter((r) => r.value < 0), larger: [roots.list.at(-1)], smaller: [roots.list[0]] }[qual];
    if (!byQual.length) {
      return reply(ctx, 'equation', { answer: T(L, 'none', 'yok'), text: T(L, `There is no ${qual} root.`, `${qual === 'positive' ? 'Pozitif' : 'Negatif'} kök yok.`), steps: [...steps, T(L, `The roots are ${listRoots(roots.list, v, L, 'and')}.`, `Kökler: ${listRoots(roots.list, v, L, 'and')}.`)], expression: shown, confidence: 0.95 });
    }
    picked = byQual;
    if (roots.list.length > picked.length) steps.push(T(L, `All roots: ${listRoots(roots.list, v, L, 'and')}.`, `Tüm kökler: ${listRoots(roots.list, v, L, 'and')}.`));
  }
  head = roots.list.length ? listRoots(picked, v, L, 'or') : T(L, 'No real roots.', 'Gerçek kök yok.');
  const decimals = picked.filter((r) => r.q === null).map((r) => `${v} ≈ ${A.formatFloat(r.value, L, 6)}`);
  if (decimals.length) steps.push(decimals.join(T(L, ' and ', ' ve ')));
  return reply(ctx, 'equation', {
    answer: roots.list.length ? picked.map((r) => r.text).join(', ') : T(L, 'no real roots', 'gerçek kök yok'), text: head, steps, expression: shown, confidence: 1,
    state: { variable: v, roots: roots.list.map((r) => ({ text: r.text, value: r.value })), picked: picked.map((r) => r.text) },
  });
}
const listRoots = (roots, v, L, joiner) => roots.map((r) => `${v} = ${r.text}${r.double ? T(L, ' (double root)', ' (çift kök)') : ''}`).join(joiner === 'or' ? T(L, ' or ', ' veya ') : T(L, ' and ', ' ve '));

// Real roots of a polynomial with rational coefficients: rational roots by the rational root test, then a quadratic.
function realRoots(p, v, L) {
  const lcm = p.reduce((m, c) => (m / A.gcdB(m, c.d)) * c.d, 1n);
  let ints = p.map((c) => (c.n * lcm) / c.d);
  const g = ints.reduce((a, b) => A.gcdB(a, b), 0n);
  if (g > 1n) ints = ints.map((c) => c / g);
  if (ints.at(-1) < 0n) ints = ints.map((c) => -c);
  let poly = ints.map((c) => A.Q(c));
  const found = [];
  const steps = [];
  const qx = (q) => A.show({ t: 'n', ...q });
  let zeros = 0;
  while (poly.length > 1 && poly[0].n === 0n) { poly = poly.slice(1); zeros++; }
  if (zeros) found.push({ q: A.Q(0n), mult: zeros });
  while (poly.length > 3) {
    const root = rationalRoot(poly);
    if (!root) return null;
    const [quo] = A.polyDivmod(poly, [A.qneg(root), A.Q(1n)]);
    const last = found.find((r) => A.qcmp(r.q, root) === 0);
    if (last) last.mult++;
    else found.push({ q: root, mult: 1 });
    poly = quo;
    steps.push(T(L, `${v} = ${qx(root)} is a root; divide it out.`, `${v} = ${qx(root)} bir köktür; polinomu ona bölün.`));
  }
  const nodes = [];
  if (ints.length > 3) steps.unshift(T(L, `Standard form: ${A.show(A.polyNode(p, v), { lang: L })} = 0`, `Standart biçim: ${A.show(A.polyNode(p, v), { lang: L })} = 0`));
  if (poly.length === 3) {
    const [c, b, a] = poly.map((x) => x.n);
    const D = b * b - 4n * a * c;
    steps.push(T(L, `${ints.length > 3 ? 'Remaining quadratic' : 'Standard form'}: ${A.show(A.polyNode(poly, v), { lang: L })} = 0`, `${ints.length > 3 ? 'Kalan ikinci derece denklem' : 'Standart biçim'}: ${A.show(A.polyNode(poly, v), { lang: L })} = 0`),
      T(L, `Discriminant: b² − 4ac = ${par(b)}² − 4·${par(a)}·${par(c)} = ${D}`, `Diskriminant: b² − 4ac = ${par(b)}² − 4·${par(a)}·${par(c)} = ${D}`));
    if (D < 0n) { steps.push(T(L, 'The discriminant is negative, so there are no real roots.', 'Diskriminant negatif olduğu için gerçek kök yoktur.')); if (!found.length) return { list: [], steps }; }
    else {
      const [s, r] = A.sqrtParts(D);
      if (r === 1n) {
        const x1 = A.Q(-b - s, 2n * a), x2 = A.Q(-b + s, 2n * a);
        steps.push(T(L, `x = (−b ± √D) / 2a = (${-b} ± ${s}) / ${2n * a}`, `x = (−b ± √D) / 2a = (${-b} ± ${s}) / ${2n * a}`));
        nodes.push({ q: x1, mult: 1 });
        if (s !== 0n) nodes.push({ q: x2, mult: 1 }); else nodes[0].mult = 2;
      } else {
        const gg = [b < 0n ? -b : b, s, 2n * a].reduce(A.gcdB);
        const [bb, ss, aa] = [-b / gg, s / gg, (2n * a) / gg];
        const radical = A.show(A.simplify({ t: 'mul', a: [A.parse(String(ss)), { t: 'pow', b: A.parse(String(r)), e: A.parse('1/2') }] }));
        const mk = (sign) => `${aa === 1n ? '' : '('}${bb === 0n ? '' : bb}${sign === 1 ? (bb === 0n ? '' : ' + ') : bb === 0n ? '−' : ' − '}${radical}${aa === 1n ? '' : `)/${aa}`}`;
        const sd = Math.sqrt(Number(D)), qq = -(Number(b) + Math.sign(Number(b) || 1) * sd) / 2;
        const pair = [qq / Number(a), Number(c) / qq].sort((x, y) => x - y);
        const val = (sign) => pair[sign < 0 ? 0 : 1];
        steps.push(T(L, `x = (−b ± √D) / 2a = (${-b} ± √${D}) / ${2n * a}`, `x = (−b ± √D) / 2a = (${-b} ± √${D}) / ${2n * a}`));
        nodes.push({ q: null, text: mk(-1), value: val(-1), mult: 1 }, { q: null, text: mk(1), value: val(1), mult: 1 });
      }
    }
  } else if (poly.length === 2) nodes.push({ q: A.qneg(A.qmul(poly[0], A.qinv(poly[1]))), mult: 1 });
  for (const n of nodes) {
    const dup = n.q && found.find((r) => A.qcmp(r.q, n.q) === 0);
    if (dup) dup.mult += n.mult;
    else found.push(n);
  }
  const list = found.map((r) => ({ q: r.q, value: r.q ? A.qNum(r.q) : r.value, text: r.q ? A.formatQ(r.q, L) : r.text, double: r.mult > 1 && r.mult === 2 })).sort((x, y) => x.value - y.value);
  return { list, steps };
}
function rationalRoot(poly) {
  const divisors = (n) => {
    n = n < 0n ? -n : n;
    if (n > 10n ** 10n) return null;
    const out = [];
    for (let i = 1n; i * i <= n; i++) if (n % i === 0n) out.push(i, n / i);
    return out;
  };
  const dc = divisors(poly[0].n), da = divisors(poly.at(-1).n);
  if (!dc || !da) return null;
  for (const p of dc) for (const q of da) for (const sign of [1n, -1n]) {
    const cand = A.Q(sign * p, q);
    if (A.polyEval(poly, cand).n === 0n) return cand;
  }
  return null;
}

function linearSystem(ctx, diffs, shown, vars) {
  const { L } = ctx;
  if (vars.size !== 2) return null;
  const [v1, v2] = [...vars].sort();
  const lin = diffs.map((d) => A.toLinear(d));
  if (lin.some((x) => !x)) return null;
  const co = (l, v) => l.coef[v] ?? A.Q(0n);
  const [a1, b1, a2, b2] = [co(lin[0], v1), co(lin[0], v2), co(lin[1], v1), co(lin[1], v2)];
  const [c1, c2] = [A.qneg(lin[0].k), A.qneg(lin[1].k)];
  const mul = A.qmul, sub = (x, y) => A.qadd(x, A.qneg(y));
  const D = sub(mul(a1, b2), mul(a2, b1));
  const f = (q) => A.show({ t: 'n', ...q }, { lang: L });
  const expression = shown.join(', ');
  if (D.n === 0n) {
    const consistent = A.qcmp(mul(a1, c2), mul(a2, c1)) === 0 && A.qcmp(mul(b1, c2), mul(b2, c1)) === 0 && !(a1.n === 0n && b1.n === 0n && c1.n !== 0n);
    return reply(ctx, 'system', { answer: consistent ? T(L, 'infinitely many solutions', 'sonsuz çözüm') : T(L, 'no solution', 'çözüm yok'), text: consistent ? T(L, 'The equations describe the same line: infinitely many solutions.', 'Denklemler aynı doğruyu verir: sonsuz çözüm var.') : T(L, 'No solution: the lines are parallel.', 'Çözüm yok: doğrular paraleldir.'), steps: [`D = ${f(a1)}·${f(b2)} − ${f(a2)}·${f(b1)} = 0`], expression, confidence: 0.95 });
  }
  const Dx = sub(mul(c1, b2), mul(c2, b1)), Dy = sub(mul(a1, c2), mul(a2, c1));
  const x = mul(Dx, A.qinv(D)), y = mul(Dy, A.qinv(D));
  const steps = [
    T(L, `Determinant: D = ${par(f(a1))}·${par(f(b2))} − ${par(f(a2))}·${par(f(b1))} = ${f(D)}`, `Determinant: D = ${par(f(a1))}·${par(f(b2))} − ${par(f(a2))}·${par(f(b1))} = ${f(D)}`),
    `${v1} = D${v1}/D = ${par(f(Dx))}/${par(f(D))} = ${f(x)}`,
    `${v2} = D${v2}/D = ${par(f(Dy))}/${par(f(D))} = ${f(y)}`,
  ];
  return reply(ctx, 'system', { answer: `${v1} = ${A.formatQ(x, L)}, ${v2} = ${A.formatQ(y, L)}`, text: `${v1} = ${A.formatQ(x, L)}, ${v2} = ${A.formatQ(y, L)}`, steps, expression, confidence: 1 });
}

// ---------------------------------------------------------------- calculus

const CALC_CUES = new Set(['derivative', 'derivatives', 'differentiate', 'find', 'calculate', 'compute', 'what', 'whats', 'is', 'the', 'of', 'give', 'me', 'please', 'first', 'second', 'third', 'integral', 'integrate', 'antiderivative', 'indefinite', 'definite', 'with', 'respect', 'to', 'wrt', 'turevi', 'turevini', 'turev', 'al', 'bul', 'hesapla', 'nedir', 'kactir', 'fonksiyonunun', 'fonksiyonun', 'fonksiyonu', 'ifadesinin', 'ifadesi', 'ikinci', 'birinci', 'integrali', 'integralini', 'belirsiz', 'belirli', 'kac', 'cevabi', 'icin', 'ucuncu', 'turevinin', 'alin']);
const PRIME_WORD = { first: 1, second: 2, third: 3, birinci: 1, ikinci: 2, ucuncu: 3 };
const constantNode = (s, L) => {
  const n = parseNode(s, L);
  if (A.variablesOf(n).size) throw new A.AlgebraError('not constant');
  return n;
};

function takeExpr(s, start) {
  let depth = 0, end = start;
  for (; end < s.length; end++) {
    const c = s[end];
    if (c === '(') depth++;
    else if (c === ')') { if (--depth < 0) break; }
    else if (depth === 0 && (c === ',' || c === ';')) break;
    else if (depth === 0 && /\s/.test(c) && /^\s+(?:find|calculate|compute|what|evaluate|determine|bul|hesapla|kac|nedir|then|and|ve|if|when|for|at|iken|icin|ise|where|turev|slope|egri\w*|noktas\w*|curve|point|[a-z]\s*=)(?![\w^])/.test(s.slice(end))) break;
  }
  return s.slice(start, end).trim();
}

// Function definitions and calls in one message: "f(x) = x(x+2)", "f'(3)", "f(2)"
function functionDefinition(f) {
  const m = f.match(/\b([fgh])\s*\(\s*([a-z])\s*\)\s*=\s*/) || f.match(/\b(y)\s*=\s*/);
  if (!m) return null;
  const start = m.index + m[0].length;
  const v = m[2] ?? 'x';
  return { name: m[1] === 'y' ? null : m[1], v, src: takeExpr(f, start), at: m.index, end: start };
}

function calculus(ctx, state) {
  const { f, L } = ctx;
  const s = f.replace(/\s+/g, ' ').replace(/'(?=\s*\()/g, "'").trim();

  // integral
  let m;
  const integralCue = /\b(integral|integrate|integrali|integralini|antiderivative)\b|∫/.test(s);
  if (integralCue) return integralSolver(ctx, s);

  // limits
  if (/\b(limit|limiti|lim)\b/.test(s)) return limitSolver(ctx, s);

  // tangent / slope
  if (/\b(tangent|tegent\w*|teget\w*)\b/.test(s) || /\bslope\b|\begim\w*/.test(s) && /\bat\b|noktasinda/.test(s) && !/f'\s*\(/.test(s)) {
    const r = tangentSolver(ctx, s);
    if (r) return r;
  }

  // f'(a), f''(x), f(a) with a definition
  const def = functionDefinition(s);
  if (def) {
    const rest = s.slice(0, def.at) + ' ' + s.slice(def.end + def.src.length);
    const call = rest.match(/\b([fgh])('{1,3})\s*\(\s*([^()]*(?:\([^()]*\)[^()]*)*?)\s*\)/);
    const plain = !call && rest.match(/\b([fgh])\s*\(\s*([^()=]+?)\s*\)/);
    if (call || plain) {
      const node = parseNode(def.src, L);
      const primes = call ? call[2].length : 0;
      const arg = (call ? call[3] : plain[2]).trim();
      return pointResult(ctx, node, def.v, arg, primes, def.name ?? 'f', def.src);
    }
    return null;
  }

  // derivative of ...
  const d = derivativeRequest(s);
  if (d) return derivativeSolver(ctx, d);

  // evaluate an expression at a point
  if ((m = s.match(/^(?:evaluate|calculate|compute|find|what is|whats)\s+(?:the\s+value\s+of\s+)?(.+?)\s+(?:at|when|for|if)\s+([a-z])\s*=\s*(\S+)$/))) {
    const node = parseNode(m[1], L);
    return pointResult(ctx, node, m[2], m[3], 0, null, m[1]);
  }
  if (state?.source === 'solve' && state.expr) return null;
  return null;
}

function derivativeRequest(s) {
  const strip = (x) => x.replace(/'[a-z]*(?=\s|$)/g, '');
  let m;
  let order = 1;
  let body = null;
  if ((m = s.match(/^(?:(?:what is|what's|find|calculate|compute|give me|determine)\s+)?(?:the\s+)?(?:(first|second|third)\s+)?derivative\s+(?:of\s+)?(.+)$/))) { if (m[1]) order = PRIME_WORD[m[1]]; body = m[2]; }
  else if ((m = s.match(/^(?:differentiate|differentiating)\s+(.+)$/))) body = m[1];
  else if ((m = s.match(/^d\s*(?:y|f)?\s*\/\s*d([a-z])\s*(?:of\s+)?(.+)$/))) body = m[2];
  else if (/\bturev\w*\b/.test(s)) {
    const t = strip(s);
    if (/\b(ikinci)\b/.test(t)) order = 2;
    else if (/\bucuncu\b/.test(t)) order = 3;
    body = dropCues(t, CALC_CUES).replace(/\b(?:x|y)\s*=\s*\S+\s*(?:noktasinda\w*|nokta\w*)?/, (mm) => mm).trim();
  }
  if (body === null) return null;
  body = strip(body).replace(/\s*\bwith respect to\s+[a-z]\b/, '').replace(/\s*\bw\.?r\.?t\.?\s+[a-z]\b/, '').trim();
  let at = null;
  const atM = body.match(/^(.*?)\s*(?:\bat\b|\bwhen\b|\bfor\b)\s*(?:the point\s+)?(?:([a-z])\s*=\s*)?(-?[\w./^()+*]+(?:\s*[/^*]\s*[\w.]+)?)$/) ||
    body.match(/^(.*?)\s*(?:([a-z])\s*=\s*)(\S+)\s*(?:noktasinda\w*|iken)\s*$/) || body.match(/^(.*?)\s*(?:iken|noktasinda\w*)\s*(?:([a-z])\s*=\s*)?(\S+)$/);
  if (atM && atM[3]) { body = atM[1].trim(); at = atM[3]; }
  body = dropCues(body, CALC_CUES).replace(/^[:\s]+|[:\s]+$/g, '');
  body = body.replace(/^(?:y|f\s*\(\s*x\s*\))\s*=\s*/, '');
  if (!body) return null;
  return { body, order, at };
}

function derivativeSolver(ctx, { body, order, at }) {
  const { L } = ctx;
  const node = parseNode(body, L);
  const vars = A.variablesOf(node);
  if (vars.size > 1) return null;
  const v = vars.size ? [...vars][0] : 'x';
  if (at !== null) return pointResult(ctx, node, v, at, order, null, body);
  const d = A.derivative(node, v, order);
  const decimals = /\d[.,]\d/.test(body);
  const txt = A.show(d, { lang: L, decimals });
  const ord = order === 1 ? '' : order === 2 ? T(L, 'second ', 'ikinci ') : T(L, 'third ', 'üçüncü ');
  const steps = derivativeSteps(node, v, L, decimals);
  if (order > 1) steps.push(T(L, `Differentiate ${order} times.`, `Türev ${order} kez alınır.`));
  const src = A.show(node, { lang: L, decimals });
  return reply(ctx, 'derivative', {
    answer: txt, text: L === 'tr' ? `${order === 1 ? 'Türevi' : ord.trim().replace(/^./, (c) => c.toUpperCase()) + ' türevi'} ${txt}.` : `The ${ord}derivative is ${txt}.`,
    steps, expression: `d/d${v} ${src}`, confidence: 1, state: { expr: body, variable: v, mode: 'derivative', order },
  });
}
function derivativeSteps(node, v, L, decimals) {
  const steps = [];
  const rules = [];
  let sawPower = false, sawProduct = false, sawQuotient = false, sawChain = false;
  const walk = (n) => {
    if (n.t === 'mul') {
      const varying = n.a.filter((x) => A.hasVar(x, v));
      const isDen = (x) => x.t === 'pow' && x.e.t === 'n' && x.e.d === 1n && x.e.n < 0n && A.hasVar(x.b, v);
      if (n.a.some(isDen)) {
        sawQuotient = true;
        n.a.forEach((x) => (isDen(x) ? walk(x.b) : walk(x)));
        return;
      }
      if (varying.length > 1) sawProduct = true;
    }
    if (n.t === 'pow' && A.hasVar(n.b, v) && !A.hasVar(n.e, v)) { sawPower = true; if (n.b.t !== 'v') sawChain = true; }
    if (n.t === 'fn' && n.arg.t !== 'v') sawChain = true;
    if (n.t === 'add' || n.t === 'mul') n.a.forEach(walk);
    else if (n.t === 'pow') [n.b, n.e].forEach(walk);
    else if (n.t === 'fn') walk(n.arg);
  };
  walk(node);
  if (node.t === 'add' && node.a.length > 1) rules.push(T(L, 'Differentiate term by term.', 'Her terimin türevini ayrı ayrı alın.'));
  if (sawPower) rules.push(T(L, 'Power rule: d/dx xⁿ = n·xⁿ⁻¹.', 'Kuvvet kuralı: d/dx xⁿ = n·xⁿ⁻¹.'));
  if (sawProduct) rules.push(T(L, 'Product rule: (uv)′ = u′v + uv′.', 'Çarpım kuralı: (uv)′ = u′v + uv′.'));
  if (sawQuotient) rules.push(T(L, 'Quotient rule: (u/v)′ = (u′v − uv′)/v².', 'Bölüm kuralı: (u/v)′ = (u′v − uv′)/v².'));
  if (sawChain) rules.push(T(L, 'Chain rule: (f(g(x)))′ = f′(g(x))·g′(x).', 'Zincir kuralı: (f(g(x)))′ = f′(g(x))·g′(x).'));
  steps.push(...rules);
  if (node.t === 'add' && node.a.length <= 6) {
    for (const t of node.a) steps.push(`(${A.show(t, { lang: L, decimals })})′ = ${A.show(A.derivative(t, v), { lang: L, decimals })}`);
  }
  return steps;
}

// Derivative or value at a point; shared by the direct questions and the follow-ups.
function pointResult(ctx, node, v, argSrc, primes, name, bodySrc) {
  const { L } = ctx;
  const fname = name ?? 'f';
  const prime = '′'.repeat(primes);
  const decimals = /\d[.,]\d/.test(bodySrc ?? '');
  const arg = parseNode(argSrc.replace(/\)\s*$/, '').replace(/^\(\s*/, ''), L);
  if (A.variablesOf(arg).size) {
    if (arg.t === 'v' && arg.name === v && primes > 0) {
      const d = A.derivative(node, v, primes);
      const txt = A.show(d, { lang: L, decimals });
      return reply(ctx, 'derivative', { answer: txt, text: `${fname}${prime}(${v}) = ${txt}`, steps: derivativeSteps(node, v, L, decimals), expression: `${fname}(${v}) = ${A.show(node, { lang: L, decimals })}`, confidence: 1, state: { expr: bodySrc, variable: v, mode: 'derivative', order: primes } });
    }
    return null;
  }
  const target = primes ? A.derivative(node, v, primes) : node;
  const value = pointValue(target, v, arg);
  if (!value) return null;
  const shownArg = A.show(arg, { lang: L });
  const exact = value.t === 'n';
  const val = valueText(value, L);
  if (!val) return null;
  const eq = exact || A.decimalOf(value) !== null || value.t !== 'n' ? '=' : '=';
  const steps = [];
  if (primes) steps.push(`${fname}${'′'.repeat(primes)}(${v}) = ${A.show(target, { lang: L, decimals })}`);
  else steps.push(`${fname}(${v}) = ${A.show(node, { lang: L, decimals })}`);
  steps.push(T(L, `Substitute ${v} = ${shownArg}: ${val}`, `${v} = ${shownArg} yazın: ${val}`));
  return reply(ctx, primes ? 'derivative' : 'evaluation', {
    answer: plainValue(value, L), text: `${fname}${prime}(${shownArg}) ${eq} ${val}`, steps, expression: `${fname}(${v}) = ${A.show(node, { lang: L, decimals })}`,
    confidence: 1, state: { expr: bodySrc, variable: v, mode: primes ? 'derivative' : 'value', order: primes, ...(value.t === 'n' ? qState(value) : {}) },
  });
}
function pointValue(target, v, arg) {
  try {
    const exact = A.evalExact(target, { [v]: arg });
    if (exact) return exact;
  } catch (e) {
    if (!(e instanceof A.AlgebraError)) throw e;
  }
  const x = A.evalNum(target, { [v]: A.evalNum(arg) });
  if (!Number.isFinite(x)) return null;
  const sub = A.simplify(A.substitute(target, v, arg));
  return sub.t === 'n' || !Number.isFinite(A.evalNum(sub)) ? A.simplify({ t: 'mul', a: [sub] }) : sub;
}

function tangentSolver(ctx, s) {
  const { L } = ctx;
  const t = s.replace(/'[a-z]*/g, '');
  let curve = null, v = 'x';
  const def = functionDefinition(t);
  if (def) { curve = def.src; v = def.v; }
  let at = t.match(/(?:\bat\b|\bwhen\b)\s*(?:the point\s*)?(?:[a-z]\s*=\s*)?(-?[\w./^]+)\s*$/) || t.match(/\b([a-z])\s*=\s*(-?[\w./^]+)\s*(?:noktasinda\w*|noktasi\w*)/) || t.match(/(?:\bat\b)\s*(?:the point\s*)?\(?\s*(-?[\w./^]+)\s*[,)]/);
  let a = at ? at[at.length - 1] : null;
  if (!curve) {
    const m = t.match(/(?:to|of|for)\s+(?:the\s+(?:curve|graph|function)\s+)?(?:y\s*=\s*)?(.+?)\s+(?:at|when)\b/);
    if (m) curve = m[1];
  }
  if (!curve || a === null) return null;
  curve = dropCues(curve, new Set(['curve', 'graph', 'function', 'line', 'the', 'of', 'to', 'tangent', 'slope', 'equation', 'gradient'])).replace(/^(?:y|f\(x\))\s*=\s*/, '').trim();
  const node = parseNode(curve, L);
  const vars = A.variablesOf(node);
  if (vars.size !== 1) return null;
  v = [...vars][0];
  const arg = constantNode(a, L);
  const d = A.derivative(node, v);
  const slope = pointValue(d, v, arg), y0 = pointValue(node, v, arg);
  if (!slope || !y0) return null;
  const wantLine = /\bequation\b|\bdenklem\w*|\bline\b|\bdogru\w*/.test(t) && !/\bslope\b|\begim\b/.test(t.split(/equation|denklem/)[0] ?? '');
  const shownArg = A.show(arg, { lang: L });
  const steps = [T(L, `${v} = ${shownArg}: y = ${valueText(y0, L)}`, `${v} = ${shownArg} için y = ${valueText(y0, L)}`), `${A.show(A.derivative(node, v), { lang: L })}` && T(L, `The slope is f′(${shownArg}) = ${valueText(slope, L)}`, `Eğim f′(${shownArg}) = ${valueText(slope, L)}`)];
  let line = null;
  if (slope.t === 'n' && y0.t === 'n' && arg.t === 'n') {
    const b = A.qadd(y0, A.qneg(A.qmul(slope, arg)));
    line = A.simplify({ t: 'add', a: [{ t: 'mul', a: [slope, { t: 'v', name: v }] }, { t: 'n', ...b }] });
    steps.push(`y − ${A.formatQ(y0, L)} = ${A.formatQ(slope, L)}(${v} − ${A.formatQ(arg, L)})`.replace('− -', '+ '), `y = ${A.show(line, { lang: L })}`);
  }
  const lineText = line ? `y = ${A.show(line, { lang: L })}` : null;
  const slopeVal = valueText(slope, L);
  if (!slopeVal) return null;
  const head = wantLine && lineText ? T(L, `The tangent line is ${lineText}.`, `Teğet doğrusu ${lineText}.`) : T(L, `The slope is ${slopeVal}.`, `Eğim ${slopeVal}.`);
  return reply(ctx, 'derivative', { answer: wantLine && lineText ? lineText : plainValue(slope, L), text: wantLine && lineText ? head : head + (lineText ? '' : ''), steps: wantLine || !lineText ? steps : steps, expression: `y = ${A.show(node, { lang: L })}`, confidence: 1, state: { expr: curve, variable: v, mode: 'derivative', order: 1 } });
}

function integralSolver(ctx, s) {
  const { L } = ctx;
  let t = s;
  let lo = null, hi = null, m;
  if ((m = t.match(/∫\s*_\s*\(?(-?[\w./]+)\)?\s*\^\s*\(?(-?[\w./]+)\)?\s*(.+)$/))) { lo = m[1]; hi = m[2]; t = m[3]; }
  else if ((m = t.match(/\b(?:from|between)\s+(-?[\w./]+)\s+(?:to|and)\s+(-?[\w./]+)/))) { lo = m[1]; hi = m[2]; t = t.replace(m[0], ' '); }
  else if ((m = t.match(/(-?[\w./]+)'?\s*(?:den|dan|ten|tan)\s+(-?[\w./]+)'?\s*(?:e|a|ye|ya)?\s+kadar/)) || (m = t.match(/(-?[\w./]+)\s+(-?[\w./]+)\s+arasi/))) { lo = m[1]; hi = m[2]; t = t.replace(m[0], ' '); }
  else if ((m = t.match(/\[\s*(-?[\w./]+)\s*,\s*(-?[\w./]+)\s*\]/))) { lo = m[1]; hi = m[2]; t = t.replace(m[0], ' '); }
  const varM = t.match(/\bd([a-z])\s*$/) || t.match(/\bd([a-z])\b/);
  let dv = varM ? varM[1] : null;
  t = t.replace(/'[a-z]*(?=\s|$)/g, ' ').replace(/∫/g, ' ').replace(/\bd([a-z])\b/, ' ');
  const body = dropCues(t.replace(/[:]/g, ' '), CALC_CUES).replace(/\s+/g, ' ').trim().replace(/^(?:of|the)\s+/, '');
  if (!body) return null;
  const node = parseNode(body, L);
  const vars = A.variablesOf(node);
  const v = dv ?? [...vars][0] ?? 'x';
  if (vars.size > 1 || (vars.size === 1 && !vars.has(v))) return null;
  const src = A.show(node, { lang: L });
  const F = A.antiderivative(node, v);
  const Ft = F ? A.tidy(F) : null;
  if (lo === null) {
    if (!Ft) return null;
    const txt = `${A.show(Ft, { lang: L })} + C`;
    return reply(ctx, 'integral', { answer: txt, text: T(L, `The integral is ${txt}.`, `İntegrali ${txt}.`), steps: [T(L, 'Integrate term by term; for xⁿ add 1 to the power and divide by it: xⁿ⁺¹/(n + 1).', 'Terim terim integral alın; xⁿ için kuvvete 1 ekleyip ona bölün: xⁿ⁺¹/(n + 1).'), T(L, 'Add the constant of integration C.', 'İntegral sabiti C eklenir.')], expression: `∫ ${src} d${v}`, confidence: 1, state: { expr: body, variable: v, mode: 'integral' } });
  }
  const a = constantNode(lo, L), b = constantNode(hi, L);
  const an = A.evalNum(a), bn = A.evalNum(b);
  if (!Number.isFinite(an) || !Number.isFinite(bn)) return null;
  const g = A.compile(node);
  // A pole or a jump inside the interval makes the antiderivative formula wrong: refuse when the integrand blows up.
  for (let i = 0; i <= 2000; i++) {
    const y = g({ [v]: an + ((bn - an) * i) / 2000 });
    if (!Number.isFinite(y) || Math.abs(y) > 1e7) return null;
  }
  const expr = `∫ ${src} d${v}, ${v} = ${A.show(a, { lang: L })} … ${A.show(b, { lang: L })}`;
  if (Ft) {
    const fa = pointValue(Ft, v, a), fb = pointValue(Ft, v, b);
    if (fa && fb) {
      const diff = A.simplify({ t: 'add', a: [fb, { t: 'mul', a: [A.parse('-1'), fa] }] });
      const val = valueText(diff, L);
      if (val) {
        return reply(ctx, 'integral', {
          answer: plainValue(diff, L), text: T(L, `The integral from ${A.show(a, { lang: L })} to ${A.show(b, { lang: L })} is ${val}.`, `${A.show(a, { lang: L })}'dan ${A.show(b, { lang: L })}'ye integral ${val}.`),
          steps: [`F(${v}) = ${A.show(Ft, { lang: L })}`, `F(${A.show(b, { lang: L })}) − F(${A.show(a, { lang: L })}) = ${valueText(fb, L)} − ${valueText(fa, L).replace(/^-/, '(-') + (valueText(fa, L).startsWith('-') ? ')' : '')} = ${val}`], expression: expr, confidence: 1, state: diff.t === 'n' ? qState(diff) : {},
        });
      }
    }
  }
  // Simpson's rule
  const n = 1000;
  const h = (bn - an) / n;
  let sum = 0;
  for (let i = 0; i <= n; i++) {
    const y = g({ [v]: an + i * h });
    if (!Number.isFinite(y)) return null;
    sum += y * (i === 0 || i === n ? 1 : i % 2 ? 4 : 2);
  }
  const value = (sum * h) / 3;
  const txt = A.formatFloat(value, L, 8);
  return reply(ctx, 'integral', {
    answer: '≈ ' + txt, text: T(L, `The integral from ${A.show(a, { lang: L })} to ${A.show(b, { lang: L })} is approximately ${txt}.`, `${A.show(a, { lang: L })}'dan ${A.show(b, { lang: L })}'ye integral yaklaşık ${txt}.`),
    steps: [T(L, `No simple antiderivative is used here, so the value is approximate: Simpson's rule with ${n} intervals.`, `Basit bir ters türev kullanılmadığı için değer yaklaşıktır: ${n} aralıklı Simpson kuralı.`)], expression: expr, confidence: 0.95, state: { number: null },
  });
}

function limitSolver(ctx, s) {
  const { L } = ctx;
  let t = s.replace(/'[a-z]*(?=\s|$)/g, ' ').replace(/→|->|\\to/g, ' -> ').replace(/\binfinity\b|\binf\b|∞|\bsonsuz\b/g, ' inf ');
  const m = t.match(/\b([a-z])\s*(?:->|approaches|tends to|goes to)\s*(-?\s*(?:inf|[\w./^()+-]+?))\s*(\+|-)?(?=\s|$)/) ||
    remap(t.match(/\b([a-z])\s+(-?\s*(?:inf|[\w./^]+))\s*(?:giderken|yaklasirken|iken)(?=\s|$)/), (x) => [x[0], x[1], x[2], undefined]) ||
    t.match(/\blim(?:it)?\s*_?\s*\(?\s*([a-z])\s*(?:->)\s*(-?\s*(?:inf|[\w./^]+))\s*(\+|-)?\s*\)?/);
  if (!m) return null;
  const v = m[1];
  const targetSrc = m[2].replace(/\s+/g, '');
  const side = m[3] ?? null;
  t = t.replace(m[0], ' ');
  const body = dropCues(t.replace(/[:=]/g, ' '), new Set(['limit', 'limiti', 'lim', 'of', 'the', 'as', 'find', 'calculate', 'compute', 'what', 'is', 'whats', 'hesapla', 'bul', 'nedir', 'kactir', 'iken', 'for', 'when', 'fonksiyonunun', 'ifadesinin', 'sin', 'ise']) /* sin is kept below */).trim();
  void body;
  const expr = t.replace(/\b(?:limit|limiti|lim|of|the|as|find|calculate|compute|what|is|whats|hesapla|bul|nedir|kactir|iken|when|fonksiyonunun|ifadesinin)\b/g, ' ').replace(/[_{}]/g, ' ').replace(/\s+/g, ' ').trim();
  if (!expr) return null;
  const node = parseNode(expr, L);
  const vars = A.variablesOf(node);
  if (vars.size !== 1 || !vars.has(v)) return null;
  const infinite = /inf/.test(targetSrc);
  const sign = targetSrc.startsWith('-') ? -1 : 1;
  const g = A.compile(node);
  const f = infinite ? (h) => g({ [v]: sign / h }) : null;
  const a = infinite ? 0 : A.evalNum(constantNode(targetSrc, L));
  if (!Number.isFinite(a)) return null;
  const shownTarget = infinite ? `${sign < 0 ? '−' : ''}∞` : A.show(constantNode(targetSrc, L), { lang: L });
  const src = A.show(node, { lang: L });
  const head = (val) => T(L, `The limit is ${val}.`, `Limit ${val}.`);
  const expression = `lim ${v}→${shownTarget}${side ? side : ''} ${src}`;
  if (!infinite && !side) {
    try {
      const exact = A.evalExact(node, { [v]: constantNode(targetSrc, L) });
      if (exact) {
        const val = valueText(exact, L);
        return reply(ctx, 'limit', { answer: plainValue(exact, L), text: head(val), steps: [T(L, `The function is continuous at ${v} = ${shownTarget}, so substitute: ${val}.`, `Fonksiyon ${v} = ${shownTarget} noktasında sürekli, yerine koyun: ${val}.`)], expression, confidence: 1 });
      }
    } catch (e) {
      if (!(e instanceof A.AlgebraError)) throw e;
    }
  }
  const at = (h, dir) => (infinite ? f(h) : g({ [v]: a + dir * h }));
  const dirs = infinite ? [1] : side ? [side === '+' ? 1 : -1] : [-1, 1];
  const results = dirs.map((dir) => sideLimit((h) => at(h, dir)));
  if (results.some((r) => !r)) return null;
  const note = T(L, 'This is a numerical estimate from values very close to the point, not a proof.', 'Bu, noktaya çok yakın değerlerden elde edilen sayısal bir tahmindir, kanıt değildir.');
  if (results.length === 2 && results[0].kind !== results[1].kind || results.length === 2 && results[0].kind === 'finite' && Math.abs(results[0].value - results[1].value) > 1e-4 * Math.max(1, Math.abs(results[0].value)) || results.length === 2 && results[0].kind === 'inf' && results[0].sign !== results[1].sign) {
    const lr = results.map((r) => (r.kind === 'inf' ? (r.sign > 0 ? '∞' : '−∞') : A.formatFloat(r.value, L, 5)));
    return reply(ctx, 'limit', { answer: T(L, 'does not exist', 'yok'), text: T(L, 'The limit does not exist.', 'Limit yoktur.'), steps: [T(L, `From the left the values approach ${lr[0]}, from the right ${lr[1]}.`, `Soldan değerler ${lr[0]} değerine, sağdan ${lr[1]} değerine yaklaşır.`), note], expression, confidence: 0.9 });
  }
  const r = results[0];
  if (r.kind === 'inf') {
    const val = r.sign > 0 ? '∞' : '−∞';
    return reply(ctx, 'limit', { answer: val, text: head(val), steps: [T(L, 'The values grow without bound.', 'Değerler sınırsız büyür.'), note], expression, confidence: 0.9 });
  }
  const nice = snapValue(r.value);
  const val = nice ?? A.formatFloat(r.value, L, 5);
  return reply(ctx, 'limit', { answer: (nice ? '' : '≈ ') + val, text: head((nice ? '' : '≈ ') + val), steps: [T(L, `Evaluating very close to ${shownTarget}${infinite ? '' : results.length === 2 ? ' from both sides' : ''} gives values approaching ${val}.`, `${shownTarget} noktasına çok yakın değerler${results.length === 2 ? ' iki taraftan' : ''} ${val} değerine yaklaşır.`), note], expression, confidence: 0.9 });
}
function sideLimit(at) {
  const hs = [1e-2, 1e-3, 1e-4];
  const v = hs.map((h) => at(h));
  if (v.some((x) => Number.isNaN(x))) return null;
  if (v.every((x) => Math.abs(x) > 50) && Math.abs(v[2]) > 5 * Math.abs(v[1]) && Math.abs(v[1]) > 5 * Math.abs(v[0]) && v.every((x) => Math.sign(x) === Math.sign(v[0]))) return { kind: 'inf', sign: Math.sign(v[2]) };
  if (v.some((x) => !Number.isFinite(x))) return null;
  const scale = Math.max(1, Math.abs(v[2]));
  if (Math.abs(v[2] - v[1]) > 2e-3 * scale || Math.abs(v[2] - v[1]) > Math.abs(v[1] - v[0]) + 1e-12) return null;
  return { kind: 'finite', value: (10 * v[2] - v[1]) / 9 };
}
function snapValue(x) {
  const tol = 2e-6 * Math.max(1, Math.abs(x));
  for (let q = 1; q <= 60; q++) { const p = Math.round(x * q); if (Math.abs(x - p / q) < tol / q + 1e-9 * 0) return q === 1 ? String(p) : `${p}/${q}`; }
  for (const [name, c] of [['e', Math.E], ['π', Math.PI]]) {
    for (let q = 1; q <= 6; q++) { const p = Math.round((x / c) * q); if (p !== 0 && Math.abs(p) <= 12 && Math.abs(x - (p * c) / q) < tol) return `${p === 1 ? '' : p === -1 ? '−' : p}${name}${q > 1 ? `/${q}` : ''}`; }
  }
  return null;
}

// ---------------------------------------------------------------- follow-ups

const OPS = [
  [/^(?:multiply|times|x)\s+(?:(?:that|it|this|the (?:last )?(?:result|answer))\s+)?(?:by|with)?\s*NUM$/, '*'],
  [/^(?:divide)\s+(?:(?:that|it|this|the (?:last )?(?:result|answer))\s+)?(?:by)?\s*NUM$/, '/'],
  [/^(?:add)\s+NUM(?:\s+to\s+(?:that|it|this))?$/, '+'],
  [/^(?:subtract|take away|minus)\s+NUM(?:\s+from\s+(?:that|it|this))?$/, '-'],
  [/^(?:plus)\s+NUM$/, '+'],
  [/^(?:that|it|this|the (?:last )?(?:result|answer))\s+(?:times|multiplied by)\s+NUM$/, '*'],
  [/^(?:that|it|this|the (?:last )?(?:result|answer))\s+(?:divided by|over)\s+NUM$/, '/'],
  [/^(?:that|it|this|the (?:last )?(?:result|answer))\s+plus\s+NUM$/, '+'],
  [/^(?:that|it|this|the (?:last )?(?:result|answer))\s+minus\s+NUM$/, '-'],
];
function followUp(ctx, state) {
  if (!state || state.source !== 'solve') return null;
  const { L } = ctx;
  const lead = /^(?:(?:and|now|then|ok|okay|so|peki|simdi|sonra|ve|ya|bir de)\s+)*/;
  const w = ctx.w0.replace(lead, '').replace(/[?!.]+$/, '').trim();
  const NUMS = '(-?\\d+(?:[.,]\\d+)*)';

  // equation: "and the other root?"
  if (state.kind === 'equation' && Array.isArray(state.roots) && /^(?:what about |how about )?(?:the )?other (?:root|solution)$|^diger (?:koku|kok|cozum\w*)(?: nedir| kac)?$/.test(w)) {
    const others = state.roots.filter((r) => !state.picked?.includes(r.text));
    if (!others.length) return null;
    const v = state.variable;
    return reply(ctx, 'equation', { answer: others.map((r) => r.text).join(', '), text: others.map((r) => `${v} = ${r.text}`).join(T(L, ' or ', ' veya ')), steps: [], confidence: 0.95, state: { variable: v, roots: state.roots, picked: state.roots.map((r) => r.text) } });
  }

  // function: "and at x = 3?"
  if (state.expr && state.variable) {
    const m = w.match(/^(?:what about |how about |at |when |for |if |iken )*(?:([a-z])\s*=\s*)?(-?[\w./^]+)(?:\s+(?:noktasinda\w*|icin|de|da|te|ta))?$/);
    const explicit = /^(?:what about |how about |at |when |for |if )*[a-z]\s*=/.test(w) || /^(?:at|when|for|if)\s+/.test(w) || /\b[a-z]\s*=/.test(w) || /\bnoktasinda\b|\bpeki\b|\bya\b/.test(ctx.w0 ?? '');
    const atForm = ctx.w0.replace(/[?!.]+$/, '').match(/^(?:(?:and|now|then|peki|ya|ve|what about|how about)\s+)*(?:(?:at|when|for|if)\s+)?(?:([a-z])\s*=\s*)?(-?[\w./^]+)(?:\s+(?:noktasinda\w*|icin))?$/);
    if (m && atForm && (atForm[1] || /\b(?:at|when|for|if)\b/.test(ctx.w0) || /^(?:what about|how about)\b/.test(ctx.w0)) && (explicit || atForm[1]) && (!m[1] || m[1] === state.variable)) {
      const arg = atForm[2];
      if (/^[a-z]+$/.test(arg) && arg.length > 1) return null;
      const node = parseNode(state.expr, L);
      if (state.mode === 'integral') return null;
      return pointResult(ctx, node, state.variable, arg, state.mode === 'derivative' ? state.order ?? 1 : 0, null, state.expr);
    }
  }

  // numbers: "now multiply that by 4", "bunu 3'e böl"
  if (typeof state.number === 'string') {
    const prev = qFrom(state.number);
    const pv = A.formatQ(prev, 'en');
    const pronoun = /\b(that|it|this|result|answer)\b|\b(?:bunu|onu|sonucu|bunun|onun)\b/;
    for (const [re, op] of OPS) {
      const m = w.match(new RegExp(re.source.replace('NUM', NUMS)));
      if (m) return arith(ctx, `(${pv}) ${op} ${m[m.length - 1].replace(',', L === 'tr' ? '.' : ',')}`, L, w);
    }
    let m;
    if ((m = w.match(new RegExp(`^(?:multiply|divide|add|subtract)\\s+(?:that|it|this)\\s+(?:by|to|with)\\s+${NUMS}$`)))) return null;
    // Turkish: bunu 3'e böl / bunu 3 ile çarp / 3 ekle / 2 çıkar
    if ((m = w.match(new RegExp(`^(?:bunu\\s+|onu\\s+|sonucu\\s+)?${NUMS}\\s*(?:ile\\s+)?(?:e\\s+|a\\s+|ye\\s+|ya\\s+)?(bol\\w*|carp\\w*|ekle\\w*|topla\\w*|cikar\\w*)$`)))) {
      const op = /^bol/.test(m[2]) ? '/' : /^carp/.test(m[2]) ? '*' : /^(?:ekle|topla)/.test(m[2]) ? '+' : '-';
      const n = m[1].replace(',', '.');
      if (/^bunu|^onu|^sonucu/.test(w) || /^\d/.test(w)) {
        const abl = new RegExp(`${NUMS}'?(?:ten|tan|den|dan)\\b`).test(ctx.w.replace(lead, '')) || /(?:ten|tan)\s+(?:cikar)/.test(w);
        const expr = abl && op === '-' ? `${n} - (${pv})` : `(${pv}) ${op} ${n}`;
        return arith(ctx, expr, L, w);
      }
    }
    if (pronoun.test(w) || /^(?:karesi|karekoku|yarisi|kupu|iki kati)\b/.test(w)) {
      if (/^(?:square|what is that squared|that squared|square it|square that|bunun karesi|karesini al|karesi)\b/.test(w) || /\bsquared\b|\bkaresi\b/.test(w)) return arith(ctx, `(${pv}) ^ 2`, L, w);
      if (/\bcubed\b|\bkupu\b/.test(w) || /^cube (?:it|that)$/.test(w)) return arith(ctx, `(${pv}) ^ 3`, L, w);
      if (/^(?:double|twice)\s+(?:it|that)$|\biki kati\b/.test(w)) return arith(ctx, `(${pv}) * 2`, L, w);
      if (/^(?:halve|half)\s+(?:of\s+)?(?:it|that)$|\byarisi\b/.test(w)) return arith(ctx, `(${pv}) / 2`, L, w);
      if ((m = w.match(new RegExp(`^(?:what(?:'s| is)\\s+)?${NUMS}\\s*(?:%|percent)\\s+of\\s+(?:that|it|this)$`)))) return arith(ctx, `(${pv}) * ${m[1]} / 100`, L, w);
    }
  }
  return null;
}
function arith(ctx, expr, L, w) {
  const node = parseNode(expr, 'en');
  if (node.t !== 'n') return null;
  const nice = expr.replace(/\*/g, '×').replace(/\//g, '÷').replace(/\^ 2/g, '²').replace(/\^ 3/g, '³').replace(/[()]/g, '');
  void w;
  return reply(ctx, 'arithmetic', { answer: A.formatQ(node, L), text: `${nice.replace(/\./g, L === 'tr' ? ',' : '.')} = ${valueText(node, L)}`, steps: [], confidence: 0.9, state: qState(node) });
}

// ---------------------------------------------------------------- entry point

const lift = (solver) => (ctx) => {
  const r = solver(ctx);
  return r ? reply(ctx, r.kind, r) : null;
};
const SOLVERS = [followUp, calculus, equationSolver, numberTheory, wordArithmetic, lift(logicSolver), lift(dateSolver), lift(problemSolver), lift(schemaSolver), bareExpression];

// ---------------------------------------------------------------- longer messages: instructions and rounding

const WORD_DIGIT = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, bir: 1, iki: 2, uc: 3, 'üç': 3, dort: 4, 'dört': 4, bes: 5, 'beş': 5 };
// Phrases that only shape the reply; each is removed before solving.
const INSTRUCTIONS = [
  /(?:^|[\s,;])(?:and\s+)?(?:please\s+)?(?:give|show|write|state|return|provide|present|express|report|answer)\s+(?:me\s+)?(?:the\s+|your\s+)?(?:answer|result|solution|x|y|it|them|values?)?\s*(?:as|in|with|using)\s+(?:a\s+|an\s+)?(?:number|decimal|fraction|integer|whole number|numeric value|simplest form|exact form|decimal form)\b/gi,
  /(?:^|[\s,;])(?:and\s+)?(?:please\s+)?(?:show|include|list|give|write)\s+(?:me\s+)?(?:your\s+|the\s+|all\s+)?(?:steps?|work(?:ing)?|reasoning|solution|process|calculations?)(?:\s+(?:briefly|clearly|step by step|please))?\b/gi,
  /(?:^|[\s,;])(?:and\s+)?(?:please\s+)?(?:explain|answer|solve)(?:\s+(?:it|this|that|your answer|the answer|briefly|shortly|simply|clearly|in detail|in short|step by step))+\b/gi,
  /,\s*(?:as|in)\s+(?:a\s+)?decimal(?:\s+form)?\b/gi,
  /\b(?:briefly|step by step|in one line|just the answer|only the answer|answer only|short answer|thanks|thank you|thx)\b/gi,
  /(?:^|[\s,;])(?:(?:cevab[ıi]|sonucu|x(?:'[a-zıüöçş]+)?|y(?:'[a-zıüöçş]+)?)\s+)?(?:say[ıi]\s+olarak|ondal[ıi]k\s+olarak|kesir\s+olarak|ondal[ıi]kl[ıi]\s+say[ıi]\s+olarak)\s*(?:ver|yaz|g[öo]ster|belirt|söyle|soyle)\w*/giu,
  /(?:^|[\s,;])(?:ad[ıi]m\s+ad[ıi]m\s+)?(?:(?:ad[ıi]mlar[ıi]\s+)?g[öo]ster\w*|a[çc][ıi]kla\w*|ad[ıi]m\s+ad[ıi]m\s+(?:yaz|çöz|coz)\w*|k[ıi]saca|l[üu]tfen|te[şs]ekk[üu]r\w*|sa[ğg]ol)\b/giu,
];
// Rounding requests: [pattern, group holding the digit count (or null for "nearest whole number")].
const ROUNDING = [
  [/(?:^|[\s,;(])(?:and\s+)?(?:please\s+)?(?:round(?:ed)?(?:\s+(?:it|this|off|the answer|the result|your answer))*\s*(?:to|up to)?|correct to|to|with|using)\s+(\d|one|two|three|four|five|six)\s+(?:decimal\s+(?:places?|digits?)|decimals?|dp|d\.p\.)\)?/gi, 1],
  [/(?:^|[\s,;(])(?:and\s+)?(?:please\s+)?(?:round(?:ed)?(?:\s+(?:it|this|off|the answer|the result|your answer))*\s*)?(?:to the nearest (?:whole number|integer|unit)|as an integer)\)?/gi, null],
  [/(?:^|[\s,;(])(?:virg[üu]lden\s+sonra|noktadan\s+sonra)\s+(\d)\s+basamak\w*(?:\s+(?:olarak|yuvarla\w*|ver\w*|g[öo]ster\w*))*/giu, 1],
  [/(?:^|[\s,;(])(\d)\s+(?:ondal[ıi]k\s+basama[kğg]\w*|basamak\w*)(?:\s+(?:kadar|olarak|yuvarla\w*|ver\w*|g[öo]ster\w*|hassasiyet\w*))*/giu, 1],
  [/(?:^|[\s,;(])en\s+yak[ıi]n\s+(?:tam\s+)?say[ıi]ya\s+yuvarla\w*/giu, null],
];
function parseInstructions(text) {
  let x = text;
  let decimals = null;
  let asDecimal = false;
  for (const [re, group] of ROUNDING) {
    x = x.replace(re, (...m) => {
      if (decimals === null) decimals = group === null ? 0 : Number.isNaN(+m[group]) ? WORD_DIGIT[m[group].toLowerCase()] : +m[group];
      return ' ';
    });
  }
  if (/\b(?:as|in)\s+(?:a\s+)?decimal(?:\s+form)?\b|\bondal[ıi]k\s+olarak\b|\bondal[ıi]kl[ıi]\s+say[ıi]\b/i.test(x)) asDecimal = true;
  for (const re of INSTRUCTIONS) x = x.replace(re, ' ');
  x = x.replace(/\(\s*(?:in\s+)?radians?\s*\)|\bin\s+radians\b|\(\s*radyan\s*\)/gi, ' ');
  x = x.replace(/\s+/g, ' ').replace(/(?:\s*[.,;:]\s*)+(?=[.?!]|$)/g, '').replace(/^[\s.,;:]+|[\s,;:]+$/g, '').trim();
  return { text: x, decimals, asDecimal };
}

// Rewrites the numbers in the answer line to the requested number of decimals; fractions become decimals.
function applyRounding(answer, decimals, asDecimal, L) {
  const d = decimals ?? 4;
  const sep = L === 'tr' ? ',' : '.';
  const fix = (v) => {
    const r = v.toFixed(d);
    return L === 'tr' ? r.replace('.', ',') : r;
  };
  const convert = (s) => s.replace(/(\d+)\/(\d+)(?:\s*[≈=]\s*-?\d+(?:[.,]\d+)?)?|(\d+)[.,](\d+)/g, (all, n, m, a, b) => {
    if (n !== undefined) return fix(Number(n) / Number(m));
    if (decimals === null || b.length <= d) return all;
    return fix(Number(`${a}.${b}`));
  });
  const first = (s) => {
    const [head, ...rest] = s.split('\n');
    return [convert(head), ...rest].join('\n');
  };
  void sep;
  if (decimals === null && !asDecimal) return answer;
  const steps = answer.steps.length ? [...answer.steps.slice(0, -1), convert(answer.steps.at(-1))] : answer.steps;
  const next = { ...answer, answer: convert(answer.answer), text: first(answer.text.split('\n\n')[0]) + (steps.length ? `\n\n${steps.map((x, i) => `${i + 1}. ${x}`).join('\n')}` : ''), steps, facts: answer.facts.map(first) };
  return next;
}

const SENTENCE = /(?<=[.?!])\s+(?=[\p{L}\d(\\-])/u;
const OPEN_REQUEST = /\b(?:write|compose|tell me a|poem|story|essay|joke|song|haiku|imagine|pretend|roleplay|translate|summari[sz]e|siir|hikaye|masal|fikra|sarki|yaz\b|anlat|cevir|ozetle)\b/i;

function run(ctx, state) {
  for (const solver of SOLVERS) {
    let answer;
    try {
      answer = solver(ctx, state);
    } catch (e) {
      if (e instanceof A.AlgebraError || e instanceof RangeError) continue;
      throw e;
    }
    if (answer) return answer;
  }
  return null;
}

const stripEnd = (x) => x.replace(/\s*[?.]+\s*$/, '').replace(/(?<=[\s.,(])!+\s*$/, '');

export function solve(text, { lang = 'en', state = null, now = new Date() } = {}) {
  const raw = String(text ?? '');
  if (!raw.trim() || raw.length > MAX_LENGTH) return null;
  const parsed = parseInstructions(normalize(raw));
  const rounding = (a) => (a ? applyRounding(a, parsed.decimals, parsed.asDecimal, (guessLanguage(parsed.text) ?? lang) === 'tr' ? 'tr' : 'en') : a);
  const attempt = (candidate) => {
    const ctx = makeContext(candidate, lang, now);
    return ctx ? run(ctx, state) : null;
  };
  let answer = attempt(parsed.text) ?? (parsed.text !== raw ? attempt(raw) : null);
  if (!answer) {
    const stripped = stripEnd(parsed.text);
    if (stripped !== parsed.text) answer = attempt(stripped);
  }
  if (!answer && !OPEN_REQUEST.test(parsed.text)) {
    const parts = parsed.text.split(SENTENCE).map((x) => x.trim()).filter(Boolean);
    if (parts.length > 1 && parts.length <= 6) {
      // a sentence is answered alone only when the others carry no numbers: a dropped price or count would change the problem
      const numeric = parts.map((x) => /\d/.test(spelledNumbers(x, guessLanguage(x) ?? lang)));
      for (let i = 0; i < parts.length; i++) {
        if (numeric.some((hasNumber, j) => hasNumber && j !== i)) continue;
        answer = attempt(parts[i]) ?? attempt(stripEnd(parts[i]));
        if (answer) break;
      }
    }
  }
  return rounding(answer);
}
