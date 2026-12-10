// Exact expression engine for the solvers: parser for maths as people type it, exact rational arithmetic,
// simplifier, symbolic derivative, polynomial extraction, antiderivatives of common forms and display.
// Pure functions, no DOM, no eval. Every limit that bounds work throws AlgebraError.
import { parseNumber } from '../convert.mjs';

export class AlgebraError extends Error {}
const fail = (message) => {
  throw new AlgebraError(message);
};

// ---------------------------------------------------------------- rationals { n, d } with BigInt parts

const LIMIT = 10n ** 2500n;
export const gcdB = (a, b) => {
  if (a < 0n) a = -a;
  if (b < 0n) b = -b;
  while (b) [a, b] = [b, a % b];
  return a;
};
export function Q(n, d = 1n) {
  if (d === 0n) fail('division by zero');
  if (d < 0n) [n, d] = [-n, -d];
  const g = gcdB(n, d);
  if (g > 1n) [n, d] = [n / g, d / g];
  if (n > LIMIT || n < -LIMIT || d > LIMIT) fail('number too large');
  return { n, d };
}
export const qadd = (a, b) => Q(a.n * b.d + b.n * a.d, a.d * b.d);
export const qmul = (a, b) => Q(a.n * b.n, a.d * b.d);
export const qneg = (a) => ({ n: -a.n, d: a.d });
export const qinv = (a) => Q(a.d, a.n);
export const qsign = (a) => (a.n > 0n ? 1 : a.n < 0n ? -1 : 0);
export const qcmp = (a, b) => {
  const x = a.n * b.d - b.n * a.d;
  return x > 0n ? 1 : x < 0n ? -1 : 0;
};
export function qpow(a, k) {
  if (!Number.isInteger(k) || Math.abs(k) > 5000) fail('exponent too large');
  let base = k < 0 ? qinv(a) : a;
  let r = { n: 1n, d: 1n };
  for (let e = Math.abs(k); e > 0; e >>= 1) {
    if (e & 1) r = qmul(r, base);
    if (e > 1) base = qmul(base, base);
  }
  return r;
}
const bitLength = (x) => (x < 0n ? -x : x).toString(2).length;
export function qNum(a) {
  const direct = Number(a.n) / Number(a.d);
  if (Number.isFinite(direct) && (direct !== 0 || a.n === 0n)) return direct;
  const shift = BigInt(Math.max(bitLength(a.n), bitLength(a.d)) - 1000);
  const d = a.d >> shift;
  return d === 0n ? Infinity * qsign(a) : Number(a.n >> shift) / Number(d);
}
export const isqrt = (n) => iroot(n, 2);
export function iroot(n, k) {
  if (n < 0n) fail('negative root');
  if (n < 2n) return n;
  let lo = 0n, hi = 1n << BigInt(Math.ceil(bitLength(n) / k) + 1);
  const K = BigInt(k);
  while (lo < hi) {
    const mid = (lo + hi + 1n) >> 1n;
    if (mid ** K <= n) lo = mid;
    else hi = mid - 1n;
  }
  return lo;
}
// n = s^2 * r for a positive BigInt; r is squarefree for primes up to 2000 (and a perfect square is always removed).
export function sqrtParts(n) {
  let s = 1n, r = n;
  for (let p = 2n; p <= 2000n && p * p <= r; p += p === 2n ? 1n : 2n) {
    const pp = p * p;
    while (r % pp === 0n) [r, s] = [r / pp, s * p];
  }
  const t = isqrt(r);
  if (t * t === r) [s, r] = [s * t, 1n];
  return [s, r];
}
// Exact finite decimal digits of a rational, or null when it does not end within `max` decimals.
export function decimalOf(q, max = 12) {
  const sign = q.n < 0n ? '-' : '';
  const n = q.n < 0n ? -q.n : q.n;
  const whole = n / q.d;
  let rem = n % q.d;
  if (!rem) return sign + whole;
  let digits = '';
  while (rem && digits.length <= max) {
    rem *= 10n;
    digits += rem / q.d;
    rem %= q.d;
  }
  return rem ? null : sign + whole + '.' + digits;
}
const localize = (s, lang) => (lang === 'tr' ? s.replace('.', ',') : s);
// Integers exactly, finite decimals up to 12 places, otherwise the fraction. ASCII minus.
export function formatQ(q, lang = 'en') {
  const dec = decimalOf(q);
  return dec === null ? `${q.n}/${q.d}` : localize(dec, lang);
}
export function formatFloat(x, lang = 'en', sig = 10) {
  if (!Number.isFinite(x)) return null;
  if (x === 0) return '0';
  const abs = Math.abs(x);
  let s;
  if (abs >= 1e15 || abs < 1e-5) {
    const [m, e] = x.toExponential(sig - 1).split('e');
    s = `${m.includes('.') ? m.replace(/\.?0+$/, '') : m} × 10${String(Number(e)).replace(/[-\d]/g, (c) => ({ '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' })[c])}`;
  } else s = String(Number(x.toPrecision(sig)));
  return localize(s, lang);
}

// ---------------------------------------------------------------- nodes
// n: rational {n,d}; c: constant pi|e; v: variable; add/mul: n-ary a[]; pow: b,e; fn: name,arg

const N = (n, d = 1n) => ({ t: 'n', ...Q(BigInt(n), BigInt(d)) });
const nodeQ = (q) => ({ t: 'n', n: q.n, d: q.d });
const ZERO = N(0), ONE = N(1), MINUS_ONE = N(-1), HALF = N(1, 2);
const sym = (name) => ({ t: 'v', name });
const cst = (name) => ({ t: 'c', name });
const add = (...a) => ({ t: 'add', a });
const mul = (...a) => ({ t: 'mul', a });
const pow = (b, e) => ({ t: 'pow', b, e });
const fn = (name, arg) => ({ t: 'fn', name, arg });
const neg = (x) => mul(MINUS_ONE, x);
const isN = (x) => x.t === 'n';
const isInt = (x) => x.t === 'n' && x.d === 1n;
export const isNumber = isN;

const keys = new WeakMap();
export function key(n) {
  let k = keys.get(n);
  if (k !== undefined) return k;
  switch (n.t) {
    case 'n': k = `${n.n}/${n.d}`; break;
    case 'c': case 'v': k = n.name; break;
    case 'fn': k = `${n.name}(${key(n.arg)})`; break;
    case 'pow': k = `(^ ${key(n.b)} ${key(n.e)})`; break;
    default: k = `(${n.t === 'add' ? '+' : '*'} ${n.a.map(key).join(' ')})`;
  }
  keys.set(n, k);
  return k;
}

export function variablesOf(node, out = new Set()) {
  if (node.t === 'v') out.add(node.name);
  else if (node.t === 'add' || node.t === 'mul') node.a.forEach((x) => variablesOf(x, out));
  else if (node.t === 'pow') [node.b, node.e].forEach((x) => variablesOf(x, out));
  else if (node.t === 'fn') variablesOf(node.arg, out);
  return out;
}
export const hasVar = (node, name) => {
  switch (node.t) {
    case 'v': return node.name === name;
    case 'add': case 'mul': return node.a.some((x) => hasVar(x, name));
    case 'pow': return hasVar(node.b, name) || hasVar(node.e, name);
    case 'fn': return hasVar(node.arg, name);
    default: return false;
  }
};
export function substitute(node, name, value) {
  switch (node.t) {
    case 'v': return node.name === name ? value : node;
    case 'add': case 'mul': return { t: node.t, a: node.a.map((x) => substitute(x, name, value)) };
    case 'pow': return pow(substitute(node.b, name, value), substitute(node.e, name, value));
    case 'fn': return fn(node.name, substitute(node.arg, name, value));
    default: return node;
  }
}

// ---------------------------------------------------------------- parser

const FUNCS = ['log10', 'log2', 'sqrt', 'cbrt', 'sin', 'cos', 'tan', 'exp', 'abs', 'ln', 'log'];
const LOOSE_LETTERS = 'xyzte';
const MAX_TOKENS = 400;

function parseDecimal(raw, lang) {
  if (/^\d+$/.test(raw)) return N(BigInt(raw));
  const v = parseNumber(raw.startsWith('.') ? '0' + raw : raw, lang);
  const s = String(v);
  if (!Number.isFinite(v) || /e/i.test(s)) fail('number format');
  const [w, f = ''] = s.split('.');
  return N(BigInt(w + f), 10n ** BigInt(f.length));
}

function tokenize(src, lang) {
  const toks = [];
  const re = /\s*(?:(\d+(?:[.,]\d+)*|\.\d+)|([a-z]+)|(\*\*|[-+*/^()!])|(\S))/gy;
  const text = src.toLowerCase();
  let m, ws;
  while (re.lastIndex < text.length && (m = re.exec(text))) {
    ws = /^\s/.test(m[0]);
    if (m[1] !== undefined) toks.push({ k: 'n', q: parseDecimal(m[1], lang), ws });
    else if (m[2] !== undefined) {
      const run = m[2];
      let i = 0, loose = 0;
      const pieces = [];
      while (i < run.length) {
        const name = FUNCS.find((f) => run.startsWith(f, i));
        if (name) { pieces.push({ k: 'fn', name }); i += name.length; continue; }
        if (run.startsWith('pi', i)) { pieces.push({ k: 'c', name: 'pi' }); i += 2; continue; }
        const ch = run[i++];
        loose++;
        pieces.push(ch === 'e' ? { k: 'c', name: 'e' } : { k: 'v', name: ch });
      }
      if (loose > 2 || (loose > 1 && [...run].some((c) => !LOOSE_LETTERS.includes(c)))) fail('unknown word');
      pieces.forEach((p, j) => toks.push({ ...p, ws: j === 0 ? ws : false }));
    } else if (m[3] !== undefined) toks.push({ k: 'op', v: m[3] === '**' ? '^' : m[3], ws });
    else if (m[4] !== undefined) fail('unexpected character');
    if (toks.length > MAX_TOKENS) fail('too long');
  }
  return toks;
}

// Maths as typed: 5x, 2(x+1), 3sin(x), x^2, 2**3, sin x, sin^2(x), 5!, decimals with . or ,
export function parse(src, lang = 'en') {
  const toks = tokenize(src, lang);
  if (!toks.length) fail('empty');
  let i = 0, depth = 0;
  const op = (o) => toks[i]?.k === 'op' && toks[i].v === o;
  const startsAtom = (t) => t && (t.k === 'n' || t.k === 'v' || t.k === 'c' || t.k === 'fn' || (t.k === 'op' && t.v === '('));
  const deeper = () => {
    if (++depth > 60) fail('too deep');
  };

  function expr() {
    let left = term();
    while (op('+') || op('-')) {
      const minus = toks[i++].v === '-';
      const right = term();
      left = add(left, minus ? neg(right) : right);
    }
    return left;
  }
  function term() {
    let left = unary();
    for (;;) {
      if (op('*')) { i++; left = mul(left, unary()); }
      else if (op('/')) { i++; left = mul(left, pow(unary(), MINUS_ONE)); }
      else if (startsAtom(toks[i])) {
        if (toks[i].k === 'n') fail('two numbers in a row');
        left = mul(left, power());
      } else return left;
    }
  }
  function unary() {
    if (op('-')) { i++; return neg(unary()); }
    if (op('+')) { i++; return unary(); }
    return power();
  }
  function power() {
    const base = postfix();
    if (!op('^')) return base;
    i++;
    deeper();
    const e = signedPower();
    depth--;
    return pow(base, e);
  }
  function signedPower() {
    if (op('-')) { i++; return neg(signedPower()); }
    if (op('+')) { i++; return signedPower(); }
    return power();
  }
  function postfix() {
    let a = atom();
    while (op('!')) {
      i++;
      if (!isInt(a) || a.n < 0n || a.n > 300n) fail('factorial');
      let f = 1n;
      for (let k = 2n; k <= a.n; k++) f *= k;
      a = N(f);
    }
    return a;
  }
  function atom() {
    const t = toks[i++];
    if (!t) fail('unexpected end');
    if (t.k === 'n') return nodeQ(t.q);
    if (t.k === 'v') return sym(t.name);
    if (t.k === 'c') return cst(t.name);
    if (t.k === 'op' && t.v === '(') {
      deeper();
      const e = expr();
      if (!op(')')) fail('missing )');
      i++;
      depth--;
      return e;
    }
    if (t.k === 'fn') {
      let exponent = null;
      if (op('^')) { i++; exponent = signedPower(); }
      let arg;
      if (op('(')) arg = atom();
      else {
        deeper();
        const negative = op('-');
        if (negative) i++;
        if (!startsAtom(toks[i])) fail('function without argument');
        arg = power();
        while (startsAtom(toks[i]) && !toks[i].ws && toks[i].k !== 'fn') arg = mul(arg, power());
        if (negative) arg = neg(arg);
        depth--;
      }
      const call = t.name === 'sqrt' ? pow(arg, HALF) : t.name === 'cbrt' ? pow(arg, N(1, 3)) : fn(t.name === 'log' ? 'log10' : t.name, arg);
      return exponent ? pow(call, exponent) : call;
    }
    return fail('unexpected ' + (t.v ?? t.k));
  }

  const tree = expr();
  if (i !== toks.length) fail('trailing input');
  return simplify(tree);
}

// ---------------------------------------------------------------- simplifier

const SQRT2H = () => mul(HALF, pow(N(2), HALF));
const SQRT3H = () => mul(HALF, pow(N(3), HALF));
// sin and cos of k*pi for k with denominator 1, 2, 3, 4 or 6. Angles are counted in units of pi/12 modulo 2*pi.
const SIN_TABLE = () => ({ 0: ZERO, 2: HALF, 3: SQRT2H(), 4: SQRT3H(), 6: ONE, 8: SQRT3H(), 9: SQRT2H(), 10: HALF, 12: ZERO });
function trigAtPi(name, q) {
  if (![1n, 2n, 3n, 4n, 6n].includes(q.d)) return null;
  let a = Number((((q.n * 12n) / q.d) % 24n + 24n) % 24n);
  if (name === 'cos') a = (a + 6) % 24; // cos(t) = sin(t + pi/2)
  const sign = a >= 12 ? -1 : 1;
  const v = SIN_TABLE()[a % 12 === 0 ? (a === 12 ? 12 : 0) : a >= 12 ? a - 12 : a];
  if (!v) return null;
  return sign === 1 ? v : simplify(neg(v));
}
const angleOfPi = (a) => {
  if (a.t === 'c' && a.name === 'pi') return Q(1n);
  if (a.t === 'mul' && a.a.length === 2 && a.a[0].t === 'n' && a.a[1].t === 'c' && a.a[1].name === 'pi') return Q(a.a[0].n, a.a[0].d);
  return null;
};
// log of a rational that is an exact power of the base, as an integer
function intLog(q, b) {
  const bb = BigInt(b);
  const one = (x) => {
    let k = 0;
    while (x > 1n && x % bb === 0n) { x /= bb; k++; }
    return x === 1n ? k : null;
  };
  if (q.n > 0n && q.d === 1n) return one(q.n);
  if (q.n === 1n) { const k = one(q.d); return k === null ? null : -k; }
  return null;
}

function simpFn(name, a) {
  if (a.t === 'n') {
    if (name === 'abs') return N(a.n < 0n ? -a.n : a.n, a.d);
    if (a.n === 0n) {
      if (name === 'sin' || name === 'tan') return ZERO;
      if (name === 'cos' || name === 'exp') return ONE;
    }
    if (a.n === 1n && a.d === 1n) {
      if (name === 'ln' || name === 'log10' || name === 'log2') return ZERO;
      if (name === 'exp') return cst('e');
    }
    const base = name === 'log10' ? 10 : name === 'log2' ? 2 : 0;
    if (base) { const k = intLog(a, base); if (k !== null) return N(k); }
  }
  if (name === 'ln' && a.t === 'c' && a.name === 'e') return ONE;
  if (name === 'ln' && a.t === 'fn' && a.name === 'exp') return a.arg;
  if (name === 'exp' && a.t === 'fn' && a.name === 'ln') return a.arg;
  if (name === 'abs' && a.t === 'fn' && a.name === 'abs') return a;
  if (name === 'sin' || name === 'cos') {
    const q = angleOfPi(a);
    if (q) { const v = trigAtPi(name, q); if (v) return v; }
  }
  return fn(name, a);
}

function simpPow(b, e) {
  if (e.t === 'n') {
    if (e.n === 0n) return b.t === 'n' && b.n === 0n ? fail('0^0 is undefined') : ONE;
    if (e.n === 1n && e.d === 1n) return b;
    if (b.t === 'n') {
      if (b.n === 1n && b.d === 1n) return ONE;
      if (b.n === 0n) { if (e.n < 0n) fail('division by zero'); return ZERO; }
      if (e.d === 1n) return nodeQ(qpow(b, Number(e.n)));
      if (e.d === 2n) {
        // b^(p/2) = b^m * sqrt(b)^(p - 2m); sqrt of n/d = sqrt(n*d)/d
        if (b.n < 0n) return pow(b, e);
        const p = e.n, m = p >= 0n ? p / 2n : -((-p + 1n) / 2n);
        const odd = p - 2n * m === 1n;
        const whole = qpow(b, Number(m));
        if (!odd) return nodeQ(whole);
        const [s, r] = sqrtParts(b.n * b.d);
        const k = qmul(whole, Q(s, b.d));
        return r === 1n ? nodeQ(k) : simpMul([nodeQ(k), pow(N(r), HALF)]);
      }
      if (e.n === 1n || e.n === -1n) {
        const sign = e.n < 0n;
        const rn = iroot(b.n < 0n ? -b.n : b.n, Number(e.d)), rd = iroot(b.d, Number(e.d));
        const K = BigInt(e.d);
        if (rn ** K === (b.n < 0n ? -b.n : b.n) && rd ** K === b.d && b.n > 0n) {
          const r = Q(b.n < 0n ? -rn : rn, rd);
          return nodeQ(sign ? qinv(r) : r);
        }
      }
      return pow(b, e);
    }
    if (b.t === 'pow' && e.d === 1n) return simpPow(b.b, simplify(mul(b.e, e)));
    if (b.t === 'mul' && e.d === 1n && b.a.length <= 8) return simpMul(b.a.map((f) => simpPow(f, e)));
    if (b.t === 'fn' && b.name === 'exp') return simplify(fn('exp', mul(b.arg, e)));
    if (b.t === 'c' && b.name === 'e') return fn('exp', e);
    return pow(b, e);
  }
  if (b.t === 'c' && b.name === 'e') return fn('exp', e);
  if (b.t === 'n' && b.n === 1n && b.d === 1n) return ONE;
  return pow(b, e);
}

const FN_ORDER = ['sin', 'cos', 'tan', 'exp', 'ln', 'log10', 'log2', 'abs'];
const fnOrder = (f) => (f.t === 'fn' ? FN_ORDER.indexOf(f.name) : 0);
const rankOf = (f) => {
  const base = f.t === 'pow' ? f.b : f;
  if (base.t === 'v') return 0;
  if (base.t === 'c') return 1;
  if (base.t === 'n') return 2;
  if (base.t === 'fn') return 3;
  return 4;
};

function simpMul(list) {
  let factors = list;
  let coef = Q(1n);
  for (let pass = 0; pass < 4; pass++) {
    const rest = [];
    const stack = [...factors];
    while (stack.length) {
      const f = stack.shift();
      if (f.t === 'mul') stack.unshift(...f.a);
      else if (f.t === 'n') coef = qmul(coef, f);
      else rest.push(f);
    }
    if (coef.n === 0n) return ZERO;
    const groups = new Map();
    for (const f of rest) {
      const [b, e] = f.t === 'pow' ? [f.b, f.e] : [f, ONE];
      const k = key(b);
      const g = groups.get(k);
      if (g) g.exps.push(e);
      else groups.set(k, { base: b, exps: [e], first: f });
    }
    const out = [];
    let again = false;
    for (const g of groups.values()) {
      const p = g.exps.length === 1 ? g.first : simpPow(g.base, simpAdd(g.exps));
      if (p.t === 'n' || p.t === 'mul') again = true;
      out.push(p);
    }
    if (again) { factors = [nodeQ(coef), ...out]; coef = Q(1n); continue; }
      out.sort((x, y) => rankOf(x) - rankOf(y) || fnOrder(x) - fnOrder(y) || (key(x) < key(y) ? -1 : key(x) > key(y) ? 1 : 0));
    if (coef.n === -1n && coef.d === 1n && out.length === 1 && out[0].t === 'add') return simpAdd(out[0].a.map((t) => simpMul([MINUS_ONE, t])));
    const parts = coef.n === 1n && coef.d === 1n ? out : [nodeQ(coef), ...out];
    return parts.length === 0 ? ONE : parts.length === 1 ? parts[0] : { t: 'mul', a: parts };
  }
  return fail('does not settle');
}

function degreeOf(t) {
  switch (t.t) {
    case 'v': return 1;
    case 'pow': return t.b.t === 'v' && t.e.t === 'n' ? Number(t.e.n) / Number(t.e.d) : 0;
    case 'mul': return t.a.reduce((s, f) => s + degreeOf(f), 0);
    default: return 0;
  }
}
const splitCoef = (t) =>
  t.t === 'mul' && t.a[0].t === 'n' ? [t.a[0], t.a.length === 2 ? t.a[1] : { t: 'mul', a: t.a.slice(1) }] : [ONE, t];

function simpAdd(list) {
  let constant = Q(0n);
  const map = new Map();
  const stack = [...list];
  while (stack.length) {
    const t = stack.shift();
    if (t.t === 'add') stack.unshift(...t.a);
    else if (t.t === 'n') constant = qadd(constant, t);
    else {
      const [c, r] = splitCoef(t);
      const k = key(r);
      const g = map.get(k);
      if (g) g.c = qadd(g.c, c);
      else map.set(k, { c: Q(c.n, c.d), r });
    }
  }
  const terms = [];
  for (const g of map.values()) if (g.c.n !== 0n) terms.push(simpMul([nodeQ(g.c), g.r]));
  if (terms.some((t) => t.t === 'add')) return simpAdd([...terms, nodeQ(constant)]);
  terms.sort((x, y) => degreeOf(y) - degreeOf(x) || (key(x) < key(y) ? -1 : 1));
  if (constant.n !== 0n) terms.push(nodeQ(constant));
  return terms.length === 0 ? ZERO : terms.length === 1 ? terms[0] : { t: 'add', a: terms };
}

export function simplify(node, depth = 0) {
  if (depth > 200) fail('too deep');
  const go = (x) => simplify(x, depth + 1);
  switch (node.t) {
    case 'fn': return simpFn(node.name, go(node.arg));
    case 'pow': return simpPow(go(node.b), go(node.e));
    case 'add': return simpAdd(node.a.map(go));
    case 'mul': return simpMul(node.a.map(go));
    default: return node;
  }
}

// ---------------------------------------------------------------- derivative

const LN10 = fn('ln', N(10)), LN2 = fn('ln', N(2));
function d(node, v) {
  if (!hasVar(node, v)) return ZERO;
  switch (node.t) {
    case 'v': return ONE;
    case 'add': return add(...node.a.map((x) => d(x, v)));
    case 'mul': return add(...node.a.map((f, i) => mul(d(f, v), ...node.a.filter((_, j) => j !== i))));
    case 'pow': {
      const { b, e } = node;
      if (!hasVar(e, v)) return mul(e, pow(b, add(e, MINUS_ONE)), d(b, v));
      if (!hasVar(b, v)) return mul(node, fn('ln', b), d(e, v));
      return mul(node, add(mul(d(e, v), fn('ln', b)), mul(e, d(b, v), pow(b, MINUS_ONE))));
    }
    case 'fn': {
      const u = node.arg, du = d(u, v);
      switch (node.name) {
        case 'sin': return mul(du, fn('cos', u));
        case 'cos': return mul(MINUS_ONE, du, fn('sin', u));
        case 'tan': return mul(du, pow(fn('cos', u), N(-2)));
        case 'exp': return mul(du, node);
        case 'ln': return mul(du, pow(u, MINUS_ONE));
        case 'log10': return mul(du, pow(mul(u, LN10), MINUS_ONE));
        case 'log2': return mul(du, pow(mul(u, LN2), MINUS_ONE));
        case 'abs': return mul(du, u, pow(node, MINUS_ONE));
      }
    }
  }
  return fail('cannot differentiate');
}
export const derivative = (node, v, times = 1) => {
  let r = node;
  for (let i = 0; i < times; i++) r = tidy(d(r, v));
  return r;
};

// ---------------------------------------------------------------- polynomials (arrays of rationals, index = degree)

const trimPoly = (p) => {
  while (p.length > 1 && p[p.length - 1].n === 0n) p.pop();
  return p;
};
export const polyAdd = (a, b) => trimPoly(Array.from({ length: Math.max(a.length, b.length) }, (_, i) => qadd(a[i] ?? Q(0n), b[i] ?? Q(0n))));
export function polyMul(a, b) {
  if (a.length + b.length > 66) fail('degree too high');
  const out = Array.from({ length: a.length + b.length - 1 }, () => Q(0n));
  a.forEach((x, i) => b.forEach((y, j) => (out[i + j] = qadd(out[i + j], qmul(x, y)))));
  return trimPoly(out);
}
export function polyDivmod(a, b) {
  let r = a.map((x) => ({ ...x }));
  const q = Array.from({ length: Math.max(a.length - b.length + 1, 1) }, () => Q(0n));
  const lead = b[b.length - 1];
  while (r.length >= b.length && !(r.length === 1 && r[0].n === 0n)) {
    const shift = r.length - b.length;
    const c = qmul(r[r.length - 1], qinv(lead));
    q[shift] = c;
    for (let i = 0; i < b.length; i++) r[i + shift] = qadd(r[i + shift], qneg(qmul(c, b[i])));
    r.pop();
    if (!r.length) r = [Q(0n)];
    trimPoly(r);
    if (r.length === 1 && r[0].n === 0n) break;
  }
  return [trimPoly(q), trimPoly(r)];
}
export function toPoly(node, v) {
  switch (node.t) {
    case 'n': return [Q(node.n, node.d)];
    case 'v': return node.name === v ? [Q(0n), Q(1n)] : null;
    case 'add': {
      let p = [Q(0n)];
      for (const x of node.a) { const q = toPoly(x, v); if (!q) return null; p = polyAdd(p, q); }
      return p;
    }
    case 'mul': {
      let p = [Q(1n)];
      for (const x of node.a) { const q = toPoly(x, v); if (!q) return null; p = polyMul(p, q); }
      return p;
    }
    case 'pow': {
      if (node.e.t !== 'n' || node.e.d !== 1n || node.e.n < 0n || node.e.n > 32n) return null;
      const b = toPoly(node.b, v);
      if (!b) return null;
      let p = [Q(1n)];
      for (let i = 0; i < Number(node.e.n); i++) p = polyMul(p, b);
      return p;
    }
    default: return null;
  }
}
export function polyNode(p, v) {
  return simpAdd(p.map((c, i) => simpMul([nodeQ(c), i === 0 ? ONE : i === 1 ? sym(v) : pow(sym(v), N(i))])));
}
export const polyEval = (p, x) => p.reduceRight((acc, c) => qadd(qmul(acc, x), c), Q(0n));

// Splits u/v structure and expands polynomial numerators so results read as one clean fraction.
export function tidy(node) {
  const s = simplify(node);
  const vars = variablesOf(s);
  if (vars.size > 1) return s;
  const v = vars.size ? [...vars][0] : null;
  if (!v) return s;
  const direct = toPoly(s, v);
  if (direct) return polyNode(direct, v);
  const terms = s.t === 'add' ? s.a : [s];
  const parts = [];
  for (const t of terms) {
    const fs = t.t === 'mul' ? t.a : [t];
    const num = [], den = new Map();
    for (const f of fs) {
      if (f.t === 'pow' && f.e.t === 'n' && f.e.d === 1n && f.e.n < 0n && f.b.t !== 'n' && toPoly(f.b, v)) den.set(key(f.b), { b: f.b, k: Number(-f.e.n) });
      else num.push(f);
    }
    const p = toPoly(simpMul(num), v);
    if (!p) return s;
    parts.push({ p, den });
  }
  const withDen = parts.filter((x) => x.den.size).length;
  if (!withDen || (parts.length > 1 && withDen < 2)) return s;
  const common = new Map();
  for (const { den } of parts) for (const [k, x] of den) if (!common.has(k) || common.get(k).k < x.k) common.set(k, x);
  let total = [Q(0n)];
  for (const { p, den } of parts) {
    let q = p;
    for (const [k, x] of common) {
      const have = den.get(k)?.k ?? 0;
      const base = toPoly(x.b, v);
      for (let i = 0; i < x.k - have; i++) q = polyMul(q, base);
    }
    total = polyAdd(total, q);
  }
  // cancel factors shared with the numerator
  for (const [k, x] of common) {
    const base = toPoly(x.b, v);
    while (x.k > 0 && !(total.length === 1 && total[0].n === 0n)) {
      const [quo, rem] = polyDivmod(total, base);
      if (!(rem.length === 1 && rem[0].n === 0n)) break;
      total = quo;
      x.k--;
    }
    void k;
  }
  const denominators = [...common.values()].filter((x) => x.k > 0).map((x) => pow(x.b, N(-x.k)));
  return simpMul([polyNode(total, v), ...denominators]);
}
// ---------------------------------------------------------------- numeric evaluation

export function compile(node) {
  switch (node.t) {
    case 'n': { const x = qNum(node); return () => x; }
    case 'c': { const x = node.name === 'pi' ? Math.PI : Math.E; return () => x; }
    case 'v': { const name = node.name; return (env) => env[name] ?? NaN; }
    case 'add': { const fs = node.a.map(compile); return (env) => fs.reduce((s, f) => s + f(env), 0); }
    case 'mul': { const fs = node.a.map(compile); return (env) => fs.reduce((s, f) => s * f(env), 1); }
    case 'pow': {
      const b = compile(node.b), e = compile(node.e);
      return (env) => Math.pow(b(env), e(env));
    }
    case 'fn': {
      const a = compile(node.arg);
      const f = {
        sin: (x) => { const r = Math.sin(x); return Math.abs(r) < 1e-15 ? 0 : r; },
        cos: (x) => { const r = Math.cos(x); return Math.abs(r) < 1e-15 ? 0 : r; },
        tan: (x) => { const r = Math.tan(x); return Math.abs(r) > 1e14 ? NaN : Math.abs(r) < 1e-15 ? 0 : r; },
        exp: Math.exp, ln: Math.log, log10: Math.log10, log2: Math.log2, abs: Math.abs,
      }[node.name];
      return (env) => f(a(env));
    }
  }
  return fail('cannot evaluate');
}
export const evalNum = (node, env = {}) => compile(node)(env);
// Exact value when the expression reduces to a rational, else null.
export function evalExact(node, env = {}) {
  let s = node;
  for (const [name, value] of Object.entries(env)) s = substitute(s, name, value);
  s = simplify(s);
  return s.t === 'n' ? s : null;
}

// ---------------------------------------------------------------- antiderivative

const linearIn = (node, v) => {
  const p = toPoly(node, v);
  return p && p.length === 2 && p[1].n !== 0n ? p : null;
};
export function antiderivative(node, v) {
  const s = simplify(node);
  const p = toPoly(s, v);
  if (p) return polyNode([Q(0n), ...p.map((c, i) => qmul(c, Q(1n, BigInt(i + 1))))], v);
  return antiTerm(s, v);
}
function antiTerm(n, v) {
  if (!hasVar(n, v)) return simpMul([n, sym(v)]);
  if (n.t === 'add') {
    const parts = n.a.map((x) => antiTerm(x, v));
    return parts.some((x) => !x) ? null : simpAdd(parts);
  }
  if (n.t === 'mul') {
    const constant = n.a.filter((f) => !hasVar(f, v)), varying = n.a.filter((f) => hasVar(f, v));
    if (varying.length !== 1) return null;
    const inner = antiTerm(varying[0], v);
    return inner ? simpMul([...constant, inner]) : null;
  }
  if (n.t === 'pow' && n.e.t === 'n') {
    const lin = linearIn(n.b, v);
    if (!lin) return null;
    const a = nodeQ(lin[1]);
    if (n.e.n === -1n && n.e.d === 1n) return simpMul([pow(a, MINUS_ONE), fn('ln', fn('abs', n.b))]);
    const e1 = simpAdd([n.e, ONE]);
    return simpMul([pow(simpMul([e1, a]), MINUS_ONE), pow(n.b, e1)]);
  }
  if (n.t === 'fn') {
    const lin = linearIn(n.arg, v);
    if (!lin) return null;
    const inva = pow(nodeQ(lin[1]), MINUS_ONE);
    switch (n.name) {
      case 'sin': return simpMul([MINUS_ONE, inva, fn('cos', n.arg)]);
      case 'cos': return simpMul([inva, fn('sin', n.arg)]);
      case 'exp': return simpMul([inva, n]);
      case 'ln': if (n.arg.t === 'v') return simpAdd([simpMul([n.arg, n]), simpMul([MINUS_ONE, n.arg])]); return null;
    }
  }
  return null;
}

// ---------------------------------------------------------------- linear forms for systems of equations

// {coef: {x: Q, ...}, k: Q} for an expression that is linear in its variables, else null.
export function toLinear(node) {
  switch (node.t) {
    case 'n': return { coef: {}, k: Q(node.n, node.d) };
    case 'v': return { coef: { [node.name]: Q(1n) }, k: Q(0n) };
    case 'add': {
      const out = { coef: {}, k: Q(0n) };
      for (const x of node.a) {
        const l = toLinear(x);
        if (!l) return null;
        out.k = qadd(out.k, l.k);
        for (const [name, c] of Object.entries(l.coef)) out.coef[name] = qadd(out.coef[name] ?? Q(0n), c);
      }
      return out;
    }
    case 'mul': {
      let scale = Q(1n), varying = null;
      for (const x of node.a) {
        const l = toLinear(x);
        if (!l) return null;
        if (Object.keys(l.coef).length === 0) scale = qmul(scale, l.k);
        else if (varying) return null;
        else varying = l;
      }
      if (!varying) return { coef: {}, k: scale };
      const coef = {};
      for (const [name, c] of Object.entries(varying.coef)) coef[name] = qmul(c, scale);
      return { coef, k: qmul(varying.k, scale) };
    }
    default: return null;
  }
}

// ---------------------------------------------------------------- display

const SUP = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹', '-': '⁻' };
const sup = (k) => String(k).replace(/[-\d]/g, (c) => SUP[c]);
const FN_NAME = { sin: 'sin', cos: 'cos', tan: 'tan', ln: 'ln', log10: 'log', log2: 'log₂' };
const isAtomic = (s) => /^[\p{L}\d]$|^\d+$|^[\p{L}]+\([^()]*\)$/u.test(s);

export function show(node, { lang = 'en', decimals = false } = {}) {
  const numberText = (q) => {
    const dec = decimals ? decimalOf(q, 6) : null;
    const s = dec !== null ? localize(dec, lang) : q.d === 1n ? String(q.n) : `${q.n}/${q.d}`;
    return s.replace('-', '−');
  };
  // returns [text, level] with level 0 sum, 1 product, 2 power or atom
  function r(x) {
    switch (x.t) {
      case 'n': return [numberText(x), x.n < 0n || x.d !== 1n ? 1 : 2];
      case 'c': return [x.name === 'pi' ? 'π' : 'e', 2];
      case 'v': return [x.name, 2];
      case 'fn': {
        if (x.name === 'exp') {
          if (x.arg.t === 'n' && x.arg.n === 1n && x.arg.d === 1n) return ['e', 2];
          const a = r(x.arg);
          return ['e^' + (isAtomic(a[0]) ? a[0] : `(${a[0]})`), 2];
        }
        if (x.name === 'abs') return [`|${r(x.arg)[0]}|`, 2];
        if (x.name === 'ln' && x.arg.t === 'fn' && x.arg.name === 'abs') return [`ln|${r(x.arg.arg)[0]}|`, 2];
        return [`${FN_NAME[x.name]}(${r(x.arg)[0]})`, 2];
      }
      case 'add': return [showSum(x.a), 0];
      case 'mul': return showProduct(x.a);
      case 'pow': return showPow(x);
    }
    return ['?', 2];
  }
  const wrap = ([s, level], min) => (level < min ? `(${s})` : s);
  function showPow({ b, e }) {
    if (e.t === 'n' && e.n === 1n && e.d === 2n) return [`√${isAtomic(r(b)[0]) ? r(b)[0] : `(${r(b)[0]})`}`, 2];
    if (e.t === 'n' && e.n < 0n) {
      const pos = simpPow(b, nodeQ(qneg(e)));
      return [`1/${wrap(r(pos), 2)}`, 1];
    }
    const base = wrap(r(b), 2);
    if (e.t === 'n' && e.d === 1n && e.n < 1000n) return [base + sup(e.n), 2];
    const ex = r(e)[0];
    return [`${base}^${isAtomic(ex) ? ex : `(${ex})`}`, 2];
  }
  function showProduct(fs) {
    let coef = Q(1n), rest = fs;
    if (fs[0].t === 'n') [coef, rest] = [fs[0], fs.slice(1)];
    const num = [], den = [];
    for (const f of rest) {
      if (f.t === 'pow' && f.e.t === 'n' && f.e.n < 0n) den.push(simpPow(f.b, nodeQ(qneg(f.e))));
      else num.push(f);
    }
    const asDecimal = decimals && decimalOf(coef, 6) !== null;
    const magnitude = Q(coef.n < 0n ? -coef.n : coef.n, asDecimal ? 1n : coef.d);
    const top = asDecimal ? Q(coef.n < 0n ? -coef.n : coef.n, coef.d) : Q(magnitude.n, 1n);
    const topText = numberText(top);
    const bottomNumber = asDecimal ? 1n : coef.d;
    const nodes = num.map((f) => wrap(r(f), den.length || num.length > 1 ? 2 : 1));
    const needTop = top.n !== 1n || top.d !== 1n || !nodes.length;
    const join = (parts, raw) =>
      parts.reduce((acc, p, i) => {
        if (i === 0) return p;
        const prev = raw[i - 1];
        const glue = /^\d/.test(prev) && /^[\p{L}√(π]/u.test(p) && !/^(sin|cos|tan|ln|log)/.test(p) ? '' : /[\p{L}\d)²³]$/u.test(prev) && p.startsWith('(') ? '' : ' ';
        return acc + glue + p;
      }, '');
    const numerParts = [...(needTop ? [topText] : []), ...nodes];
    let numer = join(numerParts, numerParts);
    const denParts = [...(bottomNumber !== 1n ? [String(bottomNumber)] : []), ...den.map((f) => wrap(r(f), 2))];
    let text = numer;
    if (denParts.length) {
      const denom = denParts.length === 1 ? denParts[0] : `(${join(denParts, denParts)})`;
      text = `${nodes.length === 1 && num[0].t === 'add' ? numer : numer}/${denom}`;
    }
    return [(coef.n < 0n ? '−' : '') + text, coef.n < 0n ? 0 : denParts.length ? 1 : num.length + (needTop ? 1 : 0) > 1 ? 1 : 2];
  }
  function showSum(terms) {
    return terms
      .map((t, i) => {
        const negative = (t.t === 'n' && t.n < 0n) || (t.t === 'mul' && t.a[0].t === 'n' && t.a[0].n < 0n);
        const body = negative ? simplify(mul(MINUS_ONE, t)) : t;
        const s = r(body)[0];
        return i === 0 ? (negative ? '−' : '') + s : (negative ? ' − ' : ' + ') + s;
      })
      .join('');
  }
  return r(node)[0];
}
