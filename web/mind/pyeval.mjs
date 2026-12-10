// A small, safe Python interpreter for questions like "What does print(7 // 2) print?".
// It parses a subset of Python 3 into a tree and walks it: no eval, no Function, no host objects. Programs
// get a step budget, an output cap and a recursion cap; anything outside the subset, any budget hit and any
// result that depends on the Python version or on hash randomisation returns null, never a guess.
import { guessLanguage } from './text.mjs';

export const LIMITS = { ticks: 1_000_000, outChars: 10_000, outLines: 100, depth: 1000, bits: 60_000, items: 200_000, digits: 4300 };

// ------------------------------------------------------------------ errors

class Unsupported extends Error {}
const bail = (why) => { throw new Unsupported(why); };
class ParseError extends Error {}
const syntax = (why, line) => { throw new ParseError(`${why}${line ? ` (line ${line})` : ''}`); };

// A Python exception travelling through the interpreter. `stable` is false when the message text differs
// between Python versions: the type is still certain, the words are not.
class PExc { constructor(type, args, stable = true) { this.type = type; this.args = args; this.stable = stable; } }
class Raised extends Error {
  constructor(exc, line, multi) { super(exc.type); this.exc = exc; this.line = line; this.multi = multi; this.deep = false; }
}
const PARENT = {
  Exception: 'BaseException', ArithmeticError: 'Exception', ZeroDivisionError: 'ArithmeticError', OverflowError: 'ArithmeticError',
  LookupError: 'Exception', IndexError: 'LookupError', KeyError: 'LookupError', ValueError: 'Exception', TypeError: 'Exception',
  NameError: 'Exception', UnboundLocalError: 'NameError', AttributeError: 'Exception', RuntimeError: 'Exception',
  RecursionError: 'RuntimeError', StopIteration: 'Exception', AssertionError: 'Exception',
};
const isSubclass = (type, of) => { for (let t = type; t; t = PARENT[t]) if (t === of) return true; return false; };

let S = null; // the running program: counters, output, current statement. One program runs at a time.

function raise(type, msg, stable = true) {
  throw new Raised(new PExc(type, msg === undefined ? [] : [msg], stable), S?.cur?.line ?? 0, S?.cur?.multi ?? false);
}
const raiseKey = (key) => { throw new Raised(new PExc('KeyError', [key]), S.cur.line, S.cur.multi); };

// ------------------------------------------------------------------ values
// int = BigInt, float = Number, bool = boolean, None = null, str = string, list = Array.

class Tuple { constructor(a) { this.a = a; } }
class PDict { constructor() { this.m = new Map(); } }
class PSet {
  constructor() { this.m = new Map(); this.hist = []; this.safe = true; this.lit = false; }
}
class PRange { constructor(start, stop, step) { this.start = start; this.stop = stop; this.step = step; } }
class PSlice { constructor(lo, hi, step) { this.lo = lo; this.hi = hi; this.step = step; } }
class PIter { constructor(next) { this.next = next; } [Symbol.iterator]() { return this; } }
class PView { constructor(kind, d) { this.kind = kind; this.d = d; } }
class PFunc { constructor(o) { Object.assign(this, o); } }
class PBuiltin { constructor(name, fn) { this.name = name; this.fn = fn; } }
class PType { constructor(name) { this.name = name; } }
class PBound { constructor(self, name) { this.self = self; this.name = name; } }
class PModule { constructor(name, attrs) { this.name = name; this.attrs = attrs; } }
Tuple.prototype.tn = 'tuple'; PDict.prototype.tn = 'dict'; PSet.prototype.tn = 'set'; PRange.prototype.tn = 'range';
PSlice.prototype.tn = 'slice'; PView.prototype.tn = 'dict_view'; PFunc.prototype.tn = 'function'; PIter.prototype.tn = 'iterator';
PBuiltin.prototype.tn = 'builtin_function_or_method'; PBound.prototype.tn = 'builtin_function_or_method';
PType.prototype.tn = 'type'; PModule.prototype.tn = 'module';
Object.defineProperty(PExc.prototype, 'tn', { get() { return this.type; } });

const TYPES = new Map();
const typeObj = (name) => { let t = TYPES.get(name); if (!t) TYPES.set(name, (t = new PType(name))); return t; };

function typeName(v) {
  switch (typeof v) {
    case 'bigint': return 'int';
    case 'number': return 'float';
    case 'boolean': return 'bool';
    case 'string': return 'str';
    default: return v === null ? 'NoneType' : Array.isArray(v) ? 'list' : v.tn;
  }
}
const isInt = (v) => typeof v === 'bigint' || typeof v === 'boolean';
const isNum = (v) => typeof v === 'bigint' || typeof v === 'number' || typeof v === 'boolean';
const big = (v) => (typeof v === 'boolean' ? (v ? 1n : 0n) : v);

function tick(n = 1) { if ((S.ticks += n) > LIMITS.ticks) bail('step budget'); }

// ------------------------------------------------------------------ numbers

const F64 = new Float64Array(1), U64 = new BigUint64Array(F64.buffer);
function decompose(x) { // |x| = m * 2^e exactly
  F64[0] = Math.abs(x);
  const b = U64[0], ex = Number((b >> 52n) & 0x7ffn), m = b & 0xfffffffffffffn;
  return ex === 0 ? { m, e: -1074 } : { m: m | (1n << 52n), e: ex - 1075 };
}
// round(n / d) with ties to even, for n >= 0, d > 0.
function ratRound(n, d) {
  let q = n / d;
  const r2 = (n - q * d) * 2n;
  if (r2 > d || (r2 === d && (q & 1n))) q++;
  return q;
}
// round(|x| * 10^prec) exactly (ties to even): the digits Python's float formatting and round() produce.
function scaledRound(x, prec) {
  const { m, e } = decompose(x);
  let n = e >= 0 ? m << BigInt(e) : m, d = e >= 0 ? 1n : 1n << BigInt(-e);
  if (prec >= 0) n *= 10n ** BigInt(prec); else d *= 10n ** BigInt(-prec);
  return ratRound(n, d);
}
const negative = (x) => x < 0 || Object.is(x, -0);
function fixedStr(x, prec) {
  if (!Number.isFinite(x)) return Number.isNaN(x) ? 'nan' : x < 0 ? '-inf' : 'inf';
  let s = scaledRound(x, prec).toString();
  if (prec > 0) { s = s.padStart(prec + 1, '0'); s = `${s.slice(0, -prec)}.${s.slice(-prec)}`; }
  return (negative(x) ? '-' : '') + s;
}
function roundFloat(x, n) { // round(x, n) for a float
  if (!Number.isFinite(x)) return x;
  if (n > 330) return x;
  if (n < -330) return negative(x) ? -0 : 0;
  const N = scaledRound(x, n);
  const r = Number(`${N}e${-n}`);
  return negative(x) ? -r : r;
}
function floatRepr(x) {
  if (Number.isNaN(x)) return 'nan';
  if (!Number.isFinite(x)) return x > 0 ? 'inf' : '-inf';
  if (x === 0) return Object.is(x, -0) ? '-0.0' : '0.0';
  const sign = x < 0 ? '-' : '';
  const [mant, ex] = Math.abs(x).toExponential().split('e');
  const digits = mant.replace('.', ''), e10 = Number(ex), decpt = e10 + 1;
  if (decpt > 16 || decpt < -3) {
    return `${sign}${digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits}e${e10 < 0 ? '-' : '+'}${String(Math.abs(e10)).padStart(2, '0')}`;
  }
  if (decpt <= 0) return `${sign}0.${'0'.repeat(-decpt)}${digits}`;
  if (decpt >= digits.length) return `${sign}${digits}${'0'.repeat(decpt - digits.length)}.0`;
  return `${sign}${digits.slice(0, decpt)}.${digits.slice(decpt)}`;
}
const bitLen = (a) => {
  if (a === 0n) return 0;
  const h = (a < 0n ? -a : a).toString(16);
  return (h.length - 1) * 4 + 32 - Math.clz32(parseInt(h[0], 16));
};
const BIG_LIMIT = 1n << BigInt(LIMITS.bits);
function checkBig(r) { if (r > BIG_LIMIT || r < -BIG_LIMIT) bail('integer too large'); return r; }
function toFloat(v) {
  if (typeof v === 'number') return v;
  const x = Number(big(v));
  if (!Number.isFinite(x)) raise('OverflowError', 'int too large to convert to float', false);
  return x;
}
function intStr(v) {
  const s = v.toString();
  if (s.length > LIMITS.digits) bail('int too long to print');
  return s;
}
// int / int as a correctly rounded float, also beyond 2**53.
function trueDivInt(a, b) {
  if (b === 0n) raise('ZeroDivisionError', 'division by zero');
  if (a === 0n) return b < 0n ? -0 : 0;
  const neg = (a < 0n) !== (b < 0n);
  if (a < 0n) a = -a;
  if (b < 0n) b = -b;
  let k = 60 - (bitLen(a) - bitLen(b));
  let q;
  if (k >= 0) { const num = a << BigInt(k); q = num / b; if (q * b !== num) q |= 1n; }
  else { const den = b << BigInt(-k); q = a / den; if (q * den !== a) q |= 1n; }
  const r = Number(q) * 2 ** -k;
  if (!Number.isFinite(r)) raise('OverflowError', 'integer division result too large for a float', false);
  return neg ? -r : r;
}
function floorDivInt(a, b) {
  if (b === 0n) raise('ZeroDivisionError', 'division by zero', false);
  let q = a / b;
  if (a % b !== 0n && (a < 0n) !== (b < 0n)) q -= 1n;
  return q;
}
function modInt(a, b) {
  if (b === 0n) raise('ZeroDivisionError', 'division by zero', false);
  let r = a % b;
  if (r !== 0n && (r < 0n) !== (b < 0n)) r += b;
  return r;
}
function floatMod(x, y) {
  if (y === 0) raise('ZeroDivisionError', 'division by zero', false);
  if (!Number.isFinite(x)) return NaN;
  let m = x % y;
  if (m !== 0) { if ((y < 0) !== (m < 0)) m += y; } else m = y < 0 ? -0 : 0;
  return m;
}
function floatFloorDiv(x, y) {
  if (y === 0) raise('ZeroDivisionError', 'division by zero', false);
  let mod = x % y, div = (x - mod) / y;
  if (mod !== 0) { if ((y < 0) !== (mod < 0)) div -= 1; }
  if (div !== 0) { const fl = Math.floor(div); return div - fl > 0.5 ? fl + 1 : fl; }
  return (x / y) < 0 || Object.is(x / y, -0) ? -0 : 0;
}
function powFloat(x, y) {
  if (y === 0 || x === 1) return 1;
  if (x === 0 && y < 0) raise('ZeroDivisionError', 'zero to a negative power', false);
  if (x < 0 && Number.isFinite(y) && !Number.isInteger(y)) bail('complex result');
  if (x === -1 && !Number.isFinite(y) && !Number.isNaN(y)) return 1;
  const r = Number.isInteger(y) && Math.abs(y) <= 64 && Number.isFinite(x) ? powExact(x, y) : y === 0.5 && x >= 0 ? Math.sqrt(x) : Math.pow(x, y);
  if (!Number.isFinite(r) && Number.isFinite(x) && Number.isFinite(y)) raise('OverflowError', 'Numerical result out of range', false);
  return r;
}
// x ** k for a small integer k. The exact power is rounded once; libm's pow is only accurate to about 0.52 ulp,
// so a result that sits close to a rounding tie could print differently in CPython and the case is left out.
function powExact(x, k) {
  const { m, e } = decompose(x), n = Math.abs(k), num = m ** BigInt(n);
  let base = num, p = e * n;
  if (k < 0) { const L = bitLen(num); base = (1n << BigInt(L + 70)) / num; p = -(L + 70) - p; }
  const drop = bitLen(base) - 53;
  if (drop > 0) {
    const half = 1n << BigInt(drop - 1), rem = base & ((half << 1n) - 1n), gap = rem > half ? rem - half : half - rem;
    if (gap * 16n < half && rem !== 0n) bail('power close to a rounding tie');
  }
  const mag = scale2(Number(base), p);
  if (mag !== 0 && Math.abs(mag) < 2.3e-308) bail('subnormal power');
  return x < 0 && n % 2 === 1 ? -mag : mag;
}
function scale2(v, p) { // v * 2**p without an intermediate overflow
  while (p > 1000) { v *= 2 ** 1000; p -= 1000; }
  while (p < -1000) { v *= 2 ** -1000; p += 1000; }
  return v * 2 ** p;
}
function powInt(a, b) {
  if (b < 0n) return powFloat(toFloat(a), toFloat(b));
  if (a === 0n || a === 1n || b === 0n) return b === 0n ? 1n : a;
  if (a === -1n) return b % 2n === 0n ? 1n : -1n;
  if (b > 100_000n || BigInt(bitLen(a)) * b > BigInt(LIMITS.bits)) bail('integer too large');
  return a ** b;
}
function intOp(op, a, b) {
  switch (op) {
    case '+': return a + b;
    case '-': return a - b;
    case '*': return checkBig(a * b);
    case '/': return trueDivInt(a, b);
    case '//': return floorDivInt(a, b);
    case '%': return modInt(a, b);
    case '**': return powInt(a, b);
    case '&': return a & b;
    case '|': return a | b;
    case '^': return a ^ b;
    case '<<':
      if (b < 0n) raise('ValueError', 'negative shift count');
      if (b > BigInt(LIMITS.bits)) bail('shift too large');
      return checkBig(a << b);
    case '>>':
      if (b < 0n) raise('ValueError', 'negative shift count');
      return b > 100_000n ? (a < 0n ? -1n : 0n) : a >> b;
    default: return badOperand(op, a, b);
  }
}
function floatOp(op, a, b) {
  const x = toFloat(a), y = toFloat(b);
  switch (op) {
    case '+': return x + y;
    case '-': return x - y;
    case '*': return x * y;
    case '/': if (y === 0) raise('ZeroDivisionError', 'division by zero', typeof a !== 'number' && typeof b !== 'number'); return x / y;
    case '//': return floatFloorDiv(x, y);
    case '%': return floatMod(x, y);
    case '**': return powFloat(x, y);
    default: return badOperand(op, a, b);
  }
}
function badOperand(op, a, b) {
  const sym = op === '**' ? '** or pow()' : op;
  raise('TypeError', `unsupported operand type(s) for ${sym}: '${typeName(a)}' and '${typeName(b)}'`);
}

// ------------------------------------------------------------------ strings

const WS = /[\t\n\v\f\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]/;
const isWs = (c) => WS.test(c);
const PRINTABLE = /^[\p{L}\p{M}\p{N}\p{P}\p{S}]$/u;
const hex = (n, w) => n.toString(16).padStart(w, '0');
function strRepr(s) {
  const q = s.includes("'") && !s.includes('"') ? '"' : "'";
  let out = q;
  for (const ch of s) {
    const c = ch.codePointAt(0);
    if (ch === q || ch === '\\') out += `\\${ch}`;
    else if (ch === '\n') out += '\\n';
    else if (ch === '\r') out += '\\r';
    else if (ch === '\t') out += '\\t';
    else if (c < 0x20 || c === 0x7f) out += `\\x${hex(c, 2)}`;
    else if (c < 0x7f || PRINTABLE.test(ch)) out += ch;
    else out += c < 0x100 ? `\\x${hex(c, 2)}` : c < 0x10000 ? `\\u${hex(c, 4)}` : `\\U${hex(c, 8)}`;
  }
  return out + q;
}
const hasAstral = (s) => /[\ud800-\udfff]/.test(s);
function checkStr(s) { if (s.length > LIMITS.items) bail('string too long'); return s; }

// ------------------------------------------------------------------ hashing, sets, equality, order

function hashKey(v) {
  switch (typeof v) {
    case 'bigint': return `n${v}`;
    case 'boolean': return v ? 'n1' : 'n0';
    case 'number': return Number.isInteger(v) ? `n${BigInt(v)}` : `f${v}`;
    case 'string': return `s${JSON.stringify(v)}`;
    default:
  }
  if (v === null) return 'N';
  if (v instanceof Tuple) return `t(${v.a.map(hashKey).join(',')})`;
  if (Array.isArray(v) || v instanceof PDict || v instanceof PSet) raise('TypeError', `unhashable type: '${typeName(v)}'`, false);
  if (v instanceof PType) return `T${v.name}`;
  return bail('hashing this value');
}

// CPython's set layout for ints inserted one by one (8 slots, 9 linear probes, perturbed jumps, resize at 3/5 fill).
function setReplay(keys, presized = 0) {
  let mask = presized ? presized - 1 : 7, table = new Array(presized || 8).fill(null), fill = 0;
  const insert = (tbl, msk, k) => {
    let i = Number(k & BigInt(msk)), perturb = k;
    for (;;) {
      if (tbl[i] === null) return (tbl[i] = k, void 0);
      if (i + 9 <= msk) for (let j = 1; j <= 9; j++) if (tbl[i + j] === null) return (tbl[i + j] = k, void 0);
      perturb >>= 5n;
      i = Number((BigInt(i) * 5n + 1n + perturb) & BigInt(msk));
    }
  };
  for (const k of keys) {
    // set_add_entry also probes for an equal key first; the keys here are distinct, so only free slots matter
    let i = Number(k & BigInt(mask)), perturb = k, placed = false;
    while (!placed) {
      if (table[i] === null) { table[i] = k; placed = true; break; }
      if (i + 9 <= mask) for (let j = 1; j <= 9; j++) if (table[i + j] === null) { table[i + j] = k; placed = true; break; }
      if (placed) break;
      perturb >>= 5n;
      i = Number((BigInt(i) * 5n + 1n + perturb) & BigInt(mask));
    }
    fill++;
    if (!presized && fill * 5 >= mask * 3) {
      const minused = fill > 50_000 ? fill * 2 : fill * 4;
      let size = 8;
      while (size <= minused) size <<= 1;
      const next = new Array(size).fill(null);
      for (const old of table) if (old !== null) insert(next, size - 1, old);
      table = next; mask = size - 1;
    }
  }
  return table.filter((k) => k !== null);
}
function setItems(s) {
  const items = [...s.m.values()];
  if (items.length <= 1) return items;
  if (s.hist && items.length === s.hist.length) return (s.lit ? literalOrder(s.hist) : setReplay(s.hist)).map((k) => s.m.get(`n${k}`));
  if (s.safe && items.every((x) => isInt(x) && big(x) >= 0n && big(x) < 8n)) return items.sort((a, b) => (big(a) < big(b) ? -1 : 1));
  return bail('set order');
}
function setAdd(s, x) {
  const k = hashKey(x);
  if (s.m.has(k)) return;
  s.m.set(k, x);
  if (s.lit) s.hist = null;
  if (s.hist) { if (isInt(x) && big(x) >= 0n && big(x) < (1n << 60n)) s.hist.push(big(x)); else s.hist = null; }
  if (!(isInt(x) && big(x) >= 0n && big(x) < 8n)) s.safe = false;
  if (s.m.size > LIMITS.items) bail('set too large');
}
function setRemove(s, x) {
  s.m.delete(hashKey(x));
  s.hist = null; // layout after a removal is not replayed
}
const isConstNode = (e) => e.k === 'const' || (e.k === 'un' && e.x.k === 'const');
// {1, 2, 3} with three or more constants is built by merging a frozenset into a presized table (not by adding one by one).
function newSetLiteral(node, items) {
  const s = newSet(items);
  if (s.hist && s.m.size >= 3 && node.elts.every(isConstNode)) s.lit = true;
  return s;
}
function literalOrder(keys) {
  const frozen = setReplay(keys), n = frozen.length;
  if (n * 5 < 21) return frozen;
  let size = 8;
  while (size <= n * 2) size <<= 1;
  if (size - 1 === tableMask(keys)) return frozen;
  return setReplay(frozen, size);
}
function tableMask(keys) { // mask of the table that adding `keys` one by one ends with
  let mask = 7, fill = 0;
  for (let i = 0; i < keys.length; i++) {
    fill++;
    if (fill * 5 >= mask * 3) { const minused = fill > 50_000 ? fill * 2 : fill * 4; let size = 8; while (size <= minused) size <<= 1; mask = size - 1; }
  }
  return mask;
}
function newSet(items, replay = true) {
  const s = new PSet();
  if (!replay) s.hist = null;
  for (const x of items) setAdd(s, x);
  return s;
}
const derivedSet = (items, ...from) => { const s = newSet(items, false); s.safe = s.safe && from.every((f) => f.safe); return s; };

function numEq(a, b) { return typeof a === 'boolean' ? numEq(big(a), b) : typeof b === 'boolean' ? numEq(a, big(b)) : a == b; } // eslint-disable-line eqeqeq
function pyEq(a, b) {
  if (isNum(a)) return isNum(b) && numEq(a, b);
  if (typeof a === 'string') return a === b;
  if (a === null || b === null) return a === b;
  if (Array.isArray(a)) return Array.isArray(b) && a.length === b.length && a.every((x, i) => pyEq(x, b[i]));
  if (a instanceof Tuple) return b instanceof Tuple && a.a.length === b.a.length && a.a.every((x, i) => pyEq(x, b.a[i]));
  if (a instanceof PDict) {
    if (!(b instanceof PDict) || a.m.size !== b.m.size) return false;
    for (const [k, [, v]] of a.m) { const o = b.m.get(k); if (!o || !pyEq(v, o[1])) return false; }
    return true;
  }
  if (a instanceof PSet) return b instanceof PSet && a.m.size === b.m.size && [...a.m.keys()].every((k) => b.m.has(k));
  if (a instanceof PRange) return b instanceof PRange && pyEq(rangeList(a), rangeList(b));
  return a === b;
}
function cmpFail(op, a, b) { raise('TypeError', `'${op}' not supported between instances of '${typeName(a)}' and '${typeName(b)}'`); }
// a < b (and <=, >, >= through swapping) for numbers, strings, lists and tuples.
function lt(a, b, op = '<') {
  if (isNum(a) && isNum(b)) return big0(a) < big0(b);
  if (typeof a === 'string' && typeof b === 'string') return a < b;
  const seqA = Array.isArray(a) ? a : a instanceof Tuple ? a.a : null, seqB = Array.isArray(b) ? b : b instanceof Tuple ? b.a : null;
  if (seqA && seqB && Array.isArray(a) === Array.isArray(b)) {
    const n = Math.min(seqA.length, seqB.length);
    for (let i = 0; i < n; i++) if (!pyEq(seqA[i], seqB[i])) return lt(seqA[i], seqB[i], op);
    return seqA.length < seqB.length;
  }
  return cmpFail(op, a, b);
}
const big0 = (v) => (typeof v === 'boolean' ? (v ? 1 : 0) : v); // loose < between BigInt and Number is exact
function le(a, b, op = '<=') {
  if (isNum(a) && isNum(b)) return big0(a) <= big0(b);
  if (typeof a === 'string' && typeof b === 'string') return a <= b;
  if (a instanceof PSet && b instanceof PSet) return [...a.m.keys()].every((k) => b.m.has(k));
  const seqA = Array.isArray(a) ? a : a instanceof Tuple ? a.a : null, seqB = Array.isArray(b) ? b : b instanceof Tuple ? b.a : null;
  if (seqA && seqB && Array.isArray(a) === Array.isArray(b)) return !lt(b, a, op);
  return cmpFail(op, a, b);
}
function compare(op, a, b) {
  switch (op) {
    case '==': return pyEq(a, b);
    case '!=': return !pyEq(a, b);
    case '<': return a instanceof PSet && b instanceof PSet ? a.m.size < b.m.size && le(a, b) : lt(a, b, '<');
    case '<=': return le(a, b, '<=');
    case '>': return b instanceof PSet && a instanceof PSet ? b.m.size < a.m.size && le(b, a) : lt(b, a, '>');
    case '>=': return le(b, a, '>=');
    default: return bail(`operator ${op}`);
  }
}
const sortCmp = (a, b) => {
  try { return lt(a, b) ? -1 : lt(b, a) ? 1 : 0; } catch (e) { if (e instanceof Raised) e.exc.stable = false; throw e; }
};

function truthy(v) {
  switch (typeof v) {
    case 'boolean': return v;
    case 'bigint': return v !== 0n;
    case 'number': return v !== 0;
    case 'string': return v.length > 0;
    default:
  }
  if (v === null) return false;
  if (Array.isArray(v)) return v.length > 0;
  if (v instanceof Tuple) return v.a.length > 0;
  if (v instanceof PDict || v instanceof PSet) return v.m.size > 0;
  if (v instanceof PRange) return rangeLen(v) > 0n;
  if (v instanceof PView) return v.d.m.size > 0;
  return true;
}

// ------------------------------------------------------------------ ranges and iteration

function rangeLen(r) {
  const { start, stop, step } = r;
  if (step > 0n) return start < stop ? (stop - start + step - 1n) / step : 0n;
  return start > stop ? (start - stop - step - 1n) / -step : 0n;
}
function rangeList(r) {
  const n = rangeLen(r);
  if (n > BigInt(LIMITS.items)) bail('range too long');
  const out = [];
  for (let i = 0n, x = r.start; i < n; i++, x += r.step) out.push(x);
  return out;
}
function arrayIter(a) { let i = 0; return new PIter(() => (i < a.length ? { done: false, value: a[i++] } : { done: true, value: undefined })); }
function iterOf(v) {
  if (v instanceof PIter) return v;
  if (Array.isArray(v)) return arrayIter(v);
  if (v instanceof Tuple) return arrayIter(v.a);
  if (typeof v === 'string') { let i = 0; return new PIter(() => (i < v.length ? { done: false, value: v[i++] } : { done: true, value: undefined })); }
  if (v instanceof PRange) {
    let x = v.start;
    return new PIter(() => { if (v.step > 0n ? x < v.stop : x > v.stop) { const value = x; x += v.step; return { done: false, value }; } return { done: true, value: undefined }; });
  }
  if (v instanceof PDict) {
    const size = v.m.size, it = v.m.values();
    return new PIter(() => {
      if (v.m.size !== size) raise('RuntimeError', 'dictionary changed size during iteration', false);
      const r = it.next();
      return r.done ? r : { done: false, value: r.value[0] };
    });
  }
  if (v instanceof PSet) return arrayIter(setItems(v));
  if (v instanceof PView) {
    const d = v.d, size = d.m.size, it = d.m.values();
    return new PIter(() => {
      if (d.m.size !== size) raise('RuntimeError', 'dictionary changed size during iteration', false);
      const r = it.next();
      if (r.done) return r;
      const [k, val] = r.value;
      return { done: false, value: v.kind === 'keys' ? k : v.kind === 'values' ? val : new Tuple([k, val]) };
    });
  }
  return raise('TypeError', `'${typeName(v)}' object is not iterable`);
}
// All items of an iterable, in Python's order (a set whose order cannot be known stops the run).
function toArray(v) {
  if (Array.isArray(v)) { tick(v.length); return v.slice(); }
  if (v instanceof Tuple) { tick(v.a.length); return v.a.slice(); }
  if (v instanceof PRange) { tick(Number(rangeLen(v))); return rangeList(v); }
  const it = iterOf(v), out = [];
  for (let r = it.next(); !r.done; r = it.next()) {
    out.push(r.value);
    tick();
    if (out.length > LIMITS.items) bail('too many items');
  }
  return out;
}
// Items whose order does not change the result (min, max, sorted, sum of ints, membership).
const toArrayUnordered = (v) => (v instanceof PSet ? [...v.m.values()] : toArray(v));

// ------------------------------------------------------------------ repr and str

function repr(v, depth = 0) {
  if (depth > 30) bail('nesting too deep');
  switch (typeof v) {
    case 'bigint': return intStr(v);
    case 'boolean': return v ? 'True' : 'False';
    case 'number': return floatRepr(v);
    case 'string': return strRepr(v);
    default:
  }
  if (v === null) return 'None';
  const r = (x) => repr(x, depth + 1);
  if (Array.isArray(v)) return `[${v.map(r).join(', ')}]`;
  if (v instanceof Tuple) return v.a.length === 1 ? `(${r(v.a[0])},)` : `(${v.a.map(r).join(', ')})`;
  if (v instanceof PDict) return `{${[...v.m.values()].map(([k, x]) => `${r(k)}: ${r(x)}`).join(', ')}}`;
  if (v instanceof PSet) return v.m.size === 0 ? 'set()' : `{${setItems(v).map(r).join(', ')}}`;
  if (v instanceof PRange) return v.step === 1n ? `range(${v.start}, ${v.stop})` : `range(${v.start}, ${v.stop}, ${v.step})`;
  if (v instanceof PType) return `<class '${v.name}'>`;
  if (v instanceof PBuiltin) return `<built-in function ${v.name}>`;
  if (v instanceof PView) return `dict_${v.kind}(${r([...iterOfArray(v)])})`;
  if (v instanceof PExc) return `${v.type}(${v.args.map(r).join(', ')})`;
  return bail(`repr of ${typeName(v)}`);
}
const iterOfArray = (v) => toArray(v);
function excStr(e) {
  if (!e.stable) bail('exception message differs between Python versions');
  if (e.args.length === 0) return '';
  if (e.args.length === 1) return e.type === 'KeyError' ? repr(e.args[0]) : str(e.args[0]);
  return repr(new Tuple(e.args));
}
function str(v) {
  if (typeof v === 'string') return v;
  if (v instanceof PExc) return excStr(v);
  return repr(v);
}

// ------------------------------------------------------------------ format specs, %, str.format

const SPEC = /^(?:([\s\S])?([<>=^]))?([+\- ])?(#)?(0)?(\d+)?([,_])?(?:\.(\d+))?([a-zA-Z%])?$/;
function groupDigits(digits, sep, size = 3) {
  let out = '';
  for (let i = 0; i < digits.length; i++) { if (i && (digits.length - i) % size === 0) out += sep; out += digits[i]; }
  return out;
}
function formatSpec(v, spec) {
  if (spec === '') return str(v);
  const m = SPEC.exec(spec);
  if (!m) return bail('format spec');
  let [, fill, align, sign, alt, zero, width, group, prec, type] = m;
  width = width ? Number(width) : 0;
  prec = prec === undefined ? undefined : Number(prec);
  if (width > 1000 || (prec !== undefined && prec > 1000)) bail('format too wide');
  let body, prefix = '', defAlign = '>';
  if (typeof v === 'string' && !type) type = 's';
  if (type === 's' || v === null || Array.isArray(v) || v instanceof Tuple || v instanceof PDict || v instanceof PSet || v instanceof PRange) {
    if (type !== undefined && type !== 's') raise('TypeError', 'unsupported format string passed to ' + typeName(v) + '.__format__', false);
    if (typeof v !== 'string' && type === 's' && !(v instanceof Tuple || Array.isArray(v) || v instanceof PDict)) bail('format of this value');
    if (sign || alt || group || (zero && !align)) bail('format flags on a string');
    body = str(v);
    if (prec !== undefined) body = body.slice(0, prec);
    defAlign = '<';
  } else if (isNum(v)) {
    const isFloatVal = typeof v === 'number';
    if (typeof v === 'boolean' && !type) { body = str(v); defAlign = '<'; if (sign || alt || group || zero || prec !== undefined) bail('format flags on a bool'); }
    else {
      let neg, digits;
      const asFloat = isFloatVal || (type !== undefined && 'fFeEgG%'.includes(type));
      if (asFloat) {
        const x = toFloat(v);
        if (type === 'e' || type === 'E' || type === 'g' || type === 'G' || type === 'n') bail('e/g format');
        if (!type && prec !== undefined) bail('precision without a type');
        neg = negative(x) && !Number.isNaN(x);
        const p = prec ?? 6;
        if (!type) digits = floatRepr(Math.abs(x));
        else if (type === '%') digits = `${fixedStr(Math.abs(x * 100), p)}%`;
        else digits = fixedStr(Math.abs(x), p);
        if (type === 'F') digits = digits.toUpperCase();
        if (group && /^\d/.test(digits)) { const [ip, ...rest] = digits.split('.'); digits = [groupDigits(ip, group), ...rest].join('.'); }
        if (alt) bail('# on float');
      } else {
        if (type && !'dxXobcn'.includes(type)) raise('ValueError', `Unknown format code '${type}' for object of type 'int'`, false);
        if (type === 'c' || type === 'n') bail('c/n format');
        if (prec !== undefined) raise('ValueError', 'Precision not allowed in integer format specifier', false);
        const b = big(v);
        neg = b < 0n;
        const a = neg ? -b : b;
        const radix = { x: 16, X: 16, o: 8, b: 2 }[type] ?? 10;
        digits = a.toString(radix);
        if (type === 'X') digits = digits.toUpperCase();
        if (digits.length > LIMITS.digits) bail('int too long to print');
        if (group) digits = groupDigits(digits, group, radix === 10 ? 3 : 4);
        if (alt && radix !== 10) prefix = `0${type}`;
      }
      prefix = (neg ? '-' : sign === '+' ? '+' : sign === ' ' ? ' ' : '') + prefix;
      if (zero && !align) { fill = '0'; align = '='; }
      body = digits;
    }
  } else bail('format of this value');
  fill ??= ' ';
  if (fill.length !== 1) bail('fill');
  align ??= defAlign;
  const text = prefix + body;
  const pad = Math.max(0, width - text.length);
  if (!pad) return text;
  switch (align) {
    case '<': return text + fill.repeat(pad);
    case '>': return fill.repeat(pad) + text;
    case '^': return fill.repeat(Math.floor(pad / 2)) + text + fill.repeat(pad - Math.floor(pad / 2));
    default: return prefix + fill.repeat(pad) + body;
  }
}
// "%d items" % x
function percentFormat(fmt, arg) {
  const args = arg instanceof Tuple ? arg.a : [arg];
  if (arg instanceof PDict) bail('% with a dict');
  let ai = 0, out = '';
  const re = /%([#0\- +]*)(\d+)?(?:\.(\d+))?([hlL])?([diouxXeEfFgGcrsa%])|%/g;
  let last = 0;
  for (let m; (m = re.exec(fmt)) !== null;) {
    out += fmt.slice(last, m.index);
    last = re.lastIndex;
    if (m[5] === undefined) raise('ValueError', 'incomplete format', false);
    const [, flags, w, p, , conv] = m;
    if (conv === '%') { out += '%'; continue; }
    if (ai >= args.length) raise('TypeError', 'not enough arguments for format string');
    const v = args[ai++];
    let text;
    const prec = p === undefined ? undefined : Number(p);
    if (conv === 's' || conv === 'r') {
      text = conv === 's' ? str(v) : repr(v);
      if (prec !== undefined) text = text.slice(0, prec);
      out += pad(text, w, flags, false);
    } else if (conv === 'c') {
      text = typeof v === 'string' && v.length === 1 ? v : isInt(v) ? String.fromCodePoint(Number(big(v))) : raise('TypeError', '%c requires int or char', false);
      out += pad(text, w, flags, false);
    } else if ('di'.includes(conv) || conv === 'u') {
      if (!isNum(v)) raise('TypeError', `%${conv} format: a real number is required, not ${typeName(v)}`, false);
      const n = typeof v === 'number' ? floatToInt(v) : big(v);
      out += pad(signed(n < 0n ? -n : n, n < 0n, flags), w, flags, true);
    } else if ('xXo'.includes(conv)) {
      if (!isInt(v)) raise('TypeError', `%${conv} format: an integer is required, not ${typeName(v)}`, false);
      const n = big(v);
      const radix = conv === 'o' ? 8 : 16;
      let d = (n < 0n ? -n : n).toString(radix);
      if (conv === 'X') d = d.toUpperCase();
      if (flags.includes('#')) d = (conv === 'o' ? '0o' : `0${conv}`) + d;
      out += pad(signed(d, n < 0n, flags, true), w, flags, true);
    } else if ('fF'.includes(conv)) {
      if (!isNum(v)) raise('TypeError', `must be real number, not ${typeName(v)}`, false);
      const x = toFloat(v);
      out += pad(signed(fixedStr(Math.abs(x), prec ?? 6), negative(x) && !Number.isNaN(x), flags, true), w, flags, true);
    } else bail(`% conversion ${conv}`);
  }
  out += fmt.slice(last);
  if (ai < args.length) raise('TypeError', 'not all arguments converted during string formatting');
  return out;
}
function signed(d, neg, flags) { return (neg ? '-' : flags.includes('+') ? '+' : flags.includes(' ') ? ' ' : '') + d; }
function pad(text, w, flags, numeric) {
  const width = w === undefined ? 0 : Number(w);
  if (text.length >= width) return text;
  if (flags.includes('-')) return text + ' '.repeat(width - text.length);
  if (numeric && flags.includes('0')) {
    const m = /^([+\- ]?(?:0[xXo])?)(.*)$/.exec(text);
    return m[1] + '0'.repeat(width - text.length) + m[2];
  }
  return ' '.repeat(width - text.length) + text;
}
function floatToInt(x) {
  if (!Number.isFinite(x)) raise('OverflowError', 'cannot convert float infinity to integer', false);
  return BigInt(Math.trunc(x));
}
// "{} and {name:>5}".format(...)
function strFormat(fmt, args, kws) {
  let out = '', auto = 0;
  for (let i = 0; i < fmt.length; i++) {
    const c = fmt[i];
    if (c === '}') { if (fmt[i + 1] === '}') { out += '}'; i++; continue; } raise('ValueError', "Single '}' encountered in format string", false); }
    if (c !== '{') { out += c; continue; }
    if (fmt[i + 1] === '{') { out += '{'; i++; continue; }
    let depth = 1, j = i + 1;
    for (; j < fmt.length && depth; j++) { if (fmt[j] === '{') depth++; else if (fmt[j] === '}') depth--; }
    if (depth) raise('ValueError', "expected '}' before end of string", false);
    const field = fmt.slice(i + 1, j - 1);
    i = j - 1;
    const m = /^([^!:.[]*)(?:!([rs]))?(?::([\s\S]*))?$/.exec(field);
    if (!m) bail('format field');
    const [, name, conv, specRaw = ''] = m;
    let v;
    if (name === '') v = args[auto++];
    else if (/^\d+$/.test(name)) v = args[Number(name)];
    else v = kws.get(name);
    if (v === undefined) raise(name === '' || /^\d+$/.test(name) ? 'IndexError' : 'KeyError', name === '' || /^\d+$/.test(name) ? 'Replacement index out of range for positional args tuple' : name, false);
    if (conv === 'r') v = repr(v); else if (conv === 's') v = str(v);
    const spec = specRaw.includes('{') ? strFormat(specRaw, args, kws) : specRaw;
    out += formatSpec(v, spec);
    if (out.length > LIMITS.items) bail('string too long');
  }
  return out;
}

// ------------------------------------------------------------------ tokenizer

const KEYWORDS = new Set(['False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue', 'def', 'del', 'elif', 'else', 'except', 'finally', 'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal', 'not', 'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield']);
const OPS = ['**=', '//=', '>>=', '<<=', '...', '->', ':=', '==', '!=', '<=', '>=', '**', '//', '<<', '>>', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '@=', '+', '-', '*', '/', '%', '@', '&', '|', '^', '~', '<', '>', '(', ')', '[', ']', '{', '}', ',', ':', '.', ';', '='];
const NUM_RE = /^(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?[jJ]?)/;
const ID_RE = /^[\p{L}_][\p{L}\p{N}_]*/u;

function tokenize(src) {
  const toks = [], indents = [0], n = src.length;
  let i = 0, line = 1, depth = 0, lineStart = true;
  const push = (t, v, extra) => toks.push({ t, v, line, ...extra });
  while (i < n) {
    if (lineStart && depth === 0) {
      let col = 0, j = i;
      for (; j < n; j++) { const c = src[j]; if (c === ' ') col++; else if (c === '\t') col = (Math.floor(col / 8) + 1) * 8; else if (c === '\f') col = 0; else break; }
      if (j >= n) break;
      if (src[j] === '\n' || src[j] === '#') { while (j < n && src[j] !== '\n') j++; i = j + 1; line++; continue; }
      i = j; lineStart = false;
      if (col > indents.at(-1)) { indents.push(col); push('indent'); }
      else {
        while (col < indents.at(-1)) { indents.pop(); push('dedent'); }
        if (col !== indents.at(-1)) syntax('unindent does not match any outer indentation level', line);
      }
    }
    const c = src[i];
    if (c === ' ' || c === '\t' || c === '\f') { i++; continue; }
    if (c === '#') { while (i < n && src[i] !== '\n') i++; continue; }
    if (c === '\\' && src[i + 1] === '\n') { i += 2; line++; continue; }
    if (c === '\n') {
      if (depth > 0) { line++; i++; continue; }
      push('nl'); line++; i++; lineStart = true; continue;
    }
    const rest = src.slice(i, i + 4);
    const sm = /^([rRuUfFbB]{0,2})('''|"""|'|")/.exec(rest);
    if (sm && (sm[1] === '' || /^(?:r|u|f|b|rb|br|fr|rf)$/i.test(sm[1]))) {
      const prefix = sm[1].toLowerCase(), quote = sm[2];
      if (prefix.includes('b')) bail('bytes literal');
      let j = i + sm[0].length, body = '';
      const startLine = line;
      for (;;) {
        if (j >= n) syntax('unterminated string', startLine);
        const ch = src[j];
        if (ch === '\\' && j + 1 < n) { body += ch + src[j + 1]; if (src[j + 1] === '\n') line++; j += 2; continue; }
        if (src.startsWith(quote, j)) break;
        if (ch === '\n') { if (quote.length === 1) syntax('unterminated string', startLine); line++; }
        body += ch; j++;
      }
      toks.push({ t: 'str', raw: body, f: prefix.includes('f'), r: prefix.includes('r'), line: startLine });
      i = j + quote.length;
      continue;
    }
    if (/[0-9]/.test(c) || (c === '.' && /[0-9]/.test(src[i + 1] ?? ''))) {
      const m = NUM_RE.exec(src.slice(i, i + 200));
      const text = m[0];
      if (/[jJ]$/.test(text)) bail('complex number');
      i += text.length;
      if (/^[\p{L}_]/u.test(src[i] ?? '')) syntax('invalid number', line);
      if (/^0[xXbBoO]/.test(text)) { push('num', BigInt(text.replace(/_/g, ''))); continue; }
      const clean = text.replace(/_/g, '');
      if (/[.eE]/.test(clean)) push('num', Number(clean), { float: true });
      else { if (/^0\d/.test(clean)) syntax('leading zeros in decimal integer literals are not permitted', line); push('num', BigInt(clean)); }
      continue;
    }
    const idm = ID_RE.exec(src.slice(i, i + 200));
    if (idm) {
      i += idm[0].length;
      push(KEYWORDS.has(idm[0]) ? 'kw' : 'name', idm[0]);
      continue;
    }
    const op = OPS.find((o) => src.startsWith(o, i));
    if (!op) syntax(`unexpected character ${JSON.stringify(c)}`, line);
    if ('([{'.includes(op)) depth++;
    else if (')]}'.includes(op)) depth = Math.max(0, depth - 1);
    push('op', op);
    i += op.length;
  }
  if (toks.length && toks.at(-1).t !== 'nl') push('nl');
  while (indents.length > 1) { indents.pop(); push('dedent'); }
  push('end');
  return toks;
}

// Escape sequences of a non-raw string literal.
function unescape(raw, line) {
  if (!raw.includes('\\')) return raw;
  let out = '';
  for (let i = 0; i < raw.length; i++) {
    const c = raw[i];
    if (c !== '\\') { out += c; continue; }
    const d = raw[++i];
    switch (d) {
      case '\n': break;
      case '\\': out += '\\'; break;
      case "'": out += "'"; break;
      case '"': out += '"'; break;
      case 'n': out += '\n'; break;
      case 't': out += '\t'; break;
      case 'r': out += '\r'; break;
      case 'a': out += '\x07'; break;
      case 'b': out += '\b'; break;
      case 'f': out += '\f'; break;
      case 'v': out += '\v'; break;
      case 'x': case 'u': case 'U': {
        const len = d === 'x' ? 2 : d === 'u' ? 4 : 8, h = raw.slice(i + 1, i + 1 + len);
        if (h.length !== len || !/^[0-9a-fA-F]+$/.test(h)) syntax('bad escape', line);
        const cp = parseInt(h, 16);
        if (cp > 0xffff) bail('astral character');
        out += String.fromCharCode(cp); i += len; break;
      }
      case 'N': return bail('named unicode escape');
      default:
        if (d >= '0' && d <= '7') {
          let o = d;
          while (o.length < 3 && raw[i + 1] >= '0' && raw[i + 1] <= '7') o += raw[++i];
          out += String.fromCharCode(parseInt(o, 8));
        } else out += `\\${d ?? ''}`;
    }
  }
  return out;
}

// ------------------------------------------------------------------ parser

const AUG = new Set(['+=', '-=', '*=', '/=', '//=', '%=', '**=', '&=', '|=', '^=', '>>=', '<<=']);

function targetNames(t, out) {
  if (t.k === 'name') out.add(t.id);
  else if (t.k === 'tuple' || t.k === 'list') t.elts.forEach((x) => targetNames(x, out));
  else if (t.k === 'star') targetNames(t.x, out);
}
// Names a function body binds (so they are local), and its global / nonlocal declarations.
function scanBody(stmts, bound, globals, nonlocals) {
  for (const s of stmts) {
    switch (s.k) {
      case 'assign': s.targets.forEach((t) => targetNames(t, bound)); break;
      case 'aug': case 'ann': targetNames(s.target, bound); break;
      case 'for': targetNames(s.target, bound); scanBody(s.body, bound, globals, nonlocals); scanBody(s.orelse, bound, globals, nonlocals); break;
      case 'while': case 'if': scanBody(s.body, bound, globals, nonlocals); scanBody(s.orelse, bound, globals, nonlocals); break;
      case 'try':
        scanBody(s.body, bound, globals, nonlocals);
        for (const h of s.handlers) { if (h.name) bound.add(h.name); scanBody(h.body, bound, globals, nonlocals); }
        scanBody(s.orelse, bound, globals, nonlocals); scanBody(s.final, bound, globals, nonlocals); break;
      case 'def': bound.add(s.name); break;
      case 'import': s.names.forEach((n) => bound.add(n.as)); break;
      case 'global': s.names.forEach((n) => globals.add(n)); break;
      case 'nonlocal': s.names.forEach((n) => nonlocals.add(n)); break;
      case 'del': s.targets.forEach((t) => targetNames(t, bound)); break;
      default:
    }
  }
}
function scopeOf(params, body) {
  const bound = new Set(), globals = new Set(), nonlocals = new Set();
  for (const p of [...params.pos, ...params.kwonly]) bound.add(p.name);
  if (params.varargs) bound.add(params.varargs);
  if (params.kwargs) bound.add(params.kwargs);
  if (Array.isArray(body)) scanBody(body, bound, globals, nonlocals);
  const locals = new Set([...bound].filter((n) => !globals.has(n) && !nonlocals.has(n)));
  return { locals, globals: globals.size ? globals : null, nonlocals: nonlocals.size ? nonlocals : null };
}

class Parser {
  constructor(toks) { this.t = toks; this.p = 0; }
  get tok() { return this.t[this.p]; }
  err(m) { return syntax(m, this.tok.line); }
  isOp(v) { const k = this.t[this.p]; return k.t === 'op' && k.v === v; }
  isKw(v) { const k = this.t[this.p]; return k.t === 'kw' && k.v === v; }
  acceptOp(v) { if (this.isOp(v)) { this.p++; return true; } return false; }
  acceptKw(v) { if (this.isKw(v)) { this.p++; return true; } return false; }
  op(v) { if (!this.isOp(v)) this.err(`expected '${v}'`); return this.t[this.p++]; }
  kw(v) { if (!this.isKw(v)) this.err(`expected '${v}'`); return this.t[this.p++]; }
  name() { if (this.tok.t !== 'name') this.err('expected a name'); return this.t[this.p++].v; }

  program() {
    const body = [];
    while (this.tok.t !== 'end') { if (this.tok.t === 'nl') { this.p++; continue; } if (this.tok.t === 'indent') this.err('unexpected indent'); this.stmt(body); }
    return body;
  }
  done(node, line) { node.line = line; node.endLine = this.t[this.p - 1].line; node.multi = node.endLine > line; return node; }

  stmt(out) {
    const t = this.tok;
    if (t.t === 'kw') {
      switch (t.v) {
        case 'if': out.push(this.ifStmt()); return;
        case 'while': out.push(this.whileStmt()); return;
        case 'for': out.push(this.forStmt()); return;
        case 'def': out.push(this.defStmt()); return;
        case 'try': out.push(this.tryStmt()); return;
        case 'class': case 'with': case 'async': case 'await': case 'yield': return bail(`${t.v} statement`);
        default:
      }
    }
    if (t.t === 'op' && t.v === '@') bail('decorator');
    if (t.t === 'name' && t.v === 'match' && /^(?:name|num|str)$/.test(this.t[this.p + 1].t) && this.t[this.p + 2]?.v === ':') bail('match statement');
    this.simpleLine(out);
  }
  simpleLine(out) {
    for (;;) {
      out.push(this.simple());
      if (this.acceptOp(';')) { if (this.tok.t === 'nl' || this.tok.t === 'end') break; continue; }
      break;
    }
    if (this.tok.t === 'nl') this.p++;
    else if (this.tok.t !== 'end') this.err('invalid syntax');
  }
  block() {
    this.op(':');
    const body = [];
    if (this.tok.t === 'nl') {
      this.p++;
      if (this.tok.t !== 'indent') this.err('expected an indented block');
      this.p++;
      while (this.tok.t !== 'dedent' && this.tok.t !== 'end') { if (this.tok.t === 'nl') { this.p++; continue; } this.stmt(body); }
      if (this.tok.t === 'dedent') this.p++;
    } else this.simpleLine(body);
    return body;
  }
  ifStmt() {
    const line = this.tok.line;
    this.p++;
    const test = this.test();
    this.op(':'); this.p--; // header ends at the colon
    const head = this.done({ k: 'if', test }, line);
    head.body = this.block();
    head.orelse = [];
    if (this.isKw('elif')) head.orelse = [this.ifStmt()];
    else if (this.isKw('else')) { this.p++; head.orelse = this.block(); }
    return head;
  }
  whileStmt() {
    const line = this.tok.line;
    this.p++;
    const test = this.test();
    this.op(':'); this.p--;
    const s = this.done({ k: 'while', test }, line);
    s.body = this.block();
    s.orelse = this.acceptKw('else') ? this.block() : [];
    return s;
  }
  forStmt() {
    const line = this.tok.line;
    this.p++;
    const target = this.convertTarget(this.targetList());
    this.kw('in');
    const iter = this.testListStar();
    this.op(':'); this.p--;
    const s = this.done({ k: 'for', target, iter }, line);
    s.body = this.block();
    s.orelse = this.acceptKw('else') ? this.block() : [];
    return s;
  }
  defStmt() {
    const line = this.tok.line;
    this.p++;
    const name = this.name();
    this.op('(');
    const params = this.params(')');
    this.op(')');
    if (this.acceptOp('->')) this.test();
    this.op(':'); this.p--;
    const s = this.done({ k: 'def', name, params }, line);
    s.body = this.block();
    Object.assign(s, scopeOf(params, s.body));
    return s;
  }
  tryStmt() {
    const line = this.tok.line;
    this.p++;
    const s = this.done({ k: 'try', handlers: [], orelse: [], final: [] }, line);
    s.body = this.block();
    while (this.isKw('except')) {
      const hl = this.tok.line;
      this.p++;
      if (this.isOp('*')) bail('except*');
      let type = null, name = null;
      if (!this.isOp(':')) { type = this.test(); if (this.acceptKw('as')) name = this.name(); }
      s.handlers.push({ type, name, body: this.block(), line: hl });
    }
    if (this.isKw('else')) { if (!s.handlers.length) this.err('invalid syntax'); this.p++; s.orelse = this.block(); }
    if (this.isKw('finally')) { this.p++; s.final = this.block(); }
    if (!s.handlers.length && !s.final.length) this.err("expected 'except' or 'finally' block");
    return s;
  }
  params(end) {
    const r = { pos: [], varargs: null, kwonly: [], kwargs: null };
    let star = false;
    while (!this.isOp(end)) {
      if (this.isOp('/')) bail('positional-only parameters');
      if (this.acceptOp('**')) r.kwargs = this.name();
      else if (this.acceptOp('*')) { star = true; if (this.tok.t === 'name') r.varargs = this.name(); }
      else {
        const name = this.name();
        if (end === ')' && this.acceptOp(':')) this.test();
        const def = this.acceptOp('=') ? this.test() : null;
        (star ? r.kwonly : r.pos).push({ name, def });
      }
      if (!this.acceptOp(',')) break;
    }
    const seen = new Set();
    for (const p of [...r.pos, ...r.kwonly]) { if (seen.has(p.name)) this.err('duplicate argument'); seen.add(p.name); }
    return r;
  }

  simple() {
    const t = this.tok, line = t.line;
    if (t.t === 'kw') {
      switch (t.v) {
        case 'pass': this.p++; return this.done({ k: 'pass' }, line);
        case 'break': this.p++; return this.done({ k: 'break' }, line);
        case 'continue': this.p++; return this.done({ k: 'continue' }, line);
        case 'return': { this.p++; const e = this.endsList() ? null : this.testListStar(); return this.done({ k: 'return', e }, line); }
        case 'global': case 'nonlocal': {
          this.p++;
          const names = [this.name()];
          while (this.acceptOp(',')) names.push(this.name());
          return this.done({ k: t.v, names }, line);
        }
        case 'del': {
          this.p++;
          const first = this.testListStar();
          const targets = first.k === 'tuple' ? first.elts : [first];
          return this.done({ k: 'del', targets: targets.map((x) => this.convertTarget(x)) }, line);
        }
        case 'assert': { this.p++; const test = this.test(); const msg = this.acceptOp(',') ? this.test() : null; return this.done({ k: 'assert', test, msg }, line); }
        case 'raise': {
          this.p++;
          const e = this.endsList() ? null : this.test();
          if (this.isKw('from')) bail('raise from');
          return this.done({ k: 'raise', e }, line);
        }
        case 'import': {
          this.p++;
          const names = [];
          do { const parts = [this.name()]; while (this.acceptOp('.')) parts.push(this.name()); names.push({ name: parts.join('.'), as: this.acceptKw('as') ? this.name() : parts[0] }); } while (this.acceptOp(','));
          return this.done({ k: 'import', names }, line);
        }
        case 'from': {
          this.p++;
          const mod = this.name();
          this.kw('import');
          const names = [];
          const paren = this.acceptOp('(');
          if (this.isOp('*')) bail('import *');
          do { if (paren && this.isOp(')')) break; const name = this.name(); names.push({ name, as: this.acceptKw('as') ? this.name() : name }); } while (this.acceptOp(','));
          if (paren) this.op(')');
          return this.done({ k: 'from', mod, names }, line);
        }
        default:
      }
    }
    const first = this.testListStar();
    if (this.isOp('=')) {
      const items = [first];
      while (this.acceptOp('=')) items.push(this.testListStar());
      const value = items.pop();
      return this.done({ k: 'assign', targets: items.map((x) => this.convertTarget(x)), value }, line);
    }
    if (this.tok.t === 'op' && AUG.has(this.tok.v)) {
      const op = this.t[this.p++].v.slice(0, -1);
      if (first.k !== 'name' && first.k !== 'sub') bail('augmented assignment target');
      return this.done({ k: 'aug', target: first, op, value: this.testListStar() }, line);
    }
    if (this.isOp(':') && (first.k === 'name' || first.k === 'sub' || first.k === 'attr')) {
      this.p++;
      this.test();
      if (this.acceptOp('=')) return this.done({ k: 'assign', targets: [this.convertTarget(first)], value: this.testListStar() }, line);
      return this.done({ k: 'ann', target: first }, line);
    }
    return this.done({ k: 'expr', e: first }, line);
  }
  convertTarget(e) {
    switch (e.k) {
      case 'name': case 'sub': return e;
      case 'attr': return bail('attribute assignment');
      case 'tuple': case 'list': return { k: e.k, elts: e.elts.map((x) => this.convertTarget(x)) };
      case 'star': return { k: 'star', x: this.convertTarget(e.x) };
      default: return this.err('cannot assign to this expression');
    }
  }
  endsList() {
    const t = this.tok;
    if (t.t === 'nl' || t.t === 'end' || t.t === 'dedent') return true;
    if (t.t === 'op') return [')', ']', '}', '=', ':', ';'].includes(t.v) || AUG.has(t.v);
    return t.t === 'kw' && (t.v === 'in' || t.v === 'for' || t.v === 'if' || t.v === 'else');
  }
  targetList() {
    const first = this.starOr(() => this.bitOr());
    if (!this.isOp(',')) return first;
    const elts = [first];
    while (this.acceptOp(',')) { if (this.endsList()) break; elts.push(this.starOr(() => this.bitOr())); }
    return { k: 'tuple', elts };
  }
  starOr(fn) { if (this.acceptOp('*')) return { k: 'star', x: this.bitOr() }; return fn(); }
  testListStar() {
    const first = this.starOr(() => this.test());
    if (!this.isOp(',')) return first;
    const elts = [first];
    while (this.acceptOp(',')) { if (this.endsList()) break; elts.push(this.starOr(() => this.test())); }
    return { k: 'tuple', elts };
  }

  // ---- expressions, loosest to tightest
  test() {
    if (this.isKw('lambda')) {
      const line = this.tok.line;
      this.p++;
      const params = this.params(':');
      this.op(':');
      const body = this.test();
      return { k: 'lambda', params, body, line, ...scopeOf(params, null) };
    }
    const a = this.or();
    if (this.isKw('if')) {
      this.p++;
      const test = this.or();
      this.kw('else');
      return { k: 'ifx', test, a, b: this.test() };
    }
    return a;
  }
  or() { let l = this.and(); while (this.acceptKw('or')) l = { k: 'or', l, r: this.and() }; return l; }
  and() { let l = this.not(); while (this.acceptKw('and')) l = { k: 'and', l, r: this.not() }; return l; }
  not() { return this.acceptKw('not') ? { k: 'not', x: this.not() } : this.comparison(); }
  comparison() {
    const first = this.bitOr(), ops = [], rest = [];
    for (;;) {
      const t = this.tok;
      let op = null;
      if (t.t === 'op' && ['<', '>', '==', '>=', '<=', '!='].includes(t.v)) { op = t.v; this.p++; }
      else if (t.t === 'kw' && t.v === 'in') { op = 'in'; this.p++; }
      else if (t.t === 'kw' && t.v === 'not' && this.t[this.p + 1].t === 'kw' && this.t[this.p + 1].v === 'in') { op = 'not in'; this.p += 2; }
      else if (t.t === 'kw' && t.v === 'is') { this.p++; op = this.acceptKw('not') ? 'is not' : 'is'; }
      else break;
      ops.push(op); rest.push(this.bitOr());
    }
    return ops.length ? { k: 'cmp', first, ops, rest } : first;
  }
  binLevel(next, ops) {
    let l = next.call(this);
    while (this.tok.t === 'op' && ops.includes(this.tok.v)) { const op = this.t[this.p++].v; l = { k: 'bin', op, l, r: next.call(this) }; }
    return l;
  }
  bitOr() { return this.binLevel(this.bitXor, ['|']); }
  bitXor() { return this.binLevel(this.bitAnd, ['^']); }
  bitAnd() { return this.binLevel(this.shift, ['&']); }
  shift() { return this.binLevel(this.arith, ['<<', '>>']); }
  arith() { return this.binLevel(this.term, ['+', '-']); }
  term() { return this.binLevel(this.factor, ['*', '/', '//', '%', '@']); }
  factor() {
    if (this.tok.t === 'op' && ['+', '-', '~'].includes(this.tok.v)) { const op = this.t[this.p++].v; return { k: 'un', op, x: this.factor() }; }
    return this.power();
  }
  power() {
    const base = this.postfix();
    if (this.acceptOp('**')) return { k: 'bin', op: '**', l: base, r: this.factor() };
    return base;
  }
  postfix() {
    let e = this.atom();
    for (;;) {
      if (this.isOp('(')) { this.p++; e = this.callArgs(e); }
      else if (this.isOp('[')) { this.p++; e = { k: 'sub', o: e, i: this.subscript() }; this.op(']'); }
      else if (this.isOp('.')) { this.p++; e = { k: 'attr', o: e, name: this.name() }; }
      else return e;
    }
  }
  subscript() {
    const items = [this.sliceItem()];
    let comma = false;
    while (this.acceptOp(',')) { comma = true; if (this.isOp(']')) break; items.push(this.sliceItem()); }
    return comma ? { k: 'tuple', elts: items } : items[0];
  }
  sliceItem() {
    let lo = null;
    if (!this.isOp(':')) { lo = this.test(); if (!this.isOp(':')) return lo; }
    this.op(':');
    const stop = () => this.isOp(']') || this.isOp(',') || this.isOp(':');
    const hi = stop() ? null : this.test();
    let step = null;
    if (this.acceptOp(':') && !(this.isOp(']') || this.isOp(','))) step = this.test();
    return { k: 'slice', lo, hi, step };
  }
  callArgs(f) {
    const args = [], kws = [];
    while (!this.isOp(')')) {
      if (this.isOp('**')) bail('** arguments');
      if (this.acceptOp('*')) args.push({ e: this.test(), star: true });
      else if (this.tok.t === 'name' && this.t[this.p + 1].t === 'op' && this.t[this.p + 1].v === '=') {
        const name = this.name(); this.p++;
        kws.push({ name, e: this.test() });
      } else {
        const e = this.test();
        if (this.isKw('for')) args.push({ e: this.comprehension('gen', e, null) });
        else { if (kws.length) this.err('positional argument follows keyword argument'); args.push({ e }); }
      }
      if (!this.acceptOp(',')) break;
    }
    this.op(')');
    return { k: 'call', f, args, kws };
  }
  comprehension(kind, elt, key) {
    const gens = [];
    while (this.isKw('for')) {
      this.p++;
      const target = this.convertTarget(this.targetList());
      this.kw('in');
      const iter = this.or();
      const ifs = [];
      while (this.acceptKw('if')) ifs.push(this.or());
      gens.push({ target, iter, ifs });
    }
    const names = new Set();
    gens.forEach((g) => targetNames(g.target, names));
    return { k: 'comp', kind, elt, key, gens, locals: names };
  }
  atom() {
    const t = this.tok;
    switch (t.t) {
      case 'num': this.p++; return { k: 'const', v: t.v };
      case 'str': return this.strings();
      case 'name': this.p++; return { k: 'name', id: t.v };
      case 'kw':
        if (t.v === 'True' || t.v === 'False') { this.p++; return { k: 'const', v: t.v === 'True' }; }
        if (t.v === 'None') { this.p++; return { k: 'const', v: null }; }
        if (t.v === 'lambda') return this.test();
        if (t.v === 'yield' || t.v === 'await') bail(t.v);
        return this.err(`unexpected '${t.v}'`);
      case 'op':
        if (t.v === '(') return this.paren();
        if (t.v === '[') return this.listDisplay();
        if (t.v === '{') return this.braceDisplay();
        if (t.v === '...') bail('Ellipsis');
        return this.err(`unexpected '${t.v}'`);
      default: return this.err('invalid syntax');
    }
  }
  strings() {
    let parts = [], anyF = false;
    while (this.tok.t === 'str') {
      const t = this.t[this.p++];
      if (t.f) { anyF = true; parts.push(...fparts(t.raw, t.r, t.line)); }
      else { const s = t.r ? t.raw : unescape(t.raw, t.line); if (hasAstral(s)) bail('astral character'); parts.push(s); }
    }
    if (!anyF) return { k: 'const', v: parts.join('') };
    const merged = [];
    for (const p of parts) { if (typeof p === 'string' && typeof merged.at(-1) === 'string') merged[merged.length - 1] += p; else merged.push(p); }
    return { k: 'fstr', parts: merged };
  }
  paren() {
    this.p++;
    if (this.acceptOp(')')) return { k: 'tuple', elts: [] };
    const first = this.starOr(() => this.test());
    if (this.isKw('for')) { const c = this.comprehension('gen', first, null); this.op(')'); return c; }
    if (this.isOp(',')) {
      const elts = [first];
      while (this.acceptOp(',')) { if (this.isOp(')')) break; elts.push(this.starOr(() => this.test())); }
      this.op(')');
      return { k: 'tuple', elts };
    }
    if (this.isOp(':=')) bail('walrus');
    this.op(')');
    return first.k === 'star' ? this.err('cannot use starred expression here') : { ...first, paren: true };
  }
  listDisplay() {
    this.p++;
    if (this.acceptOp(']')) return { k: 'list', elts: [] };
    const first = this.starOr(() => this.test());
    if (this.isKw('for')) { const c = this.comprehension('list', first, null); this.op(']'); return c; }
    const elts = [first];
    while (this.acceptOp(',')) { if (this.isOp(']')) break; elts.push(this.starOr(() => this.test())); }
    this.op(']');
    return { k: 'list', elts };
  }
  braceDisplay() {
    this.p++;
    if (this.acceptOp('}')) return { k: 'dict', items: [] };
    if (this.isOp('**')) bail('** in dict display');
    const first = this.starOr(() => this.test());
    if (this.acceptOp(':')) {
      const v = this.test();
      if (this.isKw('for')) { const c = this.comprehension('dict', v, first); this.op('}'); return c; }
      const items = [{ k: first, v }];
      while (this.acceptOp(',')) {
        if (this.isOp('}')) break;
        if (this.isOp('**')) bail('** in dict display');
        const k = this.test(); this.op(':'); items.push({ k, v: this.test() });
      }
      this.op('}');
      return { k: 'dict', items };
    }
    if (this.isKw('for')) { const c = this.comprehension('set', first, null); this.op('}'); return c; }
    const elts = [first];
    while (this.acceptOp(',')) { if (this.isOp('}')) break; elts.push(this.starOr(() => this.test())); }
    this.op('}');
    return { k: 'set', elts };
  }
}

// f"...{expr!r:spec}..." into literal strings and {e, conv, spec, eq} fields.
function fparts(raw, isRaw, line) {
  const parts = [];
  let lit = '';
  const flush = () => { if (lit) { parts.push(isRaw ? lit : unescape(lit, line)); lit = ''; } };
  for (let i = 0; i < raw.length; i++) {
    const c = raw[i];
    if (c === '}') { if (raw[i + 1] === '}') { lit += '}'; i++; continue; } syntax("f-string: single '}' is not allowed", line); }
    if (c !== '{') { lit += c; continue; }
    if (raw[i + 1] === '{') { lit += '{'; i++; continue; }
    flush();
    let j = i + 1, depth = 0, q = null;
    for (; j < raw.length; j++) {
      const ch = raw[j];
      if (q) { if (ch === '\\') j++; else if (ch === q) q = null; continue; }
      if (ch === "'" || ch === '"') { q = ch; continue; }
      if ('([{'.includes(ch)) depth++;
      else if (')]}'.includes(ch)) { if (depth === 0) break; depth--; }
      else if (depth === 0) {
        if (ch === '!' && raw[j + 1] !== '=') break;
        if (ch === ':') break;
        if (ch === '=' && raw[j + 1] !== '=' && !'=!<>'.includes(raw[j - 1]) && /^\s*[}!:]/.test(raw.slice(j + 1))) break;
      }
    }
    if (j >= raw.length) syntax("f-string: expecting '}'", line);
    const exprText = raw.slice(i + 1, j);
    if (!exprText.trim()) syntax('f-string: empty expression not allowed', line);
    if (/lambda\b/.test(exprText) || exprText.includes(':=')) bail('lambda or walrus in f-string');
    const field = { e: parseExpression(exprText, line), conv: null, spec: [], eq: null };
    if (raw[j] === '=') {
      let k = j + 1;
      while (/\s/.test(raw[k])) k++;
      field.eq = raw.slice(i + 1, k);
      j = k;
    }
    if (raw[j] === '!') { field.conv = raw[j + 1]; if (!'rsa'.includes(field.conv) || raw[j + 2] === undefined) syntax('f-string: invalid conversion', line); j += 2; }
    if (raw[j] === ':') {
      let k = j + 1, d = 0;
      for (; k < raw.length; k++) { if (raw[k] === '{') d++; else if (raw[k] === '}') { if (d === 0) break; d--; } }
      field.spec = fparts(raw.slice(j + 1, k), true, line);
      j = k;
    }
    if (raw[j] !== '}') syntax("f-string: expecting '}'", line);
    parts.push(field);
    i = j;
  }
  flush();
  return parts;
}
function parseExpression(text, line) {
  const p = new Parser(tokenize(`(${text}\n)`));
  const e = p.testListStar();
  if (p.tok.t !== 'nl' && p.tok.t !== 'end') syntax('invalid expression', line);
  return e;
}

// ------------------------------------------------------------------ interpreter: names, items, calls

class Frame {
  constructor(parent, locals, globalsDecl, nonlocalsDecl, module = false) {
    this.parent = parent; this.locals = locals; this.globalsDecl = globalsDecl; this.nonlocalsDecl = nonlocalsDecl;
    this.module = module; this.vars = new Map(); this.ret = null;
  }
}
// Python builtin names this interpreter does not implement: a program that uses one is out of scope, not a NameError.
const UNSUPPORTED_NAMES = new Set(`aiter all_ anext ascii breakpoint bytearray bytes callable classmethod compile complex copyright credits delattr dir
eval exec exit frozenset getattr globals hasattr hash help id input issubclass license locals memoryview object open property quit setattr
slice staticmethod super vars self_ Ellipsis NotImplemented`.split(/\s+/));
const EXC_NAME = /^[A-Z]\w*(?:Error|Exception|Warning|Exit|Interrupt|Iteration)$/;

function lookup(name, f) {
  for (let g = f; g !== null; g = g.parent) {
    if (g.module) { const v = g.vars.get(name); if (v !== undefined) return v; break; }
    if (g.globalsDecl !== null && g.globalsDecl.has(name)) { const v = S.mod.vars.get(name); if (v !== undefined) return v; break; }
    if (g.locals.has(name)) {
      const v = g.vars.get(name);
      if (v !== undefined) return v;
      return raise(g === f ? 'UnboundLocalError' : 'NameError', `cannot access local variable '${name}' where it is not associated with a value`, false);
    }
  }
  const b = S.builtins.get(name);
  if (b !== undefined) return b;
  if (UNSUPPORTED_NAMES.has(name) || name.startsWith('__') || EXC_NAME.test(name)) bail(`name ${name}`);
  return raise('NameError', `name '${name}' is not defined`);
}
function store(name, v, f) {
  if (f.module) f.vars.set(name, v);
  else if (f.globalsDecl !== null && f.globalsDecl.has(name)) S.mod.vars.set(name, v);
  else if (f.nonlocalsDecl !== null && f.nonlocalsDecl.has(name)) {
    for (let g = f.parent; g && !g.module; g = g.parent) if (g.locals.has(name)) { g.vars.set(name, v); return; }
    bail('nonlocal without binding');
  } else f.vars.set(name, v);
}

const toBigIdx = (v) => {
  if (isInt(v)) return big(v);
  return raise('TypeError', typeof v === 'number' ? "'float' object cannot be interpreted as an integer" : `'${typeName(v)}' object cannot be interpreted as an integer`);
};
const toInt = (v) => { const b = toBigIdx(v); return b > 1_000_000_000n ? 1_000_000_000 : b < -1_000_000_000n ? -1_000_000_000 : Number(b); };
const SEQ_NAME = { list: 'list', tuple: 'tuple', str: 'string' };
function seqIndex(idx, len, kind) {
  if (!isInt(idx)) {
    const msg = kind === 'str' ? `string indices must be integers, not '${typeName(idx)}'` : `${kind} indices must be integers or slices, not ${typeName(idx)}`;
    raise('TypeError', msg, kind !== 'str');
  }
  let i = toInt(idx);
  if (i < 0) i += len;
  if (i < 0 || i >= len) raise('IndexError', `${SEQ_NAME[kind]} index out of range`);
  return i;
}
function sliceIdx(sl, len) {
  const L = BigInt(len);
  const step = sl.step === null ? 1n : toBigIdx(sl.step);
  if (step === 0n) raise('ValueError', 'slice step cannot be zero');
  const lower = step < 0n ? -1n : 0n, upper = step < 0n ? L - 1n : L;
  const adj = (v, dflt) => {
    if (v === null) return dflt;
    let x = toBigIdx(v);
    if (x < 0n) { x += L; if (x < lower) x = lower; } else if (x > upper) x = upper;
    return x;
  };
  const start = adj(sl.lo, step < 0n ? upper : lower), stop = adj(sl.hi, step < 0n ? lower : upper);
  const out = [];
  if (step > 0n) for (let i = start; i < stop; i += step) out.push(Number(i));
  else for (let i = start; i > stop; i += step) out.push(Number(i));
  return { idx: out, start: Number(start), stop: Number(stop), step };
}
function getItem(o, i) {
  if (Array.isArray(o)) return i instanceof PSlice ? sliceIdx(i, o.length).idx.map((k) => o[k]) : o[seqIndex(i, o.length, 'list')];
  if (typeof o === 'string') return i instanceof PSlice ? sliceIdx(i, o.length).idx.map((k) => o[k]).join('') : o[seqIndex(i, o.length, 'str')];
  if (o instanceof Tuple) return i instanceof PSlice ? new Tuple(sliceIdx(i, o.a.length).idx.map((k) => o.a[k])) : o.a[seqIndex(i, o.a.length, 'tuple')];
  if (o instanceof PDict) { const e = o.m.get(hashKey(i)); if (!e) raiseKey(i); return e[1]; }
  if (o instanceof PRange) {
    if (i instanceof PSlice) bail('range slice');
    const n = Number(rangeLen(o));
    if (!isInt(i)) raise('TypeError', `range indices must be integers or slices, not ${typeName(i)}`);
    let k = toInt(i);
    if (k < 0) k += n;
    if (k < 0 || k >= n) raise('IndexError', 'range object index out of range');
    return o.start + BigInt(k) * o.step;
  }
  return raise('TypeError', `'${typeName(o)}' object is not subscriptable`);
}
function dictSet(d, k, v) {
  const h = hashKey(k), e = d.m.get(h);
  if (e) e[1] = v; else { d.m.set(h, [k, v]); if (d.m.size > LIMITS.items) bail('dict too large'); }
}
function setItem(o, i, v) {
  if (Array.isArray(o)) {
    if (i instanceof PSlice) {
      const s = sliceIdx(i, o.length);
      if (s.step !== 1n) bail('extended slice assignment');
      o.splice(s.start, Math.max(0, s.stop - s.start), ...toArray(v));
      return;
    }
    o[seqIndex(i, o.length, 'list')] = v;
    return;
  }
  if (o instanceof PDict) { dictSet(o, i, v); return; }
  raise('TypeError', `'${typeName(o)}' object does not support item assignment`);
}
function delItem(o, i) {
  if (Array.isArray(o)) {
    if (i instanceof PSlice) { const s = sliceIdx(i, o.length); if (s.step !== 1n) bail('extended slice delete'); o.splice(s.start, Math.max(0, s.stop - s.start)); return; }
    o.splice(seqIndex(i, o.length, 'list'), 1); return;
  }
  if (o instanceof PDict) { const h = hashKey(i); if (!o.m.delete(h)) raiseKey(i); return; }
  raise('TypeError', `'${typeName(o)}' object doesn't support item deletion`);
}
function contains(c, x) {
  if (typeof c === 'string') {
    if (typeof x !== 'string') raise('TypeError', `'in <string>' requires string as left operand, not ${typeName(x)}`);
    return c.includes(x);
  }
  if (Array.isArray(c)) { tick(c.length); return c.some((y) => pyEq(y, x)); }
  if (c instanceof Tuple) { tick(c.a.length); return c.a.some((y) => pyEq(y, x)); }
  if (c instanceof PDict || c instanceof PSet) return c.m.has(hashKey(x));
  if (c instanceof PRange) {
    if (!isNum(x)) return false;
    if (typeof x === 'number' && !Number.isInteger(x)) return false;
    const v = typeof x === 'number' ? BigInt(x) : big(x);
    const inside = c.step > 0n ? v >= c.start && v < c.stop : v <= c.start && v > c.stop;
    return inside && (v - c.start) % c.step === 0n;
  }
  if (c instanceof PView) {
    if (c.kind === 'keys') return c.d.m.has(hashKey(x));
    return toArray(c).some((y) => pyEq(y, x));
  }
  return raise('TypeError', `argument of type '${typeName(c)}' is not iterable`);
}
function isSame(a, b) {
  if (a === null || b === null || typeof a === 'boolean' || typeof b === 'boolean') return a === b;
  if (typeof a === 'object' && typeof b === 'object' && !(a instanceof Tuple)) return a === b;
  if (typeName(a) !== typeName(b)) return false;
  return bail('identity of immutable values');
}

function seqOp(op, a, b) {
  const ta = typeName(a), tb = typeName(b);
  switch (op) {
    case '+':
      if (typeof a === 'string' && typeof b === 'string') return checkStr(a + b);
      if (Array.isArray(a) && Array.isArray(b)) { tick(a.length + b.length); return a.concat(b); }
      if (a instanceof Tuple && b instanceof Tuple) return new Tuple(a.a.concat(b.a));
      if (ta === tb || typeof a === 'string' || Array.isArray(a) || a instanceof Tuple) {
        if (typeof a === 'string' || Array.isArray(a) || a instanceof Tuple) raise('TypeError', `can only concatenate ${ta} (not "${tb}") to ${ta}`);
      }
      return badOperand(op, a, b);
    case '*': {
      const [seq, n] = (typeof a === 'string' || Array.isArray(a) || a instanceof Tuple) ? [a, b] : [b, a];
      if (seq === n || !(typeof seq === 'string' || Array.isArray(seq) || seq instanceof Tuple)) return badOperand(op, a, b);
      if (!isInt(n)) raise('TypeError', `can't multiply sequence by non-int of type '${typeName(n)}'`);
      const k = big(n) < 0n ? 0 : big(n) > 1_000_000n ? 1_000_001 : Number(big(n));
      const len = typeof seq === 'string' ? seq.length : Array.isArray(seq) ? seq.length : seq.a.length;
      if (k * len > LIMITS.items) bail('sequence too long');
      tick(k * len);
      if (typeof seq === 'string') return seq.repeat(k);
      if (Array.isArray(seq)) { const out = []; for (let i = 0; i < k; i++) out.push(...seq); return out; }
      const out = []; for (let i = 0; i < k; i++) out.push(...seq.a); return new Tuple(out);
    }
    case '%':
      if (typeof a === 'string') return checkStr(percentFormat(a, b));
      return badOperand(op, a, b);
    case '|': case '&': case '-': case '^':
      if (a instanceof PSet && b instanceof PSet) return setBinary(op, a, b);
      return badOperand(op, a, b);
    default: return badOperand(op, a, b);
  }
}
function setBinary(op, a, b) {
  const ka = [...a.m.entries()], inB = (k) => b.m.has(k), inA = (k) => a.m.has(k);
  let items;
  if (op === '|') items = [...a.m.values(), ...b.m.values()];
  else if (op === '&') items = ka.filter(([k]) => inB(k)).map(([, v]) => v);
  else if (op === '-') items = ka.filter(([k]) => !inB(k)).map(([, v]) => v);
  else items = [...ka.filter(([k]) => !inB(k)).map(([, v]) => v), ...[...b.m.entries()].filter(([k]) => !inA(k)).map(([, v]) => v)];
  return derivedSet(items, a, b);
}
function binop(op, a, b) {
  const ta = typeof a, tb = typeof b;
  if (ta === 'bigint' && tb === 'bigint') return intOp(op, a, b);
  if (isNum(a) && isNum(b)) {
    if (ta === 'number' || tb === 'number') return floatOp(op, a, b);
    if (ta === 'boolean' && tb === 'boolean' && (op === '&' || op === '|' || op === '^')) return op === '&' ? a && b : op === '|' ? a || b : a !== b;
    return intOp(op, big(a), big(b));
  }
  return seqOp(op, a, b);
}
function inplace(op, a, b) {
  if (Array.isArray(a)) {
    if (op === '+') { a.push(...toArray(b)); if (a.length > LIMITS.items) bail('list too long'); return a; }
    if (op === '*' && isInt(b)) { const r = binop('*', a, b); a.length = 0; a.push(...r); return a; }
  }
  if (a instanceof PSet && b instanceof PSet && '|&-^'.includes(op) && op.length === 1) {
    const r = setBinary(op, a, b);
    a.m = r.m; a.hist = null; a.safe = r.safe;
    return a;
  }
  return binop(op, a, b);
}
function unary(op, v) {
  if (isNum(v)) {
    const x = typeof v === 'boolean' ? big(v) : v;
    if (op === '-') return -x;
    if (op === '+') return x;
    if (typeof x === 'bigint') return ~x;
  }
  return raise('TypeError', `bad operand type for unary ${op}: '${typeName(v)}'`);
}

function cmpOp(op, a, b) {
  switch (op) {
    case 'in': return contains(b, a);
    case 'not in': return !contains(b, a);
    case 'is': return isSame(a, b);
    case 'is not': return !isSame(a, b);
    default: return compare(op, a, b);
  }
}

// ---- calls

function bindArgs(fn, fr, args, kws) {
  const P = fn.params.pos, vars = fr.vars, name = fn.name;
  const n = Math.min(args.length, P.length);
  for (let i = 0; i < n; i++) vars.set(P[i].name, args[i]);
  if (fn.params.varargs) vars.set(fn.params.varargs, new Tuple(args.slice(P.length)));
  else if (args.length > P.length) raise('TypeError', `${name}() takes ${P.length} positional arguments but ${args.length} were given`, false);
  let extra = null;
  if (kws) {
    for (const [k, v] of kws) {
      const pi = P.findIndex((p) => p.name === k);
      if (pi >= 0) { if (pi < n) raise('TypeError', `${name}() got multiple values for argument '${k}'`, false); vars.set(k, v); }
      else if (fn.params.kwonly.some((p) => p.name === k)) vars.set(k, v);
      else if (fn.params.kwargs) { extra ??= new PDict(); dictSet(extra, k, v); }
      else raise('TypeError', `${name}() got an unexpected keyword argument '${k}'`, false);
    }
  }
  if (fn.params.kwargs) vars.set(fn.params.kwargs, extra ?? new PDict());
  for (let i = 0; i < P.length; i++) {
    if (vars.has(P[i].name)) continue;
    if (fn.defaults[i] === undefined) raise('TypeError', `${name}() missing required positional argument: '${P[i].name}'`, false);
    vars.set(P[i].name, fn.defaults[i]);
  }
  fn.params.kwonly.forEach((p, i) => {
    if (vars.has(p.name)) return;
    if (fn.kwDefaults[i] === undefined) raise('TypeError', `${name}() missing required keyword-only argument: '${p.name}'`, false);
    vars.set(p.name, fn.kwDefaults[i]);
  });
}
function callUser(fn, args, kws) {
  if (S.depth >= LIMITS.depth) {
    const e = new Raised(new PExc('RecursionError', ['maximum recursion depth exceeded'], false), S.cur.line, S.cur.multi);
    e.deep = true;
    throw e;
  }
  const fr = new Frame(fn.closure, fn.locals, fn.globalsDecl, fn.nonlocalsDecl);
  bindArgs(fn, fr, args, kws);
  const saved = S.cur;
  S.depth++;
  if (S.depth > S.maxDepth) S.maxDepth = S.depth;
  try {
    if (fn.lambda) { S.cur = fn.stmt; return ev(fn.body, fr); }
    return execBlock(fn.body, fr) === 3 ? fr.ret : null;
  } finally { S.depth--; S.cur = saved; }
}
function call(fn, args, kws) {
  if (fn instanceof PFunc) return callUser(fn, args, kws);
  if (fn instanceof PBuiltin) return fn.fn(args, kws);
  if (fn instanceof PBound) return callMethod(fn.self, fn.name, args, kws);
  if (fn instanceof PType) return construct(fn.name, args, kws);
  return raise('TypeError', `'${typeName(fn)}' object is not callable`);
}
function callMethod(self, name, args, kws) {
  const m = METHODS.get(typeName(self))?.get(name);
  if (!m) bail(`method ${name}`);
  return m(self, args, kws ?? NO_KW);
}
const NO_KW = new Map();
function getAttr(o, name) {
  if (o instanceof PModule) { const v = o.attrs.get(name); return v === undefined ? bail(`${o.name}.${name}`) : v; }
  if (name === '__name__') {
    if (o instanceof PType || o instanceof PBuiltin) return o.name;
    if (o instanceof PFunc) return o.name;
    return bail('__name__');
  }
  if (name.startsWith('__')) bail('dunder attribute');
  const tn = typeName(o);
  if (METHODS.get(tn)?.has(name)) return new PBound(o, name);
  if (o instanceof PType && o.name === 'dict' && name === 'fromkeys') return DICT_FROMKEYS;
  if (o instanceof PExc && name === 'args') return new Tuple(o.args.slice());
  const known = KNOWN_ATTRS[tn];
  if (!known || known.has(name)) bail(`attribute ${name} of ${tn}`);
  return raise('AttributeError', `'${tn}' object has no attribute '${name}'`);
}
const DICT_FROMKEYS = new PBuiltin('fromkeys', (args) => {
  const d = new PDict();
  for (const k of toArray(args[0])) dictSet(d, k, args.length > 1 ? args[1] : null);
  return d;
});
const attrSet = (s) => new Set(s.split(' '));
const KNOWN_ATTRS = {
  str: attrSet('capitalize casefold center count encode endswith expandtabs find format format_map index isalnum isalpha isascii isdecimal isdigit isidentifier islower isnumeric isprintable isspace istitle isupper join ljust lower lstrip maketrans partition removeprefix removesuffix replace rfind rindex rjust rpartition rsplit rstrip split splitlines startswith strip swapcase title translate upper zfill'),
  list: attrSet('append clear copy count extend index insert pop remove reverse sort'),
  dict: attrSet('clear copy fromkeys get items keys pop popitem setdefault update values'),
  set: attrSet('add clear copy difference difference_update discard intersection intersection_update isdisjoint issubset issuperset pop remove symmetric_difference symmetric_difference_update union update'),
  tuple: attrSet('count index'),
  int: attrSet('as_integer_ratio bit_count bit_length conjugate denominator from_bytes imag is_integer numerator real to_bytes'),
  float: attrSet('as_integer_ratio conjugate from_number fromhex hex imag is_integer real'),
  bool: attrSet('as_integer_ratio bit_count bit_length conjugate denominator from_bytes imag is_integer numerator real to_bytes'),
  NoneType: new Set(),
};

// ---- expressions

function evArgs(n, f) {
  const args = [];
  for (const a of n.args) { if (a.star) args.push(...toArray(ev(a.e, f))); else args.push(ev(a.e, f)); }
  let kws = null;
  if (n.kws.length) { kws = new Map(); for (const k of n.kws) kws.set(k.name, ev(k.e, f)); }
  return { args, kws };
}
function evElts(elts, f) {
  const out = [];
  for (const e of elts) { if (e.k === 'star') out.push(...toArray(ev(e.x, f))); else out.push(ev(e, f)); }
  return out;
}
function makeFunc(n, f, name, lambda) {
  const fn = new PFunc({
    name, params: n.params, closure: f, locals: n.locals, globalsDecl: n.globals ?? null, nonlocalsDecl: n.nonlocals ?? null,
    defaults: n.params.pos.map((p) => (p.def ? ev(p.def, f) : undefined)),
    kwDefaults: n.params.kwonly.map((p) => (p.def ? ev(p.def, f) : undefined)),
    lambda, body: lambda ? n.body : n.body, stmt: S.cur,
  });
  return fn;
}
// All bindings of a comprehension's `for` clauses, lazily, one per yielded step; the element is evaluated by the caller.
function* clauses(gens, idx, cf, first) {
  const g = gens[idx];
  const it = iterOf(idx === 0 ? first : ev(g.iter, cf));
  for (let r = it.next(); !r.done; r = it.next()) {
    tick();
    assignTo(g.target, r.value, cf);
    let ok = true;
    for (const c of g.ifs) if (!truthy(ev(c, cf))) { ok = false; break; }
    if (!ok) continue;
    if (idx + 1 < gens.length) yield* clauses(gens, idx + 1, cf, null); else yield 1;
  }
}
function evComp(n, f) {
  const cf = new Frame(f, n.locals, null, null);
  const first = ev(n.gens[0].iter, f); // the outermost iterable is evaluated in the enclosing scope
  const stmt = S.cur;
  const gen = clauses(n.gens, 0, cf, first);
  if (n.kind === 'gen') {
    const run = (function* () {
      for (const _ of gen) { // eslint-disable-line no-unused-vars
        const saved = S.cur;
        S.cur = stmt;
        let v;
        try { v = ev(n.elt, cf); } finally { S.cur = saved; }
        yield v;
      }
    }());
    return new PIter(() => { const saved = S.cur; S.cur = stmt; try { return run.next(); } finally { S.cur = saved; } });
  }
  const out = n.kind === 'list' ? [] : n.kind === 'set' ? new PSet() : new PDict();
  for (const _ of gen) { // eslint-disable-line no-unused-vars
    if (n.kind === 'list') { out.push(ev(n.elt, cf)); if (out.length > LIMITS.items) bail('list too long'); }
    else if (n.kind === 'set') setAdd(out, ev(n.elt, cf));
    else { const k = ev(n.key, cf); dictSet(out, k, ev(n.elt, cf)); }
  }
  return out;
}
function evFstr(n, f) {
  let out = '';
  for (const p of n.parts) {
    if (typeof p === 'string') { out += p; continue; }
    let v = ev(p.e, f);
    const spec = p.spec.length ? evFstr({ parts: p.spec }, f) : '';
    if (p.eq !== null) out += p.eq;
    const conv = p.conv ?? (p.eq !== null && !spec ? 'r' : null);
    if (conv === 'r') v = repr(v);
    else if (conv === 's') v = str(v);
    else if (conv === 'a') bail('!a conversion');
    out += formatSpec(v, spec);
    if (out.length > LIMITS.items) bail('string too long');
  }
  return out;
}

function evCall(n, f) {
  const fn = ev(n.f, f);
  const { args, kws } = evArgs(n, f);
  return call(fn, args, kws);
}
function evCmp(n, f) {
  let left = ev(n.first, f);
  for (let i = 0; i < n.ops.length; i++) {
    const right = ev(n.rest[i], f);
    if (!cmpOp(n.ops[i], left, right)) return false;
    left = right;
  }
  return true;
}
function evAnd(n, f) { const l = ev(n.l, f); return truthy(l) ? ev(n.r, f) : l; }
function evOr(n, f) { const l = ev(n.l, f); return truthy(l) ? l : ev(n.r, f); }
function evDict(n, f) {
  const d = new PDict();
  for (const it of n.items) { const k = ev(it.k, f); dictSet(d, k, ev(it.v, f)); }
  return d;
}
// Kept free of local variables: each Python call nests several of these frames, and the JavaScript stack must
// hold a thousand of them.
function ev(n, f) {
  if (++S.ticks > LIMITS.ticks) bail('step budget');
  switch (n.k) {
    case 'const': return n.v;
    case 'name': return lookup(n.id, f);
    case 'bin': return binop(n.op, ev(n.l, f), ev(n.r, f));
    case 'call': return evCall(n, f);
    case 'attr': return getAttr(ev(n.o, f), n.name);
    case 'sub': return getItem(ev(n.o, f), ev(n.i, f));
    case 'cmp': return evCmp(n, f);
    case 'and': return evAnd(n, f);
    case 'or': return evOr(n, f);
    case 'not': return !truthy(ev(n.x, f));
    case 'un': return unary(n.op, ev(n.x, f));
    case 'ifx': return truthy(ev(n.test, f)) ? ev(n.a, f) : ev(n.b, f);
    case 'slice': return new PSlice(n.lo ? ev(n.lo, f) : null, n.hi ? ev(n.hi, f) : null, n.step ? ev(n.step, f) : null);
    case 'list': return evElts(n.elts, f);
    case 'tuple': return new Tuple(evElts(n.elts, f));
    case 'set': return newSetLiteral(n, evElts(n.elts, f));
    case 'dict': return evDict(n, f);
    case 'comp': return evComp(n, f);
    case 'lambda': return makeFunc(n, f, '<lambda>', true);
    case 'fstr': return evFstr(n, f);
    default: return bail(`expression ${n.k}`);
  }
}

// ---- statements (exec returns 0 normally, 1 break, 2 continue, 3 return)

function assignTo(t, v, f) {
  switch (t.k) {
    case 'name': store(t.id, v, f); return;
    case 'sub': { const o = ev(t.o, f); setItem(o, ev(t.i, f), v); return; }
    case 'tuple': case 'list': {
      const items = toArray(v), si = t.elts.findIndex((x) => x.k === 'star');
      if (si < 0) {
        if (items.length !== t.elts.length) {
          raise('ValueError', items.length > t.elts.length ? `too many values to unpack (expected ${t.elts.length})` : `not enough values to unpack (expected ${t.elts.length}, got ${items.length})`, items.length < t.elts.length);
        }
        t.elts.forEach((x, i) => assignTo(x, items[i], f));
      } else {
        const after = t.elts.length - si - 1;
        if (items.length < t.elts.length - 1) raise('ValueError', `not enough values to unpack (expected at least ${t.elts.length - 1}, got ${items.length})`);
        t.elts.forEach((x, i) => {
          if (i < si) assignTo(x, items[i], f);
          else if (i === si) assignTo(x.x, items.slice(si, items.length - after), f);
          else assignTo(x, items[items.length - (t.elts.length - i)], f);
        });
      }
      return;
    }
    default: bail('assignment target');
  }
}
function execBlock(body, f) {
  for (let i = 0; i < body.length; i++) { const r = exec(body[i], f); if (r) return r; }
  return 0;
}
function excMatches(spec, exc, f) {
  if (spec === null) return true;
  const t = ev(spec, f);
  const types = t instanceof Tuple ? t.a : [t];
  return types.some((x) => {
    if (!(x instanceof PType) || !(x.name in PARENT || x.name === 'BaseException')) bail('except clause type');
    return isSubclass(exc.type, x.name);
  });
}
function execTry(s, f) {
  let result = 0, pending = null, ok = false;
  try { result = execBlock(s.body, f); ok = true; } catch (e) {
    if (!(e instanceof Raised)) throw e;
    let handled = false;
    S.cur = s;
    for (const h of s.handlers) {
      S.cur = { line: h.line, multi: false };
      if (!excMatches(h.type, e.exc, f)) continue;
      if (e.deep) bail('recursion error caught by the program');
      handled = true;
      try {
        if (h.name) store(h.name, e.exc, f);
        result = execBlock(h.body, f);
        if (h.name) f.vars.delete(h.name);
      } catch (e2) { if (!(e2 instanceof Raised)) throw e2; pending = e2; }
      break;
    }
    if (!handled) pending = e;
  }
  if (ok && !result && s.orelse.length) { try { result = execBlock(s.orelse, f); } catch (e) { if (!(e instanceof Raised)) throw e; pending = e; } }
  if (s.final.length) { const r = execBlock(s.final, f); if (r) return r; }
  if (pending) throw pending;
  return result;
}
function execAssign(s, f) { const v = ev(s.value, f); for (const t of s.targets) assignTo(t, v, f); return 0; }
function execAug(s, f) {
  const t = s.target;
  if (t.k === 'name') { store(t.id, inplace(s.op, lookup(t.id, f), ev(s.value, f)), f); return 0; }
  const o = ev(t.o, f), i = ev(t.i, f);
  setItem(o, i, inplace(s.op, getItem(o, i), ev(s.value, f)));
  return 0;
}
function execWhile(s, f) {
  for (;;) {
    S.cur = s;
    if (!truthy(ev(s.test, f))) return execBlock(s.orelse, f);
    const r = execBlock(s.body, f);
    if (r === 1) return 0;
    if (r === 3) return 3;
    tick();
  }
}
function execFor(s, f) {
  const it = iterOf(ev(s.iter, f));
  for (;;) {
    S.cur = s;
    const r = it.next();
    if (r.done) return execBlock(s.orelse, f);
    tick();
    assignTo(s.target, r.value, f);
    const c = execBlock(s.body, f);
    if (c === 1) return 0;
    if (c === 3) return 3;
  }
}
function execRaise(s, f) {
  if (!s.e) bail('bare raise');
  let v = ev(s.e, f);
  if (v instanceof PType) v = construct(v.name, [], null);
  if (!(v instanceof PExc) || v.used) return bail('raising this value');
  v.used = true;
  throw new Raised(v, s.line, s.multi);
}
function execAssert(s, f) {
  if (truthy(ev(s.test, f))) return 0;
  throw new Raised(new PExc('AssertionError', s.msg ? [ev(s.msg, f)] : []), s.line, s.multi);
}
function execDel(s, f) {
  for (const t of s.targets) {
    if (t.k === 'name') {
      const home = f.module || !f.locals.has(t.id) ? S.mod : f;
      if (!home.vars.delete(t.id)) raise('NameError', `name '${t.id}' is not defined`);
    } else if (t.k === 'sub') { const o = ev(t.o, f); delItem(o, ev(t.i, f)); } else bail('del target');
  }
  return 0;
}
function execImport(s, f) {
  if (s.k === 'import') for (const n of s.names) { if (n.name !== 'math') bail(`import ${n.name}`); store(n.as, S.math, f); }
  else {
    if (s.mod !== 'math') bail(`from ${s.mod} import`);
    for (const n of s.names) { const v = S.math.attrs.get(n.name); if (v === undefined) bail(`math.${n.name}`); store(n.as, v, f); }
  }
  return 0;
}
function exec(s, f) {
  if (++S.ticks > LIMITS.ticks) bail('step budget');
  S.cur = s;
  switch (s.k) {
    case 'expr': ev(s.e, f); return 0;
    case 'assign': return execAssign(s, f);
    case 'aug': return execAug(s, f);
    case 'ann': case 'pass': case 'global': case 'nonlocal': return 0;
    case 'if': return truthy(ev(s.test, f)) ? execBlock(s.body, f) : execBlock(s.orelse, f);
    case 'while': return execWhile(s, f);
    case 'for': return execFor(s, f);
    case 'break': return 1;
    case 'continue': return 2;
    case 'return': f.ret = s.e ? ev(s.e, f) : null; return 3;
    case 'def': store(s.name, makeFunc(s, f, s.name, false), f); return 0;
    case 'try': return execTry(s, f);
    case 'raise': return execRaise(s, f);
    case 'assert': return execAssert(s, f);
    case 'del': return execDel(s, f);
    case 'import': case 'from': return execImport(s, f);
    default: return bail(`statement ${s.k}`);
  }
}

// ------------------------------------------------------------------ builtins

const kwGet = (kws, name, dflt) => (kws && kws.has(name) ? kws.get(name) : dflt);
function noKw(kws, allowed = []) {
  if (kws) for (const k of kws.keys()) if (!allowed.includes(k)) raise('TypeError', `'${k}' is an invalid keyword argument`, false);
}
function argc(name, args, min, max = min) {
  if (args.length < min || args.length > max) raise('TypeError', `${name}() takes ${min === max ? 'exactly' : 'at most'} ${max} argument${max === 1 ? '' : 's'} (${args.length} given)`, false);
}
const strArg = (v, who) => (typeof v === 'string' ? v : raise('TypeError', `${who}() argument must be str, not ${typeName(v)}`, false));
const maybeInt = (v, dflt) => (v === null || v === undefined ? dflt : toInt(v));

function parseIntStr(text, base) {
  if (/[^\x00-\x7f]/.test(text)) bail('non-ASCII digits');
  const fail = () => raise('ValueError', `invalid literal for int() with base ${base}: ${strRepr(text)}`);
  let s = text.replace(/^[\t\n\v\f\r \x1c-\x1f]+|[\t\n\v\f\r \x1c-\x1f]+$/g, '');
  let neg = false;
  if (/^[+-]/.test(s)) { neg = s[0] === '-'; s = s.slice(1); }
  let b = base;
  const pm = /^0([xXoObB])/.exec(s);
  if (pm) {
    const pb = { x: 16, o: 8, b: 2 }[pm[1].toLowerCase()];
    if (b === 0 || b === pb) { b = pb; s = s.slice(2); if (s.startsWith('_')) s = s.slice(1); }
  } else if (b === 0) { b = 10; if (/^0[\d_]*[1-9]/.test(s)) fail(); }
  if (!s || /^_|_$|__/.test(s)) fail();
  s = s.replace(/_/g, '');
  let v = 0n;
  const B = BigInt(b);
  for (const ch of s) {
    const d = parseInt(ch, 36);
    if (Number.isNaN(d) || d >= b) fail();
    v = v * B + BigInt(d);
    if (v > BIG_LIMIT) bail('integer too large');
  }
  return neg ? -v : v;
}
function makeInt(args, kws) {
  noKw(kws, ['base']);
  const base = args.length > 1 ? args[1] : kwGet(kws, 'base', undefined);
  if (!args.length) return 0n;
  const x = args[0];
  if (base !== undefined) {
    if (typeof x !== 'string') raise('TypeError', "int() can't convert non-string with explicit base");
    const b = toInt(base);
    if (b !== 0 && (b < 2 || b > 36)) raise('ValueError', 'int() base must be >= 2 and <= 36, or 0', false);
    return parseIntStr(x, b);
  }
  if (isInt(x)) return big(x);
  if (typeof x === 'number') {
    if (Number.isNaN(x)) raise('ValueError', 'cannot convert float NaN to integer');
    return floatToInt(x);
  }
  if (typeof x === 'string') return parseIntStr(x, 10);
  return raise('TypeError', `int() argument must be a string, a bytes-like object or a real number, not '${typeName(x)}'`, false);
}
const FLOAT_RE = /^[+-]?(?:\d+(?:_\d+)*\.?(?:\d+(?:_\d+)*)?|\.\d+(?:_\d+)*)(?:[eE][+-]?\d+(?:_\d+)*)?$/;
function makeFloat(args, kws) {
  noKw(kws);
  if (!args.length) return 0;
  const x = args[0];
  if (isNum(x)) return toFloat(x);
  if (typeof x === 'string') {
    if (/[^\x00-\x7f]/.test(x)) bail('non-ASCII digits');
    const s = x.replace(/^[\t\n\v\f\r \x1c-\x1f]+|[\t\n\v\f\r \x1c-\x1f]+$/g, '');
    const low = s.toLowerCase().replace(/^[+-]/, '');
    if (low === 'inf' || low === 'infinity') return s[0] === '-' ? -Infinity : Infinity;
    if (low === 'nan') return NaN;
    if (!FLOAT_RE.test(s)) raise('ValueError', `could not convert string to float: ${strRepr(x)}`);
    return Number(s.replace(/_/g, ''));
  }
  return raise('TypeError', `float() argument must be a string or a real number, not '${typeName(x)}'`, false);
}
function makeDict(args, kws) {
  const d = new PDict();
  if (args.length > 1) raise('TypeError', `dict expected at most 1 argument, got ${args.length}`, false);
  if (args.length) {
    const src = args[0];
    if (src instanceof PDict) for (const [k, v] of src.m.values()) dictSet(d, k, v);
    else {
      toArray(src).forEach((pair, i) => {
        const items = pair instanceof Tuple ? pair.a : Array.isArray(pair) ? pair : typeof pair === 'string' ? [...pair] : raise('TypeError', `cannot convert dictionary update sequence element #${i} to a sequence`);
        if (items.length !== 2) raise('ValueError', `dictionary update sequence element #${i} has length ${items.length}; 2 is required`);
        dictSet(d, items[0], items[1]);
      });
    }
  }
  if (kws) for (const [k, v] of kws) dictSet(d, k, v);
  return d;
}
function makeRange(args) {
  if (args.length < 1 || args.length > 3) raise('TypeError', `range expected at most 3 arguments, got ${args.length}`, false);
  const [a, b, c] = args.map(toBigIdx);
  const r = args.length === 1 ? new PRange(0n, a, 1n) : new PRange(a, b, c ?? 1n);
  if (r.step === 0n) raise('ValueError', 'range() arg 3 must not be zero');
  return r;
}
function construct(name, args, kws) {
  switch (name) {
    case 'int': return makeInt(args, kws);
    case 'float': return makeFloat(args, kws);
    case 'str': noKw(kws); argc('str', args, 0, 1); return args.length ? str(args[0]) : '';
    case 'bool': noKw(kws); argc('bool', args, 0, 1); return args.length ? truthy(args[0]) : false;
    case 'list': noKw(kws); argc('list', args, 0, 1); return args.length ? toArray(args[0]) : [];
    case 'tuple': noKw(kws); argc('tuple', args, 0, 1); return new Tuple(args.length ? toArray(args[0]) : []);
    case 'dict': return makeDict(args, kws);
    case 'set': {
      noKw(kws); argc('set', args, 0, 1);
      if (!args.length) return new PSet();
      const src = args[0];
      return newSet(toArrayUnordered(src), !(src instanceof PSet || src instanceof PDict));
    }
    case 'range': noKw(kws); return makeRange(args);
    default:
      if (name in PARENT || name === 'BaseException') return new PExc(name, args.slice());
      return bail(`constructor ${name}`);
  }
}

function emit(text) {
  S.out.push(text);
  S.outLen += text.length;
  for (let i = text.indexOf('\n'); i >= 0; i = text.indexOf('\n', i + 1)) S.outLines++;
  if (S.outLen > LIMITS.outChars || S.outLines > LIMITS.outLines) bail('output too long');
}
// Python 3.12 sums floats with compensation, older versions do not: only sums both agree on are answered.
function floatSumsAgree(start, items, naive) {
  const all = [start, ...items];
  if (!all.every(isNum) || !all.some((x) => typeof x === 'number')) return true;
  if (all.some((x) => typeof x !== 'number' && (big(x) > 9007199254740992n || big(x) < -9007199254740992n))) bail('big int in a float sum');
  let acc = toFloat(start), c = 0;
  for (const raw of items) {
    const x = toFloat(raw), t = acc + x;
    c += Math.abs(acc) >= Math.abs(x) ? (acc - t) + x : (x - t) + acc;
    acc = t;
  }
  const comp = Number.isFinite(c) ? acc + c : acc;
  return Object.is(comp, naive) || (Number.isNaN(comp) && Number.isNaN(naive));
}
function pyRound(args, kws) {
  noKw(kws, ['ndigits']);
  argc('round', args, 1, 2);
  const x = args[0], nd = args.length > 1 ? args[1] : kwGet(kws, 'ndigits', null);
  if (nd !== null && !isInt(nd)) raise('TypeError', `'${typeName(nd)}' object cannot be interpreted as an integer`);
  if (isInt(x)) {
    if (nd === null || big(nd) >= 0n) return big(x);
    const k = 10n ** (-big(nd) > 1000n ? 1000n : -big(nd)), v = big(x), a = v < 0n ? -v : v;
    const r = ratRound(a, k) * k;
    return v < 0n ? -r : r;
  }
  if (typeof x !== 'number') raise('TypeError', `type ${typeName(x)} doesn't define __round__ method`, false);
  if (nd === null) {
    if (Number.isNaN(x)) raise('ValueError', 'cannot convert float NaN to integer');
    if (!Number.isFinite(x)) raise('OverflowError', 'cannot convert float infinity to integer');
    const fl = Math.floor(x), diff = x - fl;
    return BigInt(diff < 0.5 ? fl : diff > 0.5 ? fl + 1 : fl % 2 === 0 ? fl : fl + 1);
  }
  return roundFloat(x, toInt(nd));
}
function extreme(name, args, kws, better) {
  noKw(kws, ['key', 'default']);
  const key = kwGet(kws, 'key', null), hasDefault = kws?.has('default');
  const items = args.length === 1 ? toArrayUnordered(args[0]) : args;
  if (!args.length) raise('TypeError', `${name} expected at least 1 argument, got 0`, false);
  if (!items.length) {
    if (hasDefault) return kws.get('default');
    raise('ValueError', `${name}() iterable argument is empty`, false);
  }
  const keyOf = key === null ? (x) => x : (x) => call(key, [x], null);
  let best = items[0], bestKey = keyOf(best);
  if (args.length === 1 && args[0] instanceof PSet && items.length > 1 && key !== null) bail('tie order of a set');
  for (let i = 1; i < items.length; i++) {
    const k = keyOf(items[i]);
    if (better(k, bestKey)) { best = items[i]; bestKey = k; }
  }
  return best;
}
function sortedArray(items, key, reverse) {
  tick(items.length * 2);
  const pairs = items.map((x) => [key === null ? x : call(key, [x], null), x]);
  pairs.sort((a, b) => (reverse ? sortCmp(b[0], a[0]) : sortCmp(a[0], b[0])));
  return pairs.map((p) => p[1]);
}
function checkIterArgs(name, args) { if (!args.length) raise('TypeError', `${name} expected at least 1 argument, got 0`, false); }

const BUILTINS = new Map();
const def = (name, fn) => BUILTINS.set(name, new PBuiltin(name, fn));
for (const t of ['int', 'float', 'str', 'bool', 'list', 'tuple', 'dict', 'set', 'range', 'BaseException', ...Object.keys(PARENT)]) BUILTINS.set(t, typeObj(t));

def('print', (args, kws) => {
  noKw(kws, ['sep', 'end', 'flush']);
  if (kws?.has('file')) bail('print to a file');
  const sep = kwGet(kws, 'sep', null) ?? ' ', end = kwGet(kws, 'end', null) ?? '\n';
  if (typeof sep !== 'string' || typeof end !== 'string') raise('TypeError', 'sep and end must be None or a string', false);
  emit(args.map(str).join(sep) + end);
  return null;
});
def('len', (args, kws) => {
  noKw(kws); argc('len', args, 1);
  const v = args[0];
  if (typeof v === 'string' || Array.isArray(v)) return BigInt(v.length);
  if (v instanceof Tuple) return BigInt(v.a.length);
  if (v instanceof PDict || v instanceof PSet) return BigInt(v.m.size);
  if (v instanceof PView) return BigInt(v.d.m.size);
  if (v instanceof PRange) return rangeLen(v);
  return raise('TypeError', `object of type '${typeName(v)}' has no len()`);
});
def('sum', (args, kws) => {
  noKw(kws, ['start']); argc('sum', args, 1, 2);
  const start = args.length > 1 ? args[1] : kwGet(kws, 'start', 0n);
  if (typeof start === 'string') raise('TypeError', "sum() can't sum strings [use ''.join(seq) instead]", false);
  const src = args[0];
  const items = src instanceof PSet && [...src.m.values()].every(isInt) ? [...src.m.values()] : toArray(src);
  let acc = start;
  for (const x of items) acc = binop('+', acc, x);
  if (typeof acc === 'number' && !floatSumsAgree(start, items, acc)) bail('float sum differs between Python versions');
  return acc;
});
def('min', (args, kws) => extreme('min', args, kws, (a, b) => lt(a, b)));
def('max', (args, kws) => extreme('max', args, kws, (a, b) => lt(b, a)));
def('abs', (args, kws) => {
  noKw(kws); argc('abs', args, 1);
  const v = args[0];
  if (typeof v === 'bigint') return v < 0n ? -v : v;
  if (typeof v === 'number') return Math.abs(v);
  if (typeof v === 'boolean') return v ? 1n : 0n;
  return raise('TypeError', `bad operand type for abs(): '${typeName(v)}'`);
});
def('round', pyRound);
def('sorted', (args, kws) => {
  noKw(kws, ['key', 'reverse']); argc('sorted', args, 1);
  const key = kwGet(kws, 'key', null);
  return sortedArray(key === null ? toArrayUnordered(args[0]) : toArray(args[0]), key, truthy(kwGet(kws, 'reverse', false)));
});
def('reversed', (args, kws) => {
  noKw(kws); argc('reversed', args, 1);
  const v = args[0];
  if (v instanceof PSet || v instanceof PIter) raise('TypeError', `'${typeName(v)}' object is not reversible`, false);
  if (!(Array.isArray(v) || v instanceof Tuple || typeof v === 'string' || v instanceof PRange || v instanceof PDict)) raise('TypeError', `'${typeName(v)}' object is not reversible`, false);
  return arrayIter(toArray(v).reverse());
});
def('enumerate', (args, kws) => {
  noKw(kws, ['start']); argc('enumerate', args, 1, 2);
  let i = toBigIdx(args.length > 1 ? args[1] : kwGet(kws, 'start', 0n));
  const it = iterOf(args[0]);
  return new PIter(() => { const r = it.next(); return r.done ? r : { done: false, value: new Tuple([i++, r.value]) }; });
});
def('zip', (args, kws) => {
  noKw(kws); checkIterArgs('zip', args);
  const its = args.map(iterOf);
  return new PIter(() => {
    const row = [];
    for (const it of its) { const r = it.next(); if (r.done) return { done: true, value: undefined }; row.push(r.value); }
    return { done: false, value: new Tuple(row) };
  });
});
def('map', (args, kws) => {
  noKw(kws);
  if (args.length < 2) raise('TypeError', 'map() must have at least two arguments.', false);
  const fn = args[0], its = args.slice(1).map(iterOf);
  return new PIter(() => {
    const row = [];
    for (const it of its) { const r = it.next(); if (r.done) return { done: true, value: undefined }; row.push(r.value); }
    return { done: false, value: call(fn, row, null) };
  });
});
def('filter', (args, kws) => {
  noKw(kws); argc('filter', args, 2);
  const fn = args[0], it = iterOf(args[1]);
  return new PIter(() => {
    for (;;) {
      const r = it.next();
      if (r.done) return r;
      if (truthy(fn === null ? r.value : call(fn, [r.value], null))) return r;
    }
  });
});
def('any', (args) => { argc('any', args, 1); const it = iterOf(args[0]); for (let r = it.next(); !r.done; r = it.next()) { tick(); if (truthy(r.value)) return true; } return false; });
def('all', (args) => { argc('all', args, 1); const it = iterOf(args[0]); for (let r = it.next(); !r.done; r = it.next()) { tick(); if (!truthy(r.value)) return false; } return true; });
def('divmod', (args) => {
  argc('divmod', args, 2);
  const [a, b] = args;
  if (!isNum(a) || !isNum(b)) return badOperand('divmod()', a, b);
  return new Tuple([binop('//', a, b), binop('%', a, b)]);
});
def('pow', (args, kws) => {
  noKw(kws); argc('pow', args, 2, 3);
  if (args.length === 2) return binop('**', args[0], args[1]);
  const [a, b, m] = args;
  if (!isInt(a) || !isInt(b) || !isInt(m)) raise('TypeError', 'pow() 3rd argument not allowed unless all arguments are integers');
  let e = big(b), mod = big(m);
  if (mod === 0n) raise('ValueError', 'pow() 3rd argument cannot be 0');
  if (e < 0n) bail('pow with a negative exponent and modulus');
  let base = modInt(big(a), mod), r = modInt(1n, mod);
  while (e > 0n) { if (e & 1n) r = modInt(r * base, mod); base = modInt(base * base, mod); e >>= 1n; tick(); }
  return r;
});
def('chr', (args) => {
  argc('chr', args, 1);
  if (!isInt(args[0])) raise('TypeError', `'${typeName(args[0])}' object cannot be interpreted as an integer`);
  const n = big(args[0]);
  if (n < 0n || n > 0x10ffffn) raise('ValueError', 'chr() arg not in range(0x110000)', false);
  if (n > 0xffffn) bail('astral character');
  if (n >= 0xd800n && n <= 0xdfffn) bail('surrogate');
  return String.fromCharCode(Number(n));
});
def('ord', (args) => {
  argc('ord', args, 1);
  const c = args[0];
  if (typeof c !== 'string') raise('TypeError', `ord() expected string of length 1, but ${typeName(c)} found`);
  if (c.length !== 1) raise('TypeError', `ord() expected a character, but string of length ${c.length} found`);
  return BigInt(c.charCodeAt(0));
});
const radix = (name, prefix, base) => def(name, (args) => {
  argc(name, args, 1);
  if (!isInt(args[0])) raise('TypeError', `'${typeName(args[0])}' object cannot be interpreted as an integer`);
  const n = big(args[0]);
  return (n < 0n ? '-' : '') + prefix + (n < 0n ? -n : n).toString(base);
});
radix('hex', '0x', 16); radix('bin', '0b', 2); radix('oct', '0o', 8);
def('repr', (args) => { argc('repr', args, 1); return repr(args[0]); });
def('format', (args) => { argc('format', args, 1, 2); return formatSpec(args[0], args.length > 1 ? strArg(args[1], 'format') : ''); });
def('iter', (args) => { argc('iter', args, 1); return iterOf(args[0]); });
def('next', (args) => {
  argc('next', args, 1, 2);
  if (!(args[0] instanceof PIter)) raise('TypeError', `'${typeName(args[0])}' object is not an iterator`);
  const r = args[0].next();
  if (!r.done) return r.value;
  if (args.length > 1) return args[1];
  return raise('StopIteration');
});
def('isinstance', (args) => {
  argc('isinstance', args, 2);
  const [x, t] = args;
  const types = t instanceof Tuple ? t.a : [t];
  const tn = typeName(x);
  return types.some((ty) => {
    if (!(ty instanceof PType)) return bail('isinstance with this class');
    if (x instanceof PExc) return isSubclass(x.type, ty.name);
    return ty.name === tn || (ty.name === 'int' && tn === 'bool');
  });
});
def('type', (args) => {
  argc('type', args, 1);
  return typeObj(typeName(args[0]));
});

// ---- math (only the functions whose results are exact in JavaScript too)

const mathFn = (name, fn) => [name, new PBuiltin(name, (args, kws) => { noKw(kws); return fn(args); })];
const realArg = (v) => (isNum(v) ? toFloat(v) : raise('TypeError', `must be real number, not ${typeName(v)}`, false));
const intFloor = (name, op) => mathFn(name, (a) => {
  argc(name, a, 1);
  const v = a[0];
  if (isInt(v)) return big(v);
  const x = realArg(v);
  if (Number.isNaN(x)) raise('ValueError', 'cannot convert float NaN to integer');
  if (!Number.isFinite(x)) raise('OverflowError', 'cannot convert float infinity to integer');
  return BigInt(op(x));
});
function isqrt(n) {
  if (n < 2n) return n;
  let x = BigInt(Math.floor(Math.sqrt(Number(n)))) || 1n;
  for (;;) { const y = (x + n / x) >> 1n; if (y >= x && x * x <= n) { while ((x + 1n) * (x + 1n) <= n) x++; return x; } x = y; }
}
const gcd2 = (a, b) => { a = a < 0n ? -a : a; b = b < 0n ? -b : b; while (b) [a, b] = [b, a % b]; return a; };
const needInt = (v) => (isInt(v) ? big(v) : raise('TypeError', `'${typeName(v)}' object cannot be interpreted as an integer`));
const MATH = new PModule('math', new Map([
  ['pi', Math.PI], ['e', Math.E], ['tau', 2 * Math.PI], ['inf', Infinity], ['nan', NaN],
  mathFn('sqrt', (a) => { argc('sqrt', a, 1); const x = realArg(a[0]); if (x < 0) raise('ValueError', 'math domain error'); return Math.sqrt(x); }),
  intFloor('floor', Math.floor), intFloor('ceil', Math.ceil), intFloor('trunc', Math.trunc),
  mathFn('fabs', (a) => { argc('fabs', a, 1); return Math.abs(realArg(a[0])); }),
  mathFn('factorial', (a) => {
    argc('factorial', a, 1);
    if (!isInt(a[0])) bail('factorial of a non-int');
    const n = big(a[0]);
    if (n < 0n) raise('ValueError', 'factorial() not defined for negative values');
    if (n > 3000n) bail('factorial too large');
    let r = 1n;
    for (let i = 2n; i <= n; i++) r *= i;
    tick(Number(n));
    return r;
  }),
  mathFn('gcd', (a) => a.map(needInt).reduce(gcd2, 0n)),
  mathFn('lcm', (a) => a.map(needInt).reduce((x, y) => { if (!x || !y) return 0n; const g = gcd2(x, y); const r = (x / g) * y; return r < 0n ? -r : r; }, 1n)),
  mathFn('isqrt', (a) => { argc('isqrt', a, 1); const n = needInt(a[0]); if (n < 0n) raise('ValueError', 'isqrt() argument must be nonnegative'); return isqrt(n); }),
  mathFn('comb', (a) => {
    argc('comb', a, 2);
    const n = needInt(a[0]), k = needInt(a[1]);
    if (n < 0n || k < 0n) raise('ValueError', 'n must be a non-negative integer', false);
    if (k > n) return 0n;
    if (n > 5000n) bail('comb too large');
    let r = 1n;
    const kk = k > n - k ? n - k : k;
    for (let i = 1n; i <= kk; i++) r = (r * (n - kk + i)) / i;
    return r;
  }),
  mathFn('perm', (a) => {
    argc('perm', a, 1, 2);
    const n = needInt(a[0]), k = a.length > 1 && a[1] !== null ? needInt(a[1]) : n;
    if (n < 0n || k < 0n) raise('ValueError', 'n must be a non-negative integer', false);
    if (k > n) return 0n;
    if (n > 5000n) bail('perm too large');
    let r = 1n;
    for (let i = 0n; i < k; i++) r *= n - i;
    return r;
  }),
  mathFn('isnan', (a) => Number.isNaN(realArg(a[0]))),
  mathFn('isinf', (a) => { const x = realArg(a[0]); return x === Infinity || x === -Infinity; }),
  mathFn('isfinite', (a) => Number.isFinite(realArg(a[0]))),
  mathFn('copysign', (a) => { const x = realArg(a[0]), y = realArg(a[1]); return negative(y) ? -Math.abs(x) : Math.abs(x); }),
  mathFn('pow', (a) => {
    argc('pow', a, 2);
    const x = realArg(a[0]), y = realArg(a[1]);
    if ((x === 0 && y < 0) || (x < 0 && Number.isFinite(y) && !Number.isInteger(y))) raise('ValueError', 'math domain error');
    return powFloat(x, y);
  }),
]));

// ------------------------------------------------------------------ methods

const METHODS = new Map();
const methods = (tn, table) => METHODS.set(tn, new Map(Object.entries(table)));

const REGION = (len, a, b) => {
  let s = maybeInt(a, 0), e = maybeInt(b, len);
  if (s < 0) s = Math.max(0, s + len);
  if (e < 0) e = Math.max(0, e + len);
  return [s, Math.min(e, len)];
};
function splitWs(s, max) {
  const out = [], n = s.length;
  let i = 0;
  for (;;) {
    while (i < n && isWs(s[i])) i++;
    if (i >= n) break;
    if (max === 0) { out.push(s.slice(i)); break; }
    let j = i;
    while (j < n && !isWs(s[j])) j++;
    out.push(s.slice(i, j));
    i = j; max--;
  }
  return out;
}
function splitSep(s, sep, max) {
  if (sep === '') raise('ValueError', 'empty separator');
  const out = [];
  let i = 0;
  for (let count = 0; ; count++) {
    if (max >= 0 && count >= max) { out.push(s.slice(i)); break; }
    const j = s.indexOf(sep, i);
    if (j < 0) { out.push(s.slice(i)); break; }
    out.push(s.slice(i, j));
    i = j + sep.length;
  }
  return out;
}
function stripChars(s, chars, left, right) {
  const drop = chars === null ? isWs : (c) => chars.includes(c);
  let a = 0, b = s.length;
  if (left) while (a < b && drop(s[a])) a++;
  if (right) while (b > a && drop(s[b - 1])) b--;
  return s.slice(a, b);
}
const cased = (c) => c.toLowerCase() !== c || c.toUpperCase() !== c;
function asciiOnly(s, what) { if (/[^\x00-\x7f]/.test(s)) bail(`${what} on non-ASCII text`); }
function findIn(s, sub, a, b, last) {
  const [start, end] = REGION(s.length, a, b);
  if (start > end || start > s.length) return -1;
  const hay = s.slice(0, end);
  return last ? hay.lastIndexOf(sub) < start ? -1 : hay.lastIndexOf(sub) : hay.indexOf(sub, start);
}
const needStr = (v, who) => strArg(v, who);
function justify(s, width, fill, how) {
  const w = toInt(width), f = fill === undefined ? ' ' : strArg(fill, 'fill');
  if (f.length !== 1) raise('TypeError', 'The fill character must be exactly one character long');
  const pad = Math.max(0, w - s.length);
  if (pad > LIMITS.items) bail('too wide');
  if (how === 'l') return s + f.repeat(pad);
  if (how === 'r') return f.repeat(pad) + s;
  const left = Math.floor(pad / 2) + (pad & w & 1);
  return f.repeat(left) + s + f.repeat(pad - left);
}
methods('str', {
  upper: (s, a) => { argc('upper', a, 0); return s.toUpperCase(); },
  lower: (s, a) => { argc('lower', a, 0); return s.toLowerCase(); },
  capitalize: (s) => { if (!s) return s; if (/[^\x00-\x7f]/.test(s[0]) && s[0].toUpperCase().length !== 1) bail('capitalize'); return s[0].toUpperCase() + s.slice(1).toLowerCase(); },
  swapcase: (s) => [...s].map((c) => (c.toLowerCase() !== c ? c.toLowerCase() : c.toUpperCase())).join(''),
  title: (s) => { let prev = false, out = ''; for (const c of s) { out += cased(c) ? (prev ? c.toLowerCase() : c.toUpperCase()) : c; prev = cased(c); } return out; },
  strip: (s, a) => stripChars(s, a.length && a[0] !== null ? needStr(a[0], 'strip') : null, true, true),
  lstrip: (s, a) => stripChars(s, a.length && a[0] !== null ? needStr(a[0], 'lstrip') : null, true, false),
  rstrip: (s, a) => stripChars(s, a.length && a[0] !== null ? needStr(a[0], 'rstrip') : null, false, true),
  split: (s, a, kw) => {
    noKw(kw, ['sep', 'maxsplit']);
    const sep = a.length ? a[0] : kwGet(kw, 'sep', null), max = a.length > 1 ? toInt(a[1]) : maybeInt(kwGet(kw, 'maxsplit', null), -1);
    return sep === null ? splitWs(s, max) : splitSep(s, needStr(sep, 'split'), max);
  },
  rsplit: (s, a, kw) => {
    noKw(kw, ['sep', 'maxsplit']);
    const sep = a.length ? a[0] : kwGet(kw, 'sep', null), max = a.length > 1 ? toInt(a[1]) : maybeInt(kwGet(kw, 'maxsplit', null), -1);
    if (sep === null) { if (max >= 0) bail('rsplit on whitespace with a limit'); return splitWs(s, -1); }
    const parts = splitSep(s, needStr(sep, 'rsplit'), -1);
    if (max < 0 || parts.length - 1 <= max) return parts;
    return [parts.slice(0, parts.length - max).join(sep), ...parts.slice(parts.length - max)];
  },
  join: (s, a) => {
    argc('join', a, 1);
    const items = toArray(a[0]);
    items.forEach((x, i) => { if (typeof x !== 'string') raise('TypeError', `sequence item ${i}: expected str instance, ${typeName(x)} found`); });
    return checkStr(items.join(s));
  },
  replace: (s, a) => {
    argc('replace', a, 2, 3);
    const [old, neu] = [needStr(a[0], 'replace'), needStr(a[1], 'replace')];
    const max = a.length > 2 ? toInt(a[2]) : -1;
    if (max < 0) return checkStr(old === '' ? s.replaceAll('', neu) : s.split(old).join(neu));
    if (old === '') bail('replace of an empty string with a count');
    let out = '', i = 0;
    for (let n = 0; n < max; n++) { const j = s.indexOf(old, i); if (j < 0) break; out += s.slice(i, j) + neu; i = j + old.length; }
    return checkStr(out + s.slice(i));
  },
  find: (s, a) => BigInt(findIn(s, needStr(a[0], 'find'), a[1], a[2], false)),
  rfind: (s, a) => BigInt(findIn(s, needStr(a[0], 'rfind'), a[1], a[2], true)),
  index: (s, a) => { const i = findIn(s, needStr(a[0], 'index'), a[1], a[2], false); if (i < 0) raise('ValueError', 'substring not found'); return BigInt(i); },
  rindex: (s, a) => { const i = findIn(s, needStr(a[0], 'rindex'), a[1], a[2], true); if (i < 0) raise('ValueError', 'substring not found'); return BigInt(i); },
  count: (s, a) => {
    const sub = needStr(a[0], 'count'), [start, end] = REGION(s.length, a[1], a[2]);
    if (start > end) return 0n;
    if (sub === '') return BigInt(end - start + 1);
    const hay = s.slice(start, end);
    let n = 0;
    for (let i = hay.indexOf(sub); i >= 0; i = hay.indexOf(sub, i + sub.length)) n++;
    return BigInt(n);
  },
  startswith: (s, a) => {
    const [start, end] = REGION(s.length, a[1], a[2]);
    const subs = a[0] instanceof Tuple ? a[0].a : [a[0]];
    return subs.some((p) => { needStr(p, 'startswith'); return start <= end && s.slice(start, end).startsWith(p); });
  },
  endswith: (s, a) => {
    const [start, end] = REGION(s.length, a[1], a[2]);
    const subs = a[0] instanceof Tuple ? a[0].a : [a[0]];
    return subs.some((p) => { needStr(p, 'endswith'); return start <= end && s.slice(start, end).endsWith(p); });
  },
  removeprefix: (s, a) => (s.startsWith(needStr(a[0], 'removeprefix')) ? s.slice(a[0].length) : s),
  removesuffix: (s, a) => (a[0] !== '' && s.endsWith(needStr(a[0], 'removesuffix')) ? s.slice(0, s.length - a[0].length) : s),
  isdigit: (s) => { asciiOnly(s, 'isdigit'); return /^[0-9]+$/.test(s); },
  isdecimal: (s) => { asciiOnly(s, 'isdecimal'); return /^[0-9]+$/.test(s); },
  isnumeric: (s) => { asciiOnly(s, 'isnumeric'); return /^[0-9]+$/.test(s); },
  isalpha: (s) => /^\p{L}+$/u.test(s),
  isalnum: (s) => { if (/[^\x00-\x7f]/.test(s) && /\p{N}/u.test(s.replace(/[0-9]/g, ''))) bail('isalnum on non-ASCII digits'); return /^[\p{L}0-9]+$/u.test(s); },
  isupper: (s) => s.toUpperCase() === s && s.toLowerCase() !== s,
  islower: (s) => s.toLowerCase() === s && s.toUpperCase() !== s,
  isspace: (s) => s.length > 0 && [...s].every(isWs),
  zfill: (s, a) => {
    const w = toInt(a[0]);
    if (s.length >= w) return s;
    const sign = /^[+-]/.test(s) ? s[0] : '';
    return sign + '0'.repeat(w - s.length) + s.slice(sign.length);
  },
  center: (s, a) => justify(s, a[0], a[1], 'c'),
  ljust: (s, a) => justify(s, a[0], a[1], 'l'),
  rjust: (s, a) => justify(s, a[0], a[1], 'r'),
  partition: (s, a) => { const sep = needStr(a[0], 'partition'); if (sep === '') raise('ValueError', 'empty separator'); const i = s.indexOf(sep); return new Tuple(i < 0 ? [s, '', ''] : [s.slice(0, i), sep, s.slice(i + sep.length)]); },
  rpartition: (s, a) => { const sep = needStr(a[0], 'rpartition'); if (sep === '') raise('ValueError', 'empty separator'); const i = s.lastIndexOf(sep); return new Tuple(i < 0 ? ['', '', s] : [s.slice(0, i), sep, s.slice(i + sep.length)]); },
  splitlines: (s) => {
    if (/[\v\f\x1c-\x1e\x85\u2028\u2029]/.test(s)) bail('splitlines on exotic separators');
    const parts = s.split(/\r\n|\r|\n/);
    if (parts.at(-1) === '') parts.pop();
    return parts;
  },
  format: (s, a, kw) => checkStr(strFormat(s, a, kw)),
});

function sortInPlace(list, kw) {
  noKw(kw, ['key', 'reverse']);
  const sorted = sortedArray(list.slice(), kwGet(kw, 'key', null), truthy(kwGet(kw, 'reverse', false)));
  list.splice(0, list.length, ...sorted);
  return null;
}
methods('list', {
  append: (l, a) => { argc('append', a, 1); l.push(a[0]); if (l.length > LIMITS.items) bail('list too long'); return null; },
  extend: (l, a) => { argc('extend', a, 1); l.push(...toArray(a[0])); if (l.length > LIMITS.items) bail('list too long'); return null; },
  insert: (l, a) => { argc('insert', a, 2); let i = toInt(a[0]); if (i < 0) i = Math.max(0, i + l.length); l.splice(Math.min(i, l.length), 0, a[1]); return null; },
  pop: (l, a) => {
    argc('pop', a, 0, 1);
    if (!l.length) raise('IndexError', 'pop from empty list');
    let i = a.length ? toInt(a[0]) : -1;
    if (i < 0) i += l.length;
    if (i < 0 || i >= l.length) raise('IndexError', 'pop index out of range');
    return l.splice(i, 1)[0];
  },
  remove: (l, a) => { argc('remove', a, 1); const i = l.findIndex((x) => pyEq(x, a[0])); if (i < 0) raise('ValueError', 'list.remove(x): x not in list', false); l.splice(i, 1); return null; },
  sort: (l, a, kw) => { argc('sort', a, 0); return sortInPlace(l, kw); },
  reverse: (l) => { l.reverse(); return null; },
  index: (l, a) => {
    const [s, e] = REGION(l.length, a[1], a[2]);
    for (let i = s; i < e; i++) if (pyEq(l[i], a[0])) return BigInt(i);
    return raise('ValueError', `${repr(a[0])} is not in list`, false);
  },
  count: (l, a) => { argc('count', a, 1); return BigInt(l.filter((x) => pyEq(x, a[0])).length); },
  copy: (l) => l.slice(),
  clear: (l) => { l.length = 0; return null; },
});
methods('tuple', {
  count: (t, a) => { argc('count', a, 1); return BigInt(t.a.filter((x) => pyEq(x, a[0])).length); },
  index: (t, a) => {
    const [s, e] = REGION(t.a.length, a[1], a[2]);
    for (let i = s; i < e; i++) if (pyEq(t.a[i], a[0])) return BigInt(i);
    return raise('ValueError', 'tuple.index(x): x not in tuple', false);
  },
});
methods('dict', {
  get: (d, a) => { argc('get', a, 1, 2); const e = d.m.get(hashKey(a[0])); return e ? e[1] : a.length > 1 ? a[1] : null; },
  keys: (d) => new PView('keys', d),
  values: (d) => new PView('values', d),
  items: (d) => new PView('items', d),
  pop: (d, a) => {
    argc('pop', a, 1, 2);
    const h = hashKey(a[0]), e = d.m.get(h);
    if (e) { d.m.delete(h); return e[1]; }
    if (a.length > 1) return a[1];
    return raiseKey(a[0]);
  },
  popitem: (d) => {
    if (!d.m.size) raise('KeyError', 'popitem(): dictionary is empty');
    const [h, [k, v]] = [...d.m.entries()].at(-1);
    d.m.delete(h);
    return new Tuple([k, v]);
  },
  setdefault: (d, a) => { argc('setdefault', a, 1, 2); const e = d.m.get(hashKey(a[0])); if (e) return e[1]; const v = a.length > 1 ? a[1] : null; dictSet(d, a[0], v); return v; },
  update: (d, a, kw) => { const src = makeDict(a, kw); for (const [k, v] of src.m.values()) dictSet(d, k, v); return null; },
  copy: (d) => makeDict([d], null),
  clear: (d) => { d.m.clear(); return null; },
});
const asSet = (v) => (v instanceof PSet ? v : newSet(toArrayUnordered(v), false));
const setOp = (op) => (s, a) => {
  let r = s;
  for (const other of a) r = setBinary(op, r, asSet(other));
  return a.length ? r : derivedSet([...s.m.values()], s);
};
methods('set', {
  add: (s, a) => { argc('add', a, 1); setAdd(s, a[0]); return null; },
  remove: (s, a) => { argc('remove', a, 1); if (!s.m.has(hashKey(a[0]))) raiseKey(a[0]); setRemove(s, a[0]); return null; },
  discard: (s, a) => { argc('discard', a, 1); setRemove(s, a[0]); return null; },
  union: setOp('|'),
  intersection: (s, a) => { let r = s; for (const o of a) r = setBinary('&', r, asSet(o)); return a.length ? r : derivedSet([...s.m.values()], s); },
  difference: setOp('-'),
  symmetric_difference: (s, a) => { argc('symmetric_difference', a, 1); return setBinary('^', s, asSet(a[0])); },
  issubset: (s, a) => { argc('issubset', a, 1); const o = asSet(a[0]); return [...s.m.keys()].every((k) => o.m.has(k)); },
  issuperset: (s, a) => { argc('issuperset', a, 1); const o = asSet(a[0]); return [...o.m.keys()].every((k) => s.m.has(k)); },
  isdisjoint: (s, a) => { argc('isdisjoint', a, 1); const o = asSet(a[0]); return [...s.m.keys()].every((k) => !o.m.has(k)); },
  update: (s, a) => { for (const o of a) { if (o instanceof PSet || o instanceof PDict) s.hist = null; for (const x of toArrayUnordered(o)) setAdd(s, x); } return null; },
  copy: (s) => derivedSet([...s.m.values()], s),
  clear: (s) => { s.m.clear(); s.hist = []; return null; },
});
methods('int', {
  bit_length: (n) => BigInt(bitLen(n)),
});
methods('float', {
  is_integer: (x) => Number.isFinite(x) && Number.isInteger(x),
});

// ------------------------------------------------------------------ running a program

// Runs `code`. Result: { status: 'ok', output, value? } | { status: 'error', output, error: { type, message, line } }
// | { status: 'syntax' | 'unsupported', reason }.
export function execPython(code) {
  S = { ticks: 0, depth: 0, maxDepth: 0, out: [], outLen: 0, outLines: 0, cur: { line: 1, multi: false }, builtins: BUILTINS, math: MATH, mod: null };
  try {
    const prog = new Parser(tokenize(String(code).replace(/\r\n?/g, '\n'))).program();
    S.mod = new Frame(null, null, null, null, true);
    const last = prog.length && prog.at(-1).k === 'expr' ? prog.pop() : null;
    const done = () => (S.maxDepth >= 980 ? bail('recursion depth too close to the limit') : null);
    if (execBlock(prog, S.mod)) bail('break, continue or return outside its block');
    let value;
    if (last) { S.cur = last; value = ev(last.e, S.mod); S.cur = last; }
    done();
    const result = { status: 'ok', output: S.out.join(''), steps: S.ticks };
    if (last) { result.exprValue = value; result.exprNode = last.e; result.exprRepr = value === null ? null : exprRepr(value); }
    return result;
  } catch (e) {
    const output = S?.out.join('') ?? '';
    if (e instanceof ParseError) return { status: 'syntax', reason: e.message };
    if (e instanceof Unsupported) return { status: 'unsupported', reason: e.message };
    if (e instanceof Raised) {
      if (e.multi) return { status: 'unsupported', reason: 'the failing statement spans several lines' };
      if (S.maxDepth >= 980 && !e.deep) return { status: 'unsupported', reason: 'recursion depth too close to the limit' };
      let message = null;
      if (e.exc.stable) { try { message = excStr(e.exc); } catch { message = null; } }
      return { status: 'error', output, error: { type: e.exc.type, message, line: e.line } };
    }
    if (e instanceof RangeError) return { status: 'unsupported', reason: 'stack limit' };
    return { status: 'unsupported', reason: `internal: ${e?.stack ?? e}` };
  } finally { S = null; }
}
function exprRepr(v) {
  if (v instanceof PFunc || v instanceof PBuiltin || v instanceof PBound || v instanceof PModule || v instanceof PIter) bail('repr of a function or iterator');
  return repr(v);
}

// ------------------------------------------------------------------ reading the message

// Same length as the input, accents and Turkish letters folded, so match positions apply to the original text.
const TR_FOLD = { İ: 'i', I: 'i', ı: 'i', Ş: 's', ş: 's', Ğ: 'g', ğ: 'g', Ü: 'u', ü: 'u', Ö: 'o', ö: 'o', Ç: 'c', ç: 'c' };
const keepFold = (s) => s.replace(/[İIıŞşĞğÜüÖöÇç]/g, (c) => TR_FOLD[c]).toLowerCase();

// Words that ask for what a piece of code prints, returns or evaluates to.
const ASK_EN = [
  /\b(?:what|which)\b[^.?!]*?\b(?:print|prints|printed|printing|output|outputs|display|displays|displayed|return|returns|returned|result|results|value|evaluate|evaluates|evaluated|yield|yields|produce|produces|produced|show|shows|shown|give|gives|equal|equals|come out)\b/,
  /\b(?:output|result)\b[^.?!]*\?/,
  /^(?:please\s+)?(?:predict|determine|find|tell me|show me|give me|work out)\b.*\b(?:output|result|value)\b/,
  /^(?:please\s+)?(?:evaluate|execute|run|eval)\b/,
  /\bwhat'?s\b/,
];
const ASK_TR = [
  /\b(?:ne|kac)\s+(?:yazdirir|yazar|basar|dondurur|verir|yazdirilir|cikar|olur|eder|gosterir|uretir)\b/,
  /\bcikti(?:si|sini|yi)?\b/,
  /\bsonuc(?:u|unu)?\b.*\b(?:ne|nedir|kac|nasil)\b/,
  /\bdeger(?:i|ini)?\b.*\b(?:ne|nedir|kac)\b/,
  /\bne\s+(?:yazdirir|yazar)\b/,
];
const WRITE_EN = /\b(?:write|writes me|create|generate|implement|develop|build|make me|code me|how (?:do|can|could|would|should|to)|show me how|fix|debug|refactor|rewrite|convert|translate|optimi[sz]e|improve|complete|finish|correct|explain how)\b/;
const WRITE_TR = /\b(?:yaz|yazin|yazsana|yazabilir|yazar misin|yazar misiniz|olustur|olusturur musun|uret|gelistir|kodla|hazirla|duzelt|tamamla|nasil yazilir|nasil yapilir|nasil yazdirilir|nasil yazdirirm|nasil yazarim|ornek ver)\b/;
const VALUE_WORDS = /\b(?:return|returns|returned|evaluate|evaluates|evaluated|value|result|results|equal|equals|dondur|dondurur|deger|degeri|sonuc|sonucu|eder)\b/;
const PRINT_WORDS = /\b(?:print|prints|printed|output|outputs|display|displays|yazdir|yazdirir|yazar|cikti|ciktisi|basar|screen|ekrana)\b/;

// Question wording around a snippet that has no fence or backticks: peeled off the start and the end of the message.
const FILLER = '(?:\\s|[,:;\\-–—]|\\.(?!\\w))*';
const LEAD = [
  new RegExp(`^(?:so|ok|okay|hey|hi|hello|merhaba|selam|please|lutfen|can you(?: please)?(?: tell| show) me|could you(?: please)?(?: tell| show) me|tell me|show me|i(?: want| need) to know|do you know|predict|determine|find|work out)\\b${FILLER}`),
  new RegExp(`^(?:what|which)(?:'s|\\s+is|\\s+will be|\\s+would be|\\s+does|\\s+will|\\s+would|\\s+do|\\s+should)?\\s+(?:be\\s+)?(?:the\\s+)?(?:(?:final|exact|expected)\\s+)?(?:output|result|value|answer)\\s+(?:of|for|from|when|if)\\s+(?:running\\s+|executing\\s+|calling\\s+|evaluating\\s+)?`),
  new RegExp(`^(?:what|which)\\s+(?:does|will|would)\\s+(?:python|the\\s+python\\s+(?:code|interpreter)|this(?:\\s+python)?\\s+(?:code|program|script|snippet|statement|line)|that|it|the\\s+(?:code|program|script|snippet|following))?\\s*(?:print|output|display|show|return|give|produce|yield|evaluate to|equal)(?![\\w(=.])(?:\\s+out)?\\s*(?:for|when|if|from|on)?${FILLER}`),
  new RegExp(`^(?:what|which)(?:'s|\\s+is|\\s+does|\\s+will)\\s+(?:the\\s+)?(?:this\\s+)?(?:following\\s+)?(?:python\\s+)?(?:expression\\s+|code\\s+|statement\\s+)?${FILLER}`),
  new RegExp(`^(?:evaluate|execute|run|eval|compute)\\s*(?:this|the following)?\\s*(?:python\\s*)?(?:code|expression|statement|snippet)?${FILLER}`),
  new RegExp(`^(?:in\\s+python|python(?:'da|'de|da|de)?|using python)(?![\\w(]|\\s*[=(\\[.])${FILLER}`),
  new RegExp(`^(?:the\\s+following|this|bu|su|asagidaki|verilen)?\\s*(?:python\\s+)?(?:kodu|kod|code|snippet|program|programi|script|expression|statement|ifade|ifadesi|satiri|komutu)(?![\\w(]|\\s*[=(\\[.])${FILLER}`),
  new RegExp(`^(?:output|result|prints?|cikti|ciktisi|sonuc|sonucu)(?![\\w(]|\\s*[=(\\[.])\\s*(?:of|for)?${FILLER}`),
  new RegExp(`^(?:(?:bu|su|asagidaki|verilen)\\s+)?(?:python\\s+)?(?:kodu|kod|programi|ifadeyi|ifadesi)?\\s*(?:ne\\s+(?:yazdirir|yazar|basar|dondurur|verir|olur|cikar)|(?:ciktisi|sonucu|degeri)\\s*(?:ne|nedir|kac)(?:\\s+olur)?|kac\\s+(?:yazdirir|eder))${FILLER}`),
];
const TRAIL = [
  new RegExp(`(?:^|\\s)(?:and\\s+)?(?:so\\s+)?(?:what|which)\\b[^'"\`()\\[\\]{}]*$`),
  new RegExp(`\\s+(?:in\\s+python|python(?:'da|'de|da|de)?)\\s*[?.!]*$`),
  new RegExp(`\\s+(?:evaluates?|returns?|gives?|prints?|outputs?|equals?|yields?|results?)(?:\\s+(?:to|in|out))?\\s*[?.!]*$`),
  new RegExp(`\\s+(?:is|will be)\\s+(?:printed|displayed|the output|the result)\\s*[?.!]*$`),
  new RegExp(`\\s+(?:ne\\s+(?:yazdirir|yazar|basar|dondurur|verir|olur|cikar|eder)|(?:ciktisi|sonucu|degeri)\\s*(?:ne|nedir|kac)?(?:\\s+olur)?|kac\\s+(?:yazdirir|eder|olur)|nedir)\\s*[?.!]*$`),
  new RegExp(`\\s*[?!]+$`),
  new RegExp(`\\s+(?:in\\s+python|python(?:'da|'de|da|de)?)\\s*$`),
];
const ASKING = new Set([0, 1, 2, 3, 4, 7, 8]); // LEAD entries that already ask for the output

function peelQuestion(text) {
  let rest = text.trim(), asked = false, changed = true;
  for (let guard = 0; changed && guard < 12; guard++) {
    changed = false;
    const f = keepFold(rest);
    for (let i = 0; i < LEAD.length && !changed; i++) {
      const m = LEAD[i].exec(f);
      if (m && m[0].length) { rest = rest.slice(m[0].length); if (ASKING.has(i)) asked = true; changed = true; }
    }
    if (changed) continue;
    for (let i = 0; i < TRAIL.length && !changed; i++) {
      const m = TRAIL[i].exec(f);
      if (m && m.index > 0 && m[0].length) { rest = rest.slice(0, m.index); if (i !== 5 && i !== 1 && i !== 6) asked = true; changed = true; }
    }
  }
  return { code: rest.replace(/^[\s:;,\-–—]+|[\s:;,\-–—]+$/g, ''), asked };
}

const PY_TAGS = new Set(['', 'python', 'py', 'python3', 'py3', 'python2']);
const fixQuotes = (c) => c.replace(/[“”„]/g, '"').replace(/[‘’]/g, "'").replace(/[   ]/g, ' ');

// The code in the message and the words around it, or null when the message holds no single snippet.
function findCode(text) {
  const fenced = [...text.matchAll(/```([^\n`]*)\n([\s\S]*?)```/g)];
  if (fenced.length > 1) return null;
  if (fenced.length === 1) {
    const [block, tag, code] = fenced[0];
    const lang = tag.trim().toLowerCase();
    if (!PY_TAGS.has(lang) || lang === 'python2') return null;
    return { code, tag: lang, mode: 'fence', prose: text.replace(block, ' ') };
  }
  const open = /```([^\n`]*)\n([\s\S]+)$/.exec(text);
  if (open) {
    const lang = open[1].trim().toLowerCase();
    if (!PY_TAGS.has(lang) || lang === 'python2') return null;
    return { code: open[2], tag: lang, mode: 'fence', prose: text.slice(0, open.index) };
  }
  const one = /```\s*(python|py)?\s*([^`]+?)\s*```/i.exec(text);
  if (one) return { code: one[2], tag: (one[1] ?? '').toLowerCase(), mode: 'fence', prose: text.replace(one[0], ' ') };
  const inline = [...text.matchAll(/(?<!`)(`{1,2})(?!`)([^`\n]+?)\1(?!`)/g)];
  if (inline.length > 1) return null;
  if (inline.length === 1) return { code: inline[0][2], tag: '', mode: 'inline', prose: text.replace(inline[0][0], ' ') };
  return null;
}

const LOOKS_LIKE_CODE = /[()[\]{}=+\-*/%<>]|\b(?:and|or|not|in|is|if|lambda)\b|^\s*(?:print|len|sum|min|max|abs|round|sorted|type|str|int|float|list|dict|set|tuple|range)\b/;

const PY_SIGNAL = /\bpython|\bpy\b|\bprint\s*\(|\b(?:kodu?|code|snippet|script|program|programi)\b/;

// Does the message ask for the output of code, and where is the code? { code, tag, mode, prose, asked } or null.
function readMessage(raw) {
  const text = fixQuotes(String(raw ?? '')).trim();
  if (!text || text.length > 4000) return null;
  const found = findCode(text);
  if (found) {
    const prose = keepFold(found.prose.replace(/[`]/g, ' '));
    const asked = ASK_EN.some((re) => re.test(prose)) || ASK_TR.some((re) => re.test(prose)) || /\bwhat'?s\s*:?\s*$|^\s*(?:what|ne)\s*(?:is|nedir)?\s*[:?]*\s*$/.test(prose);
    const write = WRITE_EN.test(prose) || WRITE_TR.test(prose);
    if (!asked || write) return null;
    return { ...found, asked, prose: found.prose };
  }
  if (/```/.test(text)) return null;
  const peeled = peelQuestion(text);
  if (!peeled.asked || !peeled.code || !LOOKS_LIKE_CODE.test(peeled.code)) return null;
  const folded = keepFold(text);
  if (!PY_SIGNAL.test(folded)) return null; // plain arithmetic or a trivia question is not ours
  if (WRITE_EN.test(folded.replace(keepFold(peeled.code), ' ')) || WRITE_TR.test(folded.replace(keepFold(peeled.code), ' '))) return null;
  const prose = text.replace(peeled.code, ' ');
  return { code: peeled.code, tag: '', mode: 'cue', prose, asked: true };
}

// ------------------------------------------------------------------ the answer

const words = {
  en: {
    prints: (s) => `It prints \`${s}\`.`, printsBlock: (b) => `It prints:\n${b}`, nothing: 'It prints nothing.', blank: 'It prints an empty line.',
    value: (s) => `It evaluates to \`${s}\`.`, nothingAnswer: 'nothing',
    raises: (what, line) => `It raises \`${what}\` on line ${line}.`, thenRaises: (what, line) => `Then it raises \`${what}\` on line ${line}.`,
  },
  tr: {
    prints: (s) => `Çıktı: \`${s}\``, printsBlock: (b) => `Çıktısı:\n${b}`, nothing: 'Hiçbir şey yazdırmaz.', blank: 'Boş bir satır yazdırır.',
    value: (s) => `Sonuç: \`${s}\``, nothingAnswer: 'hiçbir şey',
    raises: (what, line) => `${line}. satırda \`${what}\` hatası oluşur.`, thenRaises: (what, line) => `Ardından ${line}. satırda \`${what}\` hatası oluşur.`,
  },
};
const fence = (s) => `\`\`\`\n${s}\n\`\`\``;
const inlineSafe = (s) => s.length > 0 && s.length <= 80 && !s.includes('`') && !s.includes('\n') && s === s.trim();

function buildAnswer(read, run, lang) {
  const w = words[lang];
  const code = read.code.replace(/^\n+|\s+$/g, '');
  const outLines = run.output === '' ? [] : run.output.replace(/\n$/, '').split('\n');
  const outText = outLines.join('\n');
  const showOutput = () => {
    if (!outLines.length) return null;
    if (outLines.length === 1 && outText === '') return w.blank;
    return outLines.length === 1 && inlineSafe(outText) ? w.prints(outText) : w.printsBlock(fence(outText));
  };
  let text, answer;
  if (run.status === 'error') {
    const what = run.error.message ? `${run.error.type}: ${run.error.message}` : run.error.type;
    const lead = showOutput();
    text = lead ? `${lead}\n${w.thenRaises(what, run.error.line)}` : w.raises(what, run.error.line);
    answer = run.error.type;
  } else if (run.exprRepr !== null && run.exprRepr !== undefined) {
    text = w.value(run.exprRepr);
    answer = run.exprRepr;
  } else {
    text = showOutput() ?? w.nothing;
    answer = outLines.length ? outText : w.nothingAnswer;
  }
  return {
    source: 'solve', kind: 'python', answer, text, steps: [], facts: [text.replace(/\n```[\s\S]*?```/g, '').replace(/\n/g, ' ')],
    expression: code, confidence: read.mode === 'cue' ? 0.92 : 0.95, state: null,
  };
}

// The value of a lone expression is only the answer when the asker wants a value and nothing else was printed.
function resolveMode(read, run) {
  if (run.status === 'error' || run.exprRepr === null || run.exprRepr === undefined) return run;
  const lone = run.exprNode && run.steps !== undefined && !run.output;
  if (!lone) return null;
  const node = run.exprNode;
  if (node.k === 'name' || node.k === 'attr') return null; // a bare name asks about the name, not a computed value
  return run;
}

// "What does Python print for print(7 // 2)?" -> the exact output, or null when the message is not such a question,
// the code leaves the supported subset, or its result depends on the Python version.
export function runPython(text, { lang = 'en' } = {}) {
  const read = readMessage(text);
  if (!read) return null;
  const prose = read.prose.replace(/`/g, ' ');
  const l = (guessLanguage(prose) ?? lang) === 'tr' ? 'tr' : 'en';
  let run = execPython(read.code.replace(/^\n+/, ''));
  if (run.status !== 'ok' && run.status !== 'error') return null;
  if (run.status === 'error') {
    if (read.mode === 'cue' && /^(?:NameError|UnboundLocalError)$/.test(run.error.type)) return null;
    if (run.error.type === 'NameError' && read.tag === '' && !/\bpython\b|\bpy\b/i.test(String(text))) return null;
  }
  if (run.status === 'ok' && run.exprRepr !== null && run.exprRepr !== undefined) {
    const folded = keepFold(prose);
    const printAsk = PRINT_WORDS.test(folded), valueAsk = VALUE_WORDS.test(folded);
    const lone = !run.output && run.steps !== undefined;
    if (!lone && !(valueAsk && !printAsk)) return null;
    run = resolveMode(read, run);
    if (!run) return null;
  } else if (run.status === 'ok' && read.mode === 'cue' && !run.output) return null;
  return buildAnswer(read, run, l);
}
