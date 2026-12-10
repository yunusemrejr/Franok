// Everyday word-problem schemas, English and Turkish: two-quantity relations, ratio splits, unit rates, pipes, two-period totals,
// geometry by name, shopping totals, a group and its complement, time-unit conversion and the clock-hand angle.
// schemaSolver(ctx) returns { kind, answer, text, steps, confidence } or null. A schema answers only when every number in the
// text is bound to a role and the question asks for exactly one quantity; anything else returns null.
// ctx comes from solve.mjs: { t (normalized original), w0 (folded, spelled numbers as digits, apostrophe suffixes removed), L }.
import { fold } from './text.mjs';
import { num, fmt, cash, out, currencyOf, nearInt } from './problems.mjs';

const T = (L, en, tr) => (L === 'tr' ? tr : en);
const D = String.raw`\d+(?:[.,]\d+)?`;
const EPS = 1e-9;

// ---------------------------------------------------------------- helpers

const nums = (s) => [...s.matchAll(new RegExp(D, 'g'))];
const hasDecimal = (s) => new RegExp(String.raw`\d[.,]\d`).test(s.replace(/\d{1,3}(?:[.,]\d{3})+(?!\d)/g, ''));

// Word stem good enough to tell whether two words name the same thing ("pens" and "pen", "kalemler" and "kalem").
const IRREGULAR = { men: 'man', women: 'woman', children: 'child', kids: 'kid', feet: 'foot', people: 'person', mice: 'mouse' };
function stem(w) {
  w = IRREGULAR[w] ?? w;
  w = w.replace(/(?:ler|lar)(?:i|in|e|a|de|da|den|dan)?$/, '');
  if (w.length > 3) {
    if (/ies$/.test(w)) w = w.slice(0, -3) + 'y';
    else if (/(?:xes|ches|shes|sses)$/.test(w)) w = w.slice(0, -2);
    else if (/s$/.test(w) && !/(?:ss|us|is)$/.test(w)) w = w.slice(0, -1);
  }
  return w;
}
function same(a, b) {
  a = stem(a); b = stem(b);
  if (a === b) return true;
  const p = Math.min(a.length, b.length);
  return p >= 3 && a.slice(0, p) === b.slice(0, p) && Math.abs(a.length - b.length) <= 3;
}

// The text of the question clause: from the last clause break before the last question word to the end.
// Turkish keeps only the two words before "kac", since the subject precedes the question word there.
function askClause(s, L, extra = '') {
  let idx = -1;
  for (const m of s.matchAll(new RegExp(String.raw`\b(?:how|what|which|kac|ne kadar${extra})\b`, 'g'))) idx = m.index;
  if (idx < 0) return null;
  const start = Math.max(s.lastIndexOf(',', idx), s.lastIndexOf('.', idx), s.lastIndexOf(';', idx), s.lastIndexOf('?', idx), s.lastIndexOf('!', idx)) + 1;
  if (L !== 'tr') return s.slice(start);
  const before = s.slice(start, idx).trim().split(/\s+/).filter(Boolean).slice(-2).join(' ');
  return `${before} ${s.slice(idx)}`.trim();
}
const withoutAsk = (s, clause) => (clause ? s.replace(clause, ' ') : s);

// Original spelling of a folded word, so names and nouns keep their capitals and Turkish letters in the answer.
function original(ctx, folded, capital = false) {
  let found = folded;
  for (const m of ctx.t.matchAll(/[\p{L}]+/gu)) if (fold(m[0]) === folded) { found = m[0]; break; }
  return capital ? found.charAt(0).toLocaleUpperCase(ctx.L === 'tr' ? 'tr' : 'en') + found.slice(1) : found;
}
// Whole numbers for counts; decimals only when the text itself has decimals or money.
const countOk = (x, s, loose) => Number.isFinite(x) && x >= -EPS && (nearInt(x) || hasDecimal(s) || loose !== '');
// Quantities that may be fractional (cups, kilograms, money); everything else counts whole things.
const MEASURE = /\b(?:cups?|liters?|litres?|kg|kilograms?|grams?|ml|meters?|metres?|cm|km|pounds?|ounces?|dollars?|euros?|tl|lira|litre|bardak|gram|metre)\b/;
const clean = (x) => (Math.abs(x) < EPS ? 0 : Math.round(x * 1e9) / 1e9);

// ---------------------------------------------------------------- 1. two quantities: a multiple or a difference, plus a sum or a difference

const NOT_NAME = new Set(('a an the he she they it we i you there here and or but if then so when while that this these those each both all one two three four five six seven eight nine ten '
  + 'together total sum difference how what which who whom whose where why also now today yesterday tomorrow later ago next of in on at by for from with to is are was were has have had '
  + 've ile ise ama fakat bir bu su o ki de da toplam toplami birlikte beraber ikisi ikisinin kac ne hangi').split(' '));
const GROW = 'older|more|taller|heavier|longer|bigger|larger|faster|greater';
const SHRINK = 'younger|fewer|less|shorter|lighter|smaller|slower';
const VERB = String.raw`(?:has|have|had|is|are|was|were|weighs|earns|reads|read|owns?|scored|saved|collected|sold|ate|baked|made|picked|found|bought)`;

function relation(s, L) {
  const x = String.raw`([a-z]+)`;
  if (L === 'tr') return relationTr(s, x, L);
  let m = s.match(new RegExp(String.raw`\b${x} ${VERB} (?:(${D}) times|(twice|double|triple|thrice|half)) as (?:many|much|old|tall|long|heavy|big|large|fast)(?: ([a-z]+))? as ${x}\b`));
  if (m) {
    const k = m[2] ? num(m[2], L) : { twice: 2, double: 2, triple: 3, thrice: 3, half: 0.5 }[m[3]];
    return k > 0 ? { x: m[1], y: m[5], k, c: 0, used: m[2] ? 1 : 0, noun: m[4], unit: '' } : null;
  }
  m = s.match(new RegExp(String.raw`\b${x} ${VERB} (${D})(?: ([a-z]+))? (${GROW}|${SHRINK})(?: ([a-z]+))? than ${x}\b`));
  if (!m) return null;
  const d = num(m[2], L);
  if (!(d >= 0)) return null;
  const unit = m[3] && !/^(?:more|fewer|less|older|younger)$/.test(m[3]) ? m[3] : '';
  return { x: m[1], y: m[6], k: 1, c: new RegExp(`^(?:${GROW})$`).test(m[4]) ? d : -d, used: 1, noun: m[5], unit };
}

function relationTr(s, x, L) {
  // "Ali'nin yasi Veli'nin yasinin 3 kati", "Ali Veli'den 4 yas buyuktur"
  let m = s.match(new RegExp(String.raw`\b${x} (?:[a-z]+ )?${x} (?:[a-z]+ )?(${D}) kat`));
  if (m) {
    const k = num(m[3], L);
    if (k > 0) return { x: m[1], y: m[2], k, c: 0, used: 1, noun: undefined, unit: '' };
  }
  m = s.match(new RegExp(String.raw`\b${x} ${x} (${D})(?: ([a-z]+))? (buyuk|kucuk|fazla|az|uzun|kisa|agir|hafif)`));
  if (m) {
    const d = num(m[3], L);
    if (d >= 0) return { x: m[1], y: m[2], k: 1, c: /^(?:buyuk|fazla|uzun|agir)$/.test(m[5]) ? d : -d, used: 1, noun: undefined, unit: m[4] ?? '' };
  }
  return null;
}

function twoQuantities(ctx, s, L) {
  const rel = relation(s, L);
  if (!rel || rel.x === rel.y || NOT_NAME.has(rel.x) || NOT_NAME.has(rel.y)) return null;
  const clause = askClause(s, L);
  if (!clause || /\b(?:will|would|ago|next|later|more|less|fewer|than|times|difference|together|total|altogether|toplam\w*|sonra|once|fark\w*)\b|\bin \d/.test(clause)) return null;
  const asksX = new RegExp(String.raw`\b${rel.x}\b`).test(clause), asksY = new RegExp(String.raw`\b${rel.y}\b`).test(clause);
  if (asksX === asksY) return null;
  const rest = withoutAsk(s, clause);
  const diffCue = /\bdifference\b|\bfark\w*/.test(rest);
  const sumCue = /\b(?:together|altogether|in total|in all|combined|sum|add up|adds up|totals?|both)\b|\btoplam\w*|\bbirlikte\b|\bberaber\b|\bikisinin\b/.test(rest);
  if (diffCue === sumCue) return null;
  const values = nums(s).map((m) => num(m[0], L));
  if (values.length !== rel.used + 1) return null;
  if (rel.used) {
    const own = values.indexOf(rel.c !== 0 ? Math.abs(rel.c) : rel.k);
    if (own < 0) return null;
    values.splice(own, 1);
  }
  const Sv = values[0];
  if (!(Sv > 0)) return null;
  const { k, c } = rel;
  let y;
  if (sumCue) y = (Sv - c) / (k + 1);
  else if (k > 1 - EPS && k < 1 + EPS) return null;
  else if (k > 1 && c >= 0) y = (Sv - c) / (k - 1);
  else if (k < 1 && c <= 0) y = (Sv + c) / (1 - k);
  else return null;
  const xv = k * y + c;
  const cur = currencyOf(ctx.t);
  if (!(y > -EPS) || !(xv > -EPS) || !countOk(y, s, cur) || !countOk(xv, s, cur)) return null;
  const [yv, xr] = [clean(y), clean(xv)];
  const nameX = original(ctx, rel.x, true), nameY = original(ctx, rel.y, true);
  const [askName, askVal] = asksX ? [nameX, xr] : [nameY, yv];
  const age = /\bhow old\b|\byas\w*|\byil\b|\bage\b|\bages\b|\bolder\b|\byounger\b|\bold\b/.test(s);
  const f = (v) => fmt(v, L, 4);
  const noun = rel.noun ? ` ${rel.noun}` : '';
  const kTxt = fmt(k, L, 4);
  const shift = `x ${c < 0 ? '−' : '+'} ${f(Math.abs(c))}`;
  const lead = `${nameY} = x, ${nameX} = ${k === 1 ? shift : `${kTxt}x`}`;
  const eq = k === 1 ? `x + (${shift}) = ${f(Sv)}` : `x + ${kTxt}x = ${f(Sv)}`;
  const steps = [];
  if (sumCue) {
    steps.push(T(L, `Let ${lead}.`, `${lead} olsun.`));
    steps.push(k === 1 ? T(L, `${eq}, so 2x ${c < 0 ? '+' : '−'} ${f(Math.abs(c))} = ${f(Sv)}.`, `${eq}; 2x ${c < 0 ? '+' : '−'} ${f(Math.abs(c))} = ${f(Sv)}.`)
      : T(L, `${eq}, so ${f(k + 1)}x = ${f(Sv)}.`, `${eq}; ${f(k + 1)}x = ${f(Sv)}.`));
    steps.push(k === 1 ? `x = (${f(Sv)} ${c < 0 ? '+' : '−'} ${f(Math.abs(c))}) ÷ 2 = ${f(yv)}` : `x = ${f(Sv)} ÷ ${f(k + 1)} = ${f(yv)}`);
  } else {
    steps.push(T(L, `Let ${lead}.`, `${lead} olsun.`));
    const dk = k > 1 ? k - 1 : 1 - k;
    steps.push(k > 1 ? `${kTxt}x − x = ${f(Sv)}, ${T(L, 'so', 'yani')} ${f(dk)}x = ${f(Sv)}` : `x − ${kTxt}x = ${f(Sv)}, ${T(L, 'so', 'yani')} ${f(dk)}x = ${f(Sv)}`);
    steps.push(`x = ${f(Sv)} ÷ ${f(dk)} = ${f(yv)}`);
  }
  steps.push(`${nameX} = ${k === 1 ? `${f(yv)} ${c < 0 ? '−' : '+'} ${f(Math.abs(c))}` : `${kTxt} × ${f(yv)}`} = ${f(xr)}`);
  const unitTxt = rel.unit && !/^(?:years?|yrs?|yas)$/.test(rel.unit) ? ` ${rel.unit}` : '';
  const line = age
    ? T(L, `${askName} is ${f(askVal)} years old.`, `${askName} ${f(askVal)} yaşındadır.`)
    : T(L, `${askName} has ${f(askVal)}${noun || unitTxt}.`, `${askName} için sonuç ${f(askVal)}${noun || unitTxt}.`);
  steps.push(line);
  return out('relation', f(askVal), line, steps, 0.92);
}

// ---------------------------------------------------------------- 2. ratio split

function ratioSplit(ctx, s, L) {
  if (!/\bratio\b|\boran\w*/.test(s) || /\bclock\b|\bo clock\b|\bsaat\b.*\bacı|\bangle\b|\bkarisim\b|\bmixture\b|\bmix\b/.test(s)) return null;
  const clause = askClause(s, L);
  if (!clause || /\b(?:more|fewer|less|than|older|younger|times|difference|percent|fazla|az|kat)\b|%/.test(withoutAsk(s, clause))) return null;
  const rm = s.match(/(\d+)\s*[:/]\s*(\d+)(?:\s*[:/]\s*(\d+))?/) ?? s.match(/\b(\d+)\s+(?:to|ye|e)\s+(\d+)(?:\s+to\s+(\d+))?\b/);
  if (!rm) return null;
  const parts = rm.slice(1).filter(Boolean).map(Number);
  if (parts.some((p) => !(p > 0) || p > 1e6)) return null;
  let names;
  const en = s.match(/\bratio of (?:the )?([a-z]+) to (?:the )?([a-z]+)(?: to (?:the )?([a-z]+))?/) ?? s.match(/\b([a-z]+),? ([a-z]+)(?:,? and| and) ([a-z]+) (?:are |is )?in (?:the )?ratio\b/) ?? s.match(/\b([a-z]+) and ([a-z]+) (?:are |is )?in (?:the )?ratio\b/);
  if (en) names = en.slice(1).filter(Boolean);
  else {
    const tr = s.match(/\b([a-z]+) (?:ve|ile) ([a-z]+)(?: (?:ve|ile) ([a-z]+))?(?: [a-z]+){0,2}? orani?\w*\b/) ?? s.match(/\b([a-z]+) ([a-z]+)(?: ([a-z]+))? orani\b/);
    if (tr) names = tr.slice(1).filter(Boolean);
  }
  if (!names || names.length !== parts.length) return null;
  const rest = s.replace(rm[0], ' ');
  const left = nums(rest);
  if (left.length !== 1) return null;
  const n = num(left[0][0], L);
  if (!(n > 0)) return null;
  const sum = parts.reduce((a, b) => a + b, 0);
  const idx = (w) => names.findIndex((nm) => same(nm, w));
  // the given number is a part when a part noun follows it within four words, the whole group only when a total cue sits next to it
  const words = (x) => x.trim().split(/\s+/).filter(Boolean);
  const qi = rest.lastIndexOf(L === 'tr' ? 'kac' : 'how');
  const given = qi >= 0 ? rest.slice(0, qi) : rest;
  const at = given.indexOf(left[0][0]);
  const before = words(given.slice(0, at)).slice(-4);
  const after = words(given.slice(at + left[0][0].length)).slice(0, 4);
  const knownIdx = after.map(idx).find((i) => i >= 0);
  const known = knownIdx !== undefined ? knownIdx : -1;
  if (known < 0 && !/\b(?:there (?:are|is|were)|in all|in total|altogether|total|combined|together|has|have|had|contains?|consists?|with|var\w*|toplam\w*|bulunuyor|mevcut)\b/.test(`${before.join(' ')} | ${after.join(' ')}`)) return null;
  if (known < 0 && before.concat(after).some((w) => idx(w) >= 0)) return null;
  const unit = known >= 0 ? n / parts[known] : n / sum;
  const more = /\bhow many more\b|\bkac (?:tane )?fazla\b/.test(clause);
  let ans, line, steps = [];
  const cur = MEASURE.test(clause) ? 'measure' : '';
  if (more) {
    const m2 = clause.match(/\bmore ([a-z]+) than (?:the )?([a-z]+)/);
    if (!m2) return null;
    const [i, j] = [idx(m2[1]), idx(m2[2])];
    if (i < 0 || j < 0 || i === j) return null;
    ans = unit * (parts[i] - parts[j]);
    if (ans < 0) return null;
    if (!countOk(ans, s, cur)) return null;
    ans = clean(ans);
    line = T(L, `There are ${fmt(ans, L)} more ${m2[1]} than ${m2[2]}.`, `${fmt(ans, L)} fark vardır.`);
    steps = [T(L, `${parts.join(' + ')} = ${sum} parts`, `${parts.join(' + ')} = ${sum} parça`),
      known >= 0 ? `${fmt(n, L)} ÷ ${parts[known]} = ${fmt(unit, L)}` : `${fmt(n, L)} ÷ ${sum} = ${fmt(unit, L)}`,
      `${fmt(unit, L)} × (${parts[i]} − ${parts[j]}) = ${fmt(ans, L)}`, line];
    return out('ratio', fmt(ans, L), line, steps, 0.92);
  }
  const asked = words(clause.replace(/[?!.,]/g, ' ').replace(/^.*?\b(?:how many|kac)\b/, '')).slice(0, 3).map(idx).filter((j) => j >= 0);
  if (asked.length !== 1 || asked[0] === known) return null;
  const i = asked[0];
  ans = unit * parts[i];
  if (!countOk(ans, s, cur) || !countOk(unit, s, cur)) return null;
  ans = clean(ans);
  const noun = original(ctx, names[i]).toLowerCase();
  const phrase = clause.match(/\bhow (?:many|much) ((?:[a-z]+ )?of [a-z]+)/)?.[1];
  line = phrase && cur ? T(L, `That is ${fmt(ans, L)} ${phrase}.`, `${fmt(ans, L)} ${noun} vardır.`) : T(L, `There are ${fmt(ans, L)} ${noun}.`, `${fmt(ans, L)} ${noun} vardır.`);
  steps = [T(L, `${parts.join(' + ')} = ${sum} parts`, `${parts.join(' + ')} = ${sum} parça`),
    known >= 0 ? `${fmt(n, L)} ÷ ${parts[known]} = ${fmt(unit, L)} ${T(L, 'per part', 'parça başına')}` : `${fmt(n, L)} ÷ ${sum} = ${fmt(unit, L)} ${T(L, 'per part', 'parça başına')}`,
    `${fmt(unit, L)} × ${parts[i]} = ${fmt(ans, L)}`, line];
  return out('ratio', fmt(ans, L), line, steps, 0.92);
}

// ---------------------------------------------------------------- 3. unit rate and proportion

const CATEGORY = [
  ['time', /^(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|saniye\w*|dakika\w*|dk|saat\w*|sa|gun\w*|hafta\w*)$/],
  ['distance', /^(?:km|kilometers?|kilometres?|kilometre\w*|miles?|mi|meters?|metres?|metre\w*|m|feet|foot|ft|yards?|yd)$/],
  ['volume', /^(?:liters?|litres?|litre\w*|l|ml|gallons?|gal)$/],
  ['money', /^(?:\$|€|£|dollars?|euros?|pounds?|usd|eur|tl|lira\w*|dolar\w*|₺)$/],
];
const catOf = (u) => CATEGORY.find(([, re]) => re.test(u))?.[0] ?? null;
const ASK_WORDS = {
  time: /\bhow long\b|\bhow (?:many|much) (?:time|hours?|minutes?|seconds?|days?|weeks?)\b|\bkac (?:saat|dakika|saniye|gun|hafta)\w*|\bne kadar (?:zaman|surer|surede)\b|\bne kadar sure\b/,
  distance: /\bhow far\b|\bhow (?:many|much) (?:km|kilomet\w+|miles?|meters?|metres?)\b|\bkac (?:km|kilometre|mil|metre)\w*/,
  volume: /\bhow (?:much|many) (?:fuel|gas|gasoline|petrol|diesel|water|milk|juice|oil|paint|liters?|litres?|gallons?)\b|\bkac (?:litre|galon)\w*|\bne kadar (?:yakit|benzin|su|sut|mazot)\b|\bkac litre\b/,
  money: /\bhow much (?:money|does|do|will|would|is|are)?\b.*\b(?:cost|pay|earn|make|get paid|price)\b|\bhow much money\b|\bhow many (?:dollars|euros|pounds)\b|\bkac (?:tl|lira|dolar|euro)\w*|\bne kadar (?:kazan|oder|tutar|para)\w*|\bhow much (?:do|does|will|would) .*\b(?:earn|make|pay|cost)\b/,
};
const TIME_SEC = (u) => (/^(?:seconds?|secs?|saniye\w*)$/.test(u) ? 1 : /^(?:minutes?|mins?|dakika\w*|dk)$/.test(u) ? 60 : /^(?:hours?|hrs?|saat\w*|sa)$/.test(u) ? 3600 : /^(?:days?|gun\w*)$/.test(u) ? 86400 : /^(?:weeks?|hafta\w*)$/.test(u) ? 604800 : 0);
const ALIAS = { kilometers: 'km', kilometer: 'km', kilometres: 'km', kilometre: 'km', liters: 'l', liter: 'l', litres: 'l', litre: 'l', meters: 'm', meter: 'm', metres: 'm', metre: 'm', miles: 'mi', mile: 'mi', gallons: 'gal', gallon: 'gal' };
const canon = (u) => ALIAS[u] ?? u;
const UNIT = String.raw`(\$|€|£|[a-z]+)`;

// A unit word singular or plural to match its value (Turkish units never change).
function unitName(u, v, L) {
  if (L === 'tr' || /^[$€£]$/.test(u) || /^(?:[a-z]{1,2}|km|cm|mm|kg|min|sec|hr|hrs|mph|tl)$/.test(u)) return u;
  const base = /(?:xes|ches|shes|sses)$/.test(u) ? u.slice(0, -2) : /s$/.test(u) && !/ss$/.test(u) ? u.slice(0, -1) : u;
  return v === 1 ? base : /(?:x|ch|sh|ss)$/.test(base) ? `${base}es` : `${base}s`;
}

function rateStatement(s, L) {
  const found = [];
  const add = (m, A, ux, B, uy) => found.push({ m, A: num(A, L), ux, B: B ? num(B, L) : 1, uy });
  const money = String.raw`(?:([$€£])\s*(${D})|(${D})\s*(?:([$€£])|(dollars?|euros?|pounds?|tl|lira|usd)\b))`;
  void money;
  for (const m of s.matchAll(new RegExp(String.raw`([$€£])\s*(${D})\s+(?:an|a|per|each|every|/)\s+(?:(${D})\s+)?([a-z]+)`, 'g'))) add(m, m[2], m[1], m[3], m[4]);
  for (const m of s.matchAll(new RegExp(String.raw`(${D})\s*${UNIT}(?: of [a-z]+)?\s*(?:per|for every|for each|/)\s*(?:(${D})\s*)?([a-z]+)`, 'g'))) {
    if (/^(?:cent|percent)$/.test(m[2])) continue;
    add(m, m[1], m[2], m[3], m[4]);
  }
  for (const m of s.matchAll(new RegExp(String.raw`(${D})\s*${UNIT}(?: of [a-z]+)?\s+(?:an|a|each)\s+(hours?|days?|weeks?|minutes?|seconds?)\b`, 'g'))) add(m, m[1], m[2], null, m[4] ?? m[3]);
  for (const m of s.matchAll(new RegExp(String.raw`(${D})\s*([a-z]+)\s+in\s+(${D})\s*(hours?|minutes?|seconds?|days?|weeks?)\b`, 'g'))) {
    if (!catOf(m[2]) || catOf(m[2]) === 'time') continue;
    add(m, m[1], m[2], m[3], m[4]);
  }
  for (const m of s.matchAll(new RegExp(String.raw`(${D})\s*([a-z]+)\s+for\s+(${D})\s*([a-z]+)`, 'g'))) {
    if (/^(?:hours?|days?|weeks?|months?|years?|minutes?|dollars?|euros?|pounds?|usd|tl|lira)$/.test(m[2])) continue;
    add(m, m[1], m[2], m[3], m[4]);
  }
  // Turkish: "saatte 15 TL", "100 km 6 litre", "3 yumurta ile 12 kurabiye"
  if (L === 'tr') {
    for (const m of s.matchAll(new RegExp(String.raw`\b(saat|gun|dakika|saniye|hafta)(?:te|ta|de|da)\s+(${D})\s*([a-z]+)`, 'g'))) add(m, m[2], m[3], null, m[1]);
    for (const m of s.matchAll(new RegExp(String.raw`(${D})\s*(km|kilometre|mil|saat|dakika|gun)\s+(${D})\s*(litre|l|tl|lira|kg|gram)\b`, 'g'))) add(m, m[3], m[4], m[1], m[2]);
    for (const m of s.matchAll(new RegExp(String.raw`(${D})\s*([a-z]+)\s+ile\s+(${D})\s*([a-z]+)`, 'g'))) add(m, m[1], m[2], m[3], m[4]);
  }
  return found;
}

function unitRate(ctx, s, L) {
  if (/%|\bpercent\b|\byuzde\b|\bcosts?\b.*\bhow many\b/.test(s)) return null;
  const rates = rateStatement(s, L).filter((r) => r.A > 0 && r.B > 0 && r.ux && r.uy);
  if (rates.length !== 1) return null;
  const r = rates[0];
  if (same(r.ux, r.uy)) return null;
  const rest = s.replace(r.m[0], ' ');
  const left = [...rest.matchAll(new RegExp(String.raw`(?:([$€£])\s*)?(${D})\s*([a-z]+)?`, 'g'))];
  const given = left.filter((m) => m[0].trim());
  if (given.length !== 1) return null;
  const g = given[0];
  const C0 = num(g[2], L);
  const gu = g[1] ?? g[3];
  if (!(C0 > 0) || !gu) return null;
  const clause = askClause(s, L);
  if (!clause) return null;
  const unitMatch = (a, b) => same(a, b) || canon(a) === canon(b) || (catOf(a) === 'money' && catOf(b) === 'money') || (catOf(a) === 'time' && catOf(b) === 'time' && TIME_SEC(a) > 0 && TIME_SEC(b) > 0);
  const onX = unitMatch(gu, r.ux), onY = unitMatch(gu, r.uy);
  if (onX === onY) return null;
  // a given time in another unit than the rate's ("per minute" with hours) is converted first
  const C = onY && catOf(gu) === 'time' && TIME_SEC(gu) !== TIME_SEC(r.uy) ? C0 * (TIME_SEC(gu) / TIME_SEC(r.uy)) : onX && catOf(gu) === 'time' && TIME_SEC(gu) !== TIME_SEC(r.ux) ? C0 * (TIME_SEC(gu) / TIME_SEC(r.ux)) : C0;
  // the question must ask for the other quantity
  const target = onY ? r.ux : r.uy;
  const tCat = catOf(target);
  const noun = L === 'tr' ? clause.match(/\bkac (?:tane )?([a-z]+)/)?.[1] : clause.match(/\bhow (?:many|much) ([a-z]+)/)?.[1];
  const asked = (tCat && ASK_WORDS[tCat]?.test(clause)) || (noun && same(noun, target));
  const otherCat = catOf(onY ? r.uy : r.ux);
  if (!asked || (otherCat && ASK_WORDS[otherCat]?.test(clause) && otherCat !== tCat)) return null;
  const perTarget = onY ? r.A / r.B : r.B / r.A;
  const ans = clean(perTarget * C);
  if (!Number.isFinite(ans) || ans < 0) return null;
  const show = (v, u) => (catOf(u) === 'money' ? cash(v, L, /^[$€£]$/.test(u) ? u : currencyOf(ctx.t)) : `${fmt(v, L, 4)} ${unitName(u, v, L)}`);
  const [givenUnit, perUnit] = onY ? [r.uy, r.uy] : [r.ux, r.ux];
  const rateTxt = `${show(r.A, r.ux)} ${T(L, 'per', 'için')}`.replace(/ için$/, '');
  const ansTxt = show(ans, target);
  const line = tCat === 'time' ? T(L, `It takes ${ansTxt}.`, `${ansTxt} sürer.`)
    : tCat === 'money' ? T(L, `That comes to ${ansTxt}.`, `${ansTxt} eder.`)
      : T(L, `That is ${ansTxt}.`, `Sonuç ${ansTxt}.`);
  const bTxt = r.B === 1 && L !== 'tr' ? unitName(r.uy, 1, L) : `${fmt(r.B, L)} ${unitName(r.uy, r.B, L)}`;
  const perRate = onY && r.B === 1;
  const converted = C !== C0 ? [`${fmt(C0, L)} ${unitName(gu, C0, L)} = ${fmt(C, L)} ${unitName(onY ? r.uy : r.ux, C, L)}`] : [];
  return out('rate', tCat === 'money' ? ansTxt : fmt(ans, L), line, [
    ...converted,
    perRate ? T(L, `${show(r.A, r.ux)} per ${bTxt}`, `${bTxt} için ${show(r.A, r.ux)}`)
      : T(L, `${show(r.A, r.ux)} per ${bTxt}, so ${show(perTarget, target)} per ${unitName(perUnit, 1, L)}`, `${bTxt} için ${show(r.A, r.ux)}; yani ${unitName(perUnit, 1, L)} başına ${show(perTarget, target)}`),
    `${perRate ? fmt(r.A, L) : fmt(perTarget, L)} × ${show(C, givenUnit)} = ${ansTxt}`, line], 0.9);
}

// ---------------------------------------------------------------- 4. pipes and workers together

const gcdInt = (a, b) => { while (b) [a, b] = [b, a % b]; return a; };
const TIME_UNITS = String.raw`(hours?|hrs?|minutes?|mins?|seconds?|days?|saat\w*|dakika\w*|dk|gun\w*|saniye\w*)`;
function pipes(ctx, s, L) {
  const clause = askClause(s, L);
  if (!clause || !/\btogether\b|\bboth\b|\bat the same time\b|\bsimultaneous\w*|\bbirlikte\b|\bberaber\b|\bikisi\b|\bayni anda\b|\bhep birlikte\b/.test(s)) return null;
  if (!/\bhow long\b|\bhow many (?:hours|minutes|days|seconds)\b|\bkac (?:saat|dakika|gun|saniye)\w*|\bne kadar sure\w*|\bhow much time\b/.test(s)) return null;
  const times = [...s.matchAll(new RegExp(String.raw`(${D})\s*${TIME_UNITS}`, 'g'))].map((m) => ({ i: m.index, v: num(m[1], L), u: m[2] }));
  if (times.length < 2 || times.length > 3 || times.some((t) => !(t.v > 0))) return null;
  const secs = times.map((t) => TIME_SEC(t.u));
  if (secs.some((x) => !x)) return null;
  const verbs = [...s.matchAll(/\b(fills?|filling|empties|empty|leaks?|dol\w*|bosal\w*|akit\w*)\b/g)].map((m) => ({ i: m.index, sign: /^(?:empt|leak|bosal|akit)/.test(m[1]) ? -1 : 1 }));
  // each time belongs to the nearest verb before it (after it in Turkish)
  const owner = times.map((t) => (L === 'tr' ? verbs.find((v) => v.i > t.i) : verbs.filter((v) => v.i < t.i).at(-1)));
  if (owner.some((v) => !v)) return null;
  const signs = owner.map((v) => v.sign);
  const shared = new Set(owner).size < times.length;
  if (shared && !/\b(?:2|3) (?:pipes|taps|faucets|pumps|hoses|machines|musluk\w*|boru\w*|pompa\w*|makine\w*|workers|painters|printers|men|people)\b/.test(s)) return null;
  if (shared && signs.includes(-1)) return null;
  if (nums(s).length - times.length !== (shared ? 1 : 0)) return null;
  const hasFill = signs.includes(1);
  if (!hasFill) return null;
  const rates = times.map((t, i) => signs[i] / (t.v * secs[i]));
  const net = rates.reduce((a, b) => a + b, 0);
  if (!(net > EPS * 1e-6)) return null;
  const totalSec = 1 / net;
  const uSec = secs[0];
  const unitName = (v) => (uSec === 3600 ? T(L, v === 1 ? 'hour' : 'hours', 'saat') : uSec === 60 ? T(L, v === 1 ? 'minute' : 'minutes', 'dakika') : uSec === 86400 ? T(L, v === 1 ? 'day' : 'days', 'gün') : T(L, v === 1 ? 'second' : 'seconds', 'saniye'));
  const ans = clean(totalSec / uSec);
  const parts = times.map((t, i) => `1/${fmt((t.v * secs[i]) / uSec, L)}`);
  const fracs = parts.map((p, i) => (i ? `${signs[i] > 0 ? '+' : '−'} ${p}` : p)).join(' ');
  const whole = times.every((t, i) => nearInt(t.v * secs[i] / uSec));
  let sumTxt = fmt(net * uSec, L, 4);
  if (whole) {
    const dens = times.map((t, i) => Math.round((t.v * secs[i]) / uSec));
    const lcm = dens.reduce((a, b) => (a * b) / gcdInt(a, b), 1);
    const top = dens.reduce((a, d, i) => a + signs[i] * (lcm / d), 0);
    const g = gcdInt(Math.abs(top), lcm) || 1;
    sumTxt = lcm / g === 1 ? String(top / g) : `${top / g}/${lcm / g}`;
  }
  let extra = '';
  if (uSec === 3600 && !nearInt(ans)) {
    const mins = ans * 60;
    if (nearInt(mins)) extra = T(L, ` (${Math.floor(mins / 60)} hours ${Math.round(mins % 60)} minutes)`, ` (${Math.floor(mins / 60)} saat ${Math.round(mins % 60)} dakika)`);
  }
  const line = T(L, `Together they take ${fmt(ans, L)} ${unitName(ans)}${extra}.`, `Birlikte ${fmt(ans, L)} ${unitName(ans)} sürer${extra}.`);
  return out('rate', fmt(ans, L), line, [
    T(L, `In one ${unitName(1)} they do ${fracs} = ${sumTxt} of the job`, `1 ${unitName(1)} içinde yapılan iş: ${fracs} = ${sumTxt}`),
    `1 ÷ ${sumTxt} = ${fmt(ans, L)} ${unitName(ans)}`, line], 0.9);
}

// ---------------------------------------------------------------- 5. running totals over two periods

const WEEKDAY = String.raw`(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|pazartesi|sali|carsamba|persembe|cuma|cumartesi|pazar)`;
function twoPeriods(ctx, s, L) {
  const clause = askClause(s, L);
  if (!clause) return null;
  const rest = withoutAsk(s, clause);
  const REL_EN = String.raw`(?:(${D}) times as many|(twice|double) as many|(half) as many|(${D}) ?% (more|fewer|less)|(${D}) (more|fewer|less))`;
  const REL_TR = String.raw`(?:(${D}) kati|(?:yuzde\s*|%)(${D})\s+(fazla|az)|(${D})\s+(fazla|az))`;
  let m, q1, kind, v, noun, p2;
  if (L !== 'tr') {
    m = rest.match(new RegExp(String.raw`\b(${D})\s+([a-z]+)\s+(?:on|in|during)\s+(?:the\s+)?(?:${WEEKDAY}|first day|first week)\s+(?:and|then|,)\s+${REL_EN}(?:\s+[a-z]+)?\s+(?:on|in|during)?\s*(?:the\s+)?(${WEEKDAY}|next day|following day|second day|next week|following week|second week)`));
    if (!m) return null;
    [q1, noun] = [num(m[1], L), m[2]];
    if (m[3]) { kind = 'times'; v = num(m[3], L); } else if (m[4]) { kind = 'times'; v = 2; } else if (m[5]) { kind = 'times'; v = 0.5; }
    else if (m[6]) { kind = m[7] === 'more' ? 'pct+' : 'pct-'; v = num(m[6], L); } else { kind = m[9] === 'more' ? 'add' : 'sub'; v = num(m[8], L); }
    p2 = m[10];
  } else {
    m = rest.match(new RegExp(String.raw`(?:${WEEKDAY}\s+)?(${D})\s+([a-z]+)\s+[a-z]+,?\s+(?:(${WEEKDAY}|ertesi|ikinci|sonraki)(?:\s+gunu?)?\s+)?${REL_TR}`));
    if (!m) return null;
    [q1, noun, p2] = [num(m[1], L), m[2], m[3] ?? 'ertesi'];
    if (m[4]) { kind = 'times'; v = num(m[4], L); } else if (m[5]) { kind = m[6] === 'fazla' ? 'pct+' : 'pct-'; v = num(m[5], L); } else { kind = m[8] === 'fazla' ? 'add' : 'sub'; v = num(m[7], L); }
  }
  if (!(q1 >= 0) || !(v >= 0)) return null;
  if (nums(rest).length !== (/\b(?:twice|double|half)\b/.test(m[0]) ? 1 : 2)) return null;
  const sec = kind === 'times' ? q1 * v : kind === 'pct+' ? q1 * (1 + v / 100) : kind === 'pct-' ? q1 * (1 - v / 100) : kind === 'add' ? q1 + v : q1 - v;
  const cur = currencyOf(ctx.t);
  if (!(sec >= -EPS) || !countOk(sec, s, cur)) return null;
  const secV = clean(sec);
  const total = clean(q1 + secV);
  const word = (x) => `${fmt(x, L)}`;
  const wantTotal = /\btotal\b|\bin all\b|\baltogether\b|\bcombined\b|\bboth (?:days|weeks)\b|\btoplam\w*|\bhepsi\b|\bbirlikte\b|\biki gun\w*/.test(clause);
  const wantSecond = new RegExp(String.raw`\b${p2}\b|\bnext day\b|\bfollowing day\b|\bsecond day\b|\bnext week\b|\bfollowing week\b|\bsecond week\b|\bertesi\b|\bikinci\b|\bsonraki\b`).test(clause);
  if (wantTotal === wantSecond) return null;
  const nounO = original(ctx, noun);
  const steps = [];
  const pTxt = v2(kind, v, q1, L, word);
  steps.push(pTxt);
  if (wantTotal) {
    steps.push(`${word(q1)} + ${word(secV)} = ${word(total)}`);
    const line = T(L, `The total is ${word(total)} ${nounO}.`, `Toplam ${word(total)} ${nounO}.`);
    steps.push(line);
    return out('totals', word(total), line, steps, 0.92);
  }
  const line = T(L, `That is ${word(secV)} ${nounO}.`, `Bu ${word(secV)} ${nounO} eder.`);
  steps.push(line);
  return out('totals', word(secV), line, steps, 0.92);
}
function v2(kind, v, q1, L, word) {
  if (kind === 'times') return `${word(v)} × ${word(q1)} = ${word(v * q1)}`;
  if (kind === 'pct+') return `${word(q1)} + ${word(v)}% × ${word(q1)} = ${word(q1)} + ${word(q1 * v / 100)} = ${word(q1 * (1 + v / 100))}`;
  if (kind === 'pct-') return `${word(q1)} − ${word(v)}% × ${word(q1)} = ${word(q1)} − ${word(q1 * v / 100)} = ${word(q1 * (1 - v / 100))}`;
  return `${word(q1)} ${kind === 'add' ? '+' : '−'} ${word(v)} = ${word(kind === 'add' ? q1 + v : q1 - v)}`;
}

// ---------------------------------------------------------------- 6. geometry by name

const LEN_UNITS = { m: 'm', meter: 'm', meters: 'm', metre: 'm', metres: 'm', cm: 'cm', centimeter: 'cm', centimeters: 'cm', centimetre: 'cm', centimetres: 'cm', santimetre: 'cm', mm: 'mm', millimeter: 'mm', millimeters: 'mm', km: 'km', kilometer: 'km', kilometers: 'km', kilometre: 'km', in: 'in', inch: 'in', inches: 'in', ft: 'ft', foot: 'ft', feet: 'ft', yd: 'yd', yard: 'yd', yards: 'yd', mile: 'mi', miles: 'mi', mi: 'mi', unit: 'units', units: 'units', birim: 'birim' };
const LEN = Object.keys(LEN_UNITS).sort((a, b) => b.length - a.length).join('|');
const ROLES = {
  rectangle: { length: 'length|long side|longer side|uzun kenar\\w*|boyu?', width: 'width|breadth|short side|shorter side|kisa kenar\\w*|genislik\\w*|eni?|enine', perimeter: 'perimeter|cevre\\w*', area: 'area|alan\\w*' },
  square: { side: 'sides?|edges?|kenar\\w*', perimeter: 'perimeter|cevre\\w*', area: 'area|alan\\w*' },
  triangle: { base: 'base|taban\\w*', height: 'height|altitude|yukseklik\\w*', area: 'area|alan\\w*' },
  circle: { radius: 'radius|yaricap\\w*', diameter: 'diameter|cap\\w*', circumference: 'circumference|perimeter|cevre\\w*', area: 'area|alan\\w*' },
  cube: { side: 'sides?|edges?|kenar\\w*', volume: 'volume|hacim\\w*', surface: 'surface(?: area)?|yuzey\\w*', },
  box: { length: 'length|boyu?', width: 'width|breadth|genislik\\w*|eni?', height: 'height|depth|yukseklik\\w*', volume: 'volume|hacim\\w*', surface: 'surface(?: area)?|yuzey\\w*' },
};
const SHAPES = [
  ['box', /\b(?:box|cuboid|rectangular (?:prism|box|solid)|kutu|dikdortgenler prizmasi|dikdortgen prizma\w*)\b/],
  ['cube', /\b(?:cube|kup)\b/],
  ['rectangle', /\b(?:rectangle|rectangular|dikdortgen\w*)\b/],
  ['square', /\b(?:square|kare\w*)\b/],
  ['triangle', /\b(?:triangle|ucgen\w*)\b/],
  ['circle', /\b(?:circle|circular|daire\w*|cember\w*)\b/],
];
const ADJECTIVE_ROLES = { length: /^(?:long|uzun)$/, width: /^(?:wide|genis)$/, height: /^(?:tall|high|deep|yuksek)$/ };

function bindRoles(s, shape, L) {
  const found = {}; const used = []; const units = new Set();
  const take = (role, m, vi, ui) => {
    if (found[role] !== undefined) found[role] = NaN;
    else found[role] = num(m[vi], L);
    used.push(m.index);
    if (ui && m[ui]) units.add(LEN_UNITS[m[ui]] ?? m[ui]);
  };
  const roles = ROLES[shape];
  for (const [role, words] of Object.entries(roles)) {
    for (const m of s.matchAll(new RegExp(String.raw`\b(?:${words})(?:\s+(?:of|is|are|=|:|equals|about|measures|measuring|olan|a|an|the|its|square|rectangle|triangle|circle|cube|box|kare|dikdortgen|ucgen|daire|kup|kutu))*\s*(${D})\s*(?:(${LEN})\b)?`, 'g'))) take(role, m, 1, 2);
  }
  for (const [role, re] of Object.entries(ADJECTIVE_ROLES)) {
    if (!roles[role]) continue;
    for (const m of s.matchAll(new RegExp(String.raw`(${D})\s*(?:(${LEN})\s+)?(long|wide|tall|high|deep)\b`, 'g'))) if (re.test(m[3]) || (role === 'length' && m[3] === 'long') || (role === 'width' && m[3] === 'wide') || (role === 'height' && /^(?:tall|high|deep)$/.test(m[3]))) {
      if ((role === 'length' && m[3] === 'long') || (role === 'width' && m[3] === 'wide') || (role === 'height' && /^(?:tall|high|deep)$/.test(m[3]))) take(role, m, 1, 2);
    }
  }
  // "9 cm by 4 cm (by 2 cm)"
  const by = s.match(new RegExp(String.raw`(${D})\s*(${LEN})?\s*(?:by|x|\*)\s*(${D})\s*(${LEN})?(?:\s*(?:by|x|\*)\s*(${D})\s*(${LEN})?)?`));
  if (by) {
    const vals = [by[1], by[3], by[5]].filter(Boolean).map((x) => num(x, L));
    [by[2], by[4], by[6]].filter(Boolean).forEach((u) => units.add(LEN_UNITS[u] ?? u));
    if (shape === 'rectangle' && vals.length === 2 && found.length === undefined && found.width === undefined) { found.length = vals[0]; found.width = vals[1]; used.push(0, 1); }
    else if (shape === 'box' && vals.length === 3 && found.length === undefined && found.width === undefined && found.height === undefined) { [found.length, found.width, found.height] = vals; used.push(0, 1, 2); }
  }
  return { found, units, count: Object.values(found).filter((x) => x !== undefined).length };
}

function geometry(ctx, s0, L) {
  let s = s0.replace(/\bsquare (?:centi|milli|kilo)?(?:meters?|metres?)\b|\bsquare (?:cm|m|km|feet|foot|inch(?:es)?|units?|miles?)\b|\bsq\.? ?(?:cm|m|ft|in)\b|[²³]|\^\s*[23]\b/g, ' ');
  s = s.replace(/\bcm2\b/g, 'cm').replace(/\bm2\b/g, 'm');
  const shapes = SHAPES.filter(([, re]) => re.test(s)).map(([n]) => n);
  if (shapes.length !== 1) return null;
  const shape = shapes[0];
  const clause = askClause(s, L, '|find|calculate|compute|determine|hesapla|bul');
  if (!clause) return null;
  const { found, units, count } = bindRoles(s, shape, L);
  if (Object.values(found).some((x) => Number.isNaN(x) || (x !== undefined && !(x > 0)))) return null;
  if (units.size > 1 || nums(s).length !== count) return null;
  const roles = ROLES[shape];
  const asked = Object.keys(roles).filter((r) => found[r] === undefined && new RegExp(String.raw`\b(?:${roles[r]})\b`).test(clause));
  const askedRoles = asked;
  if (askedRoles.length !== 1) return null;
  const want = askedRoles[0];
  const u = [...units][0] ?? '';
  const f = (x) => fmt(x, L, 2);
  const u1 = u, u2 = u ? `${u}²` : '', u3 = u ? `${u}³` : '';
  const sp = (x, uu) => `${f(x)}${uu ? ` ${uu}` : ''}`;
  const g = found;
  const R = (v, tx, steps, uu) => {
    const line = T(L, `The ${tx} is ${sp(v, uu)}.`, `${tx[0].toLocaleUpperCase('tr') + tx.slice(1)} ${sp(v, uu)} olur.`);
    return out('geometry', f(v), line, [...steps, line], 0.92);
  };
  const name = (en, tr) => T(L, en, tr);
  if (shape === 'rectangle') {
    const { length: l, width: w, perimeter: p, area: a } = g;
    if (want === 'area' && l && w) return R(l * w, name('area', 'alan'), [`${f(l)} × ${f(w)} = ${f(l * w)}`], u2);
    if (want === 'perimeter' && l && w) return R(2 * (l + w), name('perimeter', 'çevre'), [`2 × (${f(l)} + ${f(w)}) = ${f(2 * (l + w))}`], u1);
    if (want === 'width' && p && l && p / 2 > l) return R(p / 2 - l, name('width', 'genişlik'), [`${f(p)} ÷ 2 = ${f(p / 2)}`, `${f(p / 2)} − ${f(l)} = ${f(p / 2 - l)}`], u1);
    if (want === 'length' && p && w && p / 2 > w) return R(p / 2 - w, name('length', 'uzunluk'), [`${f(p)} ÷ 2 = ${f(p / 2)}`, `${f(p / 2)} − ${f(w)} = ${f(p / 2 - w)}`], u1);
    if (want === 'width' && a && l) return R(a / l, name('width', 'genişlik'), [`${f(a)} ÷ ${f(l)} = ${f(a / l)}`], u1);
    if (want === 'perimeter' && a && (l || w)) { const [p1, p2] = l ? [l, a / l] : [a / w, w]; return R(2 * (p1 + p2), name('perimeter', 'çevre'), [`${f(a)} ÷ ${f(l || w)} = ${f(a / (l || w))}`, `2 × (${f(p1)} + ${f(p2)}) = ${f(2 * (p1 + p2))}`], u1); }
    if (want === 'length' && a && w) return R(a / w, name('length', 'uzunluk'), [`${f(a)} ÷ ${f(w)} = ${f(a / w)}`], u1);
    return null;
  }
  if (shape === 'square') {
    const { side: a, perimeter: p, area: ar } = g;
    if (want === 'area' && a) return R(a * a, name('area', 'alan'), [`${f(a)} × ${f(a)} = ${f(a * a)}`], u2);
    if (want === 'perimeter' && a) return R(4 * a, name('perimeter', 'çevre'), [`4 × ${f(a)} = ${f(4 * a)}`], u1);
    if (want === 'side' && p) return R(p / 4, name('side', 'kenar'), [`${f(p)} ÷ 4 = ${f(p / 4)}`], u1);
    if (want === 'side' && ar) return R(Math.sqrt(ar), name('side', 'kenar'), [`√${f(ar)} ${nearInt(Math.sqrt(ar)) ? '=' : '≈'} ${f(Math.sqrt(ar))}`], u1);
    if (want === 'area' && p) return R((p / 4) ** 2, name('area', 'alan'), [`${f(p)} ÷ 4 = ${f(p / 4)}`, `${f(p / 4)} × ${f(p / 4)} = ${f((p / 4) ** 2)}`], u2);
    if (want === 'perimeter' && ar) return R(4 * Math.sqrt(ar), name('perimeter', 'çevre'), [`√${f(ar)} ${nearInt(Math.sqrt(ar)) ? '=' : '≈'} ${f(Math.sqrt(ar))}`, `4 × ${f(Math.sqrt(ar))} ${nearInt(Math.sqrt(ar)) ? '=' : '≈'} ${f(4 * Math.sqrt(ar))}`], u1);
    return null;
  }
  if (shape === 'triangle') {
    const { base: b, height: h, area: a } = g;
    if (want === 'area' && b && h) return R((b * h) / 2, name('area', 'alan'), [`${f(b)} × ${f(h)} ÷ 2 = ${f((b * h) / 2)}`], u2);
    if (want === 'base' && a && h) return R((2 * a) / h, name('base', 'taban'), [`2 × ${f(a)} ÷ ${f(h)} = ${f((2 * a) / h)}`], u1);
    if (want === 'height' && a && b) return R((2 * a) / b, name('height', 'yükseklik'), [`2 × ${f(a)} ÷ ${f(b)} = ${f((2 * a) / b)}`], u1);
    return null;
  }
  if (shape === 'circle') {
    let r;
    if (g.radius) r = g.radius;
    else if (g.diameter) r = g.diameter / 2;
    else if (g.circumference) r = g.circumference / (2 * Math.PI);
    else if (g.area) r = Math.sqrt(g.area / Math.PI);
    else return null;
    if (Object.values(g).filter((x) => x !== undefined).length !== 1) return null;
    const rt = g.radius ? f(r) : fmt(r, L, 4);
    const symbolic = g.radius || g.diameter;
    const rr = fmt(r, L, 4);
    const give = [];
    if (g.diameter) give.push(`${f(g.diameter)} ÷ 2 = ${f(r)}`);
    if (g.circumference) give.push(`${f(g.circumference)} ÷ (2π) ≈ ${rt}`);
    if (g.area) give.push(`√(${f(g.area)} ÷ π) ≈ ${rt}`);
    if (want === 'area') return R(Math.PI * r * r, name('area', 'alan'), [...give, symbolic ? `π × ${rr}² = ${fmt(r * r, L, 4)}π ≈ ${f(Math.PI * r * r)}` : `π × ${rt}² ≈ ${f(Math.PI * r * r)}`], u2);
    if (want === 'circumference') return R(2 * Math.PI * r, name('circumference', 'çevre'), [...give, symbolic ? `2 × π × ${rr} = ${fmt(2 * r, L, 4)}π ≈ ${f(2 * Math.PI * r)}` : `2 × π × ${rt} ≈ ${f(2 * Math.PI * r)}`], u1);
    if (want === 'radius' && !g.radius) return R(r, name('radius', 'yarıçap'), give, u1);
    if (want === 'diameter' && !g.diameter) return R(2 * r, name('diameter', 'çap'), [...give, `2 × ${rt} ≈ ${f(2 * r)}`], u1);
    return null;
  }
  if (shape === 'cube') {
    const a = g.side;
    if (!a) return null;
    if (want === 'volume') return R(a ** 3, name('volume', 'hacim'), [`${f(a)}³ = ${f(a ** 3)}`], u3);
    if (want === 'surface') return R(6 * a * a, name('surface area', 'yüzey alanı'), [`6 × ${f(a)}² = ${f(6 * a * a)}`], u2);
    return null;
  }
  if (shape === 'box') {
    const { length: l, width: w, height: h, volume: v } = g;
    if (l && w && h) {
      if (want === 'volume') return R(l * w * h, name('volume', 'hacim'), [`${f(l)} × ${f(w)} × ${f(h)} = ${f(l * w * h)}`], u3);
      if (want === 'surface') { const sa = 2 * (l * w + l * h + w * h); return R(sa, name('surface area', 'yüzey alanı'), [`2 × (${f(l)}×${f(w)} + ${f(l)}×${f(h)} + ${f(w)}×${f(h)}) = ${f(sa)}`], u2); }
    }
    if (v && want !== 'volume') {
      const known = [l, w, h].filter(Boolean);
      if (known.length === 2) { const d = v / (known[0] * known[1]); return R(d, name(want, want === 'length' ? 'uzunluk' : want === 'width' ? 'genişlik' : 'yükseklik'), [`${f(v)} ÷ (${f(known[0])} × ${f(known[1])}) = ${f(d)}`], u1); }
    }
    return null;
  }
  return null;
}

// ---------------------------------------------------------------- 7. shopping totals

function shopping(ctx, s, L) {
  const clause = askClause(s, L);
  if (!clause || !/\bhow much\b|\btotal\b|\bcost\b|\bpay\b|\bspend\b|\bkac (?:lira|tl|dolar|euro)\b|\bne kadar\b|\btoplam\b/.test(clause)) return null;
  if (/\bchange\b|\bleft\b|\bremain\w*|\bdiscount\b|\boff\b|\btax\b|\btip\b|\bindirim\w*|\bvergi\b|\bpara ustu\b|\bkalir\b|%/.test(s)) return null;
  if (/\b(?:hours?|minutes?|days?|weeks?|months?|years?|saat\w*|dakika\w*|gun\w*|hafta\w*)\b/.test(s)) return null;
  const price = {};
  let rest = s;
  const cur = String.raw`(?:[$€£]\s*)?`;
  const tail = String.raw`(?:\s*(?:dollars?|euros?|pounds?|usd|eur|tl|lira))?`;
  const entries = [];
  const consume = (re, getItem, getPrice, plain) => {
    for (const m of [...rest.matchAll(re)]) {
      entries.push({ item: getItem(m), p: num(getPrice(m), L), at: m.index, text: m[0], plain });
    }
  };
  consume(new RegExp(String.raw`\b(?:a|an|1|one|bir|each|every)\s+([a-z]+)\s+(?:costs?|is|are|=|:|for|at|sells? for|sold for|priced at)\s*${cur}(${D})${tail}`, 'g'), (m) => m[1], (m) => m[2]);
  consume(new RegExp(String.raw`\b(?:a|an|1|one|bir|each)\s+([a-z]+)\s+(?:[$€£]\s*(${D})|(${D})\s*(?:dollars?|euros?|pounds?|usd|tl|lira)\b)`, 'g'), (m) => m[1], (m) => m[2] ?? m[3]);
  consume(new RegExp(String.raw`\b([a-z]+)\s+(?:costs?|cost|are|sell for)\s*${cur}(${D})${tail}\s+(?:each|apiece|a piece)\b`, 'g'), (m) => m[1], (m) => m[2]);
  if (L === 'tr') consume(new RegExp(String.raw`\b([a-z]+)\s+(?:tanesi\s+)?(${D})\s*(?:tl|lira)\b`, 'g'), (m) => m[1], (m) => m[2]);
  // keep entries that do not overlap an earlier one
  entries.sort((a, b) => a.at - b.at);
  const kept = [];
  for (const e of entries) if (!kept.some((k) => e.at < k.at + k.text.length && k.at < e.at + e.text.length)) kept.push(e);
  if (kept.length < 1 || kept.some((e) => !(e.p >= 0) || NOT_NAME.has(e.item))) return null;
  for (const e of kept) {
    if (price[e.item] !== undefined && price[e.item] !== e.p) return null;
    price[e.item] = e.p;
  }
  for (const e of [...kept].reverse()) rest = rest.slice(0, e.at) + ' '.repeat(e.text.length) + rest.slice(e.at + e.text.length);
  const items = Object.keys(price);
  // every mention of a priced item needs its own quantity: a number or "a / an / one", with at most one adjective between
  const toks = [...rest.matchAll(/[a-z]+|\d+(?:[.,]\d+)?/g)].map((m) => m[0]);
  const isNum = (w) => /^\d/.test(w);
  const itemOf = (w) => items.find((i) => same(i, w) || same(i, w.replace(/s$/, '')));
  const buys = [];
  let numbered = 0;
  for (let k = 0; k < toks.length; k++) {
    if (/^(?:a|an|one|bir)$/.test(toks[k]) && toks[k + 1] && !isNum(toks[k + 1]) && !itemOf(toks[k + 1]) && !/^(?:total|sum|price|cost|bill|store|shop|shops|market|day|time|while|lot|few|bit|little|good|great|big|new|pen|kac|ne)$/.test(toks[k + 1])) return null;
    const item = isNum(toks[k]) ? null : itemOf(toks[k]);
    if (!item) continue;
    const q = [k - 1, k - 2].find((j) => j >= 0 && (isNum(toks[j]) || /^(?:a|an|one|bir)$/.test(toks[j])));
    if (q === undefined || (q === k - 2 && (isNum(toks[k - 1]) || itemOf(toks[k - 1])))) return null;
    buys.push({ q: isNum(toks[q]) ? num(toks[q], L) : 1, item });
    if (isNum(toks[q])) numbered++;
  }
  if (!buys.length || buys.some((b) => !(b.q >= 0)) || nums(rest.replace(/[$€£]/g, '')).length !== numbered) return null;
  const lines = buys.map((b) => ({ ...b, sub: b.q * price[b.item] }));
  const total = lines.reduce((a, b) => a + b.sub, 0);
  const money = currencyOf(ctx.t);
  const show = (x) => (money ? cash(x, L, money) : fmt(Math.round(x * 100) / 100, L, 2));
  const trLira = /\blira\b/.test(s) && !/\btl\b/.test(s);
  const showTr = (x) => (L === 'tr' && trLira ? `${fmt(Math.round(x * 100) / 100, L, 2)} lira` : show(x));
  const steps = lines.map((b) => `${fmt(b.q, L)} × ${showTr(price[b.item])} = ${showTr(b.sub)}`);
  if (lines.length > 1) steps.push(`${lines.map((b) => showTr(b.sub)).join(' + ')} = ${showTr(total)}`);
  const line = T(L, `The total is ${showTr(total)}.`, `Toplam ${showTr(total)} eder.`);
  steps.push(line);
  return out('shopping', showTr(total), line, steps, 0.93);
}

// ---------------------------------------------------------------- 8. percent of a group and its complement

const PAIRS = [['boy', 'girl'], ['man', 'woman'], ['male', 'female'], ['adult', 'child'], ['adult', 'kid'], ['erkek', 'kiz'], ['erkek', 'kadin'], ['yetiskin', 'cocuk'], ['hen', 'rooster']];
const complement = (a, b) => PAIRS.some(([x, y]) => (same(a, x) && same(b, y)) || (same(a, y) && same(b, x)));

function groupPercent(ctx, s, L) {
  if (/\b(?:increase|decrease|discount|more|less|fewer|than|times)\b|\bartis|\bindirim|\bfazla|\bdaha\b/.test(s)) return null;
  const clause = askClause(s, L);
  if (!clause) return null;
  const pm = L === 'tr'
    ? s.match(new RegExp(String.raw`(?:%|yuzde\s*)\s*(${D})\s+([a-z]+)`))
    : s.match(new RegExp(String.raw`(${D})\s*%\s*(?:of\s+(?:them|these|those|the\s+[a-z]+|the\s+${D}\s+[a-z]+)\s+)?(?:are|is|were|was|have|has)\s+([a-z]+)`));
  if (!pm) return null;
  const P = num(pm[1], L), cat = pm[2];
  const others = nums(s.replace(pm[0], ' '));
  if (others.length !== 1 || !(P > 0 && P <= 100) || cat === 'not') return null;
  const total = num(others[0][0], L);
  if (!(total > 0)) return null;
  const rest = s.replace(pm[0], ' ');
  if (!/\b[a-z]+\b/.test(rest.slice(others[0].index, others[0].index + 20))) return null;
  const negated = /\bnot\b|\bdegil\b|\bolmayan/.test(clause);
  const QSTOP = /^(?:are|were|is|was|there|in|the|a|an|of|them|not|all|total|class|group|left|here|that|who|many|how|kac|tane|var|vardir|degil|olmayan)$/;
  const cands = clause.replace(/[?!.,]/g, ' ').split(/\s+/).filter((w) => w && !QSTOP.test(w));
  const part = (total * P) / 100;
  if (!countOk(part, s, '')) return null;
  const direct = cands.some((w) => same(w, cat)) && !negated;
  const rest2 = /\b(?:rest|others?|remaining|remainder|geri kalan\w*|digerleri|kalanlar)\b/.test(clause) || negated || cands.some((w) => complement(w, cat));
  const nounPhrase = () => {
    const word = cands.find((w) => complement(w, cat)) ?? cands.find((w) => !same(w, cat) && !/^(?:students?|people|children|persons?|kids?|ogrenci\w*|kisi\w*)$/.test(w)) ?? cands[0];
    if (L !== 'tr') return original(ctx, word ?? '');
    const phrase = (clause.match(/\bkac (?:tane )?((?:[a-z]+ ){0,2}?)(?:var|vardir|bulunur|bulunuyor|\?)/)?.[1] ?? word ?? '').trim().split(/\s+/).filter(Boolean);
    return phrase.map((w) => original(ctx, w)).join(' ');
  };
  const pct = `${fmt(P, L)}%`;
  const partTxt = fmt(clean(part), L);
  if (direct && !rest2) {
    const line = T(L, `There are ${partTxt} ${original(ctx, cat)}.`, `${partTxt} ${original(ctx, cat)} vardır.`);
    return out('percent', partTxt, line, [`${pct} × ${fmt(total, L)} = ${partTxt}`, line], 0.92);
  }
  if (!rest2 || direct) return null;
  const other = clean(total - part);
  const word = nounPhrase();
  const line = L === 'tr' ? `${fmt(other, L)} ${word || 'kişi'} vardır.` : `There are ${fmt(other, L)} ${word || 'others'}.`;
  return out('percent', fmt(other, L), line, [
    `${pct} × ${fmt(total, L)} = ${partTxt} ${original(ctx, cat)}`,
    `${fmt(total, L)} − ${partTxt} = ${fmt(other, L)}`, line], 0.92);
}
// ---------------------------------------------------------------- 9. time units

const UNIT_SEC = { second: 1, minute: 60, hour: 3600, day: 86400, week: 604800 };
const unitKey = (w) => (/^(?:seconds?|secs?|saniye\w*)$/.test(w) ? 'second' : /^(?:minutes?|mins?|dakika\w*|dk)$/.test(w) ? 'minute' : /^(?:hours?|hrs?|saat\w*)$/.test(w) ? 'hour' : /^(?:days?|gun\w*)$/.test(w) ? 'day' : /^(?:weeks?|hafta\w*)$/.test(w) ? 'week' : null);
const TR_UNIT = { second: 'saniye', minute: 'dakika', hour: 'saat', day: 'gün', week: 'hafta' };

function timeUnits(ctx, s, L) {
  let from, to, n = 1, explicit = true;
  const U = String.raw`(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|saniye\w*|dakika\w*|dk|saat\w*|gun\w*|hafta\w*)`;
  let m;
  if (L !== 'tr') {
    m = s.match(new RegExp(String.raw`\bhow many ${U} (?:are |is )?(?:there )?in (?:(a|an|one|1)|(${D}))\s*${U}\b`));
    if (m) { to = unitKey(m[1]); from = unitKey(m[4]); n = m[3] ? num(m[3], L) : 1; explicit = Boolean(m[3]); }
    else {
      m = s.match(new RegExp(String.raw`\b(?:convert|change|express)\s+(${D})\s*${U}\s+(?:to|into|in)\s+${U}\b`));
      if (m) { n = num(m[1], L); from = unitKey(m[2]); to = unitKey(m[3]); }
    }
  } else {
    m = s.match(new RegExp(String.raw`\b(?:(${D})|bir)\s*${U}\s+(?:\w+\s+)?kac\s+${U}`));
    if (m) { n = m[1] ? num(m[1], L) : 1; from = unitKey(m[2]); to = unitKey(m[3]); explicit = Boolean(m[1]); }
  }
  if (!m || !from || !to || from === to || !(n > 0)) return null;
  if (nums(s).length !== (explicit ? 1 : 0) || /\b(?:month|year|ay|yil|ayda|yilda)\b/.test(s)) return null;
  const f = UNIT_SEC[from] / UNIT_SEC[to];
  const ans = clean(n * f);
  const nameOf = (u, v) => (L === 'tr' ? TR_UNIT[u] : v === 1 ? u : `${u}s`);
  const step1 = f >= 1 ? `1 ${nameOf(from, 1)} = ${fmt(f, L)} ${nameOf(to, f)}` : `1 ${nameOf(to, 1)} = ${fmt(1 / f, L)} ${nameOf(from, 1 / f)}`;
  const calc = f >= 1 ? `${fmt(n, L)} × ${fmt(f, L)} = ${fmt(ans, L)}` : `${fmt(n, L)} ÷ ${fmt(1 / f, L)} = ${fmt(ans, L)}`;
  const line = T(L, `${fmt(n, L)} ${nameOf(from, n)} is ${fmt(ans, L)} ${nameOf(to, ans)}.`, `${fmt(n, L)} ${nameOf(from, n)} ${fmt(ans, L)} ${nameOf(to, ans)} eder.`);
  return out('units', fmt(ans, L), line, n === 1 ? [step1, line] : [step1, calc, line], 0.95);
}

// ---------------------------------------------------------------- 10. clock-hand angle

function clockAngle(ctx, s, L) {
  if (!/\bangle\b|\bacı\b|\baci\b|\bderece\b|\bdegrees?\b/.test(s) || !/\bhands?\b|\bclock\b|\bakrep\b|\byelkovan\b|\bsaat\b/.test(s)) return null;
  if (/\b(?:reflex|larger|bigger|greater|obtuse)\b/.test(s)) return null;
  const times = [...ctx.w.matchAll(/(?<![\d.:])(\d{1,2})[:.](\d{2})(?![\d:])/g)];
  const oclock = [...ctx.w.matchAll(/\b(\d{1,2}) o'?clock\b|\bsaat (\d{1,2})(?:'?te|'?de)?\b(?![:.])/g)];
  let h, mi;
  if (times.length === 1 && !oclock.length) { h = +times[0][1]; mi = +times[0][2]; }
  else if (oclock.length === 1 && !times.length) { h = +(oclock[0][1] ?? oclock[0][2]); mi = 0; }
  else return null;
  if (h > 24 || mi > 59 || (h === 0 && !times.length)) return null;
  const hh = h % 12;
  const hourDeg = 30 * hh + 0.5 * mi, minDeg = 6 * mi;
  const diff = Math.abs(hourDeg - minDeg);
  const angle = Math.min(diff, 360 - diff);
  const f = (x) => `${fmt(x, L, 2)}°`;
  const steps = [
    T(L, `Hour hand: 30° × ${hh} + 0.5° × ${mi} = ${f(hourDeg)}`, `Akrep: 30° × ${hh} + 0,5° × ${mi} = ${f(hourDeg)}`),
    T(L, `Minute hand: 6° × ${mi} = ${f(minDeg)}`, `Yelkovan: 6° × ${mi} = ${f(minDeg)}`),
    `|${f(hourDeg)} − ${f(minDeg)}| = ${f(diff)}`,
  ];
  if (diff > 180) steps.push(`360° − ${f(diff)} = ${f(angle)}`);
  const line = T(L, `The angle between the hands is ${f(angle)}.`, `Akrep ile yelkovan arasındaki açı ${f(angle)} olur.`);
  steps.push(line);
  return out('clock', f(angle), line, steps, 0.95);
}

// ---------------------------------------------------------------- entry point

const SCHEMAS = [timeUnits, clockAngle, twoQuantities, ratioSplit, pipes, twoPeriods, groupPercent, shopping, geometry, unitRate];

export function schemaSolver(ctx) {
  const s = (ctx.wb ?? ctx.w0).replace(/\s+/g, ' ');
  if (!/\d|\b(?:a|an|one) (?:day|week|hour|minute)\b|\bbir (?:gun|hafta|saat|dakika)/.test(s)) return null;
  for (const schema of SCHEMAS) {
    const r = schema(ctx, s, ctx.L);
    if (r) return r;
  }
  return null;
}
