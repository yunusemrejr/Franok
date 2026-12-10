// Word-problem families and small logic puzzles, English and Turkish.
// problemSolver(ctx) and logicSolver(ctx) return { kind, answer, text, steps, confidence } or null.
// Every family is matched by explicit patterns and answers only when each quantity in the text is bound to a role.
// ctx comes from solve.mjs: { t (normalized text), w0 (folded, spelled numbers as digits, apostrophe suffixes removed), L }.
import * as A from './algebra.mjs';

const T = (L, en, tr) => (L === 'tr' ? tr : en);
const N = String.raw`(\d+(?:[.,]\d+)*)`;
const MAX_N = 1e9;

// ---------------------------------------------------------------- numbers

function num(str, L) {
  let x = String(str);
  if (L === 'tr' ? /^\d{1,3}(\.\d{3})+$/.test(x) : /^\d{1,3}(,\d{3})+$/.test(x)) x = x.replace(/[.,]/g, '');
  else x = x.replace(',', '.');
  const v = Number(x);
  return Number.isFinite(v) && v <= MAX_N ? v : NaN;
}
const trim = (x, dec) => String(+x.toFixed(dec));
function fmt(x, L, dec = 4) {
  if (!Number.isFinite(x)) return null;
  const s = trim(x, dec);
  return L === 'tr' ? s.replace('.', ',') : s;
}
const nearInt = (x) => Math.abs(x - Math.round(x)) < 1e-9;
function currencyOf(t) {
  if (/\$|\busd\b|dollars?|dolar/i.test(t)) return '$';
  if (/€|\beur\b|euros?/i.test(t)) return '€';
  if (/£|pounds?/i.test(t)) return '£';
  if (/₺|\btl\b|\blira/i.test(t)) return ' TL';
  return '';
}
function cash(x, L, cur) {
  const r = Math.round(x * 100) / 100;
  let s = Number.isInteger(r) ? String(r) : r.toFixed(2);
  if (L === 'tr') s = s.replace('.', ',');
  return cur === ' TL' ? `${s} TL` : `${cur}${s}`;
}
const out = (kind, answer, text, steps = [], confidence = 0.93) => ({ kind, answer, text, steps, confidence });
const gcd = (a, b) => { while (b) [a, b] = [b, a % b]; return a; };

// A probability or ratio as "1/2 = 0.5 = 50%" ("≈" when the decimal is rounded); frac holds the reduced fraction.
function ratioText(p, q, L) {
  const g = gcd(p, q);
  const [a, b] = [p / g, q / g];
  const exact = A.decimalOf(A.Q(BigInt(a), BigInt(b))) !== null;
  const eq = exact ? '=' : '≈';
  const frac = b === 1 ? String(a) : `${a}/${b}`;
  const text = b === 1 ? `${a} = ${fmt(100 * a, L, 2)}%` : `${frac} ${eq} ${fmt(a / b, L, 4)} ${eq} ${fmt((100 * a) / b, L, 2)}%`;
  return { text, frac };
}

// ---------------------------------------------------------------- families

const PEOPLE = String.raw`(?:people|persons?|children|child|kids?|friends?|students?|boys|girls|men|women|players|members|guests|workers|siblings|classmates|ogrenci\w*|kisi\w*|cocuk\w*|arkadas\w*|oyuncu\w*|misafir\w*)`;

function sharing(s, L) {
  if (!/\b(?:share|shares|shared|split|distribute|distributed|divide|divided|hand out|give out)\b|paylas|paylast|dagit|dagitil/.test(s)) return null;
  if (!/\b(?:equal|equally|evenly|fair|fairly|same)\b|esit|ayni/.test(s)) return null;
  const all = [...s.matchAll(/\b\d+\b/g)];
  if (all.length !== 2) return null;
  const pm = s.match(new RegExp(String.raw`\b(\d+)\s+(?:\w+\s+)?${PEOPLE}`));
  if (!pm) return null;
  const people = +pm[1];
  const items = +all.find((m) => m.index !== pm.index)?.[0];
  if (!people || people > MAX_N || !Number.isFinite(items) || items === people) return null;
  const q = Math.floor(items / people), r = items % people;
  return out('sharing', r ? T(L, `${q}, ${r} left over`, `${q}, ${r} artar`) : String(q),
    r ? T(L, `Each gets ${q}, and ${r} ${r === 1 ? 'is' : 'are'} left over.`, `Herkese ${q} düşer, ${r} artar.`) : T(L, `Each gets ${q}.`, `Herkese ${q} düşer.`),
    [`${items} ÷ ${people} = ${q}${r ? T(L, ` remainder ${r}`, ` kalan ${r}`) : ''}`, `${q} × ${people}${r ? ` + ${r}` : ''} = ${items}`]);
}

const ITEM_PLUS = /\b(?:buy|buys|bought|find|finds|found|get|gets|got|receive|receives|received|add|adds|added|win|wins|won|pick|picks|picked|earn|earns|earned|gain|gains|gained|collect|collects|collected)\b/;
const ITEM_MINUS = /\b(?:eat|eats|ate|eaten|give|gives|gave|given|lose|loses|lost|sell|sells|sold|spend|spends|spent|use|uses|used|break|breaks|broke|broken|drop|drops|dropped|take|takes|took|taken|throw|throws|threw|donate|donates|donated|remove|removes|removed|away)\b/;
const ITEM_START_EN = /\b(?:have|has|had|there (?:are|were|is|was)|start|starts|started|begin|owns?|with)\b/;
const ITEM_PLUS_TR = /\b(?:aldi|aldim|aldik|alindi|kazandi|kazandim|buldu|buldum|ekledi|ekledim|ilave|eklendi|geldi|getirdi|getirdim|topladi|topladim)\b/;
const ITEM_MINUS_TR = /\b(?:yedi|yedim|yedik|verdi|verdim|verdik|kaybetti|kaybettim|kaybettik|sati|satti|sattim|sattik|harcadi|harcadim|kullandi|kullandim|kirdi|kirdim|attim|atti|dagitti|dagittim|yitirdi|cikardi|cikardim|hediye)\b/;
const ITEM_START_TR = /\b(?:var|vardi|sahip\w*|bulunuyor|bulunmakta|bulunuyordu)\b/;

function lastOf(chunk, plus, minus) {
  let best = null;
  for (const [re, sign] of [[plus, 1], [minus, -1]]) {
    for (const m of chunk.matchAll(new RegExp(re.source, 'g'))) if (!best || m.index > best.index) best = { index: m.index, sign };
  }
  return best?.sign ?? 0;
}
function itemsLeft(s, L, cur = '') {
  if (!/\bhow (?:many|much)\b|\bkac\b|\bne kadar\b/.test(s) || !/\bleft\b|\bremain\w*|\bnow\b|\bin all\b|\baltogether\b|\bkald\w*|\bkalir\b|\bsimdi\b|\bolur\b|\boldu\b|\bkac\b.*\bvar\b/.test(s)) return null;
  const nums = [...s.matchAll(/\b\d+\b/g)];
  if (nums.length < 2 || nums.length > 8) return null;
  const tr = L === 'tr';
  let total = 0, lastSign = 0;
  const trace = [];
  for (let i = 0; i < nums.length; i++) {
    const m = nums[i];
    const before = s.slice(i ? nums[i - 1].index + nums[i - 1][0].length : 0, m.index);
    const after = s.slice(m.index + m[0].length, i + 1 < nums.length ? nums[i + 1].index : s.length);
    const v = +m[0];
    if (v > MAX_N) return null;
    if (i === 0) {
      if (!(tr ? ITEM_START_TR.test(after) : ITEM_START_EN.test(before))) return null;
      total = v;
      trace.push(String(v));
      continue;
    }
    const order = tr ? [after, before] : [before, after];
    let sign = 0;
    for (const chunk of order) {
      sign = lastOf(chunk, tr ? ITEM_PLUS_TR : ITEM_PLUS, tr ? ITEM_MINUS_TR : ITEM_MINUS);
      if (sign) break;
    }
    if (!sign && /(?:\band\b|\bve\b|,)\s*$/.test(before) && lastSign) sign = lastSign;
    if (!sign) return null;
    total += sign * v;
    trace.push(`${sign > 0 ? '+' : '−'} ${v}`);
    lastSign = sign;
  }
  if (total < 0) return null;
  const left = /\bleft\b|\bremain\w*|\bkald\w*|\bkalir\b/.test(s);
  const show = (x) => (cur ? cash(x, L, cur) : String(x));
  const trail = cur ? trace.map((x) => x.replace(/\d+$/, (n) => show(+n))) : trace;
  return out('items', show(total), left ? T(L, `${show(total)} left.`, cur ? `${show(total)} kalır.` : `${total} tane kalır.`) : T(L, `That makes ${show(total)}.`, cur ? `Şimdi ${show(total)} olur.` : `Şimdi ${total} tane olur.`), [`${trail.join(' ')} = ${show(total)}`]);
}

const DIST_UNIT = { km: 1000, kilometer: 1000, kilometers: 1000, kilometre: 1000, kilometres: 1000, m: 1, meter: 1, meters: 1, metre: 1, metres: 1, mile: 1609.344, miles: 1609.344, mi: 1609.344, mil: 1609.344 };
const TIME_UNIT = { hour: 3600, hours: 3600, hr: 3600, hrs: 3600, h: 3600, saat: 3600, sa: 3600, minute: 60, minutes: 60, min: 60, mins: 60, dakika: 60, dk: 60, second: 1, seconds: 1, sec: 1, secs: 1, saniye: 1, sn: 1 };
const SPEED_UNIT = { kmh: ['km/h', 1000 / 3600], kph: ['km/h', 1000 / 3600], mph: ['mph', 1609.344 / 3600], mps: ['m/s', 1] };

function duration(sec, L) {
  if (sec % 3600 === 0 || sec >= 3600) {
    const h = Math.floor(sec / 3600), m = Math.round((sec - h * 3600) / 60);
    return m ? T(L, `${h} h ${m} min`, `${h} sa ${m} dk`) : T(L, `${h} h`, `${h} sa`);
  }
  if (sec >= 60) return T(L, `${trim(sec / 60, 2)} min`, `${trim(sec / 60, 2).replace('.', ',')} dk`);
  return T(L, `${trim(sec, 2)} s`, `${trim(sec, 2).replace('.', ',')} sn`);
}
function speedDistanceTime(s, L) {
  if (!/\bspeed\b|\bdistance\b|\bvelocity\b|\bhow (?:far|long|fast|much time)\b|\bhow many (?:hours|minutes|seconds|km|kilometers|miles|meters)\b|\bwhat (?:is|was) the (?:average )?(?:speed|distance|time)\b|\bkac (?:saat|dakika|saniye|km|kilometre|metre|mil)\b|\bne kadar (?:yol|surer|surede|zamanda)\b|\bhizi\b|\bhizla\b|\bmesafe\b|\bsure\b|\bsurede\b|\bkac\b/.test(s)) return null;
  let x = s
    .replace(new RegExp(String.raw`${N}\s*(?:kilometers?|kilometres?|km)\s*(?:per|/|an|a)\s*(?:hours?|hr|h|saat|sa)\b`, 'g'), '$1 kmh')
    .replace(new RegExp(String.raw`${N}\s*(?:miles?|mi)\s*(?:per|/|an|a)\s*(?:hours?|hr|h)\b`, 'g'), '$1 mph')
    .replace(new RegExp(String.raw`${N}\s*(?:meters?|metres?|m)\s*(?:per|/|a)\s*(?:seconds?|sec|s|sn)\b`, 'g'), '$1 mps')
    .replace(new RegExp(String.raw`saatte\s*${N}\s*(?:km|kilometre)\b`, 'g'), '$1 kmh')
    .replace(new RegExp(String.raw`${N}\s*(?:km/saat|kmh|kph)\b`, 'g'), '$1 kmh');
  const found = { speed: [], time: [], dist: [] };
  const taken = [];
  const grab = (re, kind) => {
    for (const m of x.matchAll(re)) {
      if (taken.some(([a, b]) => m.index < b && m.index + m[0].length > a)) continue;
      taken.push([m.index, m.index + m[0].length]);
      found[kind].push({ v: num(m[1], L), unit: m[2] });
    }
  };
  grab(new RegExp(String.raw`${N}\s*(kmh|kph|mph|mps)\b`, 'g'), 'speed');
  grab(new RegExp(String.raw`${N}\s*(hours?|hrs?|hr|h|minutes?|mins?|min|seconds?|secs?|saat|sa|dakika|dk|saniye|sn)(?![\w/])`, 'g'), 'time');
  grab(new RegExp(String.raw`${N}\s*(kilometers?|kilometres?|km|miles?|mi|mil|meters?|metres?|m)(?![\w/])`, 'g'), 'dist');
  const { speed, time, dist } = found;
  if (speed.length + time.length + dist.length !== 2 || speed.length > 1 || time.length > 1 || dist.length > 1) return null;
  if ([...speed, ...time, ...dist].some((q) => !(q.v > 0))) return null;
  const sp = speed[0], tm = time[0], ds = dist[0];
  const sys = sp ? SPEED_UNIT[sp.unit][0] : ds && /^(?:miles?|mi|mil)$/.test(ds.unit) ? 'mph' : tm && /^(?:s|sec|secs|seconds?|saniye|sn)$/.test(tm.unit) && ds && /^(?:m|meters?|metres?)$/.test(ds.unit) ? 'm/s' : 'km/h';
  const perSec = { 'km/h': 1000 / 3600, mph: 1609.344 / 3600, 'm/s': 1 }[sys];
  const dName = { 'km/h': 'km', mph: T(L, 'miles', 'mil'), 'm/s': 'm' }[sys];
  const dUnit = { 'km/h': 1000, mph: 1609.344, 'm/s': 1 }[sys];
  const speedMs = sp ? sp.v * SPEED_UNIT[sp.unit][1] : null;
  const timeS = tm ? tm.v * TIME_UNIT[tm.unit] : null;
  const distM = ds ? ds.v * DIST_UNIT[ds.unit] : null;
  if (sp && ds && /^(?:miles?|mi|mil)$/.test(ds.unit) !== (sys === 'mph')) return null;
  if (sp && sys === 'mph' && ds && !/^(?:miles?|mi|mil)$/.test(ds.unit)) return null;
  if (!sp) {
    const v = distM / timeS / perSec;
    return out('speed', `${fmt(v, L, 2)} ${sys}`, T(L, `The speed is ${fmt(v, L, 2)} ${sys}.`, `Hız ${fmt(v, L, 2)} ${sys}.`), [`${fmt(ds.v, L)} ${ds.unit} ÷ ${fmt(tm.v, L)} ${tm.unit} = ${fmt(v, L, 2)} ${sys}`]);
  }
  if (!ds) {
    const d = (speedMs * timeS) / dUnit;
    return out('speed', `${fmt(d, L, 2)} ${dName}`, T(L, `The distance is ${fmt(d, L, 2)} ${dName}.`, `Yol ${fmt(d, L, 2)} ${dName}.`), [`${fmt(sp.v, L)} ${sys} × ${fmt(tm.v, L)} ${tm.unit} = ${fmt(d, L, 2)} ${dName}`]);
  }
  const sec = distM / speedMs;
  return out('speed', duration(sec, L), T(L, `The time is ${duration(sec, L)}.`, `Süre ${duration(sec, L)}.`), [`${fmt(ds.v, L)} ${ds.unit} ÷ ${fmt(sp.v, L)} ${sys} = ${duration(sec, L)}`]);
}

function neededAverage(ctx, s0, L) {
  const s = ctx.f.replace(/'[a-z]*/g, '');
  const m = s.match(new RegExp(String.raw`(?:average|mean|avg)\s+(?:of|to be|score of|grade of|is|at least)?\s*${N}|${N}\s*(?:ortalama\w*)|ortalama\w*\s+${N}`));
  if (!m || !/\bneed\w*|\bmust\b|\bshould\b|\bhave to\b|\bwhat (?:score|grade|mark)\b|\bnext\b|almali|gerek|lazim|\bkac\b|\bkalirsa\b|\bhedef/.test(s)) return null;
  if (!/\bnext\b|\banother\b|\blast\b|\bfinal\b|\bsonraki\b|\bson\b|\bsinav\w*\b|\bnot\b|\btest\b|\bscore\b|\bgrade\b|\bmark\b/.test(s)) return null;
  const target = num(m[1] ?? m[2] ?? m[3], L);
  const rest = (s.slice(0, m.index) + ' ' + s.slice(m.index + m[0].length)).replace(/\b(?:in|from|out of)\s+\d+\b/g, ' ');
  const scores = [...rest.matchAll(/\b\d+(?:[.,]\d+)?\b/g)].map((x) => num(x[0], L));
  if (scores.length < 2 || scores.length > 12 || scores.some((v) => !(v >= 0)) || !(target >= 0)) return null;
  const n = scores.length;
  const sum = scores.reduce((a, b) => a + b, 0);
  const need = target * (n + 1) - sum;
  return out('average', fmt(need, L, 2), T(L, `You need ${fmt(need, L, 2)} on the next one.`, `Bir sonraki sınavdan ${fmt(need, L, 2)} almalısın.`),
    [T(L, `Total needed: ${fmt(target, L)} × ${n + 1} = ${fmt(target * (n + 1), L)}.`, `Gereken toplam: ${fmt(target, L)} × ${n + 1} = ${fmt(target * (n + 1), L)}.`),
      T(L, `Current total: ${scores.map((v) => fmt(v, L)).join(' + ')} = ${fmt(sum, L)}.`, `Şimdiki toplam: ${scores.map((v) => fmt(v, L)).join(' + ')} = ${fmt(sum, L)}.`),
      `${fmt(target * (n + 1), L)} − ${fmt(sum, L)} = ${fmt(need, L, 2)}`], 0.9);
}

const MONEY_RE = new RegExp(String.raw`(?:[$€£₺]\s*${N})|(?:${N}\s*(?:tl|lira|₺|\$|usd|eur|euros?|dollars?|dolar|pounds?)(?![a-z]))`, 'g');
function moneyValues(s, L) {
  return [...s.matchAll(MONEY_RE)].map((m) => ({ v: num(m[1] ?? m[2], L), index: m.index, end: m.index + m[0].length }));
}

function percentWork(ctx, s, L) {
  // percent operand: "15%", "15 percent", "%15", "yuzde 15"
  const pm = [...s.matchAll(new RegExp(String.raw`${N}\s*(?:%|percent|per cent)|(?:%|yuzde)\s*${N}`, 'g'))];
  if (pm.length !== 1) return null;
  const p = num(pm[0][1] ?? pm[0][2], L);
  const rest = s.slice(0, pm[0].index) + ' ' + s.slice(pm[0].index + pm[0][0].length);
  if (/\d\s*(?:%|percent)\s+of\b|\bpercent change\b|\bwhat percent|\bwhat percentage/.test(s)) return null;
  const down = /\b(?:off|discount\w*|sale|clearance|decrease\w*|reduc\w*|drop\w*|declin\w*|indirim\w*|iskonto\w*|azalt\w*|azal\w*|indir\w*|dusur\w*|eksilt\w*|kampanya\w*)\b/.test(s);
  const label = /\b(?:tax|vat|kdv)\b/.test(s) ? 'tax' : /\b(?:tip|tips|gratuity|bahsis\w*)\b/.test(s) ? 'tip' : null;
  const up = label !== null || /\b(?:increase\w*|rais\w*|rise\w*|markup|surcharge|artir\w*|artis\w*|zam\w*|yukselt\w*|ekle\w*|fazla\w*)\b/.test(s);
  if (down === up) return null;
  if (!/\bwhat\b|\bhow\b|\bkac\b|\bolur\b|\beder\b|\bhesapla\b|\bcalculate\b|\bfind\b|\bartir|\bazalt|\bindir|\bdusur|\bfiyat|\bprice|\btotal|\btoplam|\bcost\b|\bpay\b|\bodeme|\bnedir\b/.test(s)) return null;
  const money = moneyValues(rest, L);
  const plain = [...rest.matchAll(/\b\d+(?:[.,]\d+)*\b/g)].map((m) => num(m[0], L));
  const base = money.length === 1 && plain.length <= 1 ? money[0].v : money.length === 0 && plain.length === 1 ? plain[0] : NaN;
  if (!(base >= 0) || !(p >= 0)) return null;
  const cur = currencyOf(ctx.t);
  const amount = (base * p) / 100;
  const result = down ? base - amount : base + amount;
  const asksAmount = /\bhow much (?:is|was|will be|would be) (?:the |a )?(?:discount|tax|vat|tip)\b|\b(?:discount|tax|tip) amount\b|\bhow much (?:tax|tip|discount)\b|\b(?:indirim|kdv|bahsis)\w*\s+(?:ne kadar|kac|tutari)|\bne kadar (?:indirim|kdv|bahsis|tasarruf)|\bkac (?:tl|lira|dolar|euro) (?:indirim|kdv|bahsis|tasarruf)|\bhow much (?:do|will) (?:i|we|you) save\b/.test(s);
  const pTxt = fmt(p, L, 4), bTxt = cash(base, L, cur), aTxt = cash(amount, L, cur), rTxt = cash(result, L, cur);
  const kind = label ?? (down ? 'discount' : 'increase');
  const steps = [`${pTxt}% × ${bTxt} = ${aTxt}`, `${bTxt} ${down ? '−' : '+'} ${aTxt} = ${rTxt}`];
  if (asksAmount) {
    const noun = { discount: T(L, 'discount', 'indirim'), tax: T(L, 'tax', 'vergi'), tip: T(L, 'tip', 'bahşiş'), increase: T(L, 'increase', 'artış') }[kind];
    return out('percent', aTxt, T(L, `The ${noun} is ${aTxt}.`, `${noun[0].toUpperCase()}${noun.slice(1)} ${aTxt}.`), steps.slice(0, 1), 0.93);
  }
  const text = { discount: T(L, `The price after the ${pTxt}% discount is ${rTxt}.`, `%${pTxt} indirimli fiyat ${rTxt}.`),
    tax: T(L, `With ${pTxt}% tax the total is ${rTxt}.`, `%${pTxt} vergiyle toplam ${rTxt}.`),
    tip: T(L, `With a ${pTxt}% tip the total is ${rTxt}.`, `%${pTxt} bahşişle toplam ${rTxt}.`),
    increase: down ? '' : T(L, `${bTxt} increased by ${pTxt}% is ${rTxt}.`, `${bTxt} değerinin %${pTxt} fazlası ${rTxt}.`) }[kind]
    || (down ? T(L, `${bTxt} decreased by ${pTxt}% is ${rTxt}.`, `${bTxt} değerinin %${pTxt} eksiği ${rTxt}.`) : '');
  return out('percent', rTxt, text, steps, 0.93);
}

// Turkish "yuzde" forms of "P% of N" and "A is what percent of B".
function percentOfTR(ctx, s, L) {
  if (L !== 'tr' || !/yuzde|%/.test(s)) return null;
  const w = ctx.w;
  let m = w.match(new RegExp(String.raw`^\s*${N}'?(?:i|u|si|su|yi|yu)?\s*,?\s*${N}'?(?:in|un|nin|nun|ın|ün)\s+yuzde\s+kac\w*\s*(?:eder)?\s*[?.]*\s*$`));
  if (m) {
    const a = num(m[1], L), b = num(m[2], L);
    if (!(b > 0) || !(a >= 0)) return null;
    return out('percent', `%${fmt((100 * a) / b, L, 4)}`, `${fmt(a, L)}, ${fmt(b, L)} değerinin %${fmt((100 * a) / b, L, 4)} kadarıdır.`, [`${fmt(a, L)} ÷ ${fmt(b, L)} × 100 = ${fmt((100 * a) / b, L, 4)}`], 0.95);
  }
  const x = s.replace(/\b(?:kactir|kaci|kac|eder|nedir|hesapla|bul|sayisinin|sayisi|sayinin)\b/g, ' ').replace(/[?.!]/g, ' ').replace(/\s+/g, ' ').trim();
  m = x.match(new RegExp(String.raw`^${N}\s+yuzde\s+${N}$`)) || x.match(new RegExp(String.raw`^(?:yuzde|%)\s*${N}\s+${N}$`)) || x.match(new RegExp(String.raw`^${N}\s+(?:yuzde|%)\s*${N}$`));
  if (!m) return null;
  const pFirst = /^(?:yuzde|%)/.test(x);
  const p = num(pFirst ? m[1] : m[2], L), b = num(pFirst ? m[2] : m[1], L);
  if (!(p >= 0) || !(b >= 0)) return null;
  const r = (p * b) / 100;
  return out('percent', fmt(r, L, 6), `%${fmt(p, L)} × ${fmt(b, L)} = ${fmt(r, L, 6)}`, [`${fmt(b, L)} × ${fmt(p, L)} ÷ 100 = ${fmt(r, L, 6)}`], 1);
}

function percentChange(ctx, s, L) {
  if (!/\bpercent(?:age)?\b|%|yuzde/.test(s) || !/\bchange\w*|\bincrease\w*|\bdecrease\w*|\bgrowth\b|\bdrop\w*|\brise\w*|\brose\b|\bfell\b|\bfall\b|\bart\w+|\bazal\w*|\bdus\w*|\bdegis\w*|\bfark\b|\bzam\b|\bindirim\b/.test(s)) return null;
  let m = s.match(new RegExp(String.raw`\bfrom\s+\$?${N}\s*\w*\s+to\s+\$?${N}`)) || ctx.w.match(new RegExp(String.raw`${N}\s*(?:tl|lira|usd|eur|dolar|euro)?'?(?:den|dan|ten|tan)\s+${N}\s*(?:tl|lira|usd|eur|dolar|euro)?'?(?:ye|ya|e|a)\b`));
  if (!m) m = s.match(new RegExp(String.raw`\bfrom\s+${N}\s+(?:\w+\s+)?to\s+${N}`));
  if (!m) return null;
  const a = num(m[1], L), b = num(m[2], L);
  if (!(a > 0) || !(b >= 0)) return null;
  const other = (m.input === ctx.w ? ctx.w : s).replace(m[0], ' ').replace(/\b(?:19|20)\d\d\b/g, ' ');
  if (/\b\d+(?:[.,]\d+)?\b/.test(other.replace(/%/g, ''))) return null;
  const change = ((b - a) / a) * 100;
  const up = change >= 0;
  const c = fmt(Math.abs(change), L, 2);
  return out('percent', `${up ? '+' : '−'}${c}%`,
    up ? T(L, `That is a ${c}% increase.`, `%${c} artış.`) : T(L, `That is a ${c}% decrease.`, `%${c} azalış.`),
    [`(${fmt(b, L)} − ${fmt(a, L)}) ÷ ${fmt(a, L)} × 100 = ${fmt(change, L, 2)}%`], 0.93);
}

function interest(ctx, s, L) {
  if (!/\binterest\b|\bfaiz\w*|\bcompound\w*|\bbilesik\b/.test(s)) return null;
  const pm = [...s.matchAll(new RegExp(String.raw`${N}\s*(?:%|percent|per cent)|(?:%|yuzde)\s*${N}`, 'g'))];
  const tm = [...s.matchAll(new RegExp(String.raw`${N}\s*(years?|yil\w*|sene\w*|months?|ay\b)`, 'g'))];
  if (pm.length !== 1 || tm.length !== 1) return null;
  if (/\bmonthly\b|\baylik\b/.test(s) && !/compound\w*\s+monthly|monthly\s+compound/.test(s)) return null;
  const rate = num(pm[0][1] ?? pm[0][2], L) / 100;
  const tv = num(tm[0][1], L);
  const years = /^(?:months?|ay)/.test(tm[0][2]) ? tv / 12 : tv;
  let rest = s;
  for (const m of [pm[0], tm[0]]) rest = rest.replace(m[0], ' ');
  const money = moneyValues(rest, L);
  const plain = [...rest.matchAll(/\b\d+(?:[.,]\d+)*\b/g)].map((m) => num(m[0], L));
  const principal = money.length === 1 && plain.length <= 1 ? money[0].v : !money.length && plain.length === 1 ? plain[0] : NaN;
  if (!(principal > 0) || !(rate >= 0) || !(years > 0)) return null;
  const compound = /\bcompound\w*|\bbilesik\b/.test(s);
  const n = /\bquarterly\b/.test(s) ? 4 : /compound\w*\s+monthly|monthly\s+compound/.test(s) ? 12 : /\bsemi-?annual\w*/.test(s) ? 2 : /\bdaily\b/.test(s) ? 365 : 1;
  const cur = currencyOf(ctx.t);
  const rTxt = fmt(rate * 100, L, 4), yTxt = fmt(years, L, 4);
  if (!compound) {
    const i = principal * rate * years;
    return out('interest', cash(i, L, cur), T(L, `The simple interest is ${cash(i, L, cur)}, so the total is ${cash(principal + i, L, cur)}.`, `Basit faiz ${cash(i, L, cur)}, toplam ${cash(principal + i, L, cur)}.`),
      [`${cash(principal, L, cur)} × ${rTxt}% × ${yTxt} = ${cash(i, L, cur)}`], 0.9);
  }
  const total = principal * Math.pow(1 + rate / n, n * years);
  if (!Number.isFinite(total)) return null;
  return out('interest', cash(total, L, cur), T(L, `With compound interest the total is ${cash(total, L, cur)}, of which ${cash(total - principal, L, cur)} is interest.`, `Bileşik faizle toplam ${cash(total, L, cur)}, faiz ${cash(total - principal, L, cur)}.`),
    [`${cash(principal, L, cur)} × (1 + ${rTxt}%${n > 1 ? ` ÷ ${n}` : ''})^${n > 1 ? `(${n} × ${yTxt})` : yTxt} = ${cash(total, L, cur)}`], 0.9);
}

function unitPrice(ctx, s, L) {
  if (/%|\bpercent\b|\byuzde\b/.test(s)) return null;
  if (/\b(?:hours?|minutes?|days?|weeks?|saat\w*|dakika\w*|gun\w*|hafta\w*)\b/.test(s)) return null;
  if (!/\bcosts?\b|\bprice\b|\bfor\b|\bbuy\b|\bafford\b|\bfiyat|\balin\w*|\beder\b|\btl\b|\blira\b|\bsatin\b|\bkac\b|\bhow (?:much|many)\b/.test(s)) return null;
  const money = moneyValues(s, L);
  const plainAll = [...s.matchAll(/\b\d+(?:[.,]\d+)*\b/g)].filter((m) => !money.some((q) => m.index >= q.index && m.index < q.end));
  const cur = currencyOf(ctx.t);
  const plain = plainAll.map((m) => num(m[0], L));
  const asksCount = /\bhow many\b.*\b(?:can|could)\b|\bkac \w+ alinir\b|\bkac \w+ alabilir\w*|\bkac \w+ satin\b/.test(s);
  if (money.length === 2 && plain.length === 1 && asksCount) {
    const [price, budget] = money.map((q) => q.v);
    const n = plain[0];
    if (!(n > 0) || !(price > 0) || !(budget >= 0)) return null;
    const unit = price / n;
    const count = Math.floor(budget / unit + 1e-9);
    const change = budget - count * unit;
    return out('price', String(count), T(L, `You can buy ${count}${change > 1e-9 ? `, with ${cash(change, L, cur)} left` : ''}.`, `${count} tane alınır${change > 1e-9 ? `, ${cash(change, L, cur)} artar` : ''}.`),
      [`${cash(price, L, cur)} ÷ ${n} = ${cash(unit, L, cur)}`, `${cash(budget, L, cur)} ÷ ${cash(unit, L, cur)} = ${count}${change > 1e-9 ? `, ${T(L, 'remainder', 'kalan')} ${cash(change, L, cur)}` : ''}`], 0.9);
  }
  if (money.length === 1 && plain.length === 2 && /\bhow much\b|\bkac (?:tl|lira|dolar|euro)\b|\bkac para\b|\bne kadar\b|\btutar|\bkac \w*\s*(?:tl|lira)\b/.test(s)) {
    const n1 = plain[0], n2 = plain[1];
    if (!(n1 > 0) || !(n2 >= 0)) return null;
    const r = (money[0].v * n2) / n1;
    return out('price', cash(r, L, cur), T(L, `${n2} cost ${cash(r, L, cur)}.`, `${n2} tanesi ${cash(r, L, cur)} tutar.`),
      [`${cash(money[0].v, L, cur)} ÷ ${n1} = ${cash(money[0].v / n1, L, cur)}`, `${cash(money[0].v / n1, L, cur)} × ${n2} = ${cash(r, L, cur)}`], 0.9);
  }
  return null;
}

function ages(s, L) {
  if (!/\byears?\b|\byas\w*|\byil\b/.test(s)) return null;
  const mult = s.match(/\b(twice|double|two times|three times|four times|five times|[2-9] times|iki kat\w*|uc kat\w*|dort kat\w*|bes kat\w*|[2-9] kat\w*)\b/);
  const nums = [...(mult ? s.replace(mult[0], ' ') : s).matchAll(/\b\d+\b/g)].map((m) => +m[0]);
  const K = { twice: 2, double: 2, 'two times': 2, 'three times': 3, 'four times': 4, 'five times': 5 };
  if (mult && nums.length === 2 && /\bin how many years\b|\bhow many years\b|\bwhen will\b|\bkac yil sonra\b|\bne zaman\b/.test(s)) {
    const k = K[mult[1]] ?? Number(mult[1].match(/\d/)?.[0] ?? { iki: 2, uc: 3, dort: 4, bes: 5 }[mult[1].split(' ')[0]]);
    if (!(k >= 2)) return null;
    const [young, old] = [Math.min(...nums), Math.max(...nums)];
    if (young === old || old > 150) return null;
    const t = (old - k * young) / (k - 1);
    if (!Number.isInteger(t)) return null;
    if (t === 0) return out('age', T(L, 'Now', 'Şimdi'), T(L, `Right now: ${old} = ${k} × ${young}.`, `Şu an: ${old} = ${k} × ${young}.`), [], 0.9);
    const when = t > 0 ? T(L, `in ${t} ${t === 1 ? 'year' : 'years'}`, `${t} yıl sonra`) : T(L, `${-t} ${-t === 1 ? 'year' : 'years'} ago`, `${-t} yıl önce`);
    return out('age', when, T(L, `That happens ${when}, when they are ${old + t} and ${young + t}.`, `Bu ${when} olur; yaşlar ${old + t} ve ${young + t} olur.`),
      [`${old} + t = ${k}(${young} + t)`, `t = (${old} − ${k} × ${young}) ÷ ${k - 1} = ${t}`, `${old + t} = ${k} × ${young + t}`], 0.9);
  }
  if (nums.length === 2 && !mult) {
    const m = s.match(/\b(?:in|after)\s+(\d+)\s+years?\b|\b(\d+)\s+years?\s+(?:from now|later)\b|\b(\d+)\s+years?\s+ago\b|\b(\d+)\s+yil\s+(sonra|once)\b|\bbundan\s+(\d+)\s+yil\s+once\b/);
    if (!m || !/\bhow old\b|\bage\b|\bkac yasinda\w*|\bkac yas\w*/.test(s)) return null;
    const delta = +(m[1] ?? m[2] ?? m[3] ?? m[4] ?? m[6]);
    const past = m[3] !== undefined || m[5] === 'once' || m[6] !== undefined;
    const base = nums.find((v) => v !== delta) ?? nums[0];
    if (!/\b(?:is|am|are|was)\s+\d+\s+years?\s+old\b|\b\d+\s+years?\s+old\b|\b\d+\s+yasinda\b|\byasi\s+\d+\b/.test(s) || delta === base && nums[0] !== nums[1]) return null;
    const age = past ? base - delta : base + delta;
    if (age < 0) return null;
    return out('age', String(age), T(L, `${past ? 'It was' : 'It will be'} ${age}.`, `${age} yaşında${past ? 'ydı' : ' olur'}.`), [`${base} ${past ? '−' : '+'} ${delta} = ${age}`], 0.9);
  }
  return null;
}

function workRate(ctx, s, L) {
  if (!/\btogether\b|\bboth\b|\bbirlikte\b|\bberaber\b|\bikisi\b|\bhep birlikte\b/.test(s)) return null;
  if (!/\balone\b|\bcan\b|\bcould\b|\btakes?\b|\bfinish\w*\b|\bcomplet\w*|\bdo\b|\bbitir\w*|\byapar\w*|\btek basina\b|\bsurede\b/.test(s)) return null;
  const unit = s.match(/\b(\d+(?:[.,]\d+)?)\s*(hours?|hrs?|days?|minutes?|mins?|saat\w*|gun\w*|dakika\w*|dk)\b/);
  if (!unit) return null;
  const re = /\b(\d+(?:[.,]\d+)?)\s*(hours?|hrs?|days?|minutes?|mins?|saat\w*|gun\w*|dakika\w*|dk)\b/g;
  const ts = [...s.matchAll(re)];
  if (ts.length < 2 || ts.length > 4) return null;
  const kindOf = (x) => (/^(?:h|saat)/.test(x) ? 'h' : /^(?:day|gun)/.test(x) ? 'd' : 'm');
  const u = kindOf(ts[0][2]);
  if (ts.some((m) => kindOf(m[2]) !== u)) return null;
  let rest = s.replace(re, ' ');
  if (/\b(?:one|bir)\b/.test(ctx.f)) rest = rest.replace(/\b1\b/g, ' ');
  if (/\b\d+(?:[.,]\d+)*\b/.test(rest)) return null;
  const hrs = ts.map((m) => num(m[1], L));
  if (hrs.some((h) => !(h > 0))) return null;
  const sumRecip = hrs.reduce((a, h) => a + 1 / h, 0);
  const t = 1 / sumRecip;
  const label = { h: T(L, 'hours', 'saat'), d: T(L, 'days', 'gün'), m: T(L, 'minutes', 'dakika') }[u];
  let frac = null;
  if (hrs.every(Number.isInteger)) {
    const den = hrs.reduce((a, h) => (a * h) / gcd(a, h), 1);
    const numr = hrs.reduce((a, h) => a + den / h, 0);
    const g = gcd(den, numr);
    frac = `${den / g}/${numr / g}`;
  }
  const exact = frac && !frac.endsWith('/1') ? `${frac} ≈ ${fmt(t, L, 2)}` : fmt(t, L, 2);
  return out('work', `${frac && !frac.endsWith('/1') ? frac : fmt(t, L, 2)} ${label}`, T(L, `Together they finish in ${exact} ${label}.`, `Birlikte ${exact} ${label} sürede bitirirler.`),
    [T(L, `Rates per ${label.replace(/s$/, '')}: ${hrs.map((h) => `1/${fmt(h, L)}`).join(' + ')} = ${trim(sumRecip, 4)}`, `Birim sürede yapılan iş: ${hrs.map((h) => `1/${fmt(h, L)}`).join(' + ')} = ${fmt(sumRecip, L, 4)}`),
      `1 ÷ ${fmt(sumRecip, L, 4)} = ${fmt(t, L, 2)} ${label}`], 0.9);
}

const BALL_WORDS = /^(?:balls?|marbles?|beads?|cards?|sweets?|candies|candy|pens?|bag|box|jar|urn|top\w*|bilye\w*|kure\w*|sekerler?|seker|kalem\w*|kutu\w*|torba\w*|kart\w*|and|ve|are|is|has|have|contains?|there|in|the|a|an|of|de|da|var|icinde)$/;
function ballProbability(s, L) {
  if (!/\bprobabilit\w*|\bchance\b|\blikelihood\b|\bolasili[kg]\w*|\bihtimal\w*/.test(s)) return null;
  if (/\breplace\w*|\bwithout\b|\bthen\b|\bsecond\b|\btwo (?:balls|marbles)\b|\b2 (?:balls|marbles)\b|\bat least\b|\bboth\b|\biade\b|\biki \w+ cek\w*|\bsonra\b|\bardindan\b|\bat\b.*\bkez\b/.test(s)) return null;
  const parts = [...s.matchAll(/\b(\d+)\s+([a-z]+)\b/g)];
  const colours = new Map();
  for (const m of parts) {
    const word = m[2];
    if (BALL_WORDS.test(word) || /^(?:in|of|out|time|times|draw|draws|pick|picks)$/.test(word)) continue;
    if (colours.has(word)) return null;
    colours.set(word, +m[1]);
  }
  if (colours.size < 2) return null;
  const q = s.slice(Math.max(s.search(/\bprobabilit|\bchance|\blikelihood|\bolasili[kg]|\bihtimal/) - 60, 0));
  const q2 = (s.match(/[^.?!]*(?:probabilit|chance|likelihood|olasili[kg]|ihtimal)[^.?!]*/) ?? [q])[0];
  const named = [...colours.keys()].filter((c) => new RegExp(`\\b${c}\\w*`).test(q2));
  if (named.length === 0 || named.length === colours.size) return null;
  const neg = /\bnot\b|\bneither\b|\bdegil\b|\bolmama\w*/.test(q2);
  const total = [...colours.values()].reduce((a, b) => a + b, 0);
  let fav = named.reduce((a, c) => a + colours.get(c), 0);
  if (neg) fav = total - fav;
  if (fav < 0 || total <= 0 || total > 1e6) return null;
  const { text: txt, frac } = ratioText(fav, total, L);
  return out('probability', frac, T(L, `The probability is ${txt}.`, `Olasılık ${txt}.`),
    [T(L, `Total: ${[...colours.values()].join(' + ')} = ${total}.`, `Toplam: ${[...colours.values()].join(' + ')} = ${total}.`),
      T(L, `Favourable: ${fav}, so ${fav}/${total}.`, `İstenen: ${fav}, yani ${fav}/${total}.`)], 0.92);
}

function diceAndCoins(ctx, s0, L) {
  const s = ctx.f.replace(/'[a-z]*/g, '').replace(/\b(one|two|three|four|five|six|bir|iki|uc|dort|bes|alti)\b/g, (m) => ({ one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, bir: 1, iki: 2, uc: 3, dort: 4, bes: 5, alti: 6 })[m]);
  void s0;
  if (!/\bprobabilit\w*|\bchance\b|\bodds\b|\bolasili[kg]\w*|\bihtimal\w*|\bhow many ways\b|\bkac farkli\b/.test(s)) return null;
  // two dice
  if (/\b(?:two|2|iki)\s+(?:fair\s+|standard\s+)?(?:dice|die|zar)\b|\bzarlar\b/.test(s) || /\bpair of dice\b|\bikili zar\b/.test(s)) {
    let m = s.match(/\b(?:sum|total|toplam\w*)\b[^0-9]{0,30}?\b(\d{1,2})\b/);
    if (m && !/\bat least\b|\bat most\b|\bgreater\b|\bmore than\b|\bless than\b|\bfewer\b|\ben az\b|\ben fazla\b|\bbuyuk\b|\bkucuk\b/.test(s)) {
      const k = +m[1];
      if (k < 2 || k > 12) return out('probability', '0', T(L, 'The probability is 0, since two dice add up to between 2 and 12.', 'Olasılık 0, çünkü iki zarın toplamı 2 ile 12 arasındadır.'), [], 0.95);
      const ways = [];
      for (let a = 1; a <= 6; a++) if (k - a >= 1 && k - a <= 6) ways.push(`${a}+${k - a}`);
      const { text: txt, frac } = ratioText(ways.length, 36, L);
      return out('probability', frac, T(L, `The probability is ${txt}.`, `Olasılık ${txt}.`), [T(L, `Two dice have 36 equally likely outcomes.`, 'İki zarın 36 eşit olasılıklı sonucu vardır.'), T(L, `Sum ${k}: ${ways.length} outcomes (${ways.join(', ')}).`, `Toplam ${k}: ${ways.length} sonuç (${ways.join(', ')}).`)], 0.93);
    }
    m = s.match(/\bat least (?:one|1)\s+(?:a\s+)?(\d)\b|\bat least (?:one|1)\b.*\b(?:showing|shows|rolls?|lands?)\s+(?:a\s+)?(\d)\b|\ben az (?:bir|1)\w*\s+(?:zar\w*\s+)?(\d)\b|\ben az (?:bir|1)\b.*\b(\d)\s+gel/);
    const f = m && +(m[1] ?? m[2] ?? m[3] ?? m[4]);
    if (f >= 1 && f <= 6) {
      const { text: txt, frac } = ratioText(11, 36, L);
      return out('probability', frac, T(L, `The probability of at least one ${f} is ${txt}.`, `En az bir ${f} gelme olasılığı ${txt}.`), [T(L, `No ${f} on either die: 5 × 5 = 25 of 36.`, `Hiçbirinde ${f} gelmemesi: 5 × 5 = 25 / 36.`), T(L, `At least one ${f}: 36 − 25 = 11 of 36.`, `En az bir ${f}: 36 − 25 = 11 / 36.`)], 0.93);
    }
    return null;
  }
  // one die
  if (/\b(?:a|one|1|bir)\s+(?:fair\s+)?(?:die|dice|zar)\b|\bzar\b/.test(s) && !/\b(?:two|2|iki|three|3|uc)\b.*\b(?:dice|zar)/.test(s)) {
    let fav = null, label = '';
    const gt = s.match(/\b(?:greater|more|higher|larger|bigger) than (\d)\b|\b(\d)\s*'?\s*(?:den|dan)\s+buyuk\b/);
    const lt = s.match(/\b(?:less|fewer|smaller|lower) than (\d)\b|\b(\d)\s*'?\s*(?:den|dan)\s+kucuk\b/);
    const eq = s.match(/\b(?:rolling|roll|getting|get|showing|shows?|lands? on|gelme|atma)\s+(?:an?\s+)?(?:a\s+)?(\d)\b|\b(\d)\s+gelme\b|\b(\d)\s+gelmesi\b/);
    if (gt) { const k = +(gt[1] ?? gt[2]); fav = 6 - k; label = `> ${k}`; }
    else if (lt) { const k = +(lt[1] ?? lt[2]); fav = k - 1; label = `< ${k}`; }
    else if (/\beven\b|\bcift\b/.test(s)) { fav = 3; label = T(L, 'even', 'çift'); }
    else if (/\bodd\b|\btek\b/.test(s)) { fav = 3; label = T(L, 'odd', 'tek'); }
    else if (/\bprime\b|\basal\b/.test(s)) { fav = 3; label = T(L, 'prime (2, 3, 5)', 'asal (2, 3, 5)'); }
    else if (eq && +(eq[1] ?? eq[2] ?? eq[3]) >= 1 && +(eq[1] ?? eq[2] ?? eq[3]) <= 6) { fav = 1; label = String(eq[1] ?? eq[2] ?? eq[3]); }
    if (fav === null || fav < 0 || fav > 6) return null;
    const { text: txt, frac } = ratioText(fav, 6, L);
    return out('probability', frac, T(L, `The probability is ${txt}.`, `Olasılık ${txt}.`), [T(L, `A die has 6 equally likely faces; ${fav} are ${label}.`, `Bir zarın 6 eşit olasılıklı yüzü var; ${fav} tanesi ${label}.`)], 0.92);
  }
  // fair coin flips
  const flip = s.match(/\b(\d{1,3})\s+(?:fair\s+)?(?:coin\s+)?(?:flips?|tosses|times)\b|\bflip\w*\s+(?:a\s+)?(?:fair\s+)?coin\s+(\d{1,3})\s+times\b|\b(\d{1,3})\s+(?:kez|defa|kere)\s+(?:bir\s+)?(?:para|yazi)/);
  if (flip && /\bheads?\b|\btails?\b|\byazi\b|\btura\b/.test(s)) {
    const n = +(flip[1] ?? flip[2] ?? flip[3]);
    const km = s.match(/\b(exactly|at least|at most|en az|en fazla|tam)?\s*(\d{1,3})\s+(?:heads?|tails?|yazi|tura)\b/);
    if (!km || n < 1 || n > 60) return null;
    const k = +km[2];
    if (k > n) return out('probability', '0', T(L, 'The probability is 0.', 'Olasılık 0.'), [], 0.95);
    const kind = km[1] ?? 'exactly';
    let ways = 0n;
    const lo = /at least|en az/.test(kind) ? k : /at most|en fazla/.test(kind) ? 0 : k;
    const hi = /at least|en az/.test(kind) ? n : /at most|en fazla/.test(kind) ? k : k;
    for (let j = lo; j <= hi; j++) ways += choose(n, j);
    const total = 2n ** BigInt(n);
    const g = bgcd(ways, total);
    const [a, b] = [ways / g, total / g];
    const exact = A.decimalOf(A.Q(a, b), 14) !== null;
    const pct = Number(ways) / Number(total);
    const txt = `${a === 0n ? '0' : a === b ? '1' : `${a}/${b}`} ${exact ? '=' : '≈'} ${fmt(pct, L, 4)}`;
    return out('probability', `${a}/${b}`, T(L, `The probability is ${txt}.`, `Olasılık ${txt}.`),
      [T(L, `${n} flips have 2^${n} = ${total} equally likely outcomes.`, `${n} atışın 2^${n} = ${total} eşit olasılıklı sonucu vardır.`), `${lo === hi ? `C(${n},${k})` : `Σ C(${n},j), j = ${lo}…${hi}`} = ${ways}`], 0.93);
  }
  return null;
}
const bgcd = (a, b) => { while (b) [a, b] = [b, a % b]; return a; };
function choose(n, k) {
  if (k < 0 || k > n) return 0n;
  k = Math.min(k, n - k);
  let r = 1n;
  for (let i = 1; i <= k; i++) r = (r * BigInt(n - k + i)) / BigInt(i);
  return r;
}
function permute(n, k) {
  let r = 1n;
  for (let i = 0; i < k; i++) r *= BigInt(n - i);
  return r;
}
const factorial = (n) => permute(n, n);

function counting(ctx, s, L) {
  const t = ctx.t;
  let m;
  // explicit C(n,k) / P(n,k) / "n choose k"
  if ((m = s.match(/\b(\d{1,3})\s+choose\s+(\d{1,3})\b/)) || (m = s.match(/\bc\s*\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)/))) {
    const [n, k] = [+m[1], +m[2]];
    if (n > 200 || k > n) return null;
    return out('counting', String(choose(n, k)), `C(${n}, ${k}) = ${choose(n, k)}`, [`${n}! ÷ (${k}! × ${n - k}!) = ${choose(n, k)}`], 1);
  }
  if ((m = s.match(/\bp\s*\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)/))) {
    const [n, k] = [+m[1], +m[2]];
    if (n > 200 || k > n) return null;
    return out('counting', String(permute(n, k)), `P(${n}, ${k}) = ${permute(n, k)}`, [`${n}! ÷ ${n - k}! = ${permute(n, k)}`], 1);
  }
  // handshakes
  if (/\bhandshake\w*|\bhand shake\w*|\bel sikis\w*|\bel sik\w*/.test(s)) {
    const nm = s.match(/\b(\d{1,4})\b/);
    if (!nm || [...s.matchAll(/\b\d+\b/g)].length !== 1) return null;
    const n = +nm[1];
    if (n < 2 || n > 500 || !/\b(?:people|persons?|guests?|friends?|students?|delegates|members|players|kisi\w*|ogrenci\w*|arkadas\w*)\b/.test(s)) return null;
    const r = (n * (n - 1)) / 2;
    return out('counting', String(r), T(L, `There are ${r} handshakes.`, `${r} el sıkışma olur.`), [`C(${n}, 2) = ${n} × ${n - 1} ÷ 2 = ${r}`], 0.95);
  }
  // letters of a word
  if (/\bletters?\b|\bharf\w*/.test(s) && /\barrang\w*|\bpermut\w*|\bways\b|\bdiz\w*|\bkac farkli\b|\bsirala\w*|\bfarkli\b/.test(s)) {
    const wm = t.match(/(?:letters (?:of|in)\s+(?:the\s+)?(?:word\s+)?|\bword\s+)["'“]?([\p{L}]{2,15})["'”]?/iu) || t.match(/["'“]([\p{L}]{2,15})["'”]/u) || t.match(/([\p{L}]{2,15})\s+kelimesi\w*/iu);
    if (!wm) return null;
    const word = wm[1].toLocaleLowerCase(L === 'tr' ? 'tr' : 'en');
    if (/^(?:the|a|an|of|word|letters|all|its|their)$/.test(word)) return null;
    const counts = new Map();
    for (const c of word) counts.set(c, (counts.get(c) ?? 0) + 1);
    let r = factorial(word.length);
    const dens = [];
    for (const v of counts.values()) { r /= factorial(v); if (v > 1) dens.push(`${v}!`); }
    const upper = wm[1].toLocaleUpperCase(L === 'tr' ? 'tr' : 'en');
    return out('counting', String(r), T(L, `The letters of ${upper} can be arranged in ${r} ways.`, `${upper} kelimesinin harfleri ${r} farklı şekilde sıralanabilir.`),
      [`${word.length}!${dens.length ? ` ÷ (${dens.join(' × ')})` : ''} = ${r}`], 0.93);
  }
  // choose k of n (committee, team) and arrange k of n
  const nums = [...s.matchAll(/\b\d+\b/g)].map((x) => +x[0]);
  if (nums.length === 2 && /\bhow many ways\b|\bhow many (?:different |distinct )?(?:committees|teams|groups|combinations|selections|choices|ways)\b|\bkac farkli\b|\bkac (?:sekilde|yolla|degisik)/.test(s)) {
    const [a, b] = nums;
    const hi = Math.max(a, b), lo = Math.min(a, b);
    if (hi > 200 || lo < 1 || hi === lo) return null;
    const fromN = s.match(/\b(?:from|out of|among|of)\s+(\d+)\b|\b(\d+)\s*(?:kisiden|kisi arasindan|ogrenciden|cocuktan|arasindan|\w+den|\w+dan)\b/);
    const n = fromN ? +(fromN[1] ?? fromN[2]) : hi, k = n === hi ? lo : hi;
    if (n !== hi) return null;
    const ordered = /\b(?:order matters|in order|arrange\w*|ranking|ranked|podium|president|captain|seat\w*|line up|sirala\w*|dizil\w*|sirayla|baskan|kaptan)\b/.test(s);
    const choosing = /\bchoose|\bselect\w*|\bpick\w*|\bcommittee\b|\bteam\b|\bgroup\b|\bsecil\w*|\bsec\w*|\bkomite\b|\btakim\b|\bkurul\b/.test(s);
    if (ordered === choosing) return null;
    const r = ordered ? permute(n, k) : choose(n, k);
    return out('counting', String(r), T(L, `There are ${r} ways.`, `${r} farklı şekilde olur.`), [ordered ? `P(${n}, ${k}) = ${n}! ÷ ${n - k}! = ${r}` : `C(${n}, ${k}) = ${n}! ÷ (${k}! × ${n - k}!) = ${r}`], 0.9);
  }
  // n people in a row / around a table
  if (nums.length === 1 && /\bhow many ways\b|\bkac farkli\b|\bkac sekilde\b/.test(s) && /\b(?:line up|queue|sit|seated|arranged?|stand|row|in a line|sirala\w*|dizil\w*|otur\w*)\b/.test(s) && !/\bletters?\b/.test(s)) {
    const n = nums[0];
    if (n < 1 || n > 100) return null;
    const round = /\bround table|\bcircular|\baround a\b|\bdaire\w*|\byuvarlak\b/.test(s);
    const r = round ? factorial(n - 1) : factorial(n);
    return out('counting', String(r), T(L, `There are ${r} ways.`, `${r} farklı şekilde olur.`), [round ? `(${n} − 1)! = ${r}` : `${n}! = ${r}`], 0.9);
  }
  return null;
}

function consecutive(s, L) {
  const countRe = /\b(\d{1,3})\s+consecutive\s+(even\s+|odd\s+)?(?:whole\s+)?(?:integers?|numbers?)\b|\bardisik\s+(\d{1,3})\s+(cift\s+|tek\s+)?(?:tam\s+)?(?:sayi|tamsayi)\w*|\b(\d{1,3})\s+ardisik\s+(cift\s+|tek\s+)?(?:tam\s+)?(?:sayi|tamsayi)\w*/;
  const m = s.match(countRe);
  if (!m) return null;
  const k = +(m[1] ?? m[3] ?? m[5]);
  const kindWord = (m[2] ?? m[4] ?? m[6] ?? '').trim();
  // the count is bound by its own phrase; the total is the one number left over
  const left = [...s.replace(m[0], ' ').matchAll(/\b\d+(?:[.,]\d+)?\b/g)];
  if (left.length !== 1 || /[.,]/.test(left[0][0]) || !/\b(?:sum|total|adds? up|add up|toplam\w*|eder|ediyor|olan)\b/.test(s)) return null;
  const total = +left[0][0];
  if (k < 2 || k > 100 || !(total <= MAX_N)) return null;
  const step = kindWord ? 2 : 1;
  const offset = step * ((k * (k - 1)) / 2);
  const base = total - offset;
  const eq = `${k}x + ${offset} = ${total}`;
  const first = T(L, `Let the first be x: ${eq}.`, `İlk sayı x olsun: ${eq}.`);
  if (base % k !== 0) return out('sequence', T(L, 'None', 'Yok'), T(L, `No ${kindWord ? kindWord + ' ' : ''}integers fit: the first number would be ${trim(base / k, 3)}.`, `Böyle sayılar yok: ilk sayı ${trim(base / k, 3).replace('.', ',')} çıkar.`), [first, `x = ${trim(base / k, 3)}`], 0.9);
  const x = base / k;
  const odd = /^(?:odd|tek)/.test(kindWord), even = /^(?:even|cift)/.test(kindWord);
  if ((odd && Math.abs(x) % 2 !== 1) || (even && x % 2 !== 0)) return out('sequence', T(L, 'None', 'Yok'), T(L, `No consecutive ${kindWord} integers fit.`, `Böyle ardışık ${kindWord} sayılar yok.`), [first, `x = ${x}`], 0.9);
  const list = Array.from({ length: k }, (_, i) => x + i * step);
  const ask = s.replace(m[0], ' ');
  const which = /\bmiddle\b|\bortadaki\b|\borta\b/.test(ask) ? 'middle' : /\b(?:largest|greatest|biggest|last)\b|\ben buyuk\b|\bson\b/.test(ask) ? 'last' : /\b(?:smallest|least|first)\b|\ben kucuk\b|\bilk\b/.test(ask) ? 'first' : null;
  const solveStep = `x = (${total} − ${offset}) ÷ ${k} = ${x}`;
  const noun = kindWord ? T(L, `${kindWord} integer`, `${/^(?:even|cift)/.test(kindWord) ? 'çift' : 'tek'} sayı`) : T(L, 'integer', 'sayı');
  const listLine = list.join(' + ') + ` = ${total}`;
  if (which) {
    if (which === 'middle' && k % 2 === 0) return null;
    const v = which === 'middle' ? list[(k - 1) / 2] : which === 'last' ? list[k - 1] : list[0];
    const nameEn = { middle: 'middle', last: 'largest', first: 'smallest' }[which], nameTr = { middle: 'ortadaki', last: 'en büyük', first: 'en küçük' }[which];
    return out('sequence', String(v), T(L, `The ${nameEn} ${noun} is ${v}.`, `${nameTr[0].toUpperCase()}${nameTr.slice(1)} ${noun} ${v}.`), [first, solveStep, `${listLine}`, T(L, `So the ${nameEn} ${noun} is ${v}.`, `Yani ${nameTr} ${noun} ${v}.`)], 0.93);
  }
  return out('sequence', list.join(', '), T(L, `The numbers are ${list.join(', ')}.`, `Sayılar ${list.join(', ')}.`), [first, solveStep, listLine, T(L, `So the numbers are ${list.join(', ')}.`, `Yani sayılar ${list.join(', ')}.`)], 0.93);
}

function pigeonhole(s, L) {
  if (!/\bguarantee\w*|\bcertain\w*|\bsure\b|\bgaranti\w*|\bmutlaka\b|\bkesin\w*/.test(s)) return null;
  const cm = s.match(/\b(\d{1,3})\s+(?:different\s+)?(?:colou?rs?|renk\w*)/);
  if (!cm || !/\b(?:socks?|balls?|marbles?|cards?|gloves?|shirts?|colou?r\w*|corap\w*|top\w*|bilye\w*|eldiven\w*)\b/.test(s)) return null;
  const c = +cm[1];
  if (c < 1 || c > 1000) return null;
  const km = s.match(/\b(\d{1,2})\s+(?:of\s+)?(?:the\s+)?same\s+colou?r\b|\b(\d{1,2})\s+(?:tane\s+)?ayni\s+renk\w*/);
  const k = km ? +(km[1] ?? km[2]) : /\bpair\b|\bcift\b|\bmatching\b|\bayni\b|\bsame\b/.test(s) ? 2 : 0;
  if (k < 2 || [...s.matchAll(/\b\d+\b/g)].length > 2 || (km && [...s.matchAll(/\b\d+\b/g)].length !== 2)) return null;
  const r = c * (k - 1) + 1;
  return out('pigeonhole', String(r), T(L, `You must take ${r}.`, `${r} tane çekmelisin.`),
    [T(L, `Worst case: ${k - 1} of each of the ${c} colours without a ${k === 2 ? 'pair' : `set of ${k}`} = ${c * (k - 1)}.`, `En kötü durumda ${c} rengin her birinden ${k - 1} tane çekilir = ${c * (k - 1)}.`), T(L, `One more makes ${r}.`, `Bir tane daha çekince ${r} olur.`)], 0.92);
}

function twoSets(s, L) {
  if (!/\bboth\b|\bikisini de\b|\bikisi de\b|\bhem\b/.test(s)) return null;
  if (/\bonly\b|\bsadece\b|\byalniz\b|\bexactly\b/.test(s)) return null;
  const nm = [...s.matchAll(/\b\d+\b/g)];
  if (nm.length < 3 || nm.length > 4) return null;
  const bothRe = s.match(/\b(\d+)\s+(?:\w+\s+){0,3}?(?:both|ikisini de|ikisi de)\b|\bboth\s+(?:\w+\s+){0,2}?(\d+)\b/);
  if (!bothRe) return null;
  const both = +(bothRe[1] ?? bothRe[2]);
  const bothIdx = bothRe[1] !== undefined ? bothRe.index : s.indexOf(bothRe[2], bothRe.index);
  const others = nm.filter((m) => !(m.index === bothIdx || (bothRe[2] !== undefined && m.index + 0 === s.indexOf(bothRe[2], bothRe.index)))).map((m) => +m[0]);
  if (others.length !== nm.length - 1) return null;
  const asksNeither = /\bneither\b|\bnone\b|\bno one\b|\bnobody\b|\bhicbir\w*|\bhic kimse\b|\bhicbiri\b/.test(s);
  const asksUnion = /\bat least one\b|\beither\b|\bin total\b|\bhow many (?:students|people|children|kids|members|persons) (?:like|play|speak|have|own|study|read|watch|attend)\w*\b|\ben az\b|\btoplam\b|\bkac kisi\b/.test(s);
  let a, b, total = null;
  if (others.length === 3) {
    total = Math.max(...others);
    const rest = [...others];
    rest.splice(rest.indexOf(total), 1);
    [a, b] = rest;
  } else [a, b] = others;
  if (a === undefined || b === undefined || both > Math.min(a, b)) return null;
  const union = a + b - both;
  if (total !== null && (union > total || !asksNeither && !asksUnion)) return null;
  if (asksNeither) {
    if (total === null) return null;
    return out('sets', String(total - union), T(L, `${total - union} are in neither group.`, `${total - union} kişi hiçbirinde yok.`), [`${a} + ${b} − ${both} = ${union}`, `${total} − ${union} = ${total - union}`], 0.92);
  }
  if (!asksUnion && total === null) return null;
  return out('sets', String(union), T(L, `${union} are in at least one group.`, `${union} kişi en az birinde yer alır.`), [`|A ∪ B| = ${a} + ${b} − ${both} = ${union}`], 0.92);
}

export { num, fmt, cash, out, currencyOf, nearInt };

const FAMILIES = [
  (ctx, s, L) => sharing(s, L), (ctx, s, L) => itemsLeft(s, L, currencyOf(ctx.t)), (ctx, s, L) => speedDistanceTime(s, L), neededAverage,
  percentOfTR, percentChange, interest, percentWork, unitPrice, (ctx, s, L) => ages(s, L), workRate, (ctx, s, L) => ballProbability(s, L),
  diceAndCoins, counting, (ctx, s, L) => consecutive(s, L), (ctx, s, L) => pigeonhole(s, L), (ctx, s, L) => twoSets(s, L),
];

export function problemSolver(ctx) {
  const s = ctx.w0.replace(/\s+/g, ' ');
  if (!/\d|\b(?:die|dice|zar|coin|handshake\w*|letters?|harf\w*)\b/.test(s)) return null;
  for (const family of FAMILIES) {
    const r = family(ctx, s, ctx.L);
    if (r) return r;
  }
  return null;
}

// ---------------------------------------------------------------- logic

const ADJ = {
  tall: ['height', 1], taller: ['height', 1], tallest: ['height', 1], short: ['height', -1], shorter: ['height', -1], shortest: ['height', -1],
  old: ['age', 1], older: ['age', 1], oldest: ['age', 1], young: ['age', -1], younger: ['age', -1], youngest: ['age', -1],
  fast: ['speed', 1], faster: ['speed', 1], fastest: ['speed', 1], slow: ['speed', -1], slower: ['speed', -1], slowest: ['speed', -1],
  heavy: ['weight', 1], heavier: ['weight', 1], heaviest: ['weight', 1], light: ['weight', -1], lighter: ['weight', -1], lightest: ['weight', -1],
  big: ['size', 1], bigger: ['size', 1], biggest: ['size', 1], large: ['size', 1], larger: ['size', 1], largest: ['size', 1], small: ['size', -1], smaller: ['size', -1], smallest: ['size', -1],
  rich: ['wealth', 1], richer: ['wealth', 1], richest: ['wealth', 1], poor: ['wealth', -1], poorer: ['wealth', -1], poorest: ['wealth', -1],
  strong: ['strength', 1], stronger: ['strength', 1], strongest: ['strength', 1], weak: ['strength', -1], weaker: ['strength', -1], weakest: ['strength', -1],
  long: ['length', 1], longer: ['length', 1], longest: ['length', 1],
  smart: ['intelligence', 1], smarter: ['intelligence', 1], smartest: ['intelligence', 1],
  // Turkish (folded, comparative marked by "daha", superlative by "en")
  uzun: ['height', 1], kisa: ['height', -1], yasli: ['age', 1], genc: ['age', -1], hizli: ['speed', 1], yavas: ['speed', -1], agir: ['weight', 1], hafif: ['weight', -1],
  buyuk: ['size', 1], kucuk: ['size', -1], zengin: ['wealth', 1], fakir: ['wealth', -1], guclu: ['strength', 1], zayif: ['strength', -1], akilli: ['intelligence', 1],
};
const SUPERLATIVES_EN = /\b(tallest|shortest|oldest|youngest|fastest|slowest|heaviest|lightest|biggest|smallest|largest|richest|poorest|strongest|weakest|longest|smartest)\b/;
const NAME = String.raw`[\p{Lu}][\p{L}]*`;

function ordering(ctx, L) {
  const t = ctx.t;
  const pairs = [];
  let dim = null;
  const note = (hi, lo, d) => {
    if (dim && dim !== d) return false;
    dim = d;
    pairs.push([hi, lo]);
    return true;
  };
  const sentencesOf = t.split(/(?<=[.?!])\s+/);
  const isQ = (x) => /\?\s*$/.test(x);
  const body = sentencesOf.filter((x) => !isQ(x)).join(' ');
  const questions = sentencesOf.filter(isQ);
  if (questions.length !== 1) return null;
  const names = new Set();
  const nameKey = (x) => x.toLocaleLowerCase(L === 'tr' ? 'tr' : 'en');
  if (L === 'en') {
    const re = new RegExp(String.raw`(${NAME})\s+(?:is|was|are)\s+(?:much |a lot |slightly )?(\w+?)\s+than\s+(${NAME})`, 'gu');
    for (const m of body.matchAll(re)) {
      const adj = ADJ[m[2].toLowerCase()];
      if (!adj) return null;
      const [a, b] = [nameKey(m[1]), nameKey(m[3])];
      names.add(a); names.add(b);
      if (!note(adj[1] > 0 ? a : b, adj[1] > 0 ? b : a, adj[0])) return null;
    }
  } else {
    const re = new RegExp(String.raw`(${NAME})[,\s]+(${NAME})['’](?:den|dan|ten|tan)\s+daha\s+(\p{L}+)`, 'gu');
    for (const m of body.matchAll(re)) {
      const adj = ADJ[m[3].toLocaleLowerCase('tr').replace(/(?:dir|dur|tir|tur|dır|dür|tır|tür)$/, '').normalize('NFD').replace(/\p{M}/gu, '').replace(/ı/g, 'i')];
      if (!adj) return null;
      const [a, b] = [nameKey(m[1]), nameKey(m[2])];
      names.add(a); names.add(b);
      if (!note(adj[1] > 0 ? a : b, adj[1] > 0 ? b : a, adj[0])) return null;
    }
  }
  if (pairs.length < 2 || names.size < 3 || names.size > 8) return null;
  const outranks = new Map([...names].map((n) => [n, new Set()]));
  for (const [hi, lo] of pairs) outranks.get(hi).add(lo);
  // transitive closure
  for (const k of names) for (const i of names) if (outranks.get(i).has(k)) for (const j of names) if (outranks.get(k).has(j)) outranks.get(i).add(j);
  for (const n of names) if (outranks.get(n).has(n)) return null; // contradiction
  const display = new Map();
  for (const m of t.matchAll(new RegExp(NAME, 'gu'))) display.set(nameKey(m[0]), m[0]);
  const show = (n) => display.get(n) ?? n;
  const q = questions[0];
  const order = [...names].sort((a, b) => outranks.get(b).size - outranks.get(a).size);
  const fullOrder = order.every((n, i) => outranks.get(n).size === names.size - 1 - i);
  const dimName = { height: ['tallest', 'shortest', 'taller', 'shorter'], age: ['oldest', 'youngest', 'older', 'younger'], speed: ['fastest', 'slowest', 'faster', 'slower'], weight: ['heaviest', 'lightest', 'heavier', 'lighter'],
    size: ['biggest', 'smallest', 'bigger', 'smaller'], wealth: ['richest', 'poorest', 'richer', 'poorer'], strength: ['strongest', 'weakest', 'stronger', 'weaker'], length: ['longest', 'shortest', 'longer', 'shorter'], intelligence: ['smartest', 'least smart', 'smarter', 'less smart'] }[dim];
  const dimTr = { height: ['en uzun', 'en kısa', 'uzun', 'kısa'], age: ['en yaşlı', 'en genç', 'yaşlı', 'genç'], speed: ['en hızlı', 'en yavaş', 'hızlı', 'yavaş'], weight: ['en ağır', 'en hafif', 'ağır', 'hafif'],
    size: ['en büyük', 'en küçük', 'büyük', 'küçük'], wealth: ['en zengin', 'en fakir', 'zengin', 'fakir'], strength: ['en güçlü', 'en zayıf', 'güçlü', 'zayıf'], intelligence: ['en akıllı', 'en az akıllı', 'akıllı', 'daha az akıllı'] }[dim];
  if (!dimName) return null;
  const relSteps = pairs.map(([hi, lo]) => T(L, `${show(hi)} is ${dimName[2]} than ${show(lo)}.`, `${show(hi)}, ${show(lo)}'${/[aıou][^aıeiouöü]*$/i.test(show(lo)) ? 'dan' : 'den'} daha ${dimTr[2]}.`));
  const orderLine = T(L, `Order, ${dimName[0]} first: ${order.map(show).join(' > ')}.`, `Sıralama, ${dimTr[0]} başta: ${order.map(show).join(' > ')}.`);
  const qf = fold(q);
  if (L === 'en') {
    const sup = q.toLowerCase().match(SUPERLATIVES_EN);
    if (sup) {
      const adj = ADJ[sup[1]];
      if (adj[0] !== dim) return null;
      const extreme = adj[1] > 0 ? order.find((n) => outranks.get(n).size === names.size - 1) : order.find((n) => [...names].every((o) => o === n || outranks.get(o).has(n)));
      if (!extreme) return null;
      return out('order', show(extreme), T(L, `${show(extreme)} is the ${sup[1]}.`, ''), [...relSteps, ...(fullOrder ? [orderLine] : [])], 0.95);
    }
    const yn = q.match(new RegExp(String.raw`(?:[Ii]s|[Aa]re|[Ww]as)\s+(${NAME})\s+(\w+?)\s+than\s+(${NAME})\s*\?`, 'u'));
    if (yn) {
      const adj = ADJ[yn[2].toLowerCase()];
      if (!adj || adj[0] !== dim) return null;
      const [a, b] = [nameKey(yn[1]), nameKey(yn[3])];
      if (!names.has(a) || !names.has(b)) return null;
      const [hi, lo] = adj[1] > 0 ? [a, b] : [b, a];
      if (outranks.get(hi).has(lo)) return out('order', 'Yes', `Yes, ${show(a)} is ${yn[2].toLowerCase()} than ${show(b)}.`, [...relSteps, orderLine], 0.95);
      if (outranks.get(lo).has(hi)) return out('order', 'No', `No, ${show(a)} is not ${yn[2].toLowerCase()} than ${show(b)}.`, [...relSteps, orderLine], 0.95);
      return null;
    }
    return null;
  }
  // Turkish questions
  const sup = qf.match(/\ben\s+(uzun|kisa|yasli|genc|hizli|yavas|agir|hafif|buyuk|kucuk|zengin|fakir|guclu|zayif|akilli)\b/);
  if (sup) {
    const adj = ADJ[sup[1]];
    if (adj[0] !== dim || !/\bkim\b|\bkimdir\b|\bhangisi\b/.test(qf)) return null;
    const extreme = adj[1] > 0 ? order.find((n) => outranks.get(n).size === names.size - 1) : order.find((n) => [...names].every((o) => o === n || outranks.get(o).has(n)));
    if (!extreme) return null;
    const label = adj[1] > 0 ? dimTr[0] : dimTr[1];
    return out('order', show(extreme), `${show(extreme)} ${label}.`, [...relSteps, ...(fullOrder ? [orderLine] : [])], 0.95);
  }
  const yn = q.match(new RegExp(String.raw`(${NAME})[,\s]+(${NAME})['’](?:den|dan|ten|tan)\s+daha\s+(\p{L}+)\s+m[ıiuü]\s*\?`, 'u'));
  if (yn) {
    const adj = ADJ[fold(yn[3])];
    if (!adj || adj[0] !== dim) return null;
    const [a, b] = [nameKey(yn[1]), nameKey(yn[2])];
    if (!names.has(a) || !names.has(b)) return null;
    const [hi, lo] = adj[1] > 0 ? [a, b] : [b, a];
    if (outranks.get(hi).has(lo)) return out('order', 'Evet', `Evet, ${show(a)}, ${show(b)}'${/[aıou][^aıeiouöü]*$/i.test(show(b)) ? 'dan' : 'den'} daha ${yn[3].toLocaleLowerCase('tr')}.`, [...relSteps, orderLine], 0.95);
    if (outranks.get(lo).has(hi)) return out('order', 'Hayır', `Hayır, ${show(a)}, ${show(b)}'${/[aıou][^aıeiouöü]*$/i.test(show(b)) ? 'dan' : 'den'} daha ${yn[3].toLocaleLowerCase('tr')} değil.`, [...relSteps, orderLine], 0.95);
  }
  return null;
}

// ---- syllogisms

const lemmaEN = (w) => w.toLowerCase().trim().replace(/\s+/g, ' ').replace(/(?:ies)$/, 'y').replace(/(?:ches|shes|sses|xes)$/, (m) => m.slice(0, -2)).replace(/([^s])s$/, '$1');
const lemmaTR = (w) => {
  let x = fold(w);
  for (let i = 0; i < 2; i++) x = x.replace(/(?:lar|ler)$/, (m, off) => (off >= 2 ? '' : m)).replace(/(?:dir|dur|tir|tur)$/, (m, off) => (off >= 3 ? '' : m));
  return x;
};

const trCopula = (q) => { const m = q.match(/m([ıiuü])d[ıiuü]r\s*\?$/i); return m ? `d${m[1].toLowerCase()}r` : ''; };
function syllogism(ctx, L) {
  const t = ctx.t;
  const lem = L === 'tr' ? lemmaTR : lemmaEN;
  const all = [], some = [], none = [];
  const parts = t.split(/(?<=[.!?])\s+/);
  const qs = parts.filter((x) => /\?\s*$/.test(x));
  if (qs.length !== 1) return null;
  const q = qs[0];
  const facts = parts.filter((x) => !/\?\s*$/.test(x));
  if (facts.length < 1 || facts.length > 5) return null;
  for (const f of facts) {
    let m;
    const g = f.replace(/[.!]+$/, '').trim();
    if (L === 'en') {
      if ((m = g.match(/^(?:all|every|each)\s+(\p{L}+(?:\s+\p{L}+)?)\s+(?:are|is)\s+(?:a\s+|an\s+)?(\p{L}+(?:\s+\p{L}+)?)$/iu))) all.push([lem(m[1]), lem(m[2])]);
      else if ((m = g.match(/^some\s+(\p{L}+(?:\s+\p{L}+)?)\s+are\s+(\p{L}+(?:\s+\p{L}+)?)$/iu))) some.push([lem(m[1]), lem(m[2])]);
      else if ((m = g.match(/^no\s+(\p{L}+(?:\s+\p{L}+)?)\s+(?:are|is)\s+(?:a\s+|an\s+)?(\p{L}+(?:\s+\p{L}+)?)$/iu))) none.push([lem(m[1]), lem(m[2])]);
      else return null;
    } else if ((m = g.match(/^(?:bütün|butun|her|tüm|tum)\s+(\p{L}+)\s+(\p{L}+)$/iu))) all.push([lem(m[1]), lem(m[2])]);
    else if ((m = g.match(/^(?:bazı|bazi)\s+(\p{L}+)\s+(\p{L}+)$/iu))) some.push([lem(m[1]), lem(m[2])]);
    else if ((m = g.match(/^(?:hiçbir|hicbir)\s+(\p{L}+)\s+(\p{L}+?)(?:\s+değil|\s+degil)?$/iu))) none.push([lem(m[1]), lem(m[2])]);
    else return null;
  }
  let kind, x, y;
  let m;
  if (L === 'en') {
    if ((m = q.match(/^(?:are|is)\s+(all|every|some|any|no)\s+(\p{L}+)\s+(?:a\s+|an\s+)?(\p{L}+(?:\s+\p{L}+)?)\s*\?$/iu))) { kind = m[1].toLowerCase(); x = lem(m[2]); y = lem(m[3]); }
    else if ((m = q.match(/^(?:can we conclude|does it follow) that\s+(all|every|some|no)\s+(\p{L}+)\s+(?:are|is)\s+(\p{L}+(?:\s+\p{L}+)?)\s*\?$/iu))) { kind = m[1].toLowerCase(); x = lem(m[2]); y = lem(m[3]); }
    else return null;
  } else if ((m = q.match(/^(?:bütün|butun|her|tüm|tum|bazı|bazi)\s+(\p{L}+)\s+(\p{L}+?)\s+m[ıiuü](?:dir|dur|tir|tur|dır|dür|tır|tür)?\s*\?$/iu))) {
    kind = /^(?:bazı|bazi)/i.test(q) ? 'some' : 'all'; x = lem(m[1]); y = lem(m[2]);
  } else return null;
  if (kind === 'every') kind = 'all';
  const nodes = new Set([...all, ...some, ...none].flat());
  if (!nodes.has(x) || !nodes.has(y)) return null;
  if (nodes.size > 12) return null;
  // reflexive-transitive closure of "all"
  const sub = new Map([...nodes].map((n) => [n, new Set([n])]));
  for (const [a, b] of all) sub.get(a).add(b);
  for (const k of nodes) for (const i of nodes) if (sub.get(i).has(k)) for (const j of sub.get(k)) sub.get(i).add(j);
  const within = (a, b) => sub.get(a)?.has(b) ?? false;
  const rawQ = q.replace(/\?+$/, '');
  const dispX = L === 'tr' ? rawQ.replace(/^\S+\s+/, '').split(/\s+/)[0] : (rawQ.match(/^(?:are|is|can we conclude that|does it follow that)\s+(?:all|every|some|any|no)\s+(.+?)\s+(?:a\s+|an\s+)?[^\s]+(?:\s+[^\s]+)?$/i)?.[1] ?? x);
  const dispY = L === 'tr' ? rawQ.replace(/\s+m[ıiuü](?:dir|dur|tir|tur|dır|dür|tır|tür)?$/i, '').split(/\s+/).at(-1) : (rawQ.slice(rawQ.toLowerCase().lastIndexOf(dispX.toLowerCase()) + dispX.length).replace(/^\s+(?:are\s+|is\s+)?(?:a\s+|an\s+)?/i, '').trim() || y);
  const chain = (a, b) => {
    // shortest chain a -> ... -> b through "all" edges
    const prev = new Map([[a, null]]);
    const queue = [a];
    while (queue.length) {
      const cur = queue.shift();
      if (cur === b) break;
      for (const [p, c] of all) if (p === cur && !prev.has(c)) { prev.set(c, cur); queue.push(c); }
    }
    if (!prev.has(b)) return null;
    const path = [];
    for (let c = b; c !== null; c = prev.get(c)) path.unshift(c);
    return path;
  };
  const cannot = L === 'tr' ? out('logic', 'Belirsiz', 'Verilenlerden bu sonuca varılamaz.', [], 0.9) : out('logic', 'Cannot tell', 'That does not follow from the statements.', [], 0.9);
  const yes = (txt, steps) => out('logic', T(L, 'Yes', 'Evet'), txt, steps, 0.93);
  const no = (txt, steps) => out('logic', T(L, 'No', 'Hayır'), txt, steps, 0.9);
  if (kind === 'all') {
    if (within(x, y)) {
      const p = chain(x, y) ?? [x, y];
      return yes(T(L, `Yes, all ${dispX} are ${dispY}.`, `Evet, bütün ${dispX} ${dispY}${trCopula(q)}.`), [p.join(' → ')]);
    }
    if (none.some(([a, b]) => (within(x, a) && within(y, b)) || (within(x, b) && within(y, a)))) return no(T(L, `No, no ${dispX} are ${dispY}.`, `Hayır, hiçbir ${dispX} ${dispY} değildir.`), []);
    return cannot;
  }
  if (kind === 'some' || kind === 'any') {
    if (some.some(([a, b]) => (within(a, x) && within(b, y)) || (within(a, y) && within(b, x)))) return yes(T(L, `Yes, some ${dispX} are ${dispY}.`, `Evet, bazı ${dispX} ${dispY}${trCopula(q)}.`), []);
    if (within(x, y)) return cannot;
    if (none.some(([a, b]) => (within(x, a) && within(y, b)) || (within(x, b) && within(y, a)))) return no(T(L, `No, no ${dispX} are ${dispY}.`, `Hayır, hiçbir ${dispX} ${dispY} değildir.`), []);
    return cannot;
  }
  if (kind === 'no') {
    if (none.some(([a, b]) => (within(x, a) && within(y, b)) || (within(x, b) && within(y, a)))) return yes(T(L, `Yes, no ${dispX} are ${dispY}.`, `Evet, hiçbir ${dispX} ${dispY} değildir.`), []);
    if (within(x, y)) return no(T(L, `No, all ${dispX} are ${dispY}.`, `Hayır.`), []);
    return cannot;
  }
  return null;
}

// ---- if/then reasoning

const NEG_RE_SRC = /\b(?:not|never|no|isn't|aren't|doesn't|don't|didn't|wasn't|weren't|cannot|can't|won't|hasn't|haven't)\b|n't\b|\b(?:degil|degildir|yok|olmadi|olmaz|olmayan|olmuyor)\b/i;
const NEG_RE = { test: (x) => NEG_RE_SRC.test(x) || NEG_RE_SRC.test(fold(x)) };
const stem = (w) => w.slice(0, 4);
function coreWords(x) {
  const ws = fold(x).match(/[a-z0-9]+/g) ?? [];
  const drop = new Set(['if', 'then', 'is', 'are', 'was', 'were', 'it', 'the', 'a', 'an', 'did', 'does', 'do', 'will', 'would', 'can', 'could', 'not', 'no', 'never', 'isn', 'aren', 'doesn', 'don', 'didn', 'wasn', 'weren', 'cannot', 'can', 'won', 'hasn', 'haven', 'mi', 'mu', 'degil', 'degildir', 'yok', 'eger', 'ise', 'o', 'bu', 'be', 'been', 'true', 'that', 'so', 'also', 'again', 'yet', 'i', 'we', 'you', 'they', 'he', 'she', 'to', 'of', 'in', 'on', 'there', 'ya']);
  return new Set(ws.filter((w) => !drop.has(w)).map(stem));
}
const overlap = (a, b) => {
  if (!a.size || !b.size) return 0;
  let k = 0;
  for (const w of a) if (b.has(w)) k++;
  return k / Math.min(a.size, b.size);
};

function conditional(ctx, L) {
  const parts = ctx.t.split(/(?<=[.!?])\s+/).map((x) => x.trim()).filter(Boolean);
  const qs = parts.filter((x) => /\?\s*$/.test(x));
  if (qs.length !== 1 || parts.length < 3 || parts.length > 4) return null;
  const rest = parts.filter((x) => !/\?\s*$/.test(x));
  let ante = null, cons = null, ruleIdx = -1;
  rest.forEach((x, i) => {
    const g = x.replace(/[.!]+$/, '');
    let m;
    if (L === 'en' && (m = g.match(/^if\s+(.+?)\s*,?\s+(?:then\s+)?(.+)$/i)) && ruleIdx < 0) {
      const sp = splitIfEn(g);
      if (sp) { ante = sp[0]; cons = sp[1]; ruleIdx = i; }
    } else if (L === 'tr' && ruleIdx < 0 && (m = splitIfTr(g))) { ante = m[0]; cons = m[1]; ruleIdx = i; }
  });
  if (ruleIdx < 0 || rest.length !== 2) return null;
  const fact = rest[1 - ruleIdx].replace(/[.!]+$/, '');
  const question = qs[0].replace(/\?+$/, '');
  const P = coreWords(ante), Q = coreWords(cons);
  const negP = NEG_RE.test(ante), negQ = NEG_RE.test(cons);
  const F = coreWords(fact), negF = NEG_RE.test(fact);
  const G = coreWords(question);
  if (!P.size || !Q.size || !F.size || !G.size) return null;
  // Which half of the rule a clause is about: the better overlap, at least half the words, and clearly better than the other.
  const which = (words) => {
    const [oP, oQ] = [overlap(words, P), overlap(words, Q)];
    if (Math.max(oP, oQ) < 0.5 || oP === oQ) return null;
    return oP > oQ ? 'P' : 'Q';
  };
  const [fSide, gSide] = [which(F), which(G)];
  if (!fSide || !gSide) return null;
  const neg = { P: negP, Q: negQ };
  const truth = { P: null, Q: null };
  if (fSide === 'P') {
    if (negF === negP) { truth.P = true; truth.Q = true; } // modus ponens
    else truth.P = false;
  } else if (negF === negQ) truth.Q = true;
  else { truth.Q = false; truth.P = false; } // modus tollens
  const known = truth[gSide];
  const ruleTxt = T(L, `Rule: if ${ante.replace(/^(?:if|eğer|eger)\s+/i, '')}, then ${cons}.`, `Kural: ${ante} ${cons}.`);
  if (known === null) return out('logic', T(L, 'Cannot tell', 'Belirsiz'), T(L, 'That cannot be concluded from the statements.', 'Verilenlerden bu sonuca varılamaz.'), [ruleTxt], 0.9);
  const asksStatement = NEG_RE.test(question) === neg[gSide];
  const answer = asksStatement ? known : !known;
  const how = fSide === 'P' ? T(L, 'The condition holds, so the result holds.', 'Koşul sağlandığı için sonuç da sağlanır.') : T(L, 'The result does not hold, so the condition cannot hold.', 'Sonuç sağlanmadığı için koşul da sağlanamaz.');
  return out('logic', answer ? T(L, 'Yes', 'Evet') : T(L, 'No', 'Hayır'), answer ? T(L, 'Yes.', 'Evet.') : T(L, 'No.', 'Hayır.'), fSide === gSide ? [ruleTxt] : [ruleTxt, how], 0.92);
}
function splitIfEn(g) {
  const m = g.match(/^if\s+(.+?)\s*,\s*(?:then\s+)?(.+)$/i) || g.match(/^if\s+(.+?)\s+then\s+(.+)$/i);
  if (m) return [m[1], m[2]];
  // "If it rains the ground is wet": split before the second clause subject
  const m2 = g.match(/^if\s+((?:it|the|a|an|i|we|you|they|he|she)\s+\w+(?:\s+\w+)?)\s+((?:the|it|a|an|i|we|you|they|he|she)\s+.+)$/i);
  return m2 ? [m2[1], m2[2]] : null;
}
function splitIfTr(g) {
  const m = g.match(/^(?:eğer|eger)?\s*(.+?(?:rsa|rse|sa|se|ırsa|ursa)\b)\s*,?\s+(.+)$/iu);
  if (!m) return null;
  return [m[1], m[2]];
}

export function logicSolver(ctx) {
  const t = ctx.t;
  if (t.length < 25 || !/\?/.test(t)) return null;
  return syllogism(ctx, ctx.L) ?? ordering(ctx, ctx.L) ?? conditional(ctx, ctx.L);
}
function fold(x) {
  return String(x).toLowerCase().normalize('NFD').replace(/\p{M}/gu, '').replace(/ı/g, 'i');
}
