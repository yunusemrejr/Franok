// Unit conversion: tables, parsing of English and Turkish requests, number reading and formatting.
// Pure logic, no DOM. Units are written as [category, id, factor to the category base, symbol, 'en names', 'tr names'].
// The first name of each list is the display name, the second (English) is its plural; the rest are aliases.

const UNIT_ROWS = [
  ['length', 'mm', 0.001, 'mm', 'millimeter|millimeters|millimetre|millimetres|mm', 'milimetre|mm'],
  ['length', 'cm', 0.01, 'cm', 'centimeter|centimeters|centimetre|centimetres|cm', 'santimetre|santim|cm'],
  ['length', 'm', 1, 'm', 'meter|meters|metre|metres|m', 'metre|mt|m'],
  ['length', 'km', 1000, 'km', 'kilometer|kilometers|kilometre|kilometres|km|kms', 'kilometre|km'],
  ['length', 'in', 0.0254, 'in', 'inch|inches|in', 'inç|in'],
  ['length', 'ft', 0.3048, 'ft', 'foot|feet|ft', 'fit|ayak|ft'],
  ['length', 'yd', 0.9144, 'yd', 'yard|yards|yd', 'yarda|yd'],
  ['length', 'mi', 1609.344, 'mi', 'mile|miles|mi', 'mil|mi'],
  ['mass', 'mg', 1e-6, 'mg', 'milligram|milligrams|mg', 'miligram|mg'],
  ['mass', 'g', 0.001, 'g', 'gram|grams|g|gr', 'gram|gr|g'],
  ['mass', 'kg', 1, 'kg', 'kilogram|kilograms|kilo|kilos|kg|kgs', 'kilogram|kilo|kg'],
  ['mass', 't', 1000, 't', 'tonne|tonnes|ton|tons|t', 'ton|t'],
  ['mass', 'oz', 0.028349523125, 'oz', 'ounce|ounces|oz', 'ons|oz'],
  ['mass', 'lb', 0.45359237, 'lb', 'pound|pounds|lb|lbs', 'libre|pound|lb'],
  ['temperature', 'c', 1, '°C', 'degree celsius|celsius|centigrade|c', 'santigrat|celsius|c'],
  ['temperature', 'f', 1, '°F', 'degree fahrenheit|fahrenheit|f', 'fahrenheit|fahrenhayt|f'],
  ['temperature', 'k', 1, 'K', 'kelvin|kelvins|k', 'kelvin|k'],
  ['time', 'ms', 0.001, 'ms', 'millisecond|milliseconds|msec|ms', 'milisaniye|ms'],
  ['time', 's', 1, 's', 'second|seconds|sec|secs|s', 'saniye|sn|s'],
  ['time', 'min', 60, 'min', 'minute|minutes|min|mins', 'dakika|dk|dak'],
  ['time', 'h', 3600, 'h', 'hour|hours|hr|hrs|h', 'saat|sa|h'],
  ['time', 'd', 86400, 'd', 'day|days|d', 'gün'],
  ['time', 'wk', 604800, 'wk', 'week|weeks|wk|wks', 'hafta|hf'],
  ['time', 'yr', 31557600, 'yr', 'year|years|yr|yrs|y', 'yıl|sene'],
  ['volume', 'ml', 0.001, 'ml', 'milliliter|milliliters|millilitre|millilitres|ml', 'mililitre|ml'],
  ['volume', 'cl', 0.01, 'cl', 'centiliter|centiliters|centilitre|centilitres|cl', 'santilitre|cl'],
  ['volume', 'l', 1, 'L', 'liter|liters|litre|litres|lt|l', 'litre|lt|l'],
  ['volume', 'tsp', 0.00492892159375, 'tsp', 'teaspoon|teaspoons|tsp', 'tsp'],
  ['volume', 'tbsp', 0.01478676478125, 'tbsp', 'tablespoon|tablespoons|tbsp', 'tbsp'],
  ['volume', 'cup', 0.2365882365, 'cup', 'cup|cups', 'cup'],
  ['volume', 'floz', 0.0295735295625, 'fl oz', 'floz|fl.oz', 'floz'],
  ['volume', 'gal', 3.785411784, 'gal', 'gallon|gallons|gal', 'galon|gal'],
  ['area', 'cm2', 1e-4, 'cm²', 'cm2|cm²|cm^2', 'santimetrekare|cm2|cm²'],
  ['area', 'm2', 1, 'm²', 'm2|m²|m^2|sqm', 'metrekare|m2|m²'],
  ['area', 'km2', 1e6, 'km²', 'km2|km²|km^2|sqkm', 'kilometrekare|km2|km²'],
  ['area', 'ha', 1e4, 'ha', 'hectare|hectares|ha', 'hektar|ha'],
  ['area', 'donum', 1000, 'dönüm', 'donum|dunum', 'dönüm'],
  ['area', 'ft2', 0.09290304, 'ft²', 'ft2|ft²|sqft', 'ft2|ft²'],
  ['area', 'ac', 4046.8564224, 'ac', 'acre|acres|ac', 'akre|ac'],
  ['speed', 'mps', 1, 'm/s', 'm/s|mps|meter per second|meters per second', 'm/s|m/sn|mps|metre/saniye'],
  ['speed', 'kmh', 1 / 3.6, 'km/h', 'km/h|kmh|kph|kmph|km/hr', 'km/h|km/sa|kmh|kilometre/saat'],
  ['speed', 'mph', 0.44704, 'mph', 'mph|mi/h', 'mph|mil/saat'],
  ['speed', 'kn', 1852 / 3600, 'kn', 'knot|knots|kn|kt|kts', 'knot|düğüm|kn'],
  ['data', 'bit', 0.125, 'bit', 'bit|bits', 'bit'],
  ['data', 'byte', 1, 'B', 'byte|bytes', 'bayt|byte'],
  ['data', 'kb', 1e3, 'KB', 'kilobyte|kilobytes|kb', 'kilobayt|kilobyte|kb'],
  ['data', 'mb', 1e6, 'MB', 'megabyte|megabytes|mb', 'megabayt|megabyte|mb'],
  ['data', 'gb', 1e9, 'GB', 'gigabyte|gigabytes|gb', 'gigabayt|gigabyte|gb'],
  ['data', 'tb', 1e12, 'TB', 'terabyte|terabytes|tb', 'terabayt|terabyte|tb'],
];

// Fold case and Turkish letters so that "İNÇ", "inç" and "inc" meet. Aliases and input pass through the same function.
export const fold = (s) =>
  String(s).toLowerCase().normalize('NFD').replace(/\p{M}/gu, '').replace(/ı/g, 'i').replace(/\s+/g, ' ').trim();

export const UNITS = {};
export const CATEGORIES = {};
const ALIAS = { en: new Map(), tr: new Map() };

for (const [cat, id, factor, sym, en, tr] of UNIT_ROWS) {
  const names = { en: en.split('|'), tr: tr.split('|') };
  UNITS[id] = { id, cat, factor, sym, names };
  (CATEGORIES[cat] ||= []).push(id);
  for (const lang of ['en', 'tr']) {
    for (const n of names[lang]) {
      const k = fold(n);
      if (!ALIAS[lang].has(k)) ALIAS[lang].set(k, id);
    }
    ALIAS[lang].set(fold(sym.replace(/^°/, '')), ALIAS[lang].get(fold(sym.replace(/^°/, ''))) || id);
  }
}
// Names that are fine in either language (people mix them: "5 km kaç mil", "3 saat to minutes").
for (const [k, id] of ALIAS.tr) if (!ALIAS.en.has(k)) ALIAS.en.set(k, id);
for (const [k, id] of ALIAS.en) if (!ALIAS.tr.has(k)) ALIAS.tr.set(k, id);

const TR_SUFFIX = ['lik', 'luk', 'lari', 'leri', 'nin', 'nun', 'dan', 'den', 'tan', 'ten', 'yi', 'yu', 'ya', 'ye', 'da', 'de', 'ta', 'te', 'si', 'su', 'in', 'un', 'i', 'u', 'a', 'e', 'lar', 'ler'];

// "in" is both a preposition and the inch: it only counts as a unit when it sits right behind a number.
export function findUnit(word, lang = 'en', { allowIn = false } = {}) {
  const w = fold(word.replace(/^°/, '').replace(/[.]+$/, ''));
  if (!w) return null;
  if (w === 'in') return allowIn ? 'in' : null;
  const table = ALIAS[lang === 'tr' ? 'tr' : 'en'];
  if (table.has(w)) return table.get(w);
  if (w.length < 3) return null;
  if (lang === 'tr' || /[a-z]{4,}/.test(w)) {
    for (const suf of TR_SUFFIX) {
      if (w.endsWith(suf) && w.length - suf.length >= 3) {
        const stem = w.slice(0, -suf.length);
        if (table.has(stem)) return table.get(stem);
      }
    }
  }
  if (lang !== 'tr' && w.endsWith('s') && w.length > 3) {
    const stem = w.slice(0, -1);
    if (table.has(stem)) return table.get(stem);
  }
  return null;
}

export const unitSymbol = (id) => UNITS[id].sym;
export function unitName(id, lang, n = 2) {
  const names = UNITS[id].names[lang === 'tr' ? 'tr' : 'en'];
  return lang === 'tr' ? names[0] : n === 1 ? names[0] : names[1] || names[0];
}
export const alternatives = (id) => CATEGORIES[UNITS[id].cat].filter((u) => u !== id);
export const unitFactor = (id) => UNITS[id].factor;

const tidy = (n) => Number(Number(n).toPrecision(12));
const TEMP_TO_K = { c: (v) => v + 273.15, f: (v) => ((v - 32) * 5) / 9 + 273.15, k: (v) => v };
const TEMP_FROM_K = { c: (v) => v - 273.15, f: (v) => ((v - 273.15) * 9) / 5 + 32, k: (v) => v };

export function convert(value, from, to) {
  const a = UNITS[from];
  const b = UNITS[to];
  if (!a || !b || a.cat !== b.cat || !Number.isFinite(value)) return NaN;
  if (a.cat === 'temperature') return tidy(TEMP_FROM_K[to](TEMP_TO_K[from](value)));
  return tidy((value * a.factor) / b.factor);
}

// "1,250.5" (en), "1.250,5" (tr), "2,5", "3.5", "1 250". Returns NaN when it is not one number.
export function parseNumber(raw, lang = 'en') {
  let s = String(raw).replace(/[\s  ]/g, '').replace(/^[−–]/, '-');
  if (!/^-?\d[\d.,]*$/.test(s)) return NaN;
  const neg = s.startsWith('-');
  if (neg) s = s.slice(1);
  const thousand = lang === 'tr' ? '.' : ',';
  let out;
  if (s.includes('.') && s.includes(',')) {
    // the separator that comes last is the decimal mark
    const dec = s.lastIndexOf('.') > s.lastIndexOf(',') ? '.' : ',';
    out = s.split(dec === '.' ? ',' : '.').join('').replace(dec, '.');
  } else if (/[.,]/.test(s)) {
    const sep = s.includes('.') ? '.' : ',';
    const parts = s.split(sep);
    const groups = parts.slice(1).every((p) => p.length === 3);
    // several marks must be thousands; a single one is thousands only in the language's own style with three digits
    if (parts.length > 2) out = groups ? parts.join('') : NaN;
    else out = sep === thousand && groups ? parts.join('') : parts.join('.');
  } else out = s;
  const n = Number(out);
  return Number.isFinite(n) ? (neg ? -n : n) : NaN;
}

export function formatNumber(n, lang = 'en') {
  if (!Number.isFinite(n)) return '-';
  if (n === 0) return '0';
  const abs = Math.abs(n);
  const locale = lang === 'tr' ? 'tr-TR' : 'en-US';
  if (abs >= 1e15 || abs < 1e-6) return new Intl.NumberFormat(locale, { notation: 'scientific', maximumFractionDigits: 4 }).format(n);
  const maximumFractionDigits = abs >= 1000 ? 2 : abs >= 1 ? 4 : abs >= 0.01 ? 6 : 8;
  return new Intl.NumberFormat(locale, { maximumFractionDigits }).format(n);
}

const WORD_NUMBERS = {
  en: { a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, fifteen: 15, twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, half: 0.5 },
  tr: { bir: 1, iki: 2, uc: 3, dort: 4, bes: 5, alti: 6, yedi: 7, sekiz: 8, dokuz: 9, on: 10, onbes: 15, yirmi: 20, otuz: 30, kirk: 40, elli: 50, altmis: 60, yarim: 0.5 },
};

// Splits a message into numbers and words. Number words ("three", "iki") become numbers only in front of a unit.
export function tokenize(text, lang = 'en') {
  const re = /[-−]?\d+(?:[.,]\d+)*|[\p{L}°²³/]+(?:[23](?![\d.,]))?/gu;
  const out = [];
  for (const m of String(text).matchAll(re)) {
    const raw = m[0];
    if (/\d/.test(raw[0]) || (/^[-−]\d/.test(raw))) {
      const v = parseNumber(raw, lang);
      if (Number.isFinite(v)) out.push({ t: 'n', v, raw, at: m.index });
    } else out.push({ t: 'w', raw, f: fold(raw), at: m.index });
  }
  const words = { ...WORD_NUMBERS.en, ...(lang === 'tr' ? WORD_NUMBERS.tr : {}) };
  return out.map((tok, i) => {
    if (tok.t === 'w' && words[tok.f] !== undefined) {
      const next = out[i + 1];
      const nextUnit = next && next.t === 'w' && findUnit(next.raw, lang);
      const isArticle = tok.f === 'a' || tok.f === 'an';
      if (nextUnit || (tok.f === 'half' && next && ['a', 'an'].includes(next.f))) {
        return { t: 'n', v: words[tok.f], raw: tok.raw, at: tok.at, spoken: true, article: isArticle };
      }
    }
    return tok;
  });
}

// Reads "5 km to miles", "100 F in C", "how many minutes is 3 hours", "3 saat kaç dakika".
const PHRASES = [
  [/\b(?:miles?|mi) per hour\b/gi, 'mph'],
  [/\bkilomet(?:er|re)s? per hour\b/gi, 'kmh'],
  [/\bmet(?:er|re)s? per second\b/gi, 'mps'],
];

export function parse(text, lang = 'en') {
  const tokens = tokenize(PHRASES.reduce((s, [re, to]) => s.replace(re, to), String(text)), lang);
  const unitAt = (i, opts) => (tokens[i] && tokens[i].t === 'w' ? findUnit(tokens[i].raw, lang, opts) : null);
  // A digit number wins over spoken ones ("a" in "a 5 km run").
  const candidates = tokens
    .map((tok, i) => [tok, i])
    .filter(([tok, i]) => tok.t === 'n' && unitAt(i + 1, { allowIn: true }))
    .sort((x, y) => Number(!!x[0].spoken) - Number(!!y[0].spoken) || x[1] - y[1]);
  if (!candidates.length) return null;
  const [num, k] = candidates[0];
  const from = unitAt(k + 1, { allowIn: true });
  const cat = UNITS[from].cat;
  let to = null;
  for (let i = k + 2; i < tokens.length && !to; i++) {
    const u = unitAt(i);
    if (u && u !== from && UNITS[u].cat === cat) to = u;
  }
  for (let i = k - 1; i >= 0 && !to; i--) {
    const u = unitAt(i);
    if (u && u !== from && UNITS[u].cat === cat) to = u;
  }
  if (!to) return null;
  const result = convert(num.v, from, to);
  if (!Number.isFinite(result)) return null;
  return { value: num.v, from, to, result, category: cat };
}

// A duration in seconds from "1 hour 20 min", "90 saniye", "10 dakikalık", "half an hour". 0 when there is none.
export function parseDuration(text, lang = 'en') {
  const tokens = tokenize(text, lang);
  let total = 0;
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i].t !== 'n') continue;
    let j = i + 1;
    if (tokens[i].v === 0.5 && tokens[j] && tokens[j].article) j++; // "half an hour"
    const u = tokens[j] && tokens[j].t === 'w' ? findUnit(tokens[j].raw, lang) : null;
    if (u && UNITS[u].cat === 'time' && tokens[i].v > 0) {
      total += tokens[i].v * UNITS[u].factor;
      i = j;
    }
  }
  return Math.round(total);
}
