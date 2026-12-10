// Text helpers shared by the mind modules: one normal form for matching English and Turkish,
// content words, edit distance, sentence splitting and spelled-out numbers.

const SUPER = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const TYPOGRAPHY = [
  [/[⁰¹²³⁴⁵⁶⁷⁸⁹]+/g, (m) => '^' + [...m].map((c) => SUPER.indexOf(c)).join('')], [/[ˣⁿʸᵗ]/g, (m) => '^' + ({ 'ˣ': 'x', 'ⁿ': 'n', 'ʸ': 'y', 'ᵗ': 't' })[m]], [/[×✕⨯]/g, '*'], [/[÷]/g, '/'], [/[−–—]/g, '-'], [/[′’‘`´]/g, "'"],
  [/[“”„]/g, '"'], [/√/g, 'sqrt '], [/π/g, 'pi'], [/ | /g, ' '], [/…/g, '...'],
];

// Unicode-normalized text with typographic and maths symbols in ASCII form; meaning is unchanged.
export function normalize(text) {
  let s = String(text ?? '');
  for (const [re, to] of TYPOGRAPHY) s = s.replace(re, to);
  return s.normalize('NFKC').replace(/[ \t]+/g, ' ').trim();
}

// Lower case without accents or Turkish dots: the key used whenever two spellings must match.
export const fold = (text) =>
  String(text ?? '').toLowerCase().normalize('NFD').replace(/\p{M}/gu, '').replace(/ı/g, 'i');

export const words = (text) => fold(normalize(text)).match(/[\p{L}\p{N}]+/gu) || [];

const STOP_EN = `a an the of to in on at by for from with about as into over under than then and or but nor so if is are was were be been
being am do does did done have has had having can could will would shall should may might must i me my mine you your yours he him his she
her hers it its we us our they them their this that these those there here what which who whom whose when where why how whats
please tell me give show explain describe let lets just very really also some any all each every much many more most other such
not no yes ok okay hi hello hey thanks thank`.split(/\s+/);
const STOP_TR = `bir bu su o ve veya ile icin gibi kadar daha cok en ne neden nasil nedir neler kim kimdir hangi hangisi kac mi mu mı mü
mudur midir ki de da ama fakat ya ise olan olarak olur oldu var yok ben sen biz siz onlar bana sana beni seni benim senin lutfen soyle
anlat acikla nerede nereye niye ne zaman hem her tum butun bazi baska dir dur`.split(/\s+/);
export const STOP = new Set([...STOP_EN, ...STOP_TR].map(fold));

export const contentWords = (text) => words(text).filter((w) => !STOP.has(w) && (w.length > 1 || /\d/.test(w)));

// A word matches a key when equal, or, for keys of four or more letters, when the word only adds a short
// suffix ("fotosentezde" for "fotosentez", "planets" for "planet").
// The rest must read as an inflection: an English ending or a Turkish suffix (never "rain" + "bow").
const ENDING = /^(?:s|es|'s|ed|d|ing|er|ers|est|ly)$|^[aeıioöuüdtlnysmcçkğrş][a-zçğıöşü]*$/u;
export function termMatch(word, key, maxSuffix = 5) {
  if (word === key) return true;
  return key.length >= 4 && word.startsWith(key) && word.length - key.length <= maxSuffix && ENDING.test(word.slice(key.length));
}

// Optimal string alignment distance, stopping early once it exceeds max.
export function editDistance(a, b, max = Infinity) {
  if (a === b) return 0;
  if (Math.abs(a.length - b.length) > max) return max + 1;
  let prev2 = null, prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const row = [i];
    let best = i;
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let v = Math.min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost);
      if (prev2 && i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) v = Math.min(v, prev2[j - 2] + 1);
      row.push(v);
      if (v < best) best = v;
    }
    if (best > max) return max + 1;
    prev2 = prev;
    prev = row;
  }
  return prev[b.length];
}

// Typo tolerance that grows with word length: none below 4 letters, one edit up to 7, two beyond.
export const fuzzyEqual = (a, b) => {
  if (a === b) return true;
  const n = Math.min(a.length, b.length);
  const allowed = n < 4 ? 0 : n < 8 ? 1 : 2;
  return allowed > 0 && editDistance(a, b, allowed) <= allowed;
};

const ABBREVIATIONS = /(?:\b(?:e\.g|i\.e|etc|vs|dr|mr|mrs|ms|prof|st|no|fig|approx|ca|yy|vb|örn|bkz)|\b[A-Z])\.$/i;

// Splits prose into sentences; decimals, abbreviations and list numbers stay inside their sentence.
export function sentences(text) {
  const out = [];
  let start = 0;
  const s = String(text ?? '');
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === '\n' && s[i + 1] === '\n') { push(i); start = i + 2; i++; continue; }
    if (!'.!?'.includes(c)) continue;
    const next = s[i + 1];
    if (next !== undefined && !/\s/.test(next) && !'"\')'.includes(next)) continue;
    if (c === '.' && ABBREVIATIONS.test(s.slice(Math.max(start, i - 6), i + 1))) continue;
    if (c === '.' && /(^|\n)\s*\d{1,2}$/.test(s.slice(start, i))) continue;
    let end = i + 1;
    while (end < s.length && '"\')'.includes(s[end])) end++;
    push(end);
    start = end;
    i = end - 1;
  }
  push(s.length);
  return out;
  function push(end) {
    const part = s.slice(start, end).trim();
    if (part) out.push(part);
  }
}

const EN_UNITS = { zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11,
  twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19 };
const EN_TENS = { twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 };
const TR_UNITS = { sifir: 0, bir: 1, iki: 2, uc: 3, dort: 4, bes: 5, alti: 6, yedi: 7, sekiz: 8, dokuz: 9 };
const TR_TENS = { on: 10, yirmi: 20, otuz: 30, kirk: 40, elli: 50, altmis: 60, yetmis: 70, seksen: 80, doksan: 90 };
const SCALES = { hundred: 100, thousand: 1e3, million: 1e6, billion: 1e9, yuz: 100, bin: 1e3, milyon: 1e6, milyar: 1e9 };

const valueIn = (w, lang) => (lang !== 'tr' ? EN_UNITS[w] ?? EN_TENS[w] : undefined) ?? (lang !== 'en' ? TR_UNITS[w] ?? TR_TENS[w] : undefined);
const isTens = (w) => EN_TENS[w] !== undefined || TR_TENS[w] !== undefined;

// Replaces runs of spelled-out numbers with digits: "twelve times seven" -> "12 times 7",
// "iki yüz elli" -> "250". A lone "a", "one" or "bir" in front of a noun is left alone.
// The language decides the words: English "on" is not the Turkish ten. Two number words join only as tens and
// units ("twenty one", "yirmi bir") or around a scale word, so "one six" stays two numbers.
export function spelledNumbers(text, lang = guessLanguage(text)) {
  const parts = String(text ?? '').split(/(\s+|-)/);
  const out = [];
  let run = [], total = 0, group = 0, raw = [];
  const flush = () => {
    if (!run.length) return;
    const solo = run.length === 1 && ['one', 'bir'].includes(run[0]);
    out.push(solo ? raw.join('') : String(total + group));
    run = []; raw = []; total = 0; group = 0;
  };
  for (const part of parts) {
    const w = fold(part).replace(/[^a-z]/g, '');
    const isGap = /^(\s+|-)$/.test(part);
    if (isGap) { (run.length ? raw : out).push(part); continue; }
    const v = valueIn(w, lang);
    const scale = (lang === 'en' && ['yuz', 'bin', 'milyon', 'milyar'].includes(w)) || (lang === 'tr' && ['hundred', 'thousand', 'million', 'billion'].includes(w)) ? undefined : SCALES[w];
    if (v !== undefined) {
      const prev = run.at(-1);
      // A unit after a unit, or after tens that already have a unit, starts a new number.
      if (prev !== undefined && SCALES[prev] === undefined && prev !== 'and' && !(isTens(prev) && v < 10 && !isTens(w))) {
        const tail = [];
        while (raw.length && /^(\s+|-)$/.test(raw.at(-1))) tail.unshift(raw.pop());
        flush(); out.push(...tail);
      }
      run.push(w); raw.push(part); group += v; continue;
    }
    if (scale !== undefined && (run.length || ['yuz', 'bin'].includes(w))) {
      run.push(w); raw.push(part);
      const base = group || 1;
      if (scale === 100) group = base * 100;
      else { total += base * scale; group = 0; }
      continue;
    }
    // "and" belongs to a number only after a scale word: "one hundred and five", never "three and five".
    if (w === 'and' && run.length && SCALES[run.at(-1)] !== undefined) { raw.push(part); continue; }
    // Trailing whitespace captured into raw belongs after the number.
    const tail = [];
    while (raw.length && /^(\s+|-)$/.test(raw.at(-1))) tail.unshift(raw.pop());
    flush();
    out.push(...tail, part);
  }
  const tail = [];
  while (raw.length && /^(\s+|-)$/.test(raw.at(-1))) tail.unshift(raw.pop());
  flush();
  out.push(...tail);
  return out.join('');
}

const TR_CHARS = /[ğışçöüĞİŞÇÖÜ]/;
const TR_HINTS = new Set(['ve', 'bir', 'bu', 'ne', 'nasil', 'nedir', 'kac', 'icin', 'ile', 'degil', 'neden', 'hangi', 'mi', 'mu',
  'midir', 'mudur', 'kim', 'nerede', 'yaz', 'anlat', 'acikla', 'hesapla', 'nin', 'nin', 'olan', 'gibi', 'daha', 'cok', 'peki',
  'merhaba', 'selam', 'tesekkurler', 'sagol', 'lutfen', 'baskenti', 'turkiye', 'nedir', 'kimdir', 'hangisi']);
const EN_HINTS = new Set(['the', 'is', 'are', 'what', 'how', 'of', 'and', 'who', 'which', 'why', 'does', 'do', 'can', 'write',
  'explain', 'tell', 'me', 'please', 'you', 'your', 'in', 'to', 'a', 'an', 'it', 'about', 'hello', 'thanks', 'where', 'when']);

// English or Turkish from the letters and the commonest words; null when the text gives no evidence.
export function guessLanguage(text) {
  const t = String(text ?? '');
  const ws = words(t);
  let tr = TR_CHARS.test(t) ? 2 : 0, en = 0;
  for (const w of ws) {
    if (TR_HINTS.has(w)) tr++;
    if (EN_HINTS.has(w)) en++;
  }
  if (tr === en) return null;
  return tr > en ? 'tr' : 'en';
}
