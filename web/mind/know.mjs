// Built-in knowledge lookup for the Franok app layer: countries, elements, the Solar System, works and curated
// facts are answered from tables; concept notes are ranked for the explainer. Pure functions, no DOM, no network.
// A lookup returns null unless the whole question is accounted for by a known pattern and a known entity.

import { normalize, fold, termMatch, fuzzyEqual, STOP, guessLanguage } from './text.mjs';

const TOKEN = /[\p{L}\p{N}]+/gu;

function tokenize(text) {
  const s = normalize(text);
  const raw = [], apos = [];
  for (const m of s.matchAll(TOKEN)) { raw.push(m[0]); apos.push(s[m.index + m[0].length] === "'"); }
  return { raw, toks: raw.map(fold), apos, question: s.includes('?') };
}
const keyOf = (phrase) => (normalize(phrase).match(TOKEN) || []).map(fold).join(' ');

// ---------------------------------------------------------------- Turkish suffixes

const TR_ACCENTS = { â: 'a', á: 'a', à: 'a', ã: 'a', ä: 'a', é: 'e', è: 'e', ê: 'e', ë: 'e', í: 'i', î: 'i', ì: 'i', ï: 'i', ó: 'o', ò: 'o', ô: 'o', õ: 'o', ú: 'u', ù: 'u', û: 'u', ñ: 'n', ʻ: '' };
const LETTER_NAME = { a: 'a', b: 'be', c: 'ce', ç: 'çe', d: 'de', e: 'e', f: 'fe', g: 'ge', h: 'he', ı: 'ı', i: 'i', j: 'je', k: 'ke', l: 'le', m: 'me', n: 'ne', o: 'o', ö: 'ö',
  p: 'pe', q: 'ku', r: 're', s: 'se', ş: 'şe', t: 'te', u: 'u', ü: 'ü', v: 've', w: 've', x: 'iks', y: 'ye', z: 'ze' };
const UNITS = ['sıfır', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz'];
const TENS = ['', 'on', 'yirmi', 'otuz', 'kırk', 'elli', 'altmış', 'yetmiş', 'seksen', 'doksan'];
const H4 = { a: 'ı', ı: 'ı', e: 'i', i: 'i', o: 'u', u: 'u', ö: 'ü', ü: 'ü' };
const TR_VOWELS = 'aeıioöuü';

// The last spoken word of a number: 6 -> "altı", 40 -> "kırk", 100 -> "yüz".
function numberWord(digits) {
  const n = parseInt(digits, 10);
  if (n % 10) return UNITS[n % 10];
  if (n % 100) return TENS[(n % 100) / 10];
  if (n % 1000) return 'yüz';
  return n ? 'bin' : 'sıfır';
}

// How the end of a name sounds, which decides the vowel and the consonant of Turkish suffixes. `pron` is a
// Turkish respelling for names whose spelling misleads (Washington -> Vaşıngtın); `spell` reads letters by name.
function soundOf(word, { spell = false, pron } = {}) {
  let w = String(pron ?? word).trim().split(/[\s-]+/).filter(Boolean).pop() || '';
  w = w.replace(/[^\p{L}\p{N}]+$/u, '');
  if (/^\d+$/.test(w)) w = numberWord(w);
  else if (spell || /^\p{Lu}{2,4}$/u.test(w)) w = LETTER_NAME[w.slice(-1).toLocaleLowerCase('tr')] || w;
  w = w.toLocaleLowerCase('tr').replace(/./gu, (c) => TR_ACCENTS[c] ?? c);
  if (/[^aeıioöuü]y$/.test(w)) w = w.slice(0, -1) + 'i';
  const last = w.slice(-1);
  return { vowel: [...w].reverse().find((c) => TR_VOWELS.includes(c)) || 'e', endsVowel: TR_VOWELS.includes(last), voiceless: 'çfhkpsştx'.includes(last) };
}

// "Fransa" -> "Fransa'nın", "Paris" -> "Paris'in" (apostrophe for proper nouns, none for common nouns).
export function trGenitive(word, { apostrophe = true, pron, spell } = {}) {
  const s = soundOf(word, { pron, spell });
  return `${word}${apostrophe ? "'" : ''}${s.endsVowel ? 'n' : ''}${H4[s.vowel]}n`;
}
// "Paris" -> "Paris'tir", "Roma" -> "Roma'dır", "avro" -> "avrodur".
export function trCopula(word, { apostrophe = true, pron, spell } = {}) {
  const s = soundOf(word, { pron, spell });
  return `${word}${apostrophe ? "'" : ''}${s.voiceless ? 't' : 'd'}${H4[s.vowel]}r`;
}
const upFirst = (s, lang) => (s ? s.charAt(0).toLocaleUpperCase(lang === 'tr' ? 'tr' : 'en') + s.slice(1) : s);
const SOFTENED = { kükürt: 'kükürd' };
const joinList = (list, lang) => (list.length < 2 ? list.join('') : `${list.slice(0, -1).join(', ')} ${lang === 'tr' ? 've' : 'and'} ${list.at(-1)}`);

// Suffix tokens that follow a Turkish name ("Fransa'nın", "Fransanın"): [suffix, stem must end in a vowel?].
const TR_SUFFIXES = [['nin', true], ['nun', true], ['in', false], ['un', false], ['yi', true], ['yu', true], ['i', false], ['u', false], ['ya', true], ['ye', true], ['a', false], ['e', false],
  ['da', null], ['de', null], ['ta', false], ['te', false], ['dan', null], ['den', null], ['tan', false], ['ten', false], ['yla', true], ['yle', true], ['la', false], ['le', false],
  ['daki', null], ['deki', null], ['taki', false], ['teki', false], ['dir', null], ['dur', null], ['tir', false], ['tur', false]];
const TR_POSSESSED = ['nin', 'nun', 'ni', 'nu', 'na', 'ne', 'nda', 'nde', 'ndan', 'nden'];
const SUFFIX_TOKENS = new Set([...TR_SUFFIXES.map((s) => s[0]), ...TR_POSSESSED, 'ki']);
const isVowelChar = (c) => 'aeiou'.includes(c);

function stripTrSuffix(token) {
  const out = [];
  for (let cut = token.length - 1; cut >= Math.max(3, token.length - 4); cut--) {
    const stem = token.slice(0, cut), suffix = token.slice(cut);
    const vowelEnd = isVowelChar(stem.at(-1));
    const rule = TR_SUFFIXES.find((s) => s[0] === suffix);
    const possessed = TR_POSSESSED.includes(suffix) && 'iu'.includes(stem.at(-1));
    if ((rule && (rule[1] === null || rule[1] === vowelEnd)) || possessed) {
      out.push(stem);
      const back = { g: 'k', b: 'p', d: 't' }[stem.at(-1)];
      if (back) out.push(stem.slice(0, -1) + back);
    }
  }
  return out;
}

// ---------------------------------------------------------------- vocabulary of the question grammar

const BASE_EN = ['what', 'whats', 's', 'is', 'are', 'was', 'the', 'a', 'an', 'of', 'in', 'on', 'to', 'for', 'me', 'please', 'tell', 'give', 'show', 'do', 'does', 'did', 'you', 'your', 'can',
  'could', 'would', 'i', 'us', 'we', 'they', 'them', 'it', 'its', 'their', 'there', 'which', 'who', 'whom', 'name', 'called', 'known', 'as', 'about', 'and', 'also', 'thanks', 'thank',
  'now', 'exactly', 'actually', 'really', 'currently', 'today', 'current', 'main', 'official', 'officially', 'city', 'country', 'nation', 'one', 'by', 'that', 'this'];
const BASE_TR = ['ne', 'nedir', 'neresi', 'neresidir', 'nerede', 'neredir', 'hangi', 'hangisi', 'hangisidir', 'kim', 'kimdir', 'mi', 'mu', 'midir', 'mudur', 'bir', 'bu', 'su', 'o', 'ile',
  'icin', 'ki', 'ya', 'peki', 'lutfen', 'soyle', 'soyler', 'misin', 'musun', 'bana', 'ver', 'biliyor', 'acaba', 'resmi', 'ulke', 'ulkenin', 'ulkesi', 'ulkesinin', 'sehir', 'sehri', 'olan',
  'olarak', 'kac', 'kactir', 'nelerdir', 'onun', 'onlarin', 'orada', 'burada', 'bunun', 'sunun', 'adi', 'tarafindan', 'etti', 'edilen', 'eden', 'nin', 'nun'];
const COUNTRY_EN = ['use', 'uses', 'used', 'using', 'speak', 'speaks', 'spoken', 'people', 'located', 'situated', 'lie', 'lies', 'has', 'have', 'with', 'found'];
const COUNTRY_TR = ['kullanir', 'kullanilir', 'kullaniyor', 'kullanilan', 'birimi', 'birim', 'konusulur', 'insanlar', 'bulunur', 'bulunuyor', 'yer', 'alir', 'yeri', 'ulkenin'];
const ELEMENT_FILL = ['element', 'elementi', 'elementin', 'elementinin', 'elementidir', 'chemical', 'kimyasal', 'has', 'have', 'with', 'stand', 'stands', 'for', 'hangi', 'olan', 'number', 'numarasi'];
const BODY_FILL = ['how', 'many', 'much', 'have', 'has', 'kac', 'var', 'vardir', 'sahip', 'planet', 'gezegen', 'type', 'kind'];
const WORK_FILL = ['was', 'is', 'written', 'painted', 'composed'];

const mkSet = (...lists) => new Set(lists.flatMap((l) => [...l]));
const FILL = mkSet(BASE_EN, BASE_TR);
const FILL_COUNTRY = mkSet(FILL, COUNTRY_EN, COUNTRY_TR);
const FILL_ELEMENT = mkSet(FILL, ELEMENT_FILL);
const FILL_BODY = mkSet(FILL, BODY_FILL);
const FILL_WORK = mkSet(FILL, WORK_FILL);
const TR_ONLY = mkSet(BASE_TR.filter((w) => !BASE_EN.includes(w) && !['su', 'o', 'ya', 'ver', 'ile', 'ne'].includes(w)), COUNTRY_TR);
const EN_ONLY = mkSet(BASE_EN.filter((w) => !['a', 'i', 's', 'in', 'on', 'as', 'do', 'to'].includes(w)), COUNTRY_EN);
const COUNTRY_WORDS = new Set(['country', 'nation', 'ulke', 'ulkenin', 'ulkesi', 'ulkesinin']);
const PRONOUNS = new Set(['its', 'it', 'their', 'there', 'that', 'this', 'onun', 'onlarin', 'orada', 'bunun', 'burada', 'sunun', 'oranin', 'buranin']);
const LEADS = [['and', 'what', 'about'], ['what', 'about'], ['how', 'about'], ['and'], ['also'], ['peki'], ['ya']];

// Requests and opinions that must never be answered as a lookup.
const CHAT_CUES = new Set(['write', 'poem', 'poetry', 'story', 'stories', 'essay', 'joke', 'jokes', 'song', 'lyrics', 'imagine', 'pretend', 'roleplay', 'rhyme', 'haiku', 'limerick',
  'translate', 'summarize', 'summarise', 'rewrite', 'draft', 'think', 'thinks', 'opinion', 'favorite', 'favourite', 'recommend', 'prefer', 'should', 'yaz', 'siir', 'hikaye', 'oyku',
  'masal', 'fikra', 'sarki', 'hayal', 'cevir', 'ozetle', 'dusun', 'dusunuyorsun', 'fikir', 'gorus', 'favori', 'tavsiye', 'oner', 'bilmece']);

// token -> [relation, language]
const REL = new Map();
for (const [rel, en, tr] of [
  ['capital', ['capital', 'capitals'], []],
  ['currency', ['currency', 'currencies', 'money'], ['para', 'parasi', 'parasini']],
  ['language', ['language', 'languages', 'tongue', 'speak', 'speaks', 'spoken'], ['dil', 'dili', 'diller', 'dilleri', 'dilini', 'konusulan', 'konusulur', 'konusur', 'konusuyor', 'konusulmaktadir', 'konusuyorlar']],
  ['continent', ['continent', 'continents'], ['kita', 'kitasi', 'kitada', 'kitalar', 'kitasinda']],
  ['where', ['where'], ['nerede', 'nerededir']],
  ['symbol', ['symbol', 'symbols'], ['sembol', 'sembolu', 'semboludur', 'simge', 'simgesi', 'simgeler']],
  ['number', ['atomic', 'number', 'protons', 'proton'], ['numarali', 'numarasi', 'numara', 'atom', 'protonu', 'protonlari']],
  ['moons', ['moons', 'satellites'], ['uydu', 'uydusu', 'uydulari', 'uydular']],
]) { for (const w of en) REL.set(w, [rel, 'en']); for (const w of tr) REL.set(w, [rel, 'tr']); }
const relOf = (t) => REL.get(t) || (t.startsWith('baskent') ? ['capital', 'tr'] : REL.get(t.replace(/(?:dir|dur|tir|tur)$/, '')) || null);
const REL_WORDS = [...REL.keys()].filter((w) => w.length >= 6).concat(['baskenti']);

const CONTINENT_NAME = {
  en: { africa: 'Africa', asia: 'Asia', europe: 'Europe', 'north-america': 'North America', 'south-america': 'South America', oceania: 'Oceania', antarctica: 'Antarctica' },
  tr: { africa: 'Afrika', asia: 'Asya', europe: 'Avrupa', 'north-america': 'Kuzey Amerika', 'south-america': 'Güney Amerika', oceania: 'Okyanusya', antarctica: 'Antarktika' },
};

const WORK_VERB = {};
for (const [cls, words] of Object.entries({
  write: 'wrote written write author writer novelist playwright poet penned yazdi yazmis yazan yazari yazildi yazilmistir yazar',
  paint: 'painted paint painter artist drew cizdi cizen ressami resmetti boyadi cizildi ressam',
  compose: 'composed compose composer besteledi bestecisi besteleyen bestelendi besteci',
  sculpt: 'sculpted sculpt sculptor heykeltrasi heykeltras',
  direct: 'directed direct director yonetti yonetmeni yonetmen yonetildi',
  build: 'built build builder insa',
  design: 'designed design designer architect tasarladi tasarlayan tasarlandi mimari mimar',
  discover: 'discovered discover discoverer kesfetti kesfeden kesfedildi buldu bulan bulundu kesfi',
  invent: 'invented invent inventor icat mucidi mucit',
  develop: 'developed develop developer gelistirdi gelistiren gelistirildi',
  propose: 'proposed propose formulated formulate devised ortaya',
  found: 'founded found founder established kurdu kuran kurucusu kuruldu',
  create: 'created create creator made maker yapti yapan yapildi yaratti',
})) for (const w of words.split(' ')) WORK_VERB[w] = cls;
const ALL_TYPES = ['book', 'play', 'poem', 'painting', 'sculpture', 'music', 'opera', 'film', 'building', 'discovery', 'invention', 'theory', 'law', 'vaccine', 'company'];
const VERB_TYPES = { write: ['book', 'play', 'poem'], paint: ['painting'], compose: ['music', 'opera'], sculpt: ['sculpture'], direct: ['film'], build: ['building'], design: ['building'],
  discover: ['discovery', 'law'], invent: ['invention'], develop: ['theory', 'vaccine', 'invention', 'law'], propose: ['theory', 'law'], found: ['company'], create: ALL_TYPES };
const TYPE_PASSIVE = {
  book: ['written', 'yazılmıştır'], play: ['written', 'yazılmıştır'], poem: ['written', 'yazılmıştır'], painting: ['painted', 'yapılmıştır'], sculpture: ['sculpted', 'yapılmıştır'],
  music: ['composed', 'bestelenmiştir'], opera: ['composed', 'bestelenmiştir'], film: ['directed', 'yönetilmiştir'], building: ['designed', 'tasarlanmıştır'], discovery: ['discovered', 'keşfedilmiştir'],
  invention: ['invented', 'icat edilmiştir'], theory: ['proposed', 'ortaya atılmıştır'], law: ['formulated', 'formüle edilmiştir'], vaccine: ['developed', 'geliştirilmiştir'], company: ['founded', 'kurulmuştur'],
};
const TYPE_DONE = { en: { write: 'wrote' }, tr: {} };

const MODIFIERS = new Set(['no', 'not', 'never', 'nor', 'without', 'except', 'neither', 'least', 'hardly', 'fewest', 'degil', 'olmayan', 'haric', 'disinda', 'hic', 'first', 'second', 'third', 'fourth',
  'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'last', '1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th', '9th', '10th', 'ilk', 'ikinci', 'ucuncu', 'dorduncu', 'besinci',
  'altinci', 'yedinci', 'sekizinci', 'dokuzuncu', 'onuncu', 'son', 'birinci']);
const ADVERBS = new Set(['ruins', 'ruin', 'landmark', 'monument', 'citadel', 'exactly', 'actually', 'really', 'currently', 'known', 'called', 'named', 'word', 'term', 'basically', 'generally', 'usually', 'commonly', 'simply', 'aslinda', 'tam', 'tamamen']);

// ---------------------------------------------------------------- building the knowledge base

export function createKnowledge(tables = {}) {
  const kb = { countries: [], elements: [], bodies: [], works: [], facts: [], notes: [], ents: new Map(), maxN: 1, symbols: new Map(), warnings: [], personWorks: new Map(),
    fuzzyKeys: [], factIndex: new Map(), docs: [], avgLen: 1, vocab: new Set(), entityTokens: new Set() };
  const warn = (msg) => kb.warnings.push(msg);
  const rows = (name, v) => { if (v == null) return []; if (!Array.isArray(v)) { warn(`${name}: not an array`); return []; } return v; };
  const strOf = (v) => (typeof v === 'string' && v.trim() ? v.trim() : null);
  const addEnt = (type, id, phrase, meta = {}) => {
    const key = keyOf(phrase || '');
    if (!key) return;
    const list = kb.ents.get(key) || [];
    const old = list.find((e) => e.type === type && e.id === id);
    if (old) { if (meta.lang && old.lang !== meta.lang) old.lang = 'both'; if (meta.amb === false) old.amb = false; }
    else list.push({ type, id, lang: meta.lang || 'both', amb: !!meta.amb, key });
    kb.ents.set(key, list);
    kb.maxN = Math.max(kb.maxN, key.split(' ').length);
  };

  rows('countries', tables.countries).forEach((c, i) => {
    if (!c?.id || !strOf(c.name?.en) || !strOf(c.name?.tr) || !strOf(c.capital?.en)) return warn(`countries[${i}]: malformed`);
    const idx = kb.countries.push(c) - 1;
    const amb = new Set((c.ambiguous || []).map(keyOf));
    for (const lang of ['en', 'tr']) {
      for (const name of [c.name[lang], ...(c.aliases?.[lang] || [])]) addEnt('country', idx, name, { lang, amb: amb.has(keyOf(name)) });
      for (const name of [c.capital[lang] || c.capital.en, ...(c.capitalAliases?.[lang] || [])]) addEnt('capital', idx, name, { lang });
      for (const o of c.otherCapitals || []) addEnt('capital', idx, o[lang] || o.en, { lang });
    }
    addEnt('capital', idx, c.capital.en, { lang: 'en' });
    // Well-known cities that are not the capital: they let "Is Sydney the capital of Australia?" be answered with a No.
    for (const city of c.cities || []) for (const lang of ['en', 'tr']) addEnt('city', idx, city[lang] || city.en, { lang });
  });
  rows('elements', tables.elements).forEach((e, i) => {
    if (!e?.number || !e.symbol || !strOf(e.name?.en) || !strOf(e.name?.tr)) return warn(`elements[${i}]: malformed`);
    const idx = kb.elements.push(e) - 1;
    kb.symbols.set(e.symbol, idx);
    for (const lang of ['en', 'tr']) for (const name of [e.name[lang], ...(e.aliases?.[lang] || [])]) addEnt('element', idx, name, { lang });
  });
  const space = tables.space || {};
  rows('space.bodies', space.bodies).forEach((b, i) => {
    if (!b?.id || !strOf(b.name?.en) || !strOf(b.name?.tr) || !b.desc) return warn(`space.bodies[${i}]: malformed`);
    const idx = kb.bodies.push(b) - 1;
    for (const lang of ['en', 'tr']) for (const name of [b.name[lang], ...(b.aliases?.[lang] || [])]) addEnt('body', idx, name, { lang });
  });
  rows('works', tables.works).forEach((w, i) => {
    if (!ALL_TYPES.includes(w?.type) || !strOf(w.title?.en) || !strOf(w.by?.en)) return warn(`works[${i}]: malformed`);
    const idx = kb.works.push(w) - 1;
    for (const lang of ['en', 'tr']) {
      const aliases = Array.isArray(w.aliases) ? w.aliases : w.aliases?.[lang] || [];
      for (const name of [w.title[lang] || w.title.en, ...aliases]) addEnt('work', idx, name, { lang });
      const by = w.by[lang] || w.by.en;
      for (const person of by.split(/\s+(?:and|&|ve)\s+|,\s*|;\s*/).map((p) => p.trim()).filter(Boolean)) {
        addEnt('person', person, person, { lang });
        const parts = keyOf(person).split(' ');
        if (parts.length > 1 && parts.at(-1).length >= 4) addEnt('person', person, parts.at(-1), { lang });
        if (!kb.personWorks.has(person)) kb.personWorks.set(person, []);
        if (!kb.personWorks.get(person).includes(idx)) kb.personWorks.get(person).push(idx);
      }
    }
  });
  // A name that points at two different things of one kind (except works, resolved by verb) is dropped.
  for (const [key, list] of kb.ents) {
    const seen = new Map();
    for (const e of list) seen.set(e.type, (seen.get(e.type) || new Set()).add(String(e.id)));
    const kept = list.filter((e) => e.type === 'work' || seen.get(e.type).size === 1);
    if (kept.length) kb.ents.set(key, kept); else kb.ents.delete(key);
  }
  for (const [key, list] of kb.ents) {
    for (const t of key.split(' ')) kb.entityTokens.add(t);
    if (key.length >= 5 && key.length <= 40 && !list.every((e) => e.type === 'work' || e.type === 'person')) kb.fuzzyKeys.push([key, list]);
  }

  buildFactIndex(kb, [...rows('facts', tables.facts), ...rows('space.questions', space.questions)], warn);
  rows('notes', tables.notes).forEach((n, i) => {
    if (!n?.id || !n.terms) return warn(`notes[${i}]: malformed`);
    const terms = [];
    for (const lang of ['en', 'tr']) for (const t of n.terms[lang] || []) { const toks = keyOf(t).split(' ').filter(Boolean); if (toks.length) terms.push({ text: t, toks, lang }); }
    if (terms.length) kb.notes.push({ row: n, terms });
    else warn(`notes[${i}]: no terms`);
  });
  return kb;
}

// ---------------------------------------------------------------- facts: key groups, then BM25 over the question paraphrases

const stem = (t) => {
  let w = t;
  if (w.length > 4 && w.endsWith('s') && !w.endsWith('ss')) w = w.slice(0, -1);
  return w.length > 6 ? w.slice(0, 6) : w;
};
const prefix3 = (t) => t.slice(0, 3);
// Turkish consonant mutation: a key ending in k, p or t (folded: ışık -> isik) also matches its softened form before a
// vowel suffix (isigin, kitabi, rengi), so keys never need spelled-out variants.
const SOFTENED_END = { k: 'g', p: 'b', t: 'd' };
const SOFT_TAIL = /^[aeiu](?:n|m|z|ni|na|ne|nda|nde|ndan|nden|nin|nun|nuz|niz|lar|ler)?$/; // folded Turkish vowel suffixes
// Three-letter Turkish stems (dağ, kan, ses, göl) take the same case suffixes but termMatch only allows them from four letters.
const SHORT_TAIL = /^(?:i|in|a|e|da|de|dan|den|na|ne|ni|nin|si|lar|ler)$/;
function softMatch(word, key) {
  if (termMatch(word, key)) return true;
  if (key.length === 3) return word.startsWith(key) && SHORT_TAIL.test(word.slice(3));
  const soft = key.length >= 4 && SOFTENED_END[key.at(-1)];
  return !!soft && word.startsWith(key.slice(0, -1) + soft) && SOFT_TAIL.test(word.slice(key.length));
}
// A Turkish copula (-dir, -dur, -tir, -tur) on a question word does not make it a content word: kadardır, kaçtır, hangisidir.
const bareOf = (t) => t.replace(/(?:dir|dur|tir|tur)$/, '');
const contentTokens = (toks) => toks.filter((t) => !STOP.has(t) && !(t.length > 6 && STOP.has(bareOf(t))) && (t.length > 1 || /\d/.test(t)));

function classOf(toks) {
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i], n = toks[i + 1];
    if (t === 'how') return n === 'many' || n === 'much' ? 'count' : 'how';
    if (t === 'what' || t === 'whats' || t === 'which' || t === 'hangi' || t === 'hangisi' || t === 'nedir' || t === 'nelerdir') return 'what';
    if (t === 'who' || t === 'whom' || t === 'whose' || t === 'kim' || t === 'kimdir') return 'who';
    if (t === 'where' || t === 'nerede' || t === 'neresi' || t === 'nereye' || t === 'neresidir') return 'where';
    if (t === 'when') return 'when';
    if (t === 'why' || t === 'neden' || t === 'niye') return 'why';
    if (t === 'nasil') return 'how';
    if (t === 'kac' || t === 'kactir') return 'count';
    if (t === 'ne') return n === 'zaman' ? 'when' : n === 'kadar' ? 'count' : 'what';
  }
  if (['is', 'are', 'was', 'were', 'do', 'does', 'did', 'can', 'could', 'will', 'would', 'has', 'have', 'should'].includes(toks[0]) || toks.some((t) => ['mi', 'mu', 'midir', 'mudur'].includes(t))) return 'yn';
  return 'any';
}

function matchPhrase(toks, phraseToks) {
  for (let i = 0; i + phraseToks.length <= toks.length; i++) {
    let ok = true;
    for (let j = 0; j < phraseToks.length; j++) if (!softMatch(toks[i + j], phraseToks[j])) { ok = false; break; }
    if (ok) return true;
  }
  return false;
}

const QUESTION_FILLERS = new Set(['able','person','name','exactly','actually','called','known','yillarda','yasandi','tam','olarak']);

// Verify an independently decoded answer against the subject and qualifiers
// on its reference record. Sharing this vocabulary keeps both paths consistent.
export function supportsFact(entry, text) {
  const { toks } = tokenize(text);
  if (!entry.groups.every(group => group.some(phrase => matchPhrase(toks, phrase)))) return false;
  const kind = classOf(toks);
  if (['yn','why','when','who','how','where','count'].includes(kind) && !entry.classes.has(kind)) return false;
  if (entry.classes.size === 1 && entry.classes.has('yn') && kind !== 'yn') return false;
  if (toks.some(t => (MODIFIERS.has(t) || /\d/.test(t)) && !entry.mods.has(t))) return false;
  // A second entity or a new condition can change the answer even when the
  // generated string exactly matches a record. Require every content word.
  return contentTokens(toks).every(t => QUESTION_FILLERS.has(t) || entry.explained.has(stem(t))
    || [...entry.terms].some(key => softMatch(t, key)));
}

function buildFactIndex(kb, rows, warn) {
  let total = 0;
  kb.langDf = new Map();
  rows.forEach((f, i) => {
    const q = f?.q, keys = f?.keys;
    if (!f?.id || !Array.isArray(keys) || !keys.length || !f.say || !f.a || !q) return warn(`facts[${i}] (${f?.id}): malformed`);
    const groups = keys.map((g) => (Array.isArray(g) ? g : [g]).map((t) => keyOf(t).split(' ').filter(Boolean)).filter((p) => p.length));
    if (groups.some((g) => !g.length)) return warn(`facts[${i}] (${f.id}): empty key group`);
    const entry = { row: f, groups, explained: new Set(), terms: new Set(), mods: new Set(), classes: new Set(), docs: [] };
    const fi = kb.facts.push(entry) - 1;
    for (const g of groups) for (const p of g) {
      for (const t of p) { entry.explained.add(stem(t)); entry.terms.add(t); kb.vocab.add(t); }
      const k = prefix3(p[0]);
      if (!kb.factIndex.has(k)) kb.factIndex.set(k, new Set());
      kb.factIndex.get(k).add(fi);
    }
    for (const lang of ['en', 'tr']) for (const para of q[lang] || []) {
      const toks = tokenize(para).toks;
      for (const t of new Set(toks)) {
        const c = kb.langDf.get(t) || { en: 0, tr: 0 };
        c[lang]++;
        kb.langDf.set(t, c);
      }
      entry.classes.add(classOf(toks));
      for (const t of toks) { entry.mods.add(t); if (!STOP.has(t)) { entry.explained.add(stem(t)); entry.terms.add(t); kb.vocab.add(t); } }
      const stems = contentTokens(toks).map(stem);
      const doc = { fi, lang, stems, len: stems.length, tf: new Map() };
      for (const s of stems) doc.tf.set(s, (doc.tf.get(s) || 0) + 1);
      entry.docs.push(kb.docs.push(doc) - 1);
      total += doc.len;
    }
  });
  kb.avgLen = kb.docs.length ? total / kb.docs.length : 1;
  kb.df = new Map();
  for (const d of kb.docs) for (const s of d.tf.keys()) kb.df.set(s, (kb.df.get(s) || 0) + 1);
}

// Which language a question is in, from how its words are spread over the English and Turkish paraphrases. Names that
// appear in both languages ("Atatürk", "Mahal") say nothing; only common words that lean one way vote, and a clear
// majority of at least two such words earns a boost for that language's paraphrases.
function questionLanguage(kb, toks, fallback) {
  let vote = 0, lean = 0;
  for (const t of new Set(toks)) {
    const c = kb.langDf.get(t);
    if (!c || c.en + c.tr < 5) continue;
    const p = (c.tr - c.en) / (c.tr + c.en);
    const weight = c.en + c.tr >= 20 ? 2 : 1; // a very common word ("hangi", "where") counts double
    if (Math.abs(p) >= 0.6) { vote += weight * Math.sign(p); lean += weight; }
  }
  if (lean >= 2 && vote !== 0) return { lang: vote > 0 ? 'tr' : 'en', boost: Math.abs(vote) >= 2 ? 1.5 : 1.2 };
  return { lang: fallback === 'tr' ? 'tr' : 'en', boost: 1 };
}

function bm25(kb, qStems, doc) {
  let score = 0;
  const N = kb.docs.length;
  for (const s of qStems) {
    const tf = doc.tf.get(s);
    if (!tf) continue;
    const df = kb.df.get(s) || 0;
    const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
    score += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * doc.len / kb.avgLen));
  }
  return score;
}

function correctTokens(kb, toks) {
  let changed = false;
  const out = toks.map((t) => {
    if (t.length < 6 || kb.vocab.has(t) || STOP.has(t) || kb.entityTokens.has(t)) return t;
    const near = [...kb.vocab].filter((v) => Math.abs(v.length - t.length) <= 2 && v[0] === t[0] && fuzzyEqual(t, v));
    if (near.length === 1) { changed = true; return near[0]; }
    return t;
  });
  return changed ? out : null;
}

function factAnswer(kb, tk, lang, repaired = false) {
  const toks = tk.toks;
  if (!kb.facts.length || toks.length < 2) return null;
  const cand = new Set();
  for (const t of toks) for (const fi of kb.factIndex.get(prefix3(t)) || []) cand.add(fi);
  const qStems = contentTokens(toks).map(stem);
  const qClass = classOf(toks);
  const ask = questionLanguage(kb, toks, guessLanguage(tk.raw.join(' ')) || lang);
  const results = [];
  for (const fi of cand) {
    const f = kb.facts[fi];
    if (!f.groups.every((g) => g.some((p) => matchPhrase(toks, p)))) continue;
    if (qClass !== 'any' && !f.classes.has(qClass)) continue;
    if (toks.some((t) => MODIFIERS.has(t) && !f.mods.has(t))) continue;
    // The paraphrase that scores best also tells which language the question is in; when both languages score alike
    // (a bare name such as "Petra nerededir?") the language guessed from the text decides.
    const byLang = { en: 0, tr: 0 };
    for (const di of f.docs) { const d = kb.docs[di]; byLang[d.lang] = Math.max(byLang[d.lang], bm25(kb, qStems, d)); }
    byLang[ask.lang] *= ask.boost;
    const clear = Math.abs(byLang.en - byLang.tr) > 0.15 * Math.max(byLang.en, byLang.tr);
    const best = { score: Math.max(byLang.en, byLang.tr), lang: clear ? (byLang.en > byLang.tr ? 'en' : 'tr') : ask.lang };
    const unexplained = contentTokens(toks).filter((t) => !f.explained.has(stem(t)) && !ADVERBS.has(t) && ![...f.terms].some((k) => softMatch(t, k)));
    results.push({ f, fi, score: best.score, paraLang: best.lang, unexplained });
  }
  const usable = results.filter((r) => r.unexplained.length === 0 || (r.unexplained.length === 1 && !repaired && canTolerate(kb, r.unexplained[0], qStems)));
  if (!usable.length) return repaired ? null : retryFacts(kb, tk, lang);
  usable.sort((a, b) => b.unexplained.length - a.unexplained.length ? a.unexplained.length - b.unexplained.length : b.score - a.score);
  const top = usable[0];
  if (usable[1] && usable[1].unexplained.length === top.unexplained.length && usable[1].f.row.a.en !== top.f.row.a.en && usable[1].score > top.score * 0.9) return null;
  const lg = top.f.row.say[top.paraLang] ? top.paraLang : lang;
  const say = top.f.row.say[lg] || top.f.row.say.en;
  const conf = (top.unexplained.length ? 0.7 : 0.93) - (repaired ? 0.12 : 0);
  return { source: 'know', kind: 'fact', answer: top.f.row.a[lg] || top.f.row.a.en, text: say, steps: [], facts: [say], confidence: +conf.toFixed(2), state: null };
}
const canTolerate = (kb, token, qStems) => token.length >= 4 && !/\d/.test(token) && !kb.entityTokens.has(token) && !MODIFIERS.has(token) && !/(er|est)$/.test(token) && qStems.length >= 3;
function retryFacts(kb, tk, lang) {
  const fixed = correctTokens(kb, tk.toks);
  return fixed ? factAnswer(kb, { ...tk, toks: fixed }, lang, true) : null;
}

// ---------------------------------------------------------------- scanning a question for entities and relations

function scanSpans(kb, toks, apos, trMode) {
  const spans = [];
  for (let i = 0; i < toks.length;) {
    let hit = null;
    for (let n = Math.min(kb.maxN, toks.length - i); n >= 1 && !hit; n--) {
      const head = toks.slice(i, i + n - 1).join(' ');
      const last = toks[i + n - 1];
      const join = (x) => (head ? head + ' ' + x : x);
      let ents = kb.ents.get(join(last));
      let stemmed = false;
      if (!ents && trMode && !apos[i + n - 1] && last.length >= 4) {
        for (const stemTok of stripTrSuffix(last)) { ents = kb.ents.get(join(stemTok)); if (ents) { stemmed = true; break; } }
      }
      if (ents) hit = { i, n, ents, key: join(last), stemmed };
    }
    if (hit) { spans.push(hit); i += hit.n; } else i++;
  }
  return spans;
}

function prepare(kb, tk, fuzzy) {
  const { raw, toks, apos } = tk;
  const votes = { en: 0, tr: 0 };
  const rels = [];
  let trHint = 0;
  toks.forEach((t, i) => {
    const r = relOf(t);
    if (r) { rels.push({ i, rel: r[0], lang: r[1] }); votes[r[1]]++; }
    else if (TR_ONLY.has(t)) votes.tr++;
    else if (EN_ONLY.has(t)) votes.en++;
    if (apos[i] && SUFFIX_TOKENS.has(toks[i + 1])) trHint++;
  });
  const trMode = votes.tr > 0 || trHint > 0 || /[ğışçöüİ]/.test(raw.join(' ')) || guessLanguage(raw.join(' ')) === 'tr';
  const spans = scanSpans(kb, toks, apos, trMode).filter((s) => !(s.n === 1 && REL.has(s.key)));
  for (const s of spans) { const langs = new Set(s.ents.map((e) => e.lang)); if (langs.size === 1 && !langs.has('both')) votes[[...langs][0]]++; }
  const ctx = { raw, toks, apos, question: tk.question, spans, rels, votes, trMode, fuzzy: false, syms: [], nums: [] };
  toks.forEach((t, i) => {
    if (/^\d{1,3}$/.test(t)) { const n = +t; if (n >= 1 && n <= 118) ctx.nums.push({ i, n }); }
    const r = raw[i];
    if (r.length > 3 || r.length < 1) return;
    let idx = kb.symbols.get(r);
    if (idx === undefined && r.length >= 2 && r === r.toLowerCase() && !STOP.has(t) && !FILL.has(t)) idx = kb.symbols.get(r[0].toUpperCase() + r.slice(1));
    if (idx !== undefined && !(r.length === 1 && r !== 'I') && r !== 'I') ctx.syms.push({ i, idx });
  });
  if (fuzzy) fuzzyRepair(kb, ctx);
  return ctx;
}

function fuzzyRepair(kb, ctx) {
  const { toks } = ctx;
  const known = new Set();
  ctx.spans.forEach((s) => { for (let k = 0; k < s.n; k++) known.add(s.i + k); });
  ctx.rels.forEach((r) => known.add(r.i));
  const isWord = (i) => known.has(i) || FILL.has(toks[i]) || SUFFIX_TOKENS.has(toks[i]) || /^\d+$/.test(toks[i]) || ctx.syms.some((s) => s.i === i) || WORK_VERB[toks[i]] || FILL_COUNTRY.has(toks[i]) || FILL_ELEMENT.has(toks[i]) || FILL_BODY.has(toks[i]) || kb.entityTokens.has(toks[i]);
  for (let i = 0; i < toks.length; i++) {
    if (isWord(i) || toks[i].length < 5) continue;
    const w = REL_WORDS.find((x) => Math.abs(x.length - toks[i].length) <= 2 && fuzzyEqual(toks[i], x));
    if (w) { const r = relOf(w); ctx.rels.push({ i, rel: r[0], lang: r[1], fuzzy: true }); known.add(i); ctx.fuzzy = true; continue; }
  }
  for (let i = 0; i < toks.length; i++) {
    if (known.has(i) || FILL.has(toks[i]) || SUFFIX_TOKENS.has(toks[i]) || /^\d+$/.test(toks[i])) continue;
    for (let n = 3; n >= 1; n--) {
      if (i + n > toks.length) continue;
      const parts = toks.slice(i, i + n);
      if (parts.some((_, k) => known.has(i + k))) continue;
      const joined = parts.join(' ');
      if (joined.length < 5) continue;
      const found = ctx.trMode ? [joined, ...stripTrSuffix(joined)] : [joined];
      let best = null, tie = false;
      for (const [key, ents] of kb.fuzzyKeys) {
        if (Math.abs(key.length - joined.length) > 2) continue;
        if (!found.some((f) => fuzzyEqual(f, key))) continue;
        if (best && best[1] !== ents) tie = true; else best = [key, ents];
      }
      if (best && !tie) { ctx.spans.push({ i, n, ents: best[1], key: best[0], fuzzy: true }); ctx.fuzzy = true; for (let k = 0; k < n; k++) known.add(i + k); break; }
    }
  }
  ctx.spans.sort((a, b) => a.i - b.i);
}

// ---------------------------------------------------------------- shared handler helpers

function leadOf(toks) {
  for (const lead of LEADS) if (lead.every((w, k) => toks[k] === w)) return lead.length;
  return 0;
}
// Token indices not accounted for by the matched parts or by harmless filler words.
function leftover(ctx, covered, fill) {
  const out = [];
  ctx.toks.forEach((t, i) => { if (!covered.has(i) && !fill.has(t) && !SUFFIX_TOKENS.has(t)) out.push(i); });
  return out;
}
function cover(ctx, lead, ...spanLists) {
  const covered = new Set();
  for (let i = 0; i < lead; i++) covered.add(i);
  for (const list of spanLists) for (const s of list) for (let k = 0; k < (s.n || 1); k++) covered.add(s.i + k);
  return covered;
}
function pickLang(ctx, lang, text) {
  if (ctx.votes.tr !== ctx.votes.en) return ctx.votes.tr > ctx.votes.en ? 'tr' : 'en';
  return guessLanguage(text) || lang;
}
const spansWith = (ctx, type) => ctx.spans.filter((s) => s.ents.some((e) => e.type === type));
const entOf = (span, type) => span.ents.find((e) => e.type === type);
const penalty = (ctx, ...spans) => (ctx.fuzzy || spans.some((s) => s?.fuzzy) ? 0.17 : 0);
const makeState = (kind, id, rel, extra = {}) => ({ src: 'know', kind, id, rel, ...extra });
const goodState = (st, kind) => (st && st.src === 'know' && st.kind === kind ? st : null);
function result(kind, answer, text, facts, confidence, state, steps = []) {
  return { source: 'know', kind, answer, text, steps, facts: [...new Set(facts.filter(Boolean))].slice(0, 3), confidence: +Math.max(0, Math.min(1, confidence)).toFixed(2), state };
}

// ---------------------------------------------------------------- countries and capitals

const theEn = (c, initial = false) => (c.article ? (initial ? 'The ' : 'the ') : '') + c.name.en;
const contText = (c, lang) => {
  const names = [c.continent, c.alsoContinent].filter(Boolean).map((k) => CONTINENT_NAME[lang][k]);
  if (lang === 'tr') return names.length > 1 ? `${c.name.tr} hem ${names[0]} hem de ${names[1]} kıtasında yer alır.` : `${c.name.tr} ${names[0]} kıtasındadır.`;
  return names.length > 1 ? `${theEn(c, true)} lies in both ${names[0]} and ${names[1]}.` : `${theEn(c, true)} is in ${names[0]}.`;
};
function countrySentence(c, rel, lang) {
  const pron = c.pron || {};
  const note = (k) => c.notes?.[k]?.[lang];
  const gen = lang === 'tr' ? trGenitive(c.name.tr, { pron: pron.name }) : '';
  if (rel === 'capital') {
    const cap = c.capital[lang];
    const base = lang === 'tr' ? `${gen} başkenti ${trCopula(cap, { pron: pron.capital })}.` : `The capital of ${theEn(c)} is ${cap}.`;
    return { text: [base, note('capital')].filter(Boolean).join(' '), answer: cap };
  }
  if (rel === 'currency') {
    const cur = c.currency[lang];
    const base = lang === 'tr' ? `${gen} para birimi ${trCopula(cur, { apostrophe: false })}.` : `The currency of ${theEn(c)} is the ${cur}.`;
    return { text: [base, note('currency')].filter(Boolean).join(' '), answer: cur };
  }
  if (rel === 'language') {
    const list = c.languages[lang] || c.languages.en;
    const answer = list.join(', ');
    if (note('language')) return { text: note('language'), answer };
    if (lang === 'tr') {
      const body = list.length > 1 ? `${list.slice(0, -1).join(', ')} ve ${trCopula(list.at(-1), { apostrophe: false })}` : trCopula(list[0], { apostrophe: false });
      return { text: `${gen} resmi dil${list.length > 1 ? 'leri' : 'i'} ${body}.`, answer };
    }
    return { text: `The official language${list.length > 1 ? 's' : ''} of ${theEn(c)} ${list.length > 1 ? 'are' : 'is'} ${joinList(list, 'en')}.`, answer };
  }
  return { text: contText(c, lang), answer: [c.continent, c.alsoContinent].filter(Boolean).map((k) => CONTINENT_NAME[lang][k]).join(lang === 'tr' ? ' ve ' : ' and ') };
}

function countryHandler(kb, ctx, st, lang0, text) {
  const FAMILY = ['capital', 'currency', 'language', 'continent', 'where'];
  const relHits = ctx.rels.filter((r) => FAMILY.includes(r.rel));
  if (ctx.rels.some((r) => !FAMILY.includes(r.rel))) return null;
  let relSet = new Set(relHits.map((r) => r.rel));
  if (relSet.size > 1) relSet.delete('where');
  if (relSet.size > 1) return null;
  const lead = leadOf(ctx.toks);
  const state = goodState(st, 'country');
  const lang = pickLang(ctx, lang0, text);
  const pron = ctx.toks.some((t) => PRONOUNS.has(t));
  const countryWord = ctx.toks.some((t) => COUNTRY_WORDS.has(t));
  const spans = ctx.spans.filter((s) => s.ents.some((e) => e.type === 'country' || e.type === 'capital' || e.type === 'city'));
  if (ctx.spans.length !== spans.length) return null;
  let rel = [...relSet][0];
  if (spans.length === 2 && rel === 'capital') return yesNoCapital(kb, ctx, spans, lang, lead);
  let c = null, role = null, used = [];
  if (spans.length === 1) {
    const sp = spans[0];
    const capEnt = entOf(sp, 'capital'), cEnt = entOf(sp, 'country');
    if (rel === 'capital' && capEnt && (countryWord || !cEnt)) {
      if (!countryWord) return null;
      c = kb.countries[capEnt.id]; role = 'reverse';
    } else if (cEnt) { c = kb.countries[cEnt.id]; role = 'forward'; }
    else if (capEnt && !rel && lead && state?.rel === 'capital-of') { c = kb.countries[capEnt.id]; role = 'reverse'; rel = 'capital'; }
    else return null;
    used = [sp];
    if (!rel) { if (lead && state) rel = state.rel; else return null; }
    if (role === 'forward' && rel === 'capital-of') rel = 'capital';
  } else if (spans.length === 0 && state && (lead || pron || ctx.votes.tr > 0) && rel) {
    c = kb.countries[state.id]; role = 'forward';
  } else return null;
  if (!c) return null;
  const covered = cover(ctx, lead, used, ctx.rels.filter((r) => FAMILY.includes(r.rel)));
  if (leftover(ctx, covered, FILL_COUNTRY).length) return null;
  const sp = used[0];
  const ambiguous = sp && sp.ents.find((e) => e.type === 'country')?.amb && !sp.stemmed;
  let conf = 0.95 - penalty(ctx, sp);
  if (rel === 'where') conf = Math.min(conf, 0.82);
  if (ctx.rels.some((r) => r.where) || (!used.length)) conf = Math.min(conf, 0.9);
  if (ambiguous && lang === 'en') conf = Math.min(conf, 0.7);
  const facts = [];
  let out;
  if (role === 'reverse') {
    const cap = c.capital[lang];
    const gen = lang === 'tr' ? trGenitive(c.name.tr, { pron: c.pron?.name }) : '';
    const sentence = lang === 'tr' ? `${cap}, ${gen} başkentidir.` : `${cap} is the capital of ${theEn(c)}.`;
    out = { text: [sentence, c.notes?.capital?.[lang]].filter(Boolean).join(' '), answer: c.name[lang] };
    facts.push(sentence, contText(c, lang));
    return result('capital-of', out.answer, out.text, facts, conf, makeState('country', kb.countries.indexOf(c), 'capital-of'));
  }
  out = countrySentence(c, rel === 'where' ? 'continent' : rel, lang);
  const idx = kb.countries.indexOf(c);
  facts.push(out.text);
  if (rel !== 'capital') facts.push(countrySentence(c, 'capital', lang).text);
  if (rel !== 'continent' && rel !== 'where') facts.push(contText(c, lang));
  return result(rel === 'where' ? 'location' : rel, out.answer, out.text, facts, conf, makeState('country', idx, rel));
}

const YES_NO_FIRST = new Set(['is', 'are']);
const YES_NO_TR = new Set(['mi', 'mu', 'midir', 'mudur']);
const isYesNo = (toks) => YES_NO_FIRST.has(toks[0]) || toks.some((t) => YES_NO_TR.has(t));
const yesNo = (yes, lang) => (lang === 'tr' ? (yes ? 'Evet' : 'Hayır') : yes ? 'Yes' : 'No');

// "Is Paris the capital of France?" / "Paris Fransa'nın başkenti mi?" - one capital name, one country name and the word
// "capital" in an order that reads as "<capital> is the capital of <country>". Other orders ("Is France the capital of
// Paris?") answer null.
function yesNoCapital(kb, ctx, spans, lang, lead) {
  const rel = ctx.rels.find((r) => r.rel === 'capital');
  if (lead || !rel || ctx.rels.length !== 1 || !isYesNo(ctx.toks) || ctx.toks.some((t) => COUNTRY_WORDS.has(t))) return null;
  const options = [];
  for (const [named, cou] of [[spans[0], spans[1]], [spans[1], spans[0]]]) {
    const capEnt = entOf(named, 'capital'), cityEnt = entOf(named, 'city'), couEnt = entOf(cou, 'country');
    if (!(capEnt || cityEnt) || !couEnt) continue;
    // English: [name the-capital-of country] or [the-capital-of country name]; Turkish: [name country-genitive başkenti]
    // or [country-genitive başkenti name].
    const readsRight = lang === 'tr'
      ? (named.i < cou.i && cou.i < rel.i) || (cou.i < rel.i && rel.i < named.i)
      : (named.i < rel.i && rel.i < cou.i) || (rel.i < cou.i && cou.i < named.i);
    if (readsRight) options.push({ named, capEnt, cou, c: kb.countries[couEnt.id], match: !!capEnt && capEnt.id === couEnt.id });
  }
  const pick = options.find((o) => o.match) || (options.length === 1 ? options[0] : null);
  if (!pick) return null;
  if (leftover(ctx, cover(ctx, 0, spans, ctx.rels), FILL_COUNTRY).length) return null;
  const { c, capEnt, match: yes } = pick;
  // A seat of government or a former capital listed in otherCapitals is neither a clear yes nor a clear no: give the
  // country's own note when it has one, otherwise stay silent.
  const mainKeys = [c.capital.en, c.capital.tr, ...(c.capitalAliases?.en || []), ...(c.capitalAliases?.tr || [])].map(keyOf);
  const isMain = yes && mainKeys.includes(capEnt.key);
  const gen = lang === 'tr' ? trGenitive(c.name.tr, { pron: c.pron?.name }) : '';
  const state = makeState('country', kb.countries.indexOf(c), 'capital');
  const ambiguousCountry = lang === 'en' && !yes && pick.cou.ents.find((e) => e.type === 'country')?.amb && !pick.cou.stemmed;
  const conf = Math.min(0.95 - penalty(ctx, pick.named, pick.cou), ambiguousCountry ? 0.7 : 1);
  if (yes && !isMain) {
    const note = c.notes?.capital?.[lang];
    if (!note) return null;
    return result('capital-check', lang === 'tr' ? 'Kısmen' : 'Partly', note, [note], Math.min(conf, 0.88), state);
  }
  let text;
  if (yes) text = lang === 'tr' ? `Evet, ${c.capital.tr} ${gen} başkentidir.` : `Yes, ${c.capital.en} is the capital of ${theEn(c)}.`;
  else text = lang === 'tr' ? `Hayır, ${gen} başkenti ${trCopula(c.capital.tr, { pron: c.pron?.capital })}.` : `No, the capital of ${theEn(c)} is ${c.capital.en}.`;
  const full = [text, yes ? null : c.notes?.capital?.[lang]].filter(Boolean).join(' ');
  return result('capital-check', yesNo(yes, lang), full, [full, countrySentence(c, 'capital', lang).text], conf, state);
}

// ---------------------------------------------------------------- elements

function elementHandler(kb, ctx, st, lang0, text) {
  const FAMILY = ['symbol', 'number'];
  if (ctx.rels.some((r) => !FAMILY.includes(r.rel))) return null;
  const relSet = new Set(ctx.rels.map((r) => r.rel));
  if (relSet.size > 1) return null;
  const lead = leadOf(ctx.toks);
  const state = goodState(st, 'element');
  const lang = pickLang(ctx, lang0, text);
  const names = spansWith(ctx, 'element');
  if (ctx.spans.length !== names.length || names.length > 1) return null;
  const hasElementWord = ctx.toks.some((t) => ['element', 'elementi', 'elementin', 'elementinin', 'elementidir'].includes(t));
  let rel = [...relSet][0];
  let e = null, mode, usedNum = null, usedSym = null;
  if (names.length === 1 && isYesNo(ctx.toks) && !lead && ((ctx.syms.length === 1 && !ctx.nums.length && (!rel || rel === 'symbol')) || (ctx.nums.length === 1 && !ctx.syms.length && rel === 'number'))) {
    // "Is Au the symbol of gold?" / "Karbonun atom numarası 6 mı?"
    const el = kb.elements[entOf(names[0], 'element').id];
    const bySym = ctx.syms.length === 1;
    const covered = cover(ctx, 0, names, ctx.rels, ctx.syms, ctx.nums);
    if (leftover(ctx, covered, FILL_ELEMENT).length) return null;
    const yes = bySym ? kb.elements[ctx.syms[0].idx] === el : ctx.nums[0].n === el.number;
    const sentence = bySym ? symbolSentence(el, lang) : enNumberSentence(el, lang);
    const text2 = lang === 'tr' ? `${yesNo(yes, lang)}, ${sentence.charAt(0).toLocaleLowerCase('tr')}${sentence.slice(1)}` : `${yesNo(yes, lang)}, ${sentence.charAt(0).toLowerCase()}${sentence.slice(1)}`;
    return result('element-check', yesNo(yes, lang), text2, [sentence], 0.95 - penalty(ctx, names[0]), makeState('element', kb.elements.indexOf(el), bySym ? 'symbol' : 'number'));
  }
  if (names.length === 1) {
    if (ctx.syms.length || ctx.nums.length) return null;
    e = kb.elements[entOf(names[0], 'element').id]; mode = 'forward';
    if (!rel) { if (lead && state) rel = state.rel; else return null; }
  } else if (ctx.syms.length === 1 && !ctx.nums.length && (rel === 'symbol' || hasElementWord)) {
    usedSym = ctx.syms[0]; e = kb.elements[usedSym.idx]; mode = 'by-symbol';
    if (rel === 'number') return null;
  } else if (ctx.nums.length === 1 && !ctx.syms.length && (rel === 'number' || hasElementWord)) {
    usedNum = ctx.nums[0]; e = kb.elements.find((x) => x.number === usedNum.n); mode = 'by-number';
    if (rel === 'symbol') return null;
  } else if (!ctx.spans.length && !ctx.syms.length && !ctx.nums.length && state && rel && (ctx.toks.some((t) => PRONOUNS.has(t)) || lead || ctx.votes.tr > 0)) {
    e = kb.elements[state.id]; mode = 'forward';
  } else return null;
  if (!e) return null;
  const covered = cover(ctx, lead, names, ctx.rels, usedSym ? [usedSym] : [], usedNum ? [usedNum] : []);
  if (leftover(ctx, covered, FILL_ELEMENT).length) return null;
  const idx = kb.elements.indexOf(e);
  const conf = 0.95 - penalty(ctx, names[0]);
  const nameL = e.name[lang].toLocaleLowerCase(lang === 'tr' ? 'tr' : 'en');
  if (mode === 'by-symbol') {
    const text2 = lang === 'tr' ? `${e.symbol}, ${trGenitive(SOFTENED[nameL] || nameL, { apostrophe: false })} simgesidir.` : `${e.symbol} is the chemical symbol of ${nameL}.`;
    return result('element-by-symbol', e.name[lang], text2, [text2, enNumberSentence(e, lang)], conf, makeState('element', idx, 'symbol'));
  }
  if (mode === 'by-number') {
    const text2 = lang === 'tr' ? `Atom numarası ${e.number} olan element ${trCopula(nameL, { apostrophe: false })}.` : `The element with atomic number ${e.number} is ${nameL}.`;
    return result('element-by-number', e.name[lang], text2, [text2, symbolSentence(e, lang)], conf, makeState('element', idx, 'number'));
  }
  const sym = symbolSentence(e, lang), num = enNumberSentence(e, lang);
  return rel === 'symbol'
    ? result('element-symbol', e.symbol, sym, [sym, num], conf, makeState('element', idx, 'symbol'))
    : result('element-number', String(e.number), num, [num, sym], conf, makeState('element', idx, 'number'));
}
function symbolSentence(e, lang) {
  const n = e.name[lang].toLocaleLowerCase(lang === 'tr' ? 'tr' : 'en');
  return lang === 'tr' ? `${upFirst(trGenitive(SOFTENED[n] || n, { apostrophe: false }), 'tr')} simgesi ${trCopula(e.symbol, { spell: true })}.` : `The chemical symbol of ${n} is ${e.symbol}.`;
}
function enNumberSentence(e, lang) {
  const n = e.name[lang].toLocaleLowerCase(lang === 'tr' ? 'tr' : 'en');
  return lang === 'tr' ? `${upFirst(trGenitive(SOFTENED[n] || n, { apostrophe: false }), 'tr')} atom numarası ${trCopula(String(e.number))}.` : `The atomic number of ${n} is ${e.number}.`;
}

// ---------------------------------------------------------------- Solar System bodies

const KIND_TARGET = { planet: ['planet', 'gezegen'], star: ['star', 'yildiz'], moon: ['satellite', 'uydu'] };
function bodyHandler(kb, ctx, st, lang0, text) {
  const lead = leadOf(ctx.toks);
  const state = goodState(st, 'body');
  const lang = pickLang(ctx, lang0, text);
  const spans = spansWith(ctx, 'body');
  if (spans.length !== ctx.spans.length || spans.length > 1) return null;
  const relSet = new Set(ctx.rels.map((r) => r.rel));
  if ([...relSet].some((r) => r !== 'moons')) return null;
  if (lead && state && spans.length === 1 && !relSet.size && (state.rel === 'moons' || state.rel === 'describe')) relSet.add(state.rel === 'moons' ? 'moons' : 'describe-follow');
  let b = null, sp = spans[0] || null;
  if (sp) b = kb.bodies[entOf(sp, 'body').id];
  else if (state && (lead || ctx.toks.some((t) => PRONOUNS.has(t))) && relSet.has('moons')) b = kb.bodies[state.id];
  if (!b) return null;
  const idx = kb.bodies.indexOf(b);
  const toks = ctx.toks;
  const covered = cover(ctx, lead, sp ? [sp] : [], ctx.rels);
  const conf = 0.95 - penalty(ctx, sp);
  const nameL = b.article && lang === 'en' ? 'the ' + b.name.en : b.name[lang];
  // "How many moons does Mars have?" / "Mars'ın kaç uydusu var?"
  if (relSet.has('moons')) {
    if (leftover(ctx, covered, FILL_BODY).length || !b.moons) return null;
    return result('body-moons', b.moons[lang], b.moons[lang], [b.moons[lang], b.desc[lang]], conf, makeState('body', idx, 'moons'));
  }
  if (!sp) {
    if (state?.rel === 'moons' && lead) return null;
    return null;
  }
  // "Is Pluto a planet?" / "Plüton gezegen mi?"
  const yn = ['is', 'are', 'was'].includes(toks[0]) || toks.some((t) => ['mi', 'mu', 'midir', 'mudur'].includes(t));
  if (yn) {
    let target = null;
    toks.forEach((t, i) => {
      for (const [k, words] of Object.entries(KIND_TARGET)) if (words.includes(t) && !covered.has(i)) {
        covered.add(i);
        target = k === 'planet' && (toks[i - 1] === 'dwarf' || toks[i - 1] === 'cuce') ? 'dwarf-planet' : k;
        if (target === 'dwarf-planet') covered.add(i - 1);
      }
    });
    if (!target || leftover(ctx, covered, FILL_BODY).length) return null;
    const kindOf = (k) => k === 'dwarf-planet' ? ['a dwarf planet', 'bir cüce gezegen'] : k === 'planet' ? ['a planet', 'bir gezegen'] : k === 'star' ? ['a star', 'bir yıldız'] : ['a natural satellite', 'bir doğal uydu'];
    const same = target === b.kind;
    const t2 = lang === 'tr'
      ? `${same ? 'Evet' : 'Hayır'}, ${b.name.tr} ${same ? kindOf(target)[1] : b.kindName.tr}${trCopula(same ? kindOf(target)[1] : b.kindName.tr, { apostrophe: false }).slice((same ? kindOf(target)[1] : b.kindName.tr).length)}.`
      : `${same ? 'Yes' : 'No'}, ${nameL} is ${same ? kindOf(target)[0] : b.kindName.en}.`;
    return result('body-kind', same ? (lang === 'tr' ? 'Evet' : 'Yes') : (lang === 'tr' ? 'Hayır' : 'No'), t2, [t2, b.desc[lang]], conf, makeState('body', idx, 'kind'));
  }
  // "What is Jupiter?" / "Jüpiter nedir?"
  if (sp.key === 'ay' || sp.ents.some((e) => e.type !== 'body')) return null;
  if (!relSet.has('describe-follow') && !toks.some((t) => ['what', 'whats', 'nedir'].includes(t))) return null;
  if (leftover(ctx, covered, FILL).length) return null;
  const conf2 = lang === 'tr' && sp.key === 'dunya' ? Math.min(conf, 0.8) : conf;
  return result('body-describe', b.name[lang], b.desc[lang], [b.desc[lang]], conf2, makeState('body', idx, 'describe'));
}

// ---------------------------------------------------------------- works

function workHandler(kb, ctx, st, lang0, text) {
  if (ctx.rels.length) return null;
  const lang = pickLang(ctx, lang0, text);
  const toks = ctx.toks;
  const lead = leadOf(toks);
  const state = goodState(st, 'work');
  const verbs = [];
  toks.forEach((t, i) => { if (WORK_VERB[t]) verbs.push({ i, verb: WORK_VERB[t] }); });
  const classes = new Set(verbs.map((v) => v.verb));
  if (classes.size > 1) return null;
  const hasWho = toks.some((t) => ['who', 'whom', 'kim', 'kimdir'].includes(t));
  const hasWhat = toks.some((t) => ['what', 'ne'].includes(t));
  const works = ctx.spans.filter((s) => s.ents.some((e) => e.type === 'work'));
  const persons = ctx.spans.filter((s) => s.ents.length && s.ents.every((e) => e.type === 'person'));
  const nonWork = ctx.spans.filter((s) => !works.includes(s) && !persons.includes(s));
  if (nonWork.length) return null;
  if (works.length === 1 && !persons.length) {
    const sp = works[0];
    let verb = [...classes][0];
    if (!verb) { if (lead && state) verb = 'create'; else return null; }
    else if (!hasWho) return null;
    const cands = sp.ents.filter((e) => e.type === 'work').map((e) => kb.works[e.id]).filter((w) => VERB_TYPES[verb].includes(w.type));
    if (!cands.length || new Set(cands.map((w) => w.by.en)).size > 1) return null;
    const w = cands[0];
    const covered = cover(ctx, lead, [sp], verbs);
    if (leftover(ctx, covered, FILL_WORK).length) return null;
    const by = w.by[lang] || w.by.en, title = w.title[lang] || w.title.en;
    const [pen, ptr] = TYPE_PASSIVE[w.type];
    const sentence = lang === 'tr' ? `${title}, ${by} tarafından ${ptr}.` : `${title} was ${pen} by ${by}.`;
    const conf = (w.type === 'building' && verb === 'build' ? 0.82 : verb === 'create' ? 0.88 : 0.95) - penalty(ctx, sp);
    return result('work-maker', by, sentence, [sentence], conf, makeState('work', kb.works.indexOf(w), 'maker'));
  }
  if (persons.length === 1 && !works.length && hasWhat && !hasWho && classes.size === 1) {
    const sp = persons[0];
    const person = sp.ents[0].id;
    const verb = [...classes][0];
    const mine = (kb.personWorks.get(person) || []).map((i) => kb.works[i]).filter((w) => VERB_TYPES[verb].includes(w.type));
    if (mine.length !== 1 || verb === 'create') return null;
    const covered = cover(ctx, lead, [sp], verbs);
    if (leftover(ctx, covered, FILL_WORK).length) return null;
    const w = mine[0], title = w.title[lang] || w.title.en, [pen, ptr] = TYPE_PASSIVE[w.type];
    const sentence = lang === 'tr' ? `${person} tarafından ${ptr.replace(/(mıştır|miştir|muştur|müştür)$/, (m) => ({ mıştır: 'an', miştir: 'en', muştur: 'an', müştür: 'en' })[m])} bilinen bir eser: ${title}.` : `A well-known work by ${person} is ${title}.`;
    return result('person-work', title, sentence, [sentence, kbWorkSentence(w, lang)], 0.8 - penalty(ctx, sp), makeState('work', kb.works.indexOf(w), 'maker'));
  }
  return null;
}
function kbWorkSentence(w, lang) {
  const by = w.by[lang] || w.by.en, title = w.title[lang] || w.title.en, [pen, ptr] = TYPE_PASSIVE[w.type];
  return lang === 'tr' ? `${title}, ${by} tarafından ${ptr}.` : `${title} was ${pen} by ${by}.`;
}

// ---------------------------------------------------------------- entry points

export function answerFact(kb, text, { lang = 'en', state = null } = {}) {
  const tk = tokenize(text);
  if (!tk.toks.length || tk.toks.length > 40 || tk.raw.join('').length > 400) return null;
  if (tk.toks.some((t) => CHAT_CUES.has(t))) return null;
  for (const fuzzy of [false, true]) {
    const ctx = prepare(kb, tk, fuzzy);
    if (fuzzy && !ctx.fuzzy) break;
    for (const handler of [workHandler, elementHandler, countryHandler, bodyHandler]) {
      const a = handler(kb, ctx, state, lang, text);
      if (a) return a;
    }
  }
  const factLang = guessLanguage(text) || lang;
  return factAnswer(kb, tk, factLang);
}

// Notes whose terms appear in the question. score 1 = every term of a single-concept note, 1.25 = both sides of a comparison.
export function findNotes(kb, text, { lang = 'en', limit = 2 } = {}) {
  const toks = tokenize(text).toks;
  if (!toks.length || !kb.notes.length) return [];
  const out = [];
  for (const n of kb.notes) {
    const byLang = { en: [], tr: [] };
    for (const t of n.terms) byLang[t.lang].push(t);
    let best = null;
    for (const l of lang === 'tr' ? ['tr', 'en'] : ['en', 'tr']) {
      const list = byLang[l];
      if (!list.length) continue;
      const matched = list.filter((t) => matchPhrase(toks, t.toks));
      if (!matched.length) continue;
      const weight = (t) => 1 + 0.5 * (t.toks.length - 1);
      const total = list.reduce((s, t) => s + weight(t), 0), got = matched.reduce((s, t) => s + weight(t), 0);
      const score = got / total + (matched.length >= 2 ? 0.25 : 0);
      if (!best || score > best.score) best = { score, terms: matched.map((t) => t.text) };
    }
    if (best) out.push({ id: n.row.id, terms: best.terms, score: +best.score.toFixed(3), note: n.row });
  }
  return out.sort((a, b) => b.score - a.score || a.id.localeCompare(b.id)).slice(0, limit);
}

// The text of a note at 'simple' | 'standard' | 'technical', falling back to a nearby level and then to English.
export function noteText(note, lang = 'en', level = 'standard') {
  const row = note?.note || note;
  if (!row) return '';
  const order = { simple: ['simple', 'standard', 'technical'], standard: ['standard', 'simple', 'technical'], technical: ['technical', 'standard', 'simple'] }[level] || ['standard', 'simple', 'technical'];
  for (const l of [lang, 'en', 'tr']) for (const lv of order) if (row[l]?.[lv]) return row[l][lv];
  return '';
}
