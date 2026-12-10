// Tests for the knowledge lookup: node tests/mind_know.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createKnowledge, answerFact, findNotes, noteText, trGenitive, trCopula } from '../web/mind/know.mjs';

const DIR = new URL('../web/mind/knowledge/', import.meta.url);
const load = (name) => { try { return JSON.parse(fs.readFileSync(new URL(name + '.json', DIR), 'utf8')); } catch { return undefined; } };
const tables = Object.fromEntries(['countries', 'elements', 'space', 'works', 'facts', 'notes'].map((n) => [n, load(n)]));

const t0 = performance.now();
const kb = createKnowledge(tables);
const buildMs = performance.now() - t0;
assert.deepEqual(kb.warnings, [], 'data rows skipped: ' + kb.warnings.slice(0, 5).join('; '));
assert.ok(kb.countries.length >= 195 && kb.elements.length === 118, 'country/element tables loaded');

const failures = [];
const ask = (q, opts) => answerFact(kb, q, opts);
const has = (a, parts) => [].concat(parts).every((p) => a.text.includes(p) || String(a.answer).includes(p));

// [question, text that the answer must contain, minimum confidence]
const POSITIVE = [
  // English: countries
  ['What is the capital of France?', 'Paris'], ['capital of Japan', 'Tokyo'], ["What's the capital of New Zealand?", 'The capital of New Zealand is Wellington.'],
  ['Tell me the capital of Brazil', 'Brasília'], ['What is the capital city of Australia?', 'Canberra'], ['What is the capital of the United States?', 'Washington, D.C.'],
  ['What is the capital of Turkey?', 'Ankara'], ['capital of Burma', 'Naypyidaw'], ['What is the capital of South Africa?', ['Pretoria', 'Cape Town']],
  ['What is the capital of Czechia?', 'Prague'], ['What is the capital of the Netherlands?', ['Amsterdam', 'The Hague']], ['capital of Bolivia', 'Sucre'],
  ['What is the capital of Kazakhstan?', 'Astana'], ['What is the capital of Switzerland?', 'Bern'], ['capital of Ivory Coast', 'Yamoussoukro'], ['What is the capital of Canada?', 'Ottawa'],
  ['What is the capital of UK?', 'London'], ['Please tell me what the capital of Egypt is', 'Cairo'], ['What is the capital of Israel?', 'Jerusalem'], ['What is the capital of Sri Lanka?', 'Kotte'],
  ['Wellington is the capital of which country?', 'New Zealand'], ['Which country has Paris as its capital?', 'France'], ['What country is Ottawa the capital of?', 'Canada'],
  ["Which country's capital is Lima?", 'Peru'], ['What currency does Japan use?', 'Japanese yen'], ['What is the currency of Switzerland?', 'Swiss franc'], ['currency of Brazil', 'Brazilian real'],
  ['What money do they use in Mexico?', 'Mexican peso'], ['What is the currency of Turkey?', 'Turkish lira'], ['What is the currency of Bulgaria?', 'euro'], ['What is the currency of the UK?', 'Pound sterling'],
  ['What language do they speak in Brazil?', 'Portuguese'], ['What is the official language of Japan?', 'Japanese'], ['What languages are spoken in Switzerland?', ['German', 'Romansh']],
  ['official languages of Canada', 'English and French'], ['Which continent is Egypt in?', 'Africa'], ['What continent is Chile in?', 'South America'], ['Where is Kenya?', 'Africa', 0.8],
  ['What continent is Turkey on?', 'Asia and Europe'], ['Which continent is New Zealand in?', 'Oceania'],
  // English: elements, space, works
  ['What is the symbol for gold?', 'Au'], ['What is the atomic number of carbon?', 'The atomic number of carbon is 6.'], ['What element has the symbol Fe?', 'iron'],
  ['Which element has atomic number 79?', 'gold'], ['What is element 8?', 'oxygen'], ['chemical symbol of sodium', 'Na'], ['What is the symbol of tungsten?', 'W'], ['atomic number of uranium', '92'],
  ['Is Pluto a planet?', 'dwarf planet'], ['Is the Sun a star?', 'Yes'], ['How many moons does Mars have?', 'Phobos'], ['What is Jupiter?', 'largest planet'],
  ['Which planet is closest to the Sun?', 'Mercury'], ['What is the largest planet in the solar system?', 'Jupiter'], ['Which planet is known as the red planet?', 'Mars'],
  ['Which planet has the Great Red Spot?', 'Jupiter'], ['What is the third planet from the Sun?', 'Earth'], ['Which planet is the hottest?', 'Venus'],
  ['How many planets are there in the solar system?', 'eight'], ['What is the Great Red Spot?', 'storm'],
  ['Who wrote Hamlet?', 'William Shakespeare'], ['Who painted the Mona Lisa?', 'Leonardo da Vinci'], ['Who painted Guernica?', 'Pablo Picasso'], ['Who discovered penicillin?', 'Alexander Fleming'],
  ['Who is the author of Macbeth?', 'Shakespeare'], ['Who wrote On the Origin of Species?', 'Charles Darwin'], ['What did Edvard Munch paint?', 'The Scream', 0.78],
  // typos
  ['What is the captial of France?', 'Paris', 0.6], ['capital of Frnace', 'Paris', 0.6], ['What is the currancy of Japan?', 'yen', 0.6], ['What is the capital of New Zeland?', 'Wellington', 0.6],
  // Turkish
  ["Fransa'nın başkenti neresidir", "Fransa'nın başkenti Paris'tir."], ["Yeni Zelanda'nın başkenti nedir?", "Yeni Zelanda'nın başkenti Wellington'dır."], ["Japonya'nın para birimi ne", "Japonya'nın para birimi Japon yenidir."],
  ["Almanya'nın başkenti neresidir?", "Almanya'nın başkenti Berlin'dir."], ["Türkiye'nin başkenti neresi?", "Türkiye'nin başkenti Ankara'dır."], ["Hindistan'ın başkenti nedir", "Yeni Delhi'dir"],
  ["Yunanistan'ın başkenti nedir?", "Atina'dır"], ["Rusya'nın başkenti nedir?", "Moskova'dır"], ["Avusturya'nın başkenti neresidir", "Viyana'dır"], ["ABD'nin başkenti nedir?", "Washington'dır"],
  ["Birleşik Krallık'ın başkenti nedir?", "Londra'dır"], ['Türkiye\'nin para birimi nedir?', 'Türk lirasıdır'], ["Brezilya'da hangi dil konuşulur?", "Portekizcedir"],
  ["İsviçre'nin resmi dilleri nelerdir?", 'Almanca, Fransızca, İtalyanca ve Romanşçadır'], ['Mısır hangi kıtadadır?', 'Afrika'], ['Türkiye hangi kıtada?', 'Asya ve Avrupa'],
  ['Wellington hangi ülkenin başkentidir?', "Wellington, Yeni Zelanda'nın başkentidir."], ['Paris hangi ülkenin başkenti?', 'Fransa'], ["Demirin simgesi nedir?", "Demirin simgesi Fe'dir."],
  ["altının simgesi nedir", "Altının simgesi Au'dur."], ["Karbonun atom numarası kaçtır?", "6'dır"], ['Atom numarası 79 olan element hangisi?', 'altın'], ['6 numaralı element hangisi?', 'karbon'],
  ["Fe hangi elementin simgesidir?", 'demir'], ["Kükürdün simgesi nedir?", "S'dir"], ['Hamlet\'i kim yazdı', 'William Shakespeare tarafından'], ["Mona Lisa'yı kim yaptı?", 'Leonardo da Vinci', 0.85],
  ['Penisilini kim buldu?', 'Alexander Fleming'], ['En büyük gezegen hangisidir?', 'Jüpiter'], ["Güneş Sistemi'nde kaç gezegen vardır?", 'sekiz'], ['Plüton gezegen mi?', 'cüce gezegen'],
  ["Mars'ın kaç uydusu var?", 'Phobos'], ["Güneş'e en yakın gezegen hangisidir?", 'Merkür'], ['Kızıl gezegen hangisidir?', 'Mars'], ['Büyük Kırmızı Leke hangi gezegende bulunur?', 'Jüpiter'],
  // Turkish typos and ASCII
  ['Fransanin baskenti nedir', "Paris'tir"], ["Turkiye'nin baskenti neresidir", "Ankara'dır"], ["Almayna'nın başkenti nedir?", "Berlin'dir", 0.6], ['Japonyanın para birimi ne', 'Japon yeni'], ['yunanistanin baskenti', 'Atina'],
];
// Yes/no on capitals and elements, Turkish consonant mutation, history, computer science, physics and landmark facts.
POSITIVE.push(
  ['Is Paris the capital of France?', 'Yes, Paris is the capital of France.'], ['Is Paris the capital of Germany?', 'No, the capital of Germany is Berlin.'],
  ['Is Sydney the capital of Australia?', 'No, the capital of Australia is Canberra.'], ['Is Canberra the capital of Australia?', 'Yes, Canberra is the capital of Australia.'],
  ['Is the capital of France Paris?', 'Yes'], ['Is Istanbul the capital of Turkey?', 'No, the capital of Turkey is Ankara.'], ['Is Peking the capital of China?', 'Yes, Beijing'],
  ['Is Cape Town the capital of South Africa?', 'three capital cities', 0.85], ['Is Au the symbol of gold?', 'Yes, the chemical symbol of gold is Au.'],
  ['Is Fe the symbol of gold?', 'No, the chemical symbol of gold is Au.'], ['Is the atomic number of carbon 6?', 'Yes'], ['Is the atomic number of carbon 7?', 'No, the atomic number of carbon is 6.'],
  ["Paris Fransa'nın başkenti mi?", "Evet, Paris Fransa'nın başkentidir."], ["Fransa'nın başkenti Paris midir?", 'Evet'], ["Almanya'nın başkenti Paris mi?", "Hayır, Almanya'nın başkenti Berlin'dir."],
  ["İstanbul Türkiye'nin başkenti mi?", "Hayır, Türkiye'nin başkenti Ankara'dır."], ["Avustralya'nın başkenti Sidney mi?", 'Canberra'], ['Altının sembolü Au mu?', 'Evet'],
  ['Altının sembolü Fe mi?', 'Hayır'], ["Karbonun atom numarası 6 mı?", "Evet, karbonun atom numarası 6'dır."], ["Karbonun atom numarası 7 mi?", 'Hayır'],
  // Turkish consonant mutation: k, p, t soften before a vowel suffix (ışık -> ışığın), without listing variants in the data
  // History, computer science, physics, oceans and landmarks, in wordings that are not in the data
  ['In what year did World War 2 end?', '1939 to 1945'], ['Ikinci Dünya Savaşı kaç yılında bitti?', '1945'], ['When did the Berlin Wall come down?', '9 November 1989'], ['Fransız Devrimi hangi yılda oldu?', '1789'],
  ['When was the Ottoman state established?', '1299'], ["Osmanlı İmparatorluğu'nu kim kurmuştur?", 'Osman'], ['When did Ataturk die?', '10 November 1938'], ['Atatürk kaç yılında doğdu?', '1881'],
  ['When was the first Moon landing?', '20 July 1969'], ['Who was the first person to walk on the Moon?', 'Armstrong'], ['Who first sailed around the world?', 'Elcano'], ['Who invented the printing press?', 'Gutenberg'],
  ['What does RAM stand for?', 'Random Access Memory'], ['RAM ne demek?', 'Rastgele Erişimli Bellek'], ['What does HTTPS stand for?', 'Secure'], ['How many bits in a byte?', '8 bits'], ['Bir bayt kaç bittir?', '8 bittir'],
  ['What is the time complexity of quicksort on average?', 'O(n log n)'], ['Binary search algoritmasının karmaşıklığı nedir?', 'O(log n)'], ['Who created Python?', 'Guido van Rossum'], ["Linux'u kim yaptı?", 'Linus Torvalds'],
  ['Who invented the World Wide Web?', 'Tim Berners-Lee'], ['What does a compiler do?', 'machine code'], ['What is an algorithm?', 'step-by-step'], ['What is the base of binary?', 'base-2'],
  ['What is the SI unit of capacitance?', 'farad'], ['Kapasitansın birimi nedir?', 'farad'], ['What is 0 Celsius in Kelvin?', '273.15'], ['How far is the Moon?', '384,400'], ['What is the value of Planck constant?', '6.626'],
  ['Which ocean is between Africa and Australia?', 'Indian Ocean'], ['Afrika ile Avustralya arasındaki okyanus hangisidir?', 'Hint Okyanusu'], ['Which ocean lies between Europe and America?', 'Atlantic'],
  ['In which country are the ruins of Machu Picchu?', 'Peru'], ['Taj Mahal hangi ülkede?', 'Hindistan'], ['Where is Hagia Sophia?', 'Istanbul'], ['In which country is the Brandenburg Gate?', 'Germany'], ['Titicaca Gölü nerededir?', 'Bolivya'],
  ['Işığın hızı nedir?', '299.792'], ['Isigin hizi nedir', '299.792'], ['Işığın hızı ne kadardır?', '299.792'], ["Kükürdün simgesi nedir?", 'S'],
);
const mutation = createKnowledge({ facts: [
  { id: 't-kitap', q: { en: ['Who invented the book?', 'Who made the first book?'], tr: ['Kitabı kim icat etti?', 'İlk kitabı kim yazdı?'] }, keys: [['kitap', 'book'], ['icat', 'invent', 'invented']], a: { en: 'x', tr: 'x' }, say: { en: 'Book fact.', tr: 'Kitap bilgisi.' } },
  { id: 't-renk', q: { en: ['What colour is the sky?', 'Which colour is the sky?'], tr: ['Gökyüzünün rengi nedir?', 'Gökyüzü hangi renktedir?'] }, keys: [['renk', 'colour'], ['gokyuzu', 'sky']], a: { en: 'blue', tr: 'mavi' }, say: { en: 'Sky colour fact.', tr: 'Gökyüzü rengi bilgisi.' } },
  { id: 't-agac', q: { en: ['What is the tallest tree?', 'Which tree is tallest?'], tr: ['En uzun ağaç hangisidir?', 'Hangi ağaç en uzundur?'] }, keys: [['agac', 'tree'], ['uzun', 'tall', 'tallest']], a: { en: 'x', tr: 'x' }, say: { en: 'Tree fact.', tr: 'Ağaç bilgisi.' } },
  { id: 't-park', q: { en: ['Where is the biggest park?', 'Which park is the biggest?'], tr: ['En büyük park nerede?', 'En büyük park hangisi?'] }, keys: [['park', 'parks'], ['biggest', 'buyuk']], a: { en: 'x', tr: 'x' }, say: { en: 'Park fact.', tr: 'Park bilgisi.' } },
] });
for (const [q, want] of [['Kitabı kim icat etti?', 'Kitap bilgisi.'], ['Kitabın icadı kim?', 'Kitap bilgisi.'], ['Gökyüzünün rengi nedir?', 'Gökyüzü rengi bilgisi.'], ['Gökyüzü rengi nedir', 'Gökyüzü rengi bilgisi.'],
  ['En uzun ağacı söyle', 'Ağaç bilgisi.'], ['Hangi ağaç en uzun?', 'Ağaç bilgisi.']]) {
  const a = answerFact(mutation, q, { lang: 'tr' });
  if (!a || a.text !== want) failures.push(`mutation: ${q} -> ${a?.text}`);
}
// Every row added in stage 2 answers each of its own paraphrases with its own text.
const NEW_ROW = /^(hist|cs|phys|ocean|land)-/;
let ownChecks = 0;
for (const f of tables.facts.filter((r) => NEW_ROW.test(r.id))) for (const lang of ['en', 'tr']) for (const q of f.q[lang]) {
  ownChecks++;
  const a = ask(q, { lang });
  if (!a || a.kind !== 'fact' || a.text !== f.say[lang] || a.confidence < 0.9) failures.push(`own paraphrase ${f.id} [${lang}] ${q} -> ${a?.text}`);
}
// Softening must not turn unrelated English words into matches ("part" and "pardon", "tent" and "tender").
const english = createKnowledge({ facts: [{ id: 't-part', q: { en: ['What is a spare part?', 'What does a part mean?'], tr: ['Yedek parça nedir?', 'Parça ne demek?'] }, keys: [['part', 'parts'], ['spare', 'yedek']], a: { en: 'x', tr: 'x' }, say: { en: 'Part fact.', tr: 'Parça bilgisi.' } }] });
assert.equal(answerFact(english, 'What is a spare pardon?'), null);
assert.equal(answerFact(english, 'What is a spare tender?'), null);

for (const [q, want, min = 0.9] of POSITIVE) {
  const a = ask(q, { lang: /[ğışçöüİ]|baskent|nedir|hangi|kim|para|kitada|simge|atom|gezegen|uydu/i.test(q) ? 'tr' : 'en' });
  if (!a) { failures.push(`null: ${q}`); continue; }
  if (!has(a, want)) failures.push(`${q} -> ${a.text}  (wanted ${want})`);
  else if (a.confidence < min) failures.push(`${q} confidence ${a.confidence} < ${min}`);
  else if (a.source !== 'know' || !Array.isArray(a.facts) || !a.facts.length || !Array.isArray(a.steps)) failures.push(`${q} bad shape`);
}

// Follow-ups: [[question, expected], ...] answered in sequence, each using the state of the previous answer.
const CHAINS = [
  [['What is the capital of France?', 'Paris'], ['And Japan?', 'Tokyo'], ['What about Germany?', 'Berlin'], ['What is its currency?', 'euro']],
  [['What is the capital of Japan?', 'Tokyo'], ['And its currency?', 'yen'], ['What language do they speak there?', 'Japanese'], ['Which continent is it in?', 'Asia']],
  [['What currency does Brazil use?', 'real'], ['And its capital?', 'Brasília'], ['And Argentina?', 'Buenos Aires']],
  [['What is the symbol for gold?', 'Au'], ['And silver?', 'Ag'], ['What is its atomic number?', '47'], ['How about iron?', '26']],
  [['Wellington is the capital of which country?', 'New Zealand'], ['And its currency?', 'New Zealand dollar']],
  [['Who wrote Hamlet?', 'Shakespeare'], ['And Guernica?', 'Picasso']],
  [['How many moons does Mars have?', 'Phobos'], ['And Earth?', 'Moon']],
  [["Fransa'nın başkenti nedir?", "Paris'tir"], ['Peki Japonya?', "Tokyo'dur"], ['Ya Almanya?', "Berlin'dir"], ['Para birimi ne?', 'avro']],
  [["Japonya'nın başkenti nedir?", "Tokyo'dur"], ['Dili ne?', 'Japonca'], ['Hangi kıtada?', 'Asya'], ['Peki başkenti?', 'Tokyo']],
  [["Brezilya'nın para birimi nedir?", 'Brezilya reali'], ['Peki Meksika?', 'Meksika pesosu'], ['Başkenti neresi?', 'Meksiko']],
  [['Altının simgesi nedir?', "Au'dur"], ['Peki gümüş?', "Ag'dir"], ['Atom numarası kaçtır?', "47'dir"]],
  [["Hamlet'i kim yazdı?", 'Shakespeare'], ['Peki Guernica?', 'Picasso']],
];
for (const chain of CHAINS) {
  let state = null;
  for (const [q, want] of chain) {
    const a = ask(q, { lang: /[ğışçöüİ]|baskent|nedir|peki|ya |ne\?|dili|kitada|kaç|gümüş/i.test(q) ? 'tr' : 'en', state });
    if (!a) { failures.push(`follow-up null: ${q}`); break; }
    if (!has(a, want)) failures.push(`follow-up ${q} -> ${a.text} (wanted ${want})`);
    state = a.state;
  }
}
// A complete new question ignores the state; a follow-up without a state is not answered.
assert.equal(ask('What is the capital of Italy?', { state: { src: 'know', kind: 'country', id: 0, rel: 'currency' } }).answer, 'Rome');
assert.equal(ask('And Japan?'), null);
assert.equal(ask('What is its currency?'), null);
assert.equal(ask('Para birimi ne?'), null);
assert.equal(ask('And Japan?', { state: { src: 'solve', kind: 'derivative' } }), null);

// Negative prompts: open, creative, opinion, chat, and questions about things the tables do not hold.
const NEGATIVE = [
  'What is the population of France?', 'Write a poem about Paris', 'Is Germany a good place to live?', 'Tell me about France', 'What do you think about Germany?', 'Hello', 'How are you?',
  'Who are you?', 'Tell me a joke', 'What is the meaning of life?', 'Write a story about a dragon', 'What is the capital of Narnia?', 'What is the capital of Paris?', 'What is the capital of Indiana?',
  'What is the currency of Atlantis?', 'Where is Paris?', 'What is the best country in the world?', 'Which country has the best food?', 'capital', 'What is the capital?', 'What is its capital?',
  'Is France the capital of Paris?', 'Is Paris, France the capital of Germany or Spain?', 'What is the capital of France and Germany?', 'What is the capital of France in 1900?', 'How many people live in Tokyo?', 'Who is the president of France?',
  'What is the largest city in Japan?', 'Compare France and Germany', 'Translate capital into French', 'What is the GDP of Japan?', 'Who wrote?', 'Who wrote a book about Paris?', 'Who painted the sky?',
  'What is the symbol for happiness?', 'What is the atomic number of love?', 'Is gold a good investment?', 'What is the second largest planet?', 'Is Jupiter the largest planet?', 'How hot is Venus?',
  'Which is better, Mars or Venus?', 'Give me a recipe for pasta', 'What is love?', 'What is 2+2?', 'Tell me about the Moon', 'What is the capital of France? Write a poem about it.',
  'Describe the flag of Japan', 'What is the capital of Korea?', 'What is the capital of New York?', 'Who wrote Hamlet in Spanish?', 'What is the largest moon of Saturn?', 'Which planet is the third hottest?',
  'Who invented the internet?', 'Capitals of Europe', 'Wellington', 'France', 'What is Python?', 'Who won World War 2?', 'What caused World War 1?', 'Is quicksort faster than merge sort?', 'How does binary search work?', 'When was Alexander the Great born?',
  "Fransa'nın nüfusu kaçtır?", 'Paris hakkında bir şiir yaz', 'Almanya yaşamak için iyi bir ülke mi?', 'Merhaba', 'Nasılsın?', 'Bana bir fıkra anlat', 'Japonya hakkında ne düşünüyorsun?',
  "Japonya'nın başkenti ve nüfusu nedir?", "Türkiye'nin en büyük şehri neresidir?", 'Hamlet hakkında ne düşünüyorsun?', 'Bana Fransa hakkında bilgi ver', "Fransa Paris'in başkenti mi?", "Paris Fransa mı?",
  'Hayatın anlamı nedir?', 'Mars ile Venüs arasındaki fark nedir?', 'Kim kazandı?', "Narnia'nın başkenti neresidir?", "Paris'in başkenti neresidir?", "Fransa'nın cumhurbaşkanı kimdir?",
];
for (const q of NEGATIVE) { const a = ask(q, { lang: /[ğışçöüİ]|nedir|midir|kaç|bana/i.test(q) ? 'tr' : 'en' }); if (a) failures.push(`should be null: ${q} -> ${a.text}`); }

// Turkish suffix helper
for (const [w, gen, cop] of [['Fransa', "Fransa'nın", "Fransa'dır"], ['Paris', "Paris'in", "Paris'tir"], ['Japonya', "Japonya'nın", "Japonya'dır"], ['Çin', "Çin'in", "Çin'dir"],
  ['Ürdün', "Ürdün'ün", "Ürdün'dür"], ['Kıbrıs', "Kıbrıs'ın", "Kıbrıs'tır"], ['Norveç', "Norveç'in", "Norveç'tir"], ['Peru', "Peru'nun", "Peru'dur"], ['Bern', "Bern'in", "Bern'dir"]]) {
  if (trGenitive(w) !== gen || trCopula(w) !== cop) failures.push(`suffix ${w}: ${trGenitive(w)} ${trCopula(w)}`);
}
assert.equal(trCopula('Au', { spell: true }), "Au'dur");
assert.equal(trCopula('6'), "6'dır");
assert.equal(trCopula('40'), "40'tır");
assert.equal(trGenitive('ABD'), "ABD'nin");

// Every country row answers for its own name in both languages.
let rowChecks = 0;
for (const c of kb.countries) {
  const a = ask(`What is the capital of ${c.name.en}?`), b = ask(`${c.name.tr} başkenti nedir`, { lang: 'tr' });
  rowChecks += 2;
  if (!a || !a.answer.includes(c.capital.en.split(',')[0])) failures.push(`row ${c.id} en: ${a?.text}`);
  if (!b || !b.answer.includes(c.capital.tr.split(',')[0])) failures.push(`row ${c.id} tr: ${b?.text}`);
}
for (const e of kb.elements) {
  const a = ask(`What is the symbol of ${e.name.en}?`), b = ask(`${e.name.tr} elementinin sembolü nedir`, { lang: 'tr' });
  rowChecks += 2;
  if (!a || a.answer !== e.symbol) failures.push(`element ${e.number} en: ${a?.text}`);
  if (!b || b.answer !== e.symbol) failures.push(`element ${e.number} tr: ${b?.text}`);
}

// Notes ranking with sample notes (the real notes file may be absent).
const sample = createKnowledge({ notes: [
  { id: 'mass-vs-weight', terms: { en: ['mass', 'weight'], tr: ['kütle', 'ağırlık'] }, en: { simple: 'Mass is how much stuff.', standard: 'Mass is the amount of matter; weight is the force of gravity on it.', technical: 'Mass is in kg; weight W = mg in newtons.' }, tr: { simple: 'Kütle madde miktarıdır.', standard: 'Kütle madde miktarı, ağırlık kütleye etki eden yerçekimi kuvvetidir.' } },
  { id: 'mass', terms: { en: ['mass'], tr: ['kütle'] }, en: { standard: 'Mass measures how much matter an object has.' }, tr: { standard: 'Kütle bir cismin madde miktarını ölçer.' } },
  { id: 'gravity', terms: { en: ['gravity', 'gravitation'], tr: ['yerçekimi'] }, en: { simple: 'Gravity pulls things together.' }, tr: { standard: 'Yerçekimi cisimleri birbirine çeker.' } },
  { id: 'black-hole', terms: { en: ['black hole'], tr: ['kara delik'] }, en: { standard: 'A black hole is a region where gravity is so strong that nothing escapes.' } },
] });
const ids = (q, lang = 'en') => findNotes(sample, q, { lang }).map((n) => n.id);
assert.deepEqual(ids('What is the difference between mass and weight?'), ['mass-vs-weight', 'mass']);
assert.equal(ids('explain mass')[0], 'mass');
assert.deepEqual(ids('Kütle ile ağırlık arasındaki fark nedir?', 'tr').slice(0, 1), ['mass-vs-weight']);
assert.equal(ids('Yerçekimi nedir?', 'tr')[0], 'gravity');
assert.equal(ids('What is a black hole?')[0], 'black-hole');
assert.deepEqual(ids('What is the capital of France?'), []);
assert.deepEqual(findNotes(sample, '', {}), []);
const rain = createKnowledge({ notes: [{ id: 'rain', terms: { en: ['rain'], tr: ['yağmur'] }, en: { standard: 'Rain is falling water.' } }] });
assert.deepEqual(findNotes(rain, 'What is a rainbow?').map((n) => n.id), []);
assert.deepEqual(findNotes(rain, 'Why does it rain?').map((n) => n.id), ['rain']);
assert.deepEqual(findNotes(rain, 'Yağmurda ne olur?', { lang: 'tr' }).map((n) => n.id), ['rain']);
assert.equal(findNotes(sample, 'mass and weight', { limit: 1 }).length, 1);
const top = findNotes(sample, 'mass and weight')[0];
assert.ok(top.score > findNotes(sample, 'explain mass')[0].score && Array.isArray(top.terms));
assert.match(noteText(top, 'en', 'simple'), /how much stuff/);
assert.match(noteText(top, 'en', 'technical'), /W = mg/);
assert.match(noteText(top, 'tr', 'technical'), /ağırlık/);
assert.match(noteText(findNotes(sample, 'black hole')[0], 'tr', 'simple'), /gravity is so strong/);
assert.equal(noteText(null), '');
// The engine must work without optional tables.
const bare = createKnowledge({});
assert.equal(answerFact(bare, 'What is the capital of France?'), null);
assert.deepEqual(findNotes(bare, 'mass'), []);
const countriesOnly = createKnowledge({ countries: tables.countries });
assert.match(answerFact(countriesOnly, 'capital of France').text, /Paris/);

// Speed: 1,000 questions over the full tables.
const pool = [...POSITIVE.map((p) => p[0]), ...NEGATIVE];
const t1 = performance.now();
for (let i = 0; i < 1000; i++) ask(pool[i % pool.length]);
const perMs = (performance.now() - t1) / 1000;
assert.ok(buildMs < 1500 && perMs < 15, `too slow: build ${buildMs.toFixed(0)} ms, ${perMs.toFixed(2)} ms/question`);

if (failures.length) {
  console.error(failures.join('\n'));
  assert.fail(`${failures.length} failure(s)`);
}
console.log(`mind_know ok: ${POSITIVE.length} positive (${POSITIVE.filter((p) => /[ğışçöü]|baskent|nedir|hangi|kim/.test(p[0])).length} Turkish), ${CHAINS.reduce((n, c) => n + c.length, 0)} chained, ${NEGATIVE.length} negative, ${rowChecks} row checks, ${ownChecks} new-fact paraphrase checks; build ${buildMs.toFixed(0)} ms, ${perMs.toFixed(2)} ms/question`);
