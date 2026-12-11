// Franok's app layer. One reply goes through four stages around the fixed model:
//   read     the user's words for cues (level, shape, length, code, creative) and follow-ups;
//   consult  exact solvers and the built-in knowledge, which answer directly when they are sure;
//   steer    the model: grounding facts in context with copy guidance, Helm heads set from the cues,
//            a forced reply start for code, loop and stop rules;
//   check    the reply: repetition and unfinished sentences removed, empty, off-topic, wrong-language or
//            self-repeating answers retried once, a grounded answer that dropped its fact replaced by the fact.
// The same function runs in the page (model = the worker) and in the evaluation (model = an in-process runner).
import { solve } from './solve.mjs';
import { createKnowledge, answerFact, findNotes, noteText } from './know.mjs';
import { tidy, tautology } from './decode.mjs';
import { fold, words, contentWords, guessLanguage, sentences, normalize, termMatch, STOP as STOP_WORDS } from './text.mjs';
import { buildPrompt } from '../session.mjs';
import { calculate } from '../calculator.mjs';
import { unknowable } from './premise.mjs';
import { runPython } from './pyeval.mjs';
import { plan as threadPlan, historyIds, relevance, REFER, dropLeadIn, standsAlone, reworkOf, reworkByHand, alreadySaid, changesTopic, textBias, mergeBias, VERY } from './converse.mjs';

export const KNOWLEDGE_FILES = ['countries', 'elements', 'space', 'works', 'facts', 'notes'];
export const DIRECT = 0.9, GROUND = 0.6;

// read(name) resolves to the parsed JSON of web/mind/knowledge/<name>.json; a missing table is skipped.
export async function loadKnowledge(read) {
  const tables = {};
  await Promise.all(KNOWLEDGE_FILES.map(async (name) => {
    try { tables[name] = await read(name); } catch { tables[name] = []; }
  }));
  const kb = createKnowledge(tables);
  kb.noteRows = new Map((tables.notes || []).map((row) => [row.id, row]));
  return kb;
}

const has = (re, s) => re.test(s);
const CUES = {
  simple: /\b(simpler|easier|more simply|daha basit|daha kolay|eli5|explain like i'?m (?:5|five)|like i'?m (?:5|five)|for (?:a )?(?:child|kid|kids|children|beginners?)|in simple (?:terms|words)|simply|in plain (?:english|words)|basit(?:çe|ce)?|sade(?:ce)? (?:bir )?dille|çocuğa|cocuga|çocuklara|5 yaşındaki|kolay anla)/iu,
  technical: /\b(technical|technically|precise(?:ly)?|formal(?:ly)?|rigorous(?:ly)?|for (?:an )?experts?|teknik|bilimsel olarak|uzman)/iu,
  steps: /\b(step[- ]by[- ]step|steps|walk me through|adım adım|adımlar|adimlar)\b/iu,
  list: /\b(list|bullet points|name (?:\d+|three|four|five|some)|give me (?:\d+|three|four|five|some)|listele|sırala|madde madde)\b/iu,
  brief: /\b(briefly|in brief|in one (?:sentence|line|word)|one[- ]word|short answer|tl;?dr|kısaca|kisaca|tek (?:cümle|kelime)|kısa(?:ca)? cevap)\b/iu,
  long: /\b(in detail|detailed|elaborate|thorough(?:ly)?|in depth|ayrıntılı|detaylı|uzun uzun)\b/iu,
  value: /\b(as a (?:number|decimal|fraction)|just the (?:number|answer)|only the (?:number|answer)|sadece (?:sayı|cevap|sonuç))\b/iu,
  creative: /\b(poem|joke|riddle|pun|rap|fıkra|şaka|bilmece|haiku|limerick|sonnet|story|micro-?story|tale|fable|lyrics|song|verse|slogan|şiir|siir|hikaye|hikâye|öykü|masal|şarkı|dize|kıta)\b/iu,
  maker: /\b(chart|graph|plot|diagram|histogram|pie|poster|flyer|banner|card|design|timer|countdown|alarm|stopwatch|convert|grafik|grafiği|tablo|afiş|poster|tasarla|zamanlayıcı|sayaç|alarm|dönüştür|çevir)\b/iu,
  conversion: /\b\d+(?:[.,]\d+)?\s*(?:km|mi|miles?|kg|lbs?|pounds?|°?[cf]|celsius|fahrenheit|cm|mm|m|meters?|inch(?:es)?|feet|ft|liters?|litres?|gallons?|oz|ounces?|hours?|minutes?|seconds?|saat|dakika|saniye|metre|litre)\b.*\b(?:to|in|into|kaç)\b/iu,
};

// Cues in the user's words, mapped onto Helm's heads. Explicit words win over the model's own reading.
export function read(text, lang = 'en') {
  const t = normalize(text);
  const out = { force: {}, creative: has(CUES.creative, t), maker: has(CUES.maker, t) || has(CUES.conversion, t), code: null, lines: 0 };
  if (has(CUES.simple, t)) out.force.level = 'simple';
  else if (has(CUES.technical, t)) out.force.level = 'technical';
  if (has(CUES.steps, t)) { out.force.format = 'steps'; out.force.reasoning = 'stepwise'; }
  else if (has(CUES.list, t)) out.force.format = 'list';
  if (has(CUES.brief, t)) out.force.length = 'brief';
  else if (has(CUES.long, t)) out.force.length = 'long';
  if (has(CUES.value, t)) out.force.format = 'value';
  // "Write a Python function def count_even(xs): ..." — the reply starts with that exact header.
  const def = /\bdef\s+([A-Za-z_]\w*)\s*\(([^()]*)\)\s*(?:->\s*[\w\[\], .]+)?\s*:/.exec(t);
  const fn = /\b(?:python|function|fonksiyon|kod|code)\b/i.test(t);
  if (def) out.code = { lang: 'python', header: `def ${def[1]}(${def[2].trim()}):` };
  else if (fn && /\b(write|implement|create|yaz|oluştur)\b/i.test(t) && /\bpython\b/i.test(t)) out.code = { lang: 'python', header: null };
  if (out.code) { out.force.format = 'code'; out.force.mode = 'code'; }
  const count = /\b(\d|two|three|four|five|six|iki|üç|dört|beş|altı)[- ](?:line|lines|satırlık|dizelik|dize|satır)\b/iu.exec(t);
  const numbers = { two: 2, three: 3, four: 4, five: 5, six: 6, iki: 2, 'üç': 3, 'dört': 4, 'beş': 5, 'altı': 6 };
  if (count) out.lines = Number(count[1]) || numbers[count[1].toLowerCase()] || 0;
  else if (/\bhaiku\b/i.test(t)) out.lines = 3;
  return out;
}

const LABELS = {
  en: { facts: 'Facts', question: 'Question' },
  tr: { facts: 'Bilgiler', question: 'Soru' },
};
// The text of a user turn as the model reads it: grounding facts first, then the question.
export function withContext(turn, lang) {
  if (turn.role !== 'user' || !turn.context) return turn.text;
  const l = LABELS[lang] || LABELS.en;
  return `${l.facts}: ${turn.context}\n\n${l.question}: ${turn.text}`;
}

const DONE_FAIL = new Set(['stop']);

// How well a candidate reply serves the question; higher is better. Penalties name the failed checks.
export function judge(question, reply, { lang, grounding = '', answer = '', creative = false, code = false } = {}) {
  const issues = [];
  const text = reply.trim();
  if (!text) return { score: -Infinity, issues: ['empty'] };
  const guess = code ? null : guessLanguage(text);
  if (guess && guess !== lang && words(text).length >= 4) issues.push('language');
  if (!creative && !code && tautology(question, text)) issues.push('tautology');
  if (answer && !fold(text).includes(fold(answer))) issues.push('dropped fact');
  const asked = new Set(contentWords(question).filter((w) => w.length > 2));
  if (!creative && !code && asked.size >= 2) {
    const said = contentWords(text);
    const ground = new Set(contentWords(grounding));
    const hit = said.some((w) => [...asked].some((a) => a === w || (a.length >= 5 && (w.startsWith(a.slice(0, 5)))))) || said.some((w) => ground.has(w));
    if (!hit) issues.push('off topic');
  }
  return { score: -issues.length * 2, issues };
}

const classIndex = (names, head, name) => names?.[head]?.indexOf(name) ?? -1;
// The Helm settings of each kind of rework (converse.mjs reworkOf()).
const BY_HAND = new Set(['shorter', 'sentence', 'list']);
const REWORK_HEADS = { sentence: { length: 'brief' }, shorter: { length: 'short' }, list: { format: 'list' }, poem: { length: 'short' }, funnier: {}, tone: {}, rephrase: {} };

// Words that ask for an explanation without naming what is explained.
const ASKING = ['explain', 'explanation', 'describe', 'define', 'definition', 'meaning', 'mean', 'work', 'happen', 'cause', 'form',
  'difference', 'differ', 'between', 'compare', 'versus', 'vs', 'simple', 'simply', 'term', 'word', 'plain', 'child', 'kid', 'five',
  'technical', 'detail', 'brief', 'short', 'idea', 'concept', 'tell', 'understand', 'like', 'example', 'basic', 'overview', 'really',
  'actually', 'exactly', 'please', 'thank', 'know', 'want', 'learn', 'help', 'quick', 'direct', 'answer', 'standard', 'level',
  'acikla', 'anlat', 'nedir', 'demek', 'nasil', 'neden', 'nicin', 'olusur', 'olur', 'calisir', 'fark', 'arasindaki', 'basit',
  'sade', 'cocuk', 'teknik', 'kisaca', 'ayrintili', 'kavram', 'anlam', 'ornek', 'tanim', 'nedeni', 'sebep', 'nelerdir', 'hakkinda',
  'bilgi', 'lutfen', 'yas', 'dille', 'sekilde', 'olarak', 'cevap', 'yanit', 'kisa'].map(fold);
const covered = (w, vocab) => vocab.some((v) => termMatch(w, v) || termMatch(v, w));
// A note grounds a reply only when it is what the message asks about: every content word is the note's own term or
// an asking word, a single-concept note matches on any of its terms, and a comparison note needs both of its sides
// (or two single notes stand in for it).
const AGAIN = ['it', 'this', 'that', 'again', 'more', 'less', 'simpler', 'easier', 'deeper', 'shorter', 'longer', 'way', 'differently',
  'bunu', 'onu', 'sunu', 'tekrar', 'daha', 'biraz', 'kolay', 'derin', 'uzun', 'farkli', 'yeniden', 'bir', 'kez'].map(fold);
export function isFollowUp(text) {
  const all = words(text);
  return all.length > 0 && all.length <= 10 && all.every((w) => STOP_WORDS.has(w) || covered(w, [...ASKING, ...AGAIN]));
}
export function pickNotes(found, text) {
  const content = contentWords(text).filter((w) => !/^\d+$/.test(w));
  const fits = (rows) => {
    const vocab = [...rows.flatMap((r) => [...(r.note.terms?.en || []), ...(r.note.terms?.tr || []), ...r.id.split('-')].flatMap((t) => words(t))), ...ASKING];
    return content.length > 0 && content.every((w) => covered(w, vocab));
  };
  const whole = (r) => {
    if (!r.id.includes('-vs-')) return true;
    const sides = r.id.split('-vs-').map((side) => side.split('-'));
    if (sides.every((side) => side.some((w) => content.some((c) => termMatch(c, w))))) return true;
    const terms = [...new Set((r.terms || []).map(fold))];
    if (terms.some((t) => /\s(vs\.?|versus|and|or|ile|ve|veya)\s/.test(t))) return true;
    // Two matched terms, neither inside the other, name both sides.
    return terms.filter((a) => !terms.some((b) => b !== a && a.includes(b))).length >= 2;
  };
  const pair = found.find((r) => r.id.includes('-vs-') && whole(r) && fits([r]));
  if (pair) return [pair];
  const singles = found.filter((r) => !r.id.includes('-vs-'));
  for (const r of singles) if (fits([r])) return [r];
  for (let i = 0; i < singles.length; i++) for (let j = i + 1; j < singles.length; j++) if (fits([singles[i], singles[j]])) return [singles[i], singles[j]];
  // A concept that lives only inside a comparison note ("what is a virus") is explained by that note.
  const half = found.find((r) => r.id.includes('-vs-') && fits([r]));
  return half ? [half] : [];
}

// Elliptical follow-ups ("And the smallest?", "And f(5)?", "What currency do they use?") rebuilt from the previous
// question: swap the slot the follow-up names, put the previous subject in place of a pronoun, or read both together.
const LEAD = /^(?:and|so|then|also|what about|how about|ok(?:ay)?|peki|ya|ve|bir de|o zaman)\b[\s,]*/i;
const PRONOUN = /\b(it|its|they|their|them|he|his|she|her|that one|this one|onun|bunun|onlar(?:ın)?|o)\b/i;
export function rewrites(text, prev) {
  const ask = String(text).trim(), before = String(prev ?? '').trim();
  if (!before || ask.split(/\s+/).length > 9) return [];
  const lead = LEAD.test(ask), pronoun = PRONOUN.test(ask);
  if (!lead && !pronoun) return [];
  const out = [];
  const slot = ask.replace(LEAD, '').replace(/^(?:the|a|an)\s+/i, '').replace(/[?.!]+$/, '').trim();
  const call = slot.match(/^([a-z])\s*\(([^()]+)\)$/i);
  if (call) out.push(before.replace(new RegExp(`\\b${call[1]}\\s*\\(([^()x]+)\\)`), `${call[1]}(${call[2]})`));
  else if (lead && slot && slot.split(/\s+/).length <= 3) {
    const tokens = before.split(/(\s+)/);
    const kind = (w) => (/^(?:\w+est|most|least|en)$/i.test(w) ? 'sup' : /^\p{Lu}/u.test(w) ? 'name' : /^\d/.test(w) ? 'num' : 'word');
    const head = slot.split(/\s+/)[0], want = kind(head);
    // Right to left: the slot a follow-up replaces is usually the last of its kind.
    for (let i = tokens.length - 1; i >= 0 && out.length < 4; i--) {
      const w = tokens[i].replace(/[?.!,]+$/, ''), tail = tokens[i].slice(w.length);
      if (!w.trim() || STOP_WORDS.has(fold(w)) || (i === 0 && want !== 'name') || kind(w) !== want) continue;
      out.push([...tokens.slice(0, i), slot + tail, ...tokens.slice(i + 1)].join(''));
    }
  }
  if (pronoun) {
    const subject = (before.match(/(?:^|\s)((?:\p{Lu}[\p{L}'’-]+)(?:\s+\p{Lu}[\p{L}'’-]+)*)/gu) || []).map((m) => m.trim()).filter((m) => m.length > 1).at(-1);
    if (subject) out.push(ask.replace(PRONOUN, (m) => (/^(its|their|his|her|onun|bunun|onların)$/i.test(m) ? subject + "'s" : subject)));
  }
  out.push(before.replace(/[?.!]*$/, '.') + ' ' + ask);
  return [...new Set(out)].filter((c) => c !== ask && c !== before);
}

// The parts that need no model: an exact solver or a sure fact answers directly; otherwise the fact and notes
// found become grounding. Runs before the weights are even loaded.
export function consult({ text, lang, state = {}, config, kb, reading = read(text, lang), force = {}, turns = [] }) {
  const first = consultOne({ text, lang, state, config, kb, reading, force, turns });
  if (first.direct || first.fact || first.notes.length || !state.ask || config.calculator === false) return withAsk(first, text);
  // A rewrite counts only when it answers something new: the old question alone must not be what answers it.
  const again = consultOne({ text: state.ask, lang, state: {}, config, kb }).direct?.text;
  for (const candidate of rewrites(text, state.ask)) {
    const next = consultOne({ text: candidate, lang, state: {}, config, kb, force });
    if (next.direct && next.direct.text !== again) return withAsk({ ...next, direct: { ...next.direct, rewritten: candidate } }, text);
  }
  return withAsk(first, text);
}
// Every reply remembers the message it answered, so the next one can lean on it.
const withAsk = (out, text) => (out.direct ? { ...out, direct: { ...out.direct, state: { ...(out.direct.state || {}), ask: text } } } : out);
function consultOne({ text, lang, state = {}, config, kb, reading = read(text, lang), force = {}, turns = [] }) {
  const tools = config.calculator !== false;
  const out = { direct: null, fact: null, notes: [] };
  if (!tools) return out;
  if (!reading.maker && !reading.creative && !reading.code) {
    // Facts about the user that were never given, and outcomes still in the future: say so instead of inventing.
    const unknown = unknowable(text, lang, turns.slice(0, -1));
    if (unknown) {
      out.direct = { text: unknown.text, route: 'know', tool: 'know', kind: unknown.kind, state: {} };
      return out;
    }
    let solved = null;
    // A Python snippet is run, not guessed: a small interpreter answers what it prints or raises.
    try { solved = runPython(text, { lang }); } catch { solved = null; }
    if (solved && solved.confidence >= DIRECT) {
      out.direct = { text: solved.text, route: 'solve', tool: 'solve', kind: 'python', state: {} };
      return out;
    }
    try { solved = solve(text, { lang, state: state.solve ?? null }); } catch { solved = null; }
    // A bare sum the calculator reads in full keeps the calculator's figure and its source line.
    const sum = solved?.kind === 'arithmetic' ? calculate(text, lang) : null;
    if (sum) {
      out.direct = { text: sum.text, route: 'solve', tool: 'calculator', kind: 'arithmetic', source: sum.expression, state: { solve: solved.state ?? null } };
      return out;
    }
    if (solved && solved.confidence >= DIRECT) {
      // Worked steps end on the result: a reader who skims to the bottom finds the answer there too.
      const last = solved.steps?.at(-1) ?? '', answer = String(solved.answer ?? '').trim();
      const close = solved.steps?.length && answer && !last.replace(/[−\s]/g, (c) => (c === '−' ? '-' : '')).includes(answer.replace(/\s/g, ''))
        ? '\n\n' + ((guessLanguage(text) ?? lang) === 'tr' ? 'Cevap: ' : 'Answer: ') + answer : '';
      out.direct = { text: solved.text + close, route: 'solve', tool: 'solve', kind: solved.kind, source: solved.expression, steps: solved.steps, state: { solve: solved.state ?? null } };
      return out;
    }
  }
  if (!kb || reading.maker || reading.code) return out;
  if (!reading.creative) {
    try { out.fact = answerFact(kb, text, { lang, state: state.know ?? null }); } catch { out.fact = null; }
    const styled = Object.keys(reading.force).length || Object.values(force).some(Boolean);
    if (out.fact && out.fact.confidence >= DIRECT && !styled) {
      out.direct = { text: out.fact.text, route: 'know', tool: 'know', kind: out.fact.kind, state: { know: out.fact.state ?? null } };
      return out;
    }
    if (out.fact && out.fact.confidence < GROUND) out.fact = null;
    try { out.notes = pickNotes(findNotes(kb, text, { lang, limit: 6 }), text); } catch { out.notes = []; }
    // "Explain it more simply", "daha teknik anlat": the note of the last reply, at the level now asked for.
    if (!out.notes.length && state.note && isFollowUp(text)) {
      const row = kb.noteRows?.get(state.note);
      if (row) out.notes = [{ id: row.id, terms: [], note: row }];
    }
  }
  return out;
}

// Thread's reading of the newest message (see converse.mjs), or the neutral reading when Thread is absent or fails.
export async function understand({ text, turns, lang, tok, thread = null, reading = read(text, lang) }) {
  const earlier = turns.slice(0, -1).filter((t) => t.text);
  const checks = [];
  let seen = null, history = [];
  if (thread && earlier.length) {
    try {
      history = historyIds(tok, earlier, thread.config);
      seen = await thread.read({ history, message: tok.encode(text) });
    } catch (error) {
      checks.push('thread unavailable: ' + (error?.message || error));
      seen = null;
    }
  }
  const course = threadPlan({ read: seen, history, text, lang, tok, config: thread?.config, bowBias: thread?.bowBias, reading });
  const told = course.act ? { act: course.act, confidence: +course.confidence.toFixed(3), topic: course.topic } : undefined;
  // How the message is taken: a rework of the last reply works on that reply; a message that leaves the topic
  // ("new topic: ...") reads alone; every other one is looked up by its words without the opening thanks or "ok".
  const previous = earlier.filter((t) => t.role === 'assistant').at(-1)?.text ?? '';
  const sure = (...acts) => course.confidence >= 0.5 && acts.includes(course.act);
  const fresh = changesTopic(text) || (standsAlone(text) && (sure('switch') || (course.act === 'new' && course.confidence >= VERY)));
  // After a change of topic Thread's word bias still leans on the old topic's words, so it is left out.
  if (fresh) Object.assign(course, { bias: [], heads: {}, minTokens: 0, topic: null });
  const kind = previous && !fresh ? reworkOf(text) ?? (sure('rewrite') ? 'rephrase' : null) : null;
  const asked = dropLeadIn(fresh ? text : course.standalone);
  return { seen, history, earlier, course, told, checks, previous, kind, fresh, asked };
}

/**
 * respond() produces one assistant reply.
 *   text, turns (the transcript up to and including the new user turn), lang, state ({ know, solve } from the
 *   previous reply), force (head -> class name locked by the user), config (settings()), kb, tok,
 *   model: { request(payload, expected, progress) }, planNames, session (worker session id),
 *   act(plan, text, lang): the app's tool handler for held decisions (calculator, language note, makers),
 *   onEvent(kind, data): 'status' | 'plan' | 'token' | 'restart' (a retry discards streamed text) | 'route' | 'thread'.
 *   thread: optional Thread layer { read({ history, message }) (sync or async), config, bowBias }; without it the
 *   reply is made exactly as before. understood: understand()'s result when the caller already has it.
 * Returns { text, route, checks, state, plan, done, made?, tool?, source?, context?, thread? }.
 */
export async function respond({ text, turns, lang, state = {}, force = {}, config, kb, tok, model, planNames, session, act, onEvent = () => {}, holdMin = 0.6, holdTools = [], thread = null, understood = null }) {
  const reading = read(text, lang);
  const checks = [];
  // 0. Thread reads the conversation: what the message does, what it refers back to, what the reply should say.
  understood ??= await understand({ text, turns, lang, tok, thread, reading });
  const { seen, earlier, course, told, previous, kind, fresh, asked } = understood;
  checks.push(...understood.checks);
  // A shorter version, one sentence or a list is made exactly from the last reply's own sentences.
  const exact = BY_HAND.has(kind) ? reworkByHand(kind, previous) : null;
  if (exact) {
    onEvent('route', { route: 'rework', kind });
    return { text: exact, route: 'rework', kind, checks: [...checks, 'reworked the last reply from its sentences'], state: { ...(state.note ? { note: state.note } : {}), ask: text }, ...(told ? { thread: told } : {}) };
  }
  const found = kind ? { direct: null, fact: null, notes: [] }
    : consult({ text: asked, lang, state, config, kb, reading: asked === text ? reading : read(asked, lang), force, turns });
  if (found.direct) {
    onEvent('route', { route: found.direct.route, kind: found.direct.kind });
    return { ...found.direct, checks, ...(told ? { thread: told } : {}) };
  }
  // A follow-up about the topic of the last answer is grounded in that topic's note even when its own words name
  // nothing the notes know ("what do plants need for it?" after photosynthesis).
  if (!fresh && course.topic && REFER.has(course.act) && !found.fact && !found.notes.length && config.calculator !== false && kb && !reading.maker && !reading.code) {
    try { found.notes = pickNotes(findNotes(kb, course.topic, { lang, limit: 6 }), course.topic); } catch { found.notes = []; }
  }
  const { fact } = found;
  let { notes } = found;
  // 2. Grounding: the facts the model should read before the question. A follow-up never reads out again what the
  // last reply said: "tell me more" moves to the note's technical level, and a note with nothing new is left out.
  const asksLevel = force.level || reading.force.level || course.heads.level;
  let level = asksLevel || (course.act === 'deeper' && course.confidence >= 0.5 ? 'technical' : 'standard');
  if (notes.length && previous) {
    const said = (t) => earlier.some((turn) => turn.role === 'assistant' && alreadySaid(t, turn.text));
    const fresher = (asksLevel ? [asksLevel] : [level, 'technical']).find((lv) => notes.some((n) => !said(noteText(n, lang, lv))));
    if (fresher) level = fresher;
    const kept = fresher ? notes.filter((n) => !said(noteText(n, lang, level))) : [];
    if (kept.length < notes.length) checks.push('left out a note an earlier reply already gave');
    notes = kept;
  }
  const grounding = [];
  if (fact) grounding.push(...(fact.facts?.length ? fact.facts : [fact.text]));
  for (const note of notes) grounding.push(noteText(note, lang, level));
  const context = grounding.filter(Boolean).join(' ').trim();
  const user = turns.at(-1);
  if (context) user.context = context;
  else delete user.context;
  // What the model reads: after a change of topic only the new message, after a follow-up the last exchange and the
  // message with its referent put in; a request to rework the last reply carries that reply as the text to work on.
  const spoken = kind ? dropLeadIn(text) : asked;
  const shown = kind ? earlier.slice(-2) : fresh ? [] : course.keep === null ? turns.slice(0, -1) : course.keep > 0 ? earlier.slice(-course.keep) : [];
  const promptTurns = [...shown, { ...user, text: spoken }];
  const route = context ? (fact ? 'ground-fact' : 'ground-note') : 'model';
  onEvent('route', { route });

  // 3. Steering: Helm heads from the cues (the user's locked keys win), decoding rules from the kind of request.
  const heads = { ...(kind ? REWORK_HEADS[kind] : course.heads), ...reading.force, ...Object.fromEntries(Object.entries(force).filter(([, v]) => v)) };
  if (context && !heads.level) heads.level = level;
  const forced = {};
  for (const [head, name] of Object.entries(heads)) {
    const index = classIndex(planNames, head, name);
    if (index >= 0) forced[head] = index;
  }
  const { ids } = buildPrompt(tok, promptTurns.map((t) => ({ ...t, text: withContext(t, lang) })), lang, config);
  onEvent('prompt', { ids });
  const maxTokens = config.maxNew;
  const base = { type: 'generate', session, ids, maxTokens, temperature: config.temperature, topP: config.topP, force: forced };
  // Thread's word bias steers the model toward what the answer should talk about; a copied note needs less of it.
  // A reworked reply also leans on the last reply's own words, so a poem or a funnier version keeps its subject.
  const lean = kind ? textBias(tok, previous) : [];
  const bias = mergeBias(context ? course.bias.map(([id, v]) => [id, +(v * 0.4).toFixed(3)]) : course.bias, lean);
  if (bias.length) base.bias = bias;
  // A copied note may end where the note ends; nothing else stops before the length the reading asked for.
  if (course.minTokens && !reading.code && !kind) base.minTokens = context ? Math.min(course.minTokens, Math.floor(tok.encode(context).length * 0.8)) : course.minTokens;
  // A shorter version or a list the hand could not make is guided to copy the last reply's own sentences.
  if (BY_HAND.has(kind)) base.copy = { seqs: [tok.encode(' ' + previous)], strength: 2, open: 1 };
  if (kind === 'shorter' && heads.length !== 'brief') base.stop = { sentences: 2 };
  if (kind === 'poem') base.maxTokens = Math.min(maxTokens, 64);
  if (context) {
    base.copy = { seqs: [tok.encode(' ' + context)], strength: 4, open: 1 };
    base.temperature = 0;
    base.maxTokens = Math.max(maxTokens, Math.min(256, tok.encode(context).length + 24));
  }
  // The header ends at its colon so the model writes the line break and indentation the way it learned them.
  if (reading.code?.header) base.prefix = tok.encode('```python\n' + reading.code.header);
  // A note is read out from its first word, so the copy is anchored there instead of spliced in later.
  else if (context && !fact) {
    const first = context.match(/^\S+/)?.[0];
    if (first) base.prefix = tok.encode(first).slice(0, 4);
  }
  // "In one sentence" ends after one sentence; "as a number" only fixes the format, since the working may come first.
  if (heads.length === 'brief' && !reading.code && !reading.force.reasoning) base.stop = { sentences: 1 };

  let plan = null, best = null;
  const run = async (ask) => {
    let streamed = '';
    const done = await model.request(ask, 'done', (kind, d) => {
      if (kind === 'plan' && !plan) { plan = d; onEvent('plan', d); }
      if (kind === 'token') { streamed += d.text; onEvent('token', d); }
      if (kind === 'prefill') onEvent('prefill', d);
    });
    return { done, streamed };
  };
  const attempts = context ? 1 : 2;
  for (let attempt = 0; attempt < attempts; attempt++) {
    let result;
    if (attempt === 0) {
      result = await run(holdTools.length ? { ...base, hold: { decision: holdTools, min: holdMin } } : base);
      if (result.done.reason === 'held') {
        const made = act?.(plan, text, lang) ?? null;
        if (made) return { ...made, route: 'tool', checks, state: { ask: text }, plan, done: result.done };
        // The tool could not read the message: the model answers after all, from the retained logits.
        result = await run(base);
      }
    } else {
      onEvent('restart', { reason: best.issues.join(', ') });
      result = await run({ ...base, seed: 1009 * attempt + 17, temperature: Math.max(0.6, base.temperature) });
    }
    const { done, streamed } = result;
    const cleaned = tidy((done.loop ? done.loop.text : streamed).trim(), { cut: done.reason === 'limit' || done.reason === 'loop' });
    const verdict = judge(asked, cleaned.text, { lang, grounding: context, answer: fact?.answer, creative: reading.creative, code: Boolean(reading.code) });
    if (cleaned.text && earlier.some((t) => t.role === 'assistant' && fold(t.text).trim() === fold(cleaned.text).trim())) {
      verdict.issues.push('repeated an earlier reply');
      verdict.score -= 2;
    }
    const score = verdict.score + (Number.isFinite(done.lp?.mean) ? done.lp.mean : -3) * 0.5 + (seen ? 0.5 * relevance(tok, seen, thread.bowBias, cleaned.text) : 0);
    const candidate = { text: cleaned.text, issues: verdict.issues, score, done, notes: cleaned.notes };
    if (!best || candidate.score > best.score) best = candidate;
    if (!verdict.issues.length || DONE_FAIL.has(done.reason)) break;
  }
  // A shorter version or a list the model could not make differently is made from the last reply's sentences.
  if (kind && (!best.text || best.issues.includes('repeated an earlier reply'))) {
    const made = reworkByHand(kind, previous);
    if (made) {
      checks.push('reworked the last reply from its sentences');
      best = { ...best, text: made, issues: [], notes: [] };
    }
  }
  for (const note of best.notes) checks.push(note);
  if (best.issues.length) checks.push(...best.issues.map((i) => 'flagged: ' + i));
  // A grounded answer that lost its fact is replaced by the fact itself.
  if (fact && best.issues.includes('dropped fact')) {
    checks.push('used the built-in fact');
    return { text: fact.text, route: 'know', kind: fact.kind, checks, state: { know: fact.state ?? null, ask: text }, plan, done: best.done, context, ...(told ? { thread: told } : {}) };
  }
  const nextState = { ...(fact ? { know: fact.state ?? null } : notes.length && context ? { note: notes[0].id } : {}), ask: text };
  const grounds = context ? (fact ? [fact.title ?? fact.answer ?? ''] : notes.map((n) => n.id.replace(/-vs-/g, ' vs ').replace(/-/g, ' '))).filter(Boolean) : [];
  return { text: best.text, route, grounds, checks, state: nextState, plan, done: best.done, context, ...(told ? { thread: told } : {}),
    uncertain: best.issues.length > 0 || (!context && best.done.lp?.mean < -1.6) };
}
