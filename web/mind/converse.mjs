// What the Thread layer's reading of a turn means for the reply. Thread (web/thread.mjs) reads the recent
// conversation once per user message; this module turns its outputs into decisions:
//   act        what the message does: new, follow, deeper, simpler, rewrite, switch, correct, social;
//   topic      the words of earlier turns the message refers back to ("it" -> "photosynthesis");
//   standalone the message with that referent put in, used to look up solvers, facts and notes;
//   keep       how many earlier turns the model reads (none after a change of topic, the last exchange otherwise);
//   heads      Helm settings (a "deeper" reply is long, a "simpler" one is at the simple level);
//   bias       a logit bias over the words the reply should use, from Thread's bag-of-words head;
//   minTokens  how long a reply must run before it may end.
// Pure functions: the page and the evaluation call them with the same inputs.
import { fold, words, STOP, contentWords, sentences } from './text.mjs';

export { VERY };
export const REFER = new Set(['follow', 'deeper', 'simpler', 'correct']);
const SURE = 0.5;                         // an act below this probability keeps the default handling
const VERY = 0.8;                         // a "new" reading this sure may drop the earlier turns
const CARRY = 0.0;                        // a carry logit above this marks a token as referred to
const BIAS_TOP = 64, BIAS_MAX = 2.2;      // tokens the bias lifts, and the lift of the strongest one
// The word bias is off: on the dev conversations it added nothing (54 -> 55 of 90, within noise) and after a misread
// topic change it pulls the old topic's words in. The words head still ranks retries (relevance()).
const BIAS_ON = false;
const LETTER = /\p{L}/u;
const PRONOUN_EN = /\b(it|its|this|that|they|them|their|these|those)\b/i;
const ASKS_MORE = /\b(why|how|explain|describe|tell me about|what is the difference|compare|neden|niçin|nasıl|açıkla|anlat|farkı)\b/iu;

const startsWord = (tok, id) => tok.pieces[id]?.[0] === 0x20 || !LETTER.test(tok.decode([id]).charAt(0));

// A word or phrase at a word start; `open` leaves the end free for Turkish suffixes ("kısalt" -> "kısaltır mısın").
const at = (alternatives, open = false) => String.raw`(?<![\p{L}\p{N}])(?:${alternatives})` + (open ? '' : String.raw`(?![\p{L}\p{N}])`);

// Words that open a message without being part of what it asks: "Thanks. Different question: ...", "Tamam, yeni konu: ...".
const THANKS = String.raw`(?:thanks|thank you|thx|cheers|ok(?:ay)?|alright|all right|great|cool|nice|good|perfect|awesome|got it|i see|understood|sure|tamam|peki|güzel|harika|süper|anladım|oldu|teşekkürler|teşekkür ederim|sağ ?ol(?:un)?|eyvallah)(?:\s+(?:so much|very much|a lot|again|çok))?`;
const TURN = String.raw`(?:(?:a |an )?(?:new|different|another|next|unrelated|other|separate) (?:topic|question|subject|one)|(?:change|switch(?:ing)?) (?:the )?(?:topic|subject)|on (?:a |an )?(?:different|another|other|unrelated) (?:note|topic)|(?:let'?s|can we|could we) (?:talk about|switch to|move on to|change to|turn to) something (?:else|different)|something (?:else|different)|moving on|(?:başka|yeni|farklı|ayrı) (?:bir )?(?:soru|konu)|konu(?:yu)? değiştir(?:elim|eyim|iyorum)?|şimdi başka bir şey)`;
const LEAD_IN = new RegExp(String.raw`^\s*(?:${THANKS}|${TURN})(?:\s*[,.!;:]+|\s+[-–—])\s*`, 'iu');
const SEP = String.raw`(?:\s*[,.!;:]+|\s+[-–—])`;
const SWITCHES = new RegExp(String.raw`^\s*(?:${THANKS}${SEP}\s*)?${TURN}${SEP}`, 'iu');
// "New topic: ...", "Tamam, başka bir soru: ...": the message says itself that it leaves the conversation so far.
export const changesTopic = (text) => SWITCHES.test(String(text ?? ''));
// A message may leave the conversation only when it names something of its own and nothing in it points back:
// "What do soap and water do to them?" and "Sorry, I meant the animal" stay with the earlier turns whatever Thread reads.
const BACK = new RegExp(at(String.raw`it|its|they|them|their|theirs|these|those|there|he|she|him|her|his|same|o|onu|onun|ona|onlar|onları|onların|onlara|bunu|bunun|buna|bunlar|bunları|şunu|orada|oraya|oradan|aynı`), 'iu');
const CORRECTS = new RegExp(String.raw`^\s*(?:no|nope|sorry|actually|wait|hayır|yok|pardon|aslında)(?![\p{L}\p{N}])|` + at(String.raw`i meant|i mean|i was asking|not the|demek istedim|kastettim|kastetmiştim|onu demedim|yanlış anladın|yanlış anlaşıldı`), 'iu');
const FAREWELL = new RegExp(at(String.raw`bye|goodbye|see you|good night|take care|talk later|görüşürüz|hoşça kal|iyi geceler|iyi günler|kendine iyi bak`), 'iu');
const ONLY_THANKS = new RegExp(String.raw`^\s*(?:${THANKS})[\s,.!?]*$`, 'iu');
export function standsAlone(text) {
  const plain = dropLeadIn(String(text ?? ''));
  return contentWords(plain).length >= 2 && !BACK.test(plain) && !CORRECTS.test(String(text ?? '')) && !FAREWELL.test(plain) && !ONLY_THANKS.test(plain);
}
export function dropLeadIn(text) {
  const original = String(text ?? '');
  let rest = original;
  for (let i = 0; i < 4 && LEAD_IN.test(rest); i++) rest = rest.replace(LEAD_IN, '');
  rest = rest.trim();
  if (rest === original.trim() || words(rest).length < 2) return original;
  return rest.charAt(0).toLocaleUpperCase() + rest.slice(1);
}

// A request to rework the last reply rather than to ask something new: "make it shorter", "now as a haiku",
// "bunu madde madde yazar mısın". Each kind names the change; the order settles a message with two cues.
const REWORK = [
  ['sentence', new RegExp(at(String.raw`(?:in|as|into) (?:one|a single|1|a) (?:sentence|line)|in (?:a few|two|2|three|3) (?:sentences|lines)`) + '|' + at(String.raw`tek (?:cümle|satır)|bir cümle(?:de|yle|ile)|iki cümle`, true), 'iu')],
  ['shorter', new RegExp(at(String.raw`shorter|shorten|briefer|more concise|concisely|condense|summari[sz]e|sum (?:it|that|this) up|tl;?dr|fewer words|less words|cut (?:it|that) down|the short version`) + '|' + at(String.raw`kısalt|daha kısa|özetle|özetler|özet halinde`, true), 'iu')],
  ['list', new RegExp(at(String.raw`(?:as|in|into) (?:a )?(?:bullet(?:ed)? |numbered )?list|bullet(?: point)?s|list form|point by point|as steps`) + '|' + at(String.raw`madde madde|maddeler|madde halinde|liste halinde|listele|liste olarak`, true), 'iu')],
  ['poem', new RegExp(at(String.raw`poem|haiku|limerick|rhyme|rhyming|verse|sonnet`) + '|' + at(String.raw`şiir|haiku|kafiyeli|dörtlük`, true), 'iu')],
  ['funnier', new RegExp(at(String.raw`funny|funnier|humou?rous|more humou?r|witty|wittier|silly|sillier|playful`) + '|' + at(String.raw`komik|esprili|eğlenceli|mizahi`, true), 'iu')],
  ['tone', new RegExp(at(String.raw`more formal|formally|more casual|casually|friendlier|more polite|more professional`) + '|' + at(String.raw`daha resmi|resmi bir dil|daha samimi|daha kibar`, true), 'iu')],
  ['rephrase', new RegExp(at(String.raw`rephrase|reword|paraphrase|rewrite|say (?:it|that|this) (?:differently|another way)|in other words|different words`) + '|' + at(String.raw`başka (?:bir )?(?:şekilde|sözcüklerle|kelimelerle)|farklı (?:bir )?şekilde|yeniden yaz|tekrar yaz`, true), 'iu')],
];
const POINTS_BACK = new RegExp(at(String.raw`it|that|this|them|those|these|the (?:answer|reply|text|explanation|above|last one)`) + '|' + at(String.raw`bunu|onu|şunu|bunları|onları|yukarıdakini|cevabı|yanıtı|metni`), 'iu');
const OPENS_REWORK = new RegExp('^\\s*' + at(String.raw`now|ok(?:ay)?|and|then|again|please|can you|could you|would you|make|turn|put|write|redo|try|do|say|give|as|in|into|şimdi|peki|bir de|tekrar|lütfen`), 'iu');
const ASKS_ABOUT = /^\s*(?:what|why|how|who|when|where|which|is|are|was|were|does|did|do)\b/i;
// Verbs and fillers of a rework request: none of them is new content.
const REWORK_WORDS = new Set(['make', 'turn', 'put', 'write', 'redo', 'try', 'say', 'give', 'now', 'again', 'please', 'version', 'form',
  'way', 'bit', 'little', 'much', 'lot', 'more', 'less', 'one', 'style', 'tone', 'words', 'sentence', 'sentences', 'line', 'lines', 'list',
  'short', 'shorter', 'instead', 'can', 'could', 'would', 'yaz', 'yazar', 'yazabilir', 'yap', 'yapar', 'soyle', 'anlat', 'cevir', 'hale', 'getir',
  'biraz', 'daha', 'sekilde', 'olarak', 'misin', 'musun', 'lutfen', 'simdi', 'tekrar', 'kisa', 'madde', 'cumle', 'satir'].map(fold));
export function reworkOf(text) {
  const plain = dropLeadIn(text);
  const all = words(plain);
  if (!all.length || all.length > 14 || ASKS_ABOUT.test(plain)) return null;
  const hit = REWORK.find(([, re]) => re.test(plain));
  if (!hit) return null;
  // "Write a poem about the sea" asks for something new; "write that as a poem" and "now as a haiku" rework the reply.
  const cue = new Set(words(plain.match(hit[1])[0]));
  const rest = contentWords(plain).filter((w) => !cue.has(w) && !REWORK_WORDS.has(w));
  return POINTS_BACK.test(plain) || all.length <= 3 || (OPENS_REWORK.test(plain) && !rest.length) ? hit[0] : null;
}

// The reworked reply made from the last one without the model, for when the model only repeats it: its opening
// sentences for "shorter", its sentences as a list for "as a list".
export function reworkByHand(kind, previous) {
  const parts = sentences(String(previous ?? '')).map((s) => s.trim()).filter(Boolean);
  if (parts.length < 2) return null;
  if (kind === 'sentence') return parts[0];
  if (kind === 'shorter') return parts.slice(0, parts.length > 3 && words(parts[0]).length < 10 ? 2 : 1).join(' ');
  if (kind === 'list') return parts.slice(0, 6).map((s) => '- ' + s.replace(/[.;]+$/, '')).join('\n');
  return null;
}

// A bias toward the content words of a text: a reworked reply (a poem of it, a funnier one) keeps its subject. Only
// the first piece of each word is lifted, so the model starts the word and finishes it as it learned.
export function textBias(tok, text, value = 2, limit = 40) {
  const out = new Map(), seen = new Set();
  for (const w of String(text ?? '').match(/[\p{L}\p{N}][\p{L}\p{N}'’-]*/gu) || []) {
    const key = fold(w);
    if (key.length < 3 || STOP.has(key) || seen.has(key)) continue;
    seen.add(key);
    for (const form of new Set([' ' + w, ' ' + w.toLocaleLowerCase()])) {
      const id = tok.encode(form)[0];
      if (id >= 16) out.set(id, value);
    }
    if (seen.size >= limit) break;
  }
  return [...out];
}

// Two biases as one: the stronger lift of each token, at most 256 tokens (the runner's limit).
export function mergeBias(...lists) {
  const out = new Map();
  for (const list of lists) for (const [id, v] of list) out.set(id, Math.max(out.get(id) ?? -Infinity, v));
  return [...out].sort((a, b) => b[1] - a[1]).slice(0, 256);
}

// Whether a reply already says what a text says: most of the text's content words are in it.
export function alreadySaid(text, reply) {
  const want = [...new Set(contentWords(text))];
  if (!want.length || !reply) return false;
  const have = new Set(contentWords(reply));
  return want.filter((w) => have.has(w)).length / want.length >= 0.75;
}

// The ids each earlier turn contributes to Thread's input, matching training/thread/model.py layout().
export function historyIds(tok, turns, config) {
  return turns.slice(-config.HISTORY_TURNS).map((t) => ({ role: t.role === 'user' ? 'user' : 'assistant', ids: tok.encode(t.text) }));
}

// Phrases of earlier turns that Thread marked as referred to, strongest first, each widened to whole words.
export function carried(tok, history, read, config) {
  const found = [];
  let pos = 1;
  for (const turn of history.slice(-config.HISTORY_TURNS)) {
    const cap = turn.role === 'user' ? config.USER_TOKENS : config.ASSISTANT_TOKENS;
    const ids = turn.ids.slice(0, cap);
    const logit = (j) => read.carry[pos + 1 + j];
    for (let j = 0; j < ids.length; j++) {
      if (!(logit(j) > CARRY)) continue;
      let a = j, b = j;
      while (b + 1 < ids.length && (logit(b + 1) > CARRY || !startsWord(tok, ids[b + 1]))) b++;
      while (a > 0 && !startsWord(tok, ids[a])) a--;
      let peak = -Infinity;
      for (let k = a; k <= b; k++) peak = Math.max(peak, logit(k));
      const text = tok.decode(ids.slice(a, b + 1)).trim().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '');
      const content = words(text).filter((w) => !STOP.has(w));
      if (content.length) found.push({ text, peak, recency: pos });
      j = b;
    }
    pos += ids.length + 2;
  }
  const seen = new Set();
  return found
    .sort((x, y) => y.peak - x.peak || y.recency - x.recency)
    .filter((p) => { const k = fold(p.text); if (seen.has(k)) return false; seen.add(k); return true; });
}

// The message with its referent put in: "What do plants need for it?" -> "What do plants need for photosynthesis?".
export function standalone(text, topic, lang) {
  if (!topic) return text;
  const have = new Set(words(text));
  if (words(topic).every((w) => have.has(w))) return text;
  if (lang !== 'tr' && PRONOUN_EN.test(text))
    return text.replace(PRONOUN_EN, (m) => (/^(its|their)$/i.test(m) ? topic + "'s" : topic));
  return text.replace(/[\s?.!]*$/, '') + ' (' + topic + ')' + (/[?]\s*$/.test(text) ? '?' : '');
}

// A logit bias toward the words this conversation makes likely, over and above how common they are.
export function vocabularyBias(tok, read, bowBias, { scale = 1, boost = [] } = {}) {
  const n = read.bow.length, top = [];
  for (let id = 16; id < n; id++) {
    const v = read.bow[id] - bowBias[id];
    if (top.length === BIAS_TOP && v <= top[BIAS_TOP - 1][1]) continue;
    const text = tok.decode([id]).trim();
    if (!LETTER.test(text) || STOP.has(fold(text))) continue;
    let k = top.length;
    while (k > 0 && top[k - 1][1] < v) k--;
    top.splice(k, 0, [id, v]);
    if (top.length > BIAS_TOP) top.pop();
  }
  if (!top.length) return [];
  const hi = top[0][1], lo = top.at(-1)[1], span = hi - lo || 1;
  const out = new Map(top.map(([id, v]) => [id, +(scale * BIAS_MAX * (0.25 + 0.75 * (v - lo) / span)).toFixed(3)]));
  for (const id of boost) out.set(id, Math.max(out.get(id) ?? 0, +(scale * BIAS_MAX).toFixed(3)));
  return [...out].slice(0, 256);
}

// How well a reply uses the words Thread expected: the mean conversation-specific score of its content tokens.
export function relevance(tok, read, bowBias, reply) {
  if (!read || !reply) return 0;
  let sum = 0, n = 0, mean = 0;
  for (let id = 16; id < read.bow.length; id++) mean += read.bow[id] - bowBias[id];
  mean /= read.bow.length - 16;
  for (const id of new Set(tok.encode(reply))) {
    const text = tok.decode([id]).trim();
    if (id < 16 || !LETTER.test(text) || STOP.has(fold(text))) continue;
    sum += read.bow[id] - bowBias[id] - mean;
    n++;
  }
  return n ? sum / n : 0;
}

/**
 * plan(): Thread's reading of the newest user message turned into the reply's settings.
 *   read      thread.read() output for (history, message), or null when Thread is unavailable;
 *   history   historyIds() of the earlier turns; text, lang: the new message; reading: mind.read() cues.
 */
export function plan({ read, history, text, lang, tok, config, bowBias, reading = { force: {} } }) {
  const none = { act: null, confidence: 0, topic: null, standalone: text, keep: null, heads: {}, bias: [], minTokens: 0 };
  if (!read) return none;
  const act = read.top, confidence = read.probs[config.ACTS.indexOf(act)];
  // Evaluation only: parts of the plan left out to measure what each one adds (eval/converse/run.mjs --ablate).
  const off = new Set(config.ABLATE || []);
  // follow, deeper, simpler and correct all lean on the earlier turns, so together they make a reading sure.
  const group = REFER.has(act) ? config.ACTS.reduce((sum, name, i) => sum + (REFER.has(name) ? read.probs[i] : 0), 0) : confidence;
  const sure = group >= SURE;
  const phrases = history.length ? carried(tok, history, read, config) : [];
  // An unsure reading changes nothing about context or referents: the reply is made as without Thread.
  const refers = sure && REFER.has(act);
  const topic = refers ? phrases[0]?.text ?? null : null;
  const heads = {};
  let minTokens = 0;
  const asked = reading.force || {};
  if (sure && act === 'deeper') { if (!asked.length) heads.length = 'long'; minTokens = 60; }
  if (sure && act === 'simpler') { if (!asked.level) heads.level = 'simple'; minTokens = 24; }
  if (!asked.length && !heads.length && ['new', 'follow', 'correct', 'switch'].includes(act) && ASKS_MORE.test(text)) {
    heads.length = 'medium';
    minTokens = 32;
  }
  if (asked.length === 'brief') minTokens = 0;
  // Only a sure change of topic drops the earlier turns: a follow-up misread as new must keep its context.
  const leaves = act === 'rewrite' || (standsAlone(text) && (act === 'switch' || (act === 'new' && confidence >= VERY)));
  const keep = !sure || off.has('context') ? null : leaves ? 0 : act === 'new' ? null : 2;
  const boost = topic ? tok.encode(' ' + topic).filter((id) => LETTER.test(tok.decode([id]))).slice(0, 6) : [];
  const bias = act === 'social' || off.has('bias') || !BIAS_ON ? [] : vocabularyBias(tok, read, bowBias, { boost });
  if (off.has('length')) { delete heads.length; minTokens = 0; }
  return { act, confidence: sure ? Math.max(confidence, group) : confidence, topic, standalone: standalone(text, topic, lang), keep, heads, bias, minTokens };
}
