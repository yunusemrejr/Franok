import { defaults } from './config.mjs';
const wordPattern = /[\p{L}\p{M}\p{N}]+/gu;
const normalized = (s, lang) =>
  s
    .normalize('NFKC')
    .toLocaleLowerCase(lang === 'tr' ? 'tr' : 'en')
    .replace(/i\u0307/g, 'i');
export const terms = (text, lang = 'en') => normalized(text, lang).match(wordPattern) || [];
const lexicalCache = new WeakMap();
function indexedWords(turn, lang) {
  const cached = lexicalCache.get(turn);
  if (cached?.text === turn.text && cached.lang === lang) return cached;
  const tokens = terms(turn.text, lang),
    frequencies = new Map();
  for (const t of tokens) frequencies.set(t, (frequencies.get(t) || 0) + 1);
  const index = { text: turn.text, lang, frequencies, length: tokens.length };
  lexicalCache.set(turn, index);
  return index;
}
const locate = (text, term, lang) => {
  if (!term) return -1;
  for (const m of text.matchAll(wordPattern)) if (normalized(m[0], lang) === term) return m.index;
  return -1;
};
export function excerpt(text, term, lang, width = 240) {
  if (text.length <= width) return text;
  const at = locate(text, term, lang);
  const start = Math.max(0, Math.min(text.length - width, at - Math.floor(width / 4)));
  return (start ? '…' : '') + text.slice(start, start + width) + (start + width < text.length ? '…' : '');
}
export function retrieve(turns, query, count = 3, lang = 'en', encoder = null) {
  const needles = [...new Set(terms(query, lang))];
  if (!turns.length || !needles.length) return [];
  const docs = turns.map((turn, index) => ({ turn, index, words: indexedWords(turn, lang) }));
  const mean = docs.reduce((n, d) => n + d.words.length, 0) / docs.length || 1;
  const weighted = needles
    .map((term) => {
      const df = docs.reduce((n, d) => n + Number(d.words.frequencies.has(term)), 0);
      return { term, df, weight: Math.log1p((docs.length - df + 0.5) / (df + 0.5)) };
    })
    .sort((a, b) => b.weight - a.weight);
  const total = weighted.reduce((n, v) => n + v.weight, 0);
  const vector = encoder?.encode(query);
  const hasIdentifier = needles.some((t) => /\d/u.test(t));
  return docs
    .map(({ turn, index, words }) => {
      const matches = weighted.filter((v) => words.frequencies.has(v.term));
      const lengthPenalty = 1.2 * (0.25 + (0.75 * words.length) / mean);
      let lexical = 0;
      for (const v of matches) {
        const tf = words.frequencies.get(v.term);
        lexical += (v.weight * tf * 2.2) / (tf + lengthPenalty);
      }
      const semantic = vector ? encoder.score(vector, turn) : 0;
      // Preserve precise lookup for a short literal name or an alphanumeric identifier.
      const exact = matches.length === needles.length && (needles.length <= 2 || hasIdentifier);
      const score = vector ? semantic + (0.6 * lexical) / total + (exact ? 1 : 0) : lexical;
      return { turn, index, focus: matches[0]?.term, score, semantic, lexical };
    })
    .filter((v) => v.lexical > 0 || (vector && v.semantic >= 0.3))
    .sort((a, b) => b.score - a.score || b.index - a.index)
    .slice(0, count);
}
const recallCommand = /^\/(?:recall|hatırla|hatirla)(?:\s+([\s\S]+))?$/iu;
export function recallMessage(text, turns, lang) {
  const command = recallCommand.exec(text.trim());
  if (!command) return null;
  const query = command[1]?.trim();
  if (!query)
    return {
      text:
        lang === 'tr'
          ? 'Önceki mesajlarında aramak için /hatırla ve bir kelime yaz.'
          : 'Type /recall followed by a word from an earlier message.',
      sources: [],
    };
  const sourceIds = [];
  const messages = turns.filter((turn, index) => {
    if (turn.role !== 'user' || recallCommand.test(turn.text.trim())) return false;
    sourceIds.push(index);
    return true;
  });
  const hits = retrieve(messages, query, 3, lang);
  const quotes = hits.map(
    ({ turn, focus, index }) =>
      (lang === 'tr' ? 'Mesaj ' : 'Turn ') + (sourceIds[index] + 1) + ' · ' + excerpt(turn.text, focus, lang),
  );
  return {
    text:
      quotes.join('\n\n') ||
      (lang === 'tr'
        ? 'Önceki mesajlarında eşleşen kelime bulunamadı.'
        : 'No matching words in your earlier messages.'),
    sources: hits.map(({ index }) => sourceIds[index]),
  };
}
// The whole conversation, oldest turn first, in the order training uses:
// BOS, language, SYSTEM marker, system text and END, then USER text END and ASSISTANT text END per exchange.
// The prompt ends with ASSISTANT so the model writes the next reply.
const SYSTEM = 7, USER = 3, ASSISTANT = 4, END = 2;
export function buildPrompt(tok, turns, lang, config = {}) {
  const system = tok.encode(config.system?.trim() || defaults[lang] || defaults.en);
  const ids = [1, lang === 'tr' ? 6 : 5, SYSTEM, ...system, END];
  for (const turn of turns) {
    if (!turn.text) continue;
    ids.push(turn.role === 'user' ? USER : ASSISTANT, ...tok.encode(turn.text), END);
  }
  ids.push(ASSISTANT);
  return { ids };
}
