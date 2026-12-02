import { retrieve, terms } from './session.mjs';

export const normalizeSense = text => text.normalize('NFKC').replaceAll('İ', 'i').toLowerCase().trim();

const idsForNormalized = (tokenizer, text) => tokenizer.encode(text).filter(id => id >= 16).slice(0, 160);
export const senseIds = (tokenizer, text) => idsForNormalized(tokenizer, normalizeSense(text));

export function createMeaningSearch({ tokenizer, sense }) {
  if (typeof tokenizer?.encode !== 'function' || typeof sense !== 'function')
    throw new TypeError('Meaning search requires a tokenizer and Sense callback.');
  const cache = new Map();

  function read(texts) {
    const keys = texts.map(normalizeSense);
    const missing = [...new Set(keys.filter(key => !cache.has(key)))];
    if (missing.length) {
      const rows = missing.map(normalized => idsForNormalized(tokenizer, normalized));
      const batch = Promise.resolve().then(() => sense(rows)).then(({ width, vectors, lang }) => {
        if (!Number.isInteger(width) || width <= 0 || !(vectors instanceof Float32Array) ||
            vectors.length !== width * rows.length || !(lang instanceof Float32Array) ||
            lang.length !== 2 * rows.length) throw new Error('Invalid Sense response shape.');
        return { width, vectors, lang };
      });
      missing.forEach((key, i) => {
        const value = batch.then(({ width, vectors, lang }) => ({
          vector: vectors.slice(i * width, (i + 1) * width),
          en: lang[2 * i],
          tr: lang[2 * i + 1],
        })).catch(error => {
          cache.delete(key);
          throw error;
        });
        cache.set(key, value);
      });
    }
    return Promise.all(keys.map(key => cache.get(key)));
  }

  return {
    async search(turns, query, limit = 20, lang = 'en') {
      if (!turns.length || !terms(query, lang).length || limit === 0) return [];
      // Snapshot texts before calling the worker so edits during the await do not change the ranking.
      const docs = turns.map(({ text }) => ({ text }));
      const [querySense, ...documentSense] = await read([query, ...docs.map(t => t.text)]);
      const vectors = new Map(docs.map((turn, i) => [turn, documentSense[i].vector]));
      const encoder = {
        encode: () => querySense.vector,
        score(queryVector, turn) {
          const document = vectors.get(turn);
          let dot = 0;
          for (let i = 0; i < queryVector.length; i++) dot += queryVector[i] * document[i];
          return dot;
        },
      };
      return retrieve(docs, query, limit, lang, encoder).map(({ index, focus, lexical }) => ({ index, focus, lexical }));
    },
    async language(text) {
      if (!normalizeSense(text)) return null;
      const [{ en, tr }] = await read([text]);
      return Math.max(en, tr) < 0.6 ? null : en >= tr ? 'en' : 'tr';
    },
  };
}
