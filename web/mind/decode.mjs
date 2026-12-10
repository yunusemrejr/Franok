// Decoding controls that sit between the model's logits and the sampler: a fixed logit bias, copy guidance
// toward grounding text, loop detection and reply cleanup. Pure functions over token ids and logits.
import { fold, sentences, contentWords } from './text.mjs';

const END = 2;

// Natural log of the softmax probability of one token (temperature 1, the model's own belief).
export function logProb(logits, id) {
  let peak = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > peak) peak = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - peak);
  return logits[id] - peak - Math.log(sum);
}

// Copy guidance: when the reply has just written tokens that also occur in a grounding sequence, the token that
// follows them there gets a bonus that grows with the length of the match; tokens that start a word of the
// grounding text get a small bonus so copying can begin. A light pointer mechanism over the facts in context.
// Text of each token piece -> its id, built once per vocabulary.
const pieceIndexes = new WeakMap();
function pieceIndex(pieces) {
  let index = pieceIndexes.get(pieces);
  if (index) return index;
  const decoder = new TextDecoder();
  index = new Map();
  pieces.forEach((piece, id) => { const text = decoder.decode(piece || new Uint8Array()); if (text && !index.has(text)) index.set(text, id); });
  pieceIndexes.set(pieces, index);
  return index;
}

export function createGuide({ bias = [], copy = [], strength = 3, open = 1, pieces = null } = {}) {
  const fixed = new Map();
  for (const [id, delta] of bias) if (Number.isInteger(id) && Number.isFinite(delta)) fixed.set(id, (fixed.get(id) || 0) + delta);
  const seqs = copy.filter((s) => Array.isArray(s) && s.length).map((s) => s.filter((id) => Number.isInteger(id) && id >= 16));
  const where = new Map();
  seqs.forEach((seq, s) => seq.forEach((id, p) => {
    if (!where.has(id)) where.set(id, []);
    where.get(id).push([s, p]);
  }));
  // Sentence starts of the grounding. A copy anchored at one is followed at full strength; a match that began in
  // the middle of a sentence needs three agreeing tokens first, so the model's own words are not spliced onto
  // half of a claim it did not make. A reply's first token carries no leading space, so each sentence start also
  // answers to its space-less twin.
  const starts = seqs.map(() => new Set());
  const openers = new Set(), twin = new Map();
  if (pieces) {
    const decoder = new TextDecoder(), index = pieceIndex(pieces);
    seqs.forEach((seq, s) => seq.forEach((id, p) => {
      const before = p ? decoder.decode(pieces[seq[p - 1]] || new Uint8Array()) : '.';
      if (!/[.!?]["')\]]*\s*$/.test(before)) return;
      starts[s].add(p);
      if (open > 0) openers.add(id);
      const text = decoder.decode(pieces[id] || new Uint8Array()), bare = text.startsWith(' ') ? index.get(text.slice(1)) : undefined;
      if (bare === undefined || bare === id) return;
      twin.set(bare, id);
      if (!where.has(bare)) where.set(bare, []);
      where.get(bare).push([s, p]);
    }));
  }
  const same = (want, got) => want === got || twin.get(got) === want;
  const active = fixed.size || seqs.length;
  return {
    active: Boolean(active),
    apply(logits, generated) {
      for (const [id, delta] of fixed) if (id < logits.length) logits[id] += delta;
      if (!seqs.length) return;
      for (const id of openers) if (id < logits.length) logits[id] += open;
      // The reply opens with the grounding's first sentence, which carries its subject.
      if (!generated.length && seqs[0]?.length) {
        logits[seqs[0][0]] += strength;
        for (const [bare, id] of twin) if (id === seqs[0][0]) logits[bare] += strength;
      }
      const last = generated.at(-1);
      const best = new Map();
      let finished = false;
      for (const [s, p] of where.get(last) || []) {
        const seq = seqs[s];
        let k = 1;
        while (k < 8 && p - k >= 0 && generated.length - 1 - k >= 0 && same(seq[p - k], generated[generated.length - 1 - k])) k++;
        // A grounding sequence copied through to its last token: the reply has said what it had to say.
        const anchored = starts[s].has(p - k + 1);
        if (!anchored && k < 3) continue;
        if (p + 1 >= seq.length) { if ((k >= 3 || anchored) && s === seqs.length - 1) finished = true; continue; }
        const next = seq[p + 1], weight = anchored ? Math.max(k, 3) : k;
        if ((best.get(next) || 0) < weight) best.set(next, weight);
      }
      for (const [id, k] of best) logits[id] += strength * Math.min(k, 3) / 3 + (k >= 3 ? strength * 0.5 : 0);
      if (finished) logits[END] += strength * 1.5;
    },
  };
}

// Index where a reply starts repeating itself, or -1: the third copy of a 6-token run, or a second copy of a
// 14-token run. Cutting there keeps the first statement and drops the loop.
export function loopAt(ids) {
  const n = ids.length;
  for (const [size, copies] of [[14, 2], [6, 3]]) {
    if (n < size * copies) continue;
    const tail = ids.slice(n - size);
    const hits = [];
    for (let at = n - 2 * size; at >= 0 && hits.length < copies - 1; at--) {
      let same = true;
      for (let j = 0; j < size && same; j++) same = ids[at + j] === tail[j];
      if (same && (!hits.length || hits.at(-1) - at >= size)) hits.push(at);
    }
    if (hits.length >= copies - 1) return size === 14 ? n - size : hits[0];
  }
  return -1;
}

const terminal = /[.!?…]["')\]]?$/;
const overlap = (a, b) => {
  if (!a.size || !b.size) return 0;
  let shared = 0;
  for (const w of a) if (b.has(w)) shared++;
  return shared / Math.min(a.size, b.size);
};

// Cleans a finished reply: drops sentences that repeat an earlier one and everything after the first repeat,
// removes a trailing unfinished sentence when the reply was cut off, and closes an open code fence.
export function tidy(text, { cut = false } = {}) {
  let out = String(text ?? '').replace(/\s+$/u, '');
  const fences = (out.match(/^\s*```/gm) || []).length;
  if (fences % 2 === 1) return { text: out + '\n```', changed: true, notes: ['closed code'] };
  if (fences) return { text: out, changed: false, notes: [] };
  const notes = [];
  const parts = sentences(out);
  // Each sentence is a trimmed substring of the reply, so its end offset can be found in order.
  const ends = [];
  for (let cursor = 0, i = 0; i < parts.length; i++) {
    const at = out.indexOf(parts[i], cursor);
    cursor = (at < 0 ? cursor : at) + parts[i].length;
    ends.push(cursor);
  }
  const seen = [];
  let keep = parts.length;
  for (let i = 0; i < parts.length; i++) {
    const set = new Set(contentWords(parts[i]));
    if (set.size >= 3 && seen.some((s) => overlap(set, s) >= 0.8)) { keep = i; notes.push('removed repetition'); break; }
    seen.push(set);
  }
  if ((cut || keep < parts.length) && keep > 1 && !terminal.test(parts[keep - 1]) && !/^\s*(\d+[.)]|[-*•])\s/.test(parts[keep - 1])) {
    keep--;
    notes.push('removed unfinished sentence');
  }
  if (!notes.length || !keep) return { text: out, changed: false, notes: [] };
  return { text: out.slice(0, ends[keep - 1]).trim(), changed: true, notes };
}

// True when a reply restates the asked entity as its own answer ("The chemical symbol for gold is gold.").
export function tautology(question, reply) {
  const first = sentences(reply)[0] || '';
  const m = /\b(?:is|are|was|were|means)\s+(?:the\s+|a\s+|an\s+)?([\p{L}\p{N} ]{2,40}?)[.!]?$/iu.exec(first.trim());
  if (!m) return false;
  const answer = fold(m[1]).trim();
  if (!answer) return false;
  const subject = fold(first.slice(0, m.index));
  return subject.includes(answer) && fold(question).includes(answer);
}
