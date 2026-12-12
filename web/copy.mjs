import { observe } from './copy-features.mjs';
import { layers } from './copy-weights.mjs';

// A constrained decoder. Exactly one B I* span can be copied, never generated.
// Require every copied token to beat both alternatives. Otherwise show the
// intact sentence if the independent retrieval test can support it.
export function copyValue(query, sentence) {
  const row = observe(query, sentence);
  if (!row) return null;
  const { tokens, input } = row;
  let states = input;
  for (const {w,b} of layers) {
    states = states.map((_,i) => w.map((kernel, channel) => {
      let sum = b[channel];
      for (let j = 0; j < kernel.length; j++) {
        const x = states[i + j - (kernel.length >> 1)];
        if (!x) continue;
        for (let k = 0; k < x.length; k++) sum += kernel[j][k] * x[k];
      }
      return kernel.length > 1 ? Math.max(0, sum) : sum;
    }));
  }
  let start = -1, end = -1;
  for (let i=0; i<states.length; i++) {
    const logits = states[i];
    const tag = logits.indexOf(Math.max(...logits));
    if (!tag) continue;
    const mass = logits.reduce((s,x) => s + Math.exp(x - logits[tag]), 0);
    if (mass > 1 / 0.90 || input[i][0] || input[i][6]) return null;
    if (tag === 1 && start < 0) {
      // Never start midway through a place, a name or a descriptive phrase.
      if (i && !input[i-1][0] &&
          !/^(?:[:=]|is|was|are|were|called|named|says|reads|shows|now|at|in|to|with|use|chose|picked|assigned|make|artık|olarak|için|değer)$/iu.test(tokens[i-1][0])) return null;
      start = tokens[i].index;
    }
    else if (tag !== 2 || end !== i-1 || start < 0) return null;
    end = i;
  }
  if (start < 0) return null;
  const value = sentence.slice(start, tokens[end].index + tokens[end][0].length);
  // Do not shorten dates, ranges, dependent clauses or identifiers at a
  // low-confidence boundary. A value before its field needs a visible link.
  const tail = sentence.slice(start + value.length).trim();
  if (tail && !/^(?:[.!]+|now[.!]?|olsun[.!]?|(?:as|for|to|the|olarak|seçtim|kullan|belirledim)\b.*)$/iu.test(tail)) return null;
  if (/^(?:should|would|might|could|may|currently|actually|probably|belki|sanırım)\b/iu.test(value)) return null;
  if (/\b(?:but|and|or|ama|veya|ve)\b/iu.test(value)) return null;
  return value.length <= 96 && /[\p{L}\p{N}]/u.test(value) ? value : null;
}
