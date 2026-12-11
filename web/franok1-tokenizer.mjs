// Exact ByteLevel BPE tokenizer for Franok-1-255M-L3-A215M-MTP-Instruct (HF tokenizer.json).
// Matches HuggingFace tokenizers Sequence([Split(Qwen2-regex, Isolated), ByteLevel(add_prefix_space=false)]) + BPE.

const SPLIT_RE = /'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

const { BYTES_TO_UNICODE, UNICODE_TO_BYTES } = (() => {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n++);
    }
  }
  const b2u = new Array(256);
  const u2b = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    b2u[bs[i]] = ch;
    u2b.set(ch, bs[i]);
  }
  return { BYTES_TO_UNICODE: b2u, UNICODE_TO_BYTES: u2b };
})();

const UTF8_ENC = new TextEncoder();

function escapeRegex(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export class Franok1Tokenizer {
  constructor(spec) {
    const vocabObj = spec?.model?.vocab;
    if (!vocabObj || typeof vocabObj !== 'object') throw Error('Invalid Franok-1 tokenizer spec.');
    this.vocab = new Map(Object.entries(vocabObj));
    this.idToToken = new Array(this.vocab.size);
    for (const [tok, id] of this.vocab) this.idToToken[id] = tok;

    this.specialByContent = new Map();
    this.specialIds = new Set();
    for (const entry of Array.isArray(spec.added_tokens) ? spec.added_tokens : []) {
      if (typeof entry?.content !== 'string' || !Number.isInteger(entry.id)) continue;
      this.specialByContent.set(entry.content, entry.id);
      if (entry.special !== false) this.specialIds.add(entry.id);
      if (!this.vocab.has(entry.content)) this.vocab.set(entry.content, entry.id);
      this.idToToken[entry.id] = entry.content;
    }
    const specialList = [...this.specialByContent.keys()].sort((a, b) => b.length - a.length);
    this.specialRe = specialList.length ? new RegExp(specialList.map(escapeRegex).join('|'), 'g') : null;

    this.ranks = new Map();
    const merges = Array.isArray(spec?.model?.merges) ? spec.model.merges : [];
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : String(m).replace(' ', '\u0000');
      if (!this.ranks.has(key)) this.ranks.set(key, i);
    }
    this.cache = new Map();
    this.bosId = this.specialByContent.get('<|bos|>') ?? 1;
    this.eosId = this.specialByContent.get('<|end|>') ?? 2;
    this.userId = this.specialByContent.get('<|user|>') ?? 3;
    this.assistantId = this.specialByContent.get('<|assistant|>') ?? 4;
    this.abstainId = this.specialByContent.get('<|abstain|>') ?? 10;
  }

  bpe(piece) {
    const cached = this.cache.get(piece);
    if (cached) return cached;
    let word = Array.from(piece);
    if (word.length <= 1) {
      this.cache.set(piece, word);
      return word;
    }
    while (word.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.ranks.get(`${word[i]}\u0000${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx < 0) break;
      const first = word[bestIdx], second = word[bestIdx + 1], merged = first + second;
      const next = [];
      for (let i = 0; i < word.length; ) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          next.push(merged);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }
    if (this.cache.size > 32768) this.cache.clear();
    this.cache.set(piece, word);
    return word;
  }

  encodePlain(text, out) {
    if (!text) return;
    SPLIT_RE.lastIndex = 0;
    let match;
    while ((match = SPLIT_RE.exec(text)) !== null) {
      const bytes = UTF8_ENC.encode(match[0]);
      let encoded = '';
      for (let i = 0; i < bytes.length; i++) encoded += BYTES_TO_UNICODE[bytes[i]];
      for (const tok of this.bpe(encoded)) {
        const id = this.vocab.get(tok);
        if (id !== undefined) out.push(id);
      }
    }
  }

  encode(text, { allowSpecial = false } = {}) {
    const s = String(text ?? '');
    const out = [];
    if (!s) return out;
    if (!allowSpecial || !this.specialRe) {
      this.encodePlain(s, out);
      return out;
    }
    this.specialRe.lastIndex = 0;
    let cursor = 0, m;
    while ((m = this.specialRe.exec(s)) !== null) {
      if (m.index > cursor) this.encodePlain(s.slice(cursor, m.index), out);
      out.push(this.specialByContent.get(m[0]));
      cursor = m.index + m[0].length;
    }
    if (cursor < s.length) this.encodePlain(s.slice(cursor), out);
    return out;
  }

  tokenBytes(id) {
    const tok = this.idToToken[id];
    if (!tok) return new Uint8Array(0);
    const bytes = new Uint8Array(tok.length);
    let n = 0;
    for (let i = 0; i < tok.length; i++) {
      const b = UNICODE_TO_BYTES.get(tok[i]);
      if (b !== undefined) bytes[n++] = b;
    }
    return bytes.subarray(0, n);
  }

  decode(ids, { skipSpecial = true } = {}) {
    const decoder = new TextDecoder('utf-8', { fatal: false });
    let text = '';
    const byteChunks = [];
    const flushBytes = () => {
      if (!byteChunks.length) return;
      let total = 0;
      for (const c of byteChunks) total += c.length;
      const merged = new Uint8Array(total);
      let off = 0;
      for (const c of byteChunks) { merged.set(c, off); off += c.length; }
      byteChunks.length = 0;
      text += decoder.decode(merged, { stream: true });
    };
    for (const id of ids) {
      if (this.specialIds.has(id)) {
        flushBytes();
        if (!skipSpecial) text += this.idToToken[id] || '';
        continue;
      }
      byteChunks.push(this.tokenBytes(id));
    }
    flushBytes();
    text += decoder.decode();
    return text;
  }

  createStreamDecoder({ skipSpecial = true } = {}) {
    const decoder = new TextDecoder('utf-8', { fatal: false });
    return {
      push: (id) => {
        if (this.specialIds.has(id)) {
          const tail = decoder.decode();
          return skipSpecial ? tail : tail + (this.idToToken[id] || '');
        }
        const bytes = this.tokenBytes(id);
        return bytes.length ? decoder.decode(bytes, { stream: true }) : '';
      },
      flush: () => decoder.decode(),
    };
  }

  stripSpecial(text) {
    let out = String(text ?? '');
    if (!this.specialRe) return out;
    for (let prev = null; out !== prev; ) {
      prev = out;
      out = out.replace(this.specialRe, '');
    }
    return out;
  }

  buildPrompt(turns, { maxTurns = 16, maxCharsPerTurn = 8000 } = {}) {
    const valid = (Array.isArray(turns) ? turns : [])
      .filter((t) => t && (t.role === 'user' || t.role === 'assistant') && typeof t.text === 'string' && t.text.trim())
      .slice(-maxTurns);
    const ids = [this.bosId];
    for (const t of valid) {
      const clean = this.stripSpecial(t.text.trim().slice(0, maxCharsPerTurn));
      if (!clean) continue;
      ids.push(t.role === 'assistant' ? this.assistantId : this.userId);
      this.encodePlain(clean, ids);
      ids.push(this.eosId);
    }
    ids.push(this.assistantId);
    return ids;
  }
}
