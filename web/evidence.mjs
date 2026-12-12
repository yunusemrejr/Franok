import { features, keys } from './evidence-features.mjs';
import { weights } from './evidence-weights.mjs';
import { fold } from './mind/text.mjs';
import { noteText } from './mind/know.mjs';
import { read } from './mind/mind.mjs';
import { reworkByHand } from './mind/converse.mjs';

const question = /^(?:please )?(?:what(?:'s| is| was| did| were| are)|who|where|when|which|how|can you (?:recall|remember)|do you remember|remind me|tell me my)\b|\b(?:neydi|nedir|ne|kacti|kimdi|hatirliyor musun|hatirla)\??$/;
const personal = /\b(?:my|our|i (?:told|gave|said|mentioned)|did i|earlier|remind me|remember|benim|bizim|adim|ismim|kodum|hatirliyor|demistim|soylemistim)\b/;
const factual = /^(?:what(?:'s| is| was| are| were)|who|where|when|which|how (?:many|much|old|far|long)|tell me (?:the|about)|is (?:the|it)|did|does|why|explain)\b|\b(?:kim|ne|kac|nedir|kimdir|neydi|nerede|hangi|neden|acikla)\b/;
const miss = (tr) => ({
  tool: 'missing', route: 'missing',
  text: tr ? 'Bu konuşmada bunu doğrulayan bir mesaj bulamadım.' : 'I couldn’t find that detail in your messages here.',
});

// Only original user statements may support a personal answer. A quote stays a
// quote, with a link to the unmodified source. A later retraction blocks stale hits.
export function recallEvidence(text, turns, lang) {
  const q = fold(text.trim()).replace(/[.!]+$/, '');
  if (q.length > 240 || q.includes('\n') || !question.test(q)) return null;
  const explicit = personal.test(q);
  const tr = lang === 'tr';
  // Keep general how-to questions out of the personal lookup path.
  if (/^(?:how (?:can|do|should|would)|what (?:can|should|would)|where can)\b/.test(q)) return null;
  const query = keys(q.replace(/^(?:what did i (?:ask|tell|say) (?:you )?to (?:call|use (?:for|as)) |what did i (?:name|call) )/, ''));
  if (!query.length || query.length > 8) return null;
  if (!explicit && !/\b(?:was|were|neydi|kacti|kimdi|previously)\b/.test(q)) return null;
  for (let i = turns.length-1; i >= 0; i--) {
    const turn = turns[i];
    if (turn.role !== 'user' || /^\s*\//.test(turn.text)) continue;
    for (const sentence of turn.text.split(/(?:\n+|(?<=[.!?])\s+)/u).reverse()) {
      if (!sentence.trim() || sentence.length > 480) continue;
      const x = features(query, sentence);
      if (!x[2] || x[7] || x[9]) continue;
      if (x[8]) return miss(tr);
      const score = 1/(1+Math.exp(-x.reduce((sum,v,j)=>sum+v*weights[j],0)));
      if (score < 0.8) continue;
      return { tool:'recall', route:'evidence', sources:[i], text:'“'+sentence.trim()+'”' };
    }
  }
  return explicit ? miss(tr) : null;
}

export function edgeEvidence(text, lang, found, understood, groundedOnly) {
  const tr = lang === 'tr', style = read(text, lang);
  const { kind, previous, asked } = understood;
  if (['shorter','sentence','list'].includes(kind)) {
    const revised = reworkByHand(kind, previous);
    if (revised) return { text:revised, route:'rework', kind, tool:'revision' };
  }
  if (/^(?:(?:please )?remember(?: that)? |my [^?!]{1,60} (?:is|was) |(?:benim )?(?:adım|ismim) |hatırla[: ,])/iu.test(text) && !text.includes('?')) {
    return { route:'noted', tool:'noted', text:tr ? 'Bu mesajı burada tekrar bulabilirim.' : 'I can look this up later in this chat.' };
  }
  if (found.fact?.confidence >= 0.9) return { text:found.fact.text, tool:'know', route:'know', state:{ know:found.fact.state, ask:asked } };
  const note = found.notes?.[0];
  if (note && !style.creative && !style.code && !style.maker) {
    const level = style.force.level || (understood.course?.act === 'deeper' ? 'technical' : 'standard');
    const body = noteText(note,lang,level);
    if (body) return { text:body, tool:'notes', route:'notes', state:{ note:note.id, ask:asked } };
  }
  if (groundedOnly) return { route:'missing', tool:'missing', text:tr
    ? 'Bu soruya mesajlarında veya yerel kaynaklarımda yanıt bulamadım.'
    : 'I couldn’t find an answer in your messages or my local sources.' };
  if (!style.code && !style.creative && !kind && !text.includes('\n') && factual.test(fold(text))) {
    return { route:'missing', tool:'missing', text:tr
      ? 'Yerel kaynaklarımda bunu doğrulayamadım. İlgili bilgiyi paylaşabilir veya modelden bir taslak isteyebilirsin.'
      : 'I couldn’t verify that from my local sources. Share a relevant detail or ask for an unverified draft.' };
  }
  return null;
}
