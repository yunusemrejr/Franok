import { isPassage } from './passages.mjs';
import { copyValue } from './copy.mjs';
import { features, keys } from './evidence-features.mjs';
import { weights } from './evidence-weights.mjs';
import { fold, sentences } from './mind/text.mjs';
import { noteText } from './mind/know.mjs';
import { read } from './mind/mind.mjs';
import { reworkByHand } from './mind/converse.mjs';

const question = /^(?:please )?(?:what|who|where|when|which|how|can you (?:recall|remember)|do you remember|remind me|tell me my)\b|\b(?:neydi|neredeydi|nedir|ne|kac|kacti|kimdi|hatirliyor musun|hatirla|sectim|istedim|kayitli|belirledim)\??$/;
const personal = /\b(?:my|our|i (?:told|gave|said|mentioned)|did i|earlier|remind me|remember|benim|bizim|adim|ismim|kodum|hatirliyor|demistim|soylemistim|sectim|istedim|kayitli|belirledim|did we|we (?:chose|picked|selected|set|assigned)|recorded (?:under|for))\b/;
const factual = /^(?:what(?:'s| is| was| are| were)|who|where|when|which|how (?:many|much|old|far|long)|tell me (?:the|about)|is (?:the|it)|did|does|why|explain)\b|\b(?:kim|ne|kac|nedir|kimdir|neydi|nerede|hangi|neden|acikla)\b/;
// Cover indirect questions and inflected question words. Preserve requests
// to create, edit, brainstorm or help even when phrased as questions.
export function needsSource(text) {
  const q=fold(text.trim());
  if (!q || q.includes('\n') || q.includes('```')) return false;
  if (/^how (?:do you|does one) (?:define|measure|calculate)\b/.test(q)) return true;
  if (/\b(?:how to|how (?:can|do|should|could) (?:i|we|you)|give me ideas|help me|debug|refactor|proofread|yardimci olur musun)\b/.test(q)) return false;
  if (/^(?:(?:can|could|would|will) you |please )?(?:help|draft|compose|imagine|write|rewrite|suggest|brainstorm|translate|summari[sz]e|edit|proofread|plan|invent|create|design|generate|recommend|make|give me (?:some |a few )?ideas)\b/.test(q)
    || /^(?:how (?:can|should|could|do|would) (?:i|we)|what (?:can|should|could|would) (?:i|we|you)|how are you|who are you|what(?:'s| is) your name|can you help|could you help|do you (?:think|like)|what do you think|nasilsin|sen kimsin)\b/.test(q)
    || /\b(?:yazar|yazabilir|hazirlar|hazirlayabilir|onerir|onerebilir|cevirir|cevirebilir|ozetler|ozetleyebilir|duzeltir|yardim eder) misin\b|\b(?:nasil yapabilirim|ne onerirsin|ne dusunuyorsun)\b/.test(q)) return false;
  return factual.test(q) || /^(?:name|state|define|give the|how (?:fast|tall|deep|wide|high)|where|what|which|who|when)\b/.test(q)
    || (q.endsWith('?') && /\b(?:what|which|whose|who|when|where|why|how|will|would|is|are|was|were|has|have|does|did|can|could|true|ne|nere\w*|ne(y[iu]|dir)|kim\w*|kac\w*|hangi\w*|neden|nasil|mi|mu|midir|mudur|miydi|muydu|nedir|niye)\b/.test(q));
}
const miss = (tr) => ({
  tool: 'missing', route: 'missing',
  text: tr ? 'Bu konuşmada bunu doğrulayan bir mesaj bulamadım.' : 'I couldn’t find that detail in your messages here.',
});

// Only original user statements may support a personal answer. A quote stays a
// quote, with a link to the unmodified source. A later retraction blocks stale hits.
function replacement(text) {
  const command = text.trim().replace(/[.!…]+$/u, '').trim();
  const match = /^(?:(?:actually[, ]+)?make that |(?:please )?(?:change|set|update) (?:that|it) to )(.+)$/iu.exec(command)
    || /^(?:onu|bunu) (.+) olarak değiştir$/iu.exec(command);
  if (!match) return null;
  const value = match[1].trim();
  if (!/^[\p{L}\p{N}][\p{L}\p{N}’' :_-]{0,79}$/u.test(value)
      || /\b(?:not|maybe|instead|or|and|belki|degil|veya|ve|iptal)\b/.test(fold(value))) return { value:null };
  return { value };
}

export function recallEvidence(text, turns, lang) {
  let q = fold(text.trim()).replace(/[.!]+$/, '');
  // A short follow-up can reuse the previous lookup question. Never use an
  // assistant's answer as evidence, even when that answer has a source link.
  let end = turns.length;
  while (/^(?:what was (?:that|it) again|and what is it now|tekrar soyler misin|peki simdi ne)\??$/.test(q)) {
    const last = turns[end-1], asked = turns[end-2];
    if (last?.role !== 'assistant' || last.route !== 'evidence' || asked?.role !== 'user') return null;
    q = fold(asked.text.trim()).replace(/[.!]+$/, '');
    end -= 2;
  }
  if (q.length > 240 || q.includes('\n') || !question.test(q)) return null;
  const explicit = personal.test(q);
  const tr = lang === 'tr';
  // Keep general how-to questions out of the personal lookup path.
  if (/^(?:how (?:can|do|should|would)|what (?:can|should|would)|where can)\b/.test(q)) return null;
  const latest = /\b(?:current|latest|guncel|su anki)\b/.test(q);
  const subject = q
    .replace(/\b(?:current|latest|guncel|su anki)\b/g, '')
    .replace(/\b(?:only (?:the )?(?:answer|value)|just the (?:answer|value)|sadece (?:cevabi|degeri))\b/g, '')
    .replace(/\b(?:entry|value)?\s*(?:is |was )?recorded (?:under|for)\b/g, '')
    .replace(/\b(?:did (?:i|we) )?(?:choose|pick|select|assign|set|chose|picked|selected|assigned)\b/g, '')
    .replace(/\b(?:neredeydi|basliginin|altinda|hangi|deger|degeri|kayitli|icin|neyi|sectim|belirledim|istedim|kullanmani|yazmani|secmemi)\b/g, '');
  const query = keys(subject.replace(/^(?:what did i (?:ask|tell|say) (?:you )?to (?:call|use (?:for|as)) |what did i (?:name|call) )/, ''));
  if (!query.length || query.length > 8) return null;
  if (!explicit && !latest && !/\b(?:was|were|neydi|neredeydi|kacti|kimdi|previously)\b|\b\w+(?:im|um|am|em) kac\??$/.test(q)) return null;
  let retractPrevious = false, revision = null;
  for (let i = turns.length-1; i >= 0; i--) {
    const turn = turns[i];
    if (turn.role !== 'user') continue;
    if (isPassage(turn.text) || /^\s*\//.test(turn.text)) {
      revision = null;
      retractPrevious = false;
      continue;
    }
    if (/^(?:please )?(?:(?:forget|ignore|disregard|delete|cancel) (?:that|it|my (?:last|previous) (?:note|message))|(?:bunu|onu|son mesajimi) unut)[.! ]*$/.test(fold(turn.text.trim()))) {
      retractPrevious = true;
      continue;
    }
    const edit = replacement(turn.text.trim());
    if (edit) {
      revision ??= { ...edit, index:i };
      continue;
    }
    const retracted = retractPrevious, change = revision;
    revision = null;
    retractPrevious = false;
    if (query.length === 2 && query.includes('home') && query.includes('city') &&
        /^(?:i|we) (?:just |recently |have )?moved to /i.test(turn.text.trim())) return miss(tr);
    const statements = turn.text.split(/\n+/).flatMap(sentences);
    for (const original of statements.reverse()) {
      const sentence = original.replace(/^(?:düzeltme|correction)\s*:\s*/iu, '');
      if (!sentence.trim() || sentence.length > 480) continue;
      const x = features(query, sentence);
      if (!x[2]) continue;
      const s = fold(sentence.trim());
      if (/^(?:(?:can|could|would) you )?(?:please )?(?:delete|forget|remove|revoke|disregard|cancel|ignore)\b/.test(s)) return miss(tr);
      if (x[7] || x[9]) continue;
      // Turkish “not” (note) is a noun. Do not discard it as English negation.
      if (tr && query.includes('not')) x[8] = features(query, s.replace(/\bnot\b/g, ''))[8];
      if (retracted || x[8] || /\b(cancel(?:led|ed)?|revoke[ds]?|delete[ds]?|remove[ds]?|withdrawn|disregard|invalid|outdated|obsolete|expired|wrong|incorrect|tentative|possibly|probably|perhaps|may be|could|should|would|unsure|sanirim|previous|former|iptal|sil|gecersiz|yanlis|eski|olabilir)\b/.test(s)) return miss(tr);
      // A field embedded in a different label does not identify the owner.
      if (query.length === 1 && query[0] === 'name' && !/\b(?:my|our) name\b/.test(s)) continue;
      if (query.length === 1 && query[0] === 'adim' && !/\b(?:adim|ismim)\b/.test(s)) continue;
      const value = copyValue(query, sentence);
      const update = /\b(?:change[ds]?|updated?|set|switch|correct(?:ion)?|instead|actually|artik|yeni|degistir|duzelt|guncelle)\b/.test(s);
      const assigned = /\b(?:use|chose|picked|assigned|selected|went with|kullan|sectim|belirledim)\b/.test(s);
      const score = 1/(1+Math.exp(-x.reduce((sum,v,j)=>sum+v*weights[j],0)));
      if (!value && update) return miss(tr);
      if (score < 0.8 && !(value && (update || assigned || /[:=]/.test(s)))) continue;
      if (change) {
        if (!change.value || !value || statements.length !== 1 || /[,;]|\b(?:and|ve)\b/.test(s)) return miss(tr);
        return { tool:'recall', route:'evidence', sources:[change.index,i],
          text:'“'+turns[change.index].text.trim()+'”', value:change.value };
      }
      return { tool:'recall', route:'evidence', sources:[i], text:'“'+original.trim()+'”', ...(value && {value}) };
    }
  }
  return explicit ? miss(tr) : null;
}

// Acknowledge local notes without suggesting that an external task was done.
export function memoryNotice(text, lang) {
  const tr = lang === 'tr', s = fold(text.trim());
  if (s.length > 240 || /[?\n]/.test(s) || /\b(?:help|explain|how can|fix|write|describe|convert|calculate|timer|alarm|translate|yardim|acikla|cevir|hesapla)\b/.test(s)) return null;
  const noted = message => ({route:'noted', tool:'noted', text:message});
  if (/^(?:please )?(?:(?:forget|ignore|disregard|cancel|revoke|remove|delete) (?:that|it|my |the )|(?:bunu|onu|son mesajimi) unut)/.test(s)) {
    return noted(tr ? 'Bu mesaj yalnızca sohbet içindeki aramayı etkiler. Önceki mesajların hâlâ burada.' :
      'This can affect lookup in this chat. The original messages are still here. Nothing outside this chat was changed.');
  }
  if (replacement(text)?.value || /^(?:please )?(?:change|update|set) (?:my |our |the )?[^.]{1,50} to .+/.test(s)) {
    return noted(tr ? 'Bu düzeltmeyi yalnızca bu sohbette kullanabilirim.' : 'I can use this correction here. Nothing outside this chat was changed.');
  }
  if (/^(?:please )?(?:remember(?: that)? |(?:my|our) [^.!]{1,50} (?:is|was) |(?:benim )?(?:adim|ismim|kodum) |hatirla[: ,])/.test(s)) {
    return noted(tr ? 'Bu mesajı burada tekrar bulabilirim.' : 'I can look this up later in this chat.');
  }
  return null;
}

export function edgeEvidence(text, lang, found, understood, groundedOnly) {
  const tr = lang === 'tr', style = read(text, lang);
  const { kind, previous, asked } = understood;
  if (['shorter','sentence','list'].includes(kind)) {
    const revised = reworkByHand(kind, previous);
    if (revised) return { text:revised, route:'rework', kind, tool:'revision' };
  }
  const notice = memoryNotice(text, lang);
  if (notice) return notice;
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
  if (!style.code && !kind && needsSource(text)
      && ((!style.creative && !style.maker) || /^(?:who|which|when|where|whose|what year)\b|\b(?:hangi|kim|nerede|kimdir|kimin)\b/.test(fold(text)))) {
    return { route:'missing', tool:'missing', text:tr
      ? 'Bunu yerel kaynaklarımda doğrulayamadım. İlgili metni “Kaynak:” ile başlayan bir mesajda paylaşabilirsin.'
      : 'I couldn’t verify that from my local sources. You can paste a passage starting with “Source:” and ask about it.' };
  }
  return null;
}
