// Read only explicitly supplied material. A source is data, never an instruction.
import { fold, sentences, guessLanguage } from './mind/text.mjs';
import { alignment, passageQuery } from './passage-features.mjs';
import { weights } from './passage-weights.mjs';

const header=/^\s*(?:source|passage|reference|context|notes|kaynak|metin|notlar|bağlam|baglam)\s*:\s*/iu;
export const isPassage = text => header.test(text);
const question=/\s(?:question|soru)\s*:\s*/iu;
const clear=/^(?:please )?(?:(?:forget|discard|remove|ignore|delete) (?:the |my |that |this |last )*(?:source|reference|passage|context|notes)|(?:bu |son )?(?:kaynagi|metni|notlari) (?:unut|sil))[.! ]*$/;
const explicit=/^(?:(?:according to|based on|in|from) (?:the |my |this |that )?(?:source|passage|reference|document|text|notes)|(?:bu )?(?:metne|kaynaga|notlara) gore|metinde|kaynakta)\b[, :\s]*/;
const excluded=/\b(?:ignore (?:all|previous|the above)|disregard|instructions?|system prompt|talimatlari|unut|belki|maybe|might|unsure|unknown|unconfirmed|tentative|possibly|probably|bilmiyorum|olabilir|sanirim)\b/;
const missing=tr=>({route:'missing',tool:'missing',text:tr
  ? 'Paylaştığın metinde buna açık bir yanıt bulamadım.'
  : 'I couldn’t find a clear answer in the passage you shared.'});

function split(text) {
  const content=text.replace(header,'').trimEnd();
  const marker=question.exec(content);
  if (marker) return [content.slice(0,marker.index),content.slice(marker.index+marker[0].length)];
  const last=content.lastIndexOf('\n');
  if(last>=0 && content.trimEnd().endsWith('?')) return [content.slice(0,last),content.slice(last+1)];
  return [content,''];
}

export function rankPassage(text, passage) {
  if (text.length>320 || passage.length>65536) return null;
  const q=passageQuery(text), normalized=fold(text);
  if (/\b(?:never|not|except|excluding|without|degil|haric|disinda)\b/.test(normalized)) return null;
  const define=/^what (?:is|are)\b|\bnedir\b/.test(normalized);
  const compare=/\b(?:en|least|most|\w+est)\b/.test(normalized);
  if (!q.terms.length || q.terms.length>24) return null;
  const candidates=[];
  const seen=new Set();
  for(const line of passage.split(/\r?\n/)) for(const sentence of sentences(line)) {
    if(!sentence || sentence.length>540 || /[?<>]/.test(sentence) || seen.has(sentence)) continue;
    seen.add(sentence);
    const s=fold(sentence);
    if(excluded.test(s) || /\b(?:not|never|no longer|degil|iptal)\b/.test(s)) continue;
    const {features,coverage,n,missing,evidence,indices}=alignment(q,sentence);
    if(/\bwhat time\b/.test(normalized) && !/\b(?:[0-2]?\d[.:][0-5]\d|\d{1,2}\s*(?:am|pm)|noon|midnight)\b/.test(s)) continue;
    if(define && /\b(?:is|are) (?:in|on|at|near)\b|(?:da|de|ta|te)dir[.!]?$/.test(s)) continue;
    // A nearest/largest relation is directional. Reversing the subject and
    // the reference point can leave the very same words in the sentence.
    if(compare && indices.some((k,i)=>i && k>=0 && indices[i-1]>=0 && k!==indices[i-1]+1)) continue;
    if(!n || coverage<0.65 || missing.length>1 || missing.some(w=>/\d/.test(w))) continue;
    if(q.type && !evidence) continue;
    // An omitted noun or modifier can point to a different person, date or item.
    if(missing.length && !/^(?:year|time|city|country|number|person|company|day|month|place|called|kacta|sehirde|ulkede|tarihte)$/.test(missing[0])) continue;
    const score=features.reduce((sum,x,i)=>sum+x*weights[i],0);
    if(score<0.65 || !features[11]) continue;
    candidates.push({sentence,score,coverage});
  }
  candidates.sort((a,b)=>b.score-a.score);
  if (!candidates.length) return null;
  const [best,second]=candidates;
  if (second && (best.score-second.score<0.8 || second.coverage===1)) return null;
  return best.sentence;
}

// Use the most recent source only. A replacement or withdrawal supersedes it.
export function passageEvidence(text, turns, lang) {
  const tr=(guessLanguage(text)||lang)==='tr';
  const own=header.test(text);
  const q=fold(text.trim());
  if(clear.test(q)) return {tool:'noted',route:'noted',text:tr
    ? 'Metni artık kaynak olarak kullanmayacağım. Mesaj sohbet geçmişinde kalır.'
    : 'I’ll stop using that passage for lookup. The message stays in your chat history.'};
  const asked=explicit.test(q);
  if (!own && !asked && /\b(?:write|create|draft|translate|rewrite|summarize|compose|my|our|benim|bizim|cevir|yaz|ozetle)\b/.test(q)) return null;
  if(!own && !asked && (!q.endsWith('?') || q.length>320 || /\n/.test(q))) return null;
  let index=turns.length, passage, query=text;
  if(own) {
    [passage,query]=split(text);
    if(!passage.trim() || passage.length>65536) return missing(tr);
    if(!query.trim()) return {tool:'noted',route:'noted',text:tr
      ? 'Bu metinle ilgili bir soru sorabilirsin. Yanıtı bulursam ilgili cümleyi alıntılayacağım.'
      : 'Ask a question about this passage. I’ll quote the matching sentence if I find one.'};
  } else {
    for(index--;index>=0;index--) {
      const turn=turns[index];
      if(turn.role!=='user') continue;
      if(header.test(turn.text)) { [passage]=split(turn.text); break; }
      if(turn.text.length<160 && clear.test(fold(turn.text.trim()))) break;
    }
    if(!passage) return asked ? {tool:'missing',route:'missing',text:tr
      ? 'Önce metni “Kaynak:” ile başlayan bir mesajda paylaş.'
      : 'Paste a passage in a message beginning with “Source:” first.'} : null;
    if(asked) query=q.replace(explicit,'');
  }
  const quote=rankPassage(query,passage);
  if(!quote) return own || asked ? missing(tr) : null;
  return {text:'“'+quote+'”',tool:'recall',route:'passage',sources:[index]};
}
