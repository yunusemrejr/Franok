// Shared by the pairwise trainer and the local passage reader.
import { fold, words, STOP } from './mind/text.mjs';

const protectedTerms = new Set(['not','no','more','most','before','after','over','under','en','degil','once','sonra']);
const skip = new Set(('according source passage text document notes provided based given please tell list name state find ' +
  'mentioned written identify described what which where when why how who many much long ' +
  'metne metinde kaynaga kaynakta belgeye belgede gore yaziyor belirtilen belirtilmis nelerdir hangisidir ' +
  'kactir kacti neresi nerede nerededir neresidir kimdir kimdi hangi yil zaman').split(' '));
const forms = new Map(Object.entries({
  ran:'run', built:'build', wrote:'write', written:'write', held:'hold', took:'take', chosen:'choose',
  led:'lead', left:'leave', won:'win', made:'make', sent:'send', bought:'buy',
  costs:'cost', price:'cost', depart:'leave', departs:'leave', departure:'leave',
  starts:'start', begins:'start', began:'start', begin:'start', located:'location',
  rengi:'renk', adini:'ad', adi:'ad', saatte:'saat', yilda:'yil',
}));
function lemma(w) {
  if (forms.has(w)) return forms.get(w);
  if (w.length>5 && w.endsWith('ies')) return w.slice(0,-3)+'y';
  if (w.length>4 && /[^s]s$/.test(w)) return w.slice(0,-1);
  return w;
}
function related(a,b) {
  if (a===b) return true;
  const [root,word]=a.length<=b.length?[a,b]:[b,a];
  if (root.length<3 || !word.startsWith(root)) return false;
  return /^(?:d|ed|ing|er|es|i|u|a|e|in|un|nin|nun|lar|ler|lari|leri|da|de|nda|nde|dan|den|dir|dur|tir|tur|si|su|di|ti|tu|du|yor|iyor|iyorlar|acak|ecek|ildi|ildi[gr]i|inden|inda|inde|ini|unu)$/.test(word.slice(root.length));
}
export function passageTokens(text) {
  return [...new Set(words(text).filter(w=> (!STOP.has(w) || protectedTerms.has(w)) && !skip.has(w) && (w.length>1 || /\d/.test(w))).map(lemma))];
}
export function passageQuery(text) {
  const q=fold(text);
  const type=/\b(?:how many|how much|what time|what year|how old|how far|what price|how long|kac|kactir|kacti|hangi yilda|saat kacta)\b/.test(q) ? 'numeric'
    : /\b(?:why|neden|niye)\b/.test(q) ? 'cause'
    : /\b(?:when|ne zaman)\b/.test(q) ? 'date'
    : /\b(?:where|nerede|nerededir|hangi sehirde)\b/.test(q) ? 'place'
    : /\b(?:who|kim|kimdir|kimdi)\b/.test(q) ? 'person' : '';
  return {terms:passageTokens(q.replace(/\b(?:what|which) (?:time|year|day|month)\b/g,'')), type};
}
export function alignment(query, sentence, terms=passageTokens(sentence)) {
  const {terms:q,type}=query;
  const indices=q.map(w=>terms.findIndex(t=>related(w,t)));
  const hits=indices.filter(i=>i>=0);
  const n=hits.length;
  const adjacent=indices.slice(1).filter((k,i)=>indices[i]>=0 && k===indices[i]+1).length;
  const s=fold(sentence);
  const numeric=/\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|bir|iki|uc|dort|bes|alti|yedi|sekiz|dokuz|on)\b/.test(s);
  const evidence=type==='numeric' ? numeric
    : type==='date' ? numeric || /\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|ocak|subat|mart|nisan|mayis|haziran|temmuz|agustos|eylul|ekim|kasim|aralik|pazartesi|sali|carsamba|persembe|cuma|cumartesi|pazar)\b/.test(s)
    : type==='cause' ? /\b(?:because|since|due to|so that|as a result|cunku|icin|nedeniyle|dolayi)\b/.test(s)
    : type==='place' ? /\b(?:at|in|on|near|from|by|inside|outside)\s+(?!\d|noon|midnight|dawn|dusk)\w+|[a-z]{3,}(?:de|da|te|ta)\b/.test(s)
    : type==='person' ? (sentence.match(/\p{Lu}\p{L}+/gu)||[]).some(w=>!STOP.has(fold(w))
      && !q.some(t=>related(t,lemma(fold(w))))) : false;
  const coverage=n/Math.max(1,q.length);
  const exact=q.filter(w=>terms.includes(w)).length/Math.max(1,q.length);
  return {
    coverage,n,evidence,indices,missing:q.filter((_,i)=>indices[i]<0),
    features:[1,coverage,exact,Number(n===q.length),Math.min(4,n)/4,Number(indices[0]>=0),
      Number(indices.at(-1)>=0),adjacent/Math.max(1,q.length-1),
      n/Math.max(1,terms.length),Number(evidence),Number(!!type && !evidence),
      Number(terms.length>n),Number(hits.every((v,i)=>!i || v>hits[i-1]))],
  };
}
