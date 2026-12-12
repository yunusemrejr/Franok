// Shared by the offline trainer and inference. Never train on a user's transcript.
import { fold, words, termMatch } from './mind/text.mjs';

const glue = new Set(('i my our a an the of for to is are am was were be do did does what which who where when how whats s ' +
  'tell remind me you say said give gave earlier again remember recall mentioned mention please about called named ' +
  'we in on at from that this last before can could have had now actually changed updated new correct correction ' +
  'ne nedir neydi kim kimdi kac kacti hangi hangisi nerede nerede idi bana benim bizim soyle misin hatirla hatirliyor musun ' +
  'daha once dedim demistim yazdim olarak yeni artik lutfen').split(' '));
const aliases = new Map(Object.entries({ ismim:'adim', favourite:'favorite', colour:'color', live:'living', kodu:'kod', kodum:'kod' }));
export function keys(text) {
  return [...new Set(words(text).filter(w => !glue.has(w)).map(w => aliases.get(w) || w))];
}
export function features(query, sentence) {
  const candidate = keys(sentence);
  const s = fold(sentence);
  const match = query.map(k => candidate.findIndex(w => w === k || termMatch(w,k,3) || termMatch(k,w,3)));
  const n = match.filter(i => i >= 0).length;
  const full = n === query.length;
  const last = Math.max(-1, ...match);
  return [
    1, n / Math.max(1,query.length), Number(full), Number(match[0] === 0),
    Number(full && match.every((v,i) => !i || v === match[i-1]+1)),
    Number(last >= 0 && last < candidate.length-1),
    Number(/\b(is|was|am|are|call me|now|updated|changed|actually|my|our|benim|artik)\b|[:=]/.test(s)),
    Number(/\?|^(what|when|where|how|who|why|tell|find|show|do|does|can|which|hangi|neden|nerede)\b/.test(s)),
    Number(/\b(not|never|no longer|unknown|forgot|forget|unsure|maybe|might|if|de[gğ]il|bilmiyorum|unuttum|unut|belki)\b/.test(s)),
    Number(/\b(your|his|her|their|senin|onun)\b/.test(s)),
    Number(candidate.length > n), Number(full && last === query.length-1),
  ];
}
