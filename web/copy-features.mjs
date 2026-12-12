// Per-token observations for a query-conditioned span tagger. Positions always
// refer to the original string, even for dotted I and mixed-script identifiers.
import { fold, termMatch } from './mind/text.mjs';
import { keys } from './evidence-features.mjs';

const groups = [
  'is was are were called named equals means reads says shows oldu olsun',
  'my our the a an benim bizim',
  'i we ben biz',
  'at in on from by de da',
  'for as under into icin olarak',
  'change replace set update switch correct make changed updated now actually artik yeni degistir duzelt guncelle',
  'to with using use kullan kullanin',
  'chose picked selected prefer assigned decided sectim tercih belirledim',
  'remember note please keep save hatirla lutfen kaydet',
  'name value entry number code label deger adi numara kodu',
  'this that it bu su',
  'not no never unknown uncertain maybe might if unsure forgot forget cancel remove delete degil bilmiyorum unuttum unut iptal belki sil',
  'your his her their senin onun',
  'what who how where why when which does do can ne nedir neydi kimin hangi',
  'and but or ve ama veya',
].map(s => new Set(s.split(' ')));

export function observe(query, text) {
  const tokens = [...text.matchAll(/[\p{L}\p{M}\p{N}]+(?:[-_'.:/@][\p{L}\p{M}\p{N}]+)*|[^\s]/gu)];
  if (!tokens.length || tokens.length > 64) return null;
  const labels = new Set();
  const input = tokens.map(({0: word}, i) => {
    const w = fold(word);
    const [key] = keys(w);
    const hits = key ? query.filter(q => termMatch(q,key,3) || termMatch(key,q,3)) : [];
    hits.forEach(q => labels.add(q));
    return [
      hits.length > 0, i === 0, i === tokens.length - 1,
      /^[\p{Lu}]/u.test(word), /\d/.test(word), /[:=]/.test(word) && word.length === 1,
      /^[.!?,;]$/.test(word), !!key, ...groups.map(group => group.has(w) && !(w === 'not' && hits.length)),
    ].map(Number);
  });
  if (labels.size !== query.length) return null;
  return { input, tokens };
}
