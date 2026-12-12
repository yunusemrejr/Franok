// Evaluate file integrity and dictionary retrieval separately from generation.
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import assert from 'node:assert/strict';
import { createLexicon, lexiconQuery, possible, lookup } from '../../web/lexicon.mjs';
import { lexicons } from '../../web/lexicon-data.mjs';
const read=spec=>readFileSync('web/'+spec.file);
const loads=[];
const dictionary=createLexicon(spec=>{ loads.push(spec.file); return read(spec); });
assert.equal(await dictionary(lexiconQuery('Define zyzzywumpkin.')),null);
assert.deepEqual(loads,['franok1/lex-en-index.bin']);
for(const text of ['What is my street?', 'Write a poem about an otter.', 'Explain how to write a play.',
  'What does this mean?', 'What about iron?', 'Kiminle konuşuyorum?', 'Yazılım için öneri verir misin?',
  'Define <script>', 'What is a cat? And a horse?', 'What is the moon?\nWrite a story.']) {
  assert.equal(lexiconQuery(text), null, text);
}
for (const [lang,spec] of Object.entries(lexicons)) {
  const data=gunzipSync(read(spec)), index=read(spec.index);
  let count=0;
  for(let start=0;start<data.length;) {
    const end=data.indexOf(10,start), tab=data.indexOf(9,start);
    assert(tab>start && end>tab);
    const key=data.toString('utf8',start,tab);
    assert(possible(index,key),key);
    assert.equal(JSON.stringify(lookup(data,key)),data.toString('utf8',tab+1,end),key);
    start=end+1;
    count++;
  }
  assert.equal(count,spec.terms);
  console.log(lang,count,'indexed records verified');
}
for(const [q,match] of [
  ['Define barometer.',/pressure/],['What is an isthmus?',/strip of land/],
  ['Compare a meteor and a meteorite.',/meteorite/],['Give me a synonym for quick.',/speedy/],
  ['What does ephemeral mean?',/short-lived/],['Define basalt.',/lava/],
  ['What is a neutron star?',/gravity/],['Define a blue whale.',/mammal/],
  ['Kırağı ne demek?',/Su buğusunun/],['Pusula nedir?',/kuzey-güney/],
  ['Irmak ne anlama gelir?',/akarsu/],['Gök taşı nedir?',/katı cisim/],
  ['Yakamoz nedir?',/parıltı/],['Kırlangıç nedir?',/kuş/],
  ['Türbin nedir?',/akışkan/],['Çığ ile kırağı arasındaki fark nedir?',/kırağı/],
]) {
  const entry=await dictionary(lexiconQuery(q));
  assert.equal(entry?.route,'dictionary',q);
  assert.match(entry.text,match,q);
  assert.ok(entry.citation && entry.reference);
}
assert.equal(loads.length,4);
assert.equal(await dictionary(lexiconQuery('What is Ada?')),null);
assert.equal(await dictionary(lexiconQuery('Compare barometer and zyzzywumpkin.')),null);
const next=lexiconQuery('Peki gitar?',{route:'dictionary',lang:'tr'});
assert.match((await dictionary(next)).text,/telli/);
for(const broken of [lexicons.en.index,lexicons.en]) {
  const corrupted=createLexicon(spec=>{
    const bytes=read(spec);
    if (spec===broken) bytes[12]^=1;
    return bytes;
  });
  await assert.rejects(corrupted(lexiconQuery('Define barometer')),/checksum/);
}
console.log('16 English and Turkish examples, negatives, follow-up and integrity checks passed');
