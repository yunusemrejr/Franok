// Fixed after development. Count abstentions separately from wrong suggestions.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createLexicon, dictionaryRequest} from '../../web/lexicon.mjs';
const dictionary=createLexicon(spec=>readFileSync('web/'+spec.file));
const ask=text=>dictionary(dictionaryRequest(text,null,{}));
const checks=[
  ['What is the word for a fear of enclosed spaces?',/claustrophobia/i],
  ['What do you call a person who studies fossils?',/paleontologist|palaeontologist/i],
  ['What do you call a person who studies human societies?',/anthropologist|sociologist/i],
  ['What do you call a young cat?',/kitten/i],
  ['What is the term for a group of lions?',/pride/i],
  ['What do you call a person who writes poems?',/poet\b/i],
  ['What is a word for a person who walks in their sleep?',/sleepwalker|somnambulist/i],
  ['What do you call a person who makes shoes?',/shoemaker|cobbler/i],
  ['What instrument measures blood pressure?',/sphygmomanometer/i],
  ['Which river flows through Rome?',/Tiber\b/i],
  ['Where is Machu Picchu?',/Peru/i],
  ['Where is the Taj Mahal?',/India|Agra/i],
  ['Who was Jane Austen?',/novelist|author|writer/i],
  ['When did William Shakespeare die?',/1616/],
  ['Who was Pablo Picasso?',/painter|artist/i],
  ['When was Johann Sebastian Bach born?',/1685/],
  ['Who was Johannes Kepler?',/astronomer|mathematician/i],
  ['Where is the Grand Canyon?',/Arizona/i],
  ['Hayvanları inceleyen bilim dalına ne denir?',/zooloji|hayvan bilimi/iu],
  ['Küçük nesneleri büyütmeye yarayan alete ne denir?',/mikroskop/iu],
  ['Sesleri kaydeden cihaza ne denir?',/teyp|ses kayıt|fonograf|diktafon/iu],
  ['Harita yapan kişiye ne denir?',/haritacı|kartograf/iu],
  ['Gökyüzünü gözlemlemek için kullanılan alete ne denir?',/teleskop|dürbün/iu],
  ['Gök bilimiyle uğraşan bilgine ne denir?',/gök bilimci|astronom/iu],
];
let correct=0;
const unmatched=[];
for(const [q,pattern] of checks) {
  const result=await ask(q);
  if(!result) { console.log('miss',q); continue; }
  assert.ok(result.citation&&result.reference);
  const answer=result.suggestion?result.text.split('\n')[0]:result.text.split('\n').slice(1).join(' ');
  const match=pattern.test(answer);
  if(match) correct++; else unmatched.push([q,answer]);
  console.log(match?'hit':'off-list',q,result.text.replace(/\n/g,' ').slice(0,135));
}
const absent=[
  'What do you call a person who makes maps without tools?',
  'What do you call the person who stole my maps?',
  'Which river flows through Zyxvoprillis?',
  'What do you call someone who studies imaginary birds?',
  'Which instrument measures happiness in dolphins?',
  'What instrument measures atmospheric pressure on Glirmox?',
  'Who was Alice Zorblequark?', 'When was Atlantis born?', 'Where is Marie Curie?',
  'Who was the Eiffel Tower?', 'Gizli şifreme ne denir?', 'Olmayan bir gezegene ne denir?',
  'Please draft a story about a scientist who studies stars.', 'What are your strengths?',
];
for(const q of absent) assert.equal(await ask(q),null,q);
console.log({total:checks.length,correct,unmatched:unmatched.length,miss:checks.length-correct-unmatched.length,negatives:absent.length});
// Preserve the original answer key. The gloss supports this broader term,
// but it did not match one of the two professions in the frozen list.
assert.deepEqual(unmatched,[[checks[2][0],'Possible match · **social scientist**']]);
assert.equal(correct,12);
const controller=new AbortController();
const run=dictionary(dictionaryRequest('What do you call someone who loves books?',null,{}),controller.signal);
controller.abort();
await assert.rejects(run,{name:'AbortError'});
assert.match((await ask('What do you call a person who makes maps?')).text,/cartographer/);
assert.equal(dictionaryRequest('Who was Mozart?',{tool:'know'},{}),null);
