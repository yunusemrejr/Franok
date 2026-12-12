import assert from 'node:assert/strict';
import { recallEvidence } from '../../web/evidence.mjs';
import { retrieve } from '../../web/session.mjs';
const user = text => ({role:'user',text});
const other = text => ({role:'assistant',text});
const examples = [
  ['en','My project code is Raven-511.','What was my project code?'],
  ['tr','Benim adım Öykü.','Adım neydi?'],
  ['en','Our venue is Stone House.','Remind me of our venue.'],
  ['tr','Uçuş kodu: TK603','Uçuş kodu neydi?'],
  ['en','My favorite color is hazel.','What is my favourite colour?'],
  ['en','My reservation number is T94.','What was my reservation number?'],
  ['tr','Kitap adı: Kayıp Zaman','Kitap adı neydi?'],
  ['en','My dog is called Quill.','What is my dog called?'],
];
let passed=0, lexical=0;
for (const [lang,statement,q] of examples) {
  for (const depth of [0,50,300]) {
    const turns = [user('My project code is old.'),other('A guess'),user(statement)];
    for (let i=0;i<depth;i++) turns.push(user('Other travel memo '+i+' about train routes and library schedules. '.repeat(4)),other('Noted.'));
    turns.push(other(statement.replace(/\S+$/, "Fake")));
    if (depth === 300) turns.push(user(q));
    // Simulate a direct lexical lookup, without the slash-command requirement.
    const users = turns.filter(t => t.role === 'user');
    if (retrieve(users,q,1,lang)[0]?.turn === turns[2]) lexical++;
    const answer=recallEvidence(q,turns,lang);
    assert.deepEqual(answer?.sources,[2],q);
    assert.equal(answer.text,'“'+statement+'”'); passed++;
  }
}
const negatives = [
  ['What is my name?', 'My job is baking.'], ['What is my locker number?', 'My locker color is green.'],
  ['What was my project?', 'My project is not decided.'], ['Adım neydi?', 'Adım neydi?'],
  ['What was my dog called?', 'Your dog is Amber.'], ['What was my ticket code?', 'My ticket code might be 9.'],
];
for (const [q,d] of negatives) assert.equal(recallEvidence(q,[user(d),other('My name is Sue.')],'en')?.route,'missing',q);
for (const q of ['How can I improve my writing?', 'Explain photosynthesis','Write a poem about my home','What is the capital of Spain?', 'Nasılsın?', 'Where is Berlin?']) {
  assert.equal(recallEvidence(q, [user('My home is Berlin.')],'en'), null);
}
console.log({passed,lexical,missing:negatives.length,ordinary:6});
