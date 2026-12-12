import assert from 'node:assert/strict';
import { recallEvidence } from '../web/evidence.mjs';

const user = text => ({ role:'user', text });
const reply = text => ({ role:'assistant', text });
const notes = texts => texts.flatMap(t => [user(t), reply('OK')]);
const noise = notes(Array.from({length: 320}, (_, i) => 'Workshop logistics item ' + i + ' about refreshments.'));
const examples = [
  ['en', 'Our room number is 124.', 'Correction: our room number is 431.', 'What is the current room number?', '431'],
  ['tr', 'Oda numarası: 124.', 'Düzeltme: oda numarası 431.', 'Güncel oda numarası ne?', '431'],
  ['en', 'My route is A9.', 'Actually, make that B8.', 'What is my route?', 'B8'],
  ['tr', 'Kurs numaram 99.', 'Kurs numaram artık 26.', 'Kurs numaram kaç?', '26'],
  ['tr', 'Otel kodu: KP-62.', 'Onu Ç-721 olarak değiştir!', 'Otel kodu neydi?', 'Ç-721'],
  ['en', 'My route is B2.', 'Update it to F5!', 'What is my route?', 'F5'],
  ['en', 'My route is T1.', 'Set that to E7.', 'What is my route?', 'E7'],
  ['en', 'My office is Alder House.', 'Change that to East Building.', 'Where is my office?', 'East Building'],
];
for (const [lang, note, edit, question, expected] of examples) {
  const turns = [...notes([note, edit]), ...noise, reply(note)];
  const result = recallEvidence(question, turns, lang);
  assert.equal(result?.value, expected, question);
  assert.equal(result.sources[0], 2);
  for (const index of result.sources) assert.equal(turns[index].role, 'user');
  assert.ok(turns[2].text.includes(result.value));
  const follow = lang === 'en' ? 'What was that again?' : 'Tekrar söyler misin?';
  const context = [...turns, user(question), { ...reply('Invented'), route:result.route }];
  assert.equal(recallEvidence(follow, context, lang)?.value, expected);
  context.push(user(follow), { ...reply('Invented'), route:result.route });
  assert.equal(recallEvidence(follow, context, lang)?.value, expected);
  assert.equal(recallEvidence(follow, turns, lang), null);
}

for (const text of ['Actually, make that B8 or C9.', 'Change that to maybe M1.', 'Forget it.']) {
  assert.equal(recallEvidence('What is my route?', notes(['My route is A9.', text]), 'en')?.route, 'missing', text);
}
const other = notes(['My route is A9.', 'My badge is blue.', 'Make that red.']);
assert.equal(recallEvidence('What is my route?', other, 'en')?.value, 'A9');
assert.equal(recallEvidence('What is my badge?', other, 'en')?.value, 'red');
assert.equal(recallEvidence('What is my route?', notes(['My route is A9.', 'Change that to D2.', 'Forget that.']), 'en')?.route, 'missing');
assert.equal(recallEvidence('What is my route?', notes(['My route is A9.', 'Change that to D2.', 'Make that M4.']), 'en')?.value, 'M4');
for (const text of ['What is the current time?', 'How can I change my room number?', 'Güncel haberler ne?', 'What was that again?']) {
  assert.equal(recallEvidence(text, notes(['My route is A9.']), 'en'), null, text);
}
console.log('Bilingual corrections and follow-ups at 320 turns passed');
