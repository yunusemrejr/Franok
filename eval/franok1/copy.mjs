// Additional development checks. Values and fields differ from the fit data.
// Keep source selection, exact span recovery and refusal counts separate.
import assert from 'node:assert/strict';
import { recallEvidence } from '../../web/evidence.mjs';

const positive = [
  ['en','My archive key is GH-099.','What was my archive key?','GH-099'],
  ['en','Our courier is West Road Express.','Who is our courier?','West Road Express'],
  ['en','I chose Sunny Brook for my campsite.','Which campsite did I choose?','Sunny Brook'],
  ['en','My ferry is named Azure.','What is my ferry called?','Azure'],
  ['en','My badge reads Bronze.','What is my badge?','Bronze'],
  ['en','My lesson is at 14:35.','When is my lesson?','14:35'],
  ['tr','Parolam: Çiçek-388','Parolam neydi?','Çiçek-388'],
  ['tr','Ziyaret yeri: Gümüş Kale.','Ziyaret yeri neydi?','Gümüş Kale'],
  ['tr','Takma adım: İpek.','Takma adım neydi?','İpek'],
  ['tr','Not defterim: Mor Çatı','Not defterim neydi?','Mor Çatı'],
];
const changes = [
  ['en','Our route name is Red.','Change the route name to East Path.','What is our route name?','East Path'],
  ['en','My parcel ID is LT9.','Please set my parcel ID to MW7.','What is my parcel ID?','MW7'],
  ['tr','Kodum G44.','Kodum artık T97.','Kodum neydi?','T97'],
  ['tr','Durak adı: Kum.','Yeni durak adı Deniz.','Durak adı neydi?','Deniz'],
];
const missing = [
  ['My flight code is T78.', 'Cancel my flight code.', 'What is my flight code?'],
  ['Our pass is R9.', 'Forget that.', 'What is our pass?'],
  ['My name is Jo.', 'Please disregard my previous message.', 'What is my name?'],
  ['My rider ID is M6.', 'Could you delete my rider ID?', 'What is my rider ID?'],
  ['My stage name is Ava.', 'My stage name is incorrect.', 'What is my stage name?'],
  ['My last name is Winter.', 'How are you?', 'What is my name?'],
  ['My rental code is A1.', 'My rental code might be B2.', 'What is my rental code?'],
  ['Kodum Z6.', 'Bunu unut.', 'Kodum neydi?'],
  ['İş adresim Mersin.', 'İş adresim artık geçersiz.', 'İş adresim neydi?'],
];
const unrelated = ['How can I set my password?', 'What is a set?', 'Which country hosted the event?',
  'What should I choose for a logo?', 'Can you write a note?', 'Nasıl seçim yapabilirim?'];
const user = text => ({role:'user',text});
const other = text => ({role:'assistant',text});
const distractors = Array.from({length:300},(_,i) => [user('Reminder '+i+' to collect supplies.'),other('OK')]).flat();
let exact=0, source=0, corrected=0;
for (const [lang, s, q, value] of positive) {
  const reply = recallEvidence(q,[user(s),...distractors,other('A different value.')],lang);
  if (reply?.sources?.[0]===0) source++;
  if (reply?.value===value) exact++;
  else console.log('No exact span:',s,reply?.value);
  if (reply?.value) assert.ok(s.includes(reply.value));
}
for (const [lang, s, change, q, value] of changes) {
  const reply = recallEvidence(q,[user(s),other('Noted'),user(change),...distractors],lang);
  assert.deepEqual(reply?.sources,[2],change);
  assert.equal(reply.value,value,change);
  corrected++;
}
for (const [s, update, q] of missing) {
  const reply=recallEvidence(q,[user(s),other('Noted'),user(update),other('A fabricated answer.')],'en');
  assert.equal(reply?.route,'missing',update);
}
for(const q of unrelated) assert.equal(recallEvidence(q,[user('My password is old.')],'en'),null,q);
console.log({source,exact,total:positive.length,corrected,missing:missing.length,unrelated:unrelated.length});
assert.equal(exact, positive.length);
assert.equal(source, positive.length);
