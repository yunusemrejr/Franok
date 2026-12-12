// Evaluation-only set composed after fixing the copy head and routing rules.
// Report every outcome. Keep unrecognized, incorrect and partial answers visible.
import { recallEvidence } from '../../web/evidence.mjs';
const cases = [
  ['en',['My locker combination is 43-01-62.'],'What was my locker combination?', '43-01-62'],
  ['en',['We booked Willow Cottage for our retreat.'],'What did we book for our retreat?', 'Willow Cottage'],
  ['en',['Please remember my membership number is 0551G.'],'What was my membership number?', '0551G'],
  ['en',['Give the manuscript the title Beyond Tomorrow.'],'What is my manuscript title?', 'Beyond Tomorrow'],
  ['en',['My sister is named Ruth.'],'What is my sister called?', 'Ruth'],
  ['en',['My tea order is jasmine green.','Change my tea order to Earl Grey.'],'What is my tea order?', 'Earl Grey'],
  ['en',['My work email is user77@example.org.','I changed my work email to t@example.org.'],'What was my work email?', 't@example.org'],
  ['tr',['Kurs kodum: FZT-607.'],'Kurs kodum neydi?', 'FZT-607'],
  ['tr',['Evcil hayvanımın adı Minnoş.'],'Evcil hayvanımın adı neydi?', 'Minnoş'],
  ['tr',['Arabamın rengi gece mavisi.'],'Arabamın rengi neydi?', 'gece mavisi'],
  ['tr',['Hafta sonu için Bursa’ya gideceğiz.'],'Hafta sonu nereye gideceğiz?', 'Bursa'],
  ['tr',['Koltuk numaram 19C.','Koltuk numaram artık 23A.'],'Koltuk numaram neydi?', '23A'],
  ['tr',['Kargo şirketi: Poyraz.','Yeni kargo şirketi: Güneş.'],'Kargo şirketi neydi?', 'Güneş'],
  ['tr',['Tercih ettiğim içecek sade kahve.'],'Tercih ettiğim içecek neydi?', 'sade kahve'],
  ['en',['My raffle number is 67.','Forget my raffle number.'],'What is my raffle number?',null],
  ['en',['Our delegate is Asha.','The delegate is no longer confirmed.'],'Who was our delegate?',null],
  ['en',['My insurance group is A22.'],'What is my insurance ID?',null],
  ['tr',['Kullanıcı kodum P6.','Kullanıcı kodum iptal.'],'Kullanıcı kodum neydi?',null],
  ['tr',['Sınıfım 4B.','Sınıfım yanlış.'],'Sınıfım neydi?',null],
  ['tr',['Seçtiğim ders matematik.'],'Danışmanım kimdi?',null],
];
const counts = {exact:0, longer:0, wrong:0, noAnswer:0, withheld:0, falseRecall:0};
for (const [lang,notes,q,gold] of cases) {
  const turns=notes.flatMap(text => [{role:'user',text},{role:'assistant',text:'OK'}]);
  const result=recallEvidence(q,turns,lang);
  const reply=result?.sources ? result.value ?? result.text.slice(1,-1) : null;
  const outcome=gold===null ? (reply?'falseRecall':'withheld') :
    !reply?'noAnswer':reply===gold?'exact':reply.includes(gold)?'longer':'wrong';
  counts[outcome]++;
  if (!['exact','withheld'].includes(outcome)) console.log(outcome,q,reply);
}
console.log(counts);
