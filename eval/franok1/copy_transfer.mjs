// Diagnostic prompts used to find boundary and query parsing errors.
// Require a literal substring of a user turn, including punctuation and case.
import { recallEvidence } from '../../web/evidence.mjs';
import assert from 'node:assert/strict';

const transfer = [
  ['en','I went with Fern Valley for the trip title.','What was my trip title?','Fern Valley'],
  ['en','Use three short paragraphs as the response format.','What response format did I choose?','three short paragraphs'],
  ['en','The new job reference is UK-PP-701.','What was my job reference?','UK-PP-701'],
  ['en','Workshop location: St. Paul’s Hall','What is our workshop location?','St. Paul’s Hall'],
  ['en','The agreed deadline is mid-January.','What was our deadline?','mid-January'],
  ['en','I picked 06:15 for our departure time.','What departure time did we pick?','06:15'],
  ['en','My spare key is under the small blue mat.','Where is my spare key?','under the small blue mat'],
  ['en','My reference number is 003097.','Remind me of my reference number.','003097'],
  ['tr','Yayın tarihi: 7 Nisan 2027','Yayın tarihi neydi?','7 Nisan 2027'],
  ['tr','Ödeme günü olarak cuma seçtim.','Ödeme günü neydi?','cuma'],
  ['tr','Benim kullanıcı adım ışık_84.','Kullanıcı adım neydi?','ışık_84'],
  ['tr','Buluşma noktamız İzmir Saat Kulesi.','Buluşma noktamız neydi?','İzmir Saat Kulesi'],
  ['tr','Dosya adı: bölüm-12.csv','Dosya adı neydi?','bölüm-12.csv'],
  ['tr','Yedek anahtar mutfak çekmecesinde.','Yedek anahtar neredeydi?','mutfak çekmecesinde'],
  ['tr','Sonraki görev: ışıkları kapat','Sonraki görev neydi?','ışıkları kapat'],
  ['tr','Yolculuk süresi 2 saat 15 dakika.','Yolculuk süresi neydi?','2 saat 15 dakika'],
];
let exact = 0, full = 0, partial = 0, missed = 0;
for (const [lang,s,q,gold] of transfer) {
  const r = recallEvidence(q, [{role:'user',text:s},{role:'assistant',text:'OK.'}],lang);
  if (r?.route !== 'evidence') missed++;
  else {
    assert.equal(r.sources[0],0);
    const v = r.value ?? r.text.slice(1,-1);
    assert.ok(s.includes(v));
    if (v === gold) exact++;
    else if (v.includes(gold)) full++;
    else partial++;
    if (v !== gold) console.log(q, '=>',v);
  }
}
console.log({exact, full, partial, missed, total:transfer.length});
assert.equal(partial, 0, "Never return just a fragment on the boundary regression cases");
