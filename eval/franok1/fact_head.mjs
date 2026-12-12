// Score the deployed int8 decoder. Count a miss when it declines to answer.
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { loadFactHead, checkedFact } from '../../web/franok1-fact-head.mjs';
import { loadKnowledge, consult } from '../../web/mind/mind.mjs';
import { fold } from '../../web/mind/text.mjs';

const bytes=readFileSync('web/franok1/fact-head.bin');
assert.throws(()=>loadFactHead(bytes.subarray(0,-1)));
const model=loadFactHead(bytes);
const kb=await loadKnowledge(name=>JSON.parse(readFileSync('web/mind/knowledge/'+name+'.json')));
const norm=s=>' '+(fold(s.normalize('NFKD')).match(/[\p{L}\p{N}]+/gu)||[]).join(' ')+' ';
// Unsupported qualifiers and second entities must not inherit a familiar answer.
for (const q of [
  'Why does oil float on water?', 'Why does ice float on molten iron?',
  'Why does ice float in space?', 'Who invented JavaScript in France?',
  'What is the speed of light in water?', 'What is the speed of light in glass?',
  'Which person invented the JavaScript framework Angular?',
  'Name the highest mountain in South America excluding Aconcagua.',
  'When was JavaScript invented?', 'Why does ice sink in water?',
  'Why does ice float on water and iron sink?', 'What is the SI unit of electrical conductance?',
  'Which country is home to the Forbidden City replica?', 'Suyun içinde ışığın hızı nedir?',
  'Çanakkale Savaşı hangi yıllarda Fransa’da yaşandı?', 'Translate: Why does ice float?',
]) assert.equal(checkedFact(model,q,kb),null,q);
for (const [q,expected] of [
  ['Why is ice able to float?', 'ice is less dense than liquid water'],
  ['Which person invented JavaScript?', 'Brendan Eich'],
  ['Çanakkale Savaşı hangi yıllarda yaşandı?', '1915-1916'],
]) assert.equal(checkedFact(model,q,kb)?.text,expected,q);
const report={};
for (const split of process.argv.slice(2).length ? process.argv.slice(2) : ['paraphrase','dev','heldout']) {
  const rows=readFileSync('eval/franok1/'+split+'.tsv','utf8').trimEnd().split(/\r?\n/).slice(1);
  const stats=report[split]={n:0,raw:0,accepted:0,correct:0,extra:0,extraCorrect:0};
  for (const line of rows) for (const [index,lang] of [[3,'en'],[6,'tr']]) {
    const fields=line.split('\t'), q=fields[index];
    const aliases=fields[index+2].split('|').filter(s=>s!=='-').map(norm);
    const match=text=>aliases.some(a=>norm(text).includes(a));
    const raw=model.predict(q,true);
    stats.n++;
    if (raw && match(raw.text)) stats.raw++;
    const answer=checkedFact(model,q,kb);
    const before=consult({text:q,lang,kb,config:{calculator:true}});
    if (!answer) continue;
    stats.accepted++;
    const correct=match(answer.text);
    if(correct) stats.correct++;
    else console.log('Mismatch',q,answer.text);
    if (!before.direct) {
      stats.extra++;
      if(correct) stats.extraCorrect++;
      if(process.env.VERBOSE) console.log('Additional:',q,answer.text);
    }
  }
}
console.log(JSON.stringify(report));
