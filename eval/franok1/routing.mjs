// First-turn Auto routing only. Report decoder handoffs separately from
// returned texts. No assumptions about how a handoff would have finished.
import assert from 'node:assert/strict';
import {readFileSync as read} from 'node:fs';
import {loadFactHead,checkedFact} from '../../web/franok1-fact-head.mjs';
import {edgeEvidence,recallEvidence} from '../../web/evidence.mjs';
import {createLexicon,dictionaryRequest} from '../../web/lexicon.mjs';
import {passageEvidence} from '../../web/passages.mjs';
import {loadKnowledge,consult,understand} from '../../web/mind/mind.mjs';
import {fold,guessLanguage} from '../../web/mind/text.mjs';
const kb=await loadKnowledge(name=>JSON.parse(read('web/mind/knowledge/'+name+'.json')));
const dictionary=createLexicon(spec=>read('web/'+spec.file));
const model=loadFactHead(read('web/franok1/fact-head.bin'));
const norm=s=>' '+(fold(s).match(/[\p{L}\p{N}]+/gu)||[]).join(' ')+' ';
async function route(text) {
  const lang=guessLanguage(text)||'en', turns=[{role:'user',text}];
  const early=passageEvidence(text,[],lang) || recallEvidence(text,[],lang);
  if (early) return early;
  const understood=await understand({text,lang,turns});
  const found=consult({text:understood.asked,lang,turns,kb,config:{calculator:true}});
  if (found.direct) return found.direct;
  const result=edgeEvidence(text,lang,found,understood,false);
  if (!result || ['notes','missing'].includes(result.tool)) {
    const fact=checkedFact(model,text,kb);
    if (fact) return fact;
  }
  const query=dictionaryRequest(text,result,found);
  if(query) return await dictionary(query) ?? result ?? {tool:'missing'};
  return result;
}
for(const split of ['dev','paraphrase','heldout']) {
  const rows=read('eval/franok1/'+split+'.tsv','utf8').trimEnd().split('\n').slice(1);
  const stats={};
  for(const row of rows) for(const i of [3,6]) {
    const fields=row.split('\t'), text=fields[i], tag=fields[1];
    const r=await route(text);
    const declined=r?.tool==='missing'||['personal','future'].includes(r?.kind);
    const hit=!!r&&fields[i+2].split('|').filter(x=>x!=='-').map(norm).some(a=>norm(r.text).includes(a));
    const k=tag+' '+(!r?'decoder':declined?'declined':hit?'hit':'unmatched');
    stats[k]=(stats[k]||0)+1;
    if(process.env.VERBOSE) console.log(k,text,r?.text?.slice(0,95));
  }
  console.log(split,JSON.stringify(stats));
  assert.equal(stats['unanswerable decoder']||0,0);
  assert.equal(stats['unanswerable unmatched']||0,0);
}
for (const prompt of [
  'Help me think of names for a flower shop.', 'Could you write a polite email?',
  'Can you write a function in JS?', 'Tell me a story about a map.',
  'Draft a plan for a reading group.', 'Brainstorm three titles for this book.',
  'Can you make a list of activities for a rainy day?', 'Could you explain how to write a for loop?',
  'Bir şiir yazar mısın?', 'Şehirde bir gün için plan hazırlar mısın?',
  'Can you help me choose a summer camp?', 'Bana bir masal anlat.',
  'What should I call my new dog?', 'Rewrite this sentence in a friendly style.',
]) assert.equal(await route(prompt),null,prompt);

for(const [question,tool] of [
  ['Bulutsu ne demek?', 'dictionary'], ['Bulutlu nedir?', 'dictionary'],
  ['Bulut nedir?', 'dictionary'], ['Bulut bilişim nedir?', 'notes'],
  ['What is a cloud?', 'dictionary'], ['What is cloud computing?', 'notes'],
  ['Fotosentez nedir?', 'notes'], ['What is photosynthesis?', 'notes'],
]) assert.equal((await route(question))?.tool,tool,question);
