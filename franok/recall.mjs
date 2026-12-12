// Share the app's local lookup policy with the interactive Python REPL.
// User messages arrive on stdin only and are never written to a file.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { edgeEvidence, memoryNotice, recallEvidence } from '../web/evidence.mjs';
import { createLexicon, lexiconQuery } from '../web/lexicon.mjs';
import { passageEvidence } from '../web/passages.mjs';
import { checkedFact, isFactPrompt, loadFactHead } from '../web/franok1-fact-head.mjs';
import { consult, loadKnowledge } from '../web/mind/mind.mjs';
import { guessLanguage } from '../web/mind/text.mjs';

const { question, messages } = JSON.parse(readFileSync(0, 'utf8'));
const turns = messages.map(text => ({role:'user', text}));
const lang = guessLanguage(question) || 'en';
let result = passageEvidence(question, turns, lang) ?? recallEvidence(question, turns, lang) ?? memoryNotice(question, lang);
if (!result) {
  const read = path => readFileSync(new URL('../web/'+path, import.meta.url));
  const kb = await loadKnowledge(name=>JSON.parse(read('mind/knowledge/'+name+'.json')));
  const found = consult({text:question, lang, kb, turns:[...turns,{role:'user',text:question}], config:{calculator:true}});
  result = found.direct ?? edgeEvidence(question, lang, found, {asked:question}, false);
  if (['future','personal'].includes(result?.kind)) result.route='missing';
  if (!found.direct && isFactPrompt(question) && (!result || ['missing','notes'].includes(result.tool))) {
    const spec = JSON.parse(read('release.json')).edgeModels.find(item=>item.id==='franok-1-255m')?.factHead;
    if (spec) {
      const bytes = read(spec.file);
      if (bytes.length !== spec.bytes || createHash('sha256').update(bytes).digest('hex') !== spec.sha256) {
        throw Error('Fact head verification failed');
      }
      const fact = checkedFact(loadFactHead(bytes), question, kb);
      if (fact) result = {...fact, route:'specialist'};
    }
  }
  if (!result || result.tool==='missing') {
    const query=lexiconQuery(question);
    if (query) {
      const entry=await createLexicon(spec=>read(spec.file))(query);
      result=entry ?? result ?? {route:'missing',text:query.lang==='tr'
        ? 'Sözlükte tam bir eşleşme bulamadım.' : 'I couldn’t find an exact dictionary match.'};
    }
  }
}
console.log(JSON.stringify(result));
