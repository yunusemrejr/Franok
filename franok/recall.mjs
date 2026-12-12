// Share the app's exact local memory policy with the Python REPL. User
// messages arrive on stdin only and are never written to a file.
import { readFileSync } from 'node:fs';
import { memoryNotice, recallEvidence } from '../web/evidence.mjs';
import { checkedFact, isFactPrompt, loadFactHead } from '../web/franok1-fact-head.mjs';
import { createKnowledge } from '../web/mind/know.mjs';
import { createHash } from 'node:crypto';
import { guessLanguage } from '../web/mind/text.mjs';

const { question, messages } = JSON.parse(readFileSync(0, 'utf8'));
const turns = messages.map(text => ({role:'user', text}));
const lang = guessLanguage(question);
let result = recallEvidence(question, turns, lang) ?? memoryNotice(question, lang);
if (!result && isFactPrompt(question)) {
  const read = path => readFileSync(new URL('../web/'+path, import.meta.url));
  const spec = JSON.parse(read('release.json')).edgeModels.find(item=>item.id==='franok-1-255m')?.factHead;
  if (spec) {
    const bytes = read(spec.file);
    if (bytes.length !== spec.bytes || createHash('sha256').update(bytes).digest('hex') !== spec.sha256) {
      throw Error('Fact head verification failed');
    }
    const kb = createKnowledge({facts:JSON.parse(read('mind/knowledge/facts.json')), space:JSON.parse(read('mind/knowledge/space.json'))});
    const fact = checkedFact(loadFactHead(bytes), question, kb);
    if (fact) result = {...fact, route:'specialist'};
  }
}
console.log(JSON.stringify(result));
