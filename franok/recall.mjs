// Share the app's exact local memory policy with the Python REPL. User
// messages arrive on stdin only and are never written to a file.
import { readFileSync } from 'node:fs';
import { memoryNotice, recallEvidence } from '../web/evidence.mjs';
import { guessLanguage } from '../web/mind/text.mjs';

const { question, messages } = JSON.parse(readFileSync(0, 'utf8'));
const turns = messages.map(text => ({role:'user', text}));
const lang = guessLanguage(question);
const result = recallEvidence(question, turns, lang) ?? memoryNotice(question, lang);
console.log(JSON.stringify(result));
