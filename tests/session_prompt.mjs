import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { Tokenizer } from '../web/tokenizer.mjs';
import { buildPrompt } from '../web/session.mjs';
import { defaults } from '../web/config.mjs';

const root = path.resolve(import.meta.dirname, '..');
const tok = new Tokenizer(JSON.parse(fs.readFileSync(path.join(root, 'web/tokenizer.json'))));
const turns = [
  { role: 'user', text: 'Merhaba, nasılsın?' },
  { role: 'assistant', text: 'İyiyim, teşekkürler.' },
  { role: 'user', text: 'What is 2 + 2?' },
];
const { ids } = buildPrompt(tok, turns, 'tr', { system: '' });
const system = tok.encode(defaults.tr);
assert.deepEqual(ids.slice(0, system.length + 4), [1, 6, 7, ...system, 2]);
assert.deepEqual(ids.slice(system.length + 4), [
  ...[3, ...tok.encode(turns[0].text), 2],
  ...[4, ...tok.encode(turns[1].text), 2],
  ...[3, ...tok.encode(turns[2].text), 2],
  4,
]);
assert.equal(ids.at(-1), 4);

// The same layout as training: a prompt is chat_ids up to the assistant's reply.
const script = `
import json, sys
from tokenizers import Tokenizer
from training.sixth.prepare import chat_ids

tok = Tokenizer.from_file(sys.argv[1])
cases = json.loads(sys.argv[2])
out = []
for case in cases:
    turns = [tok.encode(text, add_special_tokens=False).ids for text in case['turns']]
    system = tok.encode(case['system'], add_special_tokens=False).ids
    out.append(chat_ids(case['lang'], turns, system)[0])
json.dump(out, sys.stdout)
`;
const cases = [
  {
    lang: 'tr',
    system: defaults.tr,
    turns: turns.map((turn) => turn.text),
  },
  {
    lang: 'en',
    system: 'Be brief and precise.',
    turns: ['Where is the station?', 'Two blocks north of the park.', 'How long does the walk take?'],
  },
];
// chat_ids pairs each user turn with a reply, so an empty reply ends a prompt at ASSISTANT.
const expected = JSON.parse(
  execFileSync(
    path.join(root, '.venv/bin/python'),
    ['-c', script, path.join(root, 'web/tokenizer.json'), JSON.stringify(cases.map((c) => ({ ...c, turns: [...c.turns, ''] })))],
    { encoding: 'utf8' },
  ),
);
const chats = [
  buildPrompt(tok, turns, 'tr', { system: defaults.tr }).ids,
  buildPrompt(tok, cases[1].turns.map((text, i) => ({ role: i % 2 ? 'assistant' : 'user', text })), 'en', { system: cases[1].system }).ids,
];
for (let i = 0; i < cases.length; i++) {
  assert.equal(chats[i].at(-1), 4, 'prompt ends with ASSISTANT');
  assert.equal(expected[i].at(-1), 2, 'training chat ends with END');
  assert.deepEqual([...chats[i], 2], expected[i], `prompt ${i} matches chat_ids`);
}

const long = Array.from({ length: 400 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', text: 'Sentence number ' + i + ' about birds and rivers.' }));
const whole = buildPrompt(tok, long, 'en', { system: 'Be brief.' }).ids;
assert(whole.length > 4000, 'the whole conversation is kept, not capped');
assert.deepEqual(buildPrompt(tok, long.slice(0, 399), 'en', { system: 'Be brief.' }).ids.slice(0, 2000), whole.slice(0, 2000), 'a longer conversation keeps the earlier prompt as its prefix');
console.log('prompt ok', ids.length, whole.length);
