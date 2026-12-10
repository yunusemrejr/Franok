// Routing tests for web/mind/mind.mjs: what answers before the model runs, and which notes ground a reply.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { loadKnowledge, consult, read, isFollowUp, judge } from '../web/mind/mind.mjs';

const dir = path.resolve(import.meta.dirname, '../web/mind/knowledge');
const kb = await loadKnowledge(async (name) => JSON.parse(fs.readFileSync(path.join(dir, name + '.json'), 'utf8')));
const config = { calculator: true };
const ask = (text, lang = 'en', state = {}) => consult({ text, lang, state, config, kb });

// Exact solvers answer first.
assert.equal(ask('What is 17 times 23?').direct?.route, 'solve');
assert.match(ask('What is 17 times 23?').direct.text, /391/);
assert.equal(ask('3(x - 2) = 12 denklemini çöz.', 'tr').direct?.route, 'solve');
// Sure facts answer directly, in the asker's language.
assert.match(ask('Who painted Guernica?').direct?.text ?? '', /Picasso/);
assert.match(ask('Türkiye\'nin başkenti neresi?', 'tr').direct?.text ?? '', /Ankara/);
assert.match(ask('Which planet has the Great Red Spot?').direct?.text ?? '', /Jupiter/);
// With the tools setting off, nothing answers before the model.
assert.equal(consult({ text: 'What is 17 times 23?', lang: 'en', config: { calculator: false }, kb }).direct, null);
// Creative, maker and code requests are never answered from the tables.
for (const text of ['Write a poem about Paris', 'Tell me a joke about gravity', 'Make a bar chart of apples 3, pears 5', 'Write a Python function def area(r): return the area of a circle'])
  assert.equal(ask(text).direct, null, text);
// A style cue sends a known fact through the model, grounded, instead of answering it bare.
assert.equal(ask('Explain in detail who painted Guernica').direct, null);

// Notes: the right note, or none.
const note = (text, lang = 'en', state) => ask(text, lang, state).notes.map((n) => n.id);
assert.deepEqual(note('Explain the difference between mass and weight.'), ['mass-vs-weight']);
assert.deepEqual(note('Kütle ile ağırlık arasındaki fark nedir?', 'tr'), ['mass-vs-weight']);
assert.deepEqual(note('Why do we have seasons?'), ['seasons']);
assert.deepEqual(note('Fotosentez nedir?', 'tr'), ['photosynthesis']);
assert.deepEqual(note('What is a virus?'), ['virus-vs-bacteria']);
for (const text of ['How does a rainbow form?', 'How far away is the nearest black hole?', 'Tell me a joke about gravity', 'Is it hot today?', 'What is the speed of a black hole?'])
  assert.deepEqual(note(text), [], text);
// Follow-ups reuse the last note at the level now asked for.
assert.ok(isFollowUp('Can you explain it more simply?') && isFollowUp('Daha basit anlat.'));
assert.ok(!isFollowUp('What about Japan?') && !isFollowUp('Tell me more about cats'));
assert.deepEqual(note('Can you explain it more simply?', 'en', { note: 'black-hole' }), ['black-hole']);
assert.equal(read('Can you explain it more simply?', 'en').force.level, 'simple');
assert.equal(read('Technical, direct answer: what is gravity?', 'en').force.level, 'technical');

// Elliptical follow-ups are rebuilt from the previous question; anything else is left alone.
const chain = (a, b, lang = 'en') => {
  const one = ask(a, lang);
  return ask(b, lang, one.direct?.state ?? { ask: a }).direct?.text ?? null;
};
assert.match(chain('Which planet is largest?', 'And the smallest?') ?? '', /Mercury/);
assert.match(chain('f(x) = x^2 + 1, what is f(2)?', 'And f(5)?') ?? '', /26/);
assert.match(chain('What is the capital of Japan?', 'What currency do they use?') ?? '', /yen/);
assert.match(chain('What is 12 times 8?', 'Now divide that by 4.') ?? '', /24/);
assert.match(chain('Fransa\'nın başkenti neresi?', 'Peki Almanya\'nın?', 'tr') ?? '', /Berlin/);
for (const [a, b] of [['Who wrote Hamlet?', 'And then what happened?'], ['What is the capital of Japan?', 'Thanks, that helps.'],
  ['Which planet is largest?', 'Write a poem about it.'], ['What is 12 times 8?', 'And how are you today?']])
  assert.equal(chain(a, b), null, b);

// Python snippets are run; a request to write code is not.
assert.match(ask('What does this print?\n```python\nx = [1, 2, 3]\nprint(sum(x) * 2)\n```').direct?.text ?? '', /12/);
assert.equal(ask('Write a Python function that prints the sum of a list.').direct, null);
assert.match(ask('What is 2+2?').direct?.text ?? '', /4/);

// Questions no model can answer from its weights.
assert.equal(ask('What did I eat for breakfast?').direct?.kind, 'personal');
assert.equal(ask('What will the stock price of Apple be tomorrow?').direct?.kind, 'future');
assert.equal(consult({ text: 'What is my name?', lang: 'en', config: { calculator: true }, kb, turns: [{ role: 'user', text: 'My name is Ali.' }, { role: 'assistant', text: 'Hi Ali.' }, { role: 'user', text: 'What is my name?' }] }).direct, null);
assert.equal(ask('Write a story about what I ate').direct, null);

// The reply check.
assert.ok(judge('What is the capital of Peru?', 'The capital of Peru is the capital of Peru.', { lang: 'en' }).issues.includes('tautology'));
assert.deepEqual(judge('What is the capital of Peru?', 'The capital of Peru is Lima.', { lang: 'en' }).issues, []);
assert.ok(judge('Fransa\'nın başkenti neresi?', 'The capital of France is Paris.', { lang: 'tr' }).issues.includes('language'));

console.log('mind flow ok: solver and fact routing, tool switch, notes, follow-ups, reply check');
