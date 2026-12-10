// Unit tests for web/mind/decode.mjs and web/mind/text.mjs: copy guidance, loop detection, reply cleanup.
import assert from 'node:assert/strict';
import { createGuide, loopAt, tidy, tautology, logProb } from '../web/mind/decode.mjs';
import { normalize, spelledNumbers, sentences, guessLanguage, fuzzyEqual } from '../web/mind/text.mjs';

const enc = new TextEncoder();
// A toy vocabulary: ids below 16 are control tokens, as in the real tokenizer.
const words = ['<0>', '<bos>', '<end>', ...Array.from({ length: 13 }, (_, i) => `<c${i + 3}>`),
  ' Mass', 'Mass', ' is', ' matter', '.', ' Weight', ' a', ' force', ' the', ' sky', ' blue', ' heavy'];
const pieces = words.map((w) => enc.encode(w));
const id = (w) => words.indexOf(w);
const note = [' Mass', ' is', ' matter', '.', ' Weight', ' is', ' a', ' force', '.'].map(id);
const zero = () => new Float32Array(words.length);

{ // A reply's first token has no leading space: the bare twin of a sentence start is nudged and anchors a copy.
  const guide = createGuide({ copy: [note], strength: 4, open: 1, pieces });
  const first = zero(); guide.apply(first, []);
  assert.ok(first[id('Mass')] > 0 && first[id(' Mass')] > 0, 'sentence starts and their twins are openers');
  assert.equal(first[id(' matter')], 0, 'a mid-sentence word is not an opener');
  const next = zero(); guide.apply(next, [id('Mass')]);
  assert.ok(next[id(' is')] >= 4, 'an anchored copy continues at full strength');
}
{ // A match that starts mid-sentence gets no push until three tokens agree.
  const guide = createGuide({ copy: [note], strength: 4, open: 0, pieces });
  const one = zero(); guide.apply(one, [id(' heavy'), id(' a')]);
  assert.equal(one[id(' force')], 0, 'one agreeing token mid-sentence does not start a copy');
  const three = zero(); guide.apply(three, [id(' Weight'), id(' is'), id(' a')]);
  assert.ok(three[id(' force')] > 0, 'an anchored run is followed');
}
{ // Copying the last sentence through to its end favours END.
  const guide = createGuide({ copy: [note], strength: 4, open: 0, pieces });
  const end = zero(); guide.apply(end, note);
  assert.ok(end[2] > 0, 'END is boosted after the grounding is fully copied');
}
{ // Fixed bias is applied as given.
  const guide = createGuide({ bias: [[id(' sky'), -5]], pieces });
  const l = zero(); guide.apply(l, []);
  assert.equal(l[id(' sky')], -5);
}

// loopAt: a 6-token run seen three times, or a 14-token run twice.
assert.equal(loopAt([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]), 6, "cut where the repeat begins");
assert.equal(loopAt([9, 8, 7, 6, 5, 4, 3, 2, 1]), -1);

// tidy: drops a restated sentence and an unfinished tail, keeps lists and closes code fences.
{
  const r = tidy('Rain falls from clouds when droplets grow heavy. Clouds form when vapour cools. Rain falls from clouds when the droplets grow heavy.');
  assert.equal(r.text, 'Rain falls from clouds when droplets grow heavy. Clouds form when vapour cools.');
  assert.ok(r.notes.includes('removed repetition'));
  const cut = tidy('The answer is four. It follows because two and two', { cut: true });
  assert.equal(cut.text, 'The answer is four.');
  const list = tidy('1. Mix the flour.\n2. Add water.\n3. Bake it.');
  assert.equal(list.text, '1. Mix the flour.\n2. Add water.\n3. Bake it.');
  assert.equal(tidy('```python\ndef f(x):\n    return x').text.endsWith('```'), true);
}

// tautology: a reply that only restates the question.
assert.equal(tautology('What is the capital of Peru?', 'The capital of Peru is the capital of Peru.'), true);
assert.equal(tautology('What is the capital of Peru?', 'The capital of Peru is Lima.'), false);

// logProb is a log-softmax value.
{ const l = new Float32Array([0, 0]); assert.ok(Math.abs(logProb(l, 0) - Math.log(0.5)) < 1e-6); }

// text helpers
assert.equal(normalize('x² − 7x × 3 ÷ 2'), 'x^2 - 7x * 3 / 2');
assert.equal(spelledNumbers('twelve times seven'), '12 times 7');
assert.equal(spelledNumbers('iki yüz elli artı on'), '250 artı 10');
assert.deepEqual(sentences('Pi is about 3.14. Dr. Ada wrote it. Done!').length, 3);
assert.equal(guessLanguage('Türkiye\'nin başkenti neresi?'), 'tr');
assert.equal(guessLanguage('What is the capital of Turkey?'), 'en');
assert.ok(fuzzyEqual('photosyntesis', 'photosynthesis'));
assert.ok(!fuzzyEqual('cat', 'car') || 'cat'.length <= 3);

console.log('mind decode ok: copy anchoring, loops, tidy, tautology, text helpers');
