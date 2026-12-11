// Unit tests of web/mind/converse.mjs that need no trained weights: standalone(), plan() without Thread, lead-ins,
// rework requests and the hand-made reworks.
import assert from 'node:assert/strict';
import { standalone, plan, dropLeadIn, changesTopic, reworkOf, reworkByHand, alreadySaid, mergeBias } from '../web/mind/converse.mjs';

assert.equal(standalone('What do plants need for it?', 'photosynthesis', 'en'), 'What do plants need for photosynthesis?');
assert.equal(standalone('What is its capital?', 'France', 'en'), "What is France's capital?");
assert.equal(standalone('And what happens at night?', 'photosynthesis', 'en'), 'And what happens at night (photosynthesis)?');
assert.equal(standalone('Explain photosynthesis simply', 'photosynthesis', 'en'), 'Explain photosynthesis simply');
assert.equal(standalone('Peki demet ile farkı ne?', 'liste', 'tr'), 'Peki demet ile farkı ne (liste)?');
assert.equal(standalone('Make it shorter.', null, 'en'), 'Make it shorter.');
const none = plan({ read: null, history: [], text: 'hi', lang: 'en' });
assert.deepEqual([none.act, none.keep, none.bias.length, none.standalone], [null, null, 0, 'hi']);

const lead = [
  ['Thanks. Different question: what is the capital of Australia?', 'What is the capital of Australia?'],
  ['Okay, new topic: how does a bicycle stay upright?', 'How does a bicycle stay upright?'],
  ['New topic - how do I boil an egg?', 'How do I boil an egg?'],
  ["Teşekkürler. Başka bir soru: Japonya'nın başkenti neresi?", "Japonya'nın başkenti neresi?"],
  ['Thank you so much! And what about its population?', 'And what about its population?'],
  ['Thanks!', 'Thanks!'], ['Nice to meet you', 'Nice to meet you'], ['Thanks for the help', 'Thanks for the help'],
];
for (const [text, want] of lead) assert.equal(dropLeadIn(text), want, text);
assert.ok(changesTopic('Okay, new topic: how does a bicycle stay upright?'));
assert.ok(changesTopic('Tamam, başka bir konu: deprem nasıl olur?'));
assert.ok(!changesTopic('Thanks! And what about its population?'));
const kinds = [
  ['Make it shorter.', 'shorter'], ['Can you summarize that?', 'shorter'], ['Daha kısa anlat.', 'shorter'], ['In one sentence?', 'sentence'],
  ['Turn that into a list', 'list'], ['Bunu madde madde yazar mısın?', 'list'], ['Now as a haiku.', 'poem'], ['Bunu şiir olarak yaz', 'poem'],
  ['Make it funnier', 'funnier'], ['Rewrite it more formally.', 'tone'], ['Thanks! Can you make it shorter?', 'shorter'],
  ['Summarize the French Revolution in one sentence.', null], ['Write a poem about the sea.', null], ['Tell me something funny', null],
  ['What rhymes with orange?', null], ['Is it a verse?', null], ['Kısaca anlat: fotosentez nedir?', null], ['Tell me more.', null],
  ['Explain it in simpler words', null],
];
for (const [text, want] of kinds) assert.equal(reworkOf(text), want, text);
const prev = 'Volcanoes form where magma rises. They erupt lava and ash. Some are dormant.';
assert.equal(reworkByHand('shorter', prev), 'Volcanoes form where magma rises.');
assert.equal(reworkByHand('list', prev), '- Volcanoes form where magma rises\n- They erupt lava and ash\n- Some are dormant');
assert.equal(reworkByHand('poem', prev), null);
assert.equal(reworkByHand('shorter', 'One sentence only.'), null);
assert.ok(alreadySaid('Volcanoes erupt lava and ash.', prev));
assert.ok(!alreadySaid('Vaccines train the immune system.', prev));
assert.deepEqual(mergeBias([[20, 1], [21, 2]], [[20, 1.5], [22, 0.5]]), [[21, 2], [20, 1.5], [22, 0.5]]);
console.log('PASS converse');

{
  const { standsAlone } = await import('../web/mind/converse.mjs');
  const cases = [
    ['How many legs does a spider have?', true], ['What is the capital of Australia?', true], ['Bir üçgenin kaç kenarı vardır?', true],
    ['What do soap and water do to them?', false], ['Sorry, I meant the animal, not sports equipment.', false],
    ['Bye for now!', false], ['Sağ ol.', false], ['Onlar ne yer?', false], ['No, the other one.', false],
    ['Okay, new topic: how does a bicycle stay upright?', true],
  ];
  for (const [text, want] of cases) if (standsAlone(text) !== want) { console.error('FAIL standsAlone', text, !want); process.exit(1); }
  console.log('PASS standsAlone');
}
