import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { Franok1Tokenizer } from '../web/franok1-tokenizer.mjs';
import { createFranok1Controller, createReplyDecoder, isReplyLoop, sampleNextToken } from '../web/franok1-worker.mjs';

function pick(history, scores, options = {}) {
  const logits = new Float32Array(32).fill(-Infinity);
  for (const [id, score] of Object.entries(scores)) logits[id] = score;
  return sampleNextToken(logits, history, { temperature: 0, ...options });
}

assert.equal(pick([16, 17], { 18: 9, 19: 1 }), 18);
assert.equal(pick([16, 17, 18, 16, 17], { 18: 9, 19: 1 }), 19);
assert.equal(pick([16, 17, 18, 16, 17], { 18: 9, 19: 1 }, { guards: false }), 18);
assert.equal(pick([16, 16, 16], { 16: 9, 17: 1 }), 17);
assert.equal(pick([16, 16], { 16: 11, 17: 9.5 }), 16);
assert.equal(pick([16], { 16: -1, 17: -1.05 }), 17);
assert.equal(pick([16, ...Array(127).fill(18), 8, 9], { 16: 1.05, 17: 1 }), 17);
assert.equal(pick([16, ...Array(128).fill(18)], { 16: 1.05, 17: 1 }), 16);
assert.equal(pick([8], { 8: 1.05, 17: 1 }), 8);
assert.equal(pick([], { 10: 0, 17: 4 }, { uncertainty: 0.95, guards: false, abstainThreshold: 0.5, abstainBiasScale: 10 }), 10);
assert.equal(pick([], { 10: 0, 17: 4 }, { uncertainty: 0.95, guards: false }), 17);
assert.equal(pick([10], { 10: 99, 17: 4 }, { uncertainty: 0.95, guards: false, abstainThreshold: 0.5, abstainBiasScale: 10 }), 17);
assert.equal(isReplyLoop(Array(23).fill(16)), false);
assert.equal(isReplyLoop(Array.from({ length: 24 }, (_, i) => 16 + i % 3)), true);
assert.equal(isReplyLoop(Array.from({ length: 24 }, (_, i) => 16 + i % 4)), false);

const originalRandom = Math.random;
try {
  Math.random = () => 0;
  assert.equal(pick([], { 18: 1 }, { temperature: 0.4, topP: 1 }), 18);
} finally { Math.random = originalRandom; }

const spec = JSON.parse(await readFile(new URL('../web/franok1/tokenizer.json', import.meta.url), 'utf8'));
const tokenizer = new Franok1Tokenizer(spec);
function render(source, guards) {
  const decoder = createReplyDecoder(tokenizer, guards);
  const streamed = tokenizer.encode(source).map((id) => decoder.push(id)).join('') + decoder.flush();
  assert.equal(decoder.text, streamed);
  return streamed;
}
const blank = ' ' + String.fromCharCode(10, 9) + ' ';
assert.equal(render(blank), '');
assert.equal(render(blank + '```'), '');
assert.equal(render(blank + '```', false), blank + '```');
assert.equal(render(blank + '```js let x = 1;```'), blank + '```js let x = 1;```');
assert.equal(render(' İyi günler, 世界'), ' İyi günler, 世界');

const originalFetch = globalThis.fetch;
const originalGpu = Object.getOwnPropertyDescriptor(navigator, 'gpu');
try {
  Object.defineProperty(navigator, 'gpu', {
    configurable: true,
    value: { requestAdapter: async () => ({ info: {} }) },
  });
  const requested = Promise.withResolvers();
  const signals = [];
  globalThis.fetch = async (url, { signal }) => {
    signals.push(signal);
    if (signals.length === 2) requested.resolve();
    return new Promise((_, reject) => signal.addEventListener('abort', () => reject(signal.reason), { once: true }));
  };
  const events = [];
  const controller = createFranok1Controller((type, data) => events.push([type, data]));
  const loading = controller.handleMessage({ type: 'load' });
  await requested.promise;
  controller.dispose();
  await loading;
  assert.equal(signals.length, 2);
  assert.ok(signals.every(signal => signal.aborted), 'Disposing must cancel both manifest and tokenizer downloads');
  assert.deepEqual(events, [], 'A superseded load must not emit an error for the next request');
} finally {
  globalThis.fetch = originalFetch;
  if (originalGpu) Object.defineProperty(navigator, 'gpu', originalGpu);
  else delete navigator.gpu;
}
console.log('Franok-1 guard tests passed');
