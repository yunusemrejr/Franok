// Parity of web/thread.mjs with the PyTorch Thread model. usage: node tests/thread.mjs [DIR]
// DIR holds thread.json, thread.bin and reference.json from `python -m training.thread.export --out DIR`.
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { Tokenizer } from '../web/tokenizer.mjs';
import { createThread } from '../web/thread.mjs';

const dir = process.argv[2] || '/tmp/thread-rand';
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const LOGIT_TOLERANCE = 2e-3, MEAN_TOLERANCE = 1e-3;
const failures = [];
const check = (ok, message) => { if (!ok) failures.push(message); };
const maxDiff = (a, b) => a.length === b.length ? a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0) : Infinity;
const sameArray = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const throws = (fn, pattern) => { try { fn(); } catch (error) { return pattern.test(error.message); } return false; };

// The texts of training/thread/export.py reference(), in the same order.
const TEXTS = [
  { history: [], message: 'What is photosynthesis?' },
  { history: [['user', 'What is photosynthesis?'], ['assistant', 'Photosynthesis is the process by which plants use light energy to turn carbon dioxide and water into sugar.']],
    message: 'What do plants need for it?' },
  { history: [['user', 'Write a short poem about the sea.'], ['assistant', 'The sea is wide, the sea is deep,\nit sings the shore to sleep.'],
    ['user', 'Nice!'], ['assistant', 'Thank you!']], message: 'Make it funnier.' },
  { history: [['user', "Python'da liste nedir?"], ['assistant', 'Liste, sıralı ve değiştirilebilir bir veri yapısıdır.']], message: 'Peki demet ile farkı ne?' },
];

const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'thread.json'), 'utf8'));
const bin = fs.readFileSync(path.join(dir, 'thread.bin'));
const cases = JSON.parse(fs.readFileSync(path.join(dir, 'reference.json'), 'utf8'));
check(manifest.bytes === bin.length, `thread.bin holds ${bin.length} bytes, the manifest says ${manifest.bytes}`);
check(manifest.sha256 === createHash('sha256').update(bin).digest('hex'), 'thread.bin does not match the manifest sha256');
const thread = createThread(manifest, bin);
check(thread.acts.join() === manifest.config.ACTS.join(), 'acts differ from the manifest');
const biasAt = manifest.tensors.bow_bias.offset;
check(thread.bowBias.length === manifest.config.VOCAB && thread.bowBias.every((v, i) => v === bin.readFloatLE(biasAt + 4 * i)), 'bowBias differs from the bow_bias tensor');

// The project tokenizer must give the ids PyTorch was run on.
const tokenizer = new Tokenizer(JSON.parse(fs.readFileSync(path.join(root, 'web/v2/tokenizer.json'), 'utf8')));
check(cases.length === TEXTS.length, `reference.json has ${cases.length} cases, the test knows ${TEXTS.length}`);
TEXTS.forEach(({ history, message }, i) => {
  const ref = cases[i];
  if (!ref) return;
  check(sameArray(tokenizer.encode(message), ref.message), `case ${i}: tokenizer ids of the message differ`);
  check(history.length === ref.history.length && history.every(([role, text], j) =>
    role === ref.history[j].role && sameArray(tokenizer.encode(text), ref.history[j].ids)), `case ${i}: tokenizer ids of the history differ`);
});

const worst = { act: 0, carry: 0, bow: 0, mean: 0 };
cases.forEach((ref, i) => {
  const layout = thread.layout(ref.history, ref.message);
  check(sameArray(layout.ids, ref.ids), `case ${i}: layout ids differ`);
  check(sameArray(layout.seg, ref.seg), `case ${i}: layout segments differ`);
  const kept = ref.history.slice(-manifest.config.HISTORY_TURNS).flatMap(({ role, ids }) =>
    ids.slice(0, role === 'user' ? manifest.config.USER_TOKENS : manifest.config.ASSISTANT_TOKENS));
  check(sameArray(layout.ids.filter((_, t) => layout.hist[t]), kept) && layout.hist.length === ref.ids.length,
    `case ${i}: hist does not mark the history text tokens`);

  const out = thread.read({ history: ref.history, message: ref.message });
  check(sameArray(out.ids, ref.ids) && sameArray(out.seg, ref.seg) && sameArray(out.hist, layout.hist), `case ${i}: read layout differs`);
  worst.act = Math.max(worst.act, maxDiff(out.act, ref.act));
  worst.carry = Math.max(worst.carry, maxDiff(out.carry, ref.carry));
  check(out.act.length === ref.act.length && out.carry.length === ref.ids.length && out.bow.length === manifest.config.VOCAB, `case ${i}: output sizes differ`);
  check(out.act.length === out.probs.length && Math.abs(out.probs.reduce((a, b) => a + b, 0) - 1) < 1e-5, `case ${i}: probs do not sum to 1`);
  check(out.top === thread.acts[ref.act.indexOf(Math.max(...ref.act))], `case ${i}: top act differs`);

  const ranked = Array.from(out.bow.keys()).sort((a, b) => out.bow[b] - out.bow[a]).slice(0, ref.bow_top.length);
  check(sameArray([...ranked].sort((a, b) => a - b), [...ref.bow_top].sort((a, b) => a - b)), `case ${i}: bow top indices differ`);
  worst.bow = Math.max(worst.bow, maxDiff(ranked.map((v) => out.bow[v]), ref.bow_top_values));
  const mean = out.bow.reduce((a, b) => a + b, 0) / out.bow.length;
  worst.mean = Math.max(worst.mean, Math.abs(mean - ref.bow_mean));
});
check(worst.act < LOGIT_TOLERANCE, `act logits differ by ${worst.act}`);
check(worst.carry < LOGIT_TOLERANCE, `carry logits differ by ${worst.carry}`);
check(worst.bow < LOGIT_TOLERANCE, `bow top values differ by ${worst.bow}`);
check(worst.mean < MEAN_TOLERANCE, `bow mean differs by ${worst.mean}`);

// Bad input and bad manifests fail loudly.
const { VOCAB, MAX_LEN, HISTORY_TURNS, ASSISTANT_TOKENS } = manifest.config;
const long = (n) => Array.from({ length: n }, (_, i) => 5 + (i * 7919) % (VOCAB - 5));
check(throws(() => thread.read({ message: [1, VOCAB] }), /message\[1\].*\[0, 16384\)/), 'an id past VOCAB was accepted');
check(throws(() => thread.read({ message: [1.5] }), /message\[0\]/), 'a fractional id was accepted');
check(throws(() => thread.read({ history: [{ role: 'system', ids: [] }], message: [] }), /history\[0\].role/), 'an unknown role was accepted');
check(throws(() => thread.read({ history: [{ role: 'user', ids: [-1] }], message: [] }), /history\[0\].ids\[0\]/), 'a negative id was accepted');
check(throws(() => thread.read({ history: Array.from({ length: HISTORY_TURNS }, () => ({ role: 'assistant', ids: long(ASSISTANT_TOKENS) })), message: long(64) }),
  new RegExp(`holds ${MAX_LEN}|model holds ${MAX_LEN}`)), 'a sequence longer than MAX_LEN was accepted');
check(throws(() => createThread({ ...manifest, format: 'franok-thread-v0' }, bin), /unsupported format/), 'a wrong format was accepted');
check(throws(() => createThread({ ...manifest, config: { ...manifest.config, WIDTH: 190 } }, bin), /WIDTH/), 'a bad config was accepted');
check(throws(() => createThread(manifest, bin.subarray(0, bin.length - 4)), /bytes/), 'truncated weights were accepted');
check(throws(() => createThread({ ...manifest, tensors: { ...manifest.tensors, 'norm.bias': undefined } }, bin), /norm\.bias is missing/), 'a missing tensor was accepted');

// Speed: the four reference cases, then a full-size input (4 turns at their caps, a 64-token message).
// The median of repeated runs, so another process taking the CPU for a moment does not decide the number.
const full = { history: ['user', 'assistant', 'user', 'assistant'].map((role) => ({ role, ids: long(role === 'user' ? 40 : 72) })), message: long(64) };
const size = thread.read(full).ids.length;
const time = (inputs, runs) => {
  const samples = [];
  for (let r = -2; r < runs; r++) {
    const start = performance.now();
    for (const input of inputs) thread.read(input);
    if (r >= 0) samples.push((performance.now() - start) / inputs.length);
  }
  return samples.sort((a, b) => a - b)[samples.length >> 1];
};
const small = time(cases.map(({ history, message }) => ({ history, message })), 10), big = time([full], 12);

if (failures.length) {
  console.error('FAIL thread');
  for (const f of failures) console.error('  ' + f);
  process.exit(1);
}
console.log(`PASS thread: ${cases.length} cases, layout equal, max diff act ${worst.act.toExponential(1)} carry ${worst.carry.toExponential(1)} ` +
  `bow ${worst.bow.toExponential(1)} bow mean ${worst.mean.toExponential(1)}, tokenizer ids equal`);
console.log(`ms per read (median): ${small.toFixed(1)} (reference cases, ${cases.map((c) => c.ids.length).join('/')} tokens), ${big.toFixed(1)} (${size} tokens)`);
