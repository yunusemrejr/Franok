// Exercise the staged runtime, not the checkout runtime. Python verifies the byte digests.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [webArg, weights] = process.argv.slice(2);
if (!webArg || !weights) throw Error('Usage: node tests/check_release.mjs WEB_DIR WEIGHTS_DIR');
const web = path.resolve(webArg);
const { createEngine } = await import(pathToFileURL(path.join(web, 'engine.mjs')));
const { Tokenizer } = await import(pathToFileURL(path.join(web, 'tokenizer.mjs')));
const json = (file) => JSON.parse(fs.readFileSync(path.join(web, file), 'utf8'));
const release = json('release.json');
const tokenizer = new Tokenizer(json('tokenizer.json'));
const ids = [1, ...tokenizer.encode('Hello, merhaba. Hello, merhaba.')];
assert.equal(tokenizer.pieces.length, 16384);
assert.deepEqual(tokenizer.encode(tokenizer.decode(ids)), ids.slice(1));

const baseline = fs.readFileSync(path.join(web, 'franok.wasm'));
const relaxed = fs.readFileSync(path.join(web, 'franok-relaxed.wasm'));
assert(WebAssembly.validate(baseline), 'Invalid baseline WASM');
const canRelax = WebAssembly.validate(relaxed);

async function smoke(format, wasm, useRelaxed, options = {}) {
  const manifest = json(release.formats[format].manifest);
  const engine = await createEngine(wasm, manifest, fs.readFileSync(path.join(weights, `model.${format}`)), options);
  try {
    assert.equal(engine.info.threads, options.threads ?? 1, 'WASM fell back to a single thread');
    assert.equal(engine.info.relaxed, useRelaxed);
    assert.equal(engine.info.params, release.parameters);
    assert.equal(engine.info.bytes, release.formats[format].bytes);
    const { config } = engine.info;
    const sense = engine.sense([1, ...tokenizer.encode('Hello, merhaba.')]);
    assert.equal(sense.vector.length, config.sense_width, `${format}: wrong Sense width`);
    assert(sense.vector.every(Number.isFinite) && sense.vector.some((value) => value !== 0),
      `${format}: empty Sense vector`);
    assert.equal(sense.lang.length, 2);
    assert(Math.abs(sense.lang[0] + sense.lang[1] - 1) < 1e-4, `${format}: Sense language probabilities`);
    for (const id of ids.slice(0, -1)) engine.step(id, false);
    const snapshot = engine.snapshot();
    const last = ids.at(-1);
    const logits = Float32Array.from(engine.step(last));
    assert.equal(logits.length, 16384);
    assert(logits.every(Number.isFinite), `${format}: non-finite logit`);
    assert(logits.some((value) => value !== logits[0]), `${format}: constant logits`);
    const echo = engine.lastEcho();
    assert(echo.length && echo.every(({ position, weight }) => position < ids.length && weight >= 0 && weight <= 1));
    engine.reset();
    engine.restore(snapshot);
    assert.equal(engine.position, ids.length - 1);
    assert.deepEqual(engine.step(last), logits, `${format}: snapshot replay differs`);
    engine.reset();
    let plan = null;
    for (const id of [1, 3, ...tokenizer.encode('Hello, merhaba.'), 2, 4]) {
      engine.step(id, false);
      plan = engine.lastPlan();
    }
    assert(plan, `${format}: Plan circuit produced no decision`);
    for (const [i, head] of ['intent', 'decision', 'format', 'length', 'tone'].entries()) {
      assert.equal(plan[head].p.length, config.plan_heads[i], `${format}: wrong ${head} width`);
      assert(Math.abs(plan[head].p.reduce((a, b) => a + b, 0) - 1) < 1e-3,
        `${format}: ${head} probabilities do not sum to one`);
    }
    console.log(`${format}: ${useRelaxed ? 'relaxed' : 'baseline'} WASM (${engine.info.threads} threads), finite logits, Plan, Sense, Echo and snapshot replay verified`);
    return logits;
  } finally {
    engine.dispose();
  }
}

const threaded = (name) => ({ threads: 2, threaded: fs.readFileSync(path.join(web, name)) });
for (const format of ['q4', 'q8', 'f32']) {
  const base = await smoke(format, baseline, false);
  if (format === 'q8') {
    const parallel = await smoke(format, baseline, false, threaded('franok-threads.wasm'));
    assert.deepEqual(parallel, base, 'Baseline threaded logits differ');
  }
  if (canRelax && format !== 'f32') {
    const fast = await smoke(format, relaxed, true);
    if (format === 'q8') {
      const parallel = await smoke(format, relaxed, true, threaded('franok-relaxed-threads.wasm'));
      assert.deepEqual(parallel, fast, 'Relaxed threaded logits differ');
    }
    // The relaxed quantized kernel can round activations differently. Check gross divergence here;
    // tests/echo_parity.mjs owns numerical accuracy against the PyTorch reference.
    let cross = 0, a2 = 0, b2 = 0;
    for (let i = 0; i < base.length; i++) {
      cross += base[i] * fast[i];
      a2 += base[i] ** 2;
      b2 += fast[i] ** 2;
    }
    const cosine = cross / Math.sqrt(a2 * b2);
    assert(cosine > 0.995, `${format}: WASM variants diverge (cosine ${cosine})`);
    console.log(`${format}: baseline/relaxed logit cosine ${cosine.toFixed(6)}`);
  }
}
if (!canRelax) console.log('Relaxed SIMD unsupported by this Node; baseline fallback verified');
