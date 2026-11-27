// WASM decoder against the PyTorch step() reference on a small random model.
// Usage: node tests/echo_parity.mjs from the repo root (needs the repo .venv for the reference and the exporter)
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createEngine } from '../web/engine.mjs';

const root = path.resolve(import.meta.dirname, '..');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'echo-parity-'));
execFileSync(path.join(root, '.venv/bin/python'), ['-m', 'tests.echo_reference', work], { cwd: root, stdio: 'inherit' });
const { ids, logits } = JSON.parse(fs.readFileSync(path.join(work, 'reference.json')));
const builds = { baseline: 'web/franok.wasm', relaxed: 'web/franok-relaxed.wasm' };
const variants = [
  { name: 'f32', dir: 'f3232', ext: 'f32' },
  { name: 'q8', dir: 'q88', ext: 'q8' },
  { name: 'q4+embed8', dir: 'q48', ext: 'q4' },
  { name: 'q4+embed4', dir: 'q44', ext: 'q4' },
];

function load(variant, build, options) {
  const dir = path.join(work, variant.dir);
  const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'model-' + variant.ext + '.json')));
  return createEngine(fs.readFileSync(path.join(root, builds[build])), manifest, fs.readFileSync(path.join(dir, 'model.' + variant.ext)), options);
}
const threadsBuild = (build) => fs.readFileSync(path.join(root, builds[build].replace('.wasm', '-threads.wasm')));

const argmax = (a) => a.reduce((best, v, i) => (v > a[best] ? i : best), 0);
function compare(run) {
  let max = 0, sum = 0, count = 0, agree = 0;
  run.forEach((got, i) => {
    for (let k = 0; k < got.length; k++) {
      const e = Math.abs(got[k] - logits[i][k]);
      max = Math.max(max, e);
      sum += e;
      count++;
    }
    agree += argmax(got) === argmax(logits[i]);
  });
  return { max, mean: sum / count, top1: agree / run.length };
}

const results = {};
for (const build of Object.keys(builds)) {
  for (const variant of variants) {
    const engine = await load(variant, build);
    assert.equal(engine.info.relaxed, build === 'relaxed');
    const run = ids.map((id) => Float32Array.from(engine.step(id)));
    const r = (results[build + ' ' + variant.name] = compare(run));
    console.log(build.padEnd(8), variant.name.padEnd(10), 'max', r.max.toExponential(2), 'mean', r.mean.toExponential(2), 'top1', r.top1.toFixed(3));
    if (variant.name === 'f32') assert(r.max <= 1e-3, build + ' f32 logits differ by ' + r.max);
    if (variant.name !== 'f32') {
      // Compute threads and blocked prefill must not change a single bit of the logits or of the state.
      const threaded = await load(variant, build, { threads: 3, threaded: threadsBuild(build) });
      assert.equal(threaded.info.threads, 3);
      const blocked = await load(variant, build, { block: 16 });
      const odd = await load(variant, build, { block: 5 });
      run.forEach((straight, i) => assert.deepEqual(Float32Array.from(threaded.step(ids[i])), straight, 'threaded step differs at ' + i));
      assert.deepEqual(Float32Array.from(blocked.feed(ids, true)), run.at(-1), 'blocked prefill differs');
      assert.deepEqual(Float32Array.from(odd.feed(ids, true)), run.at(-1), 'blocked prefill (5) differs');
      assert.deepEqual(Buffer.from(blocked.snapshot()), Buffer.from(engine.snapshot()), 'blocked prefill state differs');
      assert.deepEqual(Buffer.from(odd.snapshot()), Buffer.from(engine.snapshot()), 'blocked prefill (5) state differs');
      assert.deepEqual(Buffer.from(threaded.snapshot()), Buffer.from(engine.snapshot()), 'threaded state differs');
      threaded.dispose();
      console.log(build.padEnd(8), variant.name.padEnd(10), 'threads x3 and blocked prefill (16, 5): logits and state identical');
    }
    if (variant.name === 'f32' && build === 'relaxed') {
      const cut = 200;
      const resumed = await load(variant, build);
      const engine2 = await load(variant, build);
      for (let i = 0; i < cut; i++) engine2.step(ids[i], false);
      const bytes = engine2.snapshot();
      for (let i = cut; i < 260; i++) engine2.step(ids[i], false);
      engine2.restore(bytes);
      assert.equal(engine2.position, cut);
      resumed.restore(bytes);
      for (let i = cut; i < ids.length; i++) {
        const a = Float32Array.from(engine2.step(ids[i])), b = Float32Array.from(resumed.step(ids[i]));
        assert.deepEqual(a, b, 'snapshot restore diverged at ' + i);
        assert.deepEqual(a, run[i], 'restored run differs from the straight run at ' + i);
      }
      console.log('snapshot at', cut, 'bytes', bytes.byteLength, 'restore ok');
    }
  }
}

// Guards at the boundaries of the runtime.
{
  const variant = variants[2];
  const dir = path.join(work, variant.dir);
  const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'model-q4.json')));
  const bytes = fs.readFileSync(path.join(dir, 'model.q4'));
  const wasm = fs.readFileSync(path.join(root, builds.relaxed));
  const engine = await createEngine(wasm, manifest, bytes);
  for (const n of engine.w.block_max() ? [0, engine.w.block_max() + 1] : []) {
    assert.equal(engine.w.prefill(n, 1), 0, 'prefill accepted a block of ' + n);
    assert.equal(engine.position, 0, 'a rejected block moved the position');
  }
  // A restore leaves no Echo matches from the session that was in the engine before.
  for (const id of ids.slice(0, 100)) engine.step(id, false);
  const snapshot = engine.snapshot();
  for (const id of [20, 21, 22, 23, 20, 21, 22, 23, 20]) engine.step(id);
  assert(engine.lastEcho().length > 0, 'the test stream has no Echo matches to go stale');
  engine.restore(snapshot);
  assert.equal(engine.lastEcho().length, 0, 'restore left stale Echo matches');
  const tampered = (edit) => {
    const m = structuredClone(manifest);
    edit(m);
    return createEngine(wasm, m, bytes);
  };
  await assert.rejects(tampered((m) => (m.tensors['blocks.0.ffn.up'].shape[0] += 2)), /rows|shape/i, 'a row count off the tile size was accepted');
  await assert.rejects(tampered((m) => (m.config.echo_cap = 2 ** 30)), /echo/i, 'an Echo capacity beyond the limit was accepted');
  console.log('boundary guards ok');
}
fs.rmSync(work, { recursive: true });
