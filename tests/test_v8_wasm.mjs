// Run with node tests/test_v8_wasm.mjs after npm run build:wasm.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createEngine } from '../web/engine.mjs';

const root = path.resolve(import.meta.dirname, '..');
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'franok-v8-'));
try {
  execFileSync(path.join(root, '.venv/bin/python'), ['-m', 'tests.v8_wasm_reference', temp], { cwd: root, stdio: 'inherit' });
  const reference = JSON.parse(fs.readFileSync(path.join(temp, 'reference.json')));
  const wasm = fs.readFileSync(path.join(root, 'web/franok.wasm'));
  const load = (format) => {
    const dir = path.join(temp, format);
    return createEngine(wasm, JSON.parse(fs.readFileSync(path.join(dir, `model-${format}.json`))), fs.readFileSync(path.join(dir, `model.${format}`)));
  };
  for (const format of ['f32', 'q8', 'q4']) {
    const engine = await load(format);
    engine.setLoraWeights(reference.weights);
    let maxError = 0, snapshot;
    const actual = [];
    for (let i = 0; i < reference.ids.length; i++) {
      const logits = Float32Array.from(engine.step(reference.ids[i]));
      actual.push(logits);
      if (format === 'f32') for (let j = 0; j < logits.length; j++)
        maxError = Math.max(maxError, Math.abs(logits[j] - reference.logits[i][j]));
      if (i === 39) snapshot = engine.snapshot();
    }
    if (format === 'f32') assert(maxError < 1e-3, `f32 max error ${maxError}`);
    const resumed = await load(format);
    resumed.setLoraWeights(reference.weights);
    resumed.restore(snapshot);
    for (let i = 40; i < reference.ids.length; i++)
      assert.deepEqual(Float32Array.from(resumed.step(reference.ids[i])), actual[i], `${format} restore at ${i}`);
    console.log(`${format}: 64 steps, snapshot continuation identical${format === 'f32' ? `, max error ${maxError}` : ''}`);
    engine.dispose();
    resumed.dispose();
  }
  const engine = await load('f32');
  const logits = engine.step(16);
  logits.fill(-20);
  logits[19] = 10;
  logits[20] = 9;
  engine.ctrlConfigure(2.5, 0.05, 4, 1.75, 1, 1, 123);
  const id = engine.ctrlSample([19, 17, 18, 19, 17, 18, 19, 17, 18]);
  assert(id === 2 || id >= 16, `reserved token ${id}`);
  assert.notEqual(id, 19, 'controller repeated a forced 3-token cycle');
  assert(Array.from(engine.ctrlInfo()).every(Number.isFinite), 'non-finite controller telemetry');
  engine.dispose();
  console.log('controller: cycle guard, token validity and telemetry passed');
} finally {
  fs.rmSync(temp, { recursive: true, force: true });
}
