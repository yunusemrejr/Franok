import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createEngine } from '../web/engine.mjs';

const root = path.resolve(import.meta.dirname, '..');
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'franok-v2-wasm-'));
try {
  execFileSync(path.join(root, '.venv/bin/python'), ['-m', 'tests.v2_wasm_reference', temp], { cwd: root, stdio: 'inherit' });
  const wasm = fs.readFileSync(path.join(root, 'web/franok.wasm'));
  async function run(dir, ref, label, reversed = false) {
    for (const fmt of reversed ? ['f16'] : ['f16', 'q8', 'q4']) {
      const folder = label === 'real' ? dir : path.join(dir, fmt);
      const manifest = JSON.parse(fs.readFileSync(path.join(folder, `model-${fmt}.json`)));
      if (reversed) manifest.config.helm.turn_heads = Object.fromEntries(Object.entries(manifest.config.helm.turn_heads).reverse());
      if (reversed) {
        const invalid = structuredClone(manifest);
        delete invalid.config.helm.turn_heads.level;
        invalid.config.helm.turn_heads.unexpected = [];
        await assert.rejects(createEngine(wasm, invalid, fs.readFileSync(path.join(folder, `model.${fmt}`))), /missing \[level\], unknown \[unexpected\]/);
      }
      if (label === 'synthetic-reversed') {
        for (const [head, bad] of [['intent', 'chat'], ['mode', 'chat'], ['mode', ['', 'x']]]) {
          const invalid = structuredClone(manifest);
          if (head === 'mode') invalid.config.helm.mode = bad;
          else invalid.config.helm.turn_heads[head] = bad;
          await assert.rejects(createEngine(wasm, invalid, fs.readFileSync(path.join(folder, `model.${fmt}`))), /Invalid Helm/);
        }
        const oldWasm = Buffer.from(wasm);
        const exportName = Buffer.from('circuit_capacity');
        const exportOffset = oldWasm.indexOf(exportName);
        assert(exportOffset >= 0);
        oldWasm[exportOffset] = 'X'.charCodeAt(0);
        await assert.rejects(createEngine(oldWasm, manifest, fs.readFileSync(path.join(folder, `model.${fmt}`))), /incompatible with v4 Helm circuit slots/);
      }
      const load = () => createEngine(wasm, manifest, fs.readFileSync(path.join(folder, `model.${fmt}`)));
      if (label === 'synthetic' && fmt === 'f16') {
        const turns = await load();
        turns.step(3); turns.setPlanForce({ mode: 2 }); turns.step(4); turns.step(20);
        assert.equal(turns.lastPlan().mode.forced, 2);
        turns.step(2);
        assert.equal(turns.lastPlan().active, false);
        assert(turns.lastPlan().register.every(v => v === 0), 'END clears register');
        turns.step(3); turns.step(21); turns.step(4);
        assert.equal(turns.lastPlan().mode.forced, null, 'mode force must not leak into next turn');
        turns.dispose();
      }
      const engine = await load();
      assert(engine.hasHelm && engine.hasPlan && !engine.hasVault && !engine.hasLora);
      let maxLogit = 0, maxProb = 0, snap, worstStep = 0;
      const outputs = [];
      let picks = [], seenUser = false;
      for (let i = 0; i < ref.ids.length; i++) {
        if (i === 30 || i === 35) engine.setPlanForce(ref.force);
        const logits = Float32Array.from(engine.step(ref.ids[i]));
        outputs.push(logits);
        if (ref.ids[i] === 3) { seenUser = true; picks = []; }
        else if (seenUser) picks.push(ref.steps[i].pick);
        if (fmt === 'f16') assert.deepEqual(engine.lastPick(), picks, `pick at ${i}`);
        for (let j = 0; j < logits.length; j++) {
          assert(Number.isFinite(logits[j]));
          const diff = Math.abs(logits[j] - ref.steps[i].logits[j]);
          if (diff > maxLogit) { maxLogit = diff; worstStep = i; }
        }
        const plan = engine.lastPlan();
        if (ref.steps[i].active) assert.notEqual(plan, null, `${label} ${fmt} missing active plan at ${i}`);
        if (plan) {
          const actual = engine.planNames.flatMap(name => plan[name].p);
          const expected = ref.steps[i].own.concat(ref.steps[i].mode);
          for (let j = 0; j < actual.length; j++) maxProb = Math.max(maxProb, Math.abs(actual[j] - expected[j]));
          assert.equal(plan.active, ref.steps[i].active);
          if (i >= 36) for (const [name, value] of Object.entries(ref.force)) {
            assert.equal(plan[name].forced, value);
            assert.equal(plan.register[engine.planNames.slice(0, engine.planNames.indexOf(name)).reduce((n, key) => n + engine.planSizes.get(key), 0) + value], 1);
          }
          for (let j = 0; j < plan.register.length; j++) assert(Math.abs(plan.register[j] - (ref.steps[i].active ? ref.steps[i].reg[j] : 0)) < (fmt === 'f16' ? 1e-4 : 0.15), `${label} ${fmt} step ${i} register ${j}: ${plan.register[j]} vs ${ref.steps[i].active ? ref.steps[i].reg[j] : 0}`);
        }
        if (i === 39) snap = engine.snapshot();
      }
      const limit = fmt === 'f16' ? 1e-4 : label === 'synthetic' ? 0.25 : Infinity;
      console.log(`${label} ${fmt}: worst step ${worstStep} max ${maxLogit} probability ${maxProb}`);
      assert(maxLogit < limit, `${label} ${fmt} logit diff ${maxLogit}`);
      assert(maxProb < (fmt === 'f16' ? 1e-4 : label === 'synthetic' ? 0.15 : Infinity), `${label} ${fmt} prob diff ${maxProb}`);
      if (label === 'synthetic') {
        const batched = await load();
        batched.feed(ref.ids.slice(0, 30));
        batched.setPlanForce(ref.force);
        batched.feed(ref.ids.slice(30, 35));
        batched.setPlanForce(ref.force);
        batched.feed(ref.ids.slice(35, 63));
        const end = Float32Array.from(batched.step(ref.ids[63]));
        for (let j = 0; j < end.length; j++) assert(Math.abs(end[j] - outputs[63][j]) < 1e-5, `batched ${fmt} ${j}`);
        batched.dispose();
      }
      const resumed = await load(); resumed.restore(snap);
      for (let i = 40; i < ref.ids.length; i++) assert.deepEqual(Float32Array.from(resumed.step(ref.ids[i])), outputs[i], `${label} ${fmt} restore ${i}`);
      engine.ctrlConfigure(); assert(Number.isInteger(engine.ctrlSample([])));
      engine.dispose(); resumed.dispose();
      console.log(`${label} ${fmt}: max logit diff ${maxLogit}, max Helm prob diff ${maxProb}; snapshot passed`);
    }
  }
  const synthetic = JSON.parse(fs.readFileSync(path.join(temp, 'reference.json')));
  await run(temp, synthetic, 'synthetic');
  await run(temp, synthetic, 'synthetic-reversed', true);
  if (fs.existsSync(path.join(temp, 'real.json'))) await run('/tmp/v2out', JSON.parse(fs.readFileSync(path.join(temp, 'real.json'))), 'real');
  else console.log('real parity skipped: /tmp/v2init or /tmp/v2out absent');
} finally {
  fs.rmSync(temp, { recursive: true, force: true });
}
