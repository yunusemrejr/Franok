// WASM decoder against the PyTorch step() reference on a small random model.
// Usage: node tests/echo_parity.mjs from the repo root (needs the repo .venv for the reference and the exporter)
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createEngine } from '../web/engine.mjs';

const root = path.resolve(import.meta.dirname, '..');
const fixtureOnly = process.argv[2] === '--fixture';
const work = fixtureOnly ? process.argv[3] : fs.mkdtempSync(path.join(os.tmpdir(), 'echo-parity-'));
if (!fixtureOnly) process.once('exit', () => fs.rmSync(work, { recursive: true, force: true }));
// Reuse the model lane's stressed Echo model and long token stream; keep the runtime fixture here.
const reference = String.raw`
import json, sys
from pathlib import Path
import torch
from safetensors.torch import save_file
from tests.echo_reference import SMALL, build, token_stream
from training.sixth.export import export, dequantize

out = Path(sys.argv[1])
model = build(dict(SMALL, plan_layer=1, plan_width=32, sense_width=24, sense_tokens=8))
with torch.no_grad():
    for layer in model.plan.steer.values():
        layer.weight.normal_(0, 0.025)
    # Keep random Plan weights non-zero without amplifying Echo's f16 cache error twice.
    model.plan.trunk.weight.mul_(0.25)
    for head in model.plan.classes:
        getattr(model.plan, head).weight.mul_(0.25)
    model.plan.pick.weight.mul_(0.5)
    model.sense.salience.normal_(0.3, 0.5)
    model.sense.lang.bias.copy_(torch.tensor([0.25, -0.15]))
run = out / 'run'
run.mkdir(parents=True, exist_ok=True)
save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(run / 'model.safetensors'))
(run / 'config.json').write_text(json.dumps(model.c.to_dict()))
ids = [1, 5, 4, 22, 2, 3, 31, 32, 2, 4, 30, 31, 2, 3, 4, 2] + token_stream(model.c.vocab)
force = {'length': 0, 'format': 4, 'decision': 9, 'intent': 10, 'tone': 5}
sense_rows = [[], [0, 1, 7, 15], [19], [0, 19, 7, 31, 19, 127], [1, *range(16, 36)]]
logits, plans, pick, senses = [], [], [], {}
with torch.inference_mode():
    state = model.init_state()
    for i, token in enumerate(ids):
        step, state = model.step(torch.tensor([token]), state, force=force if i == 2 else None)
        logits.append(step[0].tolist())
        plans.append(model.read_plan(state)[0])
        pick.append(state.plan['pick'][0].tolist())
    for weights, embed in (('f32', 32), ('q8', 8), ('q4', 8), ('q4', 4)):
        variant = f'{weights}{embed}'
        folder = out / variant
        manifest = export(run, folder, weights, embed)
        entry = manifest['tensors']['embed']
        with (folder / f'model.{weights}').open('rb') as source:
            source.seek(entry['offset'])
            stored = dequantize(source.read(entry['bytes']), entry['shape'], entry['type'])
        original = model.embed.weight.detach().clone()
        model.embed.weight.copy_(torch.from_numpy(stored))
        senses[variant] = [x.tolist() for x in model.sense(sense_rows)]
        model.embed.weight.copy_(original)
(out / 'reference.json').write_text(json.dumps(dict(ids=ids, logits=logits, plans=plans, pick=pick, force=force, senseRows=sense_rows, senses=senses)))
`;
execFileSync(path.join(root, '.venv/bin/python'), ['-c', reference, work], { cwd: root, stdio: 'inherit' });
if (fixtureOnly) process.exit(0);
const { ids, logits, plans, pick, force, senseRows, senses } = JSON.parse(fs.readFileSync(path.join(work, 'reference.json')));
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
    // The stressed Echo fixture stores its keys/values as f16 in Wasm, so even f32 exports drift: the circuits get the
    // same 1e-3 bound as the f32 logits below.
    const circuitTol = variant.name === 'f32' ? 1e-3 : variant.name === 'q8' ? 0.015 : 0.08;
    engine.setPlanForce(force);
    let user = -1, checkedPick = 0, agreedPick = 0;
    const run = ids.map((id, i) => {
      const step = Float32Array.from(engine.step(id));
      const got = engine.lastPlan(), want = plans[i];
      if (id === 3) user = i;
      const tags = engine.lastPick();
      assert.equal(tags.length, user < 0 ? 0 : Math.min(i - user, 1024));
      if (i > user && user >= 0 && i - user <= 1024) {
        const ranked = pick[i].map((_, k) => k).sort((a, b) => pick[i][b] - pick[i][a]);
        const margin = pick[i][ranked[0]] - pick[i][ranked[1]];
        // f32 must agree away from near-ties; quantized residuals of this random fixture are held to an agreement rate.
        if (variant.name === 'f32') { if (margin > 0.005) assert.equal(tags.at(-1), ranked[0], `f32 Pick argmax at ${i}, margin ${margin}`); }
        else agreedPick += tags.at(-1) === ranked[0];
        checkedPick++;
      }
      if (!want) assert.equal(got, null);
      else {
        assert.equal(got.active, want.active);
        assert.deepEqual(got.forced, i < 9 ? force : {});
        for (const [head, wanted] of Object.entries(want.own)) {
          const error = Math.max(...got[head].p.map((p, k) => Math.abs(p - wanted[k])));
          assert(error <= circuitTol, `${variant.name} ${head} probabilities at ${i}: max error ${error}, limit ${circuitTol}`);
        }
        const expected = Object.values(want.register).flat();
        assert(Math.max(...got.register.map((p, k) => Math.abs(p - (want.active ? expected[k] : 0)))) <= circuitTol, 'register at ' + i);
        if (!want.active) assert(got.register.every((p) => p === 0));
      }
      return step;
    });
    assert(checkedPick >= 30, `${variant.name} too few Pick tags compared: ${checkedPick}`);
    const pickRate = variant.name === 'f32' ? 1 : agreedPick / checkedPick;
    assert(pickRate >= (variant.name === 'q8' ? 0.97 : 0.85), `${variant.name} Pick agreement ${pickRate.toFixed(3)}`);
    const r = (results[build + ' ' + variant.name] = compare(run));
    console.log(build.padEnd(8), variant.name.padEnd(10), 'max', r.max.toExponential(2), 'mean', r.mean.toExponential(2), 'top1', r.top1.toFixed(3));
    const [maxTol, meanTol] = variant.name === 'f32' ? [1e-3, 1e-4] : variant.name === 'q8' ? [0.06, 0.01] : [0.3, 0.05];
    assert(r.max <= maxTol && r.mean <= meanTol, `${build} ${variant.name} logits differ: ${JSON.stringify(r)}`);
    const beforeSense = Buffer.from(engine.snapshot());
    const [wantedVectors, wantedLang] = senses[variant.dir];
    for (let i = 0; i < senseRows.length; i++) {
      const { vector, lang } = engine.sense(senseRows[i]);
      assert(Math.max(...vector.map((p, k) => Math.abs(p - wantedVectors[i][k]))) <= 2e-6, 'Sense vector ' + i);
      assert(Math.max(...lang.map((p, k) => Math.abs(p - wantedLang[i][k]))) <= 2e-6, 'Sense language ' + i);
    }
    assert.deepEqual(Buffer.from(engine.snapshot()), beforeSense, 'Sense mutated decoder state');
    const threaded = await load(variant, build, { threads: 3, threaded: threadsBuild(build) });
    const blocked = await load(variant, build, { block: 16 });
    const odd = await load(variant, build, { block: 5 });
    for (const e of [threaded, blocked, odd]) e.setPlanForce(force);
    assert.equal(threaded.info.threads, 3);
    run.forEach((straight, i) => assert.deepEqual(Float32Array.from(threaded.step(ids[i])), straight, 'threaded step differs at ' + i));
    for (const e of [blocked, odd]) {
      assert.deepEqual(Float32Array.from(e.feed(ids, true)), run.at(-1), 'blocked prefill differs');
      assert.deepEqual(Buffer.from(e.snapshot()), beforeSense, 'blocked prefill state differs');
    }
    assert.deepEqual(Buffer.from(threaded.snapshot()), beforeSense, 'threaded state differs');
    threaded.dispose();
    if (variant.name === 'f32' && build === 'relaxed') {
      const cut = 11;
      const resumed = await load(variant, build);
      blocked.reset();
      blocked.setPlanForce(force);
      blocked.feed(ids.slice(0, cut));
      assert(blocked.lastPlan().active);
      const bytes = blocked.snapshot();
      const old = bytes.slice(0);
      new Uint32Array(old)[1] = 1;
      assert.throws(() => resumed.restore(old), /Unsupported snapshot version 1/);
      resumed.restore(bytes);
      assert.deepEqual(resumed.lastPlan(), blocked.lastPlan());
      assert.deepEqual(resumed.lastPick(), blocked.lastPick());
      for (let i = cut; i < ids.length; i++)
        assert.deepEqual(Float32Array.from(resumed.step(ids[i])), run[i], 'restored run differs at ' + i);
      console.log('mid-reply snapshot v2 restored; v1 rejected');
    }
    console.log(`  Plan (including tone), Pick (${checkedPick} compared), Sense, threaded decode and blocked prefill ok`);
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
  engine.reset();
  engine.feed([3, ...Array(1024).fill(20)]);
  const capped = engine.lastPick();
  assert.equal(capped.length, 1024);
  engine.feed([21, 2, 4]);
  assert.deepEqual(engine.lastPick(), capped, 'later tags are dropped once Pick is full');
  engine.step(3, false);
  assert.deepEqual(engine.lastPick(), [], 'USER resets Pick');
  console.log('Pick cap/reset and boundary guards ok');
}
console.log('echo parity ok');
