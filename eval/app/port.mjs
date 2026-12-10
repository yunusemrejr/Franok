// An in-process stand-in for the browser worker: the same Runner and the same request/progress contract the
// app uses, so the evaluation measures exactly what people get.
import fs from 'node:fs';
import path from 'node:path';
import { createEngine } from '../../web/engine.mjs';
import { Tokenizer } from '../../web/tokenizer.mjs';
import { Runner, planClasses } from '../../web/runner.mjs';

const ROOT = path.resolve(import.meta.dirname, '../..');

export async function createLocalModel({ dir, format = 'q4', wasm = path.join(ROOT, 'web/franok.wasm'), tokenizer } = {}) {
  const manifest = JSON.parse(fs.readFileSync(path.join(dir, `model-${format}.json`), 'utf8'));
  const engine = await createEngine(fs.readFileSync(wasm), manifest, fs.readFileSync(path.join(dir, `model.${format}`)));
  const tokPath = tokenizer ?? (fs.existsSync(path.join(dir, 'tokenizer.json')) ? path.join(dir, 'tokenizer.json') : path.join(ROOT, 'web/tokenizer.json'));
  const tok = new Tokenizer(JSON.parse(fs.readFileSync(tokPath, 'utf8')));
  let sink = null;
  const runner = new Runner(engine, tok, (type, values) => sink?.(type, values), {
    ctrl: manifest.format === 'franok-echo-v3' || manifest.format === 'franok-echo-v4',
  });
  // request(payload, expected, progress): resolves with the event named `expected`, forwards every other event.
  async function request(payload, expected, progress = () => {}) {
    let result, failure;
    sink = (type, values) => {
      const data = { type, ...values };
      if (type === expected) result = data;
      else progress(type, data);
    };
    try {
      runner.stopped = false;
      if (payload.type === 'generate') await runner.generate(payload);
      else if (payload.type === 'sense') runner.sense(payload);
      else if (payload.type === 'snapshot') runner.snapshot(payload.session);
      else if (payload.type === 'restore') runner.restore(payload.session, payload.bytes);
      else throw Error('Unknown request ' + payload.type);
    } catch (error) {
      failure = error;
    } finally {
      sink = null;
    }
    if (failure) throw failure;
    if (!result) throw Error('The runtime did not answer ' + expected + '.');
    return result;
  }
  return { request, tok, engine, runner, planNames: planClasses(engine), dispose: () => engine.dispose() };
}
