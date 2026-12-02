// Decode and prefill speed of the WASM runtime on a random-weight, full-size Franok export.
// Usage (repo root): node tools/benchmark_wasm.mjs [--repeat 3] [--positions 32,1000,20000] [--threads 1] [--chat 1] [--dir DIR]
// Medians drift on a busy machine, so the best window and the load average are printed beside them.
// The export is built once with the repo exporter and reused from DIR (default: the system temp folder).
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createEngine } from '../web/engine.mjs';

const args = Object.fromEntries(process.argv.slice(2).reduce((pairs, a, i, all) => (a.startsWith('--') ? [...pairs, [a.slice(2), all[i + 1]]] : pairs), []));
const repeat = Number(args.repeat ?? 3);
const threads = Number(args.threads ?? 1);
const positions = (args.positions ?? '32,1000,20000').split(',').map(Number);
const dir = args.dir ?? path.join(os.tmpdir(), 'franok-bench-07');
const root = path.resolve(import.meta.dirname, '..');
const WINDOW = 64;

const BUILD = `
import sys, torch
from pathlib import Path
from safetensors.torch import save_file
from franok.echo import Config, Model
from training.sixth.export import export
out = Path(sys.argv[1]); run = out / 'run'; run.mkdir(parents=True, exist_ok=True)
model = Model(Config())
save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(run / 'model.safetensors'))
(run / 'config.json').write_text(__import__('json').dumps(model.c.to_dict()))
del model
for weights in ('q4', 'q8'):
    export(run, out, weights)
`;
if (!fs.existsSync(path.join(dir, 'model.q4')) || !fs.existsSync(path.join(dir, 'model.q8'))) {
  console.log('building a random full-size export in', dir);
  execFileSync(path.join(root, '.venv/bin/python'), ['-c', BUILD, dir], { cwd: root, stdio: 'inherit' });
}

const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
// With --chat 1, decode inside replies so the Plan register is active in the measured windows.
const markers = new Map([[0, 1], [1, 5], [2, 3], [10, 2], [11, 4], [98, 2], [99, 3], [104, 2], [105, 4], [222, 2]]);
const ids = Array.from({ length: Math.max(...positions) + WINDOW * 8 }, (_, i) =>
  (args.chat === '1' ? markers.get(i % 224) : undefined) ?? (16 + (((i % 700) * 2654435761) >>> 7) % 5000));

function advance(engine, to) {
  const from = engine.position, t = performance.now();
  engine.feed(ids.slice(from, to));
  return ((to - from) * 1000) / (performance.now() - t);
}
function decode(engine, windows) {
  return Array.from({ length: windows }, () => {
    const t = performance.now();
    for (let i = 0; i < WINDOW; i++) engine.step(ids[engine.position], true);
    return (WINDOW * 1000) / (performance.now() - t);
  });
}

for (const build of ['baseline', 'relaxed']) {
  const wasm = fs.readFileSync(path.join(root, build === 'relaxed' ? 'web/franok-relaxed.wasm' : 'web/franok.wasm'));
  for (const format of ['q4', 'q8']) {
    const manifest = JSON.parse(fs.readFileSync(path.join(dir, `model-${format}.json`)));
    const threaded = threads > 1 ? fs.readFileSync(path.join(root, build === 'relaxed' ? 'web/franok-relaxed-threads.wasm' : 'web/franok-threads.wasm')) : null;
    const engine = await createEngine(wasm, manifest, fs.readFileSync(path.join(dir, `model.${format}`)), { threads, threaded });
    const row = { decode: {}, prefill: [], snapshotMB: {} };
    for (let r = 0; r < repeat; r++) {
      engine.reset();
      for (const p of positions.filter((q) => q <= 1000)) {
        const rate = advance(engine, p);
        if (p > positions[0]) row.prefill.push(rate);
        if (p >= 1000) row.snapshotMB[p] = engine.snapshot().byteLength / 1e6;
        (row.decode[p] ??= []).push(...decode(engine, 1));
      }
    }
    for (const p of positions.filter((q) => q > 1000)) {
      advance(engine, p);
      row.snapshotMB[p] = engine.snapshot().byteLength / 1e6;
      row.decode[p] = decode(engine, Math.max(repeat, 3));
    }
    const actualThreads = engine.info.threads;
    engine.dispose();
    if (actualThreads !== threads) throw Error(`Expected ${threads} compute threads, got ${actualThreads}.`);
    console.log(JSON.stringify({
      build, format, fileMB: +(manifest.bytes / 1e6).toFixed(1), prefillTokPerSec: Math.round(median(row.prefill)),
      decodeTokPerSec: Object.fromEntries(Object.entries(row.decode).map(([p, v]) => [p, +median(v).toFixed(1)])),
      bestDecodeTokPerSec: Object.fromEntries(Object.entries(row.decode).map(([p, v]) => [p, +Math.max(...v).toFixed(1)])),
      relaxed: engine.info.relaxed,
      threads: actualThreads,
      loadAverage: os.loadavg().map((v) => +v.toFixed(1)),
      snapshotMB: Object.fromEntries(Object.entries(row.snapshotMB).map(([p, v]) => [p, +v.toFixed(2)])),
    }));
  }
}
