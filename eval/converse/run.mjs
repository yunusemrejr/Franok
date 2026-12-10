#!/usr/bin/env node
// Plays the multi-turn conversations of eval/converse/convs.jsonl through Franok's full app layer on the real WASM
// runtime and writes every reply for eval/converse/grade.py. The assistant's own earlier replies stay in the
// conversation, exactly as in the app.
// Usage: node eval/converse/run.mjs --dir <model export dir> --out <pred.json> [--thread <thread export dir>]
//        [--convs eval/converse/convs.jsonl] [--format q4] [--max-tokens 160] [--ids a,b] [--layer-off]
//   --thread     use the Thread layer from that directory (thread.json + thread.bin);
//   --ablate     with --thread: bias, length and/or context (comma-separated) parts of Thread's plan left out;
//   --layer-off  the bare model without the app layer (the 2.0 baseline).
import fs from 'node:fs';
import path from 'node:path';
import { createLocalModel } from '../app/port.mjs';
import { respond, loadKnowledge } from '../../web/mind/mind.mjs';
import { act, holdable } from '../../web/mind/tools.mjs';
import { pointsAtOtherLanguage } from '../../web/language.mjs';
import { settings } from '../../web/config.mjs';
import { buildPrompt } from '../../web/session.mjs';
import { createThread } from '../../web/thread.mjs';

const ROOT = path.resolve(import.meta.dirname, '../..');
const argv = process.argv.slice(2);
const arg = (k, d) => { const i = argv.indexOf('--' + k); return i < 0 ? d : argv[i + 1]; };
if (!arg('dir') || !arg('out')) {
  console.error('Usage: node eval/converse/run.mjs --dir <model export dir> --out <pred.json> [--thread DIR] [--convs FILE] [--format q4] [--layer-off]');
  process.exit(2);
}
const layerOff = argv.includes('--layer-off');
const maxNew = Number(arg('max-tokens', 160));
let convs = fs.readFileSync(path.resolve(arg('convs', path.join(ROOT, 'eval/converse/convs.jsonl'))), 'utf8')
  .split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
if (arg('ids')) { const want = new Set(arg('ids').split(',')); convs = convs.filter((c) => want.has(c.id)); }

const model = await createLocalModel({ dir: path.resolve(arg('dir')), format: arg('format', 'q4') });
const kb = layerOff ? null : await loadKnowledge(async (n) => JSON.parse(fs.readFileSync(path.join(ROOT, 'web/mind/knowledge', n + '.json'), 'utf8')));
const config = { ...settings({ maxNew }), maxNew };
let thread = null;
if (arg('thread')) {
  const dir = path.resolve(arg('thread'));
  const t = createThread(JSON.parse(fs.readFileSync(path.join(dir, 'thread.json'), 'utf8')), fs.readFileSync(path.join(dir, 'thread.bin')));
  // --ablate bias,length,context switches parts of Thread's plan off (see converse.mjs plan()).
  const ablate = arg('ablate') ? arg('ablate').split(',') : [];
  thread = { read: (x) => t.read(x), config: { ...t.config, ABLATE: ablate }, bowBias: t.bowBias };
}

async function bare(turns, lang, session, holdTools) {
  const { ids } = buildPrompt(model.tok, turns, lang, config);
  let streamed = '';
  const ask = { type: 'generate', session, ids, maxTokens: maxNew, temperature: 0, topP: config.topP, force: {} };
  let done = await model.request({ ...ask, hold: { decision: holdTools, min: 0.45 } }, 'done', (k, d) => { if (k === 'token') streamed += d.text; });
  if (done.reason === 'held') done = await model.request(ask, 'done', (k, d) => { if (k === 'token') streamed += d.text; });
  return { text: streamed.trim(), route: 'model' };
}

const items = [];
const began = performance.now();
for (const [n, conv] of convs.entries()) {
  const lang = conv.lang === 'tr' ? 'tr' : 'en';
  const turns = [];
  let state = {}, previous = '';
  for (const [k, t] of conv.turns.entries()) {
    turns.push({ role: 'user', text: t.user });
    const holdTools = holdable(model.planNames, { language: pointsAtOtherLanguage(t.user) });
    const r = layerOff ? await bare(turns, lang, conv.id, holdTools) : await respond({
      text: t.user, turns, lang, state, force: {}, config, kb, tok: model.tok, model, planNames: model.planNames, session: conv.id,
      holdTools, holdMin: 0.45, thread, act: (e, x, l) => act(e, x, l, { tok: model.tok, names: model.planNames }),
    });
    turns.push({ role: 'assistant', text: r.text });
    state = r.state || {};
    items.push({ id: conv.id, turn: k, user: t.user, reply: r.text, previous, route: r.route, thread: r.thread ?? null });
    previous = r.text;
  }
  if ((n + 1) % 8 === 0 || n + 1 === convs.length) process.stderr.write(`[converse] ${n + 1}/${convs.length} | ${((performance.now() - began) / 1000).toFixed(0)}s\n`);
}
model.dispose();
fs.mkdirSync(path.dirname(path.resolve(arg('out'))), { recursive: true });
fs.writeFileSync(path.resolve(arg('out')), JSON.stringify({ model: arg('dir'), thread: arg('thread') ?? null, layer: !layerOff, items }, null, 1) + '\n');
console.log('wrote', items.length, 'replies');
