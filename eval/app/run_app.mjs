#!/usr/bin/env node
// Runs an evaluation set through Franok's full app layer (web/mind/mind.mjs) on the real WASM runtime and writes
// predictions in the format eval/v2/grade.py reads. `--raw` runs the bare model for comparison.
// Usage: node eval/app/run_app.mjs --dir work/v2/exports/a100-v2s --out work/app/pred.json [--prompts eval/v2/prompts.jsonl]
//        [--format q4] [--max-tokens 160] [--ids a,b] [--limit n] [--raw]
// A prompt row may carry `turns`: earlier user messages sent first (follow-up tests); `prompt` is the last one.
import fs from 'node:fs';
import path from 'node:path';
import { createLocalModel } from './port.mjs';
import { respond, loadKnowledge } from '../../web/mind/mind.mjs';
import { act, holdable } from '../../web/mind/tools.mjs';
import { pointsAtOtherLanguage } from '../../web/language.mjs';
import { settings } from '../../web/config.mjs';
import { buildPrompt } from '../../web/session.mjs';

const ROOT = path.resolve(import.meta.dirname, '../..');
const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith('--')) acc.push([a.slice(2), all[i + 1] && !all[i + 1].startsWith('--') ? all[i + 1] : true]);
  return acc;
}, []));
if (!args.dir || !args.out) {
  console.error('Usage: node eval/app/run_app.mjs --dir <export dir> --out <pred.json> [--prompts file] [--format q4] [--max-tokens 160] [--ids a,b] [--limit n] [--raw]');
  process.exit(2);
}
const format = args.format || 'q4';
const maxNew = Number(args['max-tokens'] || 160);
const promptsPath = path.resolve(args.prompts || path.join(ROOT, 'eval/v2/prompts.jsonl'));
let items = fs.readFileSync(promptsPath, 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
if (args.ids) { const want = new Set(String(args.ids).split(',')); items = items.filter((i) => want.has(i.id)); }
if (args.limit) items = items.slice(0, Number(args.limit));

const model = await createLocalModel({ dir: path.resolve(args.dir), format });
const kb = args.raw ? null : await loadKnowledge(async (name) => JSON.parse(fs.readFileSync(path.join(ROOT, 'web/mind/knowledge', name + '.json'), 'utf8')));
// settings() caps replies at 256 tokens, the app's own limit; the evaluation keeps the v2 default of 160.
const config = { ...settings({ maxNew }), maxNew };

// The 2.0 app without the new layer: Helm's tool hold, then the bare model, greedy, no cleanup.
async function bare({ text, turns, lang, session, holdTools }) {
  const { ids } = buildPrompt(model.tok, turns, lang, config);
  const ask = { type: 'generate', session, ids, maxTokens: config.maxNew, temperature: 0, topP: config.topP, force: {} };
  let plan = null, streamed = '';
  const progress = (kind, d) => { if (kind === 'plan') plan = d; if (kind === 'token') streamed += d.text; };
  let done = await model.request({ ...ask, hold: { decision: holdTools, min: 0.45 } }, 'done', progress);
  if (done.reason === 'held') {
    const made = act(plan, text, lang, { tok: model.tok, names: model.planNames });
    if (made) return { ...made, route: 'tool', plan, done, state: {} };
    done = await model.request(ask, 'done', progress);
  }
  return { text: streamed, route: 'model', plan, done, state: {} };
}
const results = [];
const began = performance.now();
let tokens = 0, genMs = 0;

for (const [n, item] of items.entries()) {
  const lang = item.lang === 'tr' ? 'tr' : 'en';
  const messages = [...(item.turns || []).filter((t) => typeof t === 'string'), item.prompt];
  const turns = [];
  let state = {}, last = null, tool = null;
  const started = performance.now();
  for (const [k, text] of messages.entries()) {
    turns.push({ role: 'user', text });
    const holdTools = holdable(model.planNames, { language: pointsAtOtherLanguage(text) });
    last = args.raw ? await bare({ text, turns, lang, session: item.id, holdTools }) : await respond({
      text, turns, lang, state, force: {}, config, kb, tok: model.tok, model, planNames: model.planNames,
      session: item.id, holdTools, holdMin: 0.45,
      act: (event, t, l) => act(event, t, l, { tok: model.tok, names: model.planNames }),
    });
    turns.push({ role: 'assistant', text: last.text });
    state = last.state || {};
    if (k === messages.length - 1) tool = last.tool || null;
  }
  const ms = performance.now() - started;
  if (last.done?.generated) { tokens += last.done.generated; genMs += last.done.ms; }
  const decisionIdx = last.plan?.decision?.top;
  const planDecision = Number.isInteger(decisionIdx) ? model.planNames.decision[decisionIdx] : null;
  // The exact calculator is the compute tool, whether Helm or the solver handed it the sum.
  const held = tool === 'calculator' ? 'compute' : ['chart', 'design', 'convert', 'timer', 'language'].includes(tool) ? tool
    : last.route === 'solve' && last.kind === 'arithmetic' ? 'compute' : null;
  results.push({
    id: item.id, category: item.category ?? null, subcategory: item.subcategory ?? null, variant_focus: item.variant_focus ?? null,
    lang, pair_id: item.pair_id ?? null, style: item.style ?? null, prompt: item.prompt, reply: last.text,
    generated_tokens: last.done?.generated ?? 0, ms: Math.round(ms), stop_reason: last.done?.reason === 'limit' && !last.checks?.length ? 'limit' : (last.done?.reason ?? 'direct'),
    plan_decision: planDecision, plan_prob: null, held_tool: held, tool_parse_ok: held ? true : null,
    route: last.route, kind: last.kind ?? null, checks: last.checks ?? [], uncertain: Boolean(last.uncertain),
    lp_mean: last.done?.lp?.mean ?? null, lp_min: last.done?.lp?.min ?? null, grounds: last.grounds ?? [],
  });
  if ((n + 1) % 20 === 0 || n + 1 === items.length)
    process.stderr.write(`[run_app] ${n + 1}/${items.length} | ${((performance.now() - began) / 1000).toFixed(0)}s\n`);
}
model.dispose();
const routes = results.reduce((m, r) => ((m[r.route] = (m[r.route] || 0) + 1), m), {});
fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
fs.writeFileSync(path.resolve(args.out), JSON.stringify({
  mode: args.raw ? 'raw' : 'app', model: path.join(args.dir, `model.${format}`), format, prompts: path.relative(ROOT, promptsPath),
  max_tokens: maxNew, temperature: 0, routes, total_ms: Math.round(performance.now() - began),
  avg_tok_per_sec: genMs ? Math.round(tokens * 1e5 / genMs) / 100 : 0, count: results.length, items: results,
}, null, 2) + '\n');
console.log('routes', JSON.stringify(routes));
