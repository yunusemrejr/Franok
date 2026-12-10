#!/usr/bin/env node
// Franok V2 evaluation runner over the real Node/WASM runtime (web/engine.mjs).
// Zero external dependencies beyond Node built-ins and repo web/ modules.

import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { createEngine, PLAN_CLASSES } from '../../web/engine.mjs';
import { Tokenizer } from '../../web/tokenizer.mjs';
import { sampleToken } from '../../web/sampling.mjs';
import { buildPrompt } from '../../web/session.mjs';
import { defaults } from '../../web/config.mjs';
import { calculate } from '../../web/calculator.mjs';
import { build, MAKERS, wholeWords } from '../../web/make.mjs';

const END = 2;
const USER = 3;
const ASSISTANT = 4;
const HOLD_TOOLS = new Set(['compute', 'chart', 'design', 'convert', 'timer']);
const VALID_FORMATS = new Set(['q4', 'q8', 'f16', 'f32']);
const REPO_ROOT = path.resolve(import.meta.dirname, '../..');

function usage() {
  return [
    'Usage: node eval/v2/run_eval.mjs (--model <path> | --dir <dir> [--format q4|q8|f16|f32]) --out <path> [options]',
    '',
    'Options:',
    '  --model <path>        Model weight file (required unless --dir is set, e.g. work/v8/exports/model.q4)',
    '  --dir <path>          Model export directory; resolves model.<format> and model-<format>.json',
    '  --format <fmt>        Weight format for --dir: q4|q8|f16|f32 (default: q4 when --dir is given)',
    '  --manifest <path>     Manifest JSON (default: inferred model-<ext>.json next to --model)',
    '  --tokenizer <path>    Tokenizer JSON (default: tokenizer.json next to --model, else web/tokenizer.json)',
    '  --wasm <path>         WASM runtime (default: web/franok.wasm)',
    '  --prompts <path>      Prompts JSONL (default: eval/v2/prompts.jsonl)',
    '  --out <path>          Output predictions JSON path (required)',
    '  --max-tokens <int>    Max generated tokens per prompt (default: 160)',
    '  --max-new-tokens <int> Alias for --max-tokens',
    '  --temperature <float> Sampling temperature; 0 = greedy/reproducible (default: 0)',
    '  --top-p <float>       Top-p nucleus cutoff when temperature > 0 (default: 0.89)',
    '  --hold-min <float>    Plan decision hold threshold (default: 0.45)',
    '  --seed <int>          RNG seed for sampling (default: 42)',
    '  --limit <int>         Run only first N selected prompts',
    '  --ids <comma-list>    Run only prompts with matching IDs',
    '  --help                Show this help',
  ].join('\n');
}

function parseArgs(argv) {
  const opts = {
    model: null,
    dir: null,
    format: null,
    manifest: null,
    tokenizer: null,
    wasm: path.join(REPO_ROOT, 'web/franok.wasm'),
    prompts: path.join(REPO_ROOT, 'eval/v2/prompts.jsonl'),
    out: null,
    maxTokens: 160,
    temperature: 0,
    topP: 0.89,
    holdMin: 0.45,
    seed: 42,
    limit: null,
    ids: null,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') {
      console.log(usage());
      process.exit(0);
    }
    if (!arg.startsWith('--')) throw new Error(`Unexpected positional argument: ${arg}`);
    const eq = arg.indexOf('=');
    const key = eq >= 0 ? arg.slice(2, eq) : arg.slice(2);
    const val = eq >= 0 ? arg.slice(eq + 1) : argv[++i];
    if (val === undefined) throw new Error(`Missing value for --${key}`);

    switch (key) {
      case 'model': opts.model = val; break;
      case 'dir': opts.dir = val; break;
      case 'format': {
        const fmt = String(val).trim().toLowerCase();
        if (!VALID_FORMATS.has(fmt)) {
          throw new Error(`--format must be one of q4, q8, f16, f32, got: ${val}`);
        }
        opts.format = fmt;
        break;
      }
      case 'manifest': opts.manifest = val; break;
      case 'tokenizer': opts.tokenizer = val; break;
      case 'wasm': opts.wasm = val; break;
      case 'prompts': opts.prompts = val; break;
      case 'out': opts.out = val; break;
      case 'max-tokens':
      case 'max-new-tokens':
        opts.maxTokens = parsePositiveInt(val, `--${key}`, 1, 4096);
        break;
      case 'temperature': opts.temperature = parseFiniteFloat(val, '--temperature', 0, 1.5); break;
      case 'top-p': opts.topP = parseFiniteFloat(val, '--top-p', 0.15, 1.0); break;
      case 'hold-min': opts.holdMin = parseFiniteFloat(val, '--hold-min', 0, 1.0); break;
      case 'seed': opts.seed = parsePositiveInt(val, '--seed', 0, 0xffffffff); break;
      case 'limit': opts.limit = parsePositiveInt(val, '--limit', 1, 1000000); break;
      case 'ids':
        opts.ids = val.split(',').map((s) => s.trim()).filter(Boolean);
        if (!opts.ids.length) throw new Error('--ids must contain at least one prompt ID');
        break;
      default:
        throw new Error(`Unknown option: --${key}`);
    }
  }

  if (opts.dir && opts.model) throw new Error('--dir and --model cannot be used together');

  if (opts.dir) {
    const fmt = opts.format ?? 'q4';
    if (!opts.model) opts.model = path.join(opts.dir, `model.${fmt}`);
    if (!opts.manifest) opts.manifest = path.join(opts.dir, `model-${fmt}.json`);
  }

  if (!opts.model) throw new Error('--model or --dir is required');
  if (!opts.out) throw new Error('--out is required');
  return opts;
}

function parsePositiveInt(raw, flag, min, max) {
  if (!/^-?\d+$/.test(String(raw).trim())) throw new Error(`${flag} must be an integer, got: ${raw}`);
  const n = Number(raw);
  if (!Number.isInteger(n) || n < min || n > max) throw new Error(`${flag} must be in [${min}, ${max}], got: ${raw}`);
  return n;
}

function parseFiniteFloat(raw, flag, min, max) {
  const n = Number(raw);
  if (!Number.isFinite(n) || n < min || n > max) throw new Error(`${flag} must be in [${min}, ${max}], got: ${raw}`);
  return n;
}

function inferManifestPath(modelPath) {
  const dir = path.dirname(modelPath);
  const ext = path.extname(modelPath).replace(/^\./, '');
  const base = path.basename(modelPath, ext ? `.${ext}` : '');
  const candidates = [];
  if (ext) {
    candidates.push(path.join(dir, `${base}-${ext}.json`));
    if (base !== 'model') candidates.push(path.join(dir, `model-${ext}.json`));
  }
  candidates.push(path.join(dir, `${base}.json`));
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error(`Could not infer manifest next to ${modelPath}; tried: ${candidates.join(', ')}`);
}

function inferTokenizerPath(modelPath) {
  const beside = path.join(path.dirname(modelPath), 'tokenizer.json');
  if (fs.existsSync(beside)) return beside;
  const fallback = path.join(REPO_ROOT, 'web/tokenizer.json');
  if (fs.existsSync(fallback)) return fallback;
  throw new Error(`Could not locate tokenizer.json next to ${modelPath} or at ${fallback}`);
}

function inferVersion(modelPath, manifest) {
  if (typeof manifest.version === 'string' && manifest.version.trim()) return manifest.version.trim();
  const candidates = [
    path.join(path.dirname(modelPath), 'release.json'),
    path.join(REPO_ROOT, 'web/release.json'),
  ];
  for (const relPath of candidates) {
    if (!fs.existsSync(relPath)) continue;
    try {
      const rel = JSON.parse(fs.readFileSync(relPath, 'utf8'));
      const matched = Object.values(rel.formats ?? {}).some((f) => f?.sha256 && f.sha256 === manifest.sha256);
      if (matched && typeof rel.version === 'string') return rel.version;
    } catch {
      // Ignore malformed release.json
    }
  }
  return null;
}

function loadPrompts(promptsPath, idsFilter, limit) {
  const raw = fs.readFileSync(promptsPath, 'utf8');
  const items = [];
  const lines = raw.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    let obj;
    try {
      obj = JSON.parse(line);
    } catch (e) {
      throw new Error(`Invalid JSON on line ${i + 1} of ${promptsPath}: ${e.message}`);
    }
    if (!obj || typeof obj.id !== 'string' || typeof obj.prompt !== 'string') {
      throw new Error(`Prompt on line ${i + 1} of ${promptsPath} must have string 'id' and 'prompt'`);
    }
    items.push(obj);
  }

  let selected = items;
  if (idsFilter) {
    const wanted = new Set(idsFilter);
    selected = items.filter((item) => wanted.has(item.id));
    const found = new Set(selected.map((item) => item.id));
    const missing = idsFilter.filter((id) => !found.has(id));
    if (missing.length) {
      throw new Error(`Requested --ids not found in ${promptsPath}: ${missing.join(', ')}`);
    }
  }
  if (limit !== null) selected = selected.slice(0, limit);
  if (!selected.length) throw new Error(`No prompts selected from ${promptsPath}`);
  return selected;
}

// Same Mulberry32 PRNG as web/worker.mjs for reproducible temperature > 0 runs.
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function splitPieces(tok, text) {
  const ids = tok.encode(text);
  const decoder = new TextDecoder();
  const pieces = ids.map((id) => decoder.decode(tok.pieces[id], { stream: true }));
  return { ids, pieces };
}

function evaluateToolParse(heldTool, promptText, lang, tok, pickNames, currentPlan) {
  if (!heldTool) return null;
  if (heldTool === 'compute') {
    return calculate(promptText, lang) !== null;
  }
  if (MAKERS.includes(heldTool)) {
    const { pieces } = splitPieces(tok, promptText);
    // Exact web/app.mjs alignment: Pick covers user tokens + trailing END token.
    let pick;
    if (pickNames.length === pieces.length + 1) {
      pick = wholeWords(pieces, pickNames.slice(0, pieces.length));
    } else if (pickNames.length === pieces.length) {
      pick = wholeWords(pieces, pickNames);
    } else {
      pick = pieces.map(() => 'none');
    }
    const toneIdx = currentPlan?.tone?.top;
    const tone = Number.isInteger(toneIdx) ? PLAN_CLASSES.tone[toneIdx] : undefined;
    const made = build(heldTool, { text: promptText, lang, pieces, pick, tone });
    return made !== null;
  }
  return null;
}

const round2 = (n) => Math.round(n * 100) / 100;
const round4 = (n) => Math.round(n * 10000) / 10000;
function displayPath(absPath) {
  const rel = path.relative(REPO_ROOT, absPath);
  return rel && !rel.startsWith('..') && !path.isAbsolute(rel) ? rel : absPath;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const modelPath = path.resolve(opts.model);
  const manifestPath = path.resolve(opts.manifest ?? inferManifestPath(modelPath));
  const tokenizerPath = path.resolve(opts.tokenizer ?? inferTokenizerPath(modelPath));
  const wasmPath = path.resolve(opts.wasm);
  const promptsPath = path.resolve(opts.prompts);
  const outPath = path.resolve(opts.out);

  for (const [label, p] of [
    ['Model', modelPath],
    ['Manifest', manifestPath],
    ['Tokenizer', tokenizerPath],
    ['WASM', wasmPath],
    ['Prompts', promptsPath],
  ]) {
    if (!fs.existsSync(p)) throw new Error(`${label} file not found: ${p}`);
  }

  const prompts = loadPrompts(promptsPath, opts.ids, opts.limit);
  const wasmBytes = fs.readFileSync(wasmPath);
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  const modelBytes = fs.readFileSync(modelPath);
  const tokSpec = JSON.parse(fs.readFileSync(tokenizerPath, 'utf8'));

  const engine = await createEngine(wasmBytes, manifest, modelBytes);
  const tok = new Tokenizer(tokSpec);
  const engineV3 = manifest.format === 'franok-echo-v3';
  const engineV4 = manifest.format === 'franok-echo-v4';
  const hasCtrl = (engineV3 || engineV4) && typeof engine.w?.ctrl_sample === 'function';
  const version = inferVersion(modelPath, manifest);

  const runStart = performance.now();
  const results = [];
  let totalGenerated = 0;
  let totalGenMs = 0;

  try {
    for (let idx = 0; idx < prompts.length; idx++) {
      const item = prompts[idx];
      const lang = item.lang === 'tr' ? 'tr' : 'en';
      const turns = Array.isArray(item.turns) && item.turns.length
        ? item.turns
        : [{ role: 'user', text: item.prompt }];
      const { ids } = buildPrompt(tok, turns, lang, { system: defaults[lang] || defaults.en });
      const tail = ids.length - 1;

      engine.reset();
      if (tail > 0) engine.feed(ids.slice(0, tail));
      if (engine.hasPlan) engine.setPlanForce({});
      let logits = engine.feed([ids[tail]], true);

      const currentPlan = ids[tail] === ASSISTANT ? engine.lastPlan() : null;
      const userIdx = ids.lastIndexOf(USER);
      const rawPick = userIdx < 0 ? [] : engine.lastPick().slice(0, Math.max(0, tail - userIdx - 1));
      const pickNames = rawPick.map((c) => PLAN_CLASSES.pick[c] || 'none');

      const samplingOptions = { temperature: opts.temperature, topP: opts.topP };
      const itemSeed = (opts.seed + idx) >>> 0;
      const controller = hasCtrl
        ? { ...samplingOptions, targetTau: 2.5, minP: 0.05, dryMult: 0.8, dryBase: 1.75, seed: itemSeed }
        : null;
      const random = seeded(itemSeed);

      if ((engineV3 || engineV4) && ids[tail] === ASSISTANT) {
        if (engineV3 && typeof engine.routeLoraFromPlan === 'function') engine.routeLoraFromPlan();
        if (typeof engine.ctrlReset === 'function') engine.ctrlReset();
        if (hasCtrl && typeof engine.ctrlConfigure === 'function') engine.ctrlConfigure(controller);
      }

      // Plan decision & tool evaluation.
      const decisionIdx = currentPlan?.decision?.top;
      const planDecision = Number.isInteger(decisionIdx) ? (PLAN_CLASSES.decision[decisionIdx] ?? null) : null;
      const rawProb = Number.isInteger(decisionIdx) ? currentPlan?.decision?.p?.[decisionIdx] : null;
      const planProb = Number.isFinite(rawProb) ? round4(rawProb) : null;
      const heldTool =
        planDecision && HOLD_TOOLS.has(planDecision) && rawProb !== null && Number.isFinite(rawProb) && rawProb >= opts.holdMin
          ? planDecision
          : null;
      const toolParseOk = evaluateToolParse(heldTool, item.prompt, lang, tok, pickNames, currentPlan);

      // Capture LoRA routing right after routeLoraFromPlan().
      const loraRaw = engineV3 && typeof engine.loraInfo === 'function' ? engine.loraInfo() : null;
      const lora = loraRaw
        ? loraRaw.names
            .map((name, i) => ({ name, weight: round4(loraRaw.weights[i]) }))
            .filter((a) => a.weight > 0)
        : null;

      // Always generate reply tokens (even when heldTool triggers) so both tool routing and text fallback are measured.
      // Passing engine when hasV3Ctrl is true matches web/worker.mjs exactly:
      // runtime/echo.c ctrl_sample applies DRY/loop guards and uses deterministic greedy argmax when temperature <= 1e-4.
      const generated = [];
      let stopReason = 'limit';
      const genStart = performance.now();

      for (let step = 0; step < opts.maxTokens; step++) {
        const id = sampleToken(
          logits,
          generated,
          hasCtrl ? controller : samplingOptions,
          random,
          hasCtrl ? engine : null,
        );
        if (id === END) {
          engine.step(id, false);
          stopReason = 'end';
          break;
        }
        generated.push(id);
        const isLast = step + 1 === opts.maxTokens;
        logits = engine.step(id, !isLast);
      }

      const ms = performance.now() - genStart;
      const tokPerSec = generated.length > 0 && ms > 0 ? (generated.length * 1000) / ms : 0;
      totalGenerated += generated.length;
      totalGenMs += ms;

      const vaultRaw = engineV3 && typeof engine.vaultInfo === 'function' ? engine.vaultInfo() : null;
      const vaultChunks = vaultRaw ? vaultRaw.numChunks : 0;
      const reply = tok.decode(generated);

      results.push({
        id: item.id,
        category: item.category ?? null,
        subcategory: item.subcategory ?? null,
        variant_focus: item.variant_focus ?? null,
        lang,
        pair_id: item.pair_id ?? null,
        style: item.style ?? null,
        prompt: item.prompt,
        reply,
        generated_tokens: generated.length,
        ms: round2(ms),
        tok_per_sec: round2(tokPerSec),
        stop_reason: stopReason,
        plan_decision: planDecision,
        plan_prob: planProb,
        held_tool: heldTool,
        tool_parse_ok: toolParseOk,
        lora,
        vault_chunks: vaultChunks,
      });

      const done = idx + 1;
      if (done % 20 === 0 || done === prompts.length) {
        const elapsedS = (performance.now() - runStart) / 1000;
        const avgTps = totalGenMs > 0 ? (totalGenerated * 1000) / totalGenMs : 0;
        process.stderr.write(
          `[run_eval] ${done}/${prompts.length} (${((100 * done) / prompts.length).toFixed(1)}%) | avg ${avgTps.toFixed(1)} tok/s | elapsed ${elapsedS.toFixed(1)}s\n`,
        );
      }
    }
  } finally {
    engine.dispose();
  }

  const totalMs = performance.now() - runStart;
  const avgTokPerSec = totalGenMs > 0 ? (totalGenerated * 1000) / totalGenMs : 0;

  const payload = {
    model: opts.model,
    manifest: opts.manifest ?? displayPath(manifestPath),
    version,
    parameters: engine.info.params,
    format: manifest.weights,
    engine_format: manifest.format,
    sha256: manifest.sha256 ?? null,
    wasm: displayPath(wasmPath),
    tokenizer: displayPath(tokenizerPath),
    prompts: displayPath(promptsPath),
    max_tokens: opts.maxTokens,
    temperature: opts.temperature,
    top_p: opts.topP,
    hold_min: opts.holdMin,
    seed: opts.seed,
    total_ms: round2(totalMs),
    avg_tok_per_sec: round2(avgTokPerSec),
    count: results.length,
    items: results,
  };

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2) + '\n', 'utf8');
}

main().catch((err) => {
  process.stderr.write(`run_eval error: ${err?.stack || err}\n`);
  process.exit(1);
});
