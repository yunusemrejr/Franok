#!/usr/bin/env node
// Forced Helm decisions: does forcing a plan class move the generated reply in the forced direction?
//
// For each of 64 neutral explanation requests (48 English, 16 Turkish) the model writes five replies:
// unforced, level forced to its simplest class, level forced to its most technical class, length forced
// to its shortest class and length forced to its longest class. Everything else matches eval/v2/run_eval.mjs:
// same prompt builder, same ctrl_sample controller, temperature 0 (greedy), 300 new tokens, END stops.
// Only the forced head differs between the five runs, so a difference in the reply comes from the force.
//
// Metrics per reply: word count and mean letters per word. A pair "moves in the forced direction" when
//   level:  mean word length of the technical reply > that of the simple reply
//   length: word count of the long reply > that of the brief reply
// Ties do not count as moves.

import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { createEngine } from '../../web/engine.mjs';
import { Tokenizer } from '../../web/tokenizer.mjs';
import { sampleToken } from '../../web/sampling.mjs';
import { buildPrompt } from '../../web/session.mjs';
import { defaults } from '../../web/config.mjs';

const END = 2;
const ASSISTANT = 4;
const REPO_ROOT = path.resolve(import.meta.dirname, '../..');
const WEIGHTS = new Set(['q4', 'q8', 'f16']);

// `concept` is the stem that must not occur anywhere in eval/v2/prompts.jsonl (checked at start-up),
// so the concepts stay unseen by the benchmark the model is scored on.
const PROMPTS = [
  ['en', 'Tell me about magnets.', 'magnet'],
  ['en', 'Tell me about volcanoes.', 'volcano'],
  ['en', 'Tell me about the printing press.', 'printing press'],
  ['en', 'Tell me about GPS.', 'gps'],
  ['en', 'Tell me about ocean tides.', 'tide'],
  ['en', 'Tell me about glaciers.', 'glacier'],
  ['en', 'Tell me about refrigerators.', 'refrigerator'],
  ['en', 'Tell me about microwave ovens.', 'microwave'],
  ['en', 'Tell me about bridges.', 'bridge'],
  ['en', 'Tell me about compasses.', 'compass'],
  ['en', 'Tell me about telescopes.', 'telescope'],
  ['en', 'Tell me about the water cycle.', 'water cycle'],
  ['en', 'Tell me about lighthouses.', 'lighthouse'],
  ['en', 'Tell me about the steam engine.', 'steam engine'],
  ['en', 'Tell me about Wi-Fi.', 'wi-fi'],
  ['en', 'Tell me about solar eclipses.', 'eclipse'],
  ['tr', 'Volkanları anlatır mısın?', 'volkan'],
  ['tr', 'Mıknatısları anlatır mısın?', 'mıknatıs'],
  ['tr', 'Buzulları anlatır mısın?', 'buzul'],
  ['tr', 'Pusulayı anlatır mısın?', 'pusula'],
  ['tr', 'Teleskopu anlatır mısın?', 'teleskop'],
  ['tr', 'Matbaayı anlatır mısın?', 'matbaa'],
  ['tr', 'Buzdolabını anlatır mısın?', 'buzdolabı'],
  ['tr', 'Gelgiti anlatır mısın?', 'gelgit'],
  ['en', 'Tell me about elevators.', 'elevator'],
  ['en', 'Tell me about parachutes.', 'parachute'],
  ['en', 'Tell me about zippers.', 'zipper'],
  ['en', 'Tell me about submarines.', 'submarine'],
  ['en', 'Tell me about helicopters.', 'helicopter'],
  ['en', 'Tell me about skyscrapers.', 'skyscraper'],
  ['en', 'Tell me about windmills.', 'windmill'],
  ['en', 'Tell me about hot air balloons.', 'hot air balloon'],
  ['en', 'Tell me about fireworks.', 'firework'],
  ['en', 'Tell me about mirrors.', 'mirror'],
  ['en', 'Tell me about bicycles.', 'bicycle'],
  ['en', 'Tell me about escalators.', 'escalator'],
  ['en', 'Tell me about barcodes.', 'barcode'],
  ['en', 'Tell me about fiber optics.', 'fiber optic'],
  ['en', 'Tell me about 3D printers.', '3d print'],
  ['en', 'Tell me about satellites.', 'satellite'],
  ['en', 'Tell me about cameras.', 'camera'],
  ['en', 'Tell me about headphones.', 'headphone'],
  ['en', 'Tell me about the abacus.', 'abacus'],
  ['en', 'Tell me about the telegraph.', 'telegraph'],
  ['en', 'Tell me about the pyramids of Egypt.', 'pyramid'],
  ['en', 'Tell me about the Silk Road.', 'silk road'],
  ['en', 'Tell me about the Industrial Revolution.', 'industrial revolution'],
  ['en', 'Tell me about the Renaissance.', 'renaissance'],
  ['en', 'Tell me about the Great Wall of China.', 'great wall'],
  ['en', 'Tell me about Viking ships.', 'viking'],
  ['en', 'Tell me about sundials.', 'sundial'],
  ['en', 'Tell me about tornadoes.', 'tornado'],
  ['en', 'Tell me about coral reefs.', 'coral'],
  ['en', 'Tell me about geysers.', 'geyser'],
  ['en', 'Tell me about aqueducts.', 'aqueduct'],
  ['en', 'Tell me about periscopes.', 'periscope'],
  ['tr', 'Asansörü anlatır mısın?', 'asansör'],
  ['tr', 'Paraşütü anlatır mısın?', 'paraşüt'],
  ['tr', 'Denizaltıyı anlatır mısın?', 'denizaltı'],
  ['tr', 'Uyduyu anlatır mısın?', 'uydu'],
  ['tr', 'Barkodu anlatır mısın?', 'barkod'],
  ['tr', 'Fermuarı anlatır mısın?', 'fermuar'],
  ['tr', 'Piramitleri anlatır mısın?', 'piramit'],
  ['tr', 'Yel değirmenini anlatır mısın?', 'yel değirmeni'],
].map(([lang, text, concept], i) => ({ n: i + 1, lang, text, concept }));

// Each condition forces at most one head; `null` leaves every head to the model.
const CONDITIONS = [
  { key: 'unforced', head: null, label: null },
  { key: 'level_simple', head: 'level', label: 'simple' },
  { key: 'level_technical', head: 'level', label: 'technical' },
  { key: 'length_brief', head: 'length', label: 'brief' },
  { key: 'length_long', head: 'length', label: 'long' },
];

// level: technical word length vs simple; length: long word count vs brief.
const PAIRS = [
  { key: 'level', low: 'level_simple', high: 'level_technical', metric: 'mean_word_len', direction: 'technical mean word length > simple mean word length' },
  { key: 'length', low: 'length_brief', high: 'length_long', metric: 'words', direction: 'long word count > brief word count' },
];

function usage() {
  return [
    'Usage: node eval/v2/forced_decisions.mjs --model <dir> --weights q4|q8|f16 --out <file> [--threads N]',
    '',
    '  --model <dir>     Export directory with model.<weights>, model-<weights>.json and tokenizer.json',
    '  --weights <fmt>   q4|q8|f16 (default q4)',
    '  --out <file>      Result JSON path',
    '  --threads <int>   Compute threads, 1 to 8 (default 1; results do not depend on it)',
    '  --only <list>     Run only these 1-based prompt numbers, e.g. 1,17 (smoke runs)',
    '  --prompts <file>  Benchmark prompts checked for concept overlap (default eval/v2/prompts.jsonl)',
    '  --max-tokens <n>  New tokens per reply (default 300)',
  ].join('\n');
}

function parseArgs(argv) {
  const opts = { model: null, weights: 'q4', out: null, threads: 1, only: null, prompts: path.join(REPO_ROOT, 'eval/v2/prompts.jsonl'), maxTokens: 300 };
  const int = (raw, flag, min, max) => {
    if (!/^\d+$/.test(String(raw).trim()) || Number(raw) < min || Number(raw) > max)
      throw new Error(`${flag} must be an integer in [${min}, ${max}], got: ${raw}`);
    return Number(raw);
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') { console.log(usage()); process.exit(0); }
    if (!arg.startsWith('--')) throw new Error(`Unexpected positional argument: ${arg}`);
    const key = arg.slice(2);
    const val = argv[++i];
    if (val === undefined) throw new Error(`Missing value for --${key}`);
    switch (key) {
      case 'model': opts.model = val; break;
      case 'weights':
        if (!WEIGHTS.has(val)) throw new Error(`--weights must be q4, q8 or f16, got: ${val}`);
        opts.weights = val;
        break;
      case 'out': opts.out = val; break;
      case 'threads': opts.threads = int(val, '--threads', 1, 8); break;
      case 'max-tokens': opts.maxTokens = int(val, '--max-tokens', 1, 4096); break;
      case 'prompts': opts.prompts = val; break;
      case 'only':
        opts.only = val.split(',').map((s) => int(s, '--only', 1, PROMPTS.length));
        break;
      default: throw new Error(`Unknown option: --${key}`);
    }
  }
  if (!opts.model) throw new Error('--model is required');
  if (!opts.out) throw new Error('--out is required');
  return opts;
}

// The concept stems must be absent from the benchmark prompts.
function checkUnseen(promptsPath) {
  const fold = (s, lang) => s.normalize('NFKC').toLocaleLowerCase(lang);
  const bench = fs.readFileSync(promptsPath, 'utf8');
  const hay = { en: fold(bench, 'en'), tr: fold(bench, 'tr') };
  const clash = PROMPTS.filter((p) => hay[p.lang].includes(fold(p.concept, p.lang)) || hay.en.includes(fold(p.concept, 'en')));
  if (clash.length) throw new Error(`Concepts found in ${promptsPath}: ${clash.map((p) => p.concept).join(', ')}`);
}

// Same Mulberry32 PRNG as run_eval.mjs and web/worker.mjs.
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A word is a run of letters, joined across an inner apostrophe or hyphen ("don't", "Wi-Fi").
// Its length counts letters only, so digits and punctuation do not lengthen it.
const WORD = /[\p{L}\p{M}]+(?:['’-][\p{L}\p{M}]+)*/gu;
const NOT_LETTER = /[^\p{L}\p{M}]/gu;
function measure(text) {
  const words = text.match(WORD) ?? [];
  const letters = words.reduce((n, w) => n + w.replace(NOT_LETTER, '').length, 0);
  return { words: words.length, mean_word_len: words.length ? letters / words.length : null };
}

const round = (n, d = 3) => (n === null ? null : Math.round(n * 10 ** d) / 10 ** d);
const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

// 95% Wilson interval for k of n.
function wilson(k, n) {
  const z = 1.96, p = k / n, d = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / d;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}

// One-sided exact sign test: chance of k or more moves among n untied pairs if each were a coin flip.
function signTest(k, n) {
  if (n === 0) return null;
  let choose = 1, tail = 0;
  for (let i = 0; i <= n; i++) {
    if (i > 0) choose = (choose * (n - i + 1)) / i;
    if (i >= k) tail += choose;
  }
  return tail / 2 ** n;
}

function classIndex(manifest, head, label) {
  const names = manifest.config?.helm?.turn_heads?.[head];
  if (!Array.isArray(names)) throw new Error(`Manifest has no Helm head "${head}"`);
  const i = names.indexOf(label);
  if (i < 0) throw new Error(`Helm head "${head}" has no class "${label}" (classes: ${names.join(', ')})`);
  return i;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const dir = path.resolve(opts.model);
  const files = {
    model: path.join(dir, `model.${opts.weights}`),
    manifest: path.join(dir, `model-${opts.weights}.json`),
    tokenizer: fs.existsSync(path.join(dir, 'tokenizer.json')) ? path.join(dir, 'tokenizer.json') : path.join(REPO_ROOT, 'web/tokenizer.json'),
    wasm: path.join(REPO_ROOT, 'web/franok.wasm'),
    threaded: path.join(REPO_ROOT, 'web/franok-threads.wasm'),
    prompts: path.resolve(opts.prompts),
  };
  for (const [label, p] of Object.entries(files)) {
    if (label === 'threaded' && opts.threads === 1) continue;
    if (!fs.existsSync(p)) throw new Error(`${label} file not found: ${p}`);
  }
  checkUnseen(files.prompts);

  const manifest = JSON.parse(fs.readFileSync(files.manifest, 'utf8'));
  if (manifest.format !== 'franok-echo-v4') throw new Error(`Needs a franok-echo-v4 model, got ${manifest.format}`);
  const tokSpec = JSON.parse(fs.readFileSync(files.tokenizer, 'utf8'));
  const engine = await createEngine(
    fs.readFileSync(files.wasm), manifest, fs.readFileSync(files.model),
    opts.threads > 1 ? { threads: opts.threads, threaded: fs.readFileSync(files.threaded) } : {},
  );
  const tok = new Tokenizer(tokSpec);
  if (!engine.hasPlan || !engine.hasHelm) throw new Error('The model has no Helm heads to force.');
  const hasCtrl = typeof engine.w?.ctrl_sample === 'function';
  if (!hasCtrl) throw new Error('The runtime lacks ctrl_sample; run_eval.mjs generation cannot be matched.');

  // Class indices come from the manifest, so they follow the model rather than a hard-coded list.
  const conditions = CONDITIONS.map((c) => ({ ...c, index: c.head ? classIndex(manifest, c.head, c.label) : null }));
  const classes = {
    level: manifest.config.helm.turn_heads.level,
    length: manifest.config.helm.turn_heads.length,
  };
  const chosen = Object.fromEntries(conditions.filter((c) => c.head).map((c) => [c.key, { head: c.head, class: c.label, index: c.index }]));
  const selected = opts.only ? PROMPTS.filter((p) => opts.only.includes(p.n)) : PROMPTS;
  process.stderr.write(`[forced] threads ${engine.info.threads}; level classes ${classes.level.join('/')}; length classes ${classes.length.join('/')}\n`);

  const threads = engine.info.threads;
  const start = performance.now();
  const items = [];
  let totalTokens = 0;
  try {
    for (const prompt of selected) {
      const lang = prompt.lang;
      const { ids } = buildPrompt(tok, [{ role: 'user', text: prompt.text }], lang, { system: defaults[lang] || defaults.en });
      const tail = ids.length - 1;
      if (ids[tail] !== ASSISTANT) throw new Error('Prompt does not end in ASSISTANT.');
      const item = { n: prompt.n, lang, prompt: prompt.text, concept: prompt.concept, runs: {} };

      for (const cond of conditions) {
        engine.reset();
        if (tail > 0) engine.feed(ids.slice(0, tail));
        engine.setPlanForce({}); // clear the previous run's force before this run's own
        if (cond.head) engine.setPlanForce({ [cond.head]: cond.index });
        let logits = engine.feed([ids[tail]], true);
        const plan = engine.lastPlan();
        if (cond.head && plan?.forced?.[cond.head] !== cond.index)
          throw new Error(`Force ${cond.head}=${cond.label} did not reach the plan (prompt ${prompt.n}).`);

        // Same controller and generation loop as run_eval.mjs (temperature 0 is greedy argmax).
        const seed = (42 + prompt.n - 1) >>> 0;
        const controller = { temperature: 0, topP: 0.89, targetTau: 2.5, minP: 0.05, dryMult: 0.8, dryBase: 1.75, seed };
        const random = seeded(seed);
        if (typeof engine.ctrlReset === 'function') engine.ctrlReset();
        if (typeof engine.ctrlConfigure === 'function') engine.ctrlConfigure(controller);
        const generated = [];
        let stop = 'limit';
        for (let step = 0; step < opts.maxTokens; step++) {
          const id = sampleToken(logits, generated, controller, random, engine);
          if (id === END) { engine.step(id, false); stop = 'end'; break; }
          generated.push(id);
          logits = engine.step(id, step + 1 !== opts.maxTokens);
        }
        totalTokens += generated.length;
        const reply = tok.decode(generated);
        item.runs[cond.key] = {
          reply,
          tokens: generated.length,
          stop,
          ...measure(reply),
          model_level: plan?.level ? classes.level[plan.level.top] : null,
          model_length: plan?.length ? classes.length[plan.length.top] : null,
        };
      }
      items.push(item);
      process.stderr.write(`[forced] ${items.length}/${selected.length} | ${((performance.now() - start) / 1000).toFixed(0)}s\n`);
    }
  } finally {
    engine.dispose();
  }

  // Pairwise results over the prompts that ran.
  const n = items.length;
  const summary = {};
  for (const pair of PAIRS) {
    const val = (it, key) => it.runs[key][pair.metric];
    let moved = 0, ties = 0, reversed = 0, undefinedPairs = 0, between = 0, betweenStrict = 0;
    const byLang = {};
    for (const it of items) {
      const a = val(it, pair.low), b = val(it, pair.high), u = val(it, 'unforced');
      if (a === null || b === null) { undefinedPairs++; continue; }
      const row = (byLang[it.lang] ??= { prompts: 0, moved: 0, reversed: 0, ties: 0 });
      row.prompts++;
      if (b > a) { moved++; row.moved++; } else if (b < a) { reversed++; row.reversed++; } else { ties++; row.ties++; }
      if (u !== null && u >= Math.min(a, b) && u <= Math.max(a, b)) between++;
      if (u !== null && u > Math.min(a, b) && u < Math.max(a, b)) betweenStrict++;
    }
    const [lo, hi] = wilson(moved, n);
    const classMeans = {};
    for (const key of ['unforced', pair.low, pair.high]) {
      const rows = items.map((it) => it.runs[key]);
      classMeans[key] = {
        words: round(mean(rows.map((r) => r.words)), 2),
        mean_word_len: round(mean(rows.filter((r) => r.mean_word_len !== null).map((r) => r.mean_word_len)), 3),
        tokens: round(mean(rows.map((r) => r.tokens)), 1),
        hit_token_limit: rows.filter((r) => r.stop === 'limit').length,
      };
    }
    summary[pair.key] = {
      forced_direction: pair.direction,
      metric: pair.metric,
      prompts: n,
      moved, reversed, ties, undefined_pairs: undefinedPairs,
      share_moved: round(moved / n, 4),
      share_moved_wilson95: [round(lo, 4), round(hi, 4)],
      sign_test_p_one_sided: round(signTest(moved, moved + reversed), 6),
      by_language: byLang,
      unforced_between_inclusive: between,
      unforced_between_strict: betweenStrict,
      class_means: classMeans,
    };
  }

  const totalMs = performance.now() - start;
  const payload = {
    model: path.relative(REPO_ROOT, dir) || dir,
    weights: opts.weights,
    sha256: manifest.sha256 ?? null,
    parameters: engine.info.params,
    threads,
    tokenizer: path.relative(REPO_ROOT, files.tokenizer),
    wasm: path.relative(REPO_ROOT, files.wasm),
    benchmark_prompts_checked: path.relative(REPO_ROOT, files.prompts),
    max_tokens: opts.maxTokens,
    temperature: 0,
    classes,
    forced_classes: chosen,
    total_tokens: totalTokens,
    total_ms: round(totalMs, 0),
    summary,
    items,
  };
  fs.mkdirSync(path.dirname(path.resolve(opts.out)), { recursive: true });
  fs.writeFileSync(path.resolve(opts.out), JSON.stringify(payload, null, 2) + '\n', 'utf8');

  const pct = (x) => (100 * x).toFixed(0) + '%';
  console.log(`\nForced decisions, ${payload.model} (${opts.weights}), ${n} prompts, ${(totalMs / 1000).toFixed(0)}s, ${threads} thread(s)`);
  console.log('pair    moved   share  95% CI       rev  ties  sign p   EN      TR     between  cap hits (low/high)  mean low -> high (metric)');
  for (const pair of PAIRS) {
    const s = summary[pair.key], m = s.class_means, l = s.by_language;
    const lang = (k) => (l[k] ? `${l[k].moved}/${l[k].prompts}` : '-');
    console.log(
      [
        pair.key.padEnd(7),
        `${s.moved}/${n}`.padEnd(7),
        pct(s.share_moved).padEnd(6),
        `${pct(s.share_moved_wilson95[0])}-${pct(s.share_moved_wilson95[1])}`.padEnd(12),
        String(s.reversed).padEnd(4),
        String(s.ties).padEnd(5),
        String(s.sign_test_p_one_sided).padEnd(8),
        lang('en').padEnd(7),
        lang('tr').padEnd(6),
        `${s.unforced_between_inclusive}/${n}`.padEnd(8),
        `${m[pair.low].hit_token_limit}/${m[pair.high].hit_token_limit}`.padEnd(20),
        `${m[pair.low][pair.metric]} -> ${m[pair.high][pair.metric]} (${pair.metric})`,
      ].join(' '),
    );
  }
}

main().catch((err) => {
  process.stderr.write(`forced_decisions error: ${err?.stack || err}\n`);
  process.exit(1);
});
