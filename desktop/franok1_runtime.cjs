'use strict';
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const net = require('node:net');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');
const { StringDecoder } = require('node:string_decoder');
const { pathToFileURL } = require('node:url');

const MODEL = 'Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf';
const CONTEXT_TOKENS = 16384;
const root = path.resolve(__dirname, '..');
// The public filename stays constant across releases. Check the actual bytes
// once per file version, even for the older unversioned installation path.
const checked = new Map();
async function matchesRelease(file, asset) {
  try {
    const stat = await fs.promises.stat(file, { bigint: true });
    if (!stat.isFile() || stat.size !== BigInt(asset.bytes)) return false;
    const version = [stat.dev, stat.ino, stat.ctimeNs, stat.mtimeNs, stat.size].join('/');
    let cached = checked.get(file);
    if (cached?.version !== version) {
      const digest = (async () => {
        const hash = crypto.createHash('sha256');
        for await (const bytes of fs.createReadStream(file, { highWaterMark: 1024 * 1024 })) hash.update(bytes);
        return hash.digest('hex');
      })();
      cached = { version, digest };
      checked.set(file, cached);
      digest.catch(() => { if (checked.get(file) === cached) checked.delete(file); });
    }
    return await cached.digest === asset.sha256;
  } catch {
    return false;
  }
}
const threads = Math.max(2, Math.min(8, Math.floor(os.cpus().length / 2) || 4));
const clamp = (n, fallback, min, max) => Number.isFinite(Number(n)) && n != null ? Math.max(min, Math.min(max, Number(n))) : fallback;
function stripControlTags(s) {
  let out = String(s || '');
  const re = /(?:<\|(?:bos|end|user|assistant|system|en|tr|abstain|pad|reserved_\d+)\|>|<\/?think>)/g;
  for (let prev = null; out !== prev; ) {
    prev = out;
    out = out.replace(re, '');
  }
  return out;
}
const tokenizerPath = path.join(root, 'web', 'franok1', 'tokenizer.json');
let tokenizerPromise;
function getTokenizer() {
  return tokenizerPromise ??= import(pathToFileURL(path.join(root, 'web', 'franok1-tokenizer.mjs')))
    .then(({ Franok1Tokenizer }) => new Franok1Tokenizer(JSON.parse(fs.readFileSync(tokenizerPath, 'utf8'))));
}
async function buildPrompt(turns, opts = {}, maxBytes = Infinity) {
  let last = turns.length - 1;
  while (last >= 0 && (turns[last]?.role !== 'user' || typeof turns[last].text !== 'string' || !turns[last].text.trim())) last--;
  if (last < 0) throw Error('A user message is required');
  const tokenizer = await getTokenizer();
  const history = turns.slice(0, last + 1);
  let budget = CONTEXT_TOKENS - settings(opts).n_predict;
  const system = typeof opts.system === 'string' ? opts.system.slice(0, 1800) : '';
  const prompt = tokenizer.packPrompt(history, { maxInputTokens: budget, system });
  if (!Number.isFinite(maxBytes)) return prompt;
  // Linux bounds the size of each argument. Render only the CLI fallback as text.
  for (let attempt = 0, packed = prompt; attempt < 4; attempt++) {
    const text = tokenizer.decode(packed.ids, { skipSpecial: false }).replace(/\0/g, '\ufffd');
    const bytes = Buffer.byteLength(text);
    if (bytes <= maxBytes) return { ...packed, text };
    budget = Math.min(budget - 1, Math.floor(packed.ids.length * maxBytes / bytes * 0.92));
    packed = tokenizer.packPrompt(history, { maxInputTokens: budget, system });
  }
  throw Object.assign(Error('Shorten the current message to run it with llama-cli.'), { code: 'context-length' });
}
function cleanLlamaOutput(raw) {
  return stripControlTags(raw).trim();
}
function envFor(binary) { return { ...process.env, LD_LIBRARY_PATH: [path.dirname(binary), process.env.LD_LIBRARY_PATH].filter(Boolean).join(':') }; }
function abortError() { return Object.assign(new Error('Request aborted'), { name: 'AbortError' }); }
function settings(opts = {}) { return { n_predict: Math.floor(clamp(opts.maxTokens, 128, 8, 1024)), temperature: clamp(opts.temperature, 0.4, 0, 1.5), top_p: clamp(opts.topP, 0.9, 0.1, 1), repeat_penalty: 1.1, repeat_last_n: 128, dry_multiplier: 0.8, dry_base: 1.75, dry_allowed_length: 3, logit_bias: [[10, false]], stop: ['<|end|>', '<|user|>', '<|bos|>', '<|assistant|>', '<|system|>'], cache_prompt: true }; }
function waitFor(promise, signal) {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(abortError());
  return new Promise((resolve, reject) => {
    const abort = () => reject(abortError());
    signal.addEventListener('abort', abort, { once: true });
    promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
  });
}
function streamText(emit) {
  let pending = '', started = false;
  return (chunk = '', final = false) => {
    pending += chunk;
    const partial = final ? '' : pending.match(/(?:<\|[a-z_\d]{0,24}\|?|<\/?(?:t(?:h(?:i(?:n(?:k)?)?)?)?)?)$/i)?.[0] || '';
    const ready = partial ? pending.slice(0, -partial.length) : pending;
    pending = partial;
    const clean = stripControlTags(ready);
    const text = started ? clean : clean.trimStart();
    if (text) { started = true; emit(text); }
  };
}
function metrics(data, started, first, backend) {
  const timings = data.timings || {};
  return { text: cleanLlamaOutput(data.content || ''), tokensPerSecond: timings.predicted_per_second ?? null, ttftMs: first == null ? null : first - started, elapsedMs: Date.now() - started, tokensCached: timings.cache_n ?? data.tokens_cached ?? null, tokensEvaluated: data.tokens_evaluated ?? timings.prompt_n ?? null, tokensPredicted: data.tokens_predicted ?? timings.predicted_n ?? null, backend };
}
class Franok1Runtime {
  constructor(weightsDir = () => null, releaseAsset = null) {
    this.weightsDir = weightsDir;
    this.releaseAsset = releaseAsset;
    this.discovery = null;
    this.child = null;
    this.cliChildren = new Set();
    this.starting = null;
    this.port = null;
    this.apiKey = null;
    this.warmed = false;
    this.threads = threads;
    this.generation = 0;
  }
  async discover() {
    const dir = this.weightsDir();
    const findMode = (list, mode) => list.filter(Boolean).find(p => { try { fs.accessSync(p, mode); return fs.statSync(p).isFile(); } catch { return false; } }) || null;
    const bin = path.join(os.homedir(), '.local', 'lib', 'franok1');
    const binaries = (name, explicit) => [explicit, path.join(bin, name),
      ...(process.env.PATH || '').split(path.delimiter).filter(p => path.isAbsolute(p)).map(p => path.join(p, name))];
    const asset = this.releaseAsset?.();
    const checkout = path.join(root, 'work', 'franok1', 'out', MODEL);
    const legacy = dir && path.join(dir, MODEL);
    // FRANOK1_GGUF is an explicit override for custom checkpoints.
    let gguf = findMode([process.env.FRANOK1_GGUF], fs.constants.R_OK);
    let previous = false;
    if (!gguf && !this.releaseAsset) gguf = findMode([legacy, checkout], fs.constants.R_OK);
    if (!gguf && asset) {
      for (const pin of [asset, asset.previous]) {
        if (!pin || !/^[a-f0-9]{64}$/.test(pin.sha256)) continue;
        for (const file of [dir && path.join(dir, pin.sha256, MODEL), legacy, checkout]) {
          if (file && await matchesRelease(file, pin)) {
            gguf = file;
            previous = pin !== asset;
            break;
          }
        }
        if (gguf) break;
      }
    }
    if (this.discovery && this.discovery.gguf !== gguf && this.child) this.shutdown();
    const server = findMode(binaries('llama-server', process.env.FRANOK1_LLAMA_SERVER), fs.constants.X_OK);
    const cli = findMode(binaries('llama-cli', process.env.FRANOK1_LLAMA_CLI), fs.constants.X_OK);
    const backend = gguf && server ? 'llama-server' : gguf && cli ? 'llama-cli' : 'none';
    return this.discovery = { gguf, previous, server, cli, available: backend !== 'none', backend };
  }
  async status() { const { available, previous, backend, server, cli } = await this.discover(); return { available, previous, backend, engineAvailable: !!(server || cli), running: !!this.child, warmed: this.warmed, threads: this.threads }; }
  async ensureStarted() {
    if (this.child && this.warmed) return;
    if (this.starting) return this.starting;
    const generation = this.generation;
    const p = this.startServer(generation).finally(() => { if (this.starting === p) this.starting = null; });
    this.starting = p;
    return p;
  }
  async startServer(generation) {
    const { server, gguf, backend } = await this.discover();
    if (backend !== 'llama-server') throw Error('Local Franok-1 server or model unavailable');
    const port = await new Promise((resolve, reject) => { const socket = net.createServer(); socket.once('error', reject); socket.listen(0, '127.0.0.1', () => { const p = socket.address().port; socket.close(err => err ? reject(err) : resolve(p)); }); });
    if (generation !== this.generation) throw abortError();
    const apiKey = crypto.randomBytes(24).toString('hex');
    const child = spawn(server, ['--host', '127.0.0.1', '--port', String(port), '--no-webui', '-ngl', '0', '-t', String(this.threads), '-m', gguf, '-c', '16384', '-ctk', 'q8_0', '-ctv', 'q8_0', '--parallel', '1'], { env: { ...envFor(server), LLAMA_API_KEY: apiKey }, stdio: 'ignore' });
    this.child = child; this.port = port; this.apiKey = apiKey;
    let failed = false;
    child.on('error', () => { failed = true; });
    child.on('exit', () => { failed = true; if (this.child === child) { this.child = null; this.port = null; this.apiKey = null; this.warmed = false; } });
    const deadline = Date.now() + 45000;
    try {
      while (Date.now() < deadline) {
        if (failed || this.child !== child || generation !== this.generation) throw Error('Local Franok-1 server exited during startup');
        try {
          const r = await fetch(`http://127.0.0.1:${port}/health`, { headers: { Authorization: `Bearer ${apiKey}` }, signal: AbortSignal.timeout(1000) });
          if (r.ok) {
            if (failed || this.child !== child || generation !== this.generation) throw abortError();
            this.warmed = true;
            return;
          }
        } catch (e) { if (e?.name === 'AbortError' && generation !== this.generation) throw e; }
        await new Promise(resolve => setTimeout(resolve, 150));
      }
      throw Error('Local Franok-1 server startup timed out');
    } catch (err) { if (this.child === child) { this.child = null; this.port = null; this.apiKey = null; this.warmed = false; } this.terminate(child); throw err; }
  }
  terminate(child) { if (!child || child.exitCode !== null || child.signalCode !== null) return; child.kill('SIGTERM'); const timer = setTimeout(() => { if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL'); }, 1500); timer.unref(); child.once('exit', () => clearTimeout(timer)); }
  shutdown() { this.generation++; this.starting = null; this.terminate(this.child); this.child = null; this.port = null; this.apiKey = null; this.warmed = false; for (const child of this.cliChildren) this.terminate(child); }
  async readyBackend(signal) {
    if (signal?.aborted) throw abortError();
    const found = await this.discover();
    if (!found.available) throw Error('Local Franok-1 model or runtime unavailable');
    if (found.backend === 'llama-server') {
      const generation = this.generation;
      try { await waitFor(this.ensureStarted(), signal); return 'llama-server'; }
      catch (err) {
        if (signal?.aborted || generation !== this.generation || !found.cli) throw err;
        return 'llama-cli';
      }
    }
    return found.backend;
  }
  async warmup() { const started = Date.now(); const backend = await this.readyBackend(); return { ok: true, backend, warmed: backend === 'llama-server' ? this.warmed : false, startupMs: Date.now() - started }; }
  async request(turns, opts, signal, stream) {
    if (signal?.aborted) throw abortError();
    const prompt = await buildPrompt(turns, opts);
    await waitFor(this.ensureStarted(), signal);
    if (signal?.aborted) throw abortError();
    const response = await fetch(`http://127.0.0.1:${this.port}/completion`, { method: 'POST', headers: { Authorization: `Bearer ${this.apiKey}`, 'content-type': 'application/json' }, body: JSON.stringify({ ...settings(opts), prompt: prompt.ids, stream }), signal: AbortSignal.any([AbortSignal.timeout(180000), ...(signal ? [signal] : [])]) });
    if (!response.ok) throw Error(`Local Franok-1 server returned HTTP ${response.status}`);
    return { response, droppedTurns: prompt.droppedTurns };
  }
  async cliComplete(turns, opts, signal, onToken) {
    if (signal?.aborted) throw abortError();
    const { cli, gguf } = await this.discover(); if (!cli || !gguf) throw Error('Local Franok-1 model or runtime unavailable');
    const s = settings(opts), started = Date.now();
    // Keep argv prompt safely under Linux MAX_ARG_STRLEN (128 KiB) in UTF-8 bytes without splitting tags.
    const prompt = await buildPrompt(turns, opts, 60000);
    if (signal?.aborted) throw abortError();
    return new Promise((resolve, reject) => {
      let settled = false;
      const done = (fn, val) => { if (settled) return; settled = true; clearTimeout(wallTimer); this.cliChildren.delete(child); signal?.removeEventListener('abort', abort); fn(val); };
      const child = spawn(cli, ['-ngl', '0', '-t', String(this.threads), '-m', gguf, '-c', String(CONTEXT_TOKENS), '-ctk', 'q8_0', '-ctv', 'q8_0', '-n', String(s.n_predict), '-p', prompt.text, '--chat-template', "{{ messages[-1]['content'] }}", '--temp', String(s.temperature), '--top-p', String(s.top_p), '--repeat-penalty', String(s.repeat_penalty), '--dry-multiplier', String(s.dry_multiplier), '--logit-bias', '10-inf', '--no-display-prompt', '--simple-io', '--color', 'off', '-st'], { env: envFor(cli), stdio: ['ignore', 'pipe', 'pipe'] });
      this.cliChildren.add(child);
      let out = '', err = '', answer = '', first = null, aborted = false, pending = '', footerSeen = false, checkingBanner = true;
      const decoder = new StringDecoder('utf8');
      const FOOTERS = ['\n[ Prompt:', '\nExiting...'];
      const promptBytes = Buffer.from(prompt.text);
      // The current llama-cli prints this preview even with --no-display-prompt.
      const preview = '\n> ' + (promptBytes.length > 500
        ? promptBytes.subarray(0, 500).toString('utf8') + ' ... (truncated)'
        : prompt.text) + '\n';
      const write = streamText(text => { if (first === null) first = Date.now(); answer += text; onToken?.(text); });
      const emit = (chunk, final = false) => {
        if (footerSeen) return;
        pending += chunk;
        if (checkingBanner) {
          if (pending.includes('Loading model')) {
            const idx = pending.indexOf(preview);
            if (idx < 0) {
              if (final || pending.length > 65536) { pending = ''; footerSeen = true; }
              return;
            }
            pending = pending.slice(idx + preview.length);
          } else if (!final && pending.length < 32) return;
          checkingBanner = false;
        }
        for (const marker of FOOTERS) {
          const idx = pending.indexOf(marker);
          if (idx >= 0) { pending = pending.slice(0, idx); footerSeen = true; break; }
        }
        const size = (final || footerSeen) ? pending.length : Math.max(0, pending.length - 16);
        write(pending.slice(0, size), final || footerSeen);
        pending = pending.slice(size);
      };
      const abort = () => { aborted = true; this.terminate(child); };
      const wallTimer = setTimeout(() => { this.terminate(child); done(reject, Error('Local Franok-1 CLI timed out')); }, 120000);
      wallTimer.unref();
      signal?.addEventListener('abort', abort, { once: true }); if (signal?.aborted) abort();
      child.stdout.on('data', b => { const chunk = decoder.write(b); out += chunk; emit(chunk); if (out.length > 4 * 1024 * 1024) abort(); });
      child.stderr.on('data', b => { err = (err + b.toString()).slice(-4096); });
      child.on('error', e => { done(reject, Error(e?.code ? `Local Franok-1 CLI spawn failed (${e.code})` : 'Local Franok-1 CLI spawn failed')); });
      child.on('close', code => {
        if (aborted) return done(reject, abortError());
        if (code !== 0) return done(reject, Error('Local Franok-1 CLI failed'));
        const tail = decoder.end(); out += tail; emit(tail, true);
        if (!answer.trim()) return done(reject, Error('Local Franok-1 CLI returned an empty answer'));
        const m = /Generation:\s*([0-9.]+)\s*t\/s/.exec(out + '\n' + err);
        done(resolve, { text: answer.trim(), tokensPerSecond: m ? Number(m[1]) : null, ttftMs: first === null ? null : first - started, elapsedMs: Date.now() - started, tokensCached: null, droppedTurns: prompt.droppedTurns, backend: 'llama-cli' });
      });
    });
  }
  async complete(turns, opts = {}, signal) {
    const started = Date.now(), backend = await this.readyBackend(signal);
    if (backend === 'llama-cli') return this.cliComplete(turns, opts, signal);
    const { response, droppedTurns } = await this.request(turns, opts, signal, false);
    return { ...metrics(await response.json(), started, null, backend), droppedTurns };
  }
  streamCompletion(turns, opts = {}, externalSignal) {
    const runtime = this, controller = new AbortController(), encoder = new TextEncoder();
    const abort = () => controller.abort();
    externalSignal?.addEventListener('abort', abort, { once: true }); if (externalSignal?.aborted) abort();
    let closed = false;
    const body = new ReadableStream({
      async start(output) {
        const send = (event, data) => { if (!closed) output.enqueue(encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)); };
        const started = Date.now(); let first = null, accumulated = '';
        try {
          const backend = await runtime.readyBackend(controller.signal);
          if (controller.signal.aborted) throw abortError();
          send('meta', { backend, threads: runtime.threads });
          if (backend === 'llama-cli') { const result = await runtime.cliComplete(turns, opts, controller.signal, text => send('token', { text })); send('done', { ...result, tokensEvaluated: null, tokensPredicted: null, stopped: false }); }
          else {
            const { response, droppedTurns } = await runtime.request(turns, opts, controller.signal, true);
            const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = '', final = null;
            const write = streamText(delta => { if (first === null) first = Date.now(); accumulated += delta; send('token', { text: delta }); });
            const processFrame = (frame) => {
              const data = frame.split('\n').filter(l => l.startsWith('data:')).map(l => l.slice(5).trimStart()).join('\n');
              if (!data || data === '[DONE]') return;
              const item = JSON.parse(data);
              if (item.error) throw Error('Local Franok-1 server generation failed');
              if (typeof item.content === 'string') write(item.content);
              if (item.stop) final = item;
            };
            while (true) {
              const { value, done } = await reader.read();
              if (done) {
                buffer = (buffer + decoder.decode()).replace(/\r\n?/g, '\n');
                for (const frame of buffer.split('\n\n')) if (frame.trim()) processFrame(frame);
                break;
              }
              buffer += decoder.decode(value, { stream: true });
              const trailingCr = buffer.endsWith('\r');
              const head = (trailingCr ? buffer.slice(0, -1) : buffer).replace(/\r\n?/g, '\n');
              buffer = trailingCr ? head + '\r' : head;
              let i; while ((i = buffer.indexOf('\n\n')) >= 0) {
                const frame = buffer.slice(0, i); buffer = buffer.slice(i + 2);
                processFrame(frame);
              }
            }
            if (!controller.signal.aborted) {
              if (!final) throw Error('The local Franok-1 stream ended early');
              write('', true);
              send('done', { ...metrics({ ...final, content: accumulated }, started, first, backend), droppedTurns, stopped: false });
            }
          }
        } catch (err) {
          const wasAborted = controller.signal.aborted;
          if (!wasAborted) controller.abort();
          if (!closed && !wasAborted) send('error', { message: err.code === 'context-length' ? err.message : 'Local Franok-1 generation failed' });
        }
        finally { externalSignal?.removeEventListener('abort', abort); if (!closed) { closed = true; output.close(); } }
      },
      cancel() { closed = true; controller.abort(); externalSignal?.removeEventListener('abort', abort); },
    });
    return new Response(body, { headers: { 'content-type': 'text/event-stream; charset=utf-8', 'cache-control': 'no-cache' } });
  }
}
module.exports = { Franok1Runtime, buildPrompt, cleanLlamaOutput };
