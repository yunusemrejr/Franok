'use strict';
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const net = require('node:net');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');
const { StringDecoder } = require('node:string_decoder');

const MODEL = 'Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf';
const root = path.resolve(__dirname, '..');
const threads = Math.max(2, Math.min(8, Math.floor(os.cpus().length / 2) || 4));
const clamp = (n, fallback, min, max) => Number.isFinite(Number(n)) && n != null ? Math.max(min, Math.min(max, Number(n))) : fallback;
function stripControlTags(s) {
  let out = String(s || '');
  const re = /<\|(?:bos|end|user|assistant|system|en|tr|abstain|pad|reserved_\d+)\|>/g;
  for (let prev = null; out !== prev; ) {
    prev = out;
    out = out.replace(re, '');
  }
  return out;
}
function buildPrompt(turns, maxBytes = 48000) {
  const valid = (Array.isArray(turns) ? turns : []).filter(t => t && ['user', 'assistant'].includes(t.role) && typeof t.text === 'string' && t.text.trim()).slice(-16);
  const sanitize = s => stripControlTags(s.trim().slice(0, 8000));
  const parts = valid.map(t => `<|${t.role}|>${sanitize(t.text)}<|end|>`);
  const join = list => '<|bos|>' + list.join('') + '<|assistant|>';
  while (parts.length > 1 && Buffer.byteLength(join(parts), 'utf8') > maxBytes) parts.shift();
  let out = join(parts);
  if (Buffer.byteLength(out, 'utf8') > maxBytes && parts.length === 1) {
    const role = valid.at(-1).role;
    const prefix = `<|bos|><|${role}|>`, suffix = '<|end|><|assistant|>';
    const budget = Math.max(64, maxBytes - Buffer.byteLength(prefix + suffix, 'utf8'));
    const textBuf = Buffer.from(sanitize(valid.at(-1).text), 'utf8');
    // Slice UTF-8 safely without splitting multi-byte sequences.
    let end = Math.min(textBuf.length, budget);
    while (end > 0 && (textBuf[end] & 0xc0) === 0x80) end--;
    out = prefix + textBuf.subarray(0, end).toString('utf8') + suffix;
  }
  return out;
}
function cleanLlamaOutput(raw) {
  let text = String(raw || '');
  const idx = text.lastIndexOf('<|assistant|>');
  if (idx >= 0) text = text.slice(idx + '<|assistant|>'.length);
  for (const marker of ['\n[ Prompt:', '\nExiting...']) { const i = text.indexOf(marker); if (i >= 0) text = text.slice(0, i); }
  return text.trim().replace(/<\|end\|>\s*$/, '').trimEnd();
}
function envFor(binary) { return { ...process.env, LD_LIBRARY_PATH: [path.dirname(binary), process.env.LD_LIBRARY_PATH].filter(Boolean).join(':') }; }
function abortError() { return Object.assign(new Error('Request aborted'), { name: 'AbortError' }); }
function settings(opts = {}) { return { n_predict: Math.floor(clamp(opts.maxTokens, 128, 8, 1024)), temperature: clamp(opts.temperature, 0.4, 0, 1.5), top_p: clamp(opts.topP, 0.9, 0.1, 1), repeat_penalty: 1.1, repeat_last_n: 128, dry_multiplier: 0.8, dry_base: 1.75, dry_allowed_length: 3, logit_bias: [[10, false]], stop: ['<|end|>', '<|user|>', '<|bos|>'], cache_prompt: true }; }
function metrics(data, started, first, backend) {
  const timings = data.timings || {};
  return { text: cleanLlamaOutput(data.content || ''), tokensPerSecond: timings.predicted_per_second ?? null, ttftMs: first == null ? null : first - started, elapsedMs: Date.now() - started, tokensCached: timings.cache_n ?? data.tokens_cached ?? null, tokensEvaluated: data.tokens_evaluated ?? timings.prompt_n ?? null, tokensPredicted: data.tokens_predicted ?? timings.predicted_n ?? null, backend };
}
class Franok1Runtime {
  constructor(weightsDir = () => null) { this.weightsDir = weightsDir; this.discovery = null; this.child = null; this.cliChildren = new Set(); this.starting = null; this.port = null; this.apiKey = null; this.warmed = false; this.threads = threads; this.generation = 0; }
  discover(refresh = false) {
    if (this.discovery?.available && !refresh) return this.discovery;
    const dir = this.weightsDir();
    const findMode = (list, mode) => list.filter(Boolean).find(p => { try { fs.accessSync(p, mode); return true; } catch { return false; } }) || null;
    const bin = path.join(os.homedir(), '.local', 'lib', 'franok1');
    const gguf = findMode([path.join(root, 'work', 'franok1', 'out', MODEL), dir && path.join(dir, MODEL)], fs.constants.R_OK);
    const server = findMode([process.env.FRANOK1_LLAMA_SERVER, path.join(bin, 'llama-server'), '/usr/local/bin/llama-server', '/usr/bin/llama-server'], fs.constants.X_OK);
    const cli = findMode([process.env.FRANOK1_LLAMA_CLI, path.join(bin, 'llama-cli'), '/usr/local/bin/llama-cli', '/usr/bin/llama-cli'], fs.constants.X_OK);
    const backend = gguf && server ? 'llama-server' : gguf && cli ? 'llama-cli' : 'none';
    return this.discovery = { gguf, server, cli, available: backend !== 'none', backend };
  }
  status() { const { available, backend } = this.discover(); return { available, backend, running: !!this.child, warmed: this.warmed, threads: this.threads }; }
  async ensureStarted() {
    if (this.child && this.warmed) return;
    if (this.starting) return this.starting;
    const generation = this.generation;
    const p = this.startServer(generation).finally(() => { if (this.starting === p) this.starting = null; });
    this.starting = p;
    return p;
  }
  async startServer(generation) {
    const { server, gguf, backend } = this.discover();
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
  async readyBackend() {
    const found = this.discover();
    if (!found.available) throw Error('Local Franok-1 model or runtime unavailable');
    if (found.backend === 'llama-server') {
      const generation = this.generation;
      try { await this.ensureStarted(); return 'llama-server'; }
      catch (err) {
        if (generation !== this.generation || !found.cli) throw err;
        return 'llama-cli';
      }
    }
    return found.backend;
  }
  async warmup() { const started = Date.now(); const backend = await this.readyBackend(); return { ok: true, backend, warmed: backend === 'llama-server' ? this.warmed : false, startupMs: Date.now() - started }; }
  async request(turns, opts, signal, stream) {
    if (signal?.aborted) throw abortError();
    await this.ensureStarted();
    if (signal?.aborted) throw abortError();
    const response = await fetch(`http://127.0.0.1:${this.port}/completion`, { method: 'POST', headers: { Authorization: `Bearer ${this.apiKey}`, 'content-type': 'application/json' }, body: JSON.stringify({ ...settings(opts), prompt: buildPrompt(turns), stream }), signal });
    if (!response.ok) throw Error(`Local Franok-1 server returned HTTP ${response.status}`);
    return response;
  }
  async cliComplete(turns, opts, signal, onToken) {
    if (signal?.aborted) throw abortError();
    const { cli, gguf } = this.discover(); if (!cli || !gguf) throw Error('Local Franok-1 model or runtime unavailable');
    const s = settings(opts), started = Date.now();
    // Keep argv prompt safely under Linux MAX_ARG_STRLEN (128 KiB) in UTF-8 bytes without splitting tags.
    const prompt = buildPrompt(turns, 60000);
    return new Promise((resolve, reject) => {
      let settled = false;
      const done = (fn, val) => { if (settled) return; settled = true; clearTimeout(wallTimer); this.cliChildren.delete(child); signal?.removeEventListener('abort', abort); fn(val); };
      const child = spawn(cli, ['-ngl', '0', '-t', String(this.threads), '-m', gguf, '-c', '16384', '-ctk', 'q8_0', '-ctv', 'q8_0', '-n', String(s.n_predict), '-p', prompt, '--temp', String(s.temperature), '--top-p', String(s.top_p), '--repeat-penalty', '1.1', '--no-display-prompt', '--simple-io', '--special', '--color', 'off', '-st'], { env: envFor(cli), stdio: ['ignore', 'pipe', 'pipe'] });
      this.cliChildren.add(child);
      let out = '', err = '', first = null, aborted = false, pending = '', emitted = false, footerSeen = false;
      const decoder = new StringDecoder('utf8');
      const FOOTERS = ['\n[ Prompt:', '\nExiting...'];
      const emit = (chunk, final = false) => {
        if (footerSeen) return;
        pending += chunk;
        for (const marker of FOOTERS) {
          const idx = pending.indexOf(marker);
          if (idx >= 0) { pending = pending.slice(0, idx); footerSeen = true; break; }
        }
        let size = (final || footerSeen) ? pending.length : Math.max(0, pending.length - 16);
        if (!final && !footerSeen && size > 0) {
          const markerStart = pending.lastIndexOf('<|', size - 1);
          if (markerStart >= 0) {
            const markerEnd = pending.indexOf('|>', markerStart + 2);
            if (markerEnd === -1 || markerEnd + 2 > size) size = markerStart;
          }
          const nl = pending.lastIndexOf('\n', size - 1);
          if (nl >= 0 && pending.length - nl < 16) size = Math.min(size, nl);
        }
        let text = pending.slice(0, size); pending = pending.slice(size);
        text = stripControlTags(text);
        if (!emitted) text = text.trimStart();
        if (text) { emitted = true; onToken?.(text); }
      };
      const abort = () => { aborted = true; this.terminate(child); };
      const wallTimer = setTimeout(() => { this.terminate(child); done(reject, Error('Local Franok-1 CLI timed out')); }, 120000);
      wallTimer.unref();
      signal?.addEventListener('abort', abort, { once: true }); if (signal?.aborted) abort();
      child.stdout.on('data', b => { if (first === null) first = Date.now(); const chunk = decoder.write(b); out += chunk; emit(chunk); if (out.length > 4 * 1024 * 1024) abort(); });
      child.stderr.on('data', b => { err = (err + b.toString()).slice(-4096); });
      child.on('error', e => { done(reject, Error(e?.code ? `Local Franok-1 CLI spawn failed (${e.code})` : 'Local Franok-1 CLI spawn failed')); });
      child.on('close', code => {
        if (aborted) return done(reject, abortError());
        if (code !== 0) return done(reject, Error('Local Franok-1 CLI failed'));
        const tail = decoder.end(); out += tail; emit(tail, true);
        const m = /Generation:\s*([0-9.]+)\s*t\/s/.exec(out + '\n' + err);
        done(resolve, { text: cleanLlamaOutput(out), tokensPerSecond: m ? Number(m[1]) : null, ttftMs: first === null ? null : first - started, elapsedMs: Date.now() - started, tokensCached: null, backend: 'llama-cli' });
      });
    });
  }
  async complete(turns, opts = {}, signal) { const started = Date.now(); const backend = await this.readyBackend(); if (backend === 'llama-cli') return this.cliComplete(turns, opts, signal); const response = await this.request(turns, opts, signal, false); return metrics(await response.json(), started, null, backend); }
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
          const backend = await runtime.readyBackend();
          if (controller.signal.aborted) throw abortError();
          send('meta', { backend, threads: runtime.threads });
          if (backend === 'llama-cli') { const result = await runtime.cliComplete(turns, opts, controller.signal, text => send('token', { text })); send('done', { ...result, tokensEvaluated: null, tokensPredicted: null, stopped: false }); }
          else {
            const response = await runtime.request(turns, opts, controller.signal, true);
            const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = '', final = {};
            const processFrame = (frame) => {
              const data = frame.split('\n').filter(l => l.startsWith('data:')).map(l => l.slice(5).trimStart()).join('\n');
              if (!data || data === '[DONE]') return;
              const item = JSON.parse(data);
              if (item.error) throw Error('Local Franok-1 server generation failed');
              if (item.content) { const delta = item.content.replace(/<\|end\|>$/, ''); if (delta) { if (first === null) first = Date.now(); accumulated += delta; send('token', { text: delta }); } }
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
            if (!controller.signal.aborted) send('done', { ...metrics({ ...final, content: accumulated }, started, first, backend), stopped: false });
          }
        } catch (err) {
          const wasAborted = controller.signal.aborted;
          if (!wasAborted) controller.abort();
          if (!closed && !wasAborted) send('error', { message: err.name === 'AbortError' ? 'Request aborted' : 'Local Franok-1 generation failed' });
        }
        finally { externalSignal?.removeEventListener('abort', abort); if (!closed) { closed = true; output.close(); } }
      },
      cancel() { closed = true; controller.abort(); externalSignal?.removeEventListener('abort', abort); },
    });
    return new Response(body, { headers: { 'content-type': 'text/event-stream; charset=utf-8', 'cache-control': 'no-cache' } });
  }
}
module.exports = { Franok1Runtime, buildPrompt, cleanLlamaOutput };
