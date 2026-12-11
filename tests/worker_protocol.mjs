// Drives web/worker.mjs in Node through the message protocol on a small random model.
// Usage (repo root): node tests/worker_protocol.mjs
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'worker-protocol-'));
process.once('exit', () => fs.rmSync(work, { recursive: true, force: true }));
execFileSync(process.execPath, [path.join(root, 'tests/echo_parity.mjs'), '--fixture', work], { cwd: root, stdio: ['ignore', 'ignore', 'inherit'] });
const files = {
  './release.json': JSON.stringify({ default: 'q4', native: true, formats: { q4: { manifest: './model-q4.json', url: './model.q4', bytes: 0 } } }),
  './model-q4.json': fs.readFileSync(path.join(work, 'q48/model-q4.json')),
  './model.q4': fs.readFileSync(path.join(work, 'q48/model.q4')),
  './tokenizer.json': fs.readFileSync(path.join(root, 'web/tokenizer.json')),
  './franok-relaxed.wasm': fs.readFileSync(path.join(root, 'web/franok-relaxed.wasm')),
};
const events = [];
const fetchLog = [];
let wake, lastTransfer = [];
globalThis.location = { href: 'http://localhost/' };
globalThis.postMessage = (message, transfer = []) => (events.push(message), (lastTransfer = transfer), wake?.());
globalThis.onmessage = null;
globalThis.fetch = async (url) => {
  const key = './' + new URL(url, location.href).pathname.slice(1);
  fetchLog.push(key);
  const body = files[key];
  if (!body) return { ok: false, status: 404 };
  const bytes = new Uint8Array(typeof body === 'string' ? Buffer.from(body) : body);
  return {
    ok: true,
    json: async () => JSON.parse(Buffer.from(bytes).toString()),
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    body: { getReader: () => ((sent = false) => ({ read: async () => (sent ? { done: true } : ((sent = true), { done: false, value: bytes })) }))() },
  };
};
await import('../web/worker.mjs');

const send = async (message, until, during) => {
  events.length = 0;
  const finished = new Promise((resolve) => {
    wake = () => {
      during?.(events.at(-1));
      const hit = events.find((e) => e.type === until || e.type === 'error');
      if (hit) resolve(hit);
    };
  });
  const handled = globalThis.onmessage({ data: message });
  const hit = await finished;
  await handled;
  assert.notEqual(hit.type, 'error', hit.message);
  return { hit, seen: [...events] };
};

const { hit: ready } = await send({ type: 'load', format: 'q4' }, 'ready');
assert.equal(ready.relaxed, true);
assert(ready.params > 0 && ready.bytes > 0);

const prompt = [1, 5, ...Array.from({ length: 40 }, (_, i) => 16 + ((i * 7) % 90)), 4];
const ask = (session, ids, extra = {}) => send({ type: 'generate', session, ids, maxTokens: 12, temperature: 0, topP: 0.9, ...extra }, 'done');
const first = await ask('a', prompt);
const tokens = first.seen.filter((e) => e.type === 'token');
assert.equal(first.hit.reused, 0);
assert.equal(first.hit.prefilled, prompt.length);
assert.equal(first.hit.generated, tokens.length);
assert.equal(first.hit.position, prompt.length + tokens.length + (first.hit.reason === 'end' ? 1 : 0));
assert(first.seen.some((e) => e.type === 'prefill' && e.done === e.total));

const reply = tokens.map((t) => t.id).concat(first.hit.reason === 'end' ? [2] : []);
const next = [...prompt, ...reply, 3, 20, 21, 4];
const second = await ask('a', next);
assert.equal(second.hit.reused, prompt.length + reply.length, 'live state is reused');

const again = await ask('a', prompt);
assert.equal(again.hit.reused, prompt.length - 1, 'a regenerated prompt resumes from the snapshot before its last token');
assert.deepEqual(again.seen.filter((e) => e.type === 'token').map((t) => t.id), tokens.map((t) => t.id), 'greedy decoding is repeatable');

await ask('b', prompt);
const resumed = await ask('a', next);
assert.equal(resumed.hit.reused, prompt.length + reply.length, 'a parked session resumes from its stored state');
await ask('f', prompt);
const diverged = await ask('f', [...prompt, 99, 98, 3, 20, 4]);
assert.equal(diverged.hit.reused, prompt.length - 1, 'a changed reply falls back to the snapshot taken before the last prompt token');

const sample = async () => (await ask('c', prompt, { temperature: 1, seed: 5 })).seen.filter((e) => e.type === 'token').map((t) => t.id);
assert.deepEqual(await sample(), await sample(), 'a seed repeats a sampled reply');

let stopped;
const halted = await send({ type: 'generate', session: 'd', ids: prompt, maxTokens: 400, temperature: 1, topP: 1, seed: 2 }, 'done', (e) => {
  if (e.type === 'token' && !stopped) (stopped = true), globalThis.onmessage({ data: { type: 'stop' } });
});
assert(['stop', 'end'].includes(halted.hit.reason) && halted.hit.generated < 400);

const dTokens = [...prompt, ...halted.seen.filter((e) => e.type === 'token').map((t) => t.id), ...(halted.hit.reason === 'end' ? [2] : [])];
const { hit: snap } = await send({ type: 'snapshot', session: 'd' }, 'snapshot');
assert(snap.bytes instanceof ArrayBuffer);
assert(lastTransfer.includes(snap.bytes), 'snapshot transfers ArrayBuffer zero-copy');
assert.equal(snap.position, dTokens.length);
const { hit: restored } = await send({ type: 'restore', session: 'e', bytes: snap.bytes.slice(0) }, 'restored');
assert.equal(restored.position, snap.position);
const continued = await ask('e', [...dTokens, 3, 30, 4]);
assert.equal(continued.hit.reused, snap.position);
await assert.rejects(send({ type: 'restore', session: 'x', bytes: new ArrayBuffer(64) }, 'restored'), /snapshot/);

const { hit: predicted } = await send({ type: 'predict', ids: prompt, target: 30 }, 'predicted');
assert.equal(predicted.top.length, 5);
assert(predicted.top[0].p >= predicted.top[4].p && predicted.target.loss > 0);
const { hit: traced } = await send({ type: 'trace', ids: prompt }, 'traced');
assert.equal(traced.steps.length, prompt.length);
assert(traced.steps.every((s) => Array.isArray(s.echo) && s.null > 0 && s.null <= 1));
const after = await ask('e', [...dTokens, 3, 30, 4]);
assert(after.hit.reused >= dTokens.length, 'predict and trace leave stored sessions usable');
assert.deepEqual(ready.plan.decision, ['answer', 'compute', 'recall', 'clarify', 'decline', 'language', 'chart', 'design', 'convert', 'timer']);
assert.deepEqual(ready.plan.tone, ['warm', 'cool', 'earth', 'night', 'vivid', 'soft']);
assert.deepEqual(ready.plan.pick, ['none', 'label', 'value', 'topic']);
assert.equal(ready.sense, true);
const oldTurn = [1, 5, 3, 33, 22, 2, 4, 51, 2, 3, 44, 51, 2, 4];
const hold = { decision: ready.plan.decision.map((_, i) => i), min: 0 };
const planOf = (result) => result.seen.find((e) => e.type === 'plan');
const replyOf = (result) => result.seen.filter((e) => e.type === 'token');
const held = await ask('held', oldTurn, { hold });
assert.equal(held.hit.reason, 'held');
assert.equal(held.hit.position, oldTurn.length);
assert.equal(held.hit.generated, 0);
assert.equal(planOf(held).tone.p.length, 6);
assert.equal(planOf(held).pick.length, 3, 'Pick covers 44, 51 and END, but not the final ASSISTANT');
assert(planOf(held).pick.every((k) => Number.isInteger(k) && k >= 0 && k < ready.plan.pick.length));
assert(held.seen.findIndex((e) => e.type === 'plan') > held.seen.findLastIndex((e) => e.type === 'prefill'));
const { hit: sensed } = await send({ type: 'sense', id: 17, rows: [[], [2, 5], [33, 51]] }, 'sensed');
assert.equal(sensed.id, 17);
assert(sensed.vectors instanceof Float32Array && sensed.lang instanceof Float32Array);
assert.equal(sensed.vectors.length, 3 * sensed.width);
assert(sensed.vectors.slice(0, 2 * sensed.width).every((v) => v === 0));
assert.deepEqual(Array.from(sensed.lang.slice(0, 4)), [0.5, 0.5, 0.5, 0.5]);
assert(sensed.vectors.slice(2 * sensed.width).some((v) => v !== 0));
assert(Math.abs(sensed.lang[4] + sensed.lang[5] - 1) < 1e-6);
await assert.rejects(send({ type: 'sense', id: 18, rows: [[-1]] }, 'sensed'), /outside the vocabulary/);
const continuedHeld = await ask('held', oldTurn);
assert.equal(continuedHeld.hit.reused, oldTurn.length);
assert.equal(continuedHeld.hit.prefilled, 0);
assert.deepEqual(planOf(continuedHeld), planOf(held));
const fresh = await ask('fresh', oldTurn);
assert.deepEqual(replyOf(continuedHeld), replyOf(fresh));
assert(fresh.seen.indexOf(planOf(fresh)) < fresh.seen.findIndex((e) => e.type === 'token'));

const top = planOf(held).decision.top;
const force = { format: 4, length: 0, decision: (top + 1) % ready.plan.decision.length, tone: 5 };
const topHold = { decision: [top], min: planOf(held).decision.p[top] };
const forcedHold = await ask('forced', oldTurn, { hold: topHold, force });
assert.equal(forcedHold.hit.reason, 'held', 'hold uses the model decision, not the forced decision');
assert.deepEqual(planOf(forcedHold).forced, force);
assert.deepEqual(planOf(forcedHold).decision, planOf(held).decision);
await ask('park', oldTurn);
const fromPark = await ask('forced', oldTurn, { force });
assert.equal(fromPark.hit.reused, oldTurn.length);
const freshForced = await ask('fresh-forced', oldTurn, { force });
assert.deepEqual(replyOf(fromPark), replyOf(freshForced));
await ask('change', oldTurn, { hold });
const changed = await ask('change', oldTurn, { force });
assert.equal(changed.hit.prefilled, oldTurn.length);
assert.deepEqual(planOf(changed), planOf(freshForced));
assert.deepEqual(replyOf(changed), replyOf(freshForced));
await assert.rejects(ask('bad-force', oldTurn, { force: { length: 4 } }), /Invalid forced Plan class/);

// Verify overlapped weight fetch (matching asset.sha256), reload disposal, and mismatch fallback.
const q4Manifest = JSON.parse(files['./model-q4.json'].toString());
files['./release.json'] = JSON.stringify({
  default: 'q4',
  native: true,
  defaultModel: 'm1',
  models: {
    m1: { name: 'M1', default: 'q4', formats: { q4: { manifest: './model-q4.json', url: './model.q4', bytes: q4Manifest.bytes, sha256: q4Manifest.sha256 } } },
    m2: { name: 'M2', default: 'q4', formats: { q4: { manifest: './model-q4.json', url: './model.q4', bytes: q4Manifest.bytes, sha256: '0'.repeat(64) } } },
  },
});
fetchLog.length = 0;
const { hit: overlapReady } = await send({ type: 'load', model: 'm1', format: 'q4' }, 'ready');
assert.equal(overlapReady.model, 'm1');
assert.equal(fetchLog.filter((u) => u === './model.q4').length, 1, 'matching asset.sha256 downloads weights once (overlapped)');
fetchLog.length = 0;
const { hit: fallbackReady } = await send({ type: 'load', model: 'm2', format: 'q4' }, 'ready');
assert.equal(fallbackReady.model, 'm2');
assert(fetchLog.filter((u) => u === './model.q4').length >= 1, 'mismatched asset.sha256 falls back cleanly to manifest.sha256');
const afterReload = await ask('reloaded', prompt);
assert.equal(afterReload.hit.prefilled, prompt.length);

console.log('worker protocol ok: Plan, hold, continue, force, Sense, sessions, stop, snapshot, predict, trace, overlap-reload');
process.exit(0);
