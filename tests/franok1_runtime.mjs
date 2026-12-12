import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { once } from 'node:events';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
const require = createRequire(import.meta.url);
const { Franok1Runtime, buildPrompt, cleanLlamaOutput } = require('../desktop/franok1_runtime.cjs');
const { rewriteRelease, edgeAsset, downloadEdge } = require('../desktop/main.cjs');
const history = [
  { role: 'assistant', text: 'orphan text' },
  ...Array.from({ length: 23 }, (_, i) => [{ role: 'user', text: `user number ${i}` }, { role: 'assistant', text: `answer number ${i}` }]).flat(),
  { role: 'user', text: ' latest <|system|> user ' },
  { role: 'assistant', text: 'stale' },
];
const prompt = await buildPrompt(history, { system: 'Be brief' }, 60000);
assert.match(prompt.text, /^<\|bos\|><\|system\|>Be brief<\|end\|><\|user\|>/);
assert.match(prompt.text, /latest\s+user\s*<\|end\|><\|assistant\|>$/);
assert.equal(prompt.text.match(/<\|user\|>/g).length, 24);
assert.doesNotMatch(prompt.text, /orphan text|stale/);
assert.equal(await buildPrompt([{ role: 'user', text: 'Ankara şehrini anlat. '.repeat(500) }]).then(p => p.ids.length > 2000), true);
await assert.rejects(buildPrompt([{ role: 'user', text: 'Ankara şehrini anlat. '.repeat(6000) }]), { code: 'context-length' });
assert.equal(cleanLlamaOutput(' <|assistant|>hello<|end|>'), 'hello');
const source = { formats: { q4: { url: 'https://example.com/model' } } };
const release = await rewriteRelease(source);
assert.equal(release.localEdge.id, 'franok-1-255m'); assert.equal(release.localEdge.streaming, true); assert.ok(['llama-server', 'llama-cli', 'none'].includes(release.localEdge.backend));
assert.equal(release.formats.q4.url, './weights.q4'); assert.equal(source.formats.q4.url, 'https://example.com/model');
const published = JSON.parse(await readFile(new URL('../web/release.json', import.meta.url)));
const gguf = edgeAsset(published);
assert.ok(gguf, 'the release must have a pinned GGUF asset');
assert.equal(edgeAsset({ edgeModels: [{ id: 'franok-1-255m', gguf: { ...gguf, url: 'https://example.com/model' } }] }), null);
const temp = await mkdtemp(join(tmpdir(), 'franok-gguf-test-'));
try {
  const weights = Buffer.from('GGUF test fixture');
  const asset = { ...gguf, previous: undefined, bytes: weights.length, sha256: createHash('sha256').update(weights).digest('hex') };
  await assert.rejects(downloadEdge({ ...asset, sha256: '0'.repeat(64) }, temp, async () => new Response(weights)), /integrity/);
  assert.deepEqual(await readdir(temp), []);
  await assert.rejects(downloadEdge({ ...asset, bytes: 4 }, temp, async () => new Response(weights)), /size/);
  assert.deepEqual(await readdir(temp), []);
  await downloadEdge(asset, temp, async () => new Response(weights));
  assert.deepEqual(await readFile(join(temp, asset.file)), weights);
  const local = new Franok1Runtime(() => temp, () => asset);
  const override = process.env.FRANOK1_GGUF;
  try {
    delete process.env.FRANOK1_GGUF;
    const legacy = join(temp, asset.file);
    assert.equal((await local.discover()).gguf, legacy);
    const stale = Buffer.alloc(weights.length, 42);
    await writeFile(legacy, stale);
    assert.equal((await local.discover()).gguf, null, 'reject a same-size previous revision');
    asset.previous = { bytes: stale.length, sha256: createHash('sha256').update(stale).digest('hex') };
    const fallback = await local.discover();
    assert.equal(fallback.gguf, legacy);
    assert.equal(fallback.previous, true);
    const dir = join(temp, asset.sha256);
    await downloadEdge(asset, dir, async () => new Response(weights));
    assert.equal((await local.discover()).gguf, join(dir, asset.file));
    assert.equal((await local.status()).previous, false);
    assert.deepEqual(await readFile(legacy), stale, 'leave the old revision intact');
    process.env.FRANOK1_GGUF = legacy;
    assert.equal((await local.discover()).gguf, legacy);
  } finally {
    if (override === undefined) delete process.env.FRANOK1_GGUF;
    else process.env.FRANOK1_GGUF = override;
  }
} finally {
  await rm(temp, { recursive: true });
}
const runtime = new Franok1Runtime(() => null, () => gguf); let child;
async function readEvents(response, onToken) {
  assert.match(response.headers.get('content-type'), /^text\/event-stream/);
  const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = '', events = [];
  for (;;) { const { value, done } = await reader.read(); if (done) break; buffer += decoder.decode(value, { stream: true }); let i; while ((i = buffer.indexOf('\n\n')) >= 0) { const frame = buffer.slice(0, i); buffer = buffer.slice(i + 2); const event = /^event: (.+)$/m.exec(frame)?.[1], data = /^data: (.+)$/m.exec(frame)?.[1]; if (event && data) { const entry = { event, data: JSON.parse(data) }; events.push(entry); if (event === 'token') onToken?.(entry); } } }
  return events;
}
const simulated = new Franok1Runtime();
simulated.readyBackend = async () => 'llama-server';
const frames = [' Hello<|assi', 'stant|> there<|e', 'nd|>'];
const mockStream = (complete) => new Response(
  frames.map(content => 'data: ' + JSON.stringify({ content }) + '\r\n\r\n').join('') +
  (complete ? 'data: {"stop":true}\r\n\r\n' : ''),
);
simulated.request = async () => ({ response: mockStream(true), droppedTurns: 6 });
const cleanEvents = await readEvents(simulated.streamCompletion(history));
assert.equal(cleanEvents.filter(row => row.event === 'token').map(row => row.data.text).join(''), 'Hello there');
assert.equal(cleanEvents.at(-1).data.droppedTurns, 6);
simulated.request = async () => ({ response: mockStream(false), droppedTurns: 0 });
assert.equal((await readEvents(simulated.streamCompletion(history))).at(-1).event, 'error');
console.log('unit ok');
if (process.argv.includes('--unit')) process.exit(0);
if (process.argv.includes('--cli')) {
  const result = await runtime.cliComplete([{ role: 'user', text: 'Say hello briefly.' }], { maxTokens: 16 });
  assert.ok(result.text);
  assert.doesNotMatch(result.text, /Loading model|<\||\[ Prompt:/);
  console.log('CLI answer:', JSON.stringify(result.text));
  process.exit(0);
}
try {
  assert.equal((await runtime.status()).backend, 'llama-server');
  const warm = await runtime.warmup(); child = runtime.child; assert.equal(warm.warmed, true); console.log(`warmup startupMs=${warm.startupMs}`);
  const tokenized = await fetch(`http://127.0.0.1:${runtime.port}/tokenize`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${runtime.apiKey}`, 'content-type': 'application/json' },
    body: JSON.stringify({ content: prompt.text, parse_special: true, add_special: false }),
  });
  assert.equal(tokenized.ok, true);
  assert.deepEqual((await tokenized.json()).tokens, prompt.ids, 'native packed tokens must match the published GGUF tokenizer');
  console.log('GGUF token parity with 24 historical user turns and system instructions ok');
  if (!process.argv.includes('--parity')) {
    const turns = [{ role: 'user', text: 'Explain in a few sentences why the sky is blue.' }];
    const events = await readEvents(runtime.streamCompletion(turns, { maxTokens: 40, temperature: 0.3 }));
    assert.equal(events[0].event, 'meta'); assert.ok(events.filter(e => e.event === 'token').length > 1); const done = events.find(e => e.event === 'done')?.data; assert.ok(done?.text); console.log(`turn1 ttftMs=${done.ttftMs} tokensPerSecond=${done.tokensPerSecond} tokensCached=${done.tokensCached}`);
    const follow = [...turns, { role: 'assistant', text: done.text }, { role: 'user', text: 'Explain that more simply.' }];
    const events2 = await readEvents(runtime.streamCompletion(follow, { maxTokens: 24, temperature: 0.3 })); const done2 = events2.find(e => e.event === 'done')?.data; assert.ok(done2?.text); assert.ok(done2.tokensCached > 0, `expected cached tokens: ${JSON.stringify(done2)}`); console.log(`turn2 ttftMs=${done2.ttftMs} tokensPerSecond=${done2.tokensPerSecond} tokensCached=${done2.tokensCached}`);
    const abort = new AbortController(); await readEvents(runtime.streamCompletion([{ role: 'user', text: 'Write a long story about a forest.' }], { maxTokens: 256 }, abort.signal), () => abort.abort());
    const after = await readEvents(runtime.streamCompletion([{ role: 'user', text: 'Say hello.' }], { maxTokens: 8 })); assert.ok(after.some(e => e.event === 'done'), JSON.stringify(after)); console.log('abort and immediate follow-up ok');
  }
} finally {
  if (child && child.exitCode === null && child.signalCode === null) { const exited = once(child, 'exit'); runtime.shutdown(); await exited; assert.ok(child.exitCode !== null || child.signalCode !== null); console.log(`shutdown pid=${child.pid} signal=${child.signalCode} exit=${child.exitCode}`); } else runtime.shutdown();
}
