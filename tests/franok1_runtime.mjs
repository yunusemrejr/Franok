import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { once } from 'node:events';
const require = createRequire(import.meta.url);
const { Franok1Runtime, buildPrompt, cleanLlamaOutput } = require('../desktop/franok1_runtime.cjs');
const { rewriteRelease } = require('../desktop/main.cjs');
assert.equal(buildPrompt([{ role: 'user', text: ' hello ' }, { role: 'assistant', text: 'Hi' }]), '<|bos|><|user|>hello<|end|><|assistant|>Hi<|end|><|assistant|>');
assert.equal((buildPrompt(Array.from({ length: 20 }, (_, i) => ({ role: 'user', text: String(i) }))).match(/<\|user\|>/g) || []).length, 16);
assert.equal(buildPrompt([{ role: 'system', text: 'ignored' }, { role: 'user', text: 'x'.repeat(9000) }]).includes('x'.repeat(8001)), false);
assert.equal(cleanLlamaOutput('prompt<|assistant|> hello<|end|>'), 'hello');
const source = { formats: { q4: { url: 'https://example.com/model' } } };
const release = rewriteRelease(source);
assert.equal(release.localEdge.id, 'franok-1-255m'); assert.equal(release.localEdge.streaming, true); assert.ok(['llama-server', 'llama-cli', 'none'].includes(release.localEdge.backend));
assert.equal(release.formats.q4.url, './weights.q4'); assert.equal(source.formats.q4.url, 'https://example.com/model');
console.log('unit ok');
const runtime = new Franok1Runtime(); let child;
async function readEvents(response, onToken) {
  assert.match(response.headers.get('content-type'), /^text\/event-stream/);
  const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = '', events = [];
  for (;;) { const { value, done } = await reader.read(); if (done) break; buffer += decoder.decode(value, { stream: true }); let i; while ((i = buffer.indexOf('\n\n')) >= 0) { const frame = buffer.slice(0, i); buffer = buffer.slice(i + 2); const event = /^event: (.+)$/m.exec(frame)?.[1], data = /^data: (.+)$/m.exec(frame)?.[1]; if (event && data) { const entry = { event, data: JSON.parse(data) }; events.push(entry); if (event === 'token') onToken?.(entry); } } }
  return events;
}
try {
  assert.equal(runtime.status().backend, 'llama-server');
  const warm = await runtime.warmup(); child = runtime.child; assert.equal(warm.warmed, true); console.log(`warmup startupMs=${warm.startupMs}`);
  const turns = [{ role: 'user', text: 'Explain in a few sentences why the sky is blue.' }];
  const events = await readEvents(runtime.streamCompletion(turns, { maxTokens: 40, temperature: 0.3 }));
  assert.equal(events[0].event, 'meta'); assert.ok(events.filter(e => e.event === 'token').length > 1); const done = events.find(e => e.event === 'done')?.data; assert.ok(done?.text); console.log(`turn1 ttftMs=${done.ttftMs} tokensPerSecond=${done.tokensPerSecond} tokensCached=${done.tokensCached}`);
  const follow = [...turns, { role: 'assistant', text: done.text }, { role: 'user', text: 'Explain that more simply.' }];
  const events2 = await readEvents(runtime.streamCompletion(follow, { maxTokens: 24, temperature: 0.3 })); const done2 = events2.find(e => e.event === 'done')?.data; assert.ok(done2?.text); assert.ok(done2.tokensCached > 0, `expected cached tokens: ${JSON.stringify(done2)}`); console.log(`turn2 ttftMs=${done2.ttftMs} tokensPerSecond=${done2.tokensPerSecond} tokensCached=${done2.tokensCached}`);
  const abort = new AbortController(); await readEvents(runtime.streamCompletion([{ role: 'user', text: 'Write a long story about a forest.' }], { maxTokens: 256 }, abort.signal), () => abort.abort());
  const after = await readEvents(runtime.streamCompletion([{ role: 'user', text: 'Say hello.' }], { maxTokens: 8 })); assert.ok(after.some(e => e.event === 'done'), JSON.stringify(after)); console.log('abort and immediate follow-up ok');
} finally {
  if (child && child.exitCode === null && child.signalCode === null) { const exited = once(child, 'exit'); runtime.shutdown(); await exited; assert.ok(child.exitCode !== null || child.signalCode !== null); console.log(`shutdown pid=${child.pid} signal=${child.signalCode} exit=${child.exitCode}`); } else runtime.shutdown();
}
