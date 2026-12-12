// Import in local Chrome from a server that exposes this test and the model files.
// Pass the base shard directory and the exported polish.json; vectorsUrl is optional.
const check = (ok, message) => { if (!ok) throw new Error(message); };
async function load(url, type) {
  const r = await fetch(url);
  check(r.ok, `${url}: HTTP ${r.status}`);
  return r[type]();
}

function cpuPolish(h, meta, weights) {
  let x = Float64Array.from(h);
  const { d_model: d, hidden, blocks, eps } = meta.config;
  for (let b = 0; b < blocks; b++) {
    const tensor = (name) => {
      const { offset, bytes } = meta.tensors[`blocks.${b}.${name}`];
      return new Float16Array(weights, offset, bytes / 2);
    };
    const norm = tensor('norm.weight');
    const rms = Math.sqrt(x.reduce((sum, v) => sum + v * v, 0) / d + eps);
    const u = x.map((v, i) => v * norm[i] / rms);
    const gate = tensor('gate.weight'), up = tensor('up.weight');
    const act = Float64Array.from({ length: hidden }, (_, row) => {
      let g = 0, v = 0;
      for (let j = 0; j < d; j++) { g += u[j] * gate[row * d + j]; v += u[j] * up[row * d + j]; }
      return g * v / (1 + Math.exp(-g));
    });
    const down = tensor('down.weight'), alpha = tensor('alpha')[0];
    x = x.map((v, row) => v + alpha * act.reduce((sum, a, j) => sum + a * down[row * hidden + j], 0));
  }
  return x;
}

function cpuHead(h, weights, tensor, vocabSize) {
  const q = new Uint8Array(weights, tensor.qsOffset, tensor.qsBytes);
  const scale = new Float32Array(weights, tensor.scalesOffset, tensor.scalesBytes / 4);
  const groups = h.length / 32;
  return Float64Array.from({ length: vocabSize }, (_, row) => {
    let sum = 0;
    for (let g = 0; g < groups; g++) {
      const index = row * groups + g;
      let dot = 0;
      for (let j = 0; j < 16; j++) {
        const pair = q[index * 16 + j];
        dot += ((pair & 15) - 8) * h[g * 32 + j * 2] + ((pair >> 4) - 8) * h[g * 32 + j * 2 + 1];
      }
      sum += dot * scale[index];
    }
    return sum;
  });
}

function parity(actual, expected) {
  let sum = 0, scale = 0, max = 0, peak = 0;
  for (let i = 0; i < actual.length; i++) {
    const delta = Math.abs(actual[i] - expected[i]);
    sum += delta ** 2; scale += expected[i] ** 2;
    max = Math.max(max, delta); peak = Math.max(peak, Math.abs(expected[i]));
  }
  const error = { l2: Math.sqrt(sum / scale), maxOverPeak: max / peak };
  check(error.l2 <= 1e-3 && error.maxOverPeak <= 1e-3, `Parity failed: ${JSON.stringify(error)}`);
  return error;
}

export async function runPolishChecks({ web = '/web/', baseUrl, polishUrl, vectorsUrl, steps = 64 }) {
  const [{ Franok1WebGPU }, { createFranok1Controller }, manifest, polish, vectors] = await Promise.all([
    import(`${web}franok1-webgpu.mjs`), import(`${web}franok1-worker.mjs`),
    load(`${web}franok1/model-q4.json`, 'json'), load(polishUrl, 'json'),
    vectorsUrl ? load(vectorsUrl, 'json') : null,
  ]);
  const asset = (file, base) => new URL(file, new URL(base, location.href));
  const [global, weights] = await Promise.all([
    load(asset(manifest.shards.global.file, baseUrl), 'arrayBuffer'), load(asset(polish.file, polishUrl), 'arrayBuffer'),
  ]);
  const engine = await Franok1WebGPU.create(manifest, (key, spec) => key === 'global' ? global : load(asset(spec.file, baseUrl), 'arrayBuffer'), { maxCtx: 128 });
  const { dModel, vocabSize } = engine.config;
  const result = { adapter: engine.adapterInfo, random: [], vectors: [], speed: { base: [], polish: [] }, generation: [] };
  const gpuHead = async (h, enabled) => {
    const { device, xnBuf, logitsBuf, uProbBuf, readbackBuf } = engine;
    device.queue.writeBuffer(xnBuf, 0, h);
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    engine._encodeHeads(pass, enabled);
    pass.end();
    cmd.copyBufferToBuffer(logitsBuf, 0, readbackBuf, 0, vocabSize * 4);
    cmd.copyBufferToBuffer(uProbBuf, 0, readbackBuf, vocabSize * 4, 4);
    device.queue.submit([cmd.finish()]);
    await readbackBuf.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(readbackBuf.getMappedRange()).slice();
    readbackBuf.unmap();
    return { logits: data.subarray(0, vocabSize), uncertainty: data[vocabSize] };
  };
  const cpuLogits = (h) => cpuHead(h, global, manifest.shards.global.tensors.embed_tokens, vocabSize);
  try {
    await engine.mountPolish(polish, new Uint8Array(weights));
    for (let seed = 1; seed <= 3; seed++) {
      let state = seed;
      const h = Float32Array.from({ length: dModel }, () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return (state / 2**32 - 0.5) * 3.5;
      });
      const base = await gpuHead(h, false), polished = await gpuHead(h, true);
      check(base.uncertainty === polished.uncertainty && Number.isFinite(base.uncertainty), 'Uncertainty changed');
      check(polished.logits.some((x, i) => x !== base.logits[i]), 'Polish did not change logits');
      result.random.push({ base: parity(base.logits, cpuLogits(h)), polish: parity(polished.logits, cpuLogits(cpuPolish(h, polish, weights))) });
    }
    if (vectors) {
      const inputs = Array.isArray(vectors.h[0]) ? vectors.h : [vectors.h];
      const outputs = Array.isArray(vectors.output[0]) ? vectors.output : [vectors.output];
      check(inputs.length === outputs.length, 'Mismatched trainer vector count');
      for (const [i, h] of inputs.entries()) {
        check(h.length === dModel && outputs[i].length === dModel, 'Mismatched trainer vector dimensions');
        result.vectors.push(parity((await gpuHead(Float32Array.from(h), true)).logits, cpuLogits(outputs[i])));
      }
    }
    const cachePrompt = [1, 3, 6463, 16, 2, 4];
    await engine.prefill(cachePrompt, false);
    const grewFrom = engine.maxCtx;
    engine._ensureCapacity(grewFrom + 1);
    const afterGrowth = await engine.step(100, true);
    engine.reset();
    const replayed = await engine.prefill([...cachePrompt, 100], true);
    result.growth = { from: grewFrom, to: engine.maxCtx, error: parity(afterGrowth.logits, replayed.logits) };
    check(result.growth.to > grewFrom, 'KV cache did not grow');

    const ids = Array.from({ length: steps }, (_, i) => 100 + (i * 307) % (vocabSize - 100));
    for (const enabled of [false, true, true, false]) {
      engine.reset();
      await engine.prefill([1, 3, ...ids.slice(0, 8), 2, 4], true, null, enabled);
      for (const token of ids.slice(0, 4)) await engine.step(token, true, enabled);
      const start = performance.now();
      for (const token of ids) await engine.step(token, true, enabled);
      result.speed[enabled ? 'polish' : 'base'].push(steps * 1000 / (performance.now() - start));
    }
  } finally { engine.dispose(); }

  const events = [];
  const controller = createFranok1Controller((type, data) => events.push({ type, ...data }));
  const send = async (input, type) => {
    events.length = 0;
    await controller.handleMessage(input);
    const error = events.find((e) => e.type === 'error');
    check(!error, error?.message);
    const event = events.find((e) => e.type === type);
    check(event, `No ${type} event`);
    return event;
  };
  try {
    const request = { type: 'load', manifestUrl: `${web}franok1/model-q4.json`, tokenizerUrl: `${web}franok1/tokenizer.json`, baseUrl, maxCtx: 128 };
    const fallback = await send({ ...request, polish: { manifest: polishUrl, bytes: polish.bytes, sha256: '0'.repeat(64) } }, 'ready');
    check(!fallback.polish && fallback.polishError, 'Invalid metadata did not fall back');
    const ready = await send({ ...request, polishUrl }, 'ready');
    check(ready.polish, ready.polishError || 'Polish did not mount');
    check(ready.contextLimit === manifest.config.max_position_embeddings && ready.contextLimit > ready.maxCtx, 'Missing distinction between allocated KV cache and context limit');
    const tooLong = { type: 'generate', ids: Array(ready.contextLimit).fill(100), maxTokens: 4 };
    events.length = 0;
    await controller.handleMessage(tooLong);
    check(events.length === 1 && events[0].code === 'context-length', 'Over-budget input was not rejected before prefill');

    const generate = { type: 'generate', session: 'verify', turns: [{ role: 'user', text: 'Tell a short story about a fox.' }], maxTokens: 20, temperature: 0 };
    for (const enabled of [true, false]) {
      const done = await send({ ...generate, polish: enabled, guards: enabled }, 'done');
      check(done.polish === enabled && done.generated > 0, 'Generation ablation failed');
      result.generation.push({ polish: done.polish, generated: done.generated, speed: done.tokensPerSecond });
    }
  } finally { controller.dispose(); }
  return result;
}
