# Franok Polish

Franok Polish is a small trained layer that sits on top of the frozen **Franok-1-255M-L3-A215M-MTP-Instruct** backbone. It reshapes the output distribution of that model. It does not add knowledge.

## What it is

- Four residual gated-SwiGLU blocks (hidden size 2048) applied to the final-normalised hidden state, just before the tied output head. 23.6 million parameters, 47.2 MB as f16 (`webgpu/polish.bin`).
- The backbone, the embeddings and the scalar uncertainty head are unchanged. The uncertainty head still reads the original hidden state.
- Each block: `h = h + alpha * down(silu(gate(norm(h))) * up(norm(h)))`. The `down` matrices start at zero, so training began from the exact base model.
- Runs in the browser WebGPU engine (`web/franok1-webgpu.mjs`), 41 tok/s against 44 tok/s without it on an AMD RDNA2 laptop GPU. The llama.cpp GGUF cannot run it; the desktop llama.cpp path gets the decode guards only.

## Files

| Path | Purpose |
| --- | --- |
| `webgpu/polish.bin`, `webgpu/polish.json` | Packed f16 weights and manifest for the browser (format `franok1-polish-v1`, SHA-256 inside the manifest) |
| `polish/polish.safetensors`, `polish/polish_config.json` | Float32 training checkpoint |
| `polish/RESULTS.md` | Full evaluation tables, both rounds |

## Training

Frozen backbone, answer-token cross-entropy on 39,073 single-turn rows (26,374 English, 12,699 Turkish): smol-smoltalk (Apache-2.0), Dolly and its Turkish translation (CC-BY-SA-3.0), aya Turkish (Apache-2.0), the app's fact base and teacher rows, and 3,506 varied abstention answers. 6,000 steps, batch 32, one A100. Best dev answer cross-entropy 3.63 at step 3,500 (frozen base 5.41).

## What it measurably does

Evaluation: 160 held-out prompts (80 topics, English and Turkish), three decoding seeds, temperature 0.4, abstention bias off. Answers are scored by accepted-alias match, which is a proxy for correctness.

| Setup | Looped or empty | Mean reply tokens | Correct abstention on unanswerable | False abstention on answerable | Fact alias matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base, no guards | 44.6% | 47 | 0% | 0.6% | 0 / 180 |
| Base + decode guards | 0.2% | 44 | 0% | 0.6% | 0 / 180 |
| Base + guards + Polish | 0.0% | 18 | 47% | 21.5% | 2 / 180 |

- The decode guards (no repeated 3-grams, loop stop, repetition penalty, temperature 0.4) remove the loops on their own. Polish adds nothing there.
- Polish makes replies short and makes the model decline a part of the questions it cannot answer. It also declines about one answerable question in five.
- Review of the two factual matches confirmed one correct reply about the okapi. A second reply contained “Atlantic” in an unrelated claim about a river. See the [prompt sensitivity study](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/CONDITIONING.md) for paired tests and two rejected updates.
- Facts that the app can answer exactly (calculator, converter, built-in facts) are answered by the app before the model is used.

## Limits

The backbone saw about 30 million pretraining tokens. A layer on top of frozen weights cannot repair that. The benchmark split is by topic phrase; one Turkish training row answers a held-out topic (why the sky is blue), so results on that topic are not unseen-fact results. A single training run and three decoding seeds were used.

## Use

The website loads Polish automatically for the default Franok-1 model and falls back to the base model if the file does not load. The `polish` option of the worker's `generate` message turns it off.
