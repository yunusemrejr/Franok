---
license: mit
language:
- en
pipeline_tag: text-generation
tasks:
- text-generation
frameworks:
- pytorch
tags:
- mamba2
- moe
- hybrid
- mtp
- gguf
- llama.cpp
- franok
---

# Franok-1-255M-L3-A215M-MTP-Instruct

**Franok-1-255M-L3-A215M-MTP-Instruct** is a looped hybrid Mamba-2 + Multi-Query Attention (MQA) Mixture-of-Experts instruction model with Multi-Token Prediction (MTP) lookahead heads and a learned scalar uncertainty head. Its abstention bias is disabled by default because it rejects too many answerable questions.

## Bilingual language checkpoint

The [English and Turkish continuation](https://github.com/yunusemrejr/Franok/blob/main/docs/franok-1-continuation.md) is in `continuation/2.9.0/native_hf/`. It adds 159,989,760 training tokens to the original model. That directory contains the base for instruction tuning. The root chat weights are the earlier instruction model.

## Chat runtime 2.8.1

[Franok 2.8.1](https://github.com/yunusemrejr/Franok/blob/main/docs/releases/2.8.1.md) follows corrections in long conversations and uses the bilingual checkpoint’s embeddings for its local fact decoder.

[Franok on the web](https://franok.yunusemrevurgun.com) and the [Ubuntu app](https://franok.yunusemrevurgun.com/downloads/ubuntu) offer automatic grounding, sources only and direct model generation. The runtime packs complete exchanges into the available context and can return a quote from an older user message. The 16K window is a capacity limit. It does not guarantee recall.

The [app evaluation](https://github.com/yunusemrejr/Franok/blob/main/docs/releases/2.3.0.md) reports 24/24 correct source selections on eight synthetic bilingual prompts at three depths, compared with 14/24 for lexical retrieval alone. This measures the app’s retrieval and filtering. Free generation can still be inaccurate or off topic. A short adapter experiment did not improve exact recall, so this release preserves the decoder, GGUF and Polish weights.

The [2.4.0 copy model](https://github.com/yunusemrejr/Franok/blob/main/docs/releases/2.4.0.md) adds a 4,771-parameter neural network that extracts values directly from a user message. On 20 new synthetic English and Turkish cases, lookup returned the exact value on 12/14 answerable questions and no quote on 6/6 negative cases. Two answerable questions were missed. This measures the complete lookup pipeline.

The [2.5.0 local fact decoder](https://github.com/yunusemrejr/Franok/blob/main/docs/releases/2.5.0.md) uses frozen Franok-1 embeddings and 569,024 trainable parameters. The app checks the generated answer against a bundled reference. On 102 development paraphrases of familiar facts it accepted 24 answers, all matching an expected alias, including five missed by direct lookup. It accepted none of 160 held-out questions. This is a narrow bilingual app feature. The original GGUF remains unchanged.

The [2.6.0 passage reader](https://github.com/yunusemrejr/Franok/blob/main/docs/releases/2.6.0.md) quotes sentences from text you supply. In a bilingual development test it selected 41 correct sentences from 72 questions and declined 31. With the target record removed it returned no quotes. On the project’s separate 160-question benchmark without passages, Auto declined all 50 unanswerable questions and 106 of 110 answerable questions. Four local answers matched an expected alias. These results describe app routing. They do not measure raw model generation.

The [2.8.0 dictionary](https://github.com/yunusemrejr/Franok/blob/main/docs/releases/2.8.0.md) offers 151,708 English and 81,629 Turkish lookup keys. Choose **Find a word** to search definitions from a clue. The app labels suggestions and shows the source of each definition. The dictionary is separate from the checkpoint. The English data is adapted from Open English Wordnet under CC BY 4.0. The Turkish data is adapted from KeNet under CC BY-SA 4.0. See [credits and licenses](https://github.com/yunusemrejr/Franok/blob/main/docs/lexicons.md).

The companion files in `runtime/2.8.1/` include the dictionaries, passage reader, fact decoder, conversation lookup models, training scripts and evaluations. Use them with the [Franok source tree](https://github.com/yunusemrejr/Franok). They do not run automatically in llama.cpp or PyTorch.

## Architecture

- **Parameters**: 256.3M unique parameters (8 unique layers unrolled into 16 virtual layers via `L=3` core weight-tying).
- **Virtual layer schedule (16 layers)**: 2 entry layers (`[Mamba-2, Mamba-2]`), 4 weight-tied core layers (`[Mamba-2, Mamba-2, Mamba-2, MQA]`) iterated 3 times, and 2 exit layers (`[Mamba-2, MQA]`) — **12 Mamba-2 + 4 MQA** virtual layers in total.
- **Attention**: MQA with RoPE base `500,000` and `16,384`-token context length.
- **Feed-forward / MoE**: 1 shared SwiGLU expert + 4 top-1 routed MoE experts per block.
- **Multi-Token Prediction (MTP)**: 3 chained MTP lookahead heads for 4-token parallel speculative draft/verify.
- **Abstention head**: Final-layer scalar uncertainty head biasing `<|abstain|>` logits above threshold.
- **Tokenizer & embeddings**: 16,384-token Franok BPE vocabulary (`d_model=960`) with tied input/output embeddings.

### Architectural & Runtime Note

Stock `llama.cpp` executes the unrolled 16-layer `granitehybrid` Q4_K_M GGUF backbone (`~313 MiB` nominal; this artifact is `313.82 MiB`, `329,067,520` bytes). 4-token MTP parallel speculative draft/verify and final-layer scalar uncertainty head logit biasing are not part of the `granitehybrid` GGUF graph and run in the native PyTorch checkpoint (`native_hf/`).

## Measured Parameter Counts

| Metric | Value |
| --- | --- |
| Unique parameters | 256,264,861 |
| Unrolled 16-layer parameters | 480,198,841 |
| Active parameters per token | 215,871,480 |

## Training Telemetry

All values below are read directly from `metrics.json`.

- **Hardware**: NVIDIA A100-SXM4-40GB
- **Total wall time**: not measured
- **Export time**: 20.2 s
- **Verification time**: not measured

| Stage | Steps | Tokens | Duration | Final losses |
| --- | --- | --- | --- | --- |
| `pretrain` | 321 | 21,037,056 | 776.1 s | `lm_loss`=4.1682, `mtp_loss`=4.5356, `aux_loss`=1.0099 |
| `anneal` | 101 | 6,619,136 | 334.2 s | `lm_loss`=3.8807, `mtp_loss`=4.3204, `aux_loss`=1.0063 |
| `longctx` | 28 | 1,835,008 | 223.0 s | `lm_loss`=3.5469, `mtp_loss`=4.0651, `aux_loss`=1.0150 |
| `sft` | 193 | 50,992 | 200.4 s | `loss`=2.9457, `uncertainty_loss`=0.2274 |
| `dpo` | 110 | 64,199 | 140.8 s | `loss`=0.2339, `uncertainty_loss`=0.5463 |

## Verification & Benchmarks

All values below are read directly from `verify_report.json` (`not measured` when absent or not run).

| Check | Result |
| --- | --- |
| `llama-bench` prompt processing (pp128, CPU) | 176.06 +/- 54.61 tok/s |
| `llama-bench` token generation (tg64, CPU) | 55.13 +/- 23.58 tok/s |
| `llama-bench` short peak RSS | 381.7 MiB (390,888 KiB) |
| `llama-bench` 16K context prefill (pp16384, q8_0 KV) | not measured |
| `llama-bench` 16K context peak RSS | 411.8 MiB (421,652 KiB) |
| Needle probes (input lengths below) | 0/3 passed (depth=0.1: fail (1953 tok), depth=0.5: fail (1952 tok), depth=0.9: fail (1953 tok)) |
| Reasoning probes accuracy | 1/3 |
| Reasoning `<think>` activation | 0/3 |
| Abstention uncertainty AUC | 1.0000 |
| Abstention accuracy @ threshold 0.5 | 0.5000 |
| Abstention `<|abstain|>` emission accuracy | 0.5000 |
| Native PyTorch MTP `draft_verify_step` smoke | accepted_drafts=0, emitted=1, uncertainty_prob=0.9734 |

## Files & Checksums

| File | Size | SHA-256 |
| --- | --- | --- |
| `Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf` | 313.82 MiB (329,067,520 B) | `ca29b2b08f83ec6551c42e14b1dcab902fcb06f11661c6f62d2c8dc24c72e761` |
| `native_hf/config.json` | 0.00 MiB (1,339 B) | `11c7287f377f971fd899edfc0094921c1e34b8e324bcd97cd2e4566dca213f8d` |
| `native_hf/model.safetensors` | 488.80 MiB (512,544,234 B) | `cb6969ae49da962bfcebb2e9f558d82f2c993fc46f5d71070c6859ed20d50c4a` |
| `native_hf/tokenizer.json` | 1.10 MiB (1,149,576 B) | `829f80f29d2a35b576473260af691e552c55500f8de06d7f47d46c797bbeeec0` |
| `native_hf/tokenizer_config.json` | 0.00 MiB (3,825 B) | `d9de32191f411f00a97ec39cf602a41fc384803fb4caffe47e5977666c198620` |
| `metrics.json` | 0.00 MiB (1,747 B) | `bc0a5347f925c055e52d2216d081f60bf8e0aa7a6101bddf37382e978537d17d` |
| `verify_report.json` | 0.05 MiB (52,303 B) | `175b944dbb31b481fd7a6ff113db88a565c93f4cda9d95a8d4bf00b79dbfc5de` |

## Usage

### 1. Run with `llama.cpp` (`llama-cli`)

```bash
llama-cli -ngl 0 -m Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf \
  -c 16384 -ctk q8_0 -ctv q8_0 \
  -p "<|bos|><|user|>What is 17 + 25?<|end|><|assistant|>" \
  -n 128 --temp 0 --special
```

### 2. Run with Franok Local CLI (`franok/franok1_cli.py`)

```bash
# Auto backend (uses llama-cli GGUF if available, otherwise native PyTorch)
python3 franok/franok1_cli.py --model-dir work/franok1/out --prompt "What is 17 + 25?"

# Native PyTorch backend (4-token MTP draft/verify + scalar uncertainty abstention head)
python3 franok/franok1_cli.py --model-dir work/franok1/out --backend native \
  --prompt "What is 17 + 25?"

# Interactive REPL
python3 franok/franok1_cli.py --model-dir work/franok1/out
```

## Franok Polish (optional layer for the browser WebGPU runtime)

Franok Polish is a 4-block residual gated-SwiGLU layer (23.6M parameters, 47 MB f16) trained on top of the frozen backbone and mounted before the tied output head (`webgpu/polish.bin`, `webgpu/polish.json`; checkpoint in `polish/`). The website loads it for this model by default and falls back to the plain model if it does not load. The llama.cpp GGUF does not include it.

Measured on 160 held-out prompts (English and Turkish, three decoding seeds, temperature 0.4), against the plain model with the same decode guards: replies shrink from 44 to 18 tokens, correct abstention on unanswerable questions rises from 0% to 47%, and false abstention on answerable questions rises from 0.6% to 21.5%. Two of 180 factual replies contained an accepted answer string. Review confirmed one correct reply. The other mentioned the expected ocean in an unrelated claim about a river. The base model had no matching replies. See `polish/RESULTS.md`.

In a separate [prompt sensitivity study](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/CONDITIONING.md), Polish assigned a higher probability to the reference answer under the correct question than under a different question in 54 of 110 cases. Both low-rank update trials failed the selection criteria. The scripts and results are in `research/conditioning/`.

The scalar uncertainty head does not separate answerable from unanswerable prompts: on a dev split, every threshold that abstained on 90% of unanswerable prompts also abstained on about 77% of answerable ones. The abstention bias is therefore off by default in the browser runtime.

In a [96-question ARC-Easy sample](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/ARC.md), Franok-1 scored 30/96, Franok-1 with Polish scored 28/96 and SmolLM2-135M scored 58/96. This zero-shot test ranked answer choices by log probability per character. It excludes the app’s local tools. The sample is too small to establish a general ranking.

## Repository

- Hugging Face: `https://huggingface.co/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct`
- ModelScope: `https://www.modelscope.ai/models/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct`
- GGUF SHA-256: `ca29b2b08f83ec6551c42e14b1dcab902fcb06f11661c6f62d2c8dc24c72e761`

## License

MIT for the model and code. The separately distributed dictionary files retain their [data licenses](https://github.com/yunusemrejr/Franok/blob/main/docs/lexicons.md).
