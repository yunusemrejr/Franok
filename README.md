<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg">
  <img src="docs/assets/wordmark.svg" alt="Franok" width="240">
</picture>

Franok runs open language models locally in your browser and on Ubuntu. Franok-1 is an experimental English model with a 16K context window. Franok 2 and Franok 2 Logic are smaller English and Turkish models that use WebAssembly, with reply controls, charts, posters, conversions and timers. Messages stay on your device.

**Franok 2.8.1** follows corrections to earlier messages in English and Turkish. The local fact decoder uses embeddings from the [bilingual language checkpoint](docs/franok-1-continuation.md). The app still uses the earlier instruction model for free generation.

**[Franok 2.8](docs/releases/2.8.0.md)** can suggest words from clues in English and Turkish. Choose Franok-1 and try “What do you call a person who makes maps?” or “Kırağı ne demek?” Open the source to check the entry. The [dictionary files](docs/lexicons.md) have separate CC BY 4.0 and CC BY-SA 4.0 licenses.

**[Franok 2.6](docs/releases/2.6.0.md)** can quote a sentence from a passage in this chat. Start a message with **Source:** or **Kaynak:** and paste your text. Ask a question, then follow the link back to the original. Ask “Which model are you?” to check your current selection in the app.

**[Franok 2.5](docs/releases/2.5.0.md)** adds a 1.25 MB bilingual specialist for short factual questions in Franok-1. Open **Local reference** to see the question and explanation behind a checked answer. It covers a small collection of familiar topics. The base model can still give inaccurate answers.

**[Franok 2.4](docs/releases/2.4.0.md)** can quote a value from an earlier message, follow corrections and link to the source turn. A compact trained network copies the value directly from your text. The same lookup runs in the interactive Franok-1 CLI when Node.js is available. Use `--model-only` for direct generation.

**[Franok 2.3](docs/releases/2.3.0.md)** includes a model comparison view, conversation search with source links, and a choice between automatic grounding, sources only and direct Franok-1 generation. The release keeps the existing decoder weights. Check generated answers against original sources.

[Open Franok in your browser](https://franok.yunusemrevurgun.com) · [Ubuntu app](https://franok.yunusemrevurgun.com/downloads/ubuntu) · [Weights on Hugging Face](https://huggingface.co/yunusemrejr/Franok) · [Franok-1 255M GGUF (HF)](https://huggingface.co/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct) · [ModelScope](https://www.modelscope.ai/models/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct)

![Franok answering a question, with its plan beside the reply](docs/assets/screen-chat.png)
![A chart Franok drew from the numbers in a message](docs/assets/screen-made.png)

## Franok-1-255M-L3-A215M-MTP-Instruct (Edge GGUF)

**Franok-1-255M-L3-A215M-MTP-Instruct** is a from-scratch looped hybrid edge model built for stock `llama.cpp` on consumer CPUs:

- **Parameters & Architecture**: 256.3M unique parameters (8 unique layers unrolled into 16 virtual layers via `L=3` weight-tied core: 12 virtual Mamba-2 + 4 virtual MQA with 1 KV head and RoPE base 500,000 across a 16K context window; 480.2M unrolled / 215.9M active parameter evaluations per token; 16,384-token Franok BPE vocabulary with tied embeddings, `d_model = 960`).
- **Internal MoE, MTP & Abstention**: 1 always-active shared SwiGLU expert + 4 top-1 routed micro-experts per unique layer, 3 chained Multi-Token Prediction (MTP) lookahead heads for 4-token parallel speculative draft/verify, and a final-layer scalar uncertainty head biasing `<|abstain|>` logits (disabled by default after poor separation on broader probes).
- **Runtime & Artifacts**: `Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf` (313.82 MiB, unrolled 16-layer `granitehybrid` for stock `llama.cpp`; measured 55.1 tok/s `llama-bench` `tg64` under load / 95.1 tok/s `llama-cli` generation on AMD Ryzen 5 7530U CPU, 411.8 MiB peak RSS at 16K Q8_0 KV cache) plus the native PyTorch L3 + 3×MTP + uncertainty checkpoint (`native_hf/`). Trained across 29.5M tokens in the single-session Colab A100-40GB run (early-stage research checkpoint; see measured evals in [docs/franok-1.md](docs/franok-1.md)). Run locally with `npm run franok1` or `python3 franok/franok1_cli.py`. Links: [Hugging Face](https://huggingface.co/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct) · [ModelScope](https://www.modelscope.ai/models/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct).

## App 2.3.1

Standalone arithmetic skips the conversation model and reference downloads. Other follow-ups can proceed while the optional Thread model finishes loading. The architecture table works with the content security policy on both platforms.

## Franok 2.2

Version 2.2 keeps the 2.0 weights and adds Thread, a 3.57-million-parameter network that reads follow-ups and steers the reply. It works with Franok 0.8, Franok 2 and Franok 2 Logic in the browser and Ubuntu app. The app also handles topic changes, requests to rework a reply and repeated answers with or without Thread. On 152 graded turns in 64 held-out conversations, Thread lifts Franok 2 Logic from 88 to 96 and Franok 0.8 from 94 to 97, and leaves Franok 2 level (93 without it, 92 with it); follow-ups and requests for simpler answers gain most. See the [2.2.0 release notes](docs/releases/2.2.0.md) and the [Thread guide](docs/thread.md).

## Franok 2.1

Version 2.1 keeps the 2.0 weights and adds a layer around them, shared by the browser and the Ubuntu app. Exact solvers, a small Python interpreter and fact tables answer what they can read in full, before the model loads. Explanations are grounded in built-in notes that the decoder steers the model to copy sentence by sentence. Questions about you that you never answered, and outcomes that have not happened yet, get a plain "I can't know that". Every reply is checked for loops, tautologies and dropped facts, and the margin says which path answered. On 180 held-out prompts, Franok 2 passes 123 with the layer and 37 without it. See the [2.1.0 release notes](docs/releases/2.1.0.md).

## Franok 2.0

Version 2.0 ships two models, each with 49,179,685 parameters, in the `franok-echo-v4` format:

- **Franok 2** supports everyday conversation, writing, code and the helpers in English and Turkish. It is the default when Franok-1 cannot run.
- **Franok 2 Logic** is trained further on logic puzzles, algebra, calculus, computer science, short factual answers and explanations at the level you ask for: simple, standard or technical.

Both Franok 2 models support Q4 (37.7 MB) and Q8 (57.7 MB) on the web and Ubuntu. Ubuntu also offers F16 (98.4 MB).

- **Helm replaces Plan.** Seven heads read the question after block 7 and steer blocks 8–11: intent, decision, format, length, tone, and two new ones, level and reasoning. A mode head follows every reply token as prose, code, maths or a list. Helm is trained together with the backbone instead of sitting on a frozen network.
- **Vault and the LoRA bank from 0.8 are removed.** They did not fit under the 100 MB limit for a full-precision file, and supervised fine-tuning covers what they did. The backbone, the 1,024-token window with attention sinks, Echo, and the sampling controls in the C runtime stay.
- **Each model is trained from the 0.8 weights** on more educational text, maths, code and Turkish, then on conversations with labels for Helm. Franok 2 Logic adds one epoch of checked logic and maths rows. See the [2.0.0 release notes](docs/releases/2.0.0.md), the [`franok-echo-v4` specification](docs/spec/franok-echo-v4.md) and the [training guide](docs/training.md).

## Try it

Open the [browser app](https://franok.yunusemrevurgun.com), install the [Ubuntu .deb](https://franok.yunusemrevurgun.com/downloads/ubuntu), or get the [weights](https://huggingface.co/yunusemrejr/Franok). The browser downloads the selected weights on first use. Local lookups and calculations can answer without those weights. See the [deployment guide](docs/deployment.md) for source installation and release files.

## How Franok 2 works

A 16,384-token byte-pair tokenizer turns text into tokens. Twelve layers of width 512 use gated DeltaNet memory, sliding-window attention over 1,024 tokens and Echo recall to predict the next token. The layer sequence is `GGGSGGGSGGGS`.

```text
message ── tokens ──┬── Sense: meaning vector and language
                   └── blocks 0–7 ──┬── Pick: token labels
                                    ├── Helm: seven turn heads, mode
                                    └── steering register ── blocks 8–11 ── reply
```

Helm reads the residual stream after block 7 as the reply starts. Its seven heads classify intent, decision, format, length, tone, level and reasoning; a mode head classifies each reply token. Together they write a 47-number steering register into the upper four blocks, where it is added to the residual and scales the feed-forward units. Pick marks message tokens as label, value, topic or none. Sense produces a 96-number meaning vector and a language guess from token embeddings. See the [architecture guide](docs/architecture.md) for the equations.

Around the network, `web/mind/` reads each message first. Exact solvers, a Python interpreter and fact tables answer directly when they can; otherwise matching notes are placed before the question, cue words set the Helm heads, and the decoder favours copying the notes from the start of a sentence. Replies are checked and, where needed, written once more. The [architecture guide](docs/architecture.md#around-the-network) describes each step.

## Measured results

The evaluation suite in [`eval/v2`](eval/v2) has 200 prompts in English and Turkish: factual questions, question understanding, tool decisions, code, creative writing, style pairs and 76 logic prompts.

With the 2.1 app layer, on the same 200 prompts and on 180 held-out prompts in [`eval/app`](eval/app) whose prompts were never read during development:

| Model, Q4 | `eval/v2`, without → with the layer | `eval/app` held out, without → with the layer |
| --- | ---: | ---: |
| Franok 2 | 61 → 105 of 200 | 37 → 123 of 180 (20.6% → 68.3%) |
| Franok 2 Logic | 67 → 107 of 200 | 41 → 126 of 180 (22.8% → 70.0%) |

`eval/v2` guided the development of the layer, so its gain overstates what to expect; the held-out set is the fairer measure. Per-category scores are in the [2.1.0 release notes](docs/releases/2.1.0.md).

The 2.0 models alone:

| Model | Passed, of 200 | False tool triggers |
| --- | ---: | ---: |
| Franok 0.8.0, Q4 | 47 (23.5%) | 17 of 176 |
| Franok 2, Q4 | 61 (30.5%) | 0 of 188 |
| Franok 2, Q8 | 62 (31.0%) | 1 of 188 |
| Franok 2, F16 | 61 (30.5%) | 1 of 188 |
| Franok 2 Logic, Q4 | 67 (33.5%) | 0 of 188 |
| Franok 2 Logic, Q8 | 70 (35.0%) | 1 of 188 |
| Franok 2 Logic, F16 | 71 (35.5%) | 0 of 188 |

Per-category scores, Helm head accuracy, reply loss with Helm on and off, and decode speed are in the [2.0.0 release notes](docs/releases/2.0.0.md).

Earlier measurements, which still describe the shared backbone and Sense:

| Measure | Result |
| --- | --- |
| 0.6 blind-judge conversation passes | 29 of 50 turns; 0.5: 14; LFM2-350M: 10 |
| 0.6 long-session needle recall | 0/24 exact per language at each tested length, with Echo on and off |
| 0.7 hybrid search recall@1, XQuAD and Belebele | 486/736 queries; 0.6 search model: 469/736 |
| 0.7 Sense held-out language guess | 99.77% |
| 0.7 Plan head accuracy | intent 92.2%, decision 96.2%, shape 87.1%, size 78.5%, tone 88.6% |

The [0.6 report](docs/evaluation/v6/final.md) describes the earlier tests; the [0.7 report](docs/evaluation/v7/final.md) records circuit evaluation, runtime parity and speed.

## Limits

All three models can get facts wrong and lose the thread in long answers. Search can surface older messages outside the decoder window, but the match may be irrelevant. Franok-1 can generate unrelated text even for simple requests. For Franok 2 the decoder window is 1,024 tokens. Charts need numbers in the message. Designs are typographic layouts from six art directions, not generated images. Meaning search can miss relevant turns. On the evaluation, 21.0% of Franok 2 Q4 replies fell into repetition loops and 15.0% reached the 160-token limit; with the 2.1 layer, 9.5% and 10.5%. The layer answers exactly only inside its solvers and tables; everything else still comes from the small model. It writes English and Turkish only: a message that names another language, or is written in another script, gets a note saying so, and German or French text is read as English and answered poorly.

## Build and test

Build the SIMD runtime with `bash runtime/build.sh`. From the repository root, run the focused tests:

```sh
node tests/make.mjs
python -m tests.seventh_data
python -m tests.seventh_makers
python tests/browser.py
```

The [Franok-1 prompt sensitivity study](eval/franok1/CONDITIONING.md) compares real and swapped questions and explains why two small adapter updates were rejected.

Read the [training guide](docs/training.md), [data sources and licences](docs/data.md), [model card](docs/MODEL_CARD.md) and [deployment guide](docs/deployment.md).

## Licence

Franok's code and trained weights are [MIT licensed](LICENSE). Source datasets retain their own licences; see the [data guide](docs/data.md) for attribution.
