---
license: mit
language:
- en
- tr
pipeline_tag: text-generation
tags:
- from-scratch
- custom-architecture
- webassembly
datasets:
- HuggingFaceFW/fineweb-edu
- HuggingFaceTB/smollm-corpus
- wikimedia/wikipedia
- HuggingFaceTB/finemath
- bigcode/self-oss-instruct-sc2-exec-filter-50k
- roneneldan/TinyStories
- HuggingFaceTB/smol-smoltalk
- HuggingFaceTB/everyday-conversations-llama3.1-2k
- epfml/FineWeb2-HQ
- esat-krky/TinyStories_Turkish
- SoAp9035/everyday-conversations-tur
- MarulAI/Marul-SFT-TR
- serhatkagans/turkish-chat-sft-v3
- cisimcik/turkish-chat-max-25k
- malhajar/OpenOrca-tr
- rajpurkar/squad_v2
- sentence-transformers/parallel-sentences
- HuggingFaceTB/cosmopedia
- ise-uiuc/Magicoder-Evol-Instruct-110K
- meta-math/MetaMathQA
- microsoft/orca-math-word-problems-200k
- AI-MO/NuminaMath-CoT
- openai/gsm8k
- rajpurkar/squad
- mandarjoshi/trivia_qa
---

<img src="https://huggingface.co/yunusemrejr/Franok/resolve/main/releases/v0.7.0/source/web/franok.svg" alt="Franok logo" width="72">

# Franok 2.0.0

Franok is an experimental English–Turkish language model by Yunus Emre Vurgun. It runs on your device in a browser or as an Ubuntu app. Version 2.0.0 ships two models with 49,179,685 parameters each: **Franok 2**, the default, for everyday conversation, and **Franok 2 Logic**, trained further on logic, algebra, calculus, computer-science puzzles, short factual answers and explanations at the level you ask for. Both are a 12-layer Echo backbone with **Helm**, a decision stream that reads the question inside the forward pass and steers the reply, and **Sense**, which reads a message before the pass. The language network began at random initialization in 0.6; Franok uses no external base model and no distilled weights. Teacher-written dialogues are part of the training data.

[Browser chat](https://franok.yunusemrevurgun.com/) · [Ubuntu installer](https://franok.yunusemrevurgun.com/downloads/ubuntu) · [Source on GitHub](https://github.com/yunusemrejr/Franok)

## Files

Each model has its own folder in [releases/v2.0.0/](https://huggingface.co/yunusemrejr/Franok/tree/main/releases/v2.0.0): `v2` for Franok 2 and `v2-logic` for Franok 2 Logic. Use the tokenizer and tensor manifest from the same folder as the weights. Each tensor manifest records the configuration, tensor layout, file length and SHA-256 in the `franok-echo-v4` export format.

| Files in each folder | Use |
| --- | --- |
| `model.q4`, `model-q4.json` | 37.7 MB (37,679,312 bytes); the browser default |
| `model.q8`, `model-q8.json` | 57.7 MB (57,667,792 bytes); more precise, larger download |
| `model.f16`, `model-f16.json` | 98.4 MB (98,359,616 bytes); full precision, selectable in the Ubuntu app |
| `tokenizer.json` | English–Turkish byte-level BPE tokenizer, shared across formats and both models |
| `LICENSE` | MIT licence for the model weights |

Both trained models have these sizes. F16 stores every tensor as an IEEE half-precision float; the 32-bit master is a training artifact and is not published. Q8 and Q4 quantize the backbone matrices in groups of 32 values; Helm and Sense tensors stay float32. SHA-256 of each weight file:

| Folder | File | SHA-256 |
| --- | --- | --- |
| `v2` | `model.q4` | ca13448ef5b4cb569eb471f84d8b6ca696fec98fe9c946e2d41f22518e22e059 |
| `v2` | `model.q8` | 24475560be24bb499967bbfc51454bcb052d490b3cad199c88903fa039c1f974 |
| `v2` | `model.f16` | 1dec4487bda1475636fe65facc9bd4cb2df0b60b11bcf85ebc7f1c973c836bc6 |
| `v2-logic` | `model.q4` | a8fbe4b26f5efb11350c8e714f49349d071775466802d99daac1ce263b161da5 |
| `v2-logic` | `model.q8` | 4138fa50ce2d510c65f66824424a8c8e8ea0d3dc4d529531372dd5aeb9643814 |
| `v2-logic` | `model.f16` | d50d4156f369238e27e61df92c23d61be91919bac3f5c6ae1c9cb0f26e5f79b7 |

The browser loads Q4 first. The Ubuntu app is available as `franok_2.0.0_amd64.deb` on [GitHub Releases](https://github.com/yunusemrejr/Franok/releases/tag/v2.0.0), can switch each model between Q4, Q8 and F16, and can load either model. Earlier weights are available at the [0.3](https://huggingface.co/yunusemrejr/Franok/tree/v0.3.0), [0.4](https://huggingface.co/yunusemrejr/Franok/tree/v0.4.0), [0.6](https://huggingface.co/yunusemrejr/Franok/tree/v0.6.0), [0.7](https://huggingface.co/yunusemrejr/Franok/tree/v0.7.0) and [0.8](https://huggingface.co/yunusemrejr/Franok/tree/v0.8.0) revisions. The [2.0.0 release notes](https://github.com/yunusemrejr/Franok/blob/v2.0.0/docs/releases/2.0.0.md) list what changed and what was measured.

## Franok 2.2

Version 2.2 keeps both 2.0 models' weights byte for byte. Thread is a separate 3.57-million-parameter network trained on Colab to read the conversation and steer replies. It works with Franok 0.8, Franok 2 and Franok 2 Logic, which share a 16,384-token tokenizer. The browser and Ubuntu apps also handle follow-ups, topic changes and rework requests with or without Thread. Thread's `thread.json` and `thread.bin` total about 3.9 MB and are available under `releases/v2.2.0/thread/` on Hugging Face and ModelScope.

On 152 graded turns in 64 held-out conversations, Franok 2 passes 92 with the 2.1 app layer, 93 with the 2.2 layer alone and 92 with Thread; Franok 2 Logic passes 90, 88 and 96, and Franok 0.8 passes 95, 94 and 97. Thread reads the act of 79.4% of 2,704 held-out training windows correctly and tags carried tokens with F1 0.49. The single-turn `eval/app` result is unchanged from 2.1: 123/180 for Franok 2 and 126/180 for Franok 2 Logic. Creative rewrites remain weak, and the models' underlying knowledge is unchanged. See the [2.2.0 release notes](https://github.com/yunusemrejr/Franok/blob/main/docs/releases/2.2.0.md) and [Thread guide](https://github.com/yunusemrejr/Franok/blob/main/docs/thread.md).

## How it works

Franok writes one token, a small piece of text, at a time and feeds each one back in to predict the next: an autoregressive, decoder-only model. Its 16,384-entry byte-level BPE vocabulary was fitted on English and Turkish together, and many Turkish words split along their suffixes (`Evlerimizden` → `Ev · ler · imiz · den`). Each token becomes 512 numbers, and twelve layers refine them. Every layer first gathers information from earlier tokens with one of three kinds of memory, then transforms it with a SwiGLU feed-forward network of hidden width 1,408. The output scores reuse the input embedding matrix (tied embeddings).

| Layer | 1–3 | 4 | 5–7 | 8 | 9–11 | 12 |
| --- | --- | --- | --- | --- | --- | --- |
| Memory | Delta | Window | Delta | Window + Echo | Delta | Window |
| Helm | — | — | — | reads | steered | steered |

- **Sliding window: the last page, word for word.** Sliding-window attention over the latest 1,024 tokens, with eight query heads sharing two key/value heads of width 64 (grouped-query attention), RMS-normalized queries and keys (QK-RMSNorm) and rotary position embeddings (RoPE). Work per token stops growing once the window is full. The first 16 tokens of a session (`sink_tokens=16`) stay pinned outside the ring at their original positions, so the opening of a session never falls out of the window.
- **Delta memory: a running summary.** Gated DeltaNet layers keep four 128 × 128 matrices each. For every token the state decays, then stores the difference between the new value and what it already returned for that key (the gated delta rule). A causal convolution of width four sharpens the inputs. The state never grows; old details blur.
- **Echo: what followed last time.** In layer 8, Echo finds up to two earlier exact matches for each suffix of one to four tokens, most recent first, within the last 262,144 positions. Each match contributes the value of the token right after it, and a learned null slot lets Echo ignore all of them. Transformers often learn this copy pattern implicitly as induction heads; Echo builds it in as exact matching.

Only Echo's per-position key and value store grows with session length, up to its cap. Franok 0.8 added Vault, a landmark memory over long sessions, and a bank of four rank-16 LoRA adapters; Franok 2 removes both. Neither fit under the 100,000,000-byte ceiling for a full-precision weights file, two of the adapters were gated to zero in 0.8, and the supervised fine-tuning of 2.0 covers the third's work. The [architecture guide](https://github.com/yunusemrejr/Franok/blob/main/docs/architecture.md) explains each part in plain words, then gives the equations and state layout, and the [format specification](https://github.com/yunusemrejr/Franok/blob/main/docs/spec/franok-echo-v4.md) describes the weights file.

### Helm: decide before writing

At the ASSISTANT marker, the position whose output predicts the first reply token, Helm reads two things: the residual after layer 8 at the marker, and the running mean of the residuals over the user's message. A 1,024 → 256 projection combines them, and seven small classifiers read the result:

| Head | Classes |
| --- | --- |
| Intent | chat, identity, fact, explain, howto, math, code, write, transform, advice, recall, other |
| Decision | answer, compute, recall, clarify, decline, language, chart, design, convert, timer |
| Format | line, paragraph, steps, list, code, value |
| Length | brief, short, medium, long |
| Tone | warm, cool, earth, night, vivid, soft |
| Level | simple, standard, technical |
| Reasoning | direct, stepwise |

A mode head also reads the residual at every reply token and predicts whether the token it is about to write is prose, code, maths or a list. The seven distributions (43 numbers) and the four mode probabilities form a 47-number register, held for the reply and zero outside it. Before each of layers 9–12 the network adds a learned 47 → 512 projection of the register, and inside each of those layers it scales every feed-forward hidden unit by `1 + tanh(G r)`, a factor between 0 and 2 that is exactly 1 when the gate map outputs zero. The register is detached, so the reply loss does not bend the heads; they learn only from their own labels, while the steering and gate maps learn from the reply loss. A locked key replaces only its head's segment with a one-hot vector. With `steering=False`, the register stays out of the upper layers, which is the control Helm is measured against.

The app reads the decision: compute, language, chart, design, convert and timer go to deterministic helpers; answer, recall, clarify and decline are written by the model. A widget decision whose confidence is below `0.45` falls back to prose, so a wrong tag cannot force a chart or a timer. Format, length, level, reasoning and mode can be locked by hand for one reply.

### Pick: label the message

At every position, a 512 → 4 classifier tags the token as none, label, value or topic. A label names a data item or unit, a value is part of a number, and a topic names the subject of a requested design or the title of a chart. The runtime keeps tags for tokens after the latest USER marker, up to 1,024; a new USER marker resets the tags. At the reply boundary, the worker returns the tags to the app for its helpers. Pick does not feed the register.

### Sense: read before the pass

Sense runs no transformer layers. It weighs each of the message's first 160 tokens with a learned salience value, pools their embeddings into 512 numbers, and projects them to a normalized 96-number meaning vector. A second linear head averages the same embeddings and returns English and Turkish probabilities. The vector ranks earlier turns for search; the language head picks the reply language and notices a request for a language other than English or Turkish. Sense shares the token embedding but does not touch a chat session.

## Training and tokenizer

The base started random in 0.6. Training showed the model text and asked it to predict every next token; the cross-entropy loss measured its surprise, and the optimizer adjusted the weights to reduce it. Pretraining ran for 180.13 minutes on one A100 80 GB GPU at about 221,000 tokens per second, processing 2.33 billion tokens of a 3.78-billion-token corpus from 16 sources, weighted 52% English and 48% Turkish. Training used bfloat16, Muon for eligible weight matrices and AdamW for the other parameters, with a warmup–stable–decay schedule tied to the time budget. Supervised fine-tuning (SFT) then trained on conversations, scoring only the assistant's tokens. Versions 0.7 and 0.8 added Plan, Pick, Sense, Vault and the adapters on top of that base.

Franok 2 and Franok 2 Logic both start from the 0.8.0 weights, converted into the `franok-echo-v4` layout: the converter keeps the backbone and Sense, moves Plan's trunk, heads and Pick head into Helm, drops Vault and the adapters, starts the new heads small and every gate at zero, and refuses to write a checkpoint whose logits differ from the stripped 0.8 network by more than 1e-3. Training then runs in stages.

1. **Continued pretraining** on educational web text, textbook-style synthetic text, FineMath, code, Wikipedia and Turkish web text and chat, at half the 0.6 learning rates. The run used 1,709,703,168 tokens in 3,261 steps over 200 minutes on one A100. The time cap stopped it short of the 2.4 billion-token nominal budget; the mean held-out loss fell from 2.572 to 2.068 (15 sources).
2. **Franok 2 SFT**, with 10,195 rows of 2,048 tokens (20.8 million tokens) of public chat, teacher and generated decision rows, for two epochs (316 steps). The loss is the reply cross-entropy plus 0.1 times the sum of nine head losses (seven turn heads, mode, Pick). For a share of replies that falls from 30% to zero by 70% of the run, the register is made from the gold labels instead of the heads' own output. Held-out reply loss is 1.5069 with the register on and 1.5172 off.
3. **Franok 2 Logic**, from the Franok 2 weights: one epoch of SFT on 10,914 rows (22.3 million tokens) of checked step-by-step solutions to generated puzzles, whose answers a separate checker recomputes, MetaMathQA, orca-math, NuminaMath-CoT, code and Turkish chat, plus explanations at three levels, contrasts between confusable concepts, clarifying questions, refusals and short factual answers written by [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) from checked material. Held-out reply loss is 1.0494 with the register on and 1.0567 off.
4. **Sense and export.** Sense is retrained on each model's final embedding table before export: hybrid top-1 retrieval finds 493 of 736 queries on both models (minimum 440).

A control run repeats stage 2 with `--no-steer`, which keeps the register out of the network; for evaluation its steering and gate tensors are zeroed. Helm stays in because the steered model passes 61 of 200 against 53 for the control. Every set is checked against the held-out evaluation prompts before use.

The byte-level BPE tokenizer was fitted to a sample of the training sources. The table reports mean UTF-8 bytes per token on held-out text; higher values mean fewer tokens for the same text.

| Text | 16,384 entries | 8,192 entries |
| --- | ---: | ---: |
| English | 3.63 | 3.26 |
| Turkish | 3.92 | 3.49 |
| Code | 3.64 | 3.37 |
| Chat | 3.95 | 3.52 |

See [training objectives and reproduction commands](https://github.com/yunusemrejr/Franok/blob/main/docs/training.md) and the [data guide](https://github.com/yunusemrejr/Franok/blob/main/docs/data.md) for source revisions and splits.

## Inference

The C runtime compiles to WebAssembly SIMD and relaxed SIMD. It uses int8 activations and Q4 or Q8 weights in groups of 32; F16 files are widened to float32 when they load and run the same kernels. With cross-origin isolation, up to four threads share memory and split the matrix work with bit-identical results. Without isolation, the runtime uses one thread. Prompt prefill processes blocks of 16 tokens. A follow-up that extends the live state or a saved snapshot processes only new tokens. If neither can be reused, the runtime replays the prompt. Snapshots hold the Helm sum, register and Pick tags, and have format version 2.

Franok 2 in Node WASM with relaxed SIMD on an AMD Ryzen 5 7530U, tokens per second at decode position 32. One thread: Q4 prefill 496 and decode 179, Q8 prefill 377 and decode 125, F16 prefill 140 and decode 84. Four threads: Q4 prefill 657 and decode 404, Q8 prefill 590 and decode 257. The threaded benchmark covers Q4 and Q8. Earlier measurements on an AMD Ryzen 5 7530U, Node WASM with relaxed SIMD: Franok 0.6 Q4 decode at 434.4 tokens/s on four threads when the machine was idle, and Franok 0.8 Q4 at about 60–84 tokens/s with Vault and the adapter bank running. See the [0.6 evaluation](https://github.com/yunusemrejr/Franok/blob/main/docs/evaluation/v6/final.md) for Q8 and longer prefixes.

The sampling controls live in the C runtime, compiled into the WASM binaries: a DRY suffix repetition penalty over suffixes of 2 to 32 tokens, a cycle guard for 2 to 8-token loops with a 3× stutter guard, Mirostat-v2 adaptive surprise with Min-P and Top-P, and entropy sharpening that pulls toward the argmax below `H < 0.7`.

The browser and Ubuntu app search earlier turns in the current conversation. Search starts with word matches; **Search by meaning across English and Turkish** combines them with similarity scores from Sense. The vectors come from the same weights file without running the transformer layers or touching the chat session.

## Evaluation and limitations

The evaluation suite in [`eval/v2`](https://github.com/yunusemrejr/Franok/tree/main/eval/v2) has 200 prompts, 168 in English and 32 in Turkish, graded by rule, by test or by rubric at temperature 0 with at most 160 new tokens: factual questions, question understanding, tool decisions, code, creative writing, style pairs at two levels, and 76 logic prompts in algebra, calculus, puzzles, computer science and trivia.

| Model and format | Passed, of 200 | False tool triggers |
| --- | ---: | ---: |
| Franok 0.8.0, Q4 | 47 (23.5%) | 17 of 176 |
| Franok 2, Q4 / Q8 / F16 | 61 (30.5%) / 62 (31.0%) / 61 (30.5%) | 0 / 1 / 1 of 188 |
| Franok 2 Logic, Q4 / Q8 / F16 | 67 (33.5%) / 70 (35.0%) / 71 (35.5%) | 0 / 1 / 0 of 188 |

Per-category scores, the Turkish split, the logic-focus subset, reply loss with the register on and off, and the accuracy of each of the nine heads are in the [2.0.0 release notes](https://github.com/yunusemrejr/Franok/blob/v2.0.0/docs/releases/2.0.0.md#measured). The largest logit difference between the PyTorch model and the WASM engine is 1.2e-5 in F16; Q8 (0.30) and Q4 (2.31) add their quantization error.

A wrong Helm decision can send a message to the wrong helper, and a decision is a probability, not a guarantee. Without Vault, recall of a detail from far back in a long session relies on Echo's exact matches and the 1,024-token window. Reading comprehension was near chance on the 0.6 base, and exact needle recall failed there. In the evaluation, factual answers were often wrong (4 of 24 for Franok 2 Q4), algebra passed 1 of 16, 15.0% of Franok 2 replies reached the 160-token limit and 21.0% fell into repetition loops. Verify important answers independently.

Earlier measurements, on the 0.6 base that 0.7 kept frozen:

| Measurement | Franok 0.6.0 |
| --- | --- |
| Reading comprehension | Belebele: EN 25.8% (31/120), TR 28.3% (34/120); four-choice chance is 25% |
| Extractive question answering | XQuAD: EN 0.0% exact / 8.1% F1, TR 3.1% exact / 11.0% F1 |
| Language modelling | EN 1.137, TR 1.049 bits per byte |
| Conversation | Blind-judge RUBRIC on 50 turns: 29/50; Franok 0.5 14/50; LFM2-350M 10/50 |
| Recall | 0/24 exact per language at each tested length, with Echo on and off |

Circuits of 0.7, which Helm continues: Plan decision 96.2% and intent 92.2%, Pick values 88.4%, labels 78.7% and topics 51.9%, Sense language guess 99.77% (19,222/19,266) and top-1 retrieval 486/736 on XQuAD and Belebele pairs. Methods and the full results are in the [0.6 evaluation](https://github.com/yunusemrejr/Franok/blob/main/docs/evaluation/v6/final.md) and the [0.7 report](https://github.com/yunusemrejr/Franok/blob/main/docs/evaluation/v7/final.md).

## Licence and attribution

The code and trained weights are MIT licensed. Datasets retain their upstream licences. Training includes [Marul-SFT-TR by Ahmet Karakuş (Marul AI)](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) and selected dialogues from Franok's 0.5 archive. That archive includes dialogues written by [Gemma 4 26B](https://huggingface.co/google/gemma-4-26B-A4B-it) and [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it). Franok 2 and Franok 2 Logic also train on replies written by [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache 2.0). Sense training used English SQuAD 2.0, the Turkish SQuAD set distributed by TULAP, Tatoeba English–Turkish pairs and OpenOrca-TR. The [data guide](https://github.com/yunusemrejr/Franok/blob/main/docs/data.md) lists the upstream dataset authors, licences and pinned sources.
