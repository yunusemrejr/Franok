<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg">
  <img src="docs/assets/wordmark.svg" alt="Franok" width="240">
</picture>

Franok is a language model small enough to run inside a browser tab: 49.2 million parameters, English and Turkish, built from the ground up with its own architecture, tokenizer, trainer and freestanding C/WebAssembly SIMD runtime. Nothing you type leaves your device.

It decides how to answer before it writes the first word, and shows you the decision: the intent, the format and length of the reply, how much background you need, and whether to show worked steps. Ask for a sum and an exact calculator answers; give it numbers and it draws a chart; ask for a poster and it lays one out; ask how long and it starts a timer. The deciding, and the reading of your words and numbers, happen inside the network.

[Open Franok in your browser](https://franok.yunusemrevurgun.com) · [Ubuntu app](https://franok.yunusemrevurgun.com/downloads/ubuntu) · [Weights on Hugging Face](https://huggingface.co/yunusemrejr/Franok)

![Franok answering a question, with its plan beside the reply](docs/assets/screen-chat.png)
![A chart Franok drew from the numbers in a message](docs/assets/screen-made.png)

## Franok 2.0

Version 2.0 ships two models, each with 49,179,685 parameters, in the `franok-echo-v4` format:

- **Franok 2** is the default: everyday conversation, writing, code and the helpers, in English and Turkish.
- **Franok 2 Logic** is trained further on logic puzzles, algebra, calculus, computer science, short factual answers and explanations at the level you ask for: simple, standard or technical.

Pick the model in the app, in the browser at [franok.yunusemrevurgun.com](https://franok.yunusemrevurgun.com) or in the Ubuntu app. The browser loads the Q4 file first (37.7 MB). The Ubuntu app can switch each model between Q4, Q8 (57.7 MB) and F16 (98.4 MB), the full-precision release.

- **Helm replaces Plan.** Seven heads read the question after block 7 and steer blocks 8–11: intent, decision, format, length, tone, and two new ones, level and reasoning. A mode head follows every reply token as prose, code, maths or a list. Helm is trained together with the backbone instead of sitting on a frozen network.
- **Vault and the LoRA bank from 0.8 are removed.** They did not fit under the 100 MB limit for a full-precision file, and supervised fine-tuning covers what they did. The backbone, the 1,024-token window with attention sinks, Echo, and the sampling controls in the C runtime stay.
- **Each model is trained from the 0.8 weights** on more educational text, maths, code and Turkish, then on conversations with labels for Helm. Franok 2 Logic adds one epoch of checked logic and maths rows. See the [2.0.0 release notes](docs/releases/2.0.0.md), the [`franok-echo-v4` specification](docs/spec/franok-echo-v4.md) and the [training guide](docs/training.md).

## Try it

Open the [browser app](https://franok.yunusemrevurgun.com), install the [Ubuntu .deb](https://franok.yunusemrevurgun.com/downloads/ubuntu), or get the [weights](https://huggingface.co/yunusemrejr/Franok). The browser downloads the Q4 weights of the chosen model before the first reply. See the [deployment guide](docs/deployment.md) for source installation and release files.

## How it works

A 16,384-token byte-pair tokenizer turns text into tokens. Twelve layers of width 512 use gated DeltaNet memory, sliding-window attention over 1,024 tokens and Echo recall to predict the next token. The layer sequence is `GGGSGGGSGGGS`.

```text
message ── tokens ──┬── Sense: meaning vector and language
                   └── blocks 0–7 ──┬── Pick: token labels
                                    ├── Helm: seven turn heads, mode
                                    └── steering register ── blocks 8–11 ── reply
```

Helm reads the residual stream after block 7 as the reply starts. Its seven heads classify intent, decision, format, length, tone, level and reasoning; a mode head classifies each reply token. Together they write a 47-number steering register into the upper four blocks, where it is added to the residual and scales the feed-forward units. Pick marks message tokens as label, value, topic or none. Sense produces a 96-number meaning vector and a language guess from token embeddings. See the [architecture guide](docs/architecture.md) for the equations.

## Measured results

The evaluation suite in [`eval/v2`](eval/v2) has 200 prompts in English and Turkish: factual questions, question understanding, tool decisions, code, creative writing, style pairs and 76 logic prompts.

| Model | Passed, of 200 | False tool triggers |
| --- | ---: | ---: |
| Franok 0.8.0, Q4 | 47 (23.5%) | 17 of 176 |
| Franok 2, Q4 | 61 (30.5%) | 0 of 188 |
| Franok 2, Q8 | 62 (31.0%) | 1 of 188 |
| Franok 2, F16 | 61 (30.5%) | 1 of 188 |
| Franok 2 Logic, Q4 | 67 (33.5%) | 0 of 188 |
| Franok 2 Logic, Q8 | TODO(measure) | TODO(measure) |
| Franok 2 Logic, F16 | TODO(measure) | TODO(measure) |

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

Franok is a small model: it gets facts wrong and can lose the thread in long answers. Without Vault, details from far back in a long session survive only through Echo's exact matches and the 1,024-token window. Charts need numbers in the message. Designs are typographic layouts from six art directions, not generated images. Meaning search can miss relevant turns. On the evaluation, 21.0% of Franok 2 Q4 replies fell into repetition loops and 15.0% reached the 160-token limit. It writes English and Turkish only: a message that names another language, or is written in another script, gets a note saying so, and German or French text is read as English and answered poorly.

## Build and test

Build the SIMD runtime with `bash runtime/build.sh`. From the repository root, run the focused tests:

```sh
node tests/make.mjs
python -m tests.seventh_data
python -m tests.seventh_makers
python tests/browser.py
```

Read the [training guide](docs/training.md), [data sources and licences](docs/data.md), [model card](docs/MODEL_CARD.md) and [deployment guide](docs/deployment.md).

## Licence

Franok's code and trained weights are [MIT licensed](LICENSE). Source datasets retain their own licences; see the [data guide](docs/data.md) for attribution.
