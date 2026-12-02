<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg">
  <img src="docs/assets/wordmark.svg" alt="Franok" width="240">
</picture>

Franok is a language model small enough to run inside a browser tab: 48.9 million parameters, English and Turkish, trained from random weights, with its own tokenizer, trainer and WebAssembly runtime. Nothing you type leaves your device.

It decides how to answer before it writes the first word, and shows you the decision. Ask for a sum and an exact calculator answers; give it numbers and it draws a chart; ask for a poster and it lays one out; ask how long and it starts a timer. The deciding, and the reading of your words and numbers, happen inside the network.

[Open Franok in your browser](https://franok.yunusemrevurgun.com) · [Ubuntu app](https://franok.yunusemrevurgun.com/downloads/ubuntu) · [Weights on Hugging Face](https://huggingface.co/yunusemrejr/Franok)

![Franok answering a question, with its plan beside the reply](docs/assets/screen-chat.png)
![A chart Franok drew from the numbers in a message](docs/assets/screen-made.png)

## What's new in 0.7

Three circuits now live in the same weights file as the language model and run in the same pass.

- **Plan** reads the network's state at the moment a reply starts and settles five things: intent, decision, and the shape, size and tone of the reply. Its answer is written back into the last four layers, so the layers that write know what was decided.
- **Pick** tags every word of your message as a label, a value, a topic or nothing. Charts, conversions, timers and designs are built from those tags, so a chart only ever shows numbers you typed.
- **Sense** turns a text into 96 numbers that stand for its meaning, without running a single layer. Search inside a session uses it to find a turn by meaning, in either language.

The interface shows all of it. Beside each reply sits a blot: a figure printed from the plan's probabilities, one ink per head, with the intent and the decision in words under it. Open it to read every head with its probability. Under the message box, the shape and size the model chose are filled with their ink; press another and your choice, in black, replaces the model's before the reply is written. The mark at the top of this page is the blot Franok printed for its own name.

The base network is Franok 0.6, frozen. It is a small model: it gets facts wrong and loses the thread in long answers. 0.7 changes what it does with a request. What it knows is unchanged.

## Try it

Open the [browser app](https://franok.yunusemrevurgun.com), install the [Ubuntu .deb](https://franok.yunusemrevurgun.com/downloads/ubuntu), or get the [weights](https://huggingface.co/yunusemrejr/Franok). The browser downloads the weights before the first reply. See the [deployment guide](docs/deployment.md) for source installation and release files.

## How it works

A 16,384-token byte-pair tokenizer turns text into tokens. Twelve layers of width 512 use gated DeltaNet memory, sliding-window attention and Echo recall to predict the next token. The layer sequence is `GGGSGGGSGGGS`.

```text
message ── tokens ──┬── Sense: meaning vector and language
                   └── blocks 0–7 ──┬── Pick: token labels
                                    ├── Plan: intent, decision, shape, size, tone
                                    └── steering register ── blocks 8–11 ── reply
```

Plan reads the residual stream after block 7 as the reply starts. Its five heads classify intent, decision, shape, size and tone, and write a steering register into the upper four blocks. Pick marks message tokens as label, value, topic or none. Sense produces a 96-number meaning vector and a language guess from token embeddings. See the [architecture guide](docs/architecture.md) for the equations.

## Measured results

| Measure | Result |
| --- | --- |
| 0.6 blind-judge conversation passes | 29 of 50 turns; 0.5: 14; LFM2-350M: 10 |
| 0.6 long-session needle recall | 0/24 exact per language at each tested length, with Echo on and off |
| 0.7 hybrid search recall@1, XQuAD and Belebele | 486/736 queries; 0.6 search model: 469/736 |
| 0.7 Sense held-out language guess | 99.77% |
| 0.7 Plan head accuracy | intent 92.2%, decision 96.2%, shape 87.1%, size 78.5%, tone 88.6% |
| 0.7 Pick accuracy | 98.6% of message tokens; values 88.4%, labels 78.7%, topics 51.9% |
| 0.7 language-model loss, steering on / off | 1.5042 / 1.5709 nats |
| 0.7 runtime speed | Q4 decode at 192.7 tokens/s and prefill at 479 tokens/s on four threads (Node WASM with relaxed SIMD, AMD Ryzen 5 7530U) while the machine was busy with other work, so a lower bound; 0.6 measured 434.4 tokens/s on the same machine when idle |

The blind judged comparison was not rerun for 0.7: no A100 was available. The base model's knowledge and reasoning are unchanged. The [0.6 report](docs/evaluation/v6/final.md) describes the earlier tests; the [0.7 report](docs/evaluation/v7/final.md) records circuit evaluation, runtime parity and speed.

## Limits

Franok is a small model: it gets facts wrong and can lose the thread in long answers. Charts need numbers in the message. Designs are typographic layouts from six art directions, not generated images. Meaning search can miss relevant turns. It writes English and Turkish only: a message that names another language, or is written in another script, gets a note saying so, and German or French text is read as English and answered poorly.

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
