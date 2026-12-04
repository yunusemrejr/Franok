<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg">
  <img src="docs/assets/wordmark.svg" alt="Franok" width="240">
</picture>

Franok is a language model small enough to run inside a browser tab: 54.1 million parameters, English and Turkish, built from the ground up with its own architecture, tokenizer, trainer and freestanding C/WebAssembly SIMD runtime. Nothing you type leaves your device.

It decides how to answer before it writes the first word, and shows you the decision. Ask for a sum and an exact calculator answers; give it numbers and it draws a chart; ask for a poster and it lays one out; ask how long and it starts a timer. The deciding, and the reading of your words and numbers, happen inside the network.

[Open Franok in your browser](https://franok.yunusemrevurgun.com) · [Ubuntu app](https://franok.yunusemrevurgun.com/downloads/ubuntu) · [Weights on Hugging Face](https://huggingface.co/yunusemrejr/Franok)

![Franok answering a question, with its plan beside the reply](docs/assets/screen-chat.png)
![A chart Franok drew from the numbers in a message](docs/assets/screen-made.png)

## What's new in 0.8

Franok 0.8 upgrades the language model, long-session memory, and the freestanding C/WASM binary itself (`franok-echo-v3`, 54,106,292 total parameters):

- **Attention Sinks + widened 1,024-token window** keep system instructions pinned permanently across long sessions.
- **Vault Episodic Landmark Memory** (`1.18M` params on layers 3, 7, 11) adds position-invariant (NoPE) coarse-to-fine chunk-gist + exact-token cross-attention persisted across v3 snapshots.
- **Plan-Routed Multi-LoRA Bank** (`4.03M` params, 4 rank-16 adapters: `general`, `reason`, `memory`, `turkish`) blends active adapters dynamically per turn inside `runtime/echo.c` via exact `sum_k w_k B_k(A_k x)`.
- **In-Binary Controlling ML Algorithms** compiled straight into `runtime/echo.c`: DRY suffix repetition penalty, 2–8 token cycle & stutter guard, Mirostat-v2 adaptive surprise + Min-P + entropy-gated sharpening, and Pick/Plan confidence gating.
- **Continued Long-Context Pretraining, Grounded EN+TR SFT, and Eval-Gated Multi-LoRA**: Stage A disjoint 2K needle recall `0.50` (up from `0/24` in 0.7.0), Stage B SFT `val_loss 0.8748`, `reason` LoRA `0.7117 → 0.4690`, running at `60–84 tok/s` in Q4 WASM (`51 MB`) on laptop CPU. See [0.8.0 release notes](docs/releases/0.8.0.md) and [0.8 specification](docs/spec/0.8.md).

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
