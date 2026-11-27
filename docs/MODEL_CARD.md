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
---

# Franok 0.6.0

Franok is an experimental English–Turkish language model by Yunus Emre Vurgun. Its 48,472,816 parameters were trained from random initialization. It has no base model and uses no distilled weights. Teacher-written dialogues are part of the training data.

[Browser chat](https://franok.yunusemrevurgun.com/) · [Ubuntu installer](https://franok.yunusemrevurgun.com/downloads/ubuntu) · [Source on GitHub](https://github.com/yunusemrejr/Franok)

## Files

Model files are in [releases/v0.6.0/](https://huggingface.co/yunusemrejr/Franok/tree/main/releases/v0.6.0). Use the tokenizer and tensor manifest from the same release as the weights. Each tensor manifest records the configuration, tensor layout, file length and SHA-256.

| Files | Use |
| --- | --- |
| `model.q4`, `model-q4.json` | 34.85 MB weights; the browser default |
| `model.q8`, `model-q8.json` | Higher-precision quantized weights; the Ubuntu app default |
| `model.f32`, `model-f32.json` | Float32 export and its tensor layout |
| `tokenizer.json` | English–Turkish byte-level BPE tokenizer, shared across formats |
| `LICENSE` | MIT licence for the model weights |

The Ubuntu app is available as `franok_0.6.0_amd64.deb` on [GitHub Releases](https://github.com/yunusemrejr/Franok/releases/tag/v0.6.0). Earlier weights and adapters are available at the [0.3](https://huggingface.co/yunusemrejr/Franok/tree/v0.3.0) and [0.4](https://huggingface.co/yunusemrejr/Franok/tree/v0.4.0) revisions.

## Architecture

The decoder has width 512 and 12 layers in the pattern `G G G S` repeated three times. Each layer uses a SwiGLU feed-forward block with hidden width 1,408. The 16,384-entry vocabulary uses the same embedding matrix for token inputs and output scores.

- **Gated delta (G):** four heads of width 128, a causal convolution of width four, and a fixed-size recurrent state per head.
- **Sliding-window attention (S):** a 512-token window, eight query heads and two key/value heads of width 64, RMS normalization of queries and keys (QK-RMSNorm), and rotary position embeddings (RoPE).
- **Echo:** in layer 7 (the eighth layer), Echo finds up to two exact matches for each suffix length from one to four tokens, taking the most recent first. Each match contributes the value from the position immediately after it. A learned null slot lets Echo assign weight to no match. It searches the most recent 262,144 positions of the session.

Only Echo's per-position key and value store grows with session length, up to its cap. Attention work per token stops growing once the 512-token window is full. See the [architecture guide](https://github.com/yunusemrejr/Franok/blob/main/docs/architecture.md) for the equations and state layout.

## Training and tokenizer

Pretraining ran for 190 minutes on one Google Colab A100 80 GB GPU at about 222,000 tokens per second. The 4.22-billion-token corpus drew from 16 pinned sources and was about 52% English and 48% Turkish. Training used bfloat16, Muon for eligible weight matrices and AdamW for the other parameters, with a warmup–stable–decay schedule tied to the time budget. Chat fine-tuning trained on assistant tokens only.

The byte-level BPE tokenizer was fitted to a sample of the training sources. The table reports mean UTF-8 bytes per token on held-out text; higher values mean fewer tokens for the same text.

| Text | 16,384 entries | 8,192 entries |
| --- | ---: | ---: |
| English | 3.63 | 3.26 |
| Turkish | 3.92 | 3.49 |
| Code | 3.64 | 3.37 |
| Chat | 3.95 | 3.52 |

See [training objectives and reproduction commands](https://github.com/yunusemrejr/Franok/blob/main/docs/training.md) and the [data guide](https://github.com/yunusemrejr/Franok/blob/main/docs/data.md) for source revisions and splits.

## Inference

The C runtime compiles to WebAssembly SIMD and relaxed SIMD. It uses int8 activations and Q4 or Q8 weights in groups of 32. With cross-origin isolation, up to four threads share memory and split the matrix work with bit-identical results. Without isolation, the runtime uses one thread. Prompt prefill processes blocks of 16 tokens. A follow-up that extends the live state or a saved snapshot processes only new tokens. If neither can be reused, the runtime replays the prompt.

`TODO(number: final decode/prefill tok/s with trained Q4; random-weight Chrome test on Ryzen 5 7530U: about 400 decode and 1,100 prefill with four threads, about 160 decode with one thread; Franok 0.5 in Node: about 150 decode with one thread)`

The browser and Ubuntu chat search earlier turns in the current conversation. Search starts with word matches; **Search by meaning across English and Turkish** combines word matches with similarity scores from a separate encoder. This ranks turns for the search interface, independently of the language model and its Echo layer.

## Evaluation and limitations

| Measurement | Franok 0.6.0 |
| --- | --- |
| Reading comprehension | `TODO(number: Belebele accuracy in English and Turkish)` |
| Extractive question answering | `TODO(number: XQuAD exact match and F1 in English and Turkish)` |
| Language modelling | `TODO(number: held-out bits per byte in English and Turkish)` |
| Conversation | `TODO(number: blind-judge wins against Franok 0.5 and LFM2-350M in English and Turkish)` |
| Recall | `TODO(number: long-session recall with Echo enabled and disabled)` |
| Validation | `TODO(number: final held-out validation loss for pretraining and assistant-token fine-tuning)` |

A matching Echo suffix gives the model access to an earlier value; it does not guarantee that the reply repeats it or answers correctly. Verify important answers independently. The [Franok 0.5 evaluation](https://github.com/yunusemrejr/Franok/blob/main/docs/evaluation/v5/final.md) reports results for that version.

## Licence and attribution

The code and trained weights are MIT licensed. Datasets retain their upstream licences. Training includes [Marul-SFT-TR by Ahmet Karakuş (Marul AI)](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) and selected dialogues from Franok's 0.5 archive. That archive includes dialogues written by [Gemma 4 26B](https://huggingface.co/google/gemma-4-26B-A4B-it) and [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it). The [data guide](https://github.com/yunusemrejr/Franok/blob/main/docs/data.md) lists the upstream dataset authors, licences and pinned sources.
