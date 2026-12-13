---
license: mit
language:
- en
- tr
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

Franok-1 is an experimental English and Turkish language model for local use. Version 2.9.0 includes the instruction adapter in the native, GGUF and browser weights. The model can invent facts and lose track of corrections. Check answers against the original source.

## Run locally

Open [Franok](https://franok.yunusemrevurgun.com/) in a WebGPU browser or install the [Ubuntu app](https://franok.yunusemrevurgun.com/downloads/ubuntu). Select Franok-1. **Auto** can use local sources, **Sources only** searches without free generation and **Model only** uses the decoder directly.

For llama.cpp, download the Q4_K_M file and run the following command.

```sh
llama-cli -m Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf -c 16384 -ctk q8_0 -ctv q8_0 -cnv
```

For native PyTorch, use the [Franok repository](https://github.com/yunusemrejr/Franok) and download `native_hf/` into `work/franok1/out/`. Run `python3 franok/franok1_cli.py --backend native --model-only` from the repository root. The custom architecture uses the project's model loader.

## Choose the right files

- `native_hf/` contains the merged BF16 checkpoint, configuration and tokenizer.
- The GGUF contains the unrolled 16-layer backbone. Stock llama.cpp does not use the native multi-token prediction or uncertainty heads.
- `webgpu/manifest.json` describes nine Q4 shards. The browser needs no separate adapter. The legacy Polish layer belongs to the original model and should not be combined with these weights.
- `continuation/2.9.0/native_hf/` is the unmerged language checkpoint. Only use the delta in `adapters/2.9.0/` with this exact base. Applying it to the root checkpoint would apply it twice.
- `runtime/2.9.0/` contains optional app tools for conversation lookup, passage reading, dictionaries and local facts. Those features run separately from the decoder.

## Architecture and training

Eight physical layers form a 16-layer sequence. A four-layer core runs three times between two entry and two exit layers. The model uses Mamba-2, multi-query attention, one shared expert and one of four routed experts per layer. It has 256,264,861 unique parameters and 215,871,480 active parameter evaluations per token. The 16,384-entry tokenizer shares the input and output embedding table.

Franok-1 started from the project's own [original weights](https://huggingface.co/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct/tree/f1befe27b16686d689bbb5709af2d6271649a653). The [bilingual continuation](https://github.com/yunusemrejr/Franok/blob/main/docs/franok-1-continuation.md) added 159,989,760 English and Turkish training tokens. Instruction tuning then covered 154,038 conversations, including 62,449 with multiple turns. The trainer processed 88,848,877 input tokens, of which 25,247,295 contributed to the answer loss. The longest training example had 8,800 input tokens.

Rank-32 adapters trained 36 projections in the attention, Mamba-2 and shared expert layers. The adapters and uncertainty head had 3,062,337 trainable parameters in total. At the final update, 6,926 of 6,926, answer loss on 2,076 validation examples reached 2.4957, down from 3.6009. This checkpoint had the lowest validation loss.

Instruction data includes OpenAssistant, Aya, GSM8K, ROPES, SmolTalk, Turkish Chat Max 25K and synthetic Franok examples. Source revisions, licenses, attribution, filters and split hashes are in `adapters/2.9.0/sources.json`. The ARC data served as an overlap filter and evaluation set. The filter cannot rule out all contamination.

## Evaluation and limits

The [bilingual evaluation](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/continuation.py) uses 160 held-out prompts, with 55 answerable questions per language and 50 unanswerable questions. In the paired test, the model scores the same reference answer with its own question and a different one. The generation test uses greedy decoding with a 28-token limit. An expected phrase can appear inside an incorrect answer. The [science sample](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/ARC.md) uses 96 fixed four-choice questions. All three tests bypass app retrieval and decoding guards.

| Native checkpoint | Original | 2.9.0 |
|---|---:|---:|
| English answer loss, lower is better | 5.164 | 4.133 |
| Turkish answer loss, lower is better | 9.546 | 4.010 |
| English answers preferred with the correct question | 34/55 | 40/55 |
| Turkish answers preferred with the correct question | 27/55 | 41/55 |
| Exact answers from greedy generation | 0/110 | 0/110 |
| Expected answer anywhere in the reply | 0/110 | 2/110 |
| ARC-Easy, length-normalized | 30/96 | 30/96 |
| ARC-Easy, question removed | 31/96 | 33/96 |
| Exact code recalled from a conversation | 0/24 | 0/24 |
| Code supplied when none was current | 0/24 | 9/24 |

The [history test](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/long_chat.py) uses 48 English and Turkish conversations with 4, 48 or 160 distracting exchanges. The decoder reproduced none of the 24 active codes. It supplied a code in nine cases where none was current. A 16,384-token window does not guarantee recall. For messages that matter, use **Sources only** in the app and follow the link back to the original text.

At a threshold of 0.5, the separate uncertainty head flagged 0 of 110 answerable questions as missing information and missed 50 of 50 unanswerable ones. These are classifier errors. The measurements above used no automatic refusal bias, and that bias remains off by default.

## Local performance

On an AMD Ryzen 5 7530U with four CPU threads, `llama-bench` averaged 446.5 prompt tokens per second on a 128-token prompt and 123.4 generated tokens per second on a 64-token generation test across three repetitions. These are short GGUF benchmarks. Chat latency also depends on context length, device load and the app’s source checks.

## SHA-256

| File | Digest |
|---|---|
| Q4_K_M GGUF | `d6fd43c0381faf148342f0591de67194341cea06bfcb4082f98de90aab5da858` |
| Merged native weights | `38a06aba89fd61c1eb57769e37eb9206a178b368946575bb60f86dc3316a1f43` |
| Adapter | `609ea39554187bcdf66d4f3e87990aef2403c07444d53c9cc9a990e27a444d51` |
| Unmerged base | `2611a290ed1efb2e996a58f5405132b48c00f22ec627310513a37177d2c3a668` |

The model and code use the MIT license. [Dictionary licenses](https://github.com/yunusemrejr/Franok/blob/main/docs/lexicons.md) and dataset terms apply separately. [Hugging Face](https://huggingface.co/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct) · [ModelScope](https://www.modelscope.ai/models/yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct)
