# Franok 0.6 training data

Pretraining reads a mix of English and Turkish text, with some code and dialogue. Supervised fine-tuning (SFT) reads complete conversations and learns only from assistant replies. The tokenizer is fitted separately, on a stratified sample of the pretraining sources.

## Pretraining sources

The shares and licence labels below come from the pinned `work/v6/data/sources.json` ledger. The ledger records the repository revision and selected files for each source. These are input weights, not measured shares of tokens seen by the trainer. [Source preparation](../training/sixth/sources.py) uses the pinned dataset card or tag for the licence, which can differ from the fallback label in the code.

| Source | Language | Material | Input share | Upstream licence |
| --- | --- | --- | ---: | --- |
| `HuggingFaceFW/fineweb-edu` | English | Educational web text, 10BT sample | 28% | ODC-BY |
| `HuggingFaceTB/smollm-corpus` | English | Cosmopedia v2 | 7% | ODC-BY |
| `wikimedia/wikipedia` | English | 2023-11-01 snapshot | 5% | CC BY-SA 3.0, GFDL |
| `HuggingFaceTB/finemath` | English | FineMath 4+ | 4% | ODC-BY |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | English | Python code and instructions | 4% | ODC-BY |
| `roneneldan/TinyStories` | English | Short stories | 2% | CDLA-Sharing 1.0 |
| `HuggingFaceTB/smol-smoltalk` | English | Dialogue | 1.6% | Apache 2.0 |
| `HuggingFaceTB/everyday-conversations-llama3.1-2k` | English | Everyday dialogue | 0.4% | Apache 2.0 |
| `epfml/FineWeb2-HQ` | Turkish | Turkish web text (`tur_Latn`) | 30% | ODC-BY |
| `wikimedia/wikipedia` | Turkish | 2023-11-01 snapshot | 8% | CC BY-SA 3.0, GFDL |
| `esat-krky/TinyStories_Turkish` | Turkish | Short stories | 3% | CDLA-Sharing 1.0 |
| `SoAp9035/everyday-conversations-tur` | Turkish | Everyday dialogue | 0.5% | Apache 2.0 |
| `MarulAI/Marul-SFT-TR` | Turkish | Dialogue | 2% | Apache 2.0 |
| `serhatkagans/turkish-chat-sft-v3` | Turkish | Dialogue | 1% | Apache 2.0 |
| `cisimcik/turkish-chat-max-25k` | Turkish | Dialogue; explicit non-Turkish language modes are excluded | 1% | Apache 2.0 |
| `malhajar/OpenOrca-tr` | Turkish | Translated question and response fields | 2.5% | MIT |
| **Total** | **52% English, 48% Turkish** | | **100%** | |

English dialogue accounts for 2% of the full mixture and Turkish dialogue for 7%. The loader brings in only complete, alternating user/assistant pairs, drops the upstream system message, and rejects rows marked for thinking or tools, or messages containing tool calls. It supplies its own language-specific system prompt. The source files can contain synthetic text; starting from random model weights does not imply that the text itself was all human-written.

[Pretraining preparation](../training/sixth/prepare.py) checks lengths and uses a 128-bit BLAKE2b content digest to deduplicate within each source and assign whole records to train or validation. Validation uses 1% of hash buckets by default, with a higher threshold to target a minimum of two million validation tokens for sources whose train quota is at least 200 million tokens. Each source is read until its train quota (1.2 × input share × corpus goal) and validation minimum are met, or its pinned files run out. The outputs are per-source little-endian uint16 token streams and an atomically updated manifest. [The trainer](training.md#pretraining) adjusts the input weights for source size.

Prepared pretraining corpus: 3,780,301,737 train tokens across 16 sources. See the [manifest](../work/v6/run/data6-manifest.json) and [evaluation](evaluation/v6/final.md).

## Tokenizer

The [tokenizer trainer](../training/sixth/tokenizer.py) fits byte-level BPE from scratch and writes Hugging Face `tokenizers` JSON. It starts with all 256 byte values. It does not normalize text or add a leading space. The regex isolates word runs including combining marks, individual numeric characters, punctuation runs, and whitespace; the byte-level stage does not split a second time. Python and the browser use the same rule:

```text
 ?[\p{L}\p{M}]+| ?\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+
```

IDs 0–15 are reserved: `PAD=0`, `BOS=1`, `END=2`, `USER=3`, `ASSISTANT=4`, `EN=5`, `TR=6`, `SYSTEM=7`; 8–15 are unused. Text encoding cannot produce these IDs by spelling the markers literally. Text decoding skips all reserved IDs.

Both vocabulary sizes were fitted on the same training sample and measured on the same held-out text within each stratum. The preparation script holds out samples by content hash and measures raw UTF-8 bytes per encoded token. Values are from `work/v6/data/tokenizer-metrics.json`, rounded to three decimals. Higher means the same text took fewer tokens.

| Held-out text | 16,384 pieces | 8,192 pieces |
| --- | ---: | ---: |
| English | 3.626 | 3.260 |
| Turkish | 3.921 | 3.491 |
| Code | 3.637 | 3.373 |
| Chat | 3.953 | 3.522 |

## Supervised conversations

[The SFT builder](../training/sixth/sft.py) combines the training split of the filtered 0.5 dialogue archive (`data/conversations2.jsonl` inside the tarball) with the public chat sources above. It rejects invalid turns, reasoning tags, and model or provider identity claims, with an exception for trusted legacy Franok identity rows. Replies may contain short code blocks, but not Markdown headings, tables, emoji, or unclosed fences. Fenced blocks allow at most 12 interior lines. Reply limits are 120 whitespace-separated words in English and 100 in Turkish.

The builder checks user prompts against the repository's held-out conversations. For prompts with fewer than six content terms it checks normalized exact matches; for longer prompts it checks six-gram overlap and content-word Jaccard similarity of at least 0.3. It deduplicates whole conversations by content digest across the combined inputs and rejects those over 2,048 encoded tokens. It selects equal numbers of English and Turkish conversations, preferring eligible legacy rows and filling from public rows. The [training guide](training.md#short-and-long-supervised-rows) describes how these examples are packed.

SFT selected 134,769 conversations per language, filtered for contamination against held-out tests. The short and long sets have 41,489 and 13,417 packed rows respectively. See the [manifest](../work/v6/run/sft-manifest.json) and [evaluation](evaluation/v6/final.md).
