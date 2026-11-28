# Franok 0.6 results

Franok 0.6 has 48,472,816 parameters (48.5M), width 512 and 12 layers: three repetitions of three Gated DeltaNet layers and one sliding-window attention layer with a 512-token window. Echo Memory at layer 7 matches suffixes of orders 1–4, takes two matches per order and has a 262,144-position cap. Its 16,384-piece BPE tokenizer has SHA-256 `bdc66c797e968a50e03be57cb4dafd5043c3237f817594d60bbd641b9c8b27b3`.

## Training

Pretraining used one A100 80 GB, Muon and AdamW, and a warmup–stable–decay schedule. The [manifest](../../../work/v6/run/data6-manifest.json) records 16 sources and 3,780,301,737 corpus train tokens. The run processed 2,325,741,568 tokens in 4,436 steps and 180.13 minutes, about 221,000 tokens/s. Final held-out mean loss was 2.0827 nats.

| Source | Held-out loss, nats |
|---|---:|
| fineweb-edu | 2.997 |
| cosmopedia | 2.158 |
| wiki-en | 2.658 |
| finemath | 2.218 |
| python-code | 1.070 |
| stories-en | 1.586 |
| smol-smoltalk | 1.784 |
| everyday-en | 1.358 |
| fineweb-tr | 2.861 |
| wiki-tr | 2.216 |
| stories-tr | 1.629 |
| everyday-tr | 1.270 |
| marul | 2.430 |
| turkish-chat-v3 | 2.620 |
| turkish-chat-max | 2.230 |
| openorca-tr | 2.237 |

The [SFT manifest](../../../work/v6/run/sft-manifest.json) records 134,769 selected conversations per language, filtered for contamination against held-out tests.

| Stage | Sequence | Rows | Steps | Tokens | Minutes | Loss |
|---|---:|---:|---:|---:|---:|---:|
| Short SFT | 2,048 | 41,489 | 258 | 135,266,304 | 12.02 | 1.794 → 1.170 |
| Long-session SFT | 8,192 | 13,417 | 124 | 65,011,712 | 6.04 | 1.166 |

The released FP32 checkpoint has SHA-256 `0b214b562dbd717bfb1ba38e12d91592de4e4ce1cee0455aecd1f6adcf3fac34`.

## Conversation

A blind judge, google/gemma-4-31B-it at revision `842da3794eaa0b77d5f08bae87a17459d91ff475`, ran in FP8 with seed 0. RUBRIC measures whether a reply meets the case requirement; SENSIBLE measures coherence, relevance and language. Keyword scores apply only to turns with keyword criteria. A judge can be wrong, and these are small test sets.

`tests/v5_conversations.json` has 24 cases and 50 turns. [Judge verdicts](judge-v5.json) · [Franok 0.6 transcripts](franok06-v5-conversations.json)

| System | RUBRIC EN / 25 | TR / 25 | SENSIBLE EN / 25 | TR / 25 | Keyword EN / 7 | TR / 7 |
|---|---:|---:|---:|---:|---:|---:|
| Franok 0.6 | 14 | 15 | 16 | 19 | 3 | 6 |
| Franok 0.5 | 7 | 7 | 11 | 14 | 3 | 3 |
| LFM2-350M | 10 | 0 | 13 | 0 | 2 | 0 |

RUBRIC totals are 29/50, 14/50 and 10/50; SENSIBLE totals are 35/50, 25/50 and 13/50; keyword totals are 9/14, 6/14 and 2/14 respectively.

`tests/v5_user_conversations.json` has 10 cases and 22 turns. [Judge verdicts](judge-user.json) · [Franok 0.6 transcripts](franok06-user-conversations.json)

| System | RUBRIC EN / 11 | TR / 11 | SENSIBLE EN / 11 | TR / 11 | Keyword EN / 3 | TR / 3 |
|---|---:|---:|---:|---:|---:|---:|
| Franok 0.6 | 9 | 10 | 9 | 10 | 3 | 3 |
| Franok 0.5 | 6 | 5 | 7 | 5 | 2 | 1 |
| LFM2-350M | 5 | 0 | 8 | 0 | 1 | 0 |

RUBRIC totals are 19/22, 11/22 and 5/22; SENSIBLE totals are 19/22, 12/22 and 8/22; keyword totals are 6/6, 3/6 and 1/6 respectively.

## Reading and recall

On [Belebele](belebele.json), Franok answered 31/120 English questions (25.8%) and 34/120 Turkish questions (28.3%) correctly, near the 25% random chance for four choices. On [XQuAD](xquad.json), with 64 questions per language, English exact match was 0.0% and F1 8.1%; Turkish exact match was 3.1% and F1 11.0%.

On 128 identical held-out English and Turkish passages from the 0.6 validation split, lower [bits per byte](bpb-v6-vs-v5.json) is better.

| System | EN | EN web | EN stories | TR | TR web | TR stories |
|---|---:|---:|---:|---:|---:|---:|
| Franok 0.6 | 1.137 | 1.239 | 1.010 | 1.049 | 1.215 | 0.874 |
| Franok 0.5 | 1.326 | 1.462 | 1.156 | 1.249 | 1.474 | 1.012 |

In [long-session needle recall](recall.json), `tests/recall_cases.json` returned 0/24 exact per language at each of 1k, 4k, 16k and 64k with Echo on or off. Franok 0.5 also returned 0/24 at 1k. Echo provides access to matching earlier values; these results do not show reliable recall.

## WASM and exports

Node WASM with relaxed SIMD on an AMD Ryzen 5 7530U measured the following tokens per second. Decode was measured at the stated positions.

| Threads | Format | Decode 32 | Decode 1k | Decode 20k | Prefill |
|---|---|---:|---:|---:|---:|
| 4 | Q4 | 434.4 | 382.7 | 413.2 | 953 |
| 4 | Q8 | 295.0 | 290.3 | 282.7 | 847 |
| 1 | Q4 | 174.6 | 168.5 | 164.9 | 550 |
| 1 | Q8 | 122.5 | 120.4 | 125.1 | 430 |

The best four-thread Q4 decode result at position 32 was 451.0 tokens/s. Q4 snapshots measured 4.61 MB at 1k and 14.38 MB at 20k. These are Node measurements on this machine, not browser guarantees.

| Export | Bytes | SHA-256 |
|---|---:|---|
| `model.q4` | 34,851,792 (34.9 MB) | `86bdac100c9339cba1099687aeb0f88c035c363a8d503569eafabeef331bacbc` |
| `model.q8` | 54,840,272 (54.8 MB) | `90af65f950e3c098811bee4838f8ff210cf245b6660cb757175a8f58ffaa891a` |
| `model.f32` | 193,891,280 (193.9 MB) | `c3fa645654107f5ef6a12886beb66f740be61459db26689210646ee7cbde20fb` |

## Limits

The conversation tests are small and a judge can make mistakes. Better conversation scores do not establish reliable factual knowledge or reasoning. Reading comprehension was near chance on Belebele, XQuAD scores were low, and exact needle recall failed at every tested length. Verify important answers independently.
