# Franok 0.7 results

Franok 0.7 has 48,892,700 parameters (48.9M). The 48,472,816-parameter 0.6 network is unchanged and frozen inside it. Plan runs within the language model's forward pass; Sense runs separately without the model's layers. Both are stored in the same weights file. The 16,384-piece BPE tokenizer and Echo Memory are unchanged; the tokenizer SHA-256 is `bdc66c797e968a50e03be57cb4dafd5043c3237f817594d60bbd641b9c8b27b3`.

| Part | Parameters | Output |
|---|---:|---|
| 0.6 network (frozen) | 48,472,816 | logits, Echo Memory |
| Plan | 353,322 | five per-reply heads and Pick |
| Sense | 66,562 | 96-value meaning vector, English/Turkish scores |
| Total | 48,892,700 | `franok-echo-v2` export |

A 0.6 configuration read with `plan_layer=-1` and `sense_width=0` reproduces the 0.6 parameter names and logits exactly, so the base result is unchanged wherever the new circuits are off.

## Training

Plan training keeps the 0.6 weights fixed and updates only `plan.*`. Each row is a chat conversation; intent, decision, format, length and tone are labelled at assistant positions, and Pick is labelled at user positions. Before each of layers 9–12, the network adds `B_l · p`, where `p` is the detached 38 probabilities from all five heads. A locked key replaces only its head's segment with a one-hot vector. During training, with probability 0.2 (`--gold-mix`), the format and length segments use gold one-hot labels. The loss combines the five head losses, the Pick loss and the language-model loss.

The released run used full steering on one Colab T4 in float16 with scaled gradients: 8,060 rows of 2,048 tokens (68,224 conversations), the last 512 rows held out, 353 optimizer steps over 23,134,208 tokens in 35.1 minutes. The weights released are those of step 353, the best held-out score of the run. Training losses at step 350, the last one logged: language model 1.5062, decision 0.1162, intent 0.2242.

Sense was trained separately against the frozen 0.6 embedding on SQuAD, parallel and Tatoeba text: 766,253 distinct texts, 3,000 steps, batch 128, seed 66033, four threads. The report is [sense.json](sense.json).

| Step | Best step | Batch | Seed | Threads | Time (s) | NLL start → best | Top-1 start → best |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,000 | 2,700 | 128 | 66,033 | 4 | 32.36 | 4.8069 → 0.4573 | 825 → 4,625 of 5,120 |

## Plan evaluation

`training/seventh/train.py` evaluates the held-out rows and writes [plan-eval.json](plan-eval.json). For each head it reports the labelled count, accuracy, per-class recall and the confusion matrix (rows true, columns predicted); the loss is the mean negative log-likelihood of the gold class. Labels come from rules applied to the training conversations, so accuracy here means agreement with those rules on conversations the circuits never saw.

| Head | Classes | Labelled | Accuracy | Loss (nats) |
|---|---:|---:|---:|---:|
| intent | 12 | 4,584 | 92.2% | 0.2292 |
| decision | 10 | 7,525 | 96.2% | 0.1140 |
| format | 6 | 7,171 | 87.1% | 0.3448 |
| length | 4 | 7,171 | 78.5% | 0.4965 |
| tone | 6 | 352 | 88.6% | 0.4035 |
| Pick | 4 | 456,658 | 98.6% | not recorded |

The app acts on a decision other than `answer` only when its probability is at least 0.6. At that threshold:

| Decision | Held-out cases | Precision | Recall | Predicted |
|---|---:|---:|---:|---:|
| compute | 338 | 100.0% | 99.7% | 337 |
| recall | 541 | 93.9% | 68.8% | 396 |
| clarify | 36 | none predicted | 0.0% | 0 |
| decline | 42 | 75.0% | 7.1% | 4 |
| language | 215 | 97.6% | 94.9% | 209 |
| chart | 508 | 99.8% | 100.0% | 509 |
| design | 425 | 99.8% | 99.1% | 422 |
| convert | 388 | 99.7% | 98.7% | 384 |
| timer | 276 | 99.3% | 100.0% | 278 |

| Pick tag | Labelled tokens | Recall |
|---|---:|---:|
| none | 434,474 | 99.5% |
| label | 6,573 | 78.7% |
| value | 12,184 | 88.4% |
| topic | 3,427 | 51.9% |

Weakest class of each head: intent `identity` 25.0% of 8; decision `clarify` 0.0% of 36; format `steps` 12.4% of 121; length `long` 60.4% of 1,158; tone `warm` 84.6% of 78.

| Language-model loss on held-out reply tokens | Tokens | Loss (nats) |
|---|---:|---:|
| Steering on | 327,991 | 1.5042 |
| Steering off | 327,991 | 1.5709 |

Steering lowers the loss of the frozen network, so the release ships with it on.

An end-to-end check in a browser, with the packaged worker and the released Q8 weights, sent ten requests. The calculator, two charts (one asked in English, one in Turkish), a poster, a converter and a timer were chosen and built; three plain questions were answered in text; a message written in French was answered in text instead of getting the language notice.

## Conversation

The blind-judge comparison used in 0.6 was not rerun for 0.7: it needs google/gemma-4-31B-it in FP8, which does not fit the T4 this release was trained on. The 0.6 totals describe the same frozen network without steering: RUBRIC 29/50 and 19/22, SENSIBLE 35/50 and 19/22, keywords 9/14 and 6/6 on `tests/v5_conversations.json` and `tests/v5_user_conversations.json`. They are not a measurement of 0.7.

## Reading and recall

The reading and recall suites were not rerun for 0.7 either. For the 0.6 network they gave Belebele 31/120 in English and 34/120 in Turkish, XQuAD F1 8.1% and 11.0%, exact needle recall 0/24 at each of 1k, 4k, 16k and 64k tokens, and 1.137 and 1.049 bits per byte. Steering changes the output distribution, so these are a reference and not a 0.7 result.

## Sense

Sense reads token ids 16 and above (the first 160 per message) from the frozen 0.6 embedding, weights them by a learned salience, and returns a 96-value vector and two language logits. The language score counts only texts that were not seen during training. Short texts are one to five words.

| Language set | Correct / total | Percent |
|---|---:|---:|
| English | 9,841 / 9,868 | 99.73% |
| Turkish | 9,381 / 9,398 | 99.82% |
| Overall | 19,222 / 19,266 | 99.77% |
| Short English | 1,823 / 1,825 | 99.89% |
| Short Turkish | 3,461 / 3,467 | 99.83% |
| Short overall | 5,284 / 5,292 | 99.85% |

Retrieval uses the paired XQuAD and Belebele passages from `tests/transfer_ids.json` in eight suites: each language against same-language passages and against the other language's passages. There are 736 queries. Hybrid ranking adds the meaning dot product, 0.6 times the normalised lexical weight and an exact-match bonus for a short literal name or an alphanumeric identifier. Meaning-only ranking uses the dot product; lexical-only ranking uses the same lexical weights without the vector. The table reports top-1 hits.

| Suite | Queries | Hybrid top-1 | Meaning top-1 | Lexical top-1 |
|---|---:|---:|---:|---:|
| xquad-en-same | 64 | 59 | 49 | 59 |
| xquad-en-cross | 64 | 47 | 37 | 23 |
| xquad-tr-same | 64 | 56 | 41 | 55 |
| xquad-tr-cross | 64 | 46 | 39 | 27 |
| belebele-en-same | 120 | 95 | 62 | 104 |
| belebele-en-cross | 120 | 51 | 42 | 28 |
| belebele-tr-same | 120 | 82 | 63 | 74 |
| belebele-tr-cross | 120 | 50 | 42 | 30 |
| Total | 736 | 486 (66.03%) | 375 (50.95%) | 400 (54.35%) |

## WASM and exports

Node WASM with relaxed SIMD on an AMD Ryzen 5 7530U, tokens per second, best 64-token window. The machine was running other work during the measurement (the load average is in the last column), so these are lower bounds.

| Threads | Format | Decode at 32 | Decode at 1k | Prefill | Load average |
|---:|---|---:|---:|---:|---:|
| 4 | Q4 | 192.7 | 139.7 | 479 | 24.6 |
| 4 | Q8 | 163.4 | 186.1 | 484 | 23.3 |
| 1 | Q4 | 77.7 | 54.0 | 248 | 19.9 |
| 1 | Q8 | 56.2 | 47.1 | 150 | 20.4 |

Franok 0.6 measured 434.4 tokens/s (Q4, four threads, position 32) on the same machine when it was idle. 0.7 adds four 38 → 512 projections per generated token, so the difference above is the load and not the circuits.

| Export | Bytes | SHA-256 |
|---|---:|---|
| `model.q4` | 36,531,360 | `4b95c3d04cc9debe3ca1b728a5bf0de53b62b06d6a3a11907f38ef1fea9a7232` |
| `model.q8` | 56,519,840 | `490182ec02f64dba347ecc79f25668e603160c5d9d33ecfa38fc478165f853c9` |
| `model.f32` | 195,570,848 | `8cf0ca66e15f3203a07ffdeff4f5f8ea3eedce90a1ba253ec62bca31fe038535` |

## Limits

Plan and Pick are scored against rule-made labels, so a high score means the circuits learned the rules, not that the rules are always right. `clarify` and `decline` are rare in the data and the decision head almost never chooses them. Pick finds values more reliably than labels and topics; when a chart or design cannot be built from the tags, the app falls back to a written reply. The conversation, reading and recall suites were not rerun for 0.7. Verify important answers independently.

## Reproduction

```
nice -n 10 .venv/bin/python -m training.seventh.train --data DATA --init RUN --out OUT --minutes 45
nice -n 10 .venv/bin/python -m tools.sixth_eval --run RUN --out OUT --part all
```

Sense training and its report are produced by `training/seventh/sense.py`; the released run is [sense.json](sense.json).
