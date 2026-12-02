# How Franok 0.7 works

Franok is a 48.9-million-parameter English–Turkish language model that runs in a browser or the Ubuntu app. Version 0.7 keeps the 0.6 network and its released weights unchanged and adds two small circuits inside the same weights file. **Plan** decides how to reply, inside the forward pass. **Sense** reads a message before the pass and returns its language and a meaning vector. The first half of this guide explains each part in plain words and names the technical term beside it. The [technical reference](#technical-reference) gives the equations, shapes and runtime contracts.

## The short version

```mermaid
flowchart LR
  M["Message"] --> T["Tokens: IDs from a 16,384-piece vocabulary"]
  T --> SE["Sense: embedding table only, no layers; language and meaning vector"]
  T --> L["12 layers: 512 numbers per token"]
  L --> PL["Plan after layer 8 at the ASSISTANT marker: five distributions"]
  PL -->|"38-number register steers layers 9–12"| L
  L --> S["One probability per vocabulary entry"]
  S --> N["Sample the next token"]
  N -->|"append and repeat"| T
```

Franok writes one small piece of text, a **token**, at a time, and feeds each one back in to predict the next. That makes it an **autoregressive, decoder-only language model**.

**Text becomes numbered pieces.** A **byte-level BPE tokenizer** cuts text into pieces from a fixed **vocabulary** of 16,384 entries, fitted on Franok's own English and Turkish training sample. Many Turkish words split along their suffixes: `Evlerimizden çıktık.` ("We left our houses.") becomes `Ev · ler · imiz · den · çık · tık · .`. Every digit is its own token. Each token ID looks up 512 learned numbers, its **embedding**. Version 0.7 uses the same tokenizer and the same reserved IDs as 0.6.

**Twelve layers refine those numbers.** In every layer a **mixer** first gathers information from earlier tokens, then a **SwiGLU feed-forward network** transforms the result using knowledge stored in its weights. The mixers come in a repeating pattern of three kinds of memory:

| Layer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Mixer | Delta | Delta | Delta | Window | Delta | Delta | Delta | Window + Echo | Delta | Delta | Delta | Window |

- **Sliding window: the last page, word for word.** Three layers use **attention**, the core mechanism of the transformer, to weigh each of the latest 512 tokens directly. Anything older drops out of this **sliding window**, so the work per token stops growing.
- **Delta memory: a running summary.** Nine **gated DeltaNet** layers keep a fixed-size summary, four 128 × 128 matrices per layer. For each token the summary fades a little, then stores a correction: the difference between what it already recalled for that token and what the token brings. This is the **delta rule**. The summary never grows, so updating it costs the same deep in a long session as at the start, but old details blur.
- **Echo: what followed last time.** In layer 8, **Echo** checks whether the last one to four tokens appeared earlier in the session, up to 262,144 positions back. For each match it reads the token that came right after and offers it as evidence. After `locker 4729`, a later `locker` points Echo to `4`, the token that followed; on the next step `locker 4` points to `7`. The model learns how far to trust each match and can ignore all of them through a learned **null slot**. Transformers often learn this copy pattern on their own, in what researchers call [induction heads](https://arxiv.org/abs/2209.11895); Echo builds it in as exact matching.

## The two 0.7 circuits

The 0.6 network answers "what token comes next?" It has no single place that says what kind of reply the message asks for. Version 0.7 adds that in the same forward pass, with two circuits whose parameters are stored beside the 0.6 weights.

**Sense reads the message before the pass.** Sense turns a message into one 96-number **meaning vector**. It starts from the embedding rows of the message's tokens, gives each vocabulary entry a learned importance, and takes a weighted average of those rows. A linear map then produces the 96 numbers, scaled to unit length. A second output takes the plain average of the same embeddings and returns two probabilities, one for English and one for Turkish. No transformer layer runs for Sense: it reads the released embedding table directly. The app uses the meaning vector to rank earlier turns by meaning as well as by words, and the probabilities to label a message's language. When a call passes no usable token (only reserved IDs, or an empty string), Sense returns a zero vector and (0.5, 0.5).

**Plan decides how to reply.** Plan runs at the **ASSISTANT** marker, the position whose output predicts the first reply token. It reads two things: the 512-number residual at that marker, and the running mean of the 512-number residuals over the current user message. From them it produces five short distributions:

| Head | Classes | What it says |
|---|---|---|
| intent | 12 | chat, identity, fact, explain, howto, math, code, write, transform, advice, recall, other |
| decision | 10 | answer, compute, recall, clarify, decline, language, chart, design, convert, timer |
| format | 6 | line, paragraph, steps, list, code, value |
| length | 4 | brief (≤16 reply tokens), short (17–48), medium (49–112), long (>112) |
| tone | 6 | warm, cool, earth, night, vivid, soft (the colour mood of a requested design) |

The five distributions are concatenated into 38 probabilities, the **register**. Before each of layers 9–12, the detached register passes through a learned 38 → 512 matrix and the result is added to that layer's input. A locked key replaces only that head's segment with a one-hot vector. The matrices start at zero, so before training a 0.7 model computes exactly the 0.6 logits. The Plan training stage changes only Plan parameters, including these matrices, while the 0.6 weights stay frozen. Sense was trained separately against the frozen embedding table. The register is held from the ASSISTANT marker through the reply and becomes zero again at the reply's END token.

**Pick tags the words the app needs.** At every position, from the same residual, a four-way **Pick** head labels the token as `none`, `label`, `value` or `topic`. `label` is a data label or a unit (`March`, `kg`), `value` a number token, and `topic` the subject of a requested design or the title of a chart. Pick does not feed the register or the steering. The browser worker keeps the tag of every token after the last user marker (up to 1,024 tokens) and passes the list to the app, which uses it to build chart rows, a design subject and conversion operands.

**The app acts on the decision.** The network's top decision class selects what happens after the marker:

| Decision | What the app does | Code |
|---|---|---|
| answer, recall, clarify, decline | Generate a text reply; a `clarify` top class can hold generation and ask the user instead | `web/app.mjs`, `web/worker.mjs` |
| compute | Evaluate the expression exactly with rational arithmetic, not floating point | `web/calculator.mjs` |
| language | Show that Franok answers in English and Turkish and ask the user to choose one beside the message box | `web/language.mjs` |
| chart, design, convert, timer | Build an interactive result from the Pick tags and the tone head | `web/make.mjs` |

The makers draw bar, line and donut charts and tables (at most 24 rows), posters, cards and banners in the six tones, unit conversions, and countdown timers (at most 359,999 seconds). They render on the device and can save a standalone HTML file. The user can lock any Plan head before sending; a locked head replaces its segment of the register with a one-hot class, and the app still shows the model's own probabilities.

**Choosing the next token.** After layer 12, the final numbers are compared with every row of the same embedding table (**tied embeddings**), giving one score per vocabulary entry. A **softmax** turns the scores into probabilities. The app draws one token, with **temperature** and **top-p** controlling how adventurous the draw is.

**Running on your device.** A C runtime compiled to **WebAssembly SIMD** runs the model in the browser or the Ubuntu app, on up to four threads where the page allows it. **Q4 quantization** stores each group of 32 weights as 4-bit integers with one shared scale; in 0.6 that put the browser download at 34.9 MB. The Plan and Sense tensors are small and stay in 32-bit floats in every export format. A **state snapshot** saves a conversation's memory, including the Plan running mean and register; Sense needs no session state. When a follow-up extends a saved or live state, only the new message is processed; otherwise the prompt is replayed. Download sizes for 0.7: Q4 36.5 MB, Q8 56.5 MB, F32 195.6 MB; the hashes are in the [0.7 report](evaluation/v7/final.md).

## How it was trained

All 0.6 weights started random; Franok has no base model. Training shows the model real text and asks it to predict every next token. The **loss** (cross-entropy, in nats) measures how surprised it was; **backpropagation** computes how to change each weight to reduce it, and the **optimizer** applies the change. Version 0.7 changes none of the 0.6 weights: it converts the released 0.6 export, freezes the network, and trains only the new Plan, Pick and Sense parameters. The [training guide](training.md) gives the objectives, sampling and commands, and the [data guide](data.md) lists every source, licence and synthetic family.

| Stage | What the model practised | Scale |
|---|---|---|
| Tokenizer (0.6) | Splitting English, Turkish, code and chat into 16,384 pieces | A stratified sample of the training sources |
| Pretraining (0.6) | Predicting the next token of web text, encyclopedia articles, stories, math, Python and dialogue from 16 open sources, weighted 52% English and 48% Turkish | 2.33 billion tokens, 4,436 steps, 180.13 minutes on one A100 80 GB |
| Conversation tuning, SFT (0.6) | Writing the assistant's turns; the loss counts only assistant tokens | 135 million tokens, 2,048-token rows, 12 minutes |
| Long-session tuning (0.6) | Answering from turns outside the 512-token window; every fifth session asks again for a locker number given at the start | 65 million tokens, 8,192-token sessions, 6 minutes |
| Plan and Pick (0.7) | Choosing intent, decision, format, length and tone at the assistant marker, tagging the words the app reuses, and learning how much the register should steer the layers above | Weak labels on public chat plus synthetic requests; 2,048-token rows; 0.6 weights frozen |
| Sense (0.7) | Placing an English and a Turkish message with the same meaning near each other, and telling the two languages apart | 766,253 distinct texts, 3,000 steps, 32.4 seconds on four CPU threads |
| Export | Rounding the weights for devices | 0.6: Q4 34.9 MB, Q8 54.8 MB, F32 193.9 MB; 0.7: Q4 36.5 MB, Q8 56.5 MB, F32 195.6 MB |

**Supervised fine-tuning (SFT)** used 134,769 conversations per language, filtered to remove overlap with the held-out test conversations. Some dialogues were written by larger open models (Gemma 4 26B and 31B); Franok learned from that text, not from their weights. The **Muon** optimizer updates the hidden weight matrices with an approximately orthogonalized momentum step; **AdamW** handles embeddings, norms and the remaining parameters. Both follow a **warmup–stable–decay** learning-rate schedule tied to the wall-clock budget.

## What is different about Franok

- **Built from zero.** Its own tokenizer, randomly initialized weights, trainer and WebAssembly runtime; no pretrained model underneath.
- **Decisions live in the network.** Plan is a set of linear heads inside the forward pass, not a separate classifier or router, and it steers generation from the same weights file. With the steering matrices at zero, 0.7 reproduces 0.6 exactly.
- **Abilities beyond chat.** The app turns a decision and the Pick tags into an exact calculation, a chart, a poster or card, a unit conversion or a timer, on the device.
- **Meaning search without a second model.** Sense reuses the released embedding table, so ranking earlier turns by meaning costs 66,562 parameters instead of a separate embedding model.
- **Steady cost per token.** Once the window fills, the sliding-window cache and the delta state have fixed size. Only Echo's key/value store grows, capped at 262,144 positions. Plan adds a fixed 512-number sum, a counter, a 38-number register and at most 1,024 Pick tags per session.
- **Exact recall built in.** Echo looks up exact repeats across the session in a hash index instead of attending to every earlier token.
- **Bilingual from the first step.** The vocabulary was fitted on English and Turkish together; held-out Turkish averages 3.92 bytes per token.
- **Small enough for a web page.** 34.9 MB of Q4 weights in 0.6, running with integer kernels whose results do not depend on the thread count. Version 0.7 adds 419,884 parameters. The 0.7 downloads are Q4 36.5 MB, Q8 56.5 MB, F32 195.6 MB, and it measured Q4 decode at 192.7 tokens/s and prefill at 479 tokens/s on four threads (Node WASM with relaxed SIMD, AMD Ryzen 5 7530U) while the machine was busy with other work, so a lower bound; 0.6 measured 434.4 tokens/s on the same machine when idle.

Gated DeltaNet ([Yang, Kautz and Hatamizadeh, 2024](https://arxiv.org/abs/2412.06464)), sliding-window and grouped-query attention, SwiGLU, RoPE and Muon come from published work. Echo, Plan, Pick, Sense, the combination of the three memories and the runtime are this project's own.

Measured limits matter as much as the design. In 0.6, a blind judge passed 48 of 72 conversation turns across two test sets, against 25 for Franok 0.5. Reading comprehension sits near chance, and exact recall of a fact hidden early in a long session was 0/24 with Echo on and off: Echo gives access to the earlier value, but that release had not learned to use it reliably. For 0.7, Plan-head accuracy and the effect of steering on reply loss are in the plan evaluation; conversation quality and long-session recall were not measured for 0.7: the blind-judge comparison needs a larger GPU than the T4 this release was trained on. See the [0.6 evaluation](evaluation/v6/final.md).

## How the design got here

Versions 0.1 to 0.5 used 314,061,312 parameters and an 8,192-piece vocabulary. Each layer sent every token to one of eight SwiGLU feed-forward banks, chosen by a fixed rotation keyed on the last token of the previous eight-token group, so about 50 million parameters worked on any one token. Version 0.6 replaced that design with the three-memory stack above. The Q4 download fell from 196 MB to 34.9 MB, and the judged score on the main 50-turn set rose from 14 to 29. Version 0.7 keeps that network frozen and adds the two circuits and the app abilities around it. The [two-minute film](https://youtu.be/XtNThi_pBjM) explains the earlier banked design; its equations are in the [0.5 architecture guide](https://github.com/yunusemrejr/Franok/blob/14f0e0248dc4c9d083710d7f51094286a82d0c6f/docs/architecture.md).

## Glossary

| Plain words | Technical name |
|---|---|
| A piece of text the model reads or writes | Token |
| The fixed list of pieces | Vocabulary (byte-level BPE, 16,384 entries) |
| The 512 numbers that stand for a token | Embedding, hidden state (width 512) |
| Looking back at recent tokens directly | Sliding-window attention, grouped-query attention, RoPE |
| The fixed-size running summary | Gated DeltaNet recurrent state (gated delta rule) |
| Finding exact repeats and what followed | Echo (suffix matching of orders 1–4 with a null slot) |
| The per-layer network that transforms each token | SwiGLU feed-forward network |
| Keeping numbers in a stable range | RMSNorm |
| The five distributions that describe the coming reply | Plan (intent, decision, format, length, tone; 38 probabilities) |
| The 38 numbers added into the layers above Plan | Register, steering |
| The per-token label the app reuses | Pick (none, label, value, topic) |
| The 96-number summary of a message | Sense meaning vector (unit length) |
| How surprised the model was | Cross-entropy loss, in nats |
| Learning from conversations, graded on the reply only | Supervised fine-tuning (SFT) with an assistant-only loss mask |
| Shrinking weights to 4 or 8 bits | Q4 / Q8 group quantization (32 weights per scale) |
| Saving a conversation's memory | State snapshot |

# Technical reference

## Memory and cost bounds

Once the sliding window fills, the decoder has no attention pass or KV cache that grows with session length. The recurrent state has fixed shape, window attention uses a fixed-size KV ring, and Echo scores at most eight matches. Echo looks up candidates in a bounded hash index; the number of collision checks can vary. Its separate recall store grows only up to its cap. Plan adds a 512-number running sum (float64), a counter, a 38-number register, the current head probabilities and at most 1,024 Pick tags. Sense reads at most 160 tokens and keeps no state between calls. These bounds apply to the model step, not to measured browser latency or to replaying a prompt after a reset.

## Decoder and parameter count

The width is 512, the vocabulary is 16,384, and the 12 layers are `GGGS GGGS GGGS`: `G` is gated delta and `S` is sliding-window attention. Layer 8 also has Echo. Each block applies pre-norm residual updates in order: mixer, Echo if present, then feed-forward. For input `u` to the feed-forward sub-block, SwiGLU computes `W_down(SiLU(W_gate u) ⊙ W_up u)` with intermediate width 1,408. RMSNorm is `w ⊙ x / sqrt(mean(x²) + 10⁻⁵)`. The final RMSNorm feeds `logits = E · RMSNorm(x)`, with the same embedding table `E` of shape `[16384, 512]` used for input. There is no linear bias or logit cap in the 0.6 network.

| Component | Count derivation | Parameters |
| --- | --- | ---: |
| Tied token embedding and output | 16,384 × 512 | 8,388,608 |
| Gated delta mixers | 9 × (5 × 512² + 2 × 512 × 4 + 3 × 512 × 4 + 128 + 2 × 4) | 11,889,864 |
| Sliding-window mixers | 3 × (2 × 512² + 2 × 512 × 128 + 2 × 64) | 1,966,464 |
| Echo, including its pre-norm | 4 × 512 × 128 + 2 × 64 + 2 × (8 + 11 + 1) + 512 | 262,824 |
| SwiGLU | 12 × 3 × 512 × 1,408 | 25,952,256 |
| Mixer and FFN pre-norms; final norm | (2 × 12 + 1) × 512 | 12,800 |
| **0.6 subtotal** | | **48,472,816** |
| Plan, including Pick | 2 × 512 + 256 × 1,024 + 38 × 256 + 38 + 4 × 512 × 38 + 512 + 4 × 512 + 4 | 353,322 |
| Sense | 16,384 + 96 × 512 + 2 × 512 + 2 | 66,562 |
| **0.7 total** | | **48,892,700** |

The embedding and linear matrices start at `N(0, 0.02²)`, except residual output matrices (`W_o`, `W_eo`, `W_down`), whose standard deviation is `0.02 / sqrt(2L)` for `L = 12`. RMSNorm weights start at one, Echo biases at zero, and the four steering matrices at zero. Plan and Sense parameters are new in 0.7 and start from scratch; the 0.6 tensors are copied unchanged by `training/seventh/convert.py`.

## Gated delta

Each of four heads keeps a `128 × 128` matrix (key dimension by value dimension). The three 512-wide input projections for `q`, `k`, and `v` each pass through a bias-free depthwise causal convolution of width four, then SiLU. Channel `c` computes `sum_i w[c,i] z[t−3+i,c]` for `i = 0…3`, with zero history at sequence start. The heads split into `[4, 128]`; divide `q` and `k` by `sqrt(sum(x²) + 10⁻⁶)` per head. With `u` the output of the mixer pre-norm, `W_b` and `W_a` each project 512 features to four scalars:

```text
β = sigmoid(W_b u)
g = −exp(A_log) ⊙ softplus(W_a u + dt_bias)
S̄ = exp(g) · S_previous
δ = β · (v − S̄ᵀ k)
S = S̄ + k δᵀ
o = Sᵀ q / sqrt(128)
```

For each head, decay makes older writes fade, and the update writes the difference between the new value and what the decayed state already returns for `k`. Apply a shared 128-element RMSNorm to each readout, flatten, multiply elementwise by `SiLU(W_g u)`, then project with `W_o` (both matrices are `512 → 512`). The recurrent state and the three convolution histories start at zero. Convolution weights start uniform on `[-0.5, 0.5]`. Per head, `A_log = log(U(1,16))`; `dt = max(10⁻⁴, exp(U(log 10⁻³, log 10⁻¹)))` and `dt_bias = dt + log(−expm1(−dt))`.

## Sliding-window attention

Queries have shape `[8, 64]`; keys and values are `[2, 64]`. Queries and keys each have a separate learned 64-element RMSNorm, shared across their heads. RoPE rotates coordinate pair `(2j, 2j+1)` by `p · 10000^(−2j/64)`, `j = 0…31`, at absolute position `p` (zero at the start of a session). The runtime computes the angle in float64. Query head `h` uses KV head `floor(h / 4)`: it softmaxes `q·k / 8` over `p−512 < p′ ≤ p`, takes the weighted sum of `v`, then the eight outputs are concatenated and projected `512 → 512`. Gated delta and window attention do not reset or mask at internal BOS markers in a packed training row.

## Echo matching and readout

At position `t`, form the suffix of length `n` ending at the current token for each `n = 1…4`. A suffix cannot start before the most recent BOS. Take the two most recent earlier equal suffixes in that document, in order. Slot `c = 2(n−1) + r` is match rank `r = 0` or `1`. Missing slots are masked. If different orders select the same position, keep both slots. The parallel PyTorch model forms exact int64 codes `sum_i id[t−i] · 16384^i`, stably sorts them by row to find equal-code predecessors, and follows the predecessor chain for the second match. It excludes previous documents and matches with `t−s ≥ 262144`.

Echo projects its normalized input to `qe`, `ke`, `ve`, each `[2, 64]`. It applies separate learned 64-element RMSNorms to `qe` and `ke`, shared across heads. Per head `h`, a valid slot with match end `s` has score

```text
score[h,c] = qe[t,h] · ke[s,h] / 8
           + slot_bias[h,c] + dist_bias[h,min(floor(log2(t−s)),10)]
o[h] = sum_c softmax(score)[h,c] · ve[s_c+1,h]
```

The softmax includes a null slot with learned score `null_bias[h]` and zero value. The three bias shapes are `[2, 8]`, `[2, 11]`, `[2]`. Scores use the match end, but values come from the following position `s+1 ≤ t`. Concatenated readouts go through `W_eo: 128 → 512`.

## Plan and Pick circuits

Plan reads the residual stream after layer 8, before any steering is added, and writes a register into the layers above it. The zero-based configuration value is `plan_layer = 7`.

The **turn mean** is the running mean of the residual over the current user message. At a USER token the sum and count reset to zero and the USER position itself is not added. Every later token that is not ASSISTANT is added to the sum and count. At an ASSISTANT position `a`, `m` is `sum / count` over positions `u < s < a`, where `u` is the last USER position; it is zero when nothing was counted or no USER came before. The PyTorch implementation accumulates in float64 so 8,192-token rows stay exact.

At an ASSISTANT position `a`, with `h_a` the residual there:

```text
z = silu(W_t · concat(RMSNorm_a(h_a), RMSNorm_m(m)))     W_t: 1024 → 256, no bias
logits_k = W_k z + b_k                                   k ∈ {intent, decision, format, length, tone}
p = concat_k softmax(logits_k)                           [38]
```

The RMSNorm weights are `[512]` with eps `10⁻⁵`; each head's `W_k` is `256 → K_k` with a bias. A forced head replaces its segment of `p` with a one-hot class; the unforced probabilities are still reported. The register at position `t` is `p(a)` where `a` is the last ASSISTANT position at or before `t`, unless an END token lies after `a` and at or before `t`, in which case the register is zero. Text without an ASSISTANT token has no register. The register is detached: no gradient flows from the steering path into the heads.

Using zero-based indices in this equation, for every layer `l` with `plan_layer < l < L`, before layer `l`:

```text
x = x + B_l r_t        B_l: 38 → 512, no bias, zero-initialised
```

with `L = 12`, so four steering matrices for layers 9–12 (one-based). Nothing else in the 0.6 network changes. With all `B_l = 0`, the logits equal Franok 0.6 exactly.

The **Pick** head reads the same `h_t` at every position:

```text
pick_logits_t = W_p · RMSNorm_p(h_t) + b_p        W_p: 512 → 4, with bias
```

Its classes are `none`, `label`, `value` and `topic`. It has no state and does not feed the register. The parallel forward returns its logits at every position when asked; `step()` returns them for the processed token. The runtime keeps the argmax class of every token after the last USER token, up to 1,024 tokens, until the next USER token.

In the step decoder, Plan state is a float64 sum `[512]`, a count, the model's own probabilities, the register, an activity flag and the Pick logits of the processed token. Snapshots include all of them.

## Sense circuit

Sense runs on a message's token IDs without any layer. Only IDs `≥ 16` are used, and only the first 160. With `E` the released tied embedding:

```text
a_i = softplus(s[x_i])                    s: [V], init 0.5413 (softplus = 1)
pooled = Σ a_i E[x_i] / Σ a_i             [512]
meaning = unit(W_s pooled)                W_s: 512 → 96, no bias; unit(v) = v / sqrt(Σ v² + 10⁻⁶)
lang = softmax(W_l mean_i(E[x_i]) + b_l)  W_l: 512 → 2, with bias; order (en, tr)
```

With no usable token, `meaning` is zero and `lang` is (0.5, 0.5). The browser normalizes with NFKC, maps `İ` to `i`, lowercases and trims before tokenizing, so the same cache key and tokenization are used at inference and in training. The app exposes two calls: `search(turns, query, limit, lang)` ranks earlier turns with a hybrid of lexical terms and the dot product of Sense vectors, and `language(text)` returns `en`, `tr`, or `null` when the larger probability is below 0.6.

## WASM inference and state

[The C decoder](../runtime/echo.c) maintains hash buckets and a ring of previous-position links per Echo order. It hashes the suffix code, follows bucket links from newest to oldest, and checks the actual token IDs at each candidate, so hash collisions cannot create matches. The token ring keeps four extra entries to reconstruct suffixes at the edge. The Echo ring stores two `[2, 64]` projections (`ke` and `ve`) as float16 per position and stops growing at 262,144 positions. The Python step reference enforces the same match horizon but uses lists rather than the WASM ring.

Plan and Sense tensors are loaded as float32 and are not quantized. At a USER token the runtime resets the Plan sum, count, register and Pick tags. For later user-message tokens it accumulates the residual sum and tags the token; at the ASSISTANT marker it computes the five heads, applies any forced class, stores the register, and adds each steering row into the blocks above Plan. The register is cleared at END. Sense reads the embedding table directly and can run as soon as the weights are loaded, without touching a session.

The Q4 and Q8 matrix kernels quantize activations to signed int8 `[-127,127]` in groups of 32. Each weight group has a float32 scale; Q4 stores two biased codes per byte (`code − 8`), and Q8 stores signed codes in `[-127,127]`. The integer dot products are exact for those quantized operands:

- **Q4:** pass the unsigned nibble `0…15` to the relaxed dot and subtract `8 · sum(activation)` in the widened accumulator. A two-product lane is bounded by `2 × 127 × 15 = 3,810` in magnitude, or 7,620 when two nibble halves are added, so neither operation overflows int16.
- **Q8:** use signed weights and split each activation into `a⁺ − a⁻`, with both parts in `[0,127]`. The two-product sums and their true difference are each bounded by `2 × 127² = 32,258`; the int16 subtraction therefore gives the exact pair dot. The kernels widen to int32 before summing more pairs.

That range avoids the saturation and signedness differences that relaxed dot permits across machines. The integer sums are scaled and accumulated in float32, with floating-point contraction disabled. This does not make quantization or float16 recall equivalent to float32 inference.

[The browser engine](../web/engine.mjs) snapshots all state needed for the next step: absolute position and last BOS, recurrent matrices and convolution histories, sliding-window KV rings, Echo token and float16 projection rings, and the Plan sum, count, register and Pick tags. It checks the snapshot version, model fingerprint and layout on restore, then rebuilds the Echo hash index from the live ring. Weights, logits and scratch buffers are not serialized. The engine can restore state after the Echo ring wraps. If the snapshot's ring no longer holds the complete processed prefix, the worker cannot verify prefix reuse from that snapshot alone.

## Browser worker messages

[The worker](../web/worker.mjs) loads Q4 or Q8, selects relaxed SIMD if the WASM module validates, and otherwise uses SIMD128. It keeps one live engine and parks session states in a bounded snapshot cache. A generation request reuses a live or saved strict prefix of the prompt if available; otherwise it resets and replays the prompt. The [chat layout](training.md#chat-layout-and-loss) is shared with training.

| Request | Events and payload |
| --- | --- |
| `load {format}` | `download {pct}` on a network download; `ready {format, relaxed, params, bytes, plan, sense}`; `plan` lists the class names of the five heads and Pick, `sense` is true when the Sense tensors are present |
| `generate {session, ids, maxTokens, temperature, topP, seed?, force?, hold?}` | `prefill {done, total}`; `plan {intent, decision, format, length, tone, forced, pick}` after prefill; `token {id, text, echo?}`; `done {reason, generated, prefilled, reused, ms, tokPerSec, position}`. `ids` is the full prompt ending with `ASSISTANT`; `reason` is `end`, `limit`, `stop` or `held`. |
| `stop` | Stops at a token boundary; generation reports `done` with `reason: 'stop'`. |
| `snapshot {session}` / `restore {session, bytes}` | `snapshot {session, bytes: ArrayBuffer, position}` / `restored {session, position}`. A snapshot can be saved in IndexedDB. |
| `predict {ids, target}` | `predicted {top: [{id, text, p}], target: {p, loss}}`; starts fresh. |
| `trace {ids}` | `traced {steps: [{echo: [{slot, position, weight}], null}]}`; starts fresh. |
| `sense {id, rows}` | `sensed {id, width, vectors: Float32Array(rows·width), lang: Float32Array(rows·2)}`; works as soon as the weights are loaded and does not touch sessions. |

`force` maps a head name to a class index; it is applied when the final ASSISTANT token of `ids` is processed. The `plan` event reports each head's top class and full probability vector, the forced class per head, and `pick`, the tag index of every token after the last USER token up to, not including, the final ASSISTANT token. `hold {decision: number[], min: number}` stops before generating when the model's top decision is in the list with probability at least `min`; the worker reports `done` with `reason: 'held'` and keeps the state at the ASSISTANT token, so a later request with the same `ids` continues from the retained logits. A different `force` recomputes that last token from the retained state, and the result equals a fresh run.

The optional `token.echo` is `{position, weight}` for the strongest slot if its mean weight across heads is at least 0.3 and the sampled token matches the token at `position`; `position` is the zero-based index of `s+1`. Requests that fail return `error {message}`.

Node WASM relaxed-SIMD decode on a Ryzen 5 7530U with four threads measured 0.6 Q4 at 434.4, 382.7 and 413.2 tokens/s at positions 32, 1k and 20k; 0.6 Q8 measured 295.0, 290.3 and 282.7 tokens/s. Franok 0.7 measured Q4 decode at 192.7 tokens/s and prefill at 479 tokens/s on four threads (Node WASM with relaxed SIMD, AMD Ryzen 5 7530U) while the machine was busy with other work, so a lower bound; 0.6 measured 434.4 tokens/s on the same machine when idle. See the [0.6 evaluation](evaluation/v6/final.md) for the full benchmark.

The [PyTorch model](../franok/echo.py) and [weight exporter](../training/sixth/export.py) follow the contracts in the [0.7](spec/0.7.md) and [0.6](spec/0.6.md) specifications; 0.7 exports are named `franok-echo-v2`.
