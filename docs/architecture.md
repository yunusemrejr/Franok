# How Franok 2 works

Franok is a 49.2-million-parameter English–Turkish language model that runs in a browser or the Ubuntu app. Version 2.0 ships two models with one architecture and one runtime: **Franok 2**, for everyday conversation, and **Franok 2 Logic**, which is trained further on maths, logic, computer science, short factual answers and explanations at three levels of difficulty. Both are an **Echo** backbone, a decision stream called **Helm** that reads the message inside the forward pass and steers the reply, and **Sense**, which reads a message before the pass and returns its language and a meaning vector. The first half of this guide explains each part in plain words and names the technical term beside it. The [technical reference](#technical-reference) gives the equations, shapes and runtime contracts, and [the format specification](spec/franok-echo-v4.md) describes the weights file.

## The short version

```mermaid
flowchart LR
  M["Message"] --> T["Tokens: IDs from a 16,384-piece vocabulary"]
  T --> SE["Sense: embedding table only, no layers; language and meaning vector"]
  T --> L["12 layers: 512 numbers per token"]
  L --> H["Helm after layer 8: seven turn heads at the ASSISTANT marker, a mode head at every reply token"]
  H -->|"47-number register steers layers 9–12 twice: added, and as a gate"| L
  L --> S["One probability per vocabulary entry"]
  S --> N["Sample the next token"]
  N -->|"append and repeat"| T
```

Franok writes one small piece of text, a **token**, at a time, and feeds each one back in to predict the next. That makes it an **autoregressive, decoder-only language model**.

**Text becomes numbered pieces.** A **byte-level BPE tokenizer** cuts text into pieces from a fixed **vocabulary** of 16,384 entries, fitted on Franok's own English and Turkish training sample. Many Turkish words split along their suffixes: `Evlerimizden çıktık.` ("We left our houses.") becomes `Ev · ler · imiz · den · çık · tık · .`. Every digit is its own token. Each token ID looks up 512 learned numbers, its **embedding**. Version 2.0 uses the same tokenizer and the same reserved IDs as 0.6.

**Twelve layers refine those numbers.** In every layer a **mixer** first gathers information from earlier tokens, then a **SwiGLU feed-forward network** transforms the result using knowledge stored in its weights. The mixers come in a repeating pattern of three kinds of memory:

| Layer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Mixer | Delta | Delta | Delta | Window | Delta | Delta | Delta | Window + Echo | Delta | Delta | Delta | Window |

- **Sliding window: the last pages, word for word.** Three layers use **attention**, the core mechanism of the transformer, to weigh each of the latest 1,024 tokens directly. The first 16 tokens of a session (the start marker, the language marker and the system text) stay pinned as **attention sinks**, so they are never forgotten. Anything else older drops out of this **sliding window**, so the work per token stops growing.
- **Delta memory: a running summary.** Nine **gated DeltaNet** layers keep a fixed-size summary, four 128 × 128 matrices per layer. For each token the summary fades a little, then stores a correction: the difference between what it already recalled for that token and what the token brings. This is the **delta rule**. The summary never grows, so updating it costs the same deep in a long session as at the start, but old details blur.
- **Echo: what followed last time.** In layer 8, **Echo** checks whether the last one to four tokens appeared earlier in the session, up to 262,144 positions back. For each match it reads the token that came right after and offers it as evidence. After `locker 4729`, a later `locker` points Echo to `4`, the token that followed; on the next step `locker 4` points to `7`. The model learns how far to trust each match and can ignore all of them through a learned **null slot**. Transformers often learn this copy pattern on their own, in what researchers call [induction heads](https://arxiv.org/abs/2209.11895); Echo builds it in as exact matching.

This backbone is the 0.8 network. Franok 2 starts from its trained weights and keeps training them; it does not relearn them from scratch.

## Helm decides how to reply

A language model asked a question has to settle several things before it writes a word: is this a question to answer, a sum to compute, or too vague to answer? Should the reply be a line, a list, a worked solution or code? Is the reader a child or an engineer? Version 0.7 added a small circuit, Plan, that read the message and made some of these choices explicit, but it sat on top of a frozen network. Helm keeps the idea and trains it together with the backbone, so the layers that follow a decision learn to use it.

**Seven decisions at the ASSISTANT marker.** Helm runs at the **ASSISTANT** marker, the position whose output predicts the first reply token. It reads two things: the 512-number residual at that marker, and the running mean of the 512-number residuals over the current user message. From them it produces seven short distributions, the **turn heads**:

| Head | Classes | What it says |
|---|---|---|
| intent | 12 | chat, identity, fact, explain, howto, math, code, write, transform, advice, recall, other |
| decision | 10 | answer, compute, recall, clarify, decline, language, chart, design, convert, timer |
| format | 6 | line, paragraph, steps, list, code, value |
| length | 4 | brief (≤16 reply tokens), short (17–48), medium (49–112), long (>112) |
| tone | 6 | warm, cool, earth, night, vivid, soft (the colour mood of a requested design) |
| level | 3 | simple, standard, technical |
| reasoning | 2 | direct, stepwise |

The first five are the 0.7 heads with the same classes in the same order. `level` says how much background the reader needs; `reasoning` says whether the reply shows worked steps or states the result.

**One decision at every reply token.** A **mode head** reads the residual at each token and predicts the mode of the token it is about to write: `prose`, `code`, `math` or `list`. It sees only the current and earlier tokens. The turn heads fix the plan of the whole reply; the mode head follows the text as it moves from a sentence into a code block or an equation.

**The register carries the decisions into the network.** Helm joins the seven turn distributions (43 numbers, taken at the ASSISTANT marker and held until the reply's END) with the four mode probabilities at the current token. This 47-number **register** is zero outside a reply. The register is added to the residual stream in layers 9 to 12 by a learned map per layer, and it also scales each hidden unit of those layers' feed-forward networks by a factor `1 + tanh(G r)`, between 0 and 2 and exactly 1 when `G r` is zero. The first path shifts what the layer works with. The second turns feed-forward features up or down, so a reply planned as stepwise maths can run the units that suit it harder than a reply planned as a short line.

The register uses probabilities with the gradient stopped, so the heads stay honest classifiers, trained only on their own labels, and the app can show their output. The reply loss does not bend them.

**Why this couples decisions to generation.** The heads read layer 8; the layers above it read the register; one loss on the reply and one on the labels train the whole stack together. Two controls check that the coupling is real. The app can lock a head, which replaces its segment of the register with a chosen class (the mode head: at every reply token), and a reply that follows the forced class shows the decision reaches the text. And `steering=False` leaves the register out of the layers above Helm, which shows what the backbone does without it; a training run with `--no-steer` does the same for the whole run and is the control that Helm is measured against. On held-out rows the reply loss is 1.5069 with the register on and 1.5172 off for Franok 2, and 1.0494 and 1.0567 for Franok 2 Logic. Forcing the level head moved mean reply word length the forced way in 46 of 64 prompts, and forcing the length head moved word count in 48 of 64.

**Starting without breaking anything.** Helm starts from the 0.8 Plan: its trunk, norms, five heads and Pick head are copied, and the 38 old register columns of each steering map keep their trained values. The gates and the steering columns of the new classes (level, reasoning, mode) start at zero, so the converted model computes the same logits as the 0.8 network without Vault and LoRA. Training then moves them.

**Pick** is unchanged from 0.7: one class per user-message token (none, label, value, topic), which the app uses to find the words a chart or timer needs.

**What the app does with a decision** is unchanged from 0.7.

| Decision | What the app does | Code |
|---|---|---|
| answer, recall, clarify, decline | Generate a text reply; a `clarify` top class can hold generation and ask the user instead | `web/app.mjs`, `web/worker.mjs` |
| compute | Evaluate the expression exactly with rational arithmetic, not floating point | `web/calculator.mjs` |
| language | Show that Franok answers in English and Turkish and ask the user to choose one beside the message box | `web/language.mjs` |
| chart, design, convert, timer | Build an interactive result from the Pick tags and the tone head | `web/make.mjs` |

The makers draw bar, line and donut charts and tables (at most 24 rows), posters, cards and banners in the six tones, unit conversions, and countdown timers (at most 359,999 seconds). They render on the device and can save a standalone HTML file.

## Sense reads the message before the pass

Sense turns a message into one 96-number **meaning vector**. It starts from the embedding rows of the message's tokens, gives each vocabulary entry a learned importance, and takes a weighted average of those rows. A linear map then produces the 96 numbers, scaled to unit length. A second output takes the plain average of the same embeddings and returns two probabilities, one for English and one for Turkish. No transformer layer runs for Sense: it reads the embedding table directly. The app uses the meaning vector to rank earlier turns by meaning as well as by words, and the probabilities to label a message's language. When a call passes no usable token (only reserved IDs, or an empty string), Sense returns a zero vector and (0.5, 0.5).

## What was removed from 0.8

Franok 0.8 added two modules to this backbone: **Vault**, a cross-attention memory of 32-token chunks on layers 4, 8 and 12 (1.18 million parameters), and **Multi-LoRA**, a bank of four rank-16 adapters (`general`, `reason`, `memory`, `turkish`) on the feed-forward matrices (4.03 million parameters). Franok 2 drops both. They did not fit under the 100,000,000-byte ceiling for a full-precision weights file, the `memory` and `turkish` adapters were gated to zero in 0.8, and the full supervised fine-tuning in Franok 2 absorbs what `reason` was for. The conversion check confirms that nothing else changed: the converted network reproduces the logits of the 0.8 network with Vault and LoRA removed. A recurrent-depth loop (running the middle layers twice) was also considered and not adopted: it adds about a third to the compute per token, about a quarter of the token budget at this scale.

**Choosing the next token.** After layer 12, the final numbers are compared with every row of the same embedding table (**tied embeddings**), giving one score per vocabulary entry. A **softmax** turns the scores into probabilities. The app draws one token, with **temperature** and **top-p** controlling how adventurous the draw is. The runtime also applies sampling guards compiled into the binary (repetition penalties, Min-P, Mirostat) that 0.8 introduced.

**Running on your device.** A C runtime compiled to **WebAssembly SIMD** runs the model in the browser or the Ubuntu app, on up to four threads where the page allows it. Each model comes in three weight formats. **F16** stores every tensor as a 16-bit float and is the full-precision release; the 32-bit master it came from is a training artifact and is not published. **Q8** and **Q4** store each group of 32 weights as 8-bit or 4-bit integers with one shared scale. The Helm and Sense tensors are small and stay in 32-bit floats in Q8 and Q4. The runtime widens F16 to 32-bit floats when it loads, so it needs no new kernels. A **state snapshot** saves a conversation's memory, including the Helm running mean and register; Sense needs no session state. When a follow-up extends a saved or live state, only the new message is processed; otherwise the prompt is replayed.

| Format | Size of each model |
|---|---:|
| F16 | 98,359,616 bytes |
| Q8 | 57,667,792 bytes |
| Q4 | 37,679,312 bytes |

The trained Franok 2 and Franok 2 Logic files have these sizes. The exporter refuses to write any weights file of 100,000,000 bytes or more.

## How it was trained

The [training guide](training.md) gives the objectives, sampling and commands, and the [data guide](data.md) lists every source, licence and generator. In outline:

| Stage | What the model practises | Scale |
|---|---|---|
| Conversion | Carrying the 0.8 weights into the Franok 2 layout with Helm in place of Plan | One pass; the logits are checked against the source |
| Continued pretraining | Predicting the next token of the 0.8 corpus mix plus more educational web text, maths, code and Turkish, on the 0.8 weights | 1,709,703,168 tokens in 200 minutes, time-capped |
| Knowledge anneal | Simple-English Wikipedia, science QA text and short code added to the mix, on the continued-pretraining weights | 322,961,408 tokens in 40 minutes |
| Conversation tuning (Franok 2) | Writing the assistant's turns while Helm learns the seven turn labels and the mode label; the reply loss counts only assistant tokens | 10,195 rows of 2,048 tokens (20.8 million tokens), two epochs |
| Logic tuning (Franok 2 Logic) | The same, on step-by-step solutions to checked puzzles, maths problems, computer-science explanations at three levels and short factual answers, with general conversation mixed back in | One epoch on 10,914 rows (22.3 million tokens), starting from Franok 2 |
| Sense | Placing an English and a Turkish message with the same meaning near each other | Retraining on each variant's final embedding table; hybrid top-1 493 of 736 queries on both models |
| Export | Rounding the weights for devices | F16 98.4 MB, Q8 57.7 MB, Q4 37.7 MB |

A control run uses the same rows and the same schedule with the register kept out of the network. Helm stays in a model only if it beats this control on the evaluation suite. The control scores 53 of 200 on the evaluation suite against 61 for Franok 2 Q4; for that evaluation its steering and gate tensors are zeroed.

## Around the network

A 49-million-parameter model knows less than a reference book and slips on arithmetic it was never drilled on. Franok 2.1 puts a deterministic layer around the network, in `web/mind/`, that the browser app and the Ubuntu app share. It runs in JavaScript in the page and decides, for each message, what the network should do and what it should not be trusted with.

1. **Read the message.** Words such as "step by step", "in one sentence", "simpler" or "as a list" set the matching Helm heads directly, so the plan follows what you asked for rather than what the heads guess.
2. **Answer exactly where it can.** Solvers for arithmetic, fractions, percentages, units, equations, derivatives and limits, sequences, probability, dates and common word problems, plus a small evaluator for Python snippets, answer before the weights are even loaded. They return a worked answer only when they read the whole question; anything uncertain goes to the model.
3. **Look facts up.** Tables of countries, elements, the Solar System, books and works, history, science and computer-science facts, and corrections for well-known false premises answer direct questions, in English and Turkish, including follow-ups such as "And its atomic number?". Questions about you that you never answered, and outcomes that have not happened yet, get a plain "I can't know that".
4. **Ground the model.** When a question needs an explanation, matching notes from a 150-note table go in front of the question. While the model writes, the decoder nudges it to copy whole sentences from those notes from their start, and to stop once it has, so it does not splice its own words onto half a fact.
5. **Check the reply.** Repetition loops are cut where they begin, unfinished sentences and unclosed code are tidied, and a reply that restates the question or drops the grounding fact is retried or replaced by the fact itself. A reply the checks still doubt carries an "Unsure, check this" line.

The margin beside each reply says which path answered: solved exactly, built-in facts, built-in notes, or the model alone.

## What is different about Franok

- **Built from zero, then grown.** Its own tokenizer, trainer and WebAssembly runtime. The 0.6 weights started random, and every later version continues from them; no pretrained model from elsewhere sits underneath. Franok 2 learns from text that a larger open model (Qwen3-4B-Instruct-2507, Apache 2.0) wrote for it, and from nothing of that model's weights.
- **Decisions live in the network.** Helm is a set of linear heads inside the forward pass, not a separate classifier or router, and it steers generation from the same weights file.
- **Abilities beyond chat.** The app turns a decision and the Pick tags into an exact calculation, a chart, a poster or card, a unit conversion or a timer, on the device.
- **Meaning search without a second model.** Sense reuses the embedding table, so ranking earlier turns by meaning costs 66,562 parameters instead of a separate embedding model.
- **Steady cost per token.** Once the window fills, the sliding-window cache and the delta state have fixed size. Only Echo's key/value store grows, capped at 262,144 positions. Helm adds a fixed 512-number sum, a counter, a 47-number register and at most 1,024 Pick tags per session.
- **Exact recall built in.** Echo looks up exact repeats across the session in a hash index instead of attending to every earlier token.
- **Bilingual from the first step.** The vocabulary was fitted on English and Turkish together; held-out Turkish averages 3.92 bytes per token.
- **Small enough for a web page.** The Q4 file of each model is 37.7 MB, running with integer kernels whose results do not depend on the thread count. The browser engine matches the PyTorch model to a largest logit difference of 1.2e-5 over 64 steps in F16.

Gated DeltaNet ([Yang, Kautz and Hatamizadeh, 2024](https://arxiv.org/abs/2412.06464)), sliding-window and grouped-query attention, attention sinks, SwiGLU, RoPE and Muon come from published work. Echo, Helm, Pick, Sense, the combination of the three memories and the runtime are this project's own.

Measured limits matter as much as the design. On the held-out suite in `eval/v2`, Franok 2 Q4 passes 61 of 200 against 47 for 0.8.0, and Franok 2 Logic Q4 passes 67 (per-category results in the [2.0.0 release notes](releases/2.0.0.md)). Earlier versions: in 0.6, a blind judge passed 48 of 72 conversation turns across two test sets, against 25 for Franok 0.5; reading comprehension sat near chance, and exact recall of a fact hidden early in a long session was 0/24 with Echo on and off. See the [0.6 evaluation](evaluation/v6/final.md).

## How the design got here

Versions 0.1 to 0.5 used 314,061,312 parameters and an 8,192-piece vocabulary. Each layer sent every token to one of eight SwiGLU feed-forward banks, chosen by a fixed rotation keyed on the last token of the previous eight-token group, so about 50 million parameters worked on any one token. Version 0.6 replaced that design with the three-memory stack above. The Q4 download fell from 196 MB to 34.9 MB, and the judged score on the main 50-turn set rose from 14 to 29. Version 0.7 froze that network and added Plan, Pick and Sense in the same weights file. Version 0.8 widened the window to 1,024 tokens, added attention sinks, Vault and Multi-LoRA, and put sampling guards in the runtime. Version 2.0 keeps the 0.8 backbone, replaces Plan with Helm, removes Vault and the adapter bank, and trains backbone and decisions together. The [two-minute film](https://youtu.be/XtNThi_pBjM) explains the earlier banked design; its equations are in the [0.5 architecture guide](https://github.com/yunusemrejr/Franok/blob/14f0e0248dc4c9d083710d7f51094286a82d0c6f/docs/architecture.md).

## Glossary

| Plain words | Technical name |
|---|---|
| A piece of text the model reads or writes | Token |
| The fixed list of pieces | Vocabulary (byte-level BPE, 16,384 entries) |
| The 512 numbers that stand for a token | Embedding, hidden state (width 512) |
| Looking back at recent tokens directly | Sliding-window attention, grouped-query attention, RoPE |
| The first tokens that are never dropped | Attention sinks (16 tokens) |
| The fixed-size running summary | Gated DeltaNet recurrent state (gated delta rule) |
| Finding exact repeats and what followed | Echo (suffix matching of orders 1–4 with a null slot) |
| The per-layer network that transforms each token | SwiGLU feed-forward network |
| Keeping numbers in a stable range | RMSNorm |
| The seven distributions that describe the coming reply | Helm turn heads (intent, decision, format, length, tone, level, reasoning; 43 probabilities) |
| The kind of text the next token belongs to | Helm mode head (prose, code, math, list) |
| The 47 numbers that carry the decisions into the layers above Helm | Register; additive steering and the multiplicative `1 + tanh(G r)` gate |
| The per-token label the app reuses | Pick (none, label, value, topic) |
| The 96-number summary of a message | Sense meaning vector (unit length) |
| How surprised the model was | Cross-entropy loss, in nats |
| Learning from conversations, graded on the reply only | Supervised fine-tuning (SFT) with an assistant-only loss mask |
| Shrinking weights to 16, 8 or 4 bits | F16 / Q8 / Q4 (Q8 and Q4 use group quantization, 32 weights per scale) |
| Saving a conversation's memory | State snapshot |

# Technical reference

## Memory and cost bounds

Once the sliding window fills, the decoder has no attention pass or KV cache that grows with session length. The recurrent state has fixed shape, window attention uses a fixed-size KV ring plus 16 pinned sink positions, and Echo scores at most eight matches. Echo looks up candidates in a bounded hash index; the number of collision checks can vary. Its separate recall store grows only up to its cap. Helm adds a 512-number running sum (float64), a counter, a 47-number register, the current head probabilities and at most 1,024 Pick tags. Sense reads at most 160 tokens and keeps no state between calls. These bounds apply to the model step, not to measured browser latency or to replaying a prompt after a reset.

## Decoder and parameter count

The width is 512, the vocabulary is 16,384, and the 12 layers are `GGGS GGGS GGGS`: `G` is gated delta and `S` is sliding-window attention. Layer 8 also has Echo. Each block applies pre-norm residual updates in order: mixer, Echo if present, then feed-forward. For input `u` to the feed-forward sub-block, SwiGLU computes `W_down(SiLU(W_gate u) ⊙ W_up u)` with intermediate width 1,408; in the steered blocks the hidden product is scaled by the Helm gate before `W_down`. RMSNorm is `w ⊙ x / sqrt(mean(x²) + 10⁻⁵)`. The final RMSNorm feeds `logits = E · RMSNorm(x)`, with the same embedding table `E` of shape `[16384, 512]` used for input. There is no linear bias or logit cap in the backbone.

| Component | Count derivation | Parameters |
| --- | --- | ---: |
| Tied token embedding and output | 16,384 × 512 | 8,388,608 |
| Gated delta mixers | 9 × (5 × 512² + 2 × 512 × 4 + 3 × 512 × 4 + 128 + 2 × 4) | 11,889,864 |
| Sliding-window mixers | 3 × (2 × 512² + 2 × 512 × 128 + 2 × 64) | 1,966,464 |
| Echo, including its pre-norm | 4 × 512 × 128 + 2 × 64 + 2 × (8 + 11 + 1) + 512 | 262,824 |
| SwiGLU | 12 × 3 × 512 × 1,408 | 25,952,256 |
| Mixer and FFN pre-norms; final norm | (2 × 12 + 1) × 512 | 12,800 |
| **Backbone subtotal** | | **48,472,816** |
| Helm turn trunk, norms and heads | 2 × 512 + 256 × 1,024 + 43 × 256 + 43 | 274,219 |
| Helm mode head | 512 + 4 × 512 + 4 | 2,564 |
| Pick head | 512 + 4 × 512 + 4 | 2,564 |
| Steering maps | 4 × 512 × 47 | 96,256 |
| Gates | 4 × 1,408 × 47 | 264,704 |
| Sense | 16,384 + 96 × 512 + 2 × 512 + 2 | 66,562 |
| **Franok 2 total** | | **49,179,685** |

The embedding and linear matrices of the original backbone started at `N(0, 0.02²)`, except residual output matrices (`W_o`, `W_eo`, `W_down`), whose standard deviation was `0.02 / sqrt(2L)` for `L = 12`. RMSNorm weights start at one and Echo biases at zero. Franok 2 does not initialise the backbone: `training/v2/convert.py` copies it from the 0.8 export, and the rest of the table follows the rules in the Helm section above. Vault (1,183,128 parameters) and the LoRA bank (4,030,464) are not in this count.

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

Queries have shape `[8, 64]`; keys and values are `[2, 64]`. Queries and keys each have a separate learned 64-element RMSNorm, shared across their heads. RoPE rotates coordinate pair `(2j, 2j+1)` by `p · 10000^(−2j/64)`, `j = 0…31`, at absolute position `p` (zero at the start of a session). The runtime computes the angle in float64. Query head `h` uses KV head `floor(h / 4)`: it softmaxes `q·k / 8` over the keys `p′ ≤ p` that are either among the first 16 positions of the session (`p′ < 16`, the attention sinks) or within the window (`p − 1024 < p′`), takes the weighted sum of `v`, then the eight outputs are concatenated and projected `512 → 512`. Sink keys keep their original positions `0…15`; later keys rotate through a ring of 1,024 entries. Gated delta and window attention do not reset or mask at internal BOS markers in a packed training row.

## Echo matching and readout

At position `t`, form the suffix of length `n` ending at the current token for each `n = 1…4`. A suffix cannot start before the most recent BOS. Take the two most recent earlier equal suffixes in that document, in order. Slot `c = 2(n−1) + r` is match rank `r = 0` or `1`. Missing slots are masked. If different orders select the same position, keep both slots. The parallel PyTorch model forms exact int64 codes `sum_i id[t−i] · 16384^i`, stably sorts them by row to find equal-code predecessors, and follows the predecessor chain for the second match. It excludes previous documents and matches with `t−s ≥ 262144`.

Echo projects its normalized input to `qe`, `ke`, `ve`, each `[2, 64]`. It applies separate learned 64-element RMSNorms to `qe` and `ke`, shared across heads. Per head `h`, a valid slot with match end `s` has score

```text
score[h,c] = qe[t,h] · ke[s,h] / 8
           + slot_bias[h,c] + dist_bias[h,min(floor(log2(t−s)),10)]
o[h] = sum_c softmax(score)[h,c] · ve[s_c+1,h]
```

The softmax includes a null slot with learned score `null_bias[h]` and zero value. The three bias shapes are `[2, 8]`, `[2, 11]`, `[2]`. Scores use the match end, but values come from the following position `s+1 ≤ t`. Concatenated readouts go through `W_eo: 128 → 512`.

## Helm and Pick circuits

Helm reads the residual stream after layer 8, before any steering is added, and writes a register into the layers above it. Counting blocks from zero, `plan_layer = 7`; blocks 0–7 run first, and blocks 8–11 are steered. `Config.v2()` is the 0.8 backbone with `helm = True`, `helm_gate = True`, `vault_layers = ()` and `lora_adapters = 0`.

The **turn mean** is the running mean of the residual over the current user message. At a USER token the sum and count reset to zero and the USER position itself is not added. Every later token that is not ASSISTANT is added to the sum and count. At an ASSISTANT position `a`, `m` is `sum / count` over positions `u < s < a`, where `u` is the last USER position; it is zero when nothing was counted or no USER came before. The PyTorch implementation accumulates in float64 so 8,192-token rows stay exact.

At an ASSISTANT position `a`, with `h_a` the residual there:

```text
z = silu(W_t · concat(RMSNorm_a(h_a), RMSNorm_m(m)))     W_t: 1024 → 256, no bias
logits_k = W_k z + b_k                                   k ∈ {intent, decision, format, length, tone, level, reasoning}
p = concat_k softmax(logits_k)                           [43]
```

The RMSNorm weights are `[512]` with eps `10⁻⁵`; each head's `W_k` is `256 → K_k` with a bias, and `K = 12, 10, 6, 4, 6, 3, 2`. At every position `t`, with `h_t` the residual there:

```text
mode_logits_t = W_m · RMSNorm_mode(h_t) + b_m            W_m: 512 → 4, with bias; classes prose, code, math, list
pick_logits_t = W_p · RMSNorm_p(h_t) + b_p               W_p: 512 → 4, with bias; classes none, label, value, topic
```

The mode head at `t` is trained to predict the mode of token `t + 1`, the token about to be written, and reads nothing after `t`.

The **register** at position `t` is `r_t = concat(p(a), softmax(mode_logits_t))`, a vector of 47 numbers, where `a` is the last ASSISTANT position at or before `t`. Inside a reply, from the ASSISTANT token up to but not including its END token, `r_t` is that vector; everywhere else it is zero. Text without an ASSISTANT token has no register. Both halves are detached: no gradient flows from the steering path into the heads.

A forced head replaces its segment with a one-hot class. A forced turn head applies at the ASSISTANT token and then holds through the reply; a forced mode applies at every reply token. The model's own probabilities are still reported. With `steering = False` the register is left out of the layers above Helm, which gives the backbone alone.

Using zero-based indices, for every block `l` with `plan_layer < l < L`, `L = 12`:

```text
x      = x + W_l r_t                  W_l: 47 → 512, no bias
h_ffn  = silu(W_gate u) ⊙ W_up u      then h_ffn ← h_ffn ⊙ (1 + tanh(G_l r_t)),  G_l: 47 → 1408, no bias
out    = W_down h_ffn
```

`u` is the input to the feed-forward sub-block. The gate is computed in float32 and sits near 1. A newly built Helm starts with every `W_l` and `G_l` at zero, so steering does nothing until it is trained. A converted Franok 2 differs in one detail: the first 38 columns of each `W_l` hold the trained 0.8 Plan values, and the columns for `level`, `reasoning` and the mode probabilities, and every `G_l`, start at zero. The register entries those columns multiply are zero in the 0.8 network, so the logits do not change.

In training, each reply's turn segment is replaced by its gold one-hot labels with probability `gold_mix`, and independently its mode segment, at every reply token, is replaced by the gold mode labels with the same probability, so that the upper blocks see both gold and predicted registers. The probability is zero at inference.

The step decoder keeps a float64 sum `[512]`, a count, the model's own turn probabilities, the turn segment of the register, an activity flag, the mode probabilities of the last token, the mode segment used there, and the Pick logits of the processed token. Snapshots include all of them. The runtime keeps the argmax Pick class of every token after the last USER token, up to 1,024 tokens, until the next USER token. Pick has no state of its own and does not feed the register.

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

[The C decoder](../runtime/echo.c) maintains hash buckets and a ring of previous-position links per Echo order. It hashes the suffix code, follows bucket links from newest to oldest, and checks the actual token IDs at each candidate, so hash collisions cannot create matches. The token ring keeps four extra entries to reconstruct suffixes at the edge. For a Helm model the Echo ring stores its two `[2, 64]` projections (`ke` and `ve`) as float32 per position; it stops growing at 262,144 positions. The Python step reference enforces the same match horizon but uses lists rather than the WASM ring.

Helm and Sense tensors are float32 in the file or, in the F16 file, half-precision values that the loader widens. At a USER token the runtime resets the Helm sum, count and Pick tags. For later user-message tokens it accumulates the residual sum and tags the token; at the ASSISTANT marker it computes the seven turn heads, applies any forced class, and stores the turn segment of the register. At every token it runs the mode head and writes the four mode probabilities into the register, so the register is 47 numbers. Before each steered block it adds `W_l r` to the residual, and in the feed-forward network it scales the hidden units by `1 + tanh(G_l r)`. The END token clears the register and any forced mode. A forced turn head applies to the next ASSISTANT marker only; a forced mode holds until END or until it is replaced. Sense reads the embedding table directly and can run as soon as the weights are loaded, without touching a session.

The F16 file is widened to float32 when it loads, through a 65,536-entry lookup table, so F16 and F32 run the same kernels. The Q4 and Q8 matrix kernels quantize activations to signed int8 `[-127,127]` in groups of 32. Each weight group has a float32 scale; Q4 stores two biased codes per byte (`code − 8`), and Q8 stores signed codes in `[-127,127]`. The integer dot products are exact for those quantized operands:

- **Q4:** pass the unsigned nibble `0…15` to the relaxed dot and subtract `8 · sum(activation)` in the widened accumulator. A two-product lane is bounded by `2 × 127 × 15 = 3,810` in magnitude, or 7,620 when two nibble halves are added, so neither operation overflows int16.
- **Q8:** use signed weights and split each activation into `a⁺ − a⁻`, with both parts in `[0,127]`. The two-product sums and their true difference are each bounded by `2 × 127² = 32,258`; the int16 subtraction therefore gives the exact pair dot. The kernels widen to int32 before summing more pairs.

That range avoids the saturation and signedness differences that relaxed dot permits across machines. The integer sums are scaled and accumulated in float32, with floating-point contraction disabled. This does not make quantization or float16 storage equivalent to the float32 master.

[The browser engine](../web/engine.mjs) snapshots all state needed for the next step: absolute position and last BOS, recurrent matrices and convolution histories, sliding-window KV rings and sink entries, Echo token and projection rings, and the Helm sum, count, register and Pick tags. A Franok 2 snapshot has format version 2, because there is no Vault state to store. The engine checks the snapshot version, model fingerprint and layout on restore, then rebuilds the Echo hash index from the live ring. Weights, logits and scratch buffers are not serialized. If the snapshot's ring no longer holds the complete processed prefix, the worker cannot verify prefix reuse from that snapshot alone.

The engine accepts `franok-echo-v1` to `v4` manifests. For a v4 manifest it checks that `config.helm` names exactly the seven turn heads, that each head and the mode list are non-empty, that the mode head has four classes, that the register fits 64 entries, and that the WASM module exports enough circuit slots; otherwise it refuses to load.

A browser engine and the PyTorch model were compared on 64 fixed tokens with the F16 weights: the largest logit difference is 1.2e-5 on the full-size network converted from 0.8.0 (same layout and engine paths as the trained models), and 1.5e-7 on a randomly initialised network of that layout. Q8 and Q4 differ from the float32 PyTorch model by up to 0.30 and 2.31 because they quantize the weights. The test also forces a level, a reasoning class and a mode partway through, restores a snapshot, and checks that the Pick tags, Helm probabilities and register agree.

## Browser worker messages

[The worker](../web/worker.mjs) loads F16, Q8 or Q4, selects relaxed SIMD if the WASM module validates, and otherwise uses SIMD128. It keeps one live engine and parks session states in a bounded snapshot cache. A generation request reuses a live or saved strict prefix of the prompt if available; otherwise it resets and replays the prompt. The [chat layout](training.md#chat-layout-and-loss) is shared with training.

| Request | Events and payload |
| --- | --- |
| `load {format}` | `download {pct}` on a network download; `ready {format, relaxed, threads, params, bytes, plan, hasHelm, planNames, model, modelName, modelRole, file, sense}`; `plan` lists the class names of the seven turn heads, the mode head and Pick, `sense` is true when the Sense tensors are present |
| `generate {session, ids, maxTokens, temperature, topP, seed?, force?, hold?}` | `prefill {done, total}`; `plan {<head>: {top, p}, forced, pick}` after prefill; `token {id, text, echo?}`; `done {reason, generated, prefilled, reused, ms, tokPerSec, position}`. `ids` is the full prompt ending with `ASSISTANT`; `reason` is `end`, `limit`, `stop` or `held`. |
| `stop` | Stops at a token boundary; generation reports `done` with `reason: 'stop'`. |
| `snapshot {session}` / `restore {session, bytes}` | `snapshot {session, bytes: ArrayBuffer, position}` / `restored {session, position}`. A snapshot can be saved in IndexedDB. |
| `predict {ids, target}` | `predicted {top: [{id, text, p}], target: {p, loss}}`; starts fresh. |
| `trace {ids}` | `traced {steps: [{echo: [{slot, position, weight}], null}]}`; starts fresh. |
| `sense {id, rows}` | `sensed {id, width, vectors: Float32Array(rows·width), lang: Float32Array(rows·2)}`; works as soon as the weights are loaded and does not touch sessions. |

`force` maps a head name to a zero-based class index, and may name any of the seven turn heads or `mode`; it applies when the final ASSISTANT token of `ids` is processed and is rejected otherwise. The `plan` event reports each head's top class and full probability vector, the forced class per head, and `pick`, the tag index of every token after the last USER token up to, not including, the final ASSISTANT token. `hold {decision: number[], min: number}` stops before generating when the model's top decision is in the list with probability at least `min`; the worker reports `done` with `reason: 'held'` and keeps the state at the ASSISTANT token, so a later request with the same `ids` continues from the retained logits. A different `force` recomputes that last token from the retained state, and the result equals a fresh run.

The optional `token.echo` is `{position, weight}` for the strongest slot if its mean weight across heads is at least 0.3 and the sampled token matches the token at `position`; `position` is the zero-based index of `s+1`. Requests that fail return `error {message}`.

Franok 2 in the Node WASM build with relaxed SIMD on an AMD Ryzen 5 7530U, decode at position 32: Q4 179 tokens/s on one thread and 404 on four; Q8 125 and 257; F16 84 on one thread (the threaded benchmark covers Q4 and Q8). The full speed figures are in the [2.0.0 release notes](releases/2.0.0.md). Earlier measurements, Node WASM relaxed-SIMD decode on a Ryzen 5 7530U with four threads: 0.6 Q4 434.4, 382.7 and 413.2 tokens/s at positions 32, 1k and 20k; 0.6 Q8 295.0, 290.3 and 282.7 tokens/s. See the [0.6 evaluation](evaluation/v6/final.md) for the full benchmark.

The [PyTorch model](../franok/echo.py), [Helm](../franok/helm.py) and [weight exporter](../training/v2/export.py) follow the contracts in the [Franok Echo v4 specification](spec/franok-echo-v4.md), which builds on the [0.8](spec/0.8.md), [0.7](spec/0.7.md) and [0.6](spec/0.6.md) specifications. Franok 2 exports are named `franok-echo-v4`.
