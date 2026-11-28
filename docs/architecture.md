# Franok 0.6 architecture

Franok uses three kinds of memory to predict the next token. Sliding-window attention reads each of the last 512 tokens directly. The gated delta layers carry a fixed-size, lossy summary of everything processed so far. Echo looks for exact repeats of 1–4-token sequences in the session and reads the representation of the token that followed each match. For example, after seeing `locker 4729`, the model can use Echo when it sees `locker` again; Echo supplies evidence, not a forced copy. Its browser history is capped at 262,144 positions.

Once the sliding window fills, the decoder has no attention pass or KV cache that grows with session length. The recurrent state has fixed shape, window attention uses a fixed-size KV ring, and Echo scores at most eight matches. Echo looks up candidates in a bounded hash index; the number of collision checks can vary. Its separate recall store grows only up to its cap. These bounds apply to the model step, not to measured browser latency or to replaying a prompt after a reset.

## Decoder and parameter count

The width is 512, the vocabulary is 16,384, and the 12 layers are `GGGS GGGS GGGS`: `G` is gated delta and `S` is sliding-window attention. Layer 7 (zero-based) also has Echo. Each block applies pre-norm residual updates in order: mixer, Echo if present, then feed-forward. For input `u` to the feed-forward sub-block, SwiGLU computes `W_down(SiLU(W_gate u) ⊙ W_up u)` with intermediate width 1,408. RMSNorm is `w ⊙ x / sqrt(mean(x²) + 10⁻⁵)`. The final RMSNorm feeds `logits = E · RMSNorm(x)`, with the same embedding table `E` of shape `[16384, 512]` used for input. There is no linear bias or logit cap.

| Component | Count derivation | Parameters |
| --- | --- | ---: |
| Tied token embedding and output | 16,384 × 512 | 8,388,608 |
| Gated delta mixers | 9 × (5 × 512² + 2 × 512 × 4 + 3 × 512 × 4 + 128 + 2 × 4) | 11,889,864 |
| Sliding-window mixers | 3 × (2 × 512² + 2 × 512 × 128 + 2 × 64) | 1,966,464 |
| Echo, including its pre-norm | 4 × 512 × 128 + 2 × 64 + 2 × (8 + 11 + 1) + 512 | 262,824 |
| SwiGLU | 12 × 3 × 512 × 1,408 | 25,952,256 |
| Mixer and FFN pre-norms; final norm | (2 × 12 + 1) × 512 | 12,800 |
| **Total** | | **48,472,816** |

The embedding and linear matrices start at `N(0, 0.02²)`, except residual output matrices (`W_o`, `W_eo`, `W_down`), whose standard deviation is `0.02 / sqrt(2L)` for `L = 12`. RMSNorm weights start at one and Echo biases at zero.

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

## WASM inference and state

[The C decoder](../runtime/echo.c) maintains hash buckets and a ring of previous-position links per Echo order. It hashes the suffix code, follows bucket links from newest to oldest, and checks the actual token IDs at each candidate, so hash collisions cannot create matches. The token ring keeps four extra entries to reconstruct suffixes at the edge. The Echo ring stores two `[2, 64]` projections (`ke` and `ve`) as float16 per position and stops growing at 262,144 positions. The Python step reference enforces the same match horizon but uses lists rather than the WASM ring.

The Q4 and Q8 matrix kernels quantize activations to signed int8 `[-127,127]` in groups of 32. Each weight group has a float32 scale; Q4 stores two biased codes per byte (`code − 8`), and Q8 stores signed codes in `[-127,127]`. The integer dot products are exact for those quantized operands:

- **Q4:** pass the unsigned nibble `0…15` to the relaxed dot and subtract `8 · sum(activation)` in the widened accumulator. A two-product lane is bounded by `2 × 127 × 15 = 3,810` in magnitude, or 7,620 when two nibble halves are added, so neither operation overflows int16.
- **Q8:** use signed weights and split each activation into `a⁺ − a⁻`, with both parts in `[0,127]`. The two-product sums and their true difference are each bounded by `2 × 127² = 32,258`; the int16 subtraction therefore gives the exact pair dot. The kernels widen to int32 before summing more pairs.

That range avoids the saturation and signedness differences that relaxed dot permits across machines. The integer sums are scaled and accumulated in float32, with floating-point contraction disabled. This does not make quantization or float16 recall equivalent to float32 inference.

[The browser engine](../web/engine.mjs) snapshots all state needed for the next step: absolute position and last BOS, recurrent matrices and convolution histories, sliding-window KV rings, Echo token and float16 projection rings. It checks the snapshot version, model fingerprint and layout on restore, then rebuilds the Echo hash index from the live ring. Weights, logits and scratch buffers are not serialized. The engine can restore state after the Echo ring wraps. If the snapshot's ring no longer holds the complete processed prefix, the worker cannot verify prefix reuse from that snapshot alone.

## Browser worker messages

[The worker](../web/worker.mjs) loads Q4 or Q8, selects relaxed SIMD if the WASM module validates, and otherwise uses SIMD128. It keeps one live engine and parks session states in a bounded snapshot cache. A generation request reuses a live or saved strict prefix of the prompt if available; otherwise it resets and replays the prompt. The [chat layout](training.md#chat-layout-and-loss) is shared with training.

| Request | Events and payload |
| --- | --- |
| `load {format}` | `download {pct}` on a network download; `ready {format, relaxed, params, bytes}` |
| `generate {session, ids, maxTokens, temperature, topP, seed?}` | `prefill {done, total}`; `token {id, text, echo?}`; `done {reason, generated, prefilled, reused, ms, tokPerSec, position}`. `ids` is the full prompt ending with `ASSISTANT`; `reason` is `end`, `limit` or `stop`. |
| `stop` | Stops at a token boundary; generation reports `done` with `reason: 'stop'`. |
| `snapshot {session}` / `restore {session, bytes}` | `snapshot {session, bytes: ArrayBuffer, position}` / `restored {session, position}`. A snapshot can be saved in IndexedDB. |
| `predict {ids, target}` | `predicted {top: [{id, text, p}], target: {p, loss}}`; starts fresh. |
| `trace {ids}` | `traced {steps: [{echo: [{slot, position, weight}], null}]}`; starts fresh. |

The optional `token.echo` is `{position, weight}` for the strongest slot if its mean weight across heads is at least 0.3 and the sampled token matches the token at `position`; `position` is the zero-based index of `s+1`. Requests that fail return `error {message}`.

Node WASM relaxed-SIMD decode on a Ryzen 5 7530U with four threads measured Q4 at 434.4, 382.7 and 413.2 tokens/s at positions 32, 1k and 20k; Q8 measured 295.0, 290.3 and 282.7 tokens/s. See the [evaluation](evaluation/v6/final.md) for the full benchmark.

The [PyTorch model](../franok/echo.py) and [weight exporter](../training/sixth/export.py) follow the contract in `work/v6/spec.md`.
