# Franok Echo v4 specification

`franok-echo-v4` is the weights format of Franok 2 and Franok 2 Logic. It is the Franok 0.8 network ([0.8 specification](0.8.md), `franok-echo-v3`) without Vault and the LoRA bank, with **Helm** in place of Plan, and with F16 as a weight type. Every implementation (PyTorch parallel forward, PyTorch `step()` reference, C/WASM runtime, exporter, browser worker) follows this file and the 0.6 and 0.7 specifications it builds on ([0.6](0.6.md), [0.7](0.7.md)). If something is ambiguous, report it; do not invent a variant.

Token ids (unchanged): PAD=0 BOS=1 END=2 USER=3 ASSISTANT=4 EN=5 TR=6 SYSTEM=7. Franok 2 and Franok 2 Logic share this format, the tokenizer and the runtime; they differ only in weights.

## Config (franok/echo.py `Config.v2()`)

`Config.v2()` is `Config.v8()` with the following changes:

```
vault_layers: tuple = ()           # 0.8: (3, 7, 11)
lora_adapters: int = 0             # 0.8: 4
lora_names: tuple = ()             # 0.8: ("general", "reason", "memory", "turkish")
helm: bool = True                  # Helm replaces Plan
helm_gate: bool = True             # the multiplicative feed-forward gate
```

Everything else is the 0.8 backbone: `vocab 16384`, `width 512`, 12 layers `GGGSGGGSGGGS`, Echo on block 7 (zero-based), sliding window 1024, `sink_tokens 16`, feed-forward width 1408, `plan_layer 7`, `plan_width 256`, `plan_pick 4`, `sense_width 96`, `sense_tokens 160`. `helm = True` requires `plan_layer ≥ 0`: Helm reads the residual after that block. `plan_heads = (12, 10, 6, 4, 6)` stays the count of the first five turn heads. Total parameters: **49,179,685**.

Class order (names are part of the contract; `franok/echo.py` exports them as `PLAN_CLASSES`, `HELM_EXTRA_CLASSES` and `MODE_CLASSES`):

- intent (12): chat, identity, fact, explain, howto, math, code, write, transform, advice, recall, other
- decision (10): answer, compute, recall, clarify, decline, language, chart, design, convert, timer
- format (6): line, paragraph, steps, list, code, value
- length (4): brief (≤16 reply tokens), short (17–48), medium (49–112), long (>112)
- tone (6): warm, cool, earth, night, vivid, soft
- level (3): simple, standard, technical
- reasoning (2): direct, stepwise
- mode (4, per token): prose, code, math, list
- pick (4, per token, not part of the register): none, label, value, topic

The first five turn heads are the 0.7 heads with their classes unchanged. The seven turn heads together have 43 classes. The register has 47 entries.

## Helm circuit

Let `h_t` be the residual stream after block `plan_layer` at position `t`, before any steering is added.

**Turn mean.** As in 0.7: at a USER token the sum and count are zero and the USER position is not added; every later token that is not ASSISTANT is added. At an ASSISTANT position `a`, `m = sum / count` over `u < s < a`, where `u` is the last USER position; zero when the count is zero or no USER precedes. The sum is float64.

**Turn heads**, at an ASSISTANT position `a`:

```
z = silu(W_t · concat(RMSNorm_a(h_a), RMSNorm_m(m)))     W_t: 1024 → 256, no bias; both norms weight [512], eps 1e-5
logits_k = W_k z + b_k      k in {intent, decision, format, length, tone, level, reasoning}; W_k: 256 → K_k, with bias
p = concat_k softmax(logits_k)                                                       [43]
```

**Mode head**, at every position `t`:

```
mode_logits_t = W_m · RMSNorm_mode(h_t) + b_m        W_m: 512 → 4, with bias; norm weight [512], eps 1e-5
```

The label of `mode_logits_t` is the mode of the token at `t + 1`, the token being predicted. It depends on tokens up to `t` only.

**Pick head**, as in 0.7: `pick_logits_t = W_p · RMSNorm_p(h_t) + b_p`, `W_p: 512 → 4`, with bias.

**Overrides** (optional, per reply). For a forced turn head `k` with class `c`, the `k` segment of `p` is replaced by `one_hot(c)` at the ASSISTANT position. For a forced mode with class `c`, the mode segment of the register is `one_hot(c)` at every reply token. The un-overridden probabilities are still reported.

**Register.** Let `a` be the last ASSISTANT position with `a ≤ t`. If no END token lies at a position `e` with `a < e ≤ t`, then

```
r_t = concat(p(a), softmax(mode_logits_t))      [47]
```

otherwise `r_t = 0`. The register is set at ASSISTANT, held through the reply, and zero again from the reply's END on. Its entries, in order: intent 0–11, decision 12–21, format 22–27, length 28–31, tone 32–37, level 38–40, reasoning 41–42, mode 43–46. Text without an ASSISTANT token has no register. `r_t` is detached: no gradient flows from the steering path into the heads.

**Steering.** For every block `l` with `plan_layer < l < L` (blocks 8–11), before block `l`:

```
x = x + W_l r_t                                       W_l: 47 → 512, no bias
```

and inside block `l`, after `hidden = silu(W_gate u) ⊙ (W_up u)` and before `W_down`, if `helm_gate`:

```
hidden = hidden ⊙ (1 + tanh(G_l r_t))                 G_l: 47 → 1408, no bias; computed in float32
```

With every `W_l` and `G_l` at zero the network equals the backbone without steering. `steering = False` leaves out both the added term and the gate.

**Gold registers in training.** Per reply, with probability `gold_mix`, the turn segment of the register is the labelled one-hot classes of each head that has a label; independently, with the same probability, the mode segment at every reply token is the labelled one-hot mode. The heads' own distributions are unchanged and still receive their own loss. At inference `gold_mix = 0`.

**Conversion from 0.7 or 0.8** (`training/v2/convert.py`). Backbone tensors, `sense.*`, and Plan's trunk, norms, five heads and Pick head are copied under `helm.*` names; Plan's steering matrix `[512, 38]` becomes the first 38 columns of `helm.steer.l.weight` `[512, 47]`. The remaining columns, every gate, `helm.level.*`, `helm.reasoning.*`, `helm.mode_norm.*` and `helm.mode.*` are new: the gates and the extra steering columns are zero, the heads small random. Vault and LoRA tensors are dropped. The converter refuses to write a checkpoint when the converted network and the source network without Vault and LoRA differ by more than 1e-3 in any logit on a fixed token sequence.

## Manifest

The manifest `model-<type>.json` sits beside `model.<type>` (`model.f16`, `model.q8`, `model.q4`) and the shared `tokenizer.json`:

```json
{
  "format": "franok-echo-v4",
  "weights": "f16",
  "embed": "f16",
  "config": { "...": "Config fields", "helm": { "turn_heads": { "intent": ["chat", "..."], "...": [] }, "mode": ["prose", "code", "math", "list"], "gate": true } },
  "tensors": { "embed": { "offset": 0, "bytes": 0, "shape": [16384, 512], "type": "f16" } },
  "bytes": 0,
  "sha256": "..."
}
```

- `weights` is the weights type of the file: `f16`, `q8` or `q4`. `embed` is `f16` in an F16 file and `q8` in Q8 and Q4 files.
- `config` carries the `Config` fields as `to_dict()` writes them, except that `helm_gate` is folded into `helm`: `helm.turn_heads` maps each of the seven head names to its class names in order, `helm.mode` lists the four mode classes, and `helm.gate` is a boolean. A loader accepts the manifest only if `helm.turn_heads` has exactly the keys intent, decision, format, length, tone, level, reasoning, each with a non-empty list of non-empty names, and `helm.mode` is a non-empty list of names.
- `tensors` maps each name to `offset` and `bytes` in the weights file, `shape` and `type`. Every tensor starts at a multiple of 16 bytes; padding is zero.
- `bytes` is the size of the weights file and `sha256` its digest. The exporter writes no file of 100,000,000 bytes or more.

## Weights file

**Tensors and order.** The backbone tensors come first, in the order and with the shapes of the 0.8 `franok-echo-v3` layout (`training/sixth/export.py`), without any `vault.*` or `lora.*` tensor and without any `plan.*` or `sense.*` tensor. The Helm and Sense tensors follow, in this order:

```
helm.norm_a.weight [512]            helm.norm_m.weight [512]            helm.trunk.weight [256, 1024]
helm.<head>.weight [K, 256]         helm.<head>.bias [K]                for the seven heads in the order of the register
helm.mode_norm.weight [512]         helm.mode.weight [4, 512]           helm.mode.bias [4]
helm.pick_norm.weight [512]         helm.pick.weight [4, 512]           helm.pick.bias [4]
helm.steer.l.weight [512, 47]       for l = 8 … 11
helm.gate.l.weight [1408, 47]       for l = 8 … 11, only when helm.gate is true
sense.salience [16384]              sense.project.weight [96, 512]      sense.lang.weight [2, 512]    sense.lang.bias [2]
```

**Types.**

| Type | What it holds |
|---|---|
| `f16` | Every tensor, `embed` and the Helm and Sense tensors included, as an IEEE half of the float32 master, little-endian. A value that does not fit a half is an error. This is the full-precision release; the float32 master is a training artifact and is not published. |
| `q8`, `q4` | The backbone matrices as in 0.6: groups of 32 values, a float32 scale and signed 8-bit codes (`q8`) or two biased 4-bit codes per byte (`q4`). `embed` is `q8` in both. Norms, biases, the small delta-mixer tensors (gate projection, convolution, decay), Echo biases, and every `helm.*` and `sense.*` tensor stay float32. |

A loader widens `f16` tensors to float32 when it reads them and runs the same kernels as for float32. The trained models' weights files measure: `f16` 98,359,616 bytes, `q8` 57,667,792 bytes, `q4` 37,679,312 bytes.

## Runtime contract

- The runtime reads exactly seven turn heads and one mode head, at most 64 register classes, and the Helm tensors by the names above. A module that does not export enough circuit slots is refused.
- At a USER token it resets the Helm sum, count and Pick tags. At each later user-message token it adds the residual to the sum and tags the token. At ASSISTANT it computes the turn heads, applies forced classes, and stores the turn segment of the register. At every token it computes the mode head and sets the mode segment. END clears the register and a held mode force.
- A forced turn head applies at the next ASSISTANT token only. A forced mode holds until END or until it is replaced. The force API takes a head index and a class plus one; zero is off.
- Before each steered block the runtime adds `W_l r_t` to the residual and scales the feed-forward hidden units by `1 + tanh(G_l r_t)`.
- For a Helm model, Echo keys and values are kept as float32.
- A state snapshot holds the Helm sum, count, probabilities, register, activity flag, mode probabilities and Pick logits, and has snapshot version 2 (a v4 model has no Vault state). The 0.6 to 0.8 manifests (`franok-echo-v1` to `v3`) continue to load.

## Browser worker protocol additions (web/worker.mjs ↔ web/app.mjs)

Everything in the [0.7](0.7.md) and [0.8](0.8.md) specifications stays, with Plan read as Helm. Additions:

- `ready` gains `hasHelm: boolean` and `planNames: string[]`, the head names in register order; `plan` lists `intent`, `decision`, `format`, `length`, `tone`, `level`, `reasoning` with their class names, then `mode` and `pick`.
- `generate.force` may name any of the seven turn heads or `mode`, with a zero-based class index. A force requires that the last token of `ids` is ASSISTANT.
- The `plan` event holds `{top, p}` for each turn head and the forced class per head.

## Tests

`tests/v2_model.py` checks that a converted model equals the plain network, that `step()` equals the parallel forward with and without forcing, that no output at position `t` changes when later tokens change, that zero-initialised steering leaves the logits unchanged and trained steering changes them when a head is forced or when steering is turned off, that the register is zero outside replies and one-hot where forced, the parameter count, the size limit, and the export round trip for all three types. `tests/v2_wasm_reference.py` and `tests/test_v2_wasm.mjs` run the WASM engine against the PyTorch step reference on 64 fixed tokens with forced classes, and check logits, head probabilities, the register and Pick tags, snapshot restore, and the manifest checks above.
