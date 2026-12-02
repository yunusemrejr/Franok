# Training Franok 0.7

Franok's 0.6 weights were built from random initialization: a byte-level tokenizer fitted to the project's own sample, pretraining on the next token, then supervised fine-tuning (SFT) on conversations. Version 0.7 does not train a new backbone. It starts from the released 0.6 F32 export, freezes every 0.6 tensor, and trains only the Plan, Pick and Sense parameters added on top. The 0.6 stages are described here because they produced the network that 0.7 steers; the [data guide](data.md) lists the sources and the synthetic families.

## Chat layout and loss

[`chat_ids`](../training/sixth/prepare.py) and [the browser prompt builder](../web/session.mjs) use this layout:

```text
BOS EN|TR [SYSTEM system-text END]
USER user-text END ASSISTANT reply END
USER user-text END ASSISTANT reply END ...
```

Square brackets mark the optional system turn. The generation prompt stops after the final `ASSISTANT` marker, and `END` terminates the reply. A plain pretraining document is `BOS EN|TR text END`. Pretraining predicts every shifted target. SFT uses cross-entropy on the shifted mask: only assistant reply tokens and their own `END` count, not role markers, user or system text, or padding. Each optimizer step sums the microbatch losses and divides by the total number of scored targets in that batch.

The 0.7 rows reuse this layout unchanged. Plan is read at the ASSISTANT marker and the register follows the reply until its END.

## How the 0.6 backbone was trained

[The trainer](../training/sixth/train.py) memory-maps each prepared source and draws a random contiguous window of `seq + 1` tokens for each row; the extra token supplies the last target. Draws are seeded by step. The trainer uses each source's available token count `Nᵢ` at startup and its nominal weight `wᵢ` from the manifest. The epoch cap downweights sources that would otherwise repeat too often: with expected token budget `B` and cap `E`, it computes `cᵢ = min(wᵢ, E · Nᵢ / B)`, then samples with `pᵢ = cᵢ / sum(c)`. Defaults are `B = 5,000,000,000` and `E = 4`. This caps weights before normalization, not actual passes. Renormalization can raise `pᵢ B / Nᵢ` above `E`, and random sampling and the wall-clock budget can change realized exposure. The trainer logs the resulting probabilities and expected passes.

On CUDA the training path uses bfloat16 autocast, the chunked gated delta kernel from `flash-linear-attention`, and compiled PyTorch FlexAttention for the local window. Whole-model compilation is a separate optional flag. The default global gradient norm limit is 1.0. Fixed validation windows yield a mean token loss for each source; the unweighted mean across sources selects `best`.

[`optim.py`](../training/sixth/optim.py) sends hidden `nn.Linear` weights whose shorter dimension is at least 16 to Muon. Muon uses a momentum buffer (default 0.95), forms a Nesterov-style update, applies five bfloat16 Newton–Schulz iterations, and scales the resulting update by `sqrt(max(1, rows / columns))`. AdamW handles all other parameters, including the two narrow gating projections per delta mixer, the tied embedding, depthwise convolution weights, norms, decay parameters and Echo biases. AdamW uses `β₁ = 0.9`, `β₂ = 0.95` and is fused on CUDA. Weight decay applies only to linear weights. An all-AdamW run is available with `--opt adamw`.

Both optimizers use the same warmup–stable–decay multiplier. At zero-based step `s` and elapsed wall time `t` in a budget `T`, it is

```text
min(1, (s + 1) / warmup_steps) × min(1, (1 − t/T) / decay_frac),  t < T
```

Defaults are 200 warmup steps, a decay over the final 20% of the wall-clock budget, base learning rates of 0.02 for Muon and 0.003 for AdamW, and weight decay of 0.1. A short run can enter the decay interval before step-based warmup finishes. `--resume` restores weights, optimizer state, step, seed and elapsed training time. `--init` loads weights and configuration only and starts a fresh optimizer and schedule.

The short SFT set packs whole conversations into 2,048-token rows, with a fresh BOS for each conversation and zero loss on padding. The long set joins separate conversations of the same language under one BOS and one system prompt, then pads each session to 8,192 tokens. It discards a component over 1,320 tokens after removing its prefix, starts a new group before adding a 21st conversation or exceeding the 8,000-token base budget, and keeps a final group only if it has at least six conversations. Every fifth assembled session (starting with the first) adds a locker-number exchange near the opening and asks for the number again at the end. That pair and the other replies use the same assistant-only mask.

## Training Plan and Pick

Plan training converts the released 0.6 F32 export first. The converter copies the 0.6 tensors unchanged and adds the Plan and Pick tensors in the shapes and initialization order of the [0.7 specification](spec/0.7.md); the four steering matrices start at zero. It then checks that the converted model reproduces the 0.6 logits exactly.

```sh
python -m training.seventh.convert --manifest web/model-f32.json --weights PATH_OR_URL --out run-init
python -m training.seventh.data --out "$DATA"
python -m training.seventh.train --data "$DATA" --init run-init --minutes 45 --out run-plan
```

`--weights` is the 0.6 `model.f32` file or its HTTPS URL. The check compares logits on a fixed token sequence before training begins. `training.seventh.data` builds the rows; its arguments are described in the [data guide](data.md#rows-for-plan-and-pick).

`training/seventh/train.py` sets `requires_grad_(False)` on every 0.6 parameter and trains only `plan.*`, which includes the Pick head. `h_t` is the residual after layer 8, before steering. The loss has three parts:

**The heads learn what kind of reply the message asks for.** Each ASSISTANT position carries five labels, that is, the intent, decision, format, length and tone described in the [architecture guide](architecture.md#the-two-07-circuits). The loss is the cross-entropy of each labelled position, averaged over the labelled positions of that head, and the five averages are added. Positions with no label, and whole heads with no label in a row, are ignored.

```text
L_heads = Σ_k  mean_{t labelled for k}  −log p_k(y_t | x)
```

**Pick learns which words the app should reuse.** Every user-message token carries one of four classes: none, label, value, topic. The mean cross-entropy over labelled tokens is added to the same loss. Positions outside user messages are ignored.

```text
L_pick = mean_{t labelled}  −log p_pick(y_t | x)
```

**The steering matrices learn how the register should change the reply.** For the language-model part of the loss, the register at each reply token comes from the model's own head probabilities, with the gradient stopped, so the heads are not asked to predict the loss of the text they describe. The targets are the assistant reply tokens and their END, as in 0.6. With probability 0.2 per reply, the format and length segments of the register are replaced by the gold one-hot labels before they steer, so a head that is still weak early in training does not hide the signal the steering matrix needs.

```text
L_lm = −Σ_{t in reply and END} log p(y_t | x, r)
L    = L_heads + L_pick + L_lm
```

The 0.6 network never receives gradients. `L_lm` trains the steering matrices; `L_heads` and `L_pick` train the Plan and Pick parameters.

Training uses AdamW with peak learning rate `1e-3`, weight decay `0.01` on matrices but not on norms or biases, gradient clipping at norm 1.0, 50 warmup steps, and a linear decay over the final 20% of the wall-clock budget. The batch is 65,536 tokens, built from microbatches of 8 rows, the sequence length is 2,048, and the default seed is 1842. Every 250 steps the trainer evaluates 512 validation rows and reports per-head accuracy, per-class recall and a confusion matrix, plus the decision thresholds and the language-model loss with steering on and off; the validation score (the five head losses plus the steering-on loss) selects `best`. `--resume OUT/latest` continues a run with its optimizer, data position and elapsed time.

`--heads-only` runs only the blocks up to `plan_layer`, trains the Plan trunk, heads, norms and Pick on their own losses, and leaves the steering matrices at zero. It needs no GPU and is the quick check that the labels and the head code agree before a full run. `--gold-mix` changes the 0.2 probability; a value of 0 turns the gold replacement off.

## Training Sense

Sense trains on the released 0.6 tied embedding, which stays frozen. A message's token embeddings are pooled with a learned importance per vocabulary entry, projected to a 96-number vector, and scaled to unit length. A second linear head sees the plain mean embedding and returns English/Turkish probabilities.

**The meaning loss pulls translations together.** Each source record holds an English text and a Turkish text with the same meaning, and some records hold two such pairs. For every row in a batch, the other rows with the same record ID are its positives. The loss is the symmetric InfoNCE loss with temperature 0.07: it raises the score of positives and lowers it for every other row in the batch.

```text
sim(i,j) = meaning_i · meaning_j / 0.07
L_meaning(i) = −log  Σ_{j ∈ P(i)} exp(sim(i,j))  +  log  Σ_{j ∈ batch} exp(sim(i,j))
L = ½ (mean_i L_meaning(i) + mean_j L_meaning(j)) + L_language
L_language = mean_i  −log p_lang(l_i | x_i)
```

The language label comes from which column the text was drawn from: English texts are class 0 and Turkish texts class 1. The two directions make the loss symmetric. A record is sampled in one of six column pairs — question with its own paragraph, or question or answer with its translation — so a batch holds the pairings the sources provide.

The trainer uses AdamW with learning rate 0.003, weight decay 0.001, batch 128 and 3,000 steps on four CPU threads; the rate follows a cosine curve to 25% of its peak. Validation uses the first five modes on held-out rows; it reports the meaning validation NLL, top-1 retrieval within the validation set, language accuracy on ordinary and short texts, and retrieval scores on eight fixture suites. The best step by validation NLL is written under `--out`. `--into` merges that head into a converted 0.7 checkpoint, which stamps the Sense tensor names and keeps the rest of the checkpoint unchanged.

```sh
python -m training.seventh.sense --out sense.safetensors --into run-init
```

The command downloads or reuses the SQuAD, Tatoeba and OpenOrca-Turkish sources, prepares them to fixed token arrays in a scratch folder, and reuses those arrays on a second run when `--scratch` names the same folder and the tokenizer hash matches. `--timing` runs 20 steps without validation or output; `--steps` and `--batch` set the training length and batch.

## Export and evaluation

[The exporter](../training/sixth/export.py) writes the 0.7 weights as `franok-echo-v2`. Every `plan.*` and `sense.*` tensor stays in float32 in the Q4, Q8 and F32 formats; the 0.6 tensors follow the format's quantization as before. It checks the tensor names, shapes and offsets against the specification and records a SHA-256 for the asset.

The 0.7 exports are Q4 36.5 MB, Q8 56.5 MB, F32 195.6 MB. The Plan and Pick run used 8,060 rows of 2,048 tokens, 353 steps over 23,134,208 tokens in 35.1 minutes on one Colab T4; held-out accuracy was intent 92.2%, decision 96.2%, shape 87.1%, size 78.5%, tone 88.6%, and the reply loss was 1.5042 with steering on and 1.5709 with it off, over 327,991 held-out reply tokens. Conversation and long-session scores were not measured for 0.7: the blind-judge comparison needs a larger GPU than the T4 this release was trained on. The [0.7 report](evaluation/v7/final.md) has the full tables.

## Run measurements

- 0.6 pretraining: 4,436 steps, 2,325,741,568 tokens, 180.13 minutes. Short SFT: 258 steps, 135,266,304 tokens, 12.02 minutes. Long-session SFT: 124 steps, 65,011,712 tokens, 6.04 minutes.
- 0.6 held-out pretraining mean: 2.0827 nats. Per-source losses are in the [0.6 evaluation](evaluation/v6/final.md#training).
- Sense: 3,000 steps in 32.36 seconds on four CPU threads, best step 2,700. Validation meaning NLL 0.4573, top-1 retrieval 4,625/5,120. Language accuracy 19,222/19,266 (99.77%) on ordinary texts and 5,284/5,292 (99.85%) on short texts. On 736 retrieval queries, hybrid ranking puts the right turn first 486 times (66.0%), meaning alone 375 times (51.0%) and words alone 400 times (54.3%).
- 0.6 conversation and long-session evaluation: blind-judge RUBRIC 29/50 on the main set; needle recall 0/24 exact per language at each tested length with Echo on or off. See the [0.6 evaluation](evaluation/v6/final.md).

The [0.6 Colab steps](#reproducing-the-06-stages) still describe how the released backbone was made. The Sense numbers above are the trained head in [sense.json](evaluation/v7/sense.json); the Plan run is in the [0.7 report](evaluation/v7/final.md).

## Reproducing the 0.6 stages

Use a CUDA GPU runtime with PyTorch, `flash-linear-attention`, NumPy, safetensors, tokenizers, Hugging Face Hub, requests and PyArrow available. Run from the project root so the scripts can find their `tests/` fixtures. Put the pinned `sources.json` in the data output directory before preparation to reuse the same inputs. The SFT preparation also needs the filtered 0.5 archive containing `data/conversations2.jsonl`. Keep the data and checkpoint directories on persistent storage or copy the outputs off the VM before it expires.

```sh
# DATA is the data directory, with the pinned sources.json already in it.
python -m training.sixth.prepare --out "$DATA"
python -m training.sixth.train --manifest "$DATA/manifest.json" --minutes 120 --out run

# ARCHIVE points to the filtered 0.5 tarball.
python -m training.sixth.sft --out "$DATA" --archive "$ARCHIVE"

# Read SHORT_ROWS and LONG_ROWS from short.rows and long.rows in sft-manifest.json.
# Set SFT_MINUTES and LONG_MINUTES to the desired stage budgets in minutes.
python -m training.sixth.train --sft "$DATA/sft-tokens.bin" "$DATA/sft-mask.bin" --rows "$SHORT_ROWS" --seq 2048 --init run/best --minutes "$SFT_MINUTES" --out run-sft
python -m training.sixth.train --sft "$DATA/sft-long-tokens.bin" "$DATA/sft-long-mask.bin" --rows "$LONG_ROWS" --seq 8192 --init run-sft/latest --minutes "$LONG_MINUTES" --out run-long

python -m training.sixth.export --run run-long/latest --out export --weights q4 --embed 8
python -m training.sixth.export --run run-long/latest --out export --weights q8 --embed 8
```

These are example settings, not a log of the release run. Adjust `--batch-tokens` and `--micro-rows` for GPU memory; the resulting batch row count must be an integer multiple of the effective microbatch rows. `--tokenizer-only` stops preparation after fitting and measuring the two tokenizer sizes. To refit from existing tokenizer samples, run `python -m training.sixth.tokenizer "$DATA/tokenizer-samples" --out "$DATA"`. For a synthetic throughput check, run `python -m training.sixth.train --smoke` (optionally `--no-echo` or `--compile`).

For a CLI-managed Colab session, the helper in `work/v6/remote.py` sends the source bundle and requested extra files to the VM, unpacks them in a fixed working directory, and starts a named detached stage with a log and PID file. Include `training/fourth` and `training/fifth` as extra sources for SFT preparation; the automatic bundle does not include those filter helpers. Check the named log and keep the manifests and checkpoints before starting the dependent stage. The exporter writes a weight blob and tensor manifest with the model config, offsets, types, asset length and SHA-256.
