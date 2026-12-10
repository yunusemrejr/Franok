# Training Franok 2

Franok 2 and Franok 2 Logic start from the trained 0.8 backbone and keep training it. The backbone itself was built from random initialization in 0.6: a byte-level tokenizer fitted to the project's own sample, pretraining on the next token, then supervised fine-tuning (SFT) on conversations. For 2.0 the pipeline is: convert the 0.8 weights into the Franok 2 layout, continue pretraining on a larger and broader mix, anneal on knowledge text, fine-tune on conversations while Helm learns its decisions, tune a copy for logic, and export. The [data guide](data.md) lists the sources and the generators; the [architecture guide](architecture.md#helm-decides-how-to-reply) explains Helm.

All stages run through three scripts in [`training/v2`](../training/v2): `convert.py`, `train.py` (continued pretraining with `--cpt`, SFT with `--sft`) and `export.py`. Warm-starting saves most of the budget: the 0.8 backbone saw 2.33 billion tokens on an A100, and relearning it would cost the whole GPU allowance of a Colab session. New data is the main lever.

## Chat layout and loss

[`chat_ids`](../training/sixth/prepare.py) and [the browser prompt builder](../web/session.mjs) use this layout:

```text
BOS EN|TR [SYSTEM system-text END]
USER user-text END ASSISTANT reply END
USER user-text END ASSISTANT reply END ...
```

Square brackets mark the optional system turn. The generation prompt stops after the final `ASSISTANT` marker, and `END` terminates the reply. A plain pretraining document is `BOS EN|TR text END`. Pretraining predicts every shifted target. SFT uses cross-entropy on the shifted mask: only assistant reply tokens and their own `END` count, not role markers, user or system text, or padding. Each optimizer step sums the microbatch losses and divides by the total number of scored targets in that batch.

Helm reads the ASSISTANT marker and follows the reply until its END, so the rows keep this layout unchanged. SFT rows add labels beside the tokens: one array of 2,048 × 9 small integers per row, holding the seven turn labels at each ASSISTANT position, the mode of the next token at each reply position, and the Pick class of each user-message token; 255 means no label. The [data guide](data.md#helm-labels) describes how the labels are made.

## Stage 0: conversion

```sh
python -m training.v2.convert --manifest model-f32.json --weights model.f32 --out run-init --check-tokens tokens.u16
```

`--manifest` and `--weights` are the 0.8 f32 export (or a 0.7 one), as files or HTTPS URLs; the weights size and SHA-256 must match the manifest. The converter copies the backbone and Sense tensors, copies Plan's trunk, norms, heads and Pick head into Helm (Plan's 38 steering columns become the first 38 of Helm's 47), drops Vault and the LoRA bank, starts every gate and the steering columns of the new classes at zero, and initialises the new heads (`level`, `reasoning`, `mode`) with small random values. It then runs a fixed token sequence through both networks and stops if any logit differs by more than 1e-3 from the source network without Vault and LoRA. On the 0.8.0 export the converted network passed this check, and has 49,179,685 parameters. `--check-tokens` also reports the mean next-token loss of the converted network on a token file. The converted 0.8 network scores 2.572 on the continued-pretraining validation mix (15 sources).

## Stage 1: continued pretraining

```sh
python -m training.v2.prepare --set cpt --out "$DATA"
python -m training.v2.train --cpt "$DATA/manifest.json" --init run-init --out run-cpt --minutes 200
```

[`prepare.py`](../training/v2/prepare.py) builds per-source token streams with the 0.6 pipeline, for a default budget of 2.4 billion tokens (`--budget-tokens` changes it); the mix is in the [data guide](data.md#continued-pretraining-mix). The trainer reuses the 0.6 machinery described below: random contiguous windows per source, an epoch cap on small sources, Muon on the hidden matrices and AdamW on the rest, a warmup–stable–decay schedule tied to the wall-clock budget. One step is 524,288 tokens: 256 windows of 2,048 in microbatches of 32. The settings that differ from 0.6:

| Setting | 0.6 pretraining | Franok 2 continued pretraining |
| --- | --- | --- |
| Starting point | random | the converted 0.8 weights (`--init`) |
| Learning rates | Muon 0.02, AdamW 0.003 | the same base values 0.01 and 0.0015, times `--lr-scale 0.5`: Muon 0.005, AdamW 0.00075 |
| Warmup | 200 steps | 300 steps |
| Decay | final 20% of the budget | final 25% (`--decay-frac 0.25`) |
| Epoch cap | expected 5.0B tokens, cap 4 passes | expected 2.4B tokens (`--expected-tokens`), cap 4 passes |

The first validation runs before any update, so the log shows at once whether the new data makes the model forget. Validation reports the mean next-token loss of each validation source; the unweighted mean selects `best`. `best` starts as the converted weights and is replaced whenever validation improves.

Continued pretraining carries no head labels. Helm's heads therefore learn nothing in this stage, and the steering and gate maps are trained only through the language-model loss: inside the chat-formatted text of the mix, the register is made from the heads' own probabilities. The stage exists to give the backbone more and broader text. The run processed 1,709,703,168 tokens in 3,261 steps and 200 minutes on one A100 GPU; the mean held-out loss fell from 2.572 to 2.068. Per source, start to end: finemath 2.44 to 1.90, wiki-en 3.11 to 2.61, wiki-tr 2.86 to 2.42, python-code 1.17 to 0.96, fineweb-tr 3.48 to 3.09. The sampling shares are in the [data guide](data.md#continued-pretraining-mix).

**Knowledge anneal.** Before fine-tuning, the run continued for 40 minutes on 322,961,408 tokens (616 steps), starting from the stage 1 best checkpoint, with simple-English Wikipedia, science QA text and short code added to the mix. Its mean held-out loss on the wider mix was 2.103 (wiki-simple 2.26, science-qa 2.09, code-short 0.93).

```sh
python training/v2/run_2_0/rows.py cpt --out "$KNOW" --replay-dir "$DATA" --tokenizer tokenizer.json
python -m training.v2.train --cpt "$KNOW/manifest.json" --init run-cpt/best --out run-anneal \
  --minutes 40 --expected-tokens 470000000 --micro-rows 16 --lr-scale 0.25 --warmup-steps 40 --decay-frac 0.5
```

## Stage 2: SFT with Helm

```sh
python training/v2/run_2_0/rows.py sft --variant general --out "$ROWS" --tokenizer tokenizer.json \
  --teacher "$TEACHER"/*.jsonl --logic logic-rows/general.jsonl --eval-prompts eval/v2/prompts.jsonl \
  --public-budget-tokens 12000000 --max-reply-tokens 300 --teacher-repeat 4
python -m training.v2.train --sft "$ROWS-merged" --init run-anneal/best --out run-sft \
  --epochs 2 --micro-rows 16 --lr-scale 0.15 --warmup-steps 80 --gold-mix 0.3 --aux-weight 0.1
python -m training.v2.train --sft "$ROWS-merged" --init run-anneal/best --out run-sft-control \
  --epochs 2 --micro-rows 16 --lr-scale 0.15 --warmup-steps 80 --gold-mix 0.3 --aux-weight 0.1 --no-steer
```

The exact scripts of the 2.0.0 run, with their paths and stage order, are in [`training/v2/run_2_0`](../training/v2/run_2_0/README.md).

The SFT rows come from [`sft.py`](../training/v2/sft.py): `tokens.u16`, `mask.u8` and `labels.u8`, each row 2,048 tokens. 87 rows are held out for validation. Rows are drawn in shuffled epochs from a fixed seed. The backbone is unfrozen. One step is 131,072 tokens (64 rows, in microbatches of 16); the learning rates are scaled by `--lr-scale 0.15`, warmup is 80 steps, and the schedule is the same warmup–stable–decay one.

**The reply loss trains the language model; the head losses train the decisions.** The loss is the reply cross-entropy plus 0.1 (`--aux-weight`) times the sum of nine head cross-entropies: the seven turn heads, the mode head and the Pick head. Each head loss is the mean over the positions where its label exists. Positions without a label, and heads without a label in a row, are ignored.

```text
L = L_reply + 0.1 · ( Σ_k  mean_{t labelled for k}  −log p_k(y_t | x) )         k over 7 turn heads, mode, pick
```

**The register is made from the model's own probabilities, with some gold.** The register is detached, so the reply loss does not bend the heads. During SFT each reply's turn segment is replaced by its gold labels with probability `--gold-mix` (default 0.3), and independently its mode segment is replaced by the gold mode of each token with the same probability. Early in training the heads are weak, and a register made only from them would hide the signal the steering maps need. The probability falls linearly to zero at 70% of the run, so the last 30% trains on the register the model writes at inference.

Every 100 steps the trainer validates on the held-out rows: the reply loss with the register on and with it off, per-head accuracy over the labelled positions, and the Frobenius norm of each layer's steering and gate maps, which shows how far Helm has moved the blocks it feeds. `best` is the checkpoint with the lowest reply loss. The SFT set is 10,195 rows (20.8 million tokens); the two epochs took 316 steps. The final held-out reply loss is 1.5069 with steering on and 1.5172 with it off. Head accuracy on the labelled held-out positions: 99.1% intent, 98.0% decision, 86.0% format, 84.4% length, 100.0% tone, 99.4% level, 96.6% reasoning, 98.5% mode and 99.7% pick.

**The control run keeps the register out of the network.** The third command repeats the SFT with `--no-steer`: same rows, same schedule, same heads and head losses, but the register never reaches blocks 9 to 12 (counting from one), and `best` is chosen by the reply loss with the register off. Helm stays in a release only if the steered run beats this control on the evaluation suite. On the evaluation suite the control scores 53 of 200, against 61 for Franok 2 Q4; for that evaluation its steering and gate tensors are zeroed.

## Stage 3: Franok 2 Logic

Franok 2 Logic starts from the Franok 2 weights and takes one further step: one epoch of logic SFT. A separate STEM anneal was tried first and not shipped.

```sh
python training/v2/run_2_0/rows.py sft --variant logic --out "$ROWS_LOGIC" --tokenizer tokenizer.json \
  --teacher "$TEACHER"/*.jsonl --logic logic-rows/logic.jsonl --eval-prompts eval/v2/prompts.jsonl \
  --public-budget-tokens 14000000 --max-reply-tokens 300 --teacher-repeat 4
python -m training.v2.train --sft "$ROWS_LOGIC-merged" --init run-sft/best --out run-logic-sft \
  --epochs 1 --micro-rows 16 --lr-scale 0.1 --warmup-steps 80 --gold-mix 0.3 --aux-weight 0.1
```

**An anneal on STEM text, tried and not shipped.** A 307-million-token STEM anneal (40 minutes) followed by two epochs of logic SFT scored 59 of 200; three epochs scored 55. Starting Logic from the finished Franok 2 scored 67 of 200, so the shipped Logic model has no separate anneal. The anneal mix is described in the [data guide](data.md).

**One epoch of logic SFT.** 10,914 rows (22.3 million tokens, 12.3 million of them scored) at `--lr-scale 0.1`: 170 steps in 3.2 minutes. The rows are verified step-by-step logic, maths and computer-science solutions (40k generated and checked by solvers: propositions, syllogisms, knights and knaves, ordering, number theory, counting, base conversion, boolean, traces, big-O, equations, calculus and sequences), MetaMathQA, orca-math, NuminaMath, code, factual QA, teacher rows repeated four times, and Turkish chat. The held-out reply loss is 1.0494 with the register on and 1.0567 off.

## Stage 4: Sense and export

Sense is copied from 0.8 at conversion, but the embedding table it reads keeps training. Sense was retrained on each variant's final embedding with [`training.seventh.sense`](../training/seventh/sense.py) before export (see [Training Sense](#training-sense)), using [`training/v2/run_2_0/sense.py`](../training/v2/run_2_0/sense.py), which refuses a head below 440 of 736 hybrid top-1. Both models score 493 of 736.

```sh
python -m training.v2.export --run run-sft/best --out export-v2
python -m training.v2.export --run run-logic-sft/best --out export-v2-logic
```

[The exporter](../training/v2/export.py) writes `model.f16`, `model.q8` and `model.q4` with a manifest each, in the [`franok-echo-v4`](spec/franok-echo-v4.md) format. F16 is the IEEE half of the float32 master and is the full-precision release; the master is not published. Q8 and Q4 quantize the backbone matrices in groups of 32 as in 0.6. Helm and Sense tensors stay float32 in Q8 and Q4. The exporter refuses to write a file of 100,000,000 bytes or more. Both trained models have these sizes: F16 98,359,616 bytes, Q8 57,667,792, Q4 37,679,312. The browser engine matches the PyTorch model to a largest logit difference of 1.2e-5 over 64 steps in F16, measured on the network converted from 0.8.0. Each of the six files is then run through the evaluation suite in `eval/v2`; the scores are in the [2.0.0 release notes](releases/2.0.0.md).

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


## Earlier versions

Version 0.7 froze the 0.6 network and trained only Plan, Pick and Sense on top of it, on 8,060 rows of 2,048 tokens for 35.1 minutes on one Colab T4; held-out reply loss was 1.5042 with steering on and 1.5709 with it off. Version 0.8 added Vault and the LoRA bank to the same backbone. The [0.7 report](evaluation/v7/final.md) has the 0.7 tables, and the [0.6 evaluation](evaluation/v6/final.md) the 0.6 ones.

0.6 measurements: pretraining 4,436 steps, 2,325,741,568 tokens, 180.13 minutes; short SFT 258 steps, 135,266,304 tokens, 12.02 minutes; long-session SFT 124 steps, 65,011,712 tokens, 6.04 minutes; held-out pretraining mean 2.0827 nats. Sense: 3,000 steps in 32.36 seconds on four CPU threads, best step 2,700, validation meaning NLL 0.4573, top-1 retrieval 4,625/5,120, language accuracy 99.77% on ordinary and 99.85% on short texts.

The commands that produced the 0.6 weights:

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
