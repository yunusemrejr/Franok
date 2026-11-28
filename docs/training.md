# Training Franok 0.6

Franok starts with randomly initialized weights and a byte-level tokenizer fitted to its own training sample. Pretraining learns to predict the next token across text, code and dialogue. Supervised fine-tuning (SFT) keeps the conversation in the input but scores only what the assistant should say. The long SFT rows include examples where an answer depends on a turn outside the 512-token attention window.

## Chat layout and loss

[`chat_ids`](../training/sixth/prepare.py) and [the browser prompt builder](../web/session.mjs) use this layout:

```text
BOS EN|TR [SYSTEM system-text END]
USER user-text END ASSISTANT reply END
USER user-text END ASSISTANT reply END ...
```

Square brackets mark the optional system turn. The generation prompt stops after the final `ASSISTANT` marker, and `END` terminates the reply. A plain pretraining document is `BOS EN|TR text END`. Pretraining predicts every shifted target. SFT uses cross-entropy on the shifted mask: only assistant reply tokens and their own `END` count, not role markers, user or system text, or padding. Each optimizer step sums the microbatch losses and divides by the total number of scored targets in that batch.

## Pretraining

[The trainer](../training/sixth/train.py) memory-maps each prepared source and draws a random contiguous window of `seq + 1` tokens for each row; the extra token supplies the last target. Draws are seeded by step. The trainer uses each source's available token count `Nᵢ` at startup and its nominal weight `wᵢ` from the manifest. The epoch cap downweights sources that would otherwise repeat too often: with expected token budget `B` and cap `E`, it computes `cᵢ = min(wᵢ, E · Nᵢ / B)`, then samples with `pᵢ = cᵢ / sum(c)`. Defaults are `B = 5,000,000,000` and `E = 4`. This caps weights before normalization, not actual passes. Renormalization can raise `pᵢ B / Nᵢ` above `E`, and random sampling and the wall-clock budget can change realized exposure. The trainer logs the resulting probabilities and expected passes.

On CUDA the training path uses bfloat16 autocast, the chunked gated delta kernel from `flash-linear-attention`, and compiled PyTorch FlexAttention for the local window. Whole-model compilation is a separate optional flag. The default global gradient norm limit is 1.0. Fixed validation windows yield a mean token loss for each source; the unweighted mean across sources selects `best`.

## Optimizer and schedule

[`optim.py`](../training/sixth/optim.py) sends hidden `nn.Linear` weights whose shorter dimension is at least 16 to Muon. Muon uses a momentum buffer (default 0.95), forms a Nesterov-style update, applies five bfloat16 Newton–Schulz iterations, and scales the resulting update by `sqrt(max(1, rows / columns))`. AdamW handles all other parameters, including the two narrow gating projections per delta mixer, the tied embedding, depthwise convolution weights, norms, decay parameters and Echo biases. AdamW uses `β₁ = 0.9`, `β₂ = 0.95` and is fused on CUDA. Weight decay applies only to linear weights. An all-AdamW run is available with `--opt adamw`.

Both optimizers use the same warmup–stable–decay multiplier. At zero-based step `s` and elapsed wall time `t` in a budget `T`, it is

```text
min(1, (s + 1) / warmup_steps) × min(1, (1 − t/T) / decay_frac),  t < T
```

Defaults are 200 warmup steps, a decay over the final 20% of the wall-clock budget, base learning rates of 0.02 for Muon and 0.003 for AdamW, and weight decay of 0.1. A short run can enter the decay interval before step-based warmup finishes. `--resume` restores weights, optimizer state, step, seed and elapsed training time. `--init` loads weights and configuration only and starts a fresh optimizer and schedule.

## Short and long supervised rows

The short set packs whole conversations into 2,048-token rows, with a fresh BOS for each conversation and zero loss on padding. The long set joins separate conversations of the same language under one BOS and one system prompt, then pads each session to 8,192 tokens. It discards a component over 1,320 tokens after removing its prefix, starts a new group before adding a 21st conversation or exceeding the 8,000-token base budget, and keeps a final group only if it has at least six conversations. Every fifth assembled session (starting with the first) adds a locker-number exchange near the opening and asks for the number again at the end. That pair and the other replies use the same assistant-only mask.

The [SFT builder](../training/sixth/sft.py) writes fixed-width uint16 token files, matching uint8 masks and `sft-manifest.json`. The trainer shuffles rows by seeded epoch and reads `seq − 1` input tokens from each fixed `seq`-wide row. Selection and contamination checks are described in [Training data](data.md#supervised-conversations).

## Reproduce on Colab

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

For a CLI-managed Colab session, the helper in `work/v6/remote.py` sends the source bundle and requested extra files to the VM, unpacks them in a fixed working directory, and starts a named detached stage with a log and PID file. Include `training/fourth` and `training/fifth` as extra sources for SFT preparation; the automatic bundle does not include those filter helpers. Check the named log and keep the manifests and checkpoints before starting the dependent stage. The [exporter](../training/sixth/export.py) writes a weight blob and tensor manifest with the model config, offsets, types, asset length and SHA-256.

## Run measurements

- Pretraining: 4,436 steps, 2,325,741,568 tokens, 180.13 minutes. Short SFT: 258 steps, 135,266,304 tokens, 12.02 minutes. Long-session SFT: 124 steps, 65,011,712 tokens, 6.04 minutes.
- Held-out pretraining mean: 2.0827 nats. Per-source losses are in the [evaluation](evaluation/v6/final.md#training).
- Conversation and long-session evaluation: blind-judge RUBRIC 29/50 on the main set; needle recall 0/24 exact per language at each tested length with Echo on or off. See the [evaluation](evaluation/v6/final.md).
