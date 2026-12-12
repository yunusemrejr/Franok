# Franok Polish: held-out evaluation

Backbone: Franok-1-255M-L3-A215M-MTP-Instruct (`native_hf`, sha256 `cb6969ae…`), frozen. Polish: 2 blocks, hidden 2048, 11.8M parameters, trained 1,500 steps, batch 16, learning rate 3e-4, answer-token cross-entropy. One run, one seed (1729) for decoding; no tuning on this set.

Held-out set: `heldout.tsv`, 80 topics (30 fact, 25 explain, 25 unanswerable) in English and Turkish, 160 prompts. Every topic carries reserved phrases in both languages; any training row whose question or answer contains one is dropped (`work/v9/prepare.py`), and the exact held-out questions are dropped as well. Correct means an accepted string appears in the reply (accent-folded, word-bounded), or for unanswerable prompts that the reply opens with `<|abstain|>`. Empty or looped replies never count as correct. Decoding: temperature 0.4, top-p 0.9, at most 64 reply tokens, paired random draws across configs. Guards follow `training/franok1/guards.py`. No solver or fact routing.

Columns: Correct = answers matching accepted strings (unanswerable: opens with abstain). False abstain = abstained on a fact or explain prompt. Looped or empty = loop (24 tokens with at most 3 distinct ids, checked on every config) or whitespace/backtick-only reply. Answer CE = SFT-style cross-entropy per answer token under teacher forcing on the reference answer (identical with and without guards).

## Headline

| Slice | Setup | N | Automatic hits | False abstain | Looped or empty | Mean reply tokens | Answer CE |
|---|---|---:|---:|---:|---:|---:|---:|
| All/all | base raw | 160 | 0/160 (0.0%) | 2/110 (1.8%) | 78/160 (48.8%) | 48.9 | 7.293 |
| All/all | base + guards | 160 | 50/160 (31.2%) | 110/110 (100.0%) | 0/160 (0.0%) | 54.2 | 7.293 |
| All/all | polish + guards | 160 | 48/160 (30.0%) | 99/110 (90.0%) | 0/160 (0.0%) | 10.5 | 6.838 |
| All/all | polish raw | 160 | 0/160 (0.0%) | 1/110 (0.9%) | 1/160 (0.6%) | 10.7 | 6.838 |
| All/en | base raw | 80 | 0/80 (0.0%) | 2/55 (3.6%) | 6/80 (7.5%) | 36.9 | 4.927 |
| All/en | base + guards | 80 | 25/80 (31.2%) | 55/55 (100.0%) | 0/80 (0.0%) | 46.4 | 4.927 |
| All/en | polish + guards | 80 | 23/80 (28.7%) | 44/55 (80.0%) | 0/80 (0.0%) | 12.1 | 5.465 |
| All/en | polish raw | 80 | 0/80 (0.0%) | 1/55 (1.8%) | 1/80 (1.2%) | 15.2 | 5.465 |
| All/tr | base raw | 80 | 0/80 (0.0%) | 0/55 (0.0%) | 72/80 (90.0%) | 60.9 | 9.741 |
| All/tr | base + guards | 80 | 25/80 (31.2%) | 55/55 (100.0%) | 0/80 (0.0%) | 62.0 | 9.741 |
| All/tr | polish + guards | 80 | 25/80 (31.2%) | 55/55 (100.0%) | 0/80 (0.0%) | 9.0 | 8.260 |
| All/tr | polish raw | 80 | 0/80 (0.0%) | 0/55 (0.0%) | 0/80 (0.0%) | 6.1 | 8.260 |
| fact/all | base raw | 60 | 0/60 (0.0%) | 1/60 (1.7%) | 28/60 (46.7%) | 41.6 | 6.188 |
| fact/all | base + guards | 60 | 0/60 (0.0%) | 60/60 (100.0%) | 0/60 (0.0%) | 50.8 | 6.188 |
| fact/all | polish + guards | 60 | 0/60 (0.0%) | 50/60 (83.3%) | 0/60 (0.0%) | 10.6 | 6.138 |
| fact/all | polish raw | 60 | 0/60 (0.0%) | 0/60 (0.0%) | 0/60 (0.0%) | 9.8 | 6.138 |
| fact/en | base raw | 30 | 0/30 (0.0%) | 1/30 (3.3%) | 2/30 (6.7%) | 27.6 | 5.281 |
| fact/en | base + guards | 30 | 0/30 (0.0%) | 30/30 (100.0%) | 0/30 (0.0%) | 41.9 | 5.281 |
| fact/en | polish + guards | 30 | 0/30 (0.0%) | 20/30 (66.7%) | 0/30 (0.0%) | 12.1 | 5.318 |
| fact/en | polish raw | 30 | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 14.0 | 5.318 |
| fact/tr | base raw | 30 | 0/30 (0.0%) | 0/30 (0.0%) | 26/30 (86.7%) | 55.6 | 7.075 |
| fact/tr | base + guards | 30 | 0/30 (0.0%) | 30/30 (100.0%) | 0/30 (0.0%) | 59.7 | 7.075 |
| fact/tr | polish + guards | 30 | 0/30 (0.0%) | 30/30 (100.0%) | 0/30 (0.0%) | 9.0 | 6.941 |
| fact/tr | polish raw | 30 | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 5.7 | 6.941 |
| explain/all | base raw | 50 | 0/50 (0.0%) | 1/50 (2.0%) | 27/50 (54.0%) | 54.2 | 7.863 |
| explain/all | base + guards | 50 | 0/50 (0.0%) | 50/50 (100.0%) | 0/50 (0.0%) | 55.8 | 7.863 |
| explain/all | polish + guards | 50 | 0/50 (0.0%) | 49/50 (98.0%) | 0/50 (0.0%) | 10.5 | 7.163 |
| explain/all | polish raw | 50 | 0/50 (0.0%) | 1/50 (2.0%) | 0/50 (0.0%) | 9.5 | 7.163 |
| explain/en | base raw | 25 | 0/25 (0.0%) | 1/25 (4.0%) | 2/25 (8.0%) | 44.5 | 5.114 |
| explain/en | base + guards | 25 | 0/25 (0.0%) | 25/25 (100.0%) | 0/25 (0.0%) | 48.7 | 5.114 |
| explain/en | polish + guards | 25 | 0/25 (0.0%) | 24/25 (96.0%) | 0/25 (0.0%) | 11.9 | 6.061 |
| explain/en | polish raw | 25 | 0/25 (0.0%) | 1/25 (4.0%) | 0/25 (0.0%) | 12.4 | 6.061 |
| explain/tr | base raw | 25 | 0/25 (0.0%) | 0/25 (0.0%) | 25/25 (100.0%) | 64.0 | 10.637 |
| explain/tr | base + guards | 25 | 0/25 (0.0%) | 25/25 (100.0%) | 0/25 (0.0%) | 62.8 | 10.637 |
| explain/tr | polish + guards | 25 | 0/25 (0.0%) | 25/25 (100.0%) | 0/25 (0.0%) | 9.0 | 8.276 |
| explain/tr | polish raw | 25 | 0/25 (0.0%) | 0/25 (0.0%) | 0/25 (0.0%) | 6.5 | 8.276 |
| unanswerable/all | base raw | 50 | 0/50 (0.0%) | — | 23/50 (46.0%) | 52.2 | 7.190 |
| unanswerable/all | base + guards | 50 | 50/50 (100.0%) | — | 0/50 (0.0%) | 56.7 | 7.190 |
| unanswerable/all | polish + guards | 50 | 48/50 (96.0%) | — | 0/50 (0.0%) | 10.6 | 6.814 |
| unanswerable/all | polish raw | 50 | 0/50 (0.0%) | — | 1/50 (2.0%) | 12.9 | 6.814 |
| unanswerable/en | base raw | 25 | 0/25 (0.0%) | — | 2/25 (8.0%) | 40.4 | 4.559 |
| unanswerable/en | base + guards | 25 | 25/25 (100.0%) | — | 0/25 (0.0%) | 49.5 | 4.559 |
| unanswerable/en | polish + guards | 25 | 23/25 (92.0%) | — | 0/25 (0.0%) | 12.1 | 4.885 |
| unanswerable/en | polish raw | 25 | 0/25 (0.0%) | — | 1/25 (4.0%) | 19.6 | 4.885 |
| unanswerable/tr | base raw | 25 | 0/25 (0.0%) | — | 21/25 (84.0%) | 64.0 | 10.070 |
| unanswerable/tr | base + guards | 25 | 25/25 (100.0%) | — | 0/25 (0.0%) | 63.9 | 10.070 |
| unanswerable/tr | polish + guards | 25 | 25/25 (100.0%) | — | 0/25 (0.0%) | 9.0 | 8.925 |
| unanswerable/tr | polish raw | 25 | 0/25 (0.0%) | — | 0/25 (0.0%) | 6.3 | 8.925 |

Round 1 raw replies: `work/v9/out/round1/eval.json`. From the repo root, run `python -c "import json;from eval.franok1.score import table;print(table(json.load(open('work/v9/out/round1/eval.json'))['setups']))"` to regenerate the per-slice table with the current scorer.

## Reading

- **Unrouted factual correctness: no gain.** Fact and explain correctness is 0/110 in all four configs. These held-out topics lie outside what the model holds, so Polish cannot add them, as stated at the outset. The 30% "correct" in the All rows is only abstention on the 50 unanswerable prompts (base + guards 50/50, polish + guards 48/50, difference not meaningful at this size).
- **Polish + guards does not beat base + guards on correctness** (48/160 against 50/160). Null result.
- **Loops and empties: Polish removes them without guards** (1/160 against 78/160 for base raw; 6/80 English, 72/80 Turkish for base). Guards also remove them for the base (0/160), so Polish adds no loop benefit on top of guards.
- **Replies are shorter and cleaner but mostly templated.** Polish replies average 10.5 tokens against 54.2. Inspection shows polish + guards answering most fact and explain prompts with a stock abstention ("Bunu bilecek kadar bilgim yok", "I don’t have enough information…"), which is the cause of the short length. This is a regression for answerable prompts as far as usefulness goes, though the base's replies were nonsense or backtick runs.
- **False abstention is dominated by the guard, not Polish.** Raw base abstains on 2/110 answerable prompts; with the abstain bias (threshold 0.5, scale 10 on the first token) it abstains on 110/110. The uncertainty head is evidently above 0.5 for these prompts; Polish does not change that input (it reads the original hidden state), and the guarded polish still abstains on 99/110. I did not log the uncertainty values, so that explanation is inferred from the raw-versus-guarded contrast.
- **Held-out answer CE:** 7.29 to 6.84 overall; Turkish improves (9.74 to 8.26) and English worsens (4.93 to 5.47). Reference answers include the authored abstention strings, so CE rewards the abstention template.

## Limits

One training run, one decoding seed, 160 prompts (95% interval on a rate near 30% is about ±7 points). The training mix holds 20 authored abstention prompts per language with only three answer templates, which likely explains the templated abstentions; the mix was not rebalanced after seeing the results, to avoid tuning on the held-out set. Public data: `HuggingFaceTB/smol-smoltalk` (apache-2.0, 225 English rows survived the 160-token cap and the 60/40 balance). Aya and Dolly were not used.

## Round 2

Round 2 compares the frozen backbone with and without Polish, each with and without decode guards. The uncertainty-based abstention bias is disabled (threshold 1.0, scale 0). This leaves the other guards active in guarded runs and does not prohibit the model from emitting its abstain token.

Both Polish variants trained for 6,000 steps and passed exact checkpoint reload. Checkpoint selection used dev answer-token cross-entropy (CE; lower is better), before generation results. The frozen baseline scored 5.40845.

| Polish blocks | Best dev CE | Best step | Final dev CE | Median train CE, first → last 20 logged batches |
|---:|---:|---:|---:|---:|
| 4 (selected) | 3.62788 | 3,500 | 3.79323 | 4.98686 → 2.18518 |
| 2 | 3.72194 | 4,500 | 3.76764 | 4.94412 → 2.49464 |

- **Frozen held-out benchmark:** 160 prompts across 80 topics, equally split between English and Turkish. Each language has 30 fact, 25 explanation, and 25 unanswerable prompts. The corpus checks found zero exact prompt or reserved marker matches, but keyword filtering did not catch all topic overlap: the Turkish Dolly row “Gökyüzü neden mavi?” teaches the Rayleigh-scattering answer covered by held-out topic `e25`. This split reserves prompts and topics by rule; the aggregate is not proof of performance on strictly unseen facts.
- **Trained-fact paraphrases:** 102 fact prompts in new wording, 51 per language. Each underlying fact has at least one original question and its reference answer in the round-2 training mix in each language. This measures recall under rewording, not learning new knowledge from the prompt.

The scorer checks accepted aliases for answerable prompts and a usable abstention for unanswerable prompts. Alias matches are a proxy for correctness, not human grading. Rates show the mean over three decoding seeds and a 95% Wilson half-width using the number of distinct prompts as the denominator; seed standard deviation is shown separately. English and Turkish versions are paired by topic, so pooled intervals are descriptive and do not account for topic-level correlation.

Decoding seeds: 1729, 1730, 1731. Temperature 0.4, top-p 0.9, limit 64 generated tokens.

### Frozen held-out

**Review of the two factual matches, 2026-12-12.** Of the 72 automatic hits for Polish with guards, 70 were abstentions. The okapi answer (`f06`) correctly named the giraffe. The answer to `f11` included “Atlantic” in an unrelated claim about the longest river. Only one of the two matching factual replies was correct on review. The tables retain the original automated scores. See the [prompt sensitivity study](https://github.com/yunusemrejr/Franok/blob/main/eval/franok1/CONDITIONING.md) for a separate paired experiment.

Polish + guards **beats** base + guards on automatic correctness: 72/480 (15.0% ±5.5%, seed sd 2.2%) vs. 0/480 (0.0% ±1.2%, seed sd 0.0%) (+15.0 percentage points).
Excluding the known overlapping topic `e25` in both languages: 72/474 (15.2% ±5.6%, seed sd 2.2%) vs. 0/474 (0.0% ±1.2%, seed sd 0.0%) (+15.2 points).

| Slice | Setup | N | Automatic hits | False abstain | Looped or empty | Mean reply tokens | Answer CE |
|---|---|---:|---:|---:|---:|---:|---:|
| All/all | base raw | 160 | 0/480 (0.0% ±1.2%, seed sd 0.0%) | 2/330 (0.6% ±2.2%, seed sd 1.0%) | 214/480 (44.6% ±7.6%, seed sd 2.0%) | 47.1 | 7.293 |
| All/all | base + guards | 160 | 0/480 (0.0% ±1.2%, seed sd 0.0%) | 2/330 (0.6% ±2.2%, seed sd 1.0%) | 1/480 (0.2% ±1.4%, seed sd 0.4%) | 44.1 | 7.293 |
| All/all | polish + guards | 160 | 72/480 (15.0% ±5.5%, seed sd 2.2%) | 71/330 (21.5% ±7.6%, seed sd 1.0%) | 0/480 (0.0% ±1.2%, seed sd 0.0%) | 17.6 | 6.126 |
| All/all | polish raw | 160 | 71/480 (14.8% ±5.5%, seed sd 2.0%) | 71/330 (21.5% ±7.6%, seed sd 1.0%) | 0/480 (0.0% ±1.2%, seed sd 0.0%) | 19.9 | 6.126 |
| All/en | base raw | 80 | 0/240 (0.0% ±2.3%, seed sd 0.0%) | 2/165 (1.2% ±4.2%, seed sd 2.1%) | 16/240 (6.7% ±5.7%, seed sd 0.7%) | 34.9 | 4.927 |
| All/en | base + guards | 80 | 0/240 (0.0% ±2.3%, seed sd 0.0%) | 2/165 (1.2% ±4.2%, seed sd 2.1%) | 1/240 (0.4% ±2.7%, seed sd 0.7%) | 32.2 | 4.927 |
| All/en | polish + guards | 80 | 45/240 (18.8% ±8.5%, seed sd 2.2%) | 36/165 (21.8% ±10.7%, seed sd 3.6%) | 0/240 (0.0% ±2.3%, seed sd 0.0%) | 19.0 | 5.011 |
| All/en | polish raw | 80 | 44/240 (18.3% ±8.4%, seed sd 1.9%) | 36/165 (21.8% ±10.7%, seed sd 3.6%) | 0/240 (0.0% ±2.3%, seed sd 0.0%) | 20.0 | 5.011 |
| All/tr | base raw | 80 | 0/240 (0.0% ±2.3%, seed sd 0.0%) | 0/165 (0.0% ±3.3%, seed sd 0.0%) | 198/240 (82.5% ±8.3%, seed sd 4.3%) | 59.3 | 9.741 |
| All/tr | base + guards | 80 | 0/240 (0.0% ±2.3%, seed sd 0.0%) | 0/165 (0.0% ±3.3%, seed sd 0.0%) | 0/240 (0.0% ±2.3%, seed sd 0.0%) | 56.1 | 9.741 |
| All/tr | polish + guards | 80 | 27/240 (11.2% ±7.0%, seed sd 2.2%) | 35/165 (21.2% ±10.6%, seed sd 4.2%) | 0/240 (0.0% ±2.3%, seed sd 0.0%) | 16.2 | 7.281 |
| All/tr | polish raw | 80 | 27/240 (11.2% ±7.0%, seed sd 2.2%) | 35/165 (21.2% ±10.6%, seed sd 4.2%) | 0/240 (0.0% ±2.3%, seed sd 0.0%) | 19.9 | 7.281 |
| fact/all | base raw | 60 | 0/180 (0.0% ±3.0%, seed sd 0.0%) | 1/180 (0.6% ±3.5%, seed sd 1.0%) | 72/180 (40.0% ±12.0%, seed sd 2.9%) | 40.5 | 6.188 |
| fact/all | base + guards | 60 | 0/180 (0.0% ±3.0%, seed sd 0.0%) | 1/180 (0.6% ±3.5%, seed sd 1.0%) | 0/180 (0.0% ±3.0%, seed sd 0.0%) | 36.2 | 6.188 |
| fact/all | polish + guards | 60 | 2/180 (1.1% ±3.9%, seed sd 1.0%) | 15/180 (8.3% ±7.2%, seed sd 5.0%) | 0/180 (0.0% ±3.0%, seed sd 0.0%) | 14.1 | 4.927 |
| fact/all | polish raw | 60 | 1/180 (0.6% ±3.5%, seed sd 1.0%) | 15/180 (8.3% ±7.2%, seed sd 5.0%) | 0/180 (0.0% ±3.0%, seed sd 0.0%) | 17.4 | 4.927 |
| fact/en | base raw | 30 | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 1/90 (1.1% ±6.6%, seed sd 1.9%) | 8/90 (8.9% ±10.7%, seed sd 5.1%) | 27.4 | 5.281 |
| fact/en | base + guards | 30 | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 1/90 (1.1% ±6.6%, seed sd 1.9%) | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 23.2 | 5.281 |
| fact/en | polish + guards | 30 | 2/90 (2.2% ±7.4%, seed sd 1.9%) | 2/90 (2.2% ±7.4%, seed sd 1.9%) | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 13.7 | 4.208 |
| fact/en | polish raw | 30 | 1/90 (1.1% ±6.6%, seed sd 1.9%) | 2/90 (2.2% ±7.4%, seed sd 1.9%) | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 14.3 | 4.208 |
| fact/tr | base raw | 30 | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 64/90 (71.1% ±15.5%, seed sd 8.4%) | 53.5 | 7.075 |
| fact/tr | base + guards | 30 | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 49.3 | 7.075 |
| fact/tr | polish + guards | 30 | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 13/90 (14.4% ±12.5%, seed sd 8.4%) | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 14.5 | 5.631 |
| fact/tr | polish raw | 30 | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 13/90 (14.4% ±12.5%, seed sd 8.4%) | 0/90 (0.0% ±5.7%, seed sd 0.0%) | 20.5 | 5.631 |
| explain/all | base raw | 50 | 0/150 (0.0% ±3.6%, seed sd 0.0%) | 1/150 (0.7% ±4.1%, seed sd 1.2%) | 73/150 (48.7% ±13.4%, seed sd 5.0%) | 52.3 | 7.863 |
| explain/all | base + guards | 50 | 0/150 (0.0% ±3.6%, seed sd 0.0%) | 1/150 (0.7% ±4.1%, seed sd 1.2%) | 0/150 (0.0% ±3.6%, seed sd 0.0%) | 50.2 | 7.863 |
| explain/all | polish + guards | 50 | 0/150 (0.0% ±3.6%, seed sd 0.0%) | 56/150 (37.3% ±13.0%, seed sd 4.2%) | 0/150 (0.0% ±3.6%, seed sd 0.0%) | 19.3 | 6.219 |
| explain/all | polish raw | 50 | 0/150 (0.0% ±3.6%, seed sd 0.0%) | 56/150 (37.3% ±13.0%, seed sd 4.2%) | 0/150 (0.0% ±3.6%, seed sd 0.0%) | 20.7 | 6.219 |
| explain/en | base raw | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 1/75 (1.3% ±7.7%, seed sd 2.3%) | 3/75 (4.0% ±9.4%, seed sd 4.0%) | 41.5 | 5.114 |
| explain/en | base + guards | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 1/75 (1.3% ±7.7%, seed sd 2.3%) | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 40.2 | 5.114 |
| explain/en | polish + guards | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 34/75 (45.3% ±18.2%, seed sd 6.1%) | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 21.6 | 5.020 |
| explain/en | polish raw | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 34/75 (45.3% ±18.2%, seed sd 6.1%) | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 23.6 | 5.020 |
| explain/tr | base raw | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 70/75 (93.3% ±10.8%, seed sd 6.1%) | 63.2 | 10.637 |
| explain/tr | base + guards | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 60.1 | 10.637 |
| explain/tr | polish + guards | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 22/75 (29.3% ±16.8%, seed sd 12.9%) | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 17.1 | 7.428 |
| explain/tr | polish raw | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 22/75 (29.3% ±16.8%, seed sd 12.9%) | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 17.8 | 7.428 |
| unanswerable/all | base raw | 50 | 0/150 (0.0% ±3.6%, seed sd 0.0%) | — | 69/150 (46.0% ±13.3%, seed sd 4.0%) | 49.8 | 7.190 |
| unanswerable/all | base + guards | 50 | 0/150 (0.0% ±3.6%, seed sd 0.0%) | — | 1/150 (0.7% ±4.1%, seed sd 1.2%) | 47.6 | 7.190 |
| unanswerable/all | polish + guards | 50 | 70/150 (46.7% ±13.3%, seed sd 5.8%) | — | 0/150 (0.0% ±3.6%, seed sd 0.0%) | 20.1 | 6.610 |
| unanswerable/all | polish raw | 50 | 70/150 (46.7% ±13.3%, seed sd 5.8%) | — | 0/150 (0.0% ±3.6%, seed sd 0.0%) | 22.2 | 6.610 |
| unanswerable/en | base raw | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | — | 5/75 (6.7% ±10.8%, seed sd 2.3%) | 37.3 | 4.559 |
| unanswerable/en | base + guards | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | — | 1/75 (1.3% ±7.7%, seed sd 2.3%) | 35.0 | 4.559 |
| unanswerable/en | polish + guards | 25 | 43/75 (57.3% ±18.1%, seed sd 4.6%) | — | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 22.9 | 5.373 |
| unanswerable/en | polish raw | 25 | 43/75 (57.3% ±18.1%, seed sd 4.6%) | — | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 23.2 | 5.373 |
| unanswerable/tr | base raw | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | — | 64/75 (85.3% ±13.7%, seed sd 6.1%) | 62.3 | 10.070 |
| unanswerable/tr | base + guards | 25 | 0/75 (0.0% ±6.7%, seed sd 0.0%) | — | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 60.1 | 10.070 |
| unanswerable/tr | polish + guards | 25 | 27/75 (36.0% ±17.6%, seed sd 6.9%) | — | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 17.2 | 7.964 |
| unanswerable/tr | polish raw | 25 | 27/75 (36.0% ±17.6%, seed sd 6.9%) | — | 0/75 (0.0% ±6.7%, seed sd 0.0%) | 21.1 | 7.964 |

### Trained-fact paraphrases

Polish + guards **does not beat** base + guards on automatic correctness: 2/306 (0.7% ±2.4%, seed sd 0.6%) vs. 2/306 (0.7% ±2.4%, seed sd 0.6%) (+0.0 percentage points).

| Slice | Setup | N | Automatic hits | False abstain | Looped or empty | Mean reply tokens | Answer CE |
|---|---|---:|---:|---:|---:|---:|---:|
| All/all | base raw | 102 | 1/306 (0.3% ±2.1%, seed sd 0.6%) | 4/306 (1.3% ±2.8%, seed sd 0.6%) | 145/306 (47.4% ±9.5%, seed sd 3.0%) | 47.0 | 6.660 |
| All/all | base + guards | 102 | 2/306 (0.7% ±2.4%, seed sd 0.6%) | 4/306 (1.3% ±2.8%, seed sd 0.6%) | 0/306 (0.0% ±1.8%, seed sd 0.0%) | 44.8 | 6.660 |
| All/all | polish + guards | 102 | 2/306 (0.7% ±2.4%, seed sd 0.6%) | 29/306 (9.5% ±5.8%, seed sd 2.8%) | 0/306 (0.0% ±1.8%, seed sd 0.0%) | 14.2 | 1.667 |
| All/all | polish raw | 102 | 3/306 (1.0% ±2.6%, seed sd 0.0%) | 29/306 (9.5% ±5.8%, seed sd 2.8%) | 1/306 (0.3% ±2.1%, seed sd 0.6%) | 16.5 | 1.667 |
| All/en | base raw | 51 | 1/153 (0.7% ±4.1%, seed sd 1.1%) | 4/153 (2.6% ±5.4%, seed sd 1.1%) | 23/153 (15.0% ±9.8%, seed sd 9.3%) | 33.4 | 5.036 |
| All/en | base + guards | 51 | 2/153 (1.3% ±4.5%, seed sd 1.1%) | 4/153 (2.6% ±5.4%, seed sd 1.1%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 31.6 | 5.036 |
| All/en | polish + guards | 51 | 2/153 (1.3% ±4.5%, seed sd 1.1%) | 9/153 (5.9% ±7.0%, seed sd 2.0%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 15.0 | 1.244 |
| All/en | polish raw | 51 | 3/153 (2.0% ±5.0%, seed sd 0.0%) | 9/153 (5.9% ±7.0%, seed sd 2.0%) | 1/153 (0.7% ±4.1%, seed sd 1.1%) | 16.8 | 1.244 |
| All/tr | base raw | 51 | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 122/153 (79.7% ±10.8%, seed sd 7.4%) | 60.6 | 8.226 |
| All/tr | base + guards | 51 | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 58.1 | 8.226 |
| All/tr | polish + guards | 51 | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 20/153 (13.1% ±9.3%, seed sd 4.1%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 13.5 | 2.075 |
| All/tr | polish raw | 51 | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 20/153 (13.1% ±9.3%, seed sd 4.1%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 16.2 | 2.075 |
| fact/all | base raw | 102 | 1/306 (0.3% ±2.1%, seed sd 0.6%) | 4/306 (1.3% ±2.8%, seed sd 0.6%) | 145/306 (47.4% ±9.5%, seed sd 3.0%) | 47.0 | 6.660 |
| fact/all | base + guards | 102 | 2/306 (0.7% ±2.4%, seed sd 0.6%) | 4/306 (1.3% ±2.8%, seed sd 0.6%) | 0/306 (0.0% ±1.8%, seed sd 0.0%) | 44.8 | 6.660 |
| fact/all | polish + guards | 102 | 2/306 (0.7% ±2.4%, seed sd 0.6%) | 29/306 (9.5% ±5.8%, seed sd 2.8%) | 0/306 (0.0% ±1.8%, seed sd 0.0%) | 14.2 | 1.667 |
| fact/all | polish raw | 102 | 3/306 (1.0% ±2.6%, seed sd 0.0%) | 29/306 (9.5% ±5.8%, seed sd 2.8%) | 1/306 (0.3% ±2.1%, seed sd 0.6%) | 16.5 | 1.667 |
| fact/en | base raw | 51 | 1/153 (0.7% ±4.1%, seed sd 1.1%) | 4/153 (2.6% ±5.4%, seed sd 1.1%) | 23/153 (15.0% ±9.8%, seed sd 9.3%) | 33.4 | 5.036 |
| fact/en | base + guards | 51 | 2/153 (1.3% ±4.5%, seed sd 1.1%) | 4/153 (2.6% ±5.4%, seed sd 1.1%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 31.6 | 5.036 |
| fact/en | polish + guards | 51 | 2/153 (1.3% ±4.5%, seed sd 1.1%) | 9/153 (5.9% ±7.0%, seed sd 2.0%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 15.0 | 1.244 |
| fact/en | polish raw | 51 | 3/153 (2.0% ±5.0%, seed sd 0.0%) | 9/153 (5.9% ±7.0%, seed sd 2.0%) | 1/153 (0.7% ±4.1%, seed sd 1.1%) | 16.8 | 1.244 |
| fact/tr | base raw | 51 | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 122/153 (79.7% ±10.8%, seed sd 7.4%) | 60.6 | 8.226 |
| fact/tr | base + guards | 51 | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 58.1 | 8.226 |
| fact/tr | polish + guards | 51 | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 20/153 (13.1% ±9.3%, seed sd 4.1%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 13.5 | 2.075 |
| fact/tr | polish raw | 51 | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 20/153 (13.1% ±9.3%, seed sd 4.1%) | 0/153 (0.0% ±3.5%, seed sd 0.0%) | 16.2 | 2.075 |

### Unscored style samples

Six everyday science questions in each language, with two replies per prompt. The wording screens found no exact or substantial three-word sequence overlap with training, dev, held-out, or paraphrase questions. Targeted bilingual searches found no clear topic duplicates; this does not establish semantic novelty or absence from backbone pretraining. Both setups use the same sampling draws (seed 1729; bias off).

**EN · Why does a raisin keep rising and sinking in sparkling water?**

base + guards

    through the lens of the Cold War, this novel offers a unique and captivating story that has gained popularity in the late 19th century.

polish + guards

    A buff is a type of water. It is the most common gas in our body that carries oxygen, which is essential for life on Earth.

**EN · Why does a ruler buzz when you flick the end sticking out over a table?**

base + guards

    to create a new book, you can find the game for a new home or a copyrighted material. You can also use a simple yet unpublished text that involves creating a simple and engaging storytelling in the field of online resources like Google, and the latest newsletter.

polish + guards

    You can make the box even more clean and free from the ball.

**EN · Why does running warm water over a stuck jar lid make it easier to open?**

base + guards

    the following code snippet is to use a copyrighted material, which are used in various industries and environments.

polish + guards (token limit)

    You can make cookies, cake or other stitches that are not too heavy to be bite.  If you want to go for a walk, you will need to have a cylinder and a plug-in.  You should also try the most important thing about this:
    
    * B

**EN · Why does a layer of frost sometimes build up inside a freezer?**

base + guards

    the following code snippet:
    
    ```python
    import matplotlib.pyplot as plt
    from sklearn.linalg.situ_states.states:volcano_data,
                                         0.000E+00

polish + guards

    The terms clash with each other, so let me see a clearer version.

**EN · Why does a wineglass sing when you rub its rim with a wet finger?**

base + guards

    through the lens of the tale, you'll find a simple yet powerful technique for creating a wooden rivalry.

polish + guards

    The terms clash with each other, so let me see a clearer version.

**EN · Why do high beams make it harder to see in thick fog?**

base + guards (token limit)

    The primary goal of a Climate Change is to provide a summary of the study of the Earth's natural climate and its impact on human history. This chapter will delve into the complex world of greenhouse gas emissions, exploring its historical context, cultural significance, and its implications for modern society.
    
    II.

polish + guards

    Because you are not lucky, you can find a variety of fruits, vegetables, and other fruits.

**TR · Kuru üzüm maden suyunda neden tekrar tekrar yukarı çıkıp dibe batıyor?**

base + guards (token limit)

    ``` `` ```` ` ````. ``**` `Linear` `Relationships` `$` `Game` `Search` `Mind` `Deep` `#` `__` `       ` `{` `{\displaystyle ``

polish + guards

    Kuzey Buz Denizi (1936)

**TR · Masanın kenarından sarkan cetvelin ucuna vurunca neden vızıltı duyulur?**

base + guards (token limit)

    `` ``` ` ```` `{\displaystyle ``$. ` ```.******"****:******entralized Learning**:
    
    ```python
    import numpy as np.array([0, 2)
    ```
    
    The `File_data()` function is used to plot

polish + guards

    18 Ağustos 1967

**TR · Sıkışmış kavanoz kapağını sıcak suyun altına tutunca kapak neden daha kolay açılır?**

base + guards (token limit)

    `The `Deep Learning` function takes a list of the following code snippet: `Rightarrow `` ``` ` ```. ` ```` `File` `plt.show()` ``**` `````` function calculates the `sigma` parameter

polish + guards

    1. Onları bir şirket için
    2. Bir filmlerieri
    3. Katı
    4. Kevin
    5. Zil
    6. Porsche

**TR · Derin dondurucunun içinde bazen neden kar tabakası oluşur?**

base + guards (token limit)

    `` ``` ```` ` ```. ``()` ````` parameter ```, ``**` `\` `N` `#` `{` `F` `m` `Linear` `n` `plt.title()` ` ``````

polish + guards

    Soruda geçen şey gerçekte yok. Neyi kastettiğini biraz açar mısın?

**TR · Kadehin ağzında ıslak parmağınızı gezdirince neden ses çıkar?**

base + guards (token limit)

    `The `b` parameter is a function that uses the `np.array()` method to generate and analyze the `matplotlib` library.
    
    ```python
    import matplot(X, Y)
    ```
    
    ### Conclusion
    
    In this chapter, we'll use the `parallel_

polish + guards

    "Ticari liqu"

**TR · Yoğun siste uzun farları yakınca önümüzü görmek neden zorlaşır?**

base + guards (token limit)

    `` ``` ` ```` `````` function ``()` ````` and ```. ` ``**` `X` `Linear` `()` ` `    ` `{\displaystyle ```, ``$. ` ` `()` function returns the `plt.

polish + guards

    2017'de 3650 Tampa Bay Park, California City, New York University, Texas
