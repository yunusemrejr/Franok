#!/usr/bin/env bash
# Stage 2 (CPU, during CPT): logic anneal corpus, checked logic rows, knowledge-anneal corpus and round-2 data.
set -uo pipefail
nice -n 15 python -m training.v2.prepare --set logic --out /content/v2/logic --budget-tokens 150000000 --workers 6 2>&1 | tail -3 || exit 1
mkdir -p /content/v2/logic-rows
nice -n 15 python -m training.v2.logic --count 4000 --seed 11 --lang en,tr --out /content/v2/logic-rows/general.jsonl | tail -2 || exit 1
nice -n 15 python -m training.v2.logic --count 40000 --seed 12 --lang en,tr --out /content/v2/logic-rows/logic.jsonl | tail -2 || exit 1
# Build Round 2 Stage 1.5 Knowledge+Code Anneal + Lean Crisp SFT datasets on Colab CPUs while Stage 3 runs on GPU.

TOK="/content/v2/exports/v2/tokenizer.json"
[ -f "$TOK" ] || TOK="/content/v2/cpt/tokenizer.json"

echo "== r2-cpt-prep $(date -u +%H:%M)"
nice -n 15 python training/v2/run_2_0/rows.py cpt \
  --out /content/v2/know-anneal \
  --replay-dir /content/v2/cpt \
  --tokenizer "$TOK" \
  --budget-tokens 450000000 \
  --eval-prompts eval/v2/prompts.jsonl || exit 1
echo "R2-CPT-PREP-DONE $(date -u +%H:%M)"

echo "== r2-sft-general-prep $(date -u +%H:%M)"
nice -n 15 python training/v2/run_2_0/rows.py sft \
  --variant general \
  --out /content/v2/sft-r2-general \
  --tokenizer "$TOK" \
  --teacher work/v2/teacher/*.jsonl \
  --logic /content/v2/logic-rows/general.jsonl \
  --eval-prompts eval/v2/prompts.jsonl \
  --cache /content/v2/sft-cache \
  --public-budget-tokens 12000000 \
  --max-reply-tokens 240 \
  --teacher-repeat 3 || exit 1
echo "R2-SFT-GENERAL-DONE $(date -u +%H:%M)"

echo "== r2-sft-logic-prep $(date -u +%H:%M)"
nice -n 15 python training/v2/run_2_0/rows.py sft \
  --variant logic \
  --out /content/v2/sft-r2-logic \
  --tokenizer "$TOK" \
  --teacher work/v2/teacher/*.jsonl \
  --logic /content/v2/logic-rows/logic.jsonl \
  --eval-prompts eval/v2/prompts.jsonl \
  --cache /content/v2/sft-cache \
  --public-budget-tokens 14000000 \
  --max-reply-tokens 240 \
  --teacher-repeat 2 || exit 1
echo "R2-SFT-LOGIC-DONE $(date -u +%H:%M)"
echo "ALL-R2-PREP-DONE $(date -u +%H:%M)"
