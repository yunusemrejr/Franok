#!/usr/bin/env bash
# A100: rebuild the Round 2 SFT sets with longer replies (300 tokens) and more teacher weight, after the first prep ends.
# Takes over l4r2prep.pid so a100_round2.sh waits for this rebuild too.
set -uo pipefail
until grep -q "ALL-R2-PREP-DONE" l4r2prep.log 2>/dev/null; do sleep 30; done
echo $$ > l4r2prep.pid
TOK="/content/v2/exports/v2/tokenizer.json"; [ -f "$TOK" ] || TOK="/content/v2/cpt/tokenizer.json"
build() {  # variant logic-rows public-budget repeat
  rm -rf /content/v2/sft-r2-$1 /content/v2/sft-r2-$1-merged
  nice -n 15 python training/v2/run_2_0/rows.py sft --variant $1 --out /content/v2/sft-r2-$1 --tokenizer "$TOK" \
    --teacher work/v2/teacher/*.jsonl --logic /content/v2/logic-rows/$2.jsonl --eval-prompts eval/v2/prompts.jsonl \
    --cache /content/v2/sft-cache --public-budget-tokens $3 --max-reply-tokens 300 --teacher-repeat $4 2>&1 | tail -4 || exit 1
}
build general general 12000000 4
build logic logic 14000000 2
echo "SFT-REDO-DONE $(date -u +%H:%M)"
