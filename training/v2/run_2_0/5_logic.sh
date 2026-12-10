set -uo pipefail
TOK=/content/v2/exports/v2-r2s/tokenizer.json
echo "== prep sft-r3-logic $(date -u +%H:%M)"
rm -rf /content/v2/sft-r3-logic /content/v2/sft-r3-logic-merged
python training/v2/run_2_0/rows.py sft --variant logic --out /content/v2/sft-r3-logic --tokenizer "$TOK" \
  --teacher work/v2/teacher/*.jsonl --logic /content/v2/logic-rows/logic.jsonl --eval-prompts eval/v2/prompts.jsonl \
  --cache /content/v2/sft-cache --public-budget-tokens 14000000 --max-reply-tokens 300 --teacher-repeat 4 2>&1 | tail -4 || exit 1
VAL=$(python3 -c 'import json; print(json.load(open("/content/v2/sft-r3-logic/stats.json"))["val_rows"])')
run() {  # name init epochs lr
  echo "== sft-$1 $(date -u +%H:%M)"
  python -m training.v2.train --sft /content/v2/sft-r3-logic-merged --val-rows "$VAL" --init "$2" --out /content/v2/sft-$1 \
    --epochs $3 --micro-rows 16 --lr-scale $4 --warmup-steps 80 --eval-every 100 --gold-mix 0.3 --aux-weight 0.1 || exit 1
  python training/v2/run_2_0/sense.py --run /content/v2/sft-$1/best --scratch /content/v2/sense-scratch-$1 || exit 1
  python -m training.v2.export --run /content/v2/sft-$1/best --out /content/v2/exports/$1 --weights f16 q8 q4 || exit 1
  echo "STAGE-$1-DONE $(date -u +%H:%M)"
}
run logic-r3a /content/v2/logic-anneal-r2/best 3 0.15
run logic-r3b /content/v2/sft-v2-r2/best 1 0.1
echo "LOGIC-R3-DONE $(date -u +%H:%M)"
