#!/usr/bin/env bash
# Round 2 L4 pipeline: Stage 1.5 Knowledge+Code Anneal -> Lean Crisp V2 SFT + export
# -> Round 2 Logic Anneal + Lean Crisp Logic SFT + export -> Matched Helm Control (--no-steer) + export.
set -uo pipefail

live() {
  local p=$1
  [ -n "$p" ] || return 1
  local s
  s=$(ps -o stat= -p "$p" 2>/dev/null)
  [ -n "$s" ] && [ "${s#Z}" = "$s" ]
}

echo "== waiting for l4r2prep if still running $(date -u +%H:%M)"
while live "$(cat l4r2prep.pid 2>/dev/null || true)"; do sleep 15; done

test -f /content/v2/know-anneal/manifest.json || { echo "MISSING /content/v2/know-anneal/manifest.json"; exit 1; }
test -f /content/v2/sft-r2-general-merged/tokens.u16 || { echo "MISSING /content/v2/sft-r2-general-merged"; exit 1; }
test -f /content/v2/sft-r2-logic-merged/tokens.u16 || { echo "MISSING /content/v2/sft-r2-logic-merged"; exit 1; }

VAL_GEN=$(python3 -c 'import json; print(json.load(open("/content/v2/sft-r2-general/stats.json"))["val_rows"])')
VAL_LOG=$(python3 -c 'import json; print(json.load(open("/content/v2/sft-r2-logic/stats.json"))["val_rows"])')
echo "VAL_GEN=$VAL_GEN VAL_LOG=$VAL_LOG"

# Stage 1.5: Knowledge + Code Anneal (75 min on L4 from cpt-best)
echo "== know-anneal-run $(date -u +%H:%M)"
python -m training.v2.train \
  --cpt /content/v2/know-anneal/manifest.json \
  --init /content/v2/backups/cpt-best --out /content/v2/know-anneal-run \
  --minutes 40 --expected-tokens 470000000 --micro-rows 16 \
  --lr-scale 0.25 --warmup-steps 40 --decay-frac 0.5 --eval-every 50 || exit 1
mkdir -p /content/v2/backups
rm -rf /content/v2/backups/know-anneal-best
cp -a /content/v2/know-anneal-run/best /content/v2/backups/know-anneal-best
echo "STAGE-KNOW-ANNEAL-DONE $(date -u +%H:%M)"

# Stage 2a: Franok V2 Round 2 Lean Crisp SFT (Helm)
echo "== sft-v2-r2 $(date -u +%H:%M)"
python -m training.v2.train \
  --sft /content/v2/sft-r2-general-merged --val-rows "$VAL_GEN" \
  --init /content/v2/know-anneal-run/best --out /content/v2/sft-v2-r2 \
  --epochs 2 --micro-rows 16 --lr-scale 0.15 --warmup-steps 80 --eval-every 100 \
  --gold-mix 0.3 --aux-weight 0.1 || exit 1
echo "== sense-v2-r2 $(date -u +%H:%M)"
python training/v2/run_2_0/sense.py --run /content/v2/sft-v2-r2/best --scratch /content/v2/sense-scratch || exit 1
echo "== export-v2-r2 $(date -u +%H:%M)"
python -m training.v2.export --run /content/v2/sft-v2-r2/best --out /content/v2/exports/v2-r2 --weights f16 q8 q4 || exit 1
echo "STAGE-V2-R2-DONE $(date -u +%H:%M)"

# Stage 3a: Round 2 Logic Anneal (40 min from know-anneal-best so Logic inherits all factual+code knowledge!)
echo "== logic-anneal-r2 $(date -u +%H:%M)"
python -m training.v2.train \
  --cpt /content/v2/logic/manifest.json \
  --init /content/v2/know-anneal-run/best --out /content/v2/logic-anneal-r2 \
  --minutes 40 --expected-tokens 120000000 --micro-rows 16 \
  --lr-scale 0.2 --warmup-steps 40 --decay-frac 0.6 --eval-every 50 || exit 1

# Stage 3b: Franok V2-Logic Round 2 Lean Crisp SFT (Helm, matched lr_scale=0.15)
echo "== sft-logic-r2 $(date -u +%H:%M)"
python -m training.v2.train \
  --sft /content/v2/sft-r2-logic-merged --val-rows "$VAL_LOG" \
  --init /content/v2/logic-anneal-r2/best --out /content/v2/sft-logic-r2 \
  --epochs 2 --micro-rows 16 --lr-scale 0.15 --warmup-steps 80 --eval-every 100 \
  --gold-mix 0.3 --aux-weight 0.1 || exit 1
echo "== sense-logic-r2 $(date -u +%H:%M)"
python training/v2/run_2_0/sense.py --run /content/v2/sft-logic-r2/best --scratch /content/v2/sense-scratch || exit 1
echo "== export-logic-r2 $(date -u +%H:%M)"
python -m training.v2.export --run /content/v2/sft-logic-r2/best --out /content/v2/exports/v2-logic-r2 --weights f16 q8 q4 || exit 1
echo "STAGE-LOGIC-R2-DONE $(date -u +%H:%M)"

# Stage 2b: Matched Helm Control (--no-steer) against Round 2 V2
echo "== sft-v2-r2-ctrl $(date -u +%H:%M)"
python -m training.v2.train \
  --sft /content/v2/sft-r2-general-merged --val-rows "$VAL_GEN" \
  --init /content/v2/know-anneal-run/best --out /content/v2/sft-v2-r2-ctrl \
  --epochs 2 --micro-rows 16 --lr-scale 0.15 --warmup-steps 80 --eval-every 100 \
  --gold-mix 0.3 --aux-weight 0.1 --no-steer || exit 1
echo "== export-ctrl-r2 $(date -u +%H:%M)"
python -m training.v2.export --run /content/v2/sft-v2-r2-ctrl/best --out /content/v2/exports/v2-r2-ctrl --weights q4 || exit 1
echo "ALL-ROUND2-DONE $(date -u +%H:%M)"
