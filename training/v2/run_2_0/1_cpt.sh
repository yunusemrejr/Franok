#!/usr/bin/env bash
# A100 session franok-v2a: deps, 0.8 weights -> V2 init, 2.5B-token CPT set, then CPT.
set -uo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc
python -m pip install -q flash-linear-attention safetensors huggingface_hub datasets tokenizers sympy pyarrow zstandard 2>&1 | tail -2
python -c "from huggingface_hub import hf_hub_download as d; [print(d('yunusemrejr/Franok', 'releases/v0.8.0/'+f, local_dir='/content/franok-v2/w08')) for f in ('model.f32','model-f32.json','tokenizer.json')]"
python -m training.v2.convert --manifest /content/franok-v2/w08/releases/v0.8.0/model-f32.json --weights /content/franok-v2/w08/releases/v0.8.0/model.f32 --out /content/v2/init || exit 1
echo "== prep $(date -u +%H:%M)"
python -m training.v2.prepare --set cpt --out /content/v2/cpt --budget-tokens 2500000000 --workers 12 2>&1 | tail -3
echo "== cpt $(date -u +%H:%M)"
python -m training.v2.train --cpt /content/v2/cpt/manifest.json --init /content/v2/init --out /content/v2/cpt-run --minutes 200 --expected-tokens 2400000000 --micro-rows 32
echo "CPT-EXIT $? $(date -u +%H:%M)"
