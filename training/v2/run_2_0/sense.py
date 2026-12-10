#!/usr/bin/env python3
"""Retrain Sense heads on a Franok V2 checkpoint's final tied embedding and merge them back atomically."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="V2 checkpoint folder (model.safetensors, config.json, tokenizer.json)")
    p.add_argument("--scratch", type=Path, required=True, help="Scratch directory (reusable across v2 and v2-logic)")
    p.add_argument("--steps", type=int, default=3000)
    args = p.parse_args()

    ckpt = args.run / "model.safetensors"
    tok = args.run / "tokenizer.json"
    if not ckpt.is_file():
        raise SystemExit(f"Missing checkpoint: {ckpt}")
    args.scratch.mkdir(parents=True, exist_ok=True)
    emb_path = args.scratch / f"{args.run.parent.name}-emb.f32"
    out_st = args.scratch / f"{args.run.parent.name}-sense.safetensors"

    with safe_open(ckpt, framework="pt") as f:
        keys = set(f.keys())
        emb_key = "embed.weight" if "embed.weight" in keys else ("tok.weight" if "tok.weight" in keys else None)
        if not emb_key:
            raise SystemExit(f"Cannot find embedding weight in {sorted(keys)[:10]}")
        emb = f.get_tensor(emb_key).float().cpu().numpy()
        np.ascontiguousarray(emb, dtype="<f4").tofile(emb_path)
        print(f"Extracted {emb_key} {emb.shape} -> {emb_path}", flush=True)

    cmd = [
        sys.executable, "-m", "training.seventh.sense",
        "--out", str(out_st),
        "--embedding", str(emb_path),
        "--tokenizer", str(tok),
        "--scratch", str(args.scratch / "prep"),
        "--steps", str(args.steps),
        "--threads", "4",
    ]
    subprocess.run(cmd, check=True)

    report = json.loads(out_st.with_suffix(".json").read_text())
    score = report.get("retrieval", {}).get("total", {})
    print(f"Sense report: {score}", flush=True)
    if score.get("queries") == 736 and score.get("hybrid_top1", 0) < 440:
        raise SystemExit(f"Sense failed 440/736 gate: {score}")

    # Backup pre-sense checkpoint once
    backup = args.run.with_name(args.run.name + "-presense")
    if not backup.exists():
        shutil.copytree(args.run, backup)

    with safe_open(out_st, framework="pt") as sf:
        trained = {k: sf.get_tensor(k) for k in sf.keys()}
    with safe_open(ckpt, framework="pt") as src:
        src_keys = set(src.keys())
        if "helm.trunk.weight" not in src_keys or not trained.keys() <= src_keys:
            raise SystemExit(f"Checkpoint {ckpt} missing helm or sense keys: {trained.keys() - src_keys}")
        for k, v in trained.items():
            if tuple(src.get_slice(k).get_shape()) != tuple(v.shape):
                raise SystemExit(f"Shape mismatch for {k}")
        tensors = {k: src.get_tensor(k) for k in src_keys - trained.keys()}
        meta = src.metadata()

    tmp = ckpt.with_suffix(".safetensors.tmp")
    save_file(tensors | trained, tmp, metadata=meta)
    tmp.replace(ckpt)
    print(f"Merged {len(trained)} Sense tensors into {ckpt}", flush=True)


if __name__ == "__main__":
    main()
