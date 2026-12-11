#!/usr/bin/env python3
"""Export Franok-1 Polish weights to the browser's aligned f16 format."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


CONFIG = {"d_model": 960, "hidden": 2048, "blocks": 2, "eps": 1e-5}  # defaults and the --random parity test
FIXED = {"d_model": 960, "eps": 1e-5}
ALIGNMENT = 256


def tensor_shapes(config):
    d, h = config["d_model"], config["hidden"]
    shapes = {
        "norm.weight": (d,), "gate.weight": (h, d), "up.weight": (h, d),
        "down.weight": (d, h), "alpha": (1,),
    }
    return {f"blocks.{i}.{name}": shape
            for i in range(config["blocks"]) for name, shape in shapes.items()}


def random_tensors(shapes, seed):
    rng = np.random.default_rng(seed)
    tensors = {}
    for name, shape in shapes.items():
        x = rng.standard_normal(shape, dtype=np.float32)
        if name.endswith(".alpha"):
            x = 0.6 + 0.1 * x
        elif name.endswith(".norm.weight"):
            x = 1.0 + 0.1 * x
        else:
            x *= 1.0 / np.sqrt(shape[1])
        tensors[name] = x
    return tensors


def export(out_dir, config, tensors):
    shapes = tensor_shapes(config)
    if set(shapes) != set(tensors):
        raise ValueError(f"Tensor names do not match: missing {sorted(shapes.keys() - tensors.keys())}, "
                         f"extra {sorted(tensors.keys() - shapes.keys())}")
    manifest = {"format": "franok1-polish-v1", "file": "polish.bin",
                "config": config, "tensors": {}}
    blob = bytearray()
    for name, shape in shapes.items():
        tensor = tensors[name]
        if tensor.shape != shape or tensor.dtype != np.float32:
            raise ValueError(f"{name}: expected float32 {shape}, got {tensor.dtype} {tensor.shape}")
        if not np.isfinite(tensor).all() or np.abs(tensor).max() > np.finfo(np.float16).max:
            raise ValueError(f"{name}: values must be finite and representable as float16")
        blob.extend(bytes(-len(blob) % ALIGNMENT))
        packed = tensor.astype("<f2", copy=False).tobytes(order="C")
        manifest["tensors"][name] = {"offset": len(blob), "bytes": len(packed),
                                      "dtype": "f16", "shape": list(shape)}
        blob.extend(packed)
    blob.extend(bytes(-len(blob) % ALIGNMENT))
    manifest.update(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / manifest["file"]).write_bytes(blob)
    (out_dir / "polish.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{out_dir / manifest['file']}: {manifest['bytes']} bytes, sha256 {manifest['sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, help="polish.safetensors")
    parser.add_argument("--config", type=Path, help="defaults to polish_config.json beside the checkpoint")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--random", action="store_true", help="export synthetic parity-test weights")
    parser.add_argument("--seed", type=int, default=42, help="seed for --random")
    args = parser.parse_args()
    if args.random == bool(args.checkpoint) or (args.random and args.config):
        parser.error("choose either a checkpoint (and optional --config) or --random")
    try:
        if args.random:
            config = CONFIG
            tensors = random_tensors(tensor_shapes(config), args.seed)
        else:
            path = args.config or args.checkpoint.with_name("polish_config.json")
            supplied = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(supplied, dict) or set(supplied) != set(CONFIG)
                    or any(type(supplied[k]) is not type(v) or supplied[k] != v for k, v in FIXED.items())
                    or any(type(supplied[k]) is not int or supplied[k] < 1 for k in ("hidden", "blocks"))):
                raise ValueError(f"{path}: expected d_model 960, eps 1e-5 and positive integer hidden and blocks")
            config = supplied
            tensors = load_file(args.checkpoint)
        export(args.out_dir, config, tensors)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
