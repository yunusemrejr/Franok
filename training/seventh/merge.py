"""Writes trained Sense weights into a 0.7 checkpoint folder.

python -m training.seventh.merge --run RUN --sense sense.safetensors --out OUT
"""
import argparse
import shutil
from pathlib import Path

from safetensors.numpy import load_file, save_file


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True, help="checkpoint folder with model.safetensors and config.json")
    p.add_argument("--sense", type=Path, required=True, help="safetensors file holding the sense.* tensors")
    p.add_argument("--out", type=Path, required=True, help="new checkpoint folder")
    p.add_argument("--zero", action="append", default=[], metavar="PREFIX", help="set every tensor whose name starts with PREFIX to zero")
    args = p.parse_args()
    weights, sense = load_file(args.run / "model.safetensors"), load_file(args.sense)
    for name, value in sense.items():
        if name not in weights or weights[name].shape != value.shape:
            raise SystemExit(f"{name} {value.shape} has no matching tensor in {args.run}")
        weights[name] = value.astype(weights[name].dtype)
    for prefix in args.zero:
        names = [name for name in weights if name.startswith(prefix)]
        if not names:
            raise SystemExit(f"no tensor starts with {prefix}")
        for name in names:
            weights[name] = weights[name] * 0
        print(f"zeroed {len(names)} tensors under {prefix}")
    args.out.mkdir(parents=True)
    save_file(weights, args.out / "model.safetensors")
    shutil.copy(args.run / "config.json", args.out / "config.json")
    print(f"merged {len(sense)} Sense tensors, {sum(v.size for v in sense.values()):,} parameters, into {args.out}")


if __name__ == "__main__":
    main()
