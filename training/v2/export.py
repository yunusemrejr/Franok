"""Export a Franok 2 checkpoint (franok-echo-v4) as model.f16, model.q8 and model.q4 with their manifests.

python -m training.v2.export --run RUN --out OUT [--weights f16 q8 q4] [--tokenizer tokenizer.json]

The layout is the 0.8 v3 one without Vault and the LoRA bank, plus Helm's tensors (helm.*). f16 holds every tensor as an IEEE half of
the f32 master; q8 and q4 use the sixth exporter's group quantizers and layouts for the matrices, with embed as q8, and keep norms,
biases and the circuits in f32. A weights file of 100,000,000 bytes or more is an error: nothing is published of it.
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open

from franok.echo import MODE_CLASSES, Config
from franok.helm import TURN_CLASSES, TURN_HEADS
from training.sixth.export import ALIGN, _canonical, _plan, _write_atomic, _write_tensor
from training.sixth.export import dequantize as dequantize_sixth

FORMAT = "franok-echo-v4"
TYPES = ("f16", "q8", "q4")
LIMIT = 100_000_000


def helm_plan(config):
    """The Helm and Sense tensors in file order: [(name, "f32", shape, [checkpoint key], builder)]."""
    width, ffn, register = config.width, config.ffn, config.register_size
    entries = []

    def circuit(name, shape):
        entries.append((name, "f32", tuple(shape), [name], lambda load, name=name: load(name)))

    circuit("helm.norm_a.weight", (width,))
    circuit("helm.norm_m.weight", (width,))
    circuit("helm.trunk.weight", (config.plan_width, 2 * width))
    for head, count in zip(TURN_HEADS, config.helm_heads, strict=True):
        circuit(f"helm.{head}.weight", (count, config.plan_width))
        circuit(f"helm.{head}.bias", (count,))
    circuit("helm.mode_norm.weight", (width,))
    circuit("helm.mode.weight", (len(MODE_CLASSES), width))
    circuit("helm.mode.bias", (len(MODE_CLASSES),))
    if config.plan_pick:
        circuit("helm.pick_norm.weight", (width,))
        circuit("helm.pick.weight", (config.plan_pick, width))
        circuit("helm.pick.bias", (config.plan_pick,))
    layers = range(config.plan_layer + 1, config.layers)
    for i in layers:
        circuit(f"helm.steer.{i}.weight", (width, register))
    if config.helm_gate:
        for i in layers:
            circuit(f"helm.gate.{i}.weight", (ffn, register))
    if config.sense_width:
        circuit("sense.salience", (config.vocab,))
        circuit("sense.project.weight", (config.sense_width, width))
        circuit("sense.lang.weight", (2, width))
        circuit("sense.lang.bias", (2,))
    return entries


def layout(config, weights):
    """Every tensor of the export in file order: (name, type, shape, checkpoint keys, builder)."""
    backbone = Config.from_dict({**config.to_dict(), "plan_layer": -1, "sense_width": 0, "helm": False})
    if weights == "f16":
        plan = [(n, "f16" if t == "f32" else t, s, k, b) for n, t, s, k, b in _plan(backbone, "f32", "f32")]
        return plan + [(n, "f16", s, k, b) for n, _, s, k, b in helm_plan(config)]
    return _plan(backbone, weights, "q8") + helm_plan(config)


def manifest_config(config):
    """Config as the manifest carries it: Helm's classes and gate under `helm`."""
    cfg = config.to_dict()
    cfg.pop("helm_gate")
    cfg["helm"] = {
        "turn_heads": {name: list(TURN_CLASSES[name]) for name in TURN_HEADS},
        "mode": list(MODE_CLASSES),
        "gate": config.helm_gate,
    }
    return cfg


def write_tensor(dest, array, typ):
    """One tensor's payload; f16 is the IEEE half of the f32 value and must not overflow."""
    if typ != "f16":
        _write_tensor(dest, array, typ)
        return
    half = np.ascontiguousarray(array, dtype="<f2")
    if not np.isfinite(half).all():
        raise ValueError("a tensor value does not fit an IEEE half")
    dest.write(half.tobytes())


def dequantize(buf, shape, typ):
    """Decode one tensor's exported bytes to float32."""
    if typ == "f16":
        return np.frombuffer(buf, dtype="<f2").reshape(tuple(shape)).astype(np.float32)
    return dequantize_sixth(buf, shape, typ)


def read_export(manifest_path):
    """{tensor name: float32 array} of an exported weights file next to its manifest."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    data = np.memmap(manifest_path.with_name(f"model.{manifest['weights']}"), dtype="u1", mode="r")
    return {
        name: dequantize(data[t["offset"] : t["offset"] + t["bytes"]].tobytes(), t["shape"], t["type"])
        for name, t in manifest["tensors"].items()
    }


def export(run, out, weights, tokenizer=None):
    """Write out/model.<weights> and out/model-<weights>.json from checkpoint folder `run`; returns the manifest."""
    run, out = Path(run), Path(out)
    if weights not in TYPES:
        raise ValueError(f"weights must be one of {TYPES}, not {weights!r}")
    config = Config.from_dict(json.loads((run / "config.json").read_text()))
    if not config.helm or config.vault_layers or config.lora_adapters:
        raise ValueError(f"{run} is not a Franok 2 checkpoint: it needs Helm and neither Vault nor LoRA")
    tokenizer = Path(tokenizer or run / "tokenizer.json")
    if not tokenizer.is_file():
        raise ValueError(f"tokenizer {tokenizer} not found: pass --tokenizer")
    plan = layout(config, weights)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"model.{weights}"
    fd, tmp = tempfile.mkstemp(dir=out, prefix=path.name + ".", suffix=".tmp")
    catalog = {}
    try:
        with os.fdopen(fd, "wb") as dest, safe_open(run / "model.safetensors", framework="numpy") as handle:
            names = {}
            for key in handle.keys():
                name = _canonical(key)
                if names.get(name, key) != key:
                    raise ValueError(f"checkpoint holds two tensors named {name}")
                names[name] = key
            used = {key for *_, keys, _ in plan for key in keys}
            missing, unused = sorted(used - set(names)), sorted(set(names) - used)
            if missing:
                raise ValueError("missing checkpoint tensors: " + ", ".join(missing))
            if unused:
                raise ValueError("unused checkpoint tensors: " + ", ".join(unused))
            for name, typ, shape, _keys, build in plan:
                array = np.asarray(build(lambda key: handle.get_tensor(names[key])))
                if array.shape != shape:
                    raise ValueError(f"{name}: checkpoint shape {array.shape}, expected {shape}")
                offset = dest.tell()
                write_tensor(dest, array, typ)
                catalog[name] = {"offset": offset, "bytes": dest.tell() - offset, "shape": list(shape), "type": typ}
                dest.write(bytes(-dest.tell() % ALIGN))
        total = os.path.getsize(tmp)
        if total >= LIMIT:
            raise ValueError(f"{path.name} would be {total:,} bytes: the limit is {LIMIT:,}")
        with open(tmp, "rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    manifest = {
        "format": FORMAT, "weights": weights, "embed": "f16" if weights == "f16" else "q8",
        "config": manifest_config(config), "tensors": catalog, "bytes": total, "sha256": digest,
    }
    _write_atomic(out / f"model-{weights}.json", json.dumps(manifest, indent=2).encode())
    if tokenizer.resolve() != (out / "tokenizer.json").resolve():
        shutil.copyfile(tokenizer, out / "tokenizer.json")
    print(path.name, total, digest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="checkpoint folder: model.safetensors and config.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", choices=TYPES, default=list(TYPES))
    parser.add_argument("--tokenizer", type=Path, help="default: RUN/tokenizer.json")
    args = parser.parse_args(argv)
    for weights in args.weights:
        export(args.run, args.out, weights, args.tokenizer)


if __name__ == "__main__":
    main()
