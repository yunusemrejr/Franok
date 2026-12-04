"""Export a Franok Echo checkpoint for the WASM decoder.

python -m training.sixth.export --run RUN --out OUT --weights q4 --embed 8
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from safetensors import safe_open

from franok.echo import CONV, PLAN_HEADS, Config
from training.export import quantize_grouped

GROUP = 32
CHUNK = 32768
ALIGN = 16
FORMAT = "franok-echo-v2"
TYPES = ("q4", "q8", "f32")


def _dtype(value):
    """Accept 4, 8, 32, q4, q8, f32 and return the export type."""
    return {"4": "q4", "8": "q8", "32": "f32"}.get(str(value), str(value))


def _canonical(name):
    """Strip a torch.compile or distributed wrapper prefix from a checkpoint key."""
    changed = True
    while changed:
        changed = False
        for prefix in ("_orig_mod.", "module."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                changed = True
    return name


def _write_atomic(path, data):
    """Write bytes through a temporary file and rename it into place."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "wb") as dest:
            dest.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _check_matrix(name, shape, typ):
    """Reject a quantized matrix whose shape the group layout cannot hold."""
    if typ == "f32":
        return
    rows, cols = shape
    if cols % GROUP:
        raise ValueError(f"{name}: width {cols} is not a multiple of {GROUP}")
    if rows % 4:
        raise ValueError(f"{name}: {rows} rows are not a multiple of 4")


def _plan(config, weights, embed):
    """List (name, type, shape, source keys, builder) in file order."""
    width, ffn = config.width, config.ffn
    g_inner = config.g_heads * config.g_dim
    s_inner = config.s_heads * config.s_dim
    e_inner = config.echo_heads * config.echo_dim
    slots = len(config.orders) * config.matches
    plan = []

    def add(name, typ, shape, keys, build):
        shape = tuple(shape)
        _check_matrix(name, shape, typ)
        plan.append((name, typ, shape, keys, build))

    def one(name, typ, shape, key):
        add(name, typ, shape, [key], lambda load, key=key: load(key))

    def rows(name, typ, shape, *keys):
        add(
            name,
            typ,
            shape,
            list(keys),
            lambda load, keys=keys: np.concatenate([load(key) for key in keys], 0),
        )

    def conv(name, keys, inner):
        add(
            name,
            "f32",
            (CONV, 3 * inner),
            list(keys),
            lambda load, keys=keys: np.concatenate(
                [load(key) for key in keys], 0
            ).T,
        )

    one("embed", embed, (config.vocab, width), "embed.weight")
    one("norm", "f32", (width,), "norm.weight")
    for i, kind in enumerate(config.kinds):
        p = f"blocks.{i}."
        one(p + "norm1", "f32", (width,), p + "norm1.weight")
        one(p + "norm2", "f32", (width,), p + "norm2.weight")
        rows(
            p + "ffn.up",
            weights,
            (2 * ffn, width),
            p + "ffn.w_gate.weight",
            p + "ffn.w_up.weight",
        )
        one(p + "ffn.down", weights, (width, ffn), p + "ffn.w_down.weight")
        if kind == "G":
            rows(
                p + "g.in",
                weights,
                (4 * g_inner, width),
                *(p + f"mixer.w_{c}.weight" for c in "qkvg"),
            )
            rows(
                p + "g.ba",
                "f32",
                (2 * config.g_heads, width),
                p + "mixer.w_b.weight",
                p + "mixer.w_a.weight",
            )
            conv(p + "g.conv", [p + f"mixer.conv_{c}" for c in "qkv"], g_inner)
            one(p + "g.a_log", "f32", (config.g_heads,), p + "mixer.a_log")
            one(p + "g.dt_bias", "f32", (config.g_heads,), p + "mixer.dt_bias")
            one(p + "g.norm", "f32", (config.g_dim,), p + "mixer.norm.weight")
            one(p + "g.out", weights, (width, g_inner), p + "mixer.w_o.weight")
        else:
            rows(
                p + "s.in",
                weights,
                (s_inner + 2 * config.s_kv_heads * config.s_dim, width),
                p + "mixer.w_q.weight",
                p + "mixer.w_k.weight",
                p + "mixer.w_v.weight",
            )
            one(p + "s.qnorm", "f32", (config.s_dim,), p + "mixer.norm_q.weight")
            one(p + "s.knorm", "f32", (config.s_dim,), p + "mixer.norm_k.weight")
            one(p + "s.out", weights, (width, s_inner), p + "mixer.w_o.weight")
        if i in config.vault_layers:
            v_inner = config.vault_heads * config.vault_dim
            v_kv = config.vault_kv_heads * config.vault_dim
            one(p + "vault.norm", "f32", (width,), p + "vault_norm.weight")
            one(p + "vault.q_proj", weights, (v_inner, width), p + "vault.q_proj.weight")
            one(p + "vault.kv_proj", weights, (2 * v_kv, width), p + "vault.kv_proj.weight")
            one(p + "vault.sal_proj", "f32", (1, width), p + "vault.sal_proj.weight")
            one(p + "vault.qnorm", "f32", (config.vault_dim,), p + "vault.qnorm.weight")
            one(p + "vault.knorm", "f32", (config.vault_dim,), p + "vault.knorm.weight")
            one(p + "vault.null_bias", "f32", (config.vault_heads,), p + "vault.null_bias")
            one(p + "vault.gist_bias", "f32", (config.vault_heads,), p + "vault.gist_bias")
            one(p + "vault.out", weights, (width, v_inner), p + "vault.out.weight")
        if config.lora_adapters:
            # Preserve each adapter independently: blending the A and B matrices
            # first introduces cross-adapter terms. F32 also supports any rank.
            k, r = config.lora_adapters, config.lora_rank
            for suffix, shape in (
                ("up_A", (k, r, width)), ("up_B", (k, 2 * ffn, r)),
                ("down_A", (k, r, ffn)), ("down_B", (k, width, r)),
            ):
                one(p + "lora." + suffix, "f32", shape, p + "ffn.lora." + suffix)
        if i in config.echo_layers:
            one(p + "e.norm", "f32", (width,), p + "norm_e.weight")
            rows(
                p + "e.in",
                weights,
                (3 * e_inner, width),
                p + "recall.w_eq.weight",
                p + "recall.w_ek.weight",
                p + "recall.w_ev.weight",
            )
            one(p + "e.qnorm", "f32", (config.echo_dim,), p + "recall.norm_q.weight")
            one(p + "e.knorm", "f32", (config.echo_dim,), p + "recall.norm_k.weight")
            one(
                p + "e.slot_bias",
                "f32",
                (config.echo_heads, slots),
                p + "recall.slot_bias",
            )
            one(
                p + "e.dist_bias",
                "f32",
                (config.echo_heads, config.buckets),
                p + "recall.dist_bias",
            )
            one(p + "e.null_bias", "f32", (config.echo_heads,), p + "recall.null_bias")
            one(p + "e.out", weights, (width, e_inner), p + "recall.w_eo.weight")

    def circuit(name, shape):
        one(name, "f32", shape, name)

    if config.plan_layer >= 0:
        circuit("plan.norm_a.weight", (width,))
        circuit("plan.norm_m.weight", (width,))
        circuit("plan.trunk.weight", (config.plan_width, 2 * width))
        for head, count in zip(PLAN_HEADS, config.plan_heads, strict=True):
            circuit(f"plan.{head}.weight", (count, config.plan_width))
            circuit(f"plan.{head}.bias", (count,))
        for i in range(config.plan_layer + 1, config.layers):
            circuit(f"plan.steer.{i}.weight", (width, sum(config.plan_heads)))
        if config.plan_pick:
            circuit("plan.pick_norm.weight", (width,))
            circuit("plan.pick.weight", (config.plan_pick, width))
            circuit("plan.pick.bias", (config.plan_pick,))
    if config.sense_width:
        circuit("sense.salience", (config.vocab,))
        circuit("sense.project.weight", (config.sense_width, width))
        circuit("sense.lang.weight", (2, width))
        circuit("sense.lang.bias", (2,))
    return plan


def _write_tensor(dest, array, typ):
    """Write one tensor's payload in the requested byte format."""
    if typ == "f32":
        dest.write(np.ascontiguousarray(array, dtype="<f4").tobytes())
        return
    rows = np.ascontiguousarray(array, dtype=np.float32).reshape(-1, GROUP)
    for first in range(0, len(rows), CHUNK):
        group = rows[first : first + CHUNK]
        if typ == "q4":
            scale, codes = quantize_grouped(group, 4, True, None, True)
            biased = (codes + 8).astype(np.uint8)
            payload = biased[:, :16] | (biased[:, 16:] << 4)
        else:
            scale, codes = quantize_grouped(group, 8, False)
            if np.any(codes == -128):
                raise ValueError("q8 quantization produced the reserved code -128")
            payload = codes.view("uint8")
        dest.write(
            np.concatenate([scale.view("uint8"), payload], axis=1).tobytes()
        )


def dequantize(buf, shape, typ):
    """Decode one tensor's exported bytes back to float32."""
    shape = tuple(shape)
    if typ == "f32":
        return np.frombuffer(buf, dtype="<f4").reshape(shape).astype(np.float32)
    if typ not in ("q4", "q8"):
        raise ValueError(f"unknown export type {typ!r}")
    if len(shape) != 2:
        raise ValueError(f"quantized tensors are matrices, not {shape}")
    rows, cols = shape
    groups = rows * cols // GROUP
    step = 20 if typ == "q4" else 36
    data = np.frombuffer(buf, dtype=np.uint8)
    if data.size != groups * step:
        raise ValueError(
            f"expected {groups * step} bytes for {shape}, found {data.size}"
        )
    table = data.reshape(groups, step)
    scale = table[:, :4].copy().view("<f4").reshape(groups, 1)
    if typ == "q4":
        packed = table[:, 4:]
        codes = np.concatenate([packed & 15, packed >> 4], axis=1).astype(np.int16) - 8
    else:
        codes = table[:, 4:].copy().view("i1").astype(np.int16)
    return (scale * codes).astype(np.float32).reshape(shape)


def export(run, out, weights="q4", embed=None):
    """Export one checkpoint and return its manifest."""
    run, out = Path(run), Path(out)
    weights = _dtype(weights)
    if embed is None:
        embed = "f32" if weights == "f32" else "q8"
    embed = _dtype(embed)
    if weights not in TYPES:
        raise ValueError(f"weights must be q4, q8 or f32, not {weights!r}")
    if embed not in TYPES:
        raise ValueError(f"embed must be 4, 8 or 32, not {embed!r}")
    if weights == "f32" and embed != "f32":
        raise ValueError("f32 weights require --embed 32")
    saved = json.loads((run / "config.json").read_text())
    # Legacy checkpoints have no circuit settings or tensors. Never enable them implicitly.
    saved.setdefault("plan_layer", -1)
    if saved["plan_layer"] == -1:
        saved.setdefault("plan_pick", 0)
    saved.setdefault("sense_width", 0)
    config = Config.from_dict(saved)
    plan = _plan(config, weights, embed)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"model.{weights}"
    fd, tmp = tempfile.mkstemp(dir=out, prefix=path.name + ".", suffix=".tmp")
    catalog = {}
    try:
        with (
            os.fdopen(fd, "wb") as dest,
            safe_open(run / "model.safetensors", framework="numpy") as handle,
        ):
            names = {}
            for key in handle.keys():
                name = _canonical(key)
                if names.get(name, key) != key:
                    raise ValueError(f"checkpoint holds two tensors named {name}")
                names[name] = key
            used = {key for _, _, _, keys, _ in plan for key in keys}
            present = set(names)
            missing, unused = sorted(used - present), sorted(present - used)
            if missing:
                raise ValueError("missing checkpoint tensors: " + ", ".join(missing))
            if unused:
                raise ValueError("unused checkpoint tensors: " + ", ".join(unused))

            def load(key):
                return handle.get_tensor(names[key])

            for name, typ, shape, _keys, build in plan:
                array = np.asarray(build(load))
                if array.shape != shape:
                    raise ValueError(
                        f"{name}: checkpoint shape {array.shape}, expected {shape}"
                    )
                offset = dest.tell()
                _write_tensor(dest, array, typ)
                catalog[name] = {
                    "offset": offset,
                    "bytes": dest.tell() - offset,
                    "shape": list(shape),
                    "type": typ,
                }
                dest.write(bytes(-dest.tell() % ALIGN))
        total = os.path.getsize(tmp)
        with open(tmp, "rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    manifest = {
        "format": "franok-echo-v3" if (config.sink_tokens or config.vault_layers or config.lora_adapters) else FORMAT,
        "weights": weights,
        "embed": embed,
        "config": config.to_dict(),
        "tensors": catalog,
        "bytes": total,
        "sha256": digest,
    }
    _write_atomic(
        out / f"model-{weights}.json",
        json.dumps(manifest, indent=2).encode(),
    )
    print(path.name, total, digest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export a Franok Echo checkpoint.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", choices=TYPES, default="q4")
    parser.add_argument("--embed", type=int, choices=[4, 8, 32])
    args = parser.parse_args(argv)
    export(args.run, args.out, args.weights, args.embed)


if __name__ == "__main__":
    main()
