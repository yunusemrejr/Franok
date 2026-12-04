"""Franok 0.6 export checks: python -m tests.export_sixth."""

import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from franok.echo import Config, Model
from training.sixth.export import dequantize, export

CONFIG = Config(
    vocab=128,
    width=64,
    layers=4,
    kinds="GSGS",
    echo_layers=(1,),
    g_heads=2,
    g_dim=32,
    s_heads=4,
    s_kv_heads=2,
    s_dim=16,
    window=16,
    ffn=96,
    echo_heads=2,
    echo_dim=16,
    echo_cap=64,
    plan_layer=1,
    plan_width=32,
    sense_width=24,
    sense_tokens=8,
)


def sources(state):
    """Expected arrays for every exported tensor, keyed by manifest name."""
    out = {"embed": state["embed.weight"], "norm": state["norm.weight"]}
    for i, kind in enumerate(CONFIG.kinds):
        p = f"blocks.{i}."
        out[p + "norm1"] = state[p + "norm1.weight"]
        out[p + "norm2"] = state[p + "norm2.weight"]
        out[p + "ffn.up"] = np.concatenate(
            [state[p + "ffn.w_gate.weight"], state[p + "ffn.w_up.weight"]]
        )
        out[p + "ffn.down"] = state[p + "ffn.w_down.weight"]
        if kind == "G":
            out[p + "g.in"] = np.concatenate(
                [state[p + f"mixer.w_{c}.weight"] for c in "qkvg"]
            )
            out[p + "g.ba"] = np.concatenate(
                [state[p + "mixer.w_b.weight"], state[p + "mixer.w_a.weight"]]
            )
            out[p + "g.conv"] = np.concatenate(
                [state[p + f"mixer.conv_{c}"] for c in "qkv"]
            ).T
            out[p + "g.a_log"] = state[p + "mixer.a_log"]
            out[p + "g.dt_bias"] = state[p + "mixer.dt_bias"]
            out[p + "g.norm"] = state[p + "mixer.norm.weight"]
            out[p + "g.out"] = state[p + "mixer.w_o.weight"]
        else:
            out[p + "s.in"] = np.concatenate(
                [state[p + f"mixer.w_{c}.weight"] for c in "qkv"]
            )
            out[p + "s.qnorm"] = state[p + "mixer.norm_q.weight"]
            out[p + "s.knorm"] = state[p + "mixer.norm_k.weight"]
            out[p + "s.out"] = state[p + "mixer.w_o.weight"]
        if i in CONFIG.echo_layers:
            out[p + "e.norm"] = state[p + "norm_e.weight"]
            out[p + "e.in"] = np.concatenate(
                [state[p + f"recall.w_{c}.weight"] for c in ("eq", "ek", "ev")]
            )
            out[p + "e.qnorm"] = state[p + "recall.norm_q.weight"]
            out[p + "e.knorm"] = state[p + "recall.norm_k.weight"]
            out[p + "e.slot_bias"] = state[p + "recall.slot_bias"]
            out[p + "e.dist_bias"] = state[p + "recall.dist_bias"]
            out[p + "e.null_bias"] = state[p + "recall.null_bias"]
            out[p + "e.out"] = state[p + "recall.w_eo.weight"]
    out.update((name, array) for name, array in state.items() if name.startswith(('plan.', 'sense.')))
    return out


def check(manifest, out, weights, embed, expected):
    """Verify one export's manifest, byte layout and decoded values."""
    data = (out / f"model.{weights}").read_bytes()
    assert manifest["format"] == "franok-echo-v2"
    assert manifest["config"]["plan_layer"] == CONFIG.plan_layer
    assert manifest["config"]["plan_width"] == CONFIG.plan_width
    assert tuple(manifest["config"]["plan_heads"]) == CONFIG.plan_heads == (12, 10, 6, 4, 6)
    assert manifest["config"]["plan_pick"] == CONFIG.plan_pick == 4
    assert manifest["config"]["sense_width"] == CONFIG.sense_width
    assert manifest["config"]["sense_tokens"] == CONFIG.sense_tokens
    assert all(t["type"] == "f32" for name, t in manifest["tensors"].items() if name.startswith(("plan.", "sense.")))
    assert manifest["weights"] == weights
    assert manifest["embed"] == embed
    assert manifest["config"]["width"] == CONFIG.width
    assert manifest["bytes"] == len(data)
    assert manifest["sha256"] == hashlib.sha256(data).hexdigest()
    assert set(manifest["tensors"]) == set(expected)

    items = sorted(manifest["tensors"].items(), key=lambda kv: kv[1]["offset"])
    assert [name for name, _ in items[:2]] == ["embed", "norm"]
    assert items[2][0] == "blocks.0.norm1"
    assert [name for name, _ in items[2:7]] == [
        "blocks.0.norm1",
        "blocks.0.norm2",
        "blocks.0.ffn.up",
        "blocks.0.ffn.down",
        "blocks.0.g.in",
    ]
    cursor = 0
    for name, entry in items:
        shape = tuple(entry["shape"])
        assert entry["offset"] % 16 == 0, name
        assert entry["offset"] >= cursor, name
        assert not any(data[cursor : entry["offset"]]), name
        rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        cols = shape[-1] if len(shape) > 1 else shape[0]
        if entry["type"] == "f32":
            size = int(np.prod(shape)) * 4
        else:
            assert len(shape) == 2
            size = rows * cols // 32 * (20 if entry["type"] == "q4" else 36)
        assert entry["bytes"] == size, name
        cursor = entry["offset"] + entry["bytes"]
    assert len(data) - cursor < 16
    assert not any(data[cursor:])

    for name, entry in items:
        shape = tuple(entry["shape"])
        payload = data[entry["offset"] : entry["offset"] + entry["bytes"]]
        values = dequantize(payload, shape, entry["type"])
        assert values.shape == shape, name
        assert values.dtype == np.float32, name
        wanted = expected[name]
        assert values.shape == wanted.shape, name
        if entry["type"] == "f32":
            assert np.array_equal(values, wanted), name
        else:
            limit = 0.01 if entry["type"] == "q8" else 0.12
            denominator = np.sqrt(np.mean(wanted**2))
            error = np.sqrt(np.mean((values - wanted) ** 2)) / denominator
            assert error < limit, f"{name}: relative RMS error {error:.3f}"


def test_export():
    torch.manual_seed(0)
    model = Model(CONFIG)
    state = {name: value.numpy() for name, value in model.state_dict().items()}
    expected = sources(state)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        run = root / "run"
        run.mkdir()
        save_file(model.state_dict(), run / "model.safetensors")
        (run / "config.json").write_text(json.dumps(CONFIG.to_dict()))
        for weights in ("f32", "q8", "q4"):
            out = root / weights
            manifest = export(run, out, weights)
            kind = "f32" if weights == "f32" else "q8"
            check(manifest, out, weights, kind, expected)
            assert manifest["tensors"]["blocks.0.ffn.down"]["type"] == weights
            assert manifest["tensors"]["blocks.0.norm1"]["type"] == "f32"
            assert manifest["tensors"]["embed"]["type"] == kind
        out = root / "embed4"
        manifest = export(run, out, "q4", 4)
        check(manifest, out, "q4", "q4", expected)
        assert manifest["tensors"]["embed"]["type"] == "q4"
        for weights, embed in (("f32", 8), ("f32", 4), ("q4", 3)):
            try:
                export(run, root / "bad", weights, embed)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{weights}/{embed} should be rejected")
        for name, tensors in (
            ("wrapped", {"_orig_mod." + k: v for k, v in model.state_dict().items()}),
            ("extra", {**model.state_dict(), "extra": torch.zeros(4)}),
        ):
            directory = root / name
            directory.mkdir()
            save_file(tensors, directory / "model.safetensors")
            (directory / "config.json").write_text((run / "config.json").read_text())
        manifest = export(run, root / "plain", "q8")
        wrapped = export(root / "wrapped", root / "wrapped-out", "q8")
        assert wrapped["sha256"] == manifest["sha256"]
        try:
            export(root / "extra", root / "extra-out", "q8")
        except ValueError as error:
            assert "extra" in str(error)
        else:
            raise AssertionError("an unused tensor should be rejected")
        config = {k: v for k, v in CONFIG.to_dict().items() if not k.startswith(("plan_", "sense_"))}
        legacy = root / "legacy"
        legacy.mkdir()
        (legacy / "config.json").write_text(json.dumps(config))
        save_file({k: v for k, v in model.state_dict().items() if not k.startswith(("plan.", "sense."))}, legacy / "model.safetensors")
        exported = export(legacy, root / "legacy-out")
        assert exported["format"] == "franok-echo-v2"
        assert exported["config"]["plan_layer"] == -1 and exported["config"]["plan_pick"] == 0
        assert exported["config"]["sense_width"] == 0
        assert not any(k.startswith(("plan.", "sense.")) for k in exported["tensors"])
    print("export layout, circuit precision and legacy checkpoint compatibility ok")


def test_v3_export():
    config = replace(CONFIG, sink_tokens=2, vault_layers=(1,), vault_heads=4,
                     vault_kv_heads=2, vault_dim=16, vault_chunk=32,
                     lora_adapters=2, lora_rank=16, lora_names=("general", "reason"))
    torch.manual_seed(8)
    state = Model(config).state_dict()
    vault = {
        "norm": "vault_norm.weight", "q_proj": "vault.q_proj.weight",
        "kv_proj": "vault.kv_proj.weight", "sal_proj": "vault.sal_proj.weight",
        "qnorm": "vault.qnorm.weight", "knorm": "vault.knorm.weight",
        "null_bias": "vault.null_bias", "gist_bias": "vault.gist_bias",
        "out": "vault.out.weight",
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        run = root / "run"
        run.mkdir()
        (run / "config.json").write_text(json.dumps(config.to_dict()))
        save_file(state, run / "model.safetensors")
        for typ in ("f32", "q8", "q4"):
            manifest = export(run, root / typ, typ)
            assert manifest["format"] == "franok-echo-v3"
            assert manifest["config"] == config.to_dict()
            data = (root / typ / f"model.{typ}").read_bytes()
            for name, key in vault.items():
                entry = manifest["tensors"][f"blocks.1.vault.{name}"]
                expected = state[f"blocks.1.{key}"].numpy()
                payload = data[entry["offset"] : entry["offset"] + entry["bytes"]]
                actual = dequantize(payload, entry["shape"], entry["type"])
                assert actual.shape == expected.shape
                assert entry["type"] == (typ if name in ("q_proj", "kv_proj", "out") else "f32")
                if entry["type"] == "f32":
                    np.testing.assert_array_equal(actual, expected)
            for layer in range(config.layers):
                for name in ("up_A", "up_B", "down_A", "down_B"):
                    entry = manifest["tensors"][f"blocks.{layer}.lora.{name}"]
                    expected = state[f"blocks.{layer}.ffn.lora.{name}"].numpy()
                    assert entry["type"] == "f32"
                    payload = data[entry["offset"] : entry["offset"] + entry["bytes"]]
                    np.testing.assert_array_equal(dequantize(payload, entry["shape"], "f32"), expected)
        print("v3 Vault and LoRA export f32/q8/q4 ok")


if __name__ == "__main__":
    test_export()
    test_v3_export()
