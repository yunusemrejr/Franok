"""Franok 2 model side: python -m tests.v2_model (CPU, no network, a few minutes).

Helm and its warm start, step/forward parity, causality, forcing, the parameter budget, the trainer in both modes, the exporter.
"""

import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from franok.echo import ASSISTANT, END, MODE_CLASSES, NO_LABEL, USER, Config, Model
from franok.helm import TURN_HEADS
from training.sixth import export as sixth_export
from training.sixth.train import save_checkpoint
from training.v2 import convert, export, train

SMALL = dict(
    vocab=320, width=64, layers=8, kinds="GGGSGGGS", echo_layers=(3,), plan_layer=3, window=32, sink_tokens=4, ffn=96,
    g_heads=2, g_dim=16, s_heads=4, s_kv_heads=2, s_dim=16, echo_heads=2, echo_dim=16, plan_width=32, sense_width=8, sense_tokens=16,
)
SMALL_08 = dict(
    vault_layers=(1, 3), vault_heads=2, vault_kv_heads=1, vault_dim=16, vault_chunk=8, vault_topk=2,
    lora_adapters=2, lora_names=("general", "reason"),
)


def small(**overrides):
    return Config.v2(**{**SMALL, **overrides})


def randomize_couplings(model, std=0.05):
    for coupling in model.helm.couplings():
        torch.nn.init.normal_(coupling.weight, std=std)
    return model


def chat_ids(seed, batch=2, length=40):
    """Rows of two turns whose ASSISTANT and END positions differ between rows."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(16, SMALL["vocab"], (batch, length), generator=g)
    ids[:, 0] = 1
    for b in range(batch):
        for position, token in ((2, USER), (9 + b, ASSISTANT), (20 + b, END), (24, USER), (30 - b, ASSISTANT)):
            ids[b, position] = token
    return ids


# a ----------------------------------------------------------------------------------------------------------------------


def test_conversion_matches_08_without_vault_and_lora(tmp):
    torch.manual_seed(3)
    cfg08 = Config.v8(**{**SMALL, **SMALL_08})
    old = Model(cfg08).eval()
    with torch.no_grad():
        for name, p in old.named_parameters():
            if name.endswith(("vault.out.weight", "up_B", "down_B")) or ".steer." in name:
                p.normal_(std=0.05)
    run = tmp / "run08"
    save_checkpoint(run, old)
    sixth_export.export(run, tmp / "exp08", "f32")
    out = tmp / "converted"
    tokens = tmp / "tokens.u16"
    np.random.default_rng(0).integers(16, SMALL["vocab"], 400).astype("<u2").tofile(tokens)
    convert.main(["--manifest", str(tmp / "exp08" / "model-f32.json"), "--weights", str(tmp / "exp08" / "model.f32"), "--out", str(out),
                  "--check-tokens", str(tokens), "--check-seq", "16", "--check-rows", "4"])

    new = Model(Config.from_dict(json.loads((out / "config.json").read_text()))).eval()
    new.load_state_dict(load_file(str(out / "model.safetensors")))
    plain = Model(Config.v8(**{**SMALL, "vault_layers": (), "lora_adapters": 0, "lora_names": ()})).eval()
    kept = {k: v for k, v in old.state_dict().items() if ".vault" not in k and ".lora." not in k}
    plain.load_state_dict(kept)
    ids = chat_ids(0)
    with torch.no_grad():
        difference = (new(ids) - plain(ids)).abs().max().item()
        with_vault = (old(ids, lora_weights=torch.tensor([0.5, 0.5])) - plain(ids)).abs().max().item()
    assert difference < 1e-5, difference
    assert with_vault > 1e-3, f"the test would pass without Vault and LoRA doing anything: {with_vault}"
    assert not new.helm.gate["4"].weight.any() and not new.helm.steer["4"].weight[:, 38:].any()
    assert torch.equal(new.helm.steer["4"].weight[:, :38], old.plan.steer["4"].weight)
    assert not any(".vault" in k or ".lora." in k for k in new.state_dict())
    loss, count = convert.next_token_loss(new, tokens, 16, 4)
    assert count == 64 and 4 < loss < 8, (loss, count)  # random tokens, untrained weights: near ln(320) = 5.77
    return f"logit difference {difference:.2g}, with Vault and LoRA {with_vault:.2g}"


# b ----------------------------------------------------------------------------------------------------------------------


def run_steps(model, ids, force=None):
    """Token-by-token pass: (logits [B, T, V], registers [B, T, R], own mode probabilities [B, T, 4], pick logits [B, T, 4])."""
    registers = []
    original = model.helm.step
    model.helm.step = lambda *args, **kwargs: registers.append(original(*args, **kwargs)) or registers[-1]
    state, logits, mode, pick = model.init_state(ids.shape[0]), [], [], []
    for t in range(ids.shape[1]):
        out, state = model.step(ids[:, t], state, force=force)
        logits.append(out)
        mode.append(state.plan["mode"].clone())
        pick.append(state.plan["pick"].clone())
    del model.helm.step
    return torch.stack(logits, 1), torch.stack(registers, 1), torch.stack(mode, 1), torch.stack(pick, 1)


def test_step_matches_forward():
    torch.manual_seed(1)
    model = randomize_couplings(Model(small())).eval()
    ids = chat_ids(1)
    worst = 0.0
    for force in (None, {"intent": 3, "level": 2, "mode": 1}):
        with torch.no_grad():
            h, _, _ = model.lower(ids)
            heads, register = model.helm(h, ids, force=force)
            logits = model(ids, force=force)
            s_logits, s_register, s_mode, s_pick = run_steps(model, ids, force)
        assert register.abs().sum() > 0 and register[..., -4:].abs().sum() > 0
        for name, a, b in (
            ("logits", logits, s_logits), ("register", register, s_register),
            ("mode", heads["mode"].softmax(-1), s_mode), ("pick", heads["pick"], s_pick),
        ):
            diff = (a - b).abs().max().item()
            worst = max(worst, diff)
            assert diff < 1e-4, f"{name} differs between forward and step by {diff} (force={force})"
    return f"max abs difference {worst:.2g}"


# c ----------------------------------------------------------------------------------------------------------------------


def test_mode_is_causal():
    torch.manual_seed(2)
    model = randomize_couplings(Model(small())).eval()
    ids = chat_ids(2)
    with torch.no_grad():
        logits, heads = model(ids, return_plan=True)
        h, _, _ = model.lower(ids)
        register = model.helm(h, ids)[1]
        for t in range(10, ids.shape[1] - 1):
            other = ids.clone()
            other[:, t + 1 :] = torch.where(torch.rand(other[:, t + 1 :].shape) < 0.5, other[:, t + 1 :], 100 + t)
            if torch.equal(other, ids):
                continue
            logits2, heads2 = model(other, return_plan=True)
            h2, _, _ = model.lower(other)
            register2 = model.helm(h2, other)[1]
            for name, a, b in (("mode", heads["mode"], heads2["mode"]), ("logits", logits, logits2), ("register", register, register2)):
                diff = (a[:, : t + 1] - b[:, : t + 1]).abs().max().item()
                assert diff < 1e-5, f"{name} at or before {t} depends on a later token: {diff}"
    return "positions up to t are the same for every change after t"


# d ----------------------------------------------------------------------------------------------------------------------


def test_force_changes_register_and_logits():
    torch.manual_seed(4)
    ids = chat_ids(4)
    asst, end = ids == ASSISTANT, ids == END
    inside = (torch.cummax(torch.where(asst, torch.arange(ids.shape[1]), -1), 1).values > torch.cummax(torch.where(end, torch.arange(ids.shape[1]), -1), 1).values)
    model = Model(small()).eval()  # couplings still zero
    edges = torch.tensor(small().helm_heads).cumsum(0).tolist()
    with torch.no_grad():
        h, _, _ = model.lower(ids)
        for head, cls in (("decision", 4), ("reasoning", 1)):
            k = TURN_HEADS.index(head)
            lo = ([0] + edges)[k]
            register = model.helm(h, ids, force={head: cls})[1]
            segment = register[..., lo : edges[k]]
            assert torch.equal(segment[inside], torch.nn.functional.one_hot(torch.tensor(cls), edges[k] - lo).float().expand(int(inside.sum()), -1)), head
            assert not register[~inside].any(), "the register must be zero outside replies"
        register = model.helm(h, ids, force={"mode": 2})[1]
        assert (register[..., -4:][inside].argmax(-1) == 2).all() and (register[..., -4:][inside].sum(-1) == 1).all()
        assert (model(ids, force={"decision": 4}) - model(ids)).abs().max() == 0, "with zero couplings, forcing must not change the logits"
        randomize_couplings(model)
        moved = (model(ids, force={"decision": 4}) - model(ids)).abs().max().item()
        mode_moved = (model(ids, force={"mode": 1}) - model(ids)).abs().max().item()
        silent = (model(ids, steering=False) - model(ids)).abs().max().item()
        gate_only = Model(small(helm_gate=True)).eval()
        gate_only.load_state_dict({k: (v if ".steer." not in k else torch.zeros_like(v)) for k, v in model.state_dict().items()})
        gated = (gate_only(ids) - gate_only(ids, steering=False)).abs().max().item()
        try:
            model(ids, force={"mode": 4})
            raise AssertionError("a mode class outside 0..3 was accepted")
        except ValueError:
            pass
    assert moved > 1e-4 and mode_moved > 1e-4 and silent > 1e-4, (moved, mode_moved, silent)
    assert gated > 1e-5, f"the SwiGLU gate alone must change the logits: {gated}"
    return f"force moves logits by {moved:.2g} (mode {mode_moved:.2g}); zeroing the register {silent:.2g}; gate alone {gated:.2g}"


def test_gold_mix():
    torch.manual_seed(6)
    ids = chat_ids(6)
    model = Model(small()).eval()
    g = torch.Generator().manual_seed(6)
    labels = torch.full((*ids.shape, 8), NO_LABEL, dtype=torch.long)
    asst, end = ids == ASSISTANT, ids == END
    position = torch.arange(ids.shape[1])
    inside = torch.cummax(torch.where(asst, position, -1), 1).values > torch.cummax(torch.where(end, position, -1), 1).values
    for k, classes in enumerate(small().helm_heads):
        labels[..., k] = torch.where(asst, torch.randint(0, classes, ids.shape, generator=g), NO_LABEL)
    labels[..., 7] = torch.where(inside, torch.randint(0, 4, ids.shape, generator=g), NO_LABEL)
    edges = [0, *torch.tensor(small().helm_heads).cumsum(0).tolist()]
    with torch.no_grad():
        h, _, _ = model.lower(ids)
        own = model.helm(h, ids)[1]
        assert torch.equal(model.helm(h, ids, labels, 0.0)[1], own), "gold_mix 0 must leave the model's own probabilities"
        for mix in (1.0, torch.tensor(1.0)):
            register = model.helm(h, ids, labels, mix)[1]
            for b, t in (inside & ~asst).nonzero().tolist()[:6]:
                a = int((position[: t + 1] * asst[b, : t + 1]).max())
                for k in range(len(edges) - 1):
                    assert register[b, t, edges[k] + int(labels[b, a, k])] == 1 and register[b, t, edges[k] : edges[k + 1]].sum() == 1
                assert register[b, t, -4 + int(labels[b, t, 7])] == 1 and register[b, t, -4:].sum() == 1
        half = torch.stack([model.helm(h, ids, labels, 0.5)[1] for _ in range(6)])
        assert half.std(0).max() > 0, "gold_mix 0.5 must draw differently each time"
        for bad in (lambda: model.helm(h, ids, None, 0.3), lambda: model.helm(h, ids, labels.clamp(max=3).add(20), 1.0)):
            try:
                bad()
                raise AssertionError("labels that cannot be used were accepted")
            except ValueError:
                pass
    return "gold one-hot at every reply token for gold_mix 1 (float and tensor), none at 0"


# e ----------------------------------------------------------------------------------------------------------------------


def test_parameter_budget_and_f16_size(tmp):
    config = Config.v2()
    v8 = Config.v8()
    for field in ("vocab", "width", "layers", "kinds", "echo_layers", "window", "sink_tokens", "ffn", "g_heads", "g_dim", "s_heads", "s_kv_heads", "plan_layer", "sense_width"):
        assert getattr(config, field) == getattr(v8, field), field
    assert not config.vault_layers and not config.lora_adapters and config.helm and config.helm_gate
    model = Model(config)
    count = sum(p.numel() for p in model.parameters())
    save_checkpoint(tmp / "full", model)
    (tmp / "full" / "tokenizer.json").write_text("{}")
    manifest = export.export(tmp / "full", tmp / "full-out", "f16")
    assert manifest["bytes"] < 100_000_000, manifest["bytes"]
    assert manifest["bytes"] >= 2 * count
    return f"{count:,} parameters, f16 {manifest['bytes']:,} bytes"


# f ----------------------------------------------------------------------------------------------------------------------


def write_rows(folder, n, seq, config, seed=0):
    """Synthetic chats a small network can learn: replies draw from eight tokens, one mode and one class set per chat."""
    g = torch.Generator().manual_seed(seed)
    tokens = torch.zeros(n, seq, dtype=torch.long)
    mask = torch.zeros(n, seq, dtype=torch.uint8)
    labels = torch.full((n, seq, 9), NO_LABEL, dtype=torch.uint8)
    for i in range(n):
        cls = torch.randint(0, 2, (1,), generator=g).item()
        user = torch.randint(16, 40, (6,), generator=g)
        reply = 40 + cls * 8 + torch.randint(0, 8, (seq - 11,), generator=g)
        tokens[i, 0], tokens[i, 1], tokens[i, 2:8], tokens[i, 8] = 1, USER, user, ASSISTANT
        tokens[i, 9 : seq - 2], tokens[i, seq - 3] = reply, END
        mask[i, 9 : seq - 2] = 1
        labels[i, 8, :7] = torch.tensor([cls, cls, cls, cls, cls, cls, cls]).clamp(max=1)
        labels[i, 8:seq - 3, 7] = cls
        labels[i, :, 8] = 0
    for name, array in (("tokens.u16", tokens.numpy().astype("<u2")), ("mask.u8", mask.numpy()), ("labels.u8", labels.numpy())):
        array.tofile(folder / name)


def read_log(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def test_training_both_modes(tmp):
    seq = 64
    config = small()
    common = ["--config", json.dumps(SMALL), "--seq", str(seq), "--batch-tokens", str(8 * seq), "--micro-rows", "4", "--warmup-steps", "2",
              "--log-every", "1", "--no-compile", "--ckpt-minutes", "100", "--lr-scale", "2"]
    rows = tmp / "rows"
    rows.mkdir()
    write_rows(rows, 40, seq, config)
    sft = tmp / "sft"
    train.main(["--sft", str(rows), "--out", str(sft), "--epochs", "8", "--val-rows", "8", "--eval-every", "10", *common])
    log = [r for r in read_log(sft / "log.jsonl") if "loss" in r]
    first, last = log[0]["loss"], log[-1]["loss"]
    assert last["lm"] < first["lm"] - 0.5 and last["aux"] > 0, (first, last)
    gold = [r["gold_mix"] for r in log]
    assert gold[0] > 0.25 and gold[-1] == 0 and gold == sorted(gold, reverse=True), gold
    events = read_log(sft / "log.jsonl")
    assert events[1]["event"] == "val" and events[1]["step"] == 0 and "reply_loss" in events[1], "validation before the first update"
    assert last["mode"] < first["mode"] and last["intent"] < first["intent"], (first, last)
    final = next(r for r in read_log(sft / "log.jsonl") if r.get("event") == "final_val")
    assert final["reply_loss"] < 5.0 and set(final["accuracy"]) == set(train.HEADS) and final["accuracy"]["mode"] > 0.6, final
    assert set(final["norms"]) == {"4", "5", "6", "7"} and all(v["gate"] is not None for v in final["norms"].values())
    assert any(v["steer"] > 0 for v in final["norms"].values()), "steering weights never moved"
    assert (sft / "best" / "model.safetensors").is_file() and (sft / "latest" / "train_state.pt").is_file()
    resumed = tmp / "resumed"
    train.main(["--sft", str(rows), "--out", str(resumed), "--resume", str(sft / "latest"), "--epochs", "9", "--val-rows", "8", "--eval-every", "100", *common[2:]])
    assert read_log(resumed / "log.jsonl")[0]["step"] > 0
    control = tmp / "control"
    train.main(["--sft", str(rows), "--out", str(control), "--epochs", "1", "--val-rows", "8", "--eval-every", "100", "--no-steer", *common])
    assert not any(v["steer"] for v in next(r for r in read_log(control / "log.jsonl") if r.get("event") == "final_val")["norms"].values())

    pattern = np.tile(np.arange(40, 56, dtype="<u2"), 400)
    (tmp / "cpt").mkdir()
    pattern.tofile(tmp / "cpt" / "a.u16")
    (tmp / "cpt" / "manifest.json").write_text(json.dumps({"train": [{"name": "a", "path": "a.u16", "weight": 1}], "val": [{"name": "a", "path": "a.u16"}]}))
    train.main(["--cpt", str(tmp / "cpt" / "manifest.json"), "--out", str(tmp / "cpt-out"), "--minutes", "0.15", "--eval-every", "5", "--eval-rows", "4", *common[:2], "--seq", "32",
                "--batch-tokens", "256", "--micro-rows", "4", "--warmup-steps", "2", "--log-every", "1", "--no-compile", "--ckpt-minutes", "100", "--lr-scale", "2"])
    log = [r for r in read_log(tmp / "cpt-out" / "log.jsonl") if "loss" in r]
    assert log[-1]["loss"]["lm"] < log[0]["loss"]["lm"] - 1.0, (log[0]["loss"], log[-1]["loss"])
    assert (tmp / "cpt-out" / "best" / "model.safetensors").is_file()
    return f"sft lm {first['lm']:.2f} to {last['lm']:.2f}, mode accuracy {final['accuracy']['mode']:.2f}; cpt lm {log[0]['loss']['lm']:.2f} to {log[-1]['loss']['lm']:.2f} in {len(log)} steps"


def test_step_without_aux_labels(tmp):
    """A batch whose rows carry no head labels still trains; chunked cross entropy equals the plain one; one permutation per epoch."""
    seq = 32
    torch.manual_seed(0)
    model = Model(small())
    x = torch.randint(16, 60, (4, seq))
    y = x.roll(-1, 1).masked_fill(torch.arange(seq) < 8, train.IGNORE)
    labels = torch.full((4, seq, 9), NO_LABEL, dtype=torch.long)
    totals, norm = train.train_step(model, train.head_names(model.c), list(model.parameters()), (x, y, labels), 2, True, torch.tensor(0.0), 0.1, "cpu", 1.0)
    assert totals["lm"].item() > 0 and totals["aux"].item() == 0 and torch.isfinite(norm), (totals, norm)
    logits = torch.randn(3, 300, 50, requires_grad=True)
    t = torch.randint(0, 50, (3, 300)).masked_fill(torch.rand(3, 300) < 0.3, train.IGNORE)
    plain = torch.nn.functional.cross_entropy(logits.flatten(0, 1), t.flatten(), ignore_index=train.IGNORE, reduction="sum")
    chunked = train.summed_ce(logits, t)
    assert torch.allclose(plain, chunked, rtol=1e-5), (plain, chunked)
    chunked.backward()
    folder = tmp / "rows"
    folder.mkdir()
    write_rows(folder, 10, seq, small())
    rows = train.Rows(folder, small(), seq, 4, 7, 2)
    first = rows.permutation(0)
    assert rows.permutation(0) is first and not np.array_equal(rows.permutation(1), first)
    assert np.array_equal(rows.permutation(0), np.random.default_rng([7, 0]).permutation(8))
    return "zero-aux step, chunked CE and the epoch permutation cache"


# g ----------------------------------------------------------------------------------------------------------------------


def test_export_round_trip(tmp):
    torch.manual_seed(5)
    model = randomize_couplings(Model(small(window=32))).eval()
    run = tmp / "small"
    save_checkpoint(run, model)
    (run / "tokenizer.json").write_text("{}")
    state = model.state_dict()
    expected = {
        "embed": state["embed.weight"], "blocks.0.ffn.up": torch.cat((state["blocks.0.ffn.w_gate.weight"], state["blocks.0.ffn.w_up.weight"])),
        "blocks.7.ffn.down": state["blocks.7.ffn.w_down.weight"], "helm.steer.4.weight": state["helm.steer.4.weight"],
        "helm.gate.7.weight": state["helm.gate.7.weight"], "helm.trunk.weight": state["helm.trunk.weight"],
        "helm.mode.weight": state["helm.mode.weight"], "sense.salience": state["sense.salience"], "norm": state["norm.weight"],
    }
    tolerance = {"f16": 1e-3, "q8": 0.01, "q4": 0.15}
    worst = {}
    for weights in export.TYPES:
        manifest = export.export(run, tmp / "out", weights)
        path = tmp / "out" / f"model.{weights}"
        assert path.stat().st_size == manifest["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"]
        assert manifest["format"] == "franok-echo-v4" and Config.from_dict(manifest["config"]) == model.c
        helm = manifest["config"]["helm"]
        assert helm["gate"] is True and helm["mode"] == list(MODE_CLASSES) and helm["turn_heads"]["level"] == ["simple", "standard", "technical"]
        assert not any(".vault" in n or "lora" in n or n.startswith("plan.") for n in manifest["tensors"])
        tensors = export.read_export(tmp / "out" / f"model-{weights}.json")
        assert {t["type"] for t in manifest["tensors"].values()} <= ({"f16"} if weights == "f16" else {weights, "q8", "f32"})
        for name, reference in expected.items():
            reference = reference.numpy()
            error = np.abs(tensors[name] - reference).max() / np.abs(reference).max()
            worst[weights] = max(worst.get(weights, 0), error)
            assert error < tolerance[weights], (weights, name, error)
    assert (tmp / "out" / "tokenizer.json").is_file()
    original = export.LIMIT
    export.LIMIT = 1000
    try:
        export.export(run, tmp / "too-big", "f16")
        raise AssertionError("an export over the size limit was written")
    except ValueError as error:
        assert "limit" in str(error)
    finally:
        export.LIMIT = original
    assert not (tmp / "too-big" / "model.f16").exists() and not list((tmp / "too-big").glob("*.tmp"))
    return ", ".join(f"{k} max error {v:.2g} of tensor max" for k, v in worst.items())


def main():
    tests = [
        test_conversion_matches_08_without_vault_and_lora, test_step_matches_forward, test_mode_is_causal, test_force_changes_register_and_logits,
        test_gold_mix, test_parameter_budget_and_f16_size, test_training_both_modes, test_step_without_aux_labels, test_export_round_trip,
    ]
    with tempfile.TemporaryDirectory() as directory:
        for test in tests:
            start = time.monotonic()
            folder = Path(directory) / test.__name__
            folder.mkdir()
            detail = test(folder) if test.__code__.co_argcount else test()
            print(f"ok {test.__name__} ({time.monotonic() - start:.1f}s): {detail}", flush=True)
    print("all v2 model tests passed")


if __name__ == "__main__":
    main()
