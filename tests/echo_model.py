"""Franok 0.7 model checks: python -m tests.echo_model [--device cuda]."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from training.sixth.export import export
from training.sixth.train import sampling_probabilities
from franok.echo import (
    ASSISTANT, BOS, END, NO_LABEL, PLAN_CLASSES, PLAN_HEADS, USER, Config, Model, chunk_gated_delta_rule, delta_rule,
    find_matches, turn_mean, unit,
)

SMALL = dict(
    vocab=48, width=32, layers=5, kinds="GGSGS", echo_layers=(2,), g_heads=2, g_dim=16,
    s_heads=4, s_kv_heads=2, s_dim=16, window=6, ffn=48, echo_heads=2, echo_dim=8,
    buckets=4, echo_cap=40, plan_layer=-1, sense_width=0,
)
PLAN = dict(plan_layer=1, plan_width=16, plan_heads=(5, 4, 3, 2, 3), plan_pick=4, sense_width=8, sense_tokens=5)


def session(rows, length, generator):
    """Small alphabet, several BOS-separated documents, a phrase repeated in each row."""
    ids = torch.randint(7, 11, (rows, length), generator=generator)
    phrase = torch.randint(7, 40, (6,), generator=generator)
    for r in range(rows):
        ids[r, 0] = BOS
        for start in (5, 19, 33, length - 7):
            ids[r, start : start + 6] = phrase
        ids[r, [14, 27, 40]] = BOS
    return ids


def model_for(**overrides):
    model = Model(Config(**{**SMALL, **overrides})).eval()
    for block in model.blocks:
        if block.recall is not None:
            torch.nn.init.normal_(block.recall.w_eo.weight, std=0.3)
            for bias in (block.recall.slot_bias, block.recall.dist_bias, block.recall.null_bias):
                torch.nn.init.normal_(bias, std=1.0)
    return model


def brute_matches(row, orders, matches, cap):
    row = row.tolist()
    T = len(row)
    doc = [max([s for s in range(t + 1) if row[s] == BOS], default=0) for t in range(T)]
    out = []
    for t in range(T):
        for n in orders:
            found = []
            if t - n + 1 >= doc[t]:
                found = [
                    s for s in range(t - 1, -1, -1)
                    if s - n + 1 >= doc[s] and doc[s] == doc[t] and t - s < cap
                    and row[s - n + 1 : s + 1] == row[t - n + 1 : t + 1]
                ][:matches]
            out.append(found + [-1] * (matches - len(found)))
    return torch.tensor(out).reshape(T, len(orders) * matches)


def check_matches(generator):
    ids = session(3, 60, generator)
    for cap in (12, 10**6):
        fast = find_matches(ids, (1, 2, 3, 4), 2, 48, cap)
        slow = torch.stack([brute_matches(row, (1, 2, 3, 4), 2, cap) for row in ids])
        assert torch.equal(fast, slow), f"match finder differs from brute force (cap {cap})"
        print(f"matches: cap {cap}: equal to brute force, {int((fast >= 0).sum())} of {fast.numel()} slots valid")
    bare = torch.randint(7, 10, (2, 30), generator=generator)
    assert torch.equal(find_matches(bare, (1, 2, 3, 4), 2, 48, 10**6), torch.stack([brute_matches(r, (1, 2, 3, 4), 2, 10**6) for r in bare]))
    print("matches: rows without BOS start one document at position 0")


def check_causality(model, ids, generator, device):
    with torch.no_grad():
        full = model(ids)
        worst = 0.0
        for t in range(0, ids.shape[1] - 1, 5):
            changed = ids.clone()
            changed[:, t + 1 :] = torch.randint(7, 40, changed[:, t + 1 :].shape, generator=generator).to(device)
            worst = max(worst, (model(changed)[:, : t + 1] - full[:, : t + 1]).abs().max().item())
        assert worst <= 1e-6, f"a later token changed an earlier logit by {worst}"
        print(f"causality: max change of earlier logits {worst:.1e}")
        if model.c.echo_layers:
            recall = model.blocks[2].recall
            saved = recall.w_eo.weight.clone()
            recall.w_eo.weight.zero_()
            live = (model(ids) - full).abs().max().item()
            recall.w_eo.weight.copy_(saved)
            assert live > 1e-3, "echo output has no effect on the logits"
            print(f"echo: switching its output off changes logits by {live:.2f}")


def check_step(model, ids, tolerance):
    with torch.no_grad():
        parallel = model(ids)
        state = model.init_state(ids.shape[0])
        stepped = torch.stack([model.step(ids[:, t], state)[0] for t in range(ids.shape[1])], 1)
        diff = (parallel - stepped).abs().max().item()
        assert diff <= tolerance, f"parallel and step logits differ by {diff}"
        attention = model.echo_attention(state)
    if attention:
        last = attention[2][0]
        total = sum(sum(w) for _, w in last["slots"].values()) / 2 + sum(last["null"]) / 2
        assert abs(total - 1) < 1e-5, f"echo weights sum to {total}"
    print(f"step: max |parallel - step| = {diff:.2e} over {ids.numel()} tokens (limit {tolerance:g})")


def check_kernels(model, ids):
    """fla gated delta kernel and flex attention against the naive loop and masked SDPA, in bf16."""
    B, T, H, K = 2, 300, 4, 128
    q, k, v = (torch.randn(B, T, H, K, device="cuda").bfloat16() for _ in range(3))
    q, k = unit(q).bfloat16(), unit(k).bfloat16()
    g = -torch.rand(B, T, H, device="cuda") * 0.3
    beta = torch.rand(B, T, H, device="cuda").bfloat16()
    reference = delta_rule(q.float(), k.float(), v.float(), g, beta.float())
    kernel, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, scale=K**-0.5)
    error = (kernel.float() - reference).abs().max().item() / reference.abs().max().item()
    assert error < 3e-2, f"fla kernel differs from the naive loop by {error:.3f} (relative)"
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        fast = model(ids).float()
        model.fast = False
        slow = model(ids).float()
        model.fast = True
    logits_error = (fast - slow).abs().max().item() / slow.abs().max().item()
    assert logits_error < 5e-2, f"fast and naive paths differ by {logits_error:.3f} (relative)"
    print(f"kernels: fla vs naive loop {error:.4f}, fast vs naive model logits {logits_error:.4f} (relative to the largest value)")


def check_gradients(model, ids):
    model.train()
    loss = torch.nn.functional.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
    loss.backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not dead, f"no finite gradient for {dead}"
    model.eval()
    print(f"gradients: finite for all {sum(1 for _ in model.parameters())} tensors, loss {loss.item():.3f}")


def chat_rows(generator):
    """Rows of USER/ASSISTANT/END turns: several turns, a BOS mid-row, a reply cut off by the end of the row or by the next
    USER, an ASSISTANT with no USER before it, and two ASSISTANT tokens in a row."""
    body = lambda n: torch.randint(8, 40, (n,), generator=generator).tolist()
    rows = [
        [BOS, USER, *body(4), ASSISTANT, *body(5), END, USER, *body(3), ASSISTANT, *body(6), END, USER, *body(2), ASSISTANT, *body(4), END],
        [ASSISTANT, *body(3), END, BOS, USER, *body(5), ASSISTANT, *body(4), USER, *body(3), ASSISTANT, ASSISTANT, *body(6), END, ASSISTANT, *body(2)],
        [BOS, USER, *body(5), ASSISTANT, *body(3), BOS, USER, *body(2), ASSISTANT, *body(7), END, USER, *body(4), ASSISTANT, *body(5)],
    ]
    length = max(map(len, rows))
    return torch.tensor([row + body(length - len(row)) for row in rows])


def plan_model(seed=11):
    """A Plan + Sense model whose steering, heads and sense weights are all non-zero."""
    torch.manual_seed(seed)
    model = model_for(**PLAN)
    with torch.no_grad():
        for name, p in model.plan.named_parameters():
            p.normal_(std=0.4) if p.ndim > 1 else p.copy_(1 + 0.2 * torch.randn_like(p) if name.startswith("norm") else 0.3 * torch.randn_like(p))
        model.sense.project.weight.normal_(std=1.0)
        model.sense.lang.weight.normal_(std=3.0)
        model.sense.salience.normal_(0.5, 1.0)
    return model


def zero_steering(model):
    with torch.no_grad():
        for steer in model.plan.steer.values():
            steer.weight.zero_()


def stepped(model, ids, force=None, per_step=None):
    """Logits from step() over [B, T] ids, and the state; per_step(t) gives the force of step t."""
    state = model.init_state(ids.shape[0])
    out = [model.step(ids[:, t], state, per_step(t) if per_step else force)[0] for t in range(ids.shape[1])]
    return torch.stack(out, 1), state


def pick_steps(model, ids):
    """The Pick logits [B, plan_pick] after each step()."""
    state = model.init_state(ids.shape[0])
    for t in range(ids.shape[1]):
        model.step(ids[:, t], state)
        yield state.plan["pick"].clone()


def check_plan_step(model, ids, tolerance):
    """step() against the parallel pass with non-zero steering: logits, plan probabilities and the register rule."""
    with torch.no_grad():
        parallel, heads = model(ids, return_plan=True)
        logits, state = stepped(model, ids)
        diff = (parallel - logits).abs().max().item()
        assert diff <= tolerance, f"parallel and step logits differ by {diff} with steering on"
        own = torch.cat([heads[name].softmax(-1) for name in PLAN_HEADS], -1)  # [B, T, P]
        # replay the stepper to compare its state with the plan logits and the register rule at every position
        replay = model.init_state(ids.shape[0])
        last = [None] * ids.shape[0]
        worst = 0.0
        asst_seen = 0
        for t in range(ids.shape[1]):
            model.step(ids[:, t], replay)
            for b in range(ids.shape[0]):
                token = int(ids[b, t])
                if token == ASSISTANT:
                    last[b] = own[b, t]
                    worst = max(worst, (replay.plan["own"][b] - own[b, t]).abs().max().item())
                    asst_seen += 1
                elif token == END:
                    last[b] = None
                expected = last[b] if last[b] is not None else torch.zeros_like(own[0, 0])
                held = replay.plan["p"][b] if bool(replay.plan["active"][b]) else torch.zeros_like(expected)
                assert bool(replay.plan["active"][b]) == (last[b] is not None), f"register active flag wrong at row {b}, position {t}"
                assert (held - expected).abs().max().item() <= tolerance, f"register wrong at row {b}, position {t}"
        assert worst <= tolerance, f"plan probabilities differ by {worst} between step and parallel"
        pick = torch.stack(list(pick_steps(model, ids)), 1)
        pick_diff = (pick - heads["pick"]).abs().max().item()
        assert pick_diff <= tolerance, f"pick logits differ by {pick_diff} between step and parallel"
        x, matches, fast = model.lower(ids)
        register = model.plan(x, ids)[1]
        assert register.shape == (*ids.shape, model.c.plan_classes)
    print(f"plan: step vs parallel logits {diff:.1e}, plan probabilities {worst:.1e} over {asst_seen} ASSISTANT tokens, pick logits {pick_diff:.1e}; register set at ASSISTANT, held, zero from END")


def check_register_rule(model, ids):
    """The parallel register against a brute-force reading of the spec."""
    with torch.no_grad():
        _, heads = model(ids, return_plan=True)
        own = torch.cat([heads[name].softmax(-1) for name in PLAN_HEADS], -1)
        x, _, _ = model.lower(ids)
        register = model.plan(x, ids)[1]
    for b in range(ids.shape[0]):
        row = ids[b].tolist()
        for t in range(len(row)):
            a = max([s for s in range(t + 1) if row[s] == ASSISTANT], default=None)
            live = a is not None and not any(row[e] == END for e in range(a + 1, t + 1))
            expected = own[b, a] if live else torch.zeros_like(register[b, t])
            assert torch.equal(register[b, t], expected), f"register differs from the spec at row {b}, position {t}"
    print("register: equals the spec's rule at every position of every row")


def check_turn_mean(generator):
    ids = chat_rows(generator)
    h = torch.randn(*ids.shape, 6, generator=generator)
    m = turn_mean(h, ids)
    for b in range(ids.shape[0]):
        row = ids[b].tolist()
        for a in range(len(row)):
            if row[a] != ASSISTANT:
                continue
            u = max([s for s in range(a) if row[s] == USER], default=None)
            span = [] if u is None else [s for s in range(u + 1, a) if row[s] != ASSISTANT]
            expected = h[b, span].double().mean(0).float() if span else torch.zeros(6)
            assert torch.allclose(m[b, a], expected, atol=1e-6), f"turn mean wrong at row {b}, position {a}"
    long = torch.full((1, 8192), 9)
    long[0, 100], long[0, 8000], long[0, 8100] = USER, ASSISTANT, ASSISTANT
    h = 1000 + torch.randn(1, 8192, 4, generator=generator)
    m = turn_mean(h, long)
    take = [s for s in range(101, 8100) if s != 8000]
    for a, span in ((8000, list(range(101, 8000))), (8100, take)):
        expected = h[0, span].double().mean(0)
        assert (m[0, a].double() - expected).abs().max() < 2e-4, "turn mean drifts over 8192 tokens"
    print("turn mean: equals the spec on chat rows; exact over 8192 tokens at offset 1000")


def check_force(model, ids, tolerance):
    """step(force=...) against the parallel pass with the same forced register."""
    cases = [
        {"format": 2},
        {"intent": 3, "decision": 1, "length": 0, "tone": 2},
        {"format": [1, None, 2], "length": [None, 1, -1], "tone": [0, 1, None]},
        {name: model.plan.classes[name] - 1 for name in PLAN_HEADS},
    ]
    with torch.no_grad():
        base = model(ids)
        for force in cases:
            parallel = model(ids, force=force)
            logits, state = stepped(model, ids, force)
            diff = (parallel - logits).abs().max().item()
            assert diff <= tolerance, f"forced step and parallel differ by {diff} for {force}"
            assert (parallel - base).abs().max().item() > 1e-4, f"forcing {force} changed nothing"
        read = model.read_plan(stepped(model, ids, {"format": 2})[1])
        assert read[0]["register"]["format"][2] == 1.0 and abs(sum(read[0]["own"]["format"]) - 1) < 1e-5
        assert read[0]["own"]["format"] != read[0]["register"]["format"], "own probabilities must stay the model's"
    print(f"force: step equals parallel for {len(cases)} override sets (max {diff:.1e}); own probabilities stay reported")


def check_gold_mix(model, ids, generator, tolerance):
    B, T = ids.shape
    classes = [model.plan.classes[name] for name in PLAN_HEADS]
    labels = torch.full((B, T, len(PLAN_HEADS)), NO_LABEL, dtype=torch.uint8)
    for b in range(B):
        for t in range(T):
            if ids[b, t] == ASSISTANT:
                for k, K in enumerate(classes):
                    if torch.rand((), generator=generator) < 0.7:  # some heads unlabelled
                        labels[b, t, k] = int(torch.randint(K, (), generator=generator))
    names = list(PLAN_HEADS)

    def per_step(t):
        out = {}
        for name in ("format", "length"):
            k = names.index(name)
            out[name] = [None if ids[b, t] != ASSISTANT or labels[b, t, k] == NO_LABEL else int(labels[b, t, k]) for b in range(B)]
        return out

    with torch.no_grad():
        gold = model(ids, plan_labels=labels, gold_mix=1.0)
        logits, _ = stepped(model, ids, per_step=per_step)
        assert (gold - logits).abs().max().item() <= tolerance, "gold_mix=1 differs from forcing the labelled classes"
        assert torch.equal(model(ids, plan_labels=labels, gold_mix=0.0), model(ids)), "gold_mix=0 must ignore the labels"
        intent_only = torch.full_like(labels, NO_LABEL)
        intent_only[..., 0] = labels[..., 0]
        intent_only[..., 1] = labels[..., 1]
        intent_only[..., 4] = labels[..., 4]
        assert torch.equal(model(ids, plan_labels=intent_only, gold_mix=1.0), model(ids)), "only format and length are ever replaced"
        torch.manual_seed(5)
        half = model(ids, plan_labels=labels, gold_mix=0.5)
        assert (half - model(ids)).abs().max() > 0 and not torch.equal(half, gold), "gold_mix=0.5 should replace some replies only"
        try:
            model(ids, gold_mix=1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("gold_mix without labels must fail")
    print("gold mix: 1.0 equals forcing the labelled format and length; 0 and unlabelled heads change nothing")


def check_plan_free(ids):
    """Zero steering is the plan-less model bit for bit; a plan-less config has the 0.6 keys."""
    torch.manual_seed(2)
    plain = model_for()
    assert not any(k.startswith(("plan.", "sense.")) for k in plain.state_dict()), "0.6 config grew new keys"
    full = plan_model()
    base = {k: v for k, v in plain.state_dict().items()}
    full.load_state_dict(base, strict=False)
    zero_steering(full)
    with torch.no_grad():
        assert torch.equal(plain(ids), full(ids)), "zero steering changed the logits"
        assert torch.equal(stepped(plain, ids)[0], stepped(full, ids)[0]), "zero steering changed the stepped logits"
    torch.manual_seed(4)
    a = Model(Config(**SMALL))
    torch.manual_seed(4)
    b = Model(Config(**{**SMALL, **PLAN}))
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()), "the Plan and Sense modules shifted the 0.6 initialisation"
    assert all(not b.plan.steer[k].weight.detach().any() for k in b.plan.steer) and abs(float(b.sense.salience[0].detach()) - 0.5413) < 1e-6
    print("plan-free: zero steering equals the 0.6 logits exactly (parallel and step); 0.6 keys and init unchanged")


def check_sense(model):
    c = model.c
    with torch.no_grad():
        meaning, lang = model.sense([])
        assert meaning.shape == (0, c.sense_width) and lang.shape == (0, 2)
        meaning, lang = model.sense([[], [1, 2, 3, 15], [20, 21, 22]])
        assert not meaning[:2].any() and torch.equal(lang[:2], torch.full((2, 2), 0.5)), "empty and all-special rows must give zeros and 0.5"
        assert torch.allclose(meaning[2].norm(), torch.tensor(1.0), atol=1e-4) and abs(lang[2].sum() - 1) < 1e-6
        again, _ = model.sense([[1, 20, 3, 21, 15, 22, 0]])
        assert torch.allclose(again[0], meaning[2], atol=1e-6), "ids below 16 must be ignored"
        long = [20 + i % 20 for i in range(12)]
        assert torch.equal(model.sense([long])[0], model.sense([long[: c.sense_tokens]])[0]), "only the first sense_tokens ids count"
        assert not torch.equal(model.sense([long[:3]])[0], model.sense([long[:4]])[0])
        row = [17, 30, 30, 41]
        E, s = model.embed.weight, model.sense.salience
        a = torch.nn.functional.softplus(s[row])
        v = model.sense.project(((a[:, None] * E[row]).sum(0) / a.sum()))
        assert torch.allclose(model.sense([row])[0][0], v * torch.rsqrt(v.square().sum() + 1e-6), atol=1e-6)
        expected = model.sense.lang(E[row].mean(0)).softmax(-1)
        assert torch.allclose(model.sense([row])[1][0], expected, atol=1e-6)
        try:
            model.sense([[c.vocab]])
        except ValueError:
            pass
        else:
            raise AssertionError("an id outside the vocabulary must fail")
    model.sense([row])[0].sum().backward()
    assert model.sense.salience.grad is not None and model.embed.weight.grad is None, "sense trains salience and keeps the embedding frozen"
    model.zero_grad()
    print("sense: empty rows, ids < 16 ignored, truncation, unit norm, formula and frozen embedding all hold")


def check_plan_gradients(model, ids):
    """The LM loss reaches the steering matrices only; head losses reach the heads."""
    model.train()
    model.zero_grad()
    logits, heads = model(ids[:, :-1], return_plan=True)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).backward(retain_graph=True)
    assert all(w.weight.grad is not None and w.weight.grad.abs().sum() > 0 for w in model.plan.steer.values()), "no gradient for the steering"
    assert model.plan.trunk.weight.grad is None and model.plan.intent.weight.grad is None, "the register must be detached from the heads"
    model.zero_grad()
    (heads["intent"].square().mean() + heads["tone"].square().mean() + heads["pick"].square().mean()).backward()
    assert model.plan.intent.weight.grad is not None and model.plan.trunk.weight.grad is not None
    assert model.plan.tone.weight.grad is not None and model.plan.pick.weight.grad is not None and model.plan.pick_norm.weight.grad is not None
    model.zero_grad()
    model.eval()
    print("gradients: LM loss trains the steering only, head losses train the heads")


def check_config():
    for bad in (dict(plan_layer=4), dict(plan_layer=-2), dict(plan_heads=(1, 2, 3, 4)), dict(plan_heads=(1, 0, 1, 1, 1)), dict(plan_pick=-1), dict(sense_width=-1), dict(sense_width=4, sense_tokens=0)):
        try:
            Config(**{**SMALL, **PLAN, **bad})
        except ValueError:
            continue
        raise AssertionError(f"{bad} should be rejected")
    assert {k: len(v) for k, v in PLAN_CLASSES.items()} == dict(zip(PLAN_HEADS, Config().plan_heads))
    c = Config(**{**SMALL, **PLAN})
    assert Config.from_dict(json.loads(json.dumps(c.to_dict()))) == c
    print("config: bad Plan and Sense settings rejected, classes match plan_heads, round trip equal")


def check_convert():
    """training.seventh.convert on a 0.6 f32 export written by the real exporter (a manifest without Plan or Sense keys)."""
    plan = json.dumps(dict(plan_layer=1, plan_width=16, plan_heads=[5, 4, 3, 2, 3], plan_pick=4, sense_width=8, sense_tokens=5))
    torch.manual_seed(9)
    old = model_for()
    ids = chat_rows(torch.Generator().manual_seed(3))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "run").mkdir()
        save_file({k: v.contiguous() for k, v in old.state_dict().items()}, str(tmp / "run/model.safetensors"))
        (tmp / "run/config.json").write_text(json.dumps(old.c.to_dict()))
        export(tmp / "run", tmp / "export", "f32", 32)
        manifest = json.loads((tmp / "export/model-f32.json").read_text())
        for key in ("plan_layer", "plan_width", "plan_heads", "sense_width", "sense_tokens"):
            manifest["config"].pop(key)  # the released 0.6 manifest has none
        (tmp / "model-f32.json").write_text(json.dumps(manifest))

        def convert(out, weights=tmp / "export/model.f32", *extra):
            return subprocess.run(
                [sys.executable, "-m", "training.seventh.convert", "--manifest", str(tmp / "model-f32.json"), "--weights", str(weights), "--out", str(out), "--config", plan, *extra],
                capture_output=True, text=True,
            )

        done = convert(tmp / "v7")
        assert done.returncode == 0, done.stderr
        new = Model(Config.from_dict(json.loads((tmp / "v7/config.json").read_text()))).eval()
        new.load_state_dict(load_file(str(tmp / "v7/model.safetensors")))
        state = new.state_dict()
        assert all(torch.equal(v, state[k]) for k, v in old.state_dict().items()), "converted 0.6 weights differ from the originals"
        assert not state["plan.steer.2.weight"].any() and new.plan is not None and new.sense is not None
        with torch.no_grad():
            assert torch.equal(new(ids), old(ids)), "converted model does not reproduce the 0.6 logits"
        assert convert(tmp / "v7").returncode != 0, "converting into a used folder must fail"
        broken = tmp / "broken.f32"
        data = bytearray((tmp / "export/model.f32").read_bytes())
        data[100] ^= 1
        broken.write_bytes(bytes(data))
        failed = convert(tmp / "v7b", broken)
        assert failed.returncode != 0 and "sha256" in failed.stderr and not (tmp / "v7b").exists(), "a corrupt payload must be refused"
    print(f"convert: {done.stdout.strip().splitlines()[-1].split(': ', 1)[1]}; used folder and corrupt payload refused")


def write_rows(folder, config, rows=48, seq=40, seed=1):
    """Random chat rows with labels a head can learn: the classes come from the first user-message tokens."""
    g = np.random.default_rng(seed)
    tokens, mask = np.zeros((rows, seq), "<u2"), np.zeros((rows, seq), "u1")
    plan, pick = np.full((rows, seq, len(PLAN_HEADS)), NO_LABEL, "u1"), np.full((rows, seq), NO_LABEL, "u1")
    for r in range(rows):
        body, reply = g.integers(8, 40, 6), g.integers(8, 40, 8)
        row = [BOS, USER, *body, ASSISTANT, *reply, END]
        tokens[r, : len(row)] = row
        a = 2 + len(body)
        mask[r, a + 1 : len(row)] = 1
        plan[r, a] = [body[k % 2] % K for k, K in enumerate(config.plan_heads)]
        pick[r, 2:a] = 0
        pick[r, 2] = 1
    folder.mkdir(parents=True)
    for name, array in (("tokens", tokens), ("mask", mask), ("plan", plan), ("pick", pick)):
        array.tofile(folder / f"{name}.bin")
    (folder / "manifest.json").write_text(json.dumps({"rows": rows, "seq": seq}))


def check_train():
    """training.seventh.train on CPU: 20 steps lower the head loss and plan-eval.json appears; heads-only keeps the steering at zero."""
    torch.manual_seed(6)
    model = model_for(**PLAN)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "init").mkdir()
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(tmp / "init/model.safetensors"))
        (tmp / "init/config.json").write_text(json.dumps(model.c.to_dict()))
        write_rows(tmp / "data", model.c)

        def train(out, *extra):
            done = subprocess.run(
                [sys.executable, "-m", "training.seventh.train", "--data", str(tmp / "data"), "--init", str(tmp / "init"), "--out", str(tmp / out),
                 "--minutes", "5", "--max-steps", "20", "--batch-tokens", "160", "--micro-rows", "4", "--val-rows", "4", "--no-compile",
                 "--lr", "1e-2", "--warmup-steps", "1", "--log-every", "5", "--eval-every", "20", *extra],
                capture_output=True, text=True,
            )
            assert done.returncode == 0, done.stderr
            logs = [json.loads(line) for line in (tmp / out / "log.jsonl").read_text().splitlines()]
            return [r for r in logs if "loss_intent" in r], json.loads((tmp / out / "plan-eval.json").read_text()), logs[0]

        steps, report, start = train("full")
        names = [f"loss_{n}" for n in (*PLAN_HEADS, "pick")]
        first, last = (sum(r[n] for n in names) for r in (steps[0], steps[-1]))
        assert last < first, f"head loss did not fall: {first:.3f} -> {last:.3f}"
        assert set(report["heads"]) == set(PLAN_HEADS) and report["pick"]["labelled"] > 0 and report["step"] == 20
        assert list(report["thresholds"]) == list(PLAN_CLASSES["decision"][1 : model.c.plan_heads[1]]), "thresholds must cover every decision class but answer"
        assert report["lm_val_loss"]["steering_on"] is not None and report["lm_val_loss"]["steering_off"] is not None
        assert start["trainable"] == sum(p.numel() for p in model.plan.parameters()) and start["params"] == sum(p.numel() for p in model.parameters())
        trained = load_file(str(tmp / "full/latest/model.safetensors"))
        before = model.state_dict()
        assert all(torch.equal(trained[k], v) for k, v in before.items() if not k.startswith("plan.")), "a frozen weight changed"
        assert any(trained[k].abs().sum() > 0 for k in trained if k.startswith("plan.steer")), "the steering did not train"
        heads, head_report, _ = train("heads", "--heads-only", "--max-steps", "6", "--log-every", "2")
        assert head_report["lm_val_loss"] == {"steering_on": None, "steering_off": None, "tokens": 0} and head_report["heads_only"]
        trained = load_file(str(tmp / "heads/latest/model.safetensors"))
        assert all(not trained[k].any() for k in trained if k.startswith("plan.steer")), "heads-only moved the steering"
        assert sum(r[n] for n in names for r in heads[-1:]) < sum(r[n] for n in names for r in heads[:1])
    print(f"train: head loss {first:.2f} -> {last:.2f} in 20 steps, plan-eval.json written, 0.6 weights frozen; heads-only leaves the steering at zero")


def check_sampler():
    sizes = [4e9, 0.44e9 / 1000, 1e9]
    p = sampling_probabilities([1.0, 0.004, 0.5], sizes, 5e9, 4)
    epochs = p * 5e9 / np.array(sizes)
    assert abs(p.sum() - 1) < 1e-12 and epochs.max() <= 4 + 1e-9
    uncapped = np.array([1.0, 0.004, 0.5]) / 1.504
    assert uncapped[1] * 5e9 / sizes[1] > 4 and epochs[1] <= 4 + 1e-9, "small source not capped"
    print(f"sampler: small source repeats {epochs[1]:.2f}x (uncapped {uncapped[1] * 5e9 / sizes[1]:.0f}x)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = args.device
    tolerance = 1e-4 if device == "cpu" else 1e-3
    generator = torch.Generator().manual_seed(7)
    torch.manual_seed(7)

    check_matches(generator)
    check_sampler()
    for echo_layers in ((2,), ()):
        print(f"-- echo_layers={echo_layers}")
        model = model_for(echo_layers=echo_layers).to(device)
        ids = session(2, 48, generator).to(device)
        check_causality(model, ids, generator, device)
        if device == "cuda" and echo_layers:
            check_kernels(model, ids)
        check_step(model, ids, tolerance)
        check_gradients(model, ids)

    print("-- plan and sense")
    chat = chat_rows(generator).to(device)
    model = plan_model().to(device)
    check_causality(model, chat, generator, device)
    check_step(model, chat, tolerance)
    check_plan_step(model, chat, tolerance)
    check_register_rule(model, chat)
    check_turn_mean(generator)
    check_force(model, chat, tolerance)
    check_gold_mix(model, chat, generator, tolerance)
    check_plan_free(chat)
    check_sense(model)
    check_plan_gradients(model, chat)
    check_config()
    check_convert()
    check_train()

    config = Config()
    assert Config.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    full = Model(config)
    count = sum(p.numel() for p in full.parameters())
    new = sum(p.numel() for p in full.plan.parameters()) + sum(p.numel() for p in full.sense.parameters())
    print(f"parameters (V={config.vocab}): {count:,} ({count / 1e6:.2f}M), Plan {sum(p.numel() for p in full.plan.parameters()):,}, Sense {sum(p.numel() for p in full.sense.parameters()):,}")
    assert (count, new) == (48_892_700, 353_322 + 66_562), "parameter counts differ from the spec"
    assert sum(p.numel() for p in Model(Config(plan_layer=-1, sense_width=0)).parameters()) == 48_472_816

if __name__ == "__main__":
    main()
