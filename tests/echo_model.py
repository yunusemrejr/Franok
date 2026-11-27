"""Franok 0.6 model checks: python -m tests.echo_model [--device cuda]."""

import argparse
import json

import numpy as np
import torch

from training.sixth.train import sampling_probabilities
from franok.echo import BOS, Config, Model, chunk_gated_delta_rule, delta_rule, find_matches, unit

SMALL = dict(
    vocab=48, width=32, layers=5, kinds="GGSGS", echo_layers=(2,), g_heads=2, g_dim=16,
    s_heads=4, s_kv_heads=2, s_dim=16, window=6, ffn=48, echo_heads=2, echo_dim=8,
    buckets=4, echo_cap=40,
)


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

    config = Config()
    assert Config.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    full = Model(config)
    count = sum(p.numel() for p in full.parameters())
    print(f"parameters (V={config.vocab}): {count:,} ({count / 1e6:.2f}M)")
    assert 46e6 < count < 50e6


if __name__ == "__main__":
    main()
