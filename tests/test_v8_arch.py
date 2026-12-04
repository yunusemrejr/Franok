"""Franok 0.8.0 architecture unit tests: python -m tests.test_v8_arch [--device cuda]."""

import argparse
import json
import math

import torch
import torch.nn.functional as F

from franok.echo import (
    ASSISTANT,
    BOS,
    END,
    PLAN_CLASSES,
    PLAN_HEADS,
    USER,
    Config,
    Echo,
    LoRABank,
    Model,
    VaultMemory,
    VaultState,
    WindowAttention,
    route_lora,
    upgrade_v7_to_v8,
)

SMALL_V7 = dict(
    vocab=64,
    width=32,
    layers=5,
    kinds="GSGGS",
    echo_layers=(2,),
    g_heads=2,
    g_dim=16,
    s_heads=4,
    s_kv_heads=2,
    s_dim=16,
    window=6,
    ffn=48,
    echo_heads=2,
    echo_dim=8,
    buckets=4,
    echo_cap=40,
    plan_layer=2,
    plan_width=16,
    plan_heads=(12, 10, 6, 4, 6),
    plan_pick=4,
    sense_width=8,
    sense_tokens=8,
)

SMALL_V8 = dict(
    **SMALL_V7,
    sink_tokens=4,
    vault_layers=(1, 3),
    vault_heads=4,
    vault_kv_heads=2,
    vault_dim=8,
    vault_chunk=8,
    vault_topk=2,
    lora_adapters=4,
    lora_rank=4,
    lora_alpha=8.0,
    lora_names=("general", "reason", "memory", "turkish"),
)


def make_ids(batch, length, generator, vocab=64):
    ids = torch.randint(8, vocab, (batch, length), generator=generator)
    ids[:, 0] = BOS
    if length >= 16:
        ids[:, 1] = USER
        ids[:, 6] = ASSISTANT
        ids[:, 14] = END
    if length >= 32:
        ids[:, 16] = USER
        ids[:, 22] = ASSISTANT
        ids[:, 30] = END
    if length >= 44:
        ids[:, 32] = USER
        ids[:, 38] = ASSISTANT
    return ids


def activate_v8_weights(model, seed=101):
    """Give zero-initialized residual modules non-zero weights so parity, causality, and gradient tests exercise them."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if model.plan is not None:
            for steer in model.plan.steer.values():
                steer.weight.copy_(torch.randn(steer.weight.shape, generator=g) * 0.25)
        for block in model.blocks:
            if block.recall is not None:
                block.recall.w_eo.weight.copy_(torch.randn(block.recall.w_eo.weight.shape, generator=g) * 0.25)
                block.recall.null_bias.copy_(torch.randn(block.recall.null_bias.shape, generator=g) * 0.5)
            if block.vault is not None:
                block.vault.out.weight.copy_(torch.randn(block.vault.out.weight.shape, generator=g) * 0.25)
                block.vault.null_bias.copy_(torch.randn(block.vault.null_bias.shape, generator=g) * 0.5)
                block.vault.gist_bias.copy_(torch.randn(block.vault.gist_bias.shape, generator=g) * 0.5)
                block.vault.sal_proj.weight.copy_(torch.randn(block.vault.sal_proj.weight.shape, generator=g) * 0.5)
            if block.ffn.lora is not None:
                block.ffn.lora.up_B.copy_(torch.randn(block.ffn.lora.up_B.shape, generator=g) * 0.15)
                block.ffn.lora.down_B.copy_(torch.randn(block.ffn.lora.down_B.shape, generator=g) * 0.15)
    return model


def stepped(model, ids, lora_weights=None):
    state = model.init_state(ids.shape[0])
    outs = []
    for t in range(ids.shape[1]):
        lw = lora_weights[:, t] if (lora_weights is not None and lora_weights.ndim == 3) else lora_weights
        logits, state = model.step(ids[:, t], state, lora_weights=lw)
        outs.append(logits)
    return torch.stack(outs, dim=1), state


def test_config_v8_and_compat():
    assert Echo is Model
    c07 = Config()
    assert c07.sink_tokens == 0
    assert c07.vault_layers == ()
    assert c07.lora_adapters == 0
    assert c07.lora_names == ()
    assert c07.window == 512

    c08 = Config.v8()
    assert c08.vocab == 16384 and c08.width == 512 and c08.layers == 12
    assert c08.kinds == "GGGSGGGSGGGS" and c08.echo_layers == (7,)
    assert c08.plan_layer == 7 and c08.sense_width == 96
    assert c08.window == 1024 and c08.sink_tokens == 16
    assert c08.vault_layers == (3, 7, 11)
    assert (c08.vault_heads, c08.vault_kv_heads, c08.vault_dim) == (4, 2, 64)
    assert (c08.vault_chunk, c08.vault_topk) == (32, 8)
    assert (c08.lora_adapters, c08.lora_rank, c08.lora_alpha) == (4, 16, 16.0)
    assert c08.lora_names == ("general", "reason", "memory", "turkish")

    assert Config.from_dict(json.loads(json.dumps(c08.to_dict()))) == c08
    # Legacy 0.7 dict without v8 keys loads cleanly with v8 defaults off
    legacy = {k: v for k, v in c07.to_dict().items() if not k.startswith(("sink_", "vault_", "lora_"))}
    assert Config.from_dict(legacy) == c07

    # Invalid v8 configs rejected
    for bad in (
        dict(sink_tokens=-1),
        dict(vault_layers=(99,)),
        dict(vault_layers=(1,), vault_heads=5, vault_kv_heads=2),
        dict(vault_layers=(1,), vault_chunk=0),
        dict(vault_layers=(1,), vault_topk=0),
        dict(lora_adapters=-1),
        dict(lora_adapters=2, lora_rank=0),
        dict(lora_adapters=2, lora_names=("a", "b", "c")),
    ):
        try:
            Config(**{**SMALL_V7, **bad})
        except ValueError:
            continue
        raise AssertionError(f"bad v8 config {bad} was not rejected")

    print("config: v8 defaults, JSON round-trip, 0.7 dict compat and validation ok")


def test_attention_sinks(device, tolerance):
    torch.manual_seed(11)
    cfg = Config(**{**SMALL_V7, "window": 6, "sink_tokens": 4})
    attn = WindowAttention(cfg).to(device).eval()
    B, T = 2, 32
    u = torch.randn(B, T, cfg.width, device=device)
    with torch.no_grad():
        par = attn(u, fast=False)
        st = attn.init_state(B, device)
        seq = torch.stack([attn.step(u[:, t], st, t) for t in range(T)], dim=1)
        diff = (par - seq).abs().max().item()
        assert diff < tolerance, f"WindowAttention sink parallel vs step diff {diff}"
        assert st["sink_k"].shape == (B, cfg.sink_tokens, cfg.s_kv_heads, cfg.s_dim)
        assert st["k"].shape == (B, cfg.window, cfg.s_kv_heads, cfg.s_dim)

        # Verify sink token at position 0 still influences token T-1 (well beyond window=6)
        u_mod = u.clone()
        u_mod[:, 0] += 5.0
        par_mod = attn(u_mod, fast=False)
        sink_effect = (par_mod[:, -1] - par[:, -1]).abs().max().item()
        assert sink_effect > 1e-3, f"sink token 0 had no effect on position {T - 1}: {sink_effect}"

        # Verify evicted middle token (position sink_tokens = 4, outside window for T-1=31) has ZERO effect on T-1
        u_mid = u.clone()
        u_mid[:, cfg.sink_tokens] += 5.0
        par_mid = attn(u_mid, fast=False)
        mid_effect = (par_mid[:, -1] - par[:, -1]).abs().max().item()
        assert mid_effect <= 1e-6, f"evicted token {cfg.sink_tokens} leaked to position {T - 1}: {mid_effect}"

        # Also test W < sink_tokens edge case
        cfg_edge = Config(**{**SMALL_V7, "window": 3, "sink_tokens": 5})
        attn_edge = WindowAttention(cfg_edge).to(device).eval()
        u_e = torch.randn(B, 20, cfg_edge.width, device=device)
        par_e = attn_edge(u_e, fast=False)
        st_e = attn_edge.init_state(B, device)
        seq_e = torch.stack([attn_edge.step(u_e[:, t], st_e, t) for t in range(20)], dim=1)
        diff_e = (par_e - seq_e).abs().max().item()
        assert diff_e < tolerance, f"WindowAttention W<sink parallel vs step diff {diff_e}"

        if device == "cuda":
            with torch.autocast("cuda", torch.bfloat16):
                par_flex = attn(u, fast=True).float()
                par_sdpa = attn(u, fast=False).float()
            rel = (par_flex - par_sdpa).abs().max().item() / par_sdpa.abs().max().item()
            assert rel < 5e-2, f"flex_attention vs SDPA sink diff {rel}"
    print(f"sinks: parallel vs step max diff {diff:.2e} (W<sink {diff_e:.2e}), sink effect {sink_effect:.2f}, evicted leak {mid_effect:.1e}")


def brute_vault_reference(vault, u):
    """Exact token-by-token mathematical reference of VaultMemory for verification."""
    B, T, D_in = u.shape
    C = vault.chunk
    H, HKV, G, D = vault.heads, vault.kv_heads, vault.group, vault.dim
    scale = D**-0.5
    q, k, v, sal = vault._project(u)
    out = u.new_zeros(B, T, D_in)
    num_chunks = (T - 1) // C
    k_gists, v_gists = [], []
    for c in range(num_chunks):
        s, e = c * C, (c + 1) * C
        w = sal[:, s:e].softmax(dim=-1)
        kg = vault.knorm((w[..., None, None] * k[:, s:e]).sum(dim=1)).float()
        vg = (w[..., None, None] * v[:, s:e]).sum(dim=1)
        k_gists.append(kg)
        v_gists.append(vg)
    for t in range(T):
        ct = t // C
        if ct == 0:
            continue
        kg_all = torch.stack(k_gists[:ct], dim=1)  # [B, ct, HKV, D]
        vg_all = torch.stack(v_gists[:ct], dim=1)
        for b in range(B):
            gist_logits = torch.zeros(H, ct, device=u.device)
            for h in range(H):
                kvh = h // G
                gist_logits[h] = (q[b, t, h] @ kg_all[b, :, kvh].T) * scale
            coarse = gist_logits.mean(dim=0)
            M = min(vault.topk, ct)
            top = coarse.topk(M).indices.tolist()
            fine_pos = [j for c in top for j in range(c * C, (c + 1) * C)]
            o_heads = []
            for h in range(H):
                kvh = h // G
                fine_logits = (q[b, t, h] @ k[b, fine_pos, kvh].T) * scale
                logits = torch.cat([
                    vault.null_bias[h : h + 1],
                    gist_logits[h] + vault.gist_bias[h],
                    fine_logits,
                ])
                probs = logits.softmax(dim=0)
                val = (probs[1 : 1 + ct, None] * vg_all[b, :, kvh]).sum(dim=0) + (
                    probs[1 + ct :, None] * v[b, fine_pos, kvh]
                ).sum(dim=0)
                o_heads.append(val)
            out[b, t] = vault.out(torch.cat(o_heads).to(u.dtype))
    return out


def test_vault_memory(device, tolerance):
    torch.manual_seed(23)
    cfg = Config(**SMALL_V8)
    vault = VaultMemory(cfg).to(device).eval()
    # Zero-init check before activating
    assert not vault.out.weight.any(), "VaultMemory.out must be zero-initialized"
    u0 = torch.randn(2, 24, cfg.width, device=device)
    with torch.no_grad():
        assert torch.equal(vault(u0), torch.zeros_like(u0)), "step-0 VaultMemory output must be exact zeros"

    with torch.no_grad():
        vault.out.weight.normal_(std=0.3)
        vault.null_bias.normal_(std=0.5)
        vault.gist_bias.normal_(std=0.5)
        vault.sal_proj.weight.normal_(std=0.5)

    # Brute-force reference parity + step parity across multiple chunks
    B, T = 2, 48
    u = torch.randn(B, T, cfg.width, device=device)
    with torch.no_grad():
        par = vault(u)
        ref = brute_vault_reference(vault, u)
        ref_diff = (par - ref).abs().max().item()
        assert ref_diff < tolerance, f"VaultMemory forward vs brute reference diff {ref_diff}"
        assert torch.equal(par[:, : cfg.vault_chunk], torch.zeros_like(par[:, : cfg.vault_chunk])), "chunk 0 must be exact zeros"

        st = vault.init_state(B, device)
        assert isinstance(st, VaultState)
        seq = torch.stack([vault.step(u[:, t], st) for t in range(T)], dim=1)
        step_diff = (par - seq).abs().max().item()
        assert step_diff < tolerance, f"VaultMemory forward vs step diff {step_diff}"

        # Test > 256 query blocking path (T = 300 > Q_BLOCK = 256)
        u_long = torch.randn(1, 300, cfg.width, device=device)
        par_long = vault(u_long)
        st_long = vault.init_state(1, device)
        seq_long = torch.stack([vault.step(u_long[:, t], st_long) for t in range(300)], dim=1)
        long_diff = (par_long - seq_long).abs().max().item()
        assert long_diff < tolerance, f"VaultMemory 300-token blocked forward vs step diff {long_diff}"
    print(f"vault: brute ref diff {ref_diff:.2e}, step diff {step_diff:.2e} (T=48), blocked step diff {long_diff:.2e} (T=300)")


def test_lora_bank_and_routing(device, tolerance):
    torch.manual_seed(31)
    cfg = Config(**SMALL_V8)
    bank = LoRABank(cfg).to(device)
    assert bank.up_A.shape == (cfg.lora_adapters, cfg.lora_rank, cfg.width)
    assert bank.up_B.shape == (cfg.lora_adapters, 2 * cfg.ffn, cfg.lora_rank)
    assert bank.down_A.shape == (cfg.lora_adapters, cfg.lora_rank, cfg.ffn)
    assert bank.down_B.shape == (cfg.lora_adapters, cfg.width, cfg.lora_rank)
    assert not bank.up_B.any() and not bank.down_B.any(), "LoRA B matrices must be zero-initialized"
    # Verify Kaiming uniform std ~ 1/sqrt(in)
    expected_up_std = 1.0 / math.sqrt(cfg.width)
    assert abs(bank.up_A.std().item() - expected_up_std) < 0.15 * expected_up_std + 0.05

    with torch.no_grad():
        bank.up_B.normal_(std=0.25)
        bank.down_B.normal_(std=0.25)

    B, T = 2, 12
    x = torch.randn(B, T, cfg.width, device=device)
    w = torch.tensor([[0.4, 0.6, 0.0, 0.0], [0.25, 0.0, 0.75, 0.0]], device=device)
    scale = cfg.lora_alpha / cfg.lora_rank
    with torch.no_grad():
        actual = bank.up(x, bank.prepare_weights(w, x))
        # Exact reference: sum_k w_k * B_k(A_k(x)) * scale
        exact = sum(
            w[:, None, k : k + 1] * ((x @ bank.up_A[k].T) @ bank.up_B[k].T) * scale
            for k in range(cfg.lora_adapters)
        )
        exact_diff = (actual - exact).abs().max().item()
        assert exact_diff < tolerance, f"LoRABank differs from exact sum_k w_k B_k(A_k(x)) by {exact_diff}"

        # Verify it is NOT the broken separate A/B blend
        blended_A = torch.einsum("bk,kri->bri", w, bank.up_A)
        blended_B = torch.einsum("bk,kor->bor", w, bank.up_B)
        wrong = torch.einsum("bti,bri,bor->bto", x, blended_A, blended_B) * scale
        blend_gap = (actual - wrong).abs().max().item()
        assert blend_gap > 1e-2, f"LoRABank appears to blend A and B separately (gap {blend_gap})"

    # Test Echo.route_lora: determinism, differentiability, general floor >= 0.20, top-2 sparsity, specialist selection
    P = sum(Config().plan_heads)
    intent_n, decision_n, format_n, length_n, tone_n = Config().plan_heads
    rows = []
    # Row 0: pure math/compute/steps -> should route to reason (+ general floor 0.20)
    r0 = torch.zeros(P, device=device)
    r0[PLAN_CLASSES["intent"].index("math")] = 1.0
    r0[intent_n + PLAN_CLASSES["decision"].index("compute")] = 1.0
    r0[intent_n + decision_n + PLAN_CLASSES["format"].index("steps")] = 1.0
    rows.append(r0)
    # Row 1: pure recall -> should route to memory
    r1 = torch.zeros(P, device=device)
    r1[PLAN_CLASSES["intent"].index("recall")] = 1.0
    r1[intent_n + PLAN_CLASSES["decision"].index("recall")] = 1.0
    rows.append(r1)
    # Row 2: chat + Turkish -> should route to turkish
    r2 = torch.zeros(P, device=device)
    r2[PLAN_CLASSES["intent"].index("chat")] = 0.2
    r2[intent_n + PLAN_CLASSES["decision"].index("language")] = 1.0
    rows.append(r2)
    # Row 3: inactive all-zero plan -> should route 100% general
    rows.append(torch.zeros(P, device=device))

    plan_probs = torch.stack(rows).requires_grad_(True)
    sense_lang = torch.tensor([[0.99, 0.01], [0.99, 0.01], [0.02, 0.98], [1.0, 0.0]], device=device, requires_grad=True)
    routed = Echo.route_lora(plan_probs, sense_lang)
    routed2 = route_lora(plan_probs, sense_lang)
    assert torch.equal(routed, routed2), "route_lora must be deterministic"
    assert routed.shape == (4, 4)
    assert torch.allclose(routed.sum(dim=-1), torch.ones(4, device=device), atol=1e-6)
    assert (routed[:, 0] >= 0.20 - 1e-6).all(), f"general floor violated: {routed[:, 0]}"
    assert ((routed > 0).sum(dim=-1) <= 2).all(), f"top-2 sparsity violated: {routed}"
    assert routed[0, 1] > 0.75 and routed[0, 2] == 0 and routed[0, 3] == 0, f"math row did not pick reason: {routed[0]}"
    assert routed[1, 2] > 0.75 and routed[1, 1] == 0 and routed[1, 3] == 0, f"recall row did not pick memory: {routed[1]}"
    assert routed[2, 3] > 0.60 and routed[2, 1] == 0 and routed[2, 2] == 0, f"turkish row did not pick turkish: {routed[2]}"
    assert torch.allclose(routed[3], torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)), f"zero plan must be 100% general: {routed[3]}"

    # Differentiability check
    (routed[:, 3].sum()).backward()
    assert plan_probs.grad is not None and sense_lang.grad is not None and sense_lang.grad.abs().sum() > 0

    print(f"lora: exact sum_k w_k B_k(A_k(x)) diff {exact_diff:.2e} (vs broken blend gap {blend_gap:.2f}), router invariants & grad ok")


def test_full_v8_parity_and_causality(device, tolerance):
    torch.manual_seed(41)
    g = torch.Generator().manual_seed(42)
    cfg = Config(**SMALL_V8)
    model = activate_v8_weights(Model(cfg)).to(device).eval()
    B, T = 2, 48
    ids = make_ids(B, T, g, cfg.vocab).to(device)

    # 1. Parity with fixed [B, K] lora weights (single-adapter / mixed-adapter)
    lw_batch = torch.tensor([[0.3, 0.7, 0.0, 0.0], [0.2, 0.0, 0.8, 0.0]], device=device)
    with torch.no_grad():
        par = model(ids, lora_weights=lw_batch)
        seq, _ = stepped(model, ids, lora_weights=lw_batch)
        diff_batch = (par - seq).abs().max().item()
        assert diff_batch < tolerance, f"full v8 parallel vs step diff (batch lora): {diff_batch}"

        # 2. Parity with per-token [B, T, K] routed lora weights (simulating turn-varying Plan routing)
        lw_tok = torch.zeros(B, T, cfg.lora_adapters, device=device)
        lw_tok[:, :16, 0] = 1.0
        lw_tok[:, 16:32, 0], lw_tok[:, 16:32, 1] = 0.25, 0.75
        lw_tok[:, 32:, 0], lw_tok[:, 32:, 3] = 0.20, 0.80
        par_tok = model(ids, lora_weights=lw_tok)
        seq_tok, _ = stepped(model, ids, lora_weights=lw_tok)
        diff_tok = (par_tok - seq_tok).abs().max().item()
        assert diff_tok < tolerance, f"full v8 parallel vs step diff (per-token lora): {diff_tok}"

        # 3. Parity with lora_weights=None (skip LoRA path)
        par_none = model(ids, lora_weights=None)
        seq_none, _ = stepped(model, ids, lora_weights=None)
        diff_none = (par_none - seq_none).abs().max().item()
        assert diff_none < tolerance, f"full v8 parallel vs step diff (no lora): {diff_none}"
        assert (par - par_none).abs().max().item() > 1e-3, "LoRA weights had no effect on logits"

        # 4. Exact causality check across all positions (including every chunk boundary!)
        worst = 0.0
        for t in (0, 3, 4, 7, 8, 15, 16, 23, 24, 31, 32, 39, 46):
            changed = ids.clone()
            changed[:, t + 1 :] = torch.randint(8, cfg.vocab, changed[:, t + 1 :].shape, generator=g).to(device)
            out_changed = model(changed, lora_weights=lw_batch)
            worst = max(worst, (out_changed[:, : t + 1] - par[:, : t + 1]).abs().max().item())
        assert worst <= 1e-5, f"causality violated: later token changed earlier logits by {worst}"

    print(f"full v8 (T={T}): step parity batch={diff_batch:.2e}, per-tok={diff_tok:.2e}, none={diff_none:.2e}; causality max leak={worst:.1e}")


def test_warm_start_v7_to_v8(device):
    torch.manual_seed(51)
    g = torch.Generator().manual_seed(52)
    cfg_v7 = Config(**SMALL_V7)
    m7 = Model(cfg_v7).to(device).eval()
    with torch.no_grad():
        for steer in m7.plan.steer.values():
            steer.weight.normal_(std=0.2)
    ids = make_ids(2, 36, g, cfg_v7.vocab).to(device)

    # 1. Exact step-0 parity when sink_tokens=0 and same window (even with Vault + LoRA active!)
    cfg_v8_nosink = Config(**{**SMALL_V8, "sink_tokens": 0, "window": cfg_v7.window})
    m8 = upgrade_v7_to_v8(m7.state_dict(), cfg_v8_nosink).to(device).eval()
    lw = torch.tensor([[0.25, 0.75, 0.0, 0.0], [0.20, 0.0, 0.0, 0.80]], device=device)
    with torch.no_grad():
        y7 = m7(ids)
        y8_none = m8(ids)
        y8_lora = m8(ids, lora_weights=lw)
        diff_none = (y7 - y8_none).abs().max().item()
        diff_lora = (y7 - y8_lora).abs().max().item()
        assert diff_none == 0.0, f"v7->v8 zero-init changed logits (no lora) by {diff_none}"
        assert diff_lora == 0.0, f"v7->v8 zero-init changed logits (with lora) by {diff_lora}"

    # 2. Window growth: identical within old window (T <= old_window)
    cfg_v8_grow = Config(**{**SMALL_V8, "sink_tokens": 0, "window": cfg_v7.window * 2})
    m8_grow = upgrade_v7_to_v8(m7.state_dict(), cfg_v8_grow).to(device).eval()
    with torch.no_grad():
        short = ids[:, : cfg_v7.window]
        assert torch.equal(m7(short), m8_grow(short, lora_weights=lw)), "window growth must not alter logits within old window"

    # 3. Wrapper prefix stripping (_orig_mod.) and 0.6 (plan-less) upgrade
    wrapped_sd = {"_orig_mod." + k: v for k, v in m7.state_dict().items()}
    m8_wrapped = upgrade_v7_to_v8(wrapped_sd, cfg_v8_nosink).to(device).eval()
    with torch.no_grad():
        assert torch.equal(m7(ids), m8_wrapped(ids))

    cfg_v6 = Config(**{**SMALL_V7, "plan_layer": -1, "sense_width": 0})
    m6 = Model(cfg_v6).to(device).eval()
    m8_from_v6 = upgrade_v7_to_v8(m6.state_dict(), cfg_v8_nosink).to(device).eval()
    with torch.no_grad():
        assert torch.equal(m6(ids), m8_from_v6(ids)), "v6->v8 zero-init changed logits"

    # 4. Reject missing base weight or unexpected key
    bad_missing = {k: v for k, v in m7.state_dict().items() if k != "norm.weight"}
    try:
        upgrade_v7_to_v8(bad_missing, cfg_v8_nosink)
    except ValueError:
        pass
    else:
        raise AssertionError("upgrade_v7_to_v8 must fail on missing base weight")

    bad_extra = {**m7.state_dict(), "bogus.weight": torch.zeros(4)}
    try:
        upgrade_v7_to_v8(bad_extra, cfg_v8_nosink)
    except ValueError:
        pass
    else:
        raise AssertionError("upgrade_v7_to_v8 must fail on unexpected key")

    print("warm-start: v7->v8 (diff=0.0 with/without LoRA), window growth, _orig_mod., v6->v8, error checks ok")


def test_gradient_flow(device):
    torch.manual_seed(61)
    g = torch.Generator().manual_seed(62)
    cfg = Config(**SMALL_V8)
    ids = make_ids(2, 48, g, cfg.vocab).to(device)
    lw = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.4, 0.2, 0.2, 0.2]], device=device)

    # Step 0 (fresh zero-init): vault.out and lora.*_B must immediately receive non-zero gradients
    m0 = Model(cfg).to(device).train()
    logits0 = m0(ids[:, :-1], lora_weights=lw)
    F.cross_entropy(logits0.flatten(0, 1), ids[:, 1:].flatten()).backward()
    for i in cfg.vault_layers:
        grad = m0.blocks[i].vault.out.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, f"blocks.{i}.vault.out dead at step 0"
    for i in range(cfg.layers):
        for attr in ("up_B", "down_B"):
            grad = getattr(m0.blocks[i].ffn.lora, attr).grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, f"blocks.{i}.ffn.lora.{attr} dead at step 0"

    # Active weights (step >= 1): EVERY vault.* and lora.* tensor must receive non-zero finite gradients
    m = activate_v8_weights(Model(cfg)).to(device).train()
    m.zero_grad()
    logits = m(ids[:, :-1], lora_weights=lw)
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
    loss.backward()

    vault_checked, lora_checked = 0, 0
    for name, param in m.named_parameters():
        if ".vault." in name or ".vault_norm." in name:
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"non-finite grad on {name}"
            assert param.grad.abs().sum() > 0, f"zero grad on {name}"
            vault_checked += 1
        elif ".lora." in name:
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"non-finite grad on {name}"
            assert param.grad.abs().sum() > 0, f"zero grad on {name}"
            lora_checked += 1

    # Explicitly confirm key vault sub-modules were checked
    for i in cfg.vault_layers:
        v = m.blocks[i].vault
        for attr in ("sal_proj", "q_proj", "kv_proj", "qnorm", "knorm", "out"):
            assert getattr(v, attr).weight.grad.abs().sum() > 0, f"blocks.{i}.vault.{attr} got zero grad"
        for attr in ("null_bias", "gist_bias"):
            assert getattr(v, attr).grad.abs().sum() > 0, f"blocks.{i}.vault.{attr} got zero grad"

    print(f"gradients: step-0 bootstrap ok; {vault_checked} vault tensors and {lora_checked} lora tensors all non-zero finite (loss {loss.item():.3f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = args.device
    tolerance = 1e-4

    test_config_v8_and_compat()
    test_attention_sinks(device, tolerance)
    test_vault_memory(device, tolerance)
    test_lora_bank_and_routing(device, tolerance)
    test_full_v8_parity_and_causality(device, tolerance)
    test_warm_start_v7_to_v8(device)
    test_gradient_flow(device)
    print("ALL FRANOK 0.8 ARCHITECTURE CHECKS PASSED")


if __name__ == "__main__":
    main()
