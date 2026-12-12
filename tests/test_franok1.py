"""Comprehensive tests for Franok-1-255M-L3-A215M-MTP-Instruct."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.franok1 import (
    SPECIAL_TOKENS,
    Franok1Cache,
    Franok1Config,
    Franok1ForCausalLM,
    Mamba2Mixer,
    build_tokenizer,
    load_tokenizer,
)
from training.franok1.export_gguf import (
    DEFAULT_LLAMA_CPP_DIR,
    convert_hf_to_gguf_qwen2,
    export_all,
    export_native_hf,
    export_unrolled_granite_hf,
    quantize_gguf,
    verify_gguf_parity,
)
from training.franok1.model import MQAAttention, _chunked_ssd_scan_pytorch


def _tiny_config(**overrides) -> Franok1Config:
    """Small config preserving the exact L3 looped hybrid topology (8 unique -> 16 virtual layers)."""
    base = dict(
        vocab_size=16384,
        d_model=128,
        tie_word_embeddings=True,
        rms_norm_eps=1e-5,
        mamba_expand=2,
        mamba_n_heads=4,
        mamba_d_head=64,
        mamba_d_state=32,
        mamba_d_conv=4,
        mamba_n_groups=1,
        mamba_chunk_size=16,
        n_head=2,
        n_kv_head=1,
        head_dim=64,
        rope_theta=500000.0,
        max_position_embeddings=16384,
        num_local_experts=4,
        num_experts_per_tok=1,
        d_exp=256,
        d_shared=128,
        n_loop=3,
        n_mtp_heads=3,
        d_mtp=128,
    )
    base.update(overrides)
    return Franok1Config(**base)


def _reference_ssd_scan_sequential(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token FP32 recurrence matching llama.cpp ggml_compute_forward_ssm_scan_f32."""
    bsz, seq_len, n_heads, head_dim = x.shape
    n_groups = B.shape[2]
    d_state = B.shape[3]
    heads_per_group = n_heads // n_groups

    x_f = x.float()
    dt_f = dt.float()
    A_f = A.float()
    B_h = B.float().repeat_interleave(heads_per_group, dim=2)
    C_h = C.float().repeat_interleave(heads_per_group, dim=2)

    state = (
        x_f.new_zeros((bsz, n_heads, head_dim, d_state))
        if initial_state is None
        else initial_state.float().clone()
    )
    ys = []
    for t in range(seq_len):
        dA = torch.exp(dt_f[:, t, :] * A_f.unsqueeze(0))  # [B, H]
        x_dt = x_f[:, t] * dt_f[:, t, :].unsqueeze(-1)  # [B, H, P]
        state = state * dA[:, :, None, None] + x_dt.unsqueeze(-1) * B_h[:, t].unsqueeze(-2)
        y_t = torch.einsum("bhpn,bhn->bhp", state, C_h[:, t])
        ys.append(y_t)
    return torch.stack(ys, dim=1), state


class TestFranok1Tokenizer(unittest.TestCase):
    def test_build_load_special_tokens_and_qwen2_pretokenizer(self) -> None:
        from transformers import AutoTokenizer

        with tempfile.TemporaryDirectory() as td:
            out_dir = build_tokenizer(td)
            tok = load_tokenizer(out_dir)

            self.assertEqual(tok.get_vocab_size(), 16384)
            for idx, expected in enumerate(SPECIAL_TOKENS):
                self.assertEqual(tok.token_to_id(expected), idx)
                self.assertEqual(tok.id_to_token(idx), expected)

            # Single-digit \p{N} Qwen2 pre-tokenizer behavior
            digit_ids = tok.encode("2026", add_special_tokens=False).ids
            self.assertEqual(len(digit_ids), 4, f"Expected 4 single-digit tokens for '2026', got {digit_ids}")

            # Special tokens encode cleanly as single IDs
            special_str = "<|bos|><|system|>sys<|end|><|user|>hi<|end|><|assistant|><think>ok</think><|abstain|><|end|>"
            ids = tok.encode(special_str, add_special_tokens=False).ids
            self.assertEqual(ids[0], 1)   # <|bos|>
            self.assertEqual(ids[1], 7)   # <|system|>
            self.assertIn(8, ids)         # <think>
            self.assertIn(9, ids)         # </think>
            self.assertIn(10, ids)        # <|abstain|>
            self.assertEqual(ids[-1], 2)  # <|end|>

            # Round-trip English + Turkish UTF-8 text
            sample = "Merhaba dünya! Şeker, ğ, ı, İ, ö, ü, ç — Franok-1 2026."
            rt = tok.decode(tok.encode(sample, add_special_tokens=False).ids, skip_special_tokens=False)
            self.assertEqual(rt, sample)

            # Verify HF AutoTokenizer compatibility + chat_template
            hf_tok = AutoTokenizer.from_pretrained(str(out_dir))
            self.assertEqual(hf_tok.vocab_size, 16384)
            self.assertEqual(hf_tok.bos_token_id, 1)
            self.assertEqual(hf_tok.eos_token_id, 2)
            self.assertEqual(hf_tok.pad_token_id, 0)
            rendered = hf_tok.apply_chat_template(
                [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hello"},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            self.assertEqual(
                rendered,
                "<|bos|><|system|>Be concise.<|end|><|user|>Hello<|end|><|assistant|>",
            )


class TestFranok1Model(unittest.TestCase):
    def test_exact_param_counts_full_255m_model(self) -> None:
        # Instantiate full Franok-1-255M-L3-A215M-MTP-Instruct on meta device for instant exact count
        cfg = Franok1Config()
        self.assertEqual(cfg.num_unique_layers, 8)
        self.assertEqual(cfg.num_virtual_layers, 16)
        self.assertEqual(cfg.unrolled_layer_types.count("mamba"), 12)
        self.assertEqual(cfg.unrolled_layer_types.count("attention"), 4)

        with torch.device("meta"):
            model = Franok1ForCausalLM(cfg)
        counts = model.param_counts()

        # Verify ~255M unique, ~480M unrolled, ~215M active
        self.assertEqual(counts["unique_params"], 256_264_861)
        self.assertEqual(counts["unrolled_backbone_params"], 463_597_560)
        self.assertEqual(counts["unrolled_params"], 480_198_841)
        self.assertEqual(counts["active_params_per_token"], 215_871_480)
        self.assertGreater(counts["unique_params"], 250_000_000)
        self.assertLess(counts["unique_params"], 260_000_000)
        self.assertGreater(counts["unrolled_params"], 470_000_000)
        self.assertLess(counts["unrolled_params"], 490_000_000)
        self.assertGreater(counts["active_params_per_token"], 210_000_000)
        self.assertLess(counts["active_params_per_token"], 220_000_000)

    def test_chunked_ssd_scan_matches_sequential_recurrence(self) -> None:
        torch.manual_seed(42)
        bsz, n_heads, head_dim, n_groups, d_state = 2, 6, 16, 2, 12
        for seq_len in (1, 7, 16, 17, 64, 65, 130):
            x = torch.randn(bsz, seq_len, n_heads, head_dim) * 0.2
            dt = F.softplus(torch.randn(bsz, seq_len, n_heads) - 1.5)
            A = -torch.exp(torch.linspace(0.0, 2.0, n_heads))
            B = torch.randn(bsz, seq_len, n_groups, d_state) * 0.2
            C = torch.randn(bsz, seq_len, n_groups, d_state) * 0.2
            init_s = torch.randn(bsz, n_heads, head_dim, d_state) * 0.1

            y_ref, s_ref = _reference_ssd_scan_sequential(x, dt, A, B, C, initial_state=init_s)
            y_ssd, s_ssd = _chunked_ssd_scan_pytorch(
                x, dt, A, B, C, chunk_size=16, initial_state=init_s
            )
            max_y = (y_ref - y_ssd).abs().max().item()
            max_s = (s_ref - s_ssd).abs().max().item()
            self.assertLess(max_y, 1e-4, f"SSD y mismatch at T={seq_len}: {max_y}")
            self.assertLess(max_s, 1e-4, f"SSD state mismatch at T={seq_len}: {max_s}")

    def test_shared_scan_gradients_match_recurrence(self) -> None:
        torch.manual_seed(76)
        for length in (1, 63, 128, 131):
            inputs = [
                torch.randn(2, length, 5, 8) * .1,
                torch.rand(2, length, 5),
                -torch.rand(5),
                torch.randn(2, length, 1, 8) * .1,
                torch.randn(2, length, 1, 8) * .1,
                torch.randn(2, 5, 8, 8) * .1,
            ]
            for tensor in inputs:
                tensor.requires_grad_()
            ref = _reference_ssd_scan_sequential(*inputs)
            actual = _chunked_ssd_scan_pytorch(*inputs[:-1], initial_state=inputs[-1])
            weights = tuple(torch.randn_like(t) for t in ref)
            gradients = torch.autograd.grad(actual, inputs, weights)
            expected = torch.autograd.grad(ref, inputs, weights)
            for a, b in zip((*actual, *gradients), (*ref, *expected)):
                torch.testing.assert_close(a, b, atol=3e-5, rtol=1e-4)

    def test_broadcast_attention_matches_repeated_kv(self) -> None:
        torch.manual_seed(77)
        sdpa = F.scaled_dot_product_attention

        def repeated(q, k, v, **kwargs):
            assert k.stride(1) == v.stride(1) == 0
            return sdpa(q, k[:, :1].repeat(1, q.shape[1], 1, 1),
                        v[:, :1].repeat(1, q.shape[1], 1, 1), **kwargs)

        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            attention = MQAAttention(_tiny_config()).to(device)
            x = torch.randn(2, 37, 128, device=device, requires_grad=True)
            cotangent = torch.randn_like(x)

            def run():
                cache = Franok1Cache()
                with torch.autocast(device, dtype=torch.float16, enabled=device == 'cuda'):
                    y = torch.cat([attention(part, cache=cache, cache_slot=(0, 0))
                                   for part in x.split([32, 4, 1], dim=1)], dim=1)
                self.assertEqual(cache.get_kv((0, 0))[0].shape, (2, 1, 37, 64))
                return (y, *torch.autograd.grad(y, (x, *attention.parameters()), cotangent))

            actual = run()
            with patch.object(F, 'scaled_dot_product_attention', repeated):
                expected = run()
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, **(dict(rtol=.01, atol=.01) if device == 'cuda' else {}))

    def test_mamba2_mixer_prefill_vs_step_cache_parity(self) -> None:
        torch.manual_seed(7)
        cfg = _tiny_config(mamba_chunk_size=8)
        mixer = Mamba2Mixer(cfg).eval()
        x = torch.randn(1, 19, cfg.d_model)

        with torch.no_grad():
            y_full = mixer(x)
            cache = Franok1Cache()
            ys = []
            for t in range(x.shape[1]):
                ys.append(mixer(x[:, t : t + 1, :], cache=cache, cache_slot=(0, 0)))
            y_step = torch.cat(ys, dim=1)

        diff = (y_full - y_step).abs().max().item()
        self.assertLess(diff, 1e-4, f"Mamba2 prefill vs cached step mismatch: {diff}")

    def test_forward_backward_qat_mtp_uncertainty_and_speculative(self) -> None:
        torch.manual_seed(123)
        cfg = _tiny_config(vocab_size=512)
        model = Franok1ForCausalLM(cfg)

        bsz, seq_len = 2, 12
        input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
        labels = input_ids.clone()
        uncertainty_targets = torch.randint(0, 2, (bsz, seq_len)).float()

        # 1. Forward + backward (FP32)
        out = model(input_ids, labels=labels, uncertainty_targets=uncertainty_targets, return_router_logits=True)
        self.assertEqual(tuple(out.logits.shape), (bsz, seq_len, cfg.vocab_size))
        self.assertEqual(tuple(out.uncertainty_logits.shape), (bsz, seq_len))
        self.assertIsNotNone(out.loss)
        self.assertIsNotNone(out.main_loss)
        self.assertIsNotNone(out.mtp_loss)
        self.assertIsNotNone(out.moe_aux_loss)
        self.assertIsNotNone(out.uncertainty_loss)
        self.assertEqual(len(out.router_logits), 16)
        self.assertTrue(torch.isfinite(out.loss).item())

        out.loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            self.assertTrue(torch.isfinite(param.grad).all().item(), f"Non-finite gradient for {name}")

        # 1b. BF16 forward + backward safety (FP32 state accumulation inside SSD scan)
        model_bf16 = Franok1ForCausalLM(cfg).to(dtype=torch.bfloat16)
        out_bf16 = model_bf16(input_ids, labels=labels, uncertainty_targets=uncertainty_targets)
        self.assertEqual(out_bf16.logits.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out_bf16.logits.float()).all().item())
        self.assertTrue(torch.isfinite(out_bf16.loss).item())
        out_bf16.loss.backward()
        self.assertTrue(torch.isfinite(model_bf16.entry_layers[0].mamba.in_proj.weight.grad).all().item())

        # 2. 4-bit QAT toggle (STE group-32 INT4)
        model.zero_grad()
        model.eval()
        with torch.no_grad():
            logits_fp = model(input_ids, compute_mtp=False).logits
        model.set_qat(True)
        self.assertTrue(model.qat_enabled)
        out_qat = model(input_ids, labels=labels, uncertainty_targets=uncertainty_targets)
        self.assertGreater((out_qat.logits.detach() - logits_fp).abs().max().item(), 1e-5)
        out_qat.loss.backward()
        self.assertTrue(torch.isfinite(model.entry_layers[0].mamba.in_proj.weight.grad).all().item())
        self.assertTrue(torch.isfinite(model.entry_layers[0].ffn.input_linear.grad).all().item())
        model.set_qat(False)
        with torch.no_grad():
            logits_restored = model(input_ids, compute_mtp=False).logits
        self.assertLess((logits_restored - logits_fp).abs().max().item(), 1e-6)

        # 3. Uncertainty head inference logit bias shift onto abstain_token_id=10
        with torch.no_grad():
            model.uncertainty_head.bias.fill_(5.0)  # sigmoid(5) ~ 0.993 > 0.5
            raw_out = model(input_ids[:1, :4], compute_mtp=False)
            biased_out = model(
                input_ids[:1, :4],
                uncertainty_threshold=0.5,
                uncertainty_bias_scale=12.0,
                compute_mtp=False,
            )
            abstain_delta = (
                biased_out.logits[..., cfg.abstain_token_id] - raw_out.logits[..., cfg.abstain_token_id]
            )
            self.assertTrue((abstain_delta > 10.0).all().item())
            other_delta = (biased_out.logits[..., 0] - raw_out.logits[..., 0]).abs().max().item()
            self.assertEqual(other_delta, 0.0)

        # 4. Looped 16-slot cache parity: full prefill vs incremental decode
        with torch.no_grad():
            seq1 = input_ids[:1, :10]
            full_logits = model(seq1, compute_mtp=False).logits
            cache = Franok1Cache()
            inc_logits = []
            for t in range(seq1.shape[1]):
                inc_logits.append(model(seq1[:, t : t + 1], cache=cache, compute_mtp=False).logits)
            inc_logits_cat = torch.cat(inc_logits, dim=1)
            self.assertEqual(len(cache.mamba_states), 12)
            self.assertEqual(len(cache.kv_caches), 4)
            self.assertEqual(cache.seq_len, 10)
            self.assertLess((full_logits - inc_logits_cat).abs().max().item(), 1e-4)

        # 5. 4-token speculative draft_verify_step matches exact greedy autoregressive decode!
        with torch.no_grad():
            prompt = input_ids[:1, :5]
            # Standard greedy decode (9 tokens total)
            ref_cache = Franok1Cache()
            ref_out = model(prompt, cache=ref_cache, compute_mtp=False)
            ref_tok = ref_out.logits[:, -1:, :].argmax(dim=-1)
            ref_seq = [int(ref_tok.item())]
            for _ in range(8):
                ref_out = model(ref_tok, cache=ref_cache, compute_mtp=False)
                ref_tok = ref_out.logits[:, -1:, :].argmax(dim=-1)
                ref_seq.append(int(ref_tok.item()))

            # Speculative MTP draft_verify_step decode
            spec_cache = Franok1Cache()
            spec_out = model(prompt, cache=spec_cache, compute_mtp=False)
            cur_tok = spec_out.logits[:, -1:, :].argmax(dim=-1)
            cur_h = spec_out.hidden_states[:, -1:, :]
            spec_seq = [int(cur_tok.item())]
            while len(spec_seq) < len(ref_seq):
                step = model.draft_verify_step(cur_tok, cur_h, spec_cache, temperature=0.0)
                spec_seq.extend(step["emitted_tokens"])
                cur_tok = step["next_token_id"]
                cur_h = step["next_hidden"]

            self.assertEqual(spec_seq[: len(ref_seq)], ref_seq)

    def test_unrolled_hf_granite_moe_hybrid_numerical_parity(self) -> None:
        from transformers import GraniteMoeHybridForCausalLM

        torch.manual_seed(99)
        cfg = _tiny_config(vocab_size=16384)
        model = Franok1ForCausalLM(cfg).eval()

        with tempfile.TemporaryDirectory() as td:
            hf_dir = export_unrolled_granite_hf(model, Path(td) / "unrolled", dtype=torch.float32)
            hf_model = GraniteMoeHybridForCausalLM.from_pretrained(str(hf_dir)).eval()

            toks = torch.tensor([[1, 3, 50, 120, 300, 1024, 2, 4]], dtype=torch.long)
            with torch.no_grad():
                pt_logits = model(toks, compute_mtp=False).logits.float()
                hf_logits = hf_model(toks).logits.float()

            max_diff = (pt_logits - hf_logits).abs().max().item()
            cos_sim = F.cosine_similarity(pt_logits.flatten(), hf_logits.flatten(), dim=0).item()
            self.assertLess(max_diff, 1e-4, f"HF GraniteMoeHybrid max logit diff: {max_diff}")
            self.assertGreater(cos_sim, 0.999999, f"HF GraniteMoeHybrid cosine sim: {cos_sim}")


class TestWebGPUExport(unittest.TestCase):
    def test_candidate_rejects_aliases_of_release_paths(self):
        from training.franok1 import export_webgpu as exporter
        import os
        with tempfile.TemporaryDirectory() as tmp, patch.object(exporter, 'export_webgpu') as export:
            alias = Path(tmp) / 'linked'
            alias.symlink_to(exporter.WEB, target_is_directory=True)
            for output, web in [(os.path.relpath(exporter.OUTPUT), tmp), (tmp, str(alias))]:
                with patch.object(sys, 'argv', ['export', '--native', tmp, '--output', output, '--web', web]), \
                        patch('sys.stderr'), self.assertRaises(SystemExit) as exc:
                    exporter.main()
                self.assertEqual(exc.exception.code, 2)
            export.assert_not_called()


class TestFranok1GGUFExportAndParity(unittest.TestCase):
    def test_end_to_end_export_gguf_quantize_and_llama_cpp_parity(self) -> None:
        if not (DEFAULT_LLAMA_CPP_DIR / "convert_hf_to_gguf.py").is_file():
            self.skipTest("/tmp/llama.cpp not available")

        torch.manual_seed(2026)
        # Use d_model=256 (multiple of 256 for clean Q4_K_M super-blocks) with full 16,384 vocab & 16 virtual layers
        cfg = _tiny_config(
            vocab_size=16384,
            d_model=256,
            mamba_expand=2,
            mamba_n_heads=8,
            mamba_d_head=64,
            mamba_d_state=64,
            mamba_d_conv=4,
            mamba_n_groups=1,
            n_head=4,
            n_kv_head=1,
            head_dim=64,
            d_exp=256,
            d_shared=256,
            d_mtp=256,
        )
        model = Franok1ForCausalLM(cfg).eval()

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "export"
            paths = export_all(
                model,
                out_dir=out_dir,
                llama_cpp_dir=DEFAULT_LLAMA_CPP_DIR,
                quant_type="Q4_K_M",
                outtype="f16",
            )

            # Verify native L3 HF directory
            self.assertTrue((paths["native_hf"] / "model.safetensors").is_file())
            self.assertTrue((paths["native_hf"] / "config.json").is_file())
            self.assertTrue((paths["native_hf"] / "tokenizer.json").is_file())
            self.assertTrue((paths["native_hf"] / "tokenizer_config.json").is_file())

            # Verify unrolled 16L GraniteMoeHybrid HF directory
            self.assertTrue((paths["unrolled_hf"] / "model.safetensors").is_file())
            with (paths["unrolled_hf"] / "config.json").open("r", encoding="utf-8") as f:
                hf_cfg = json.load(f)
            self.assertEqual(hf_cfg["architectures"], ["GraniteMoeHybridForCausalLM"])
            self.assertEqual(hf_cfg["num_hidden_layers"], 16)
            self.assertEqual(hf_cfg["position_embedding_type"], "rope")

            # Verify GGUF metadata via llama.cpp's gguf reader
            f16_gguf = paths["gguf_base"]
            q4_gguf = paths["gguf_quantized"]
            self.assertTrue(f16_gguf.is_file())
            self.assertTrue(q4_gguf.is_file())
            self.assertLess(q4_gguf.stat().st_size, f16_gguf.stat().st_size)

            sys.path.insert(0, str(DEFAULT_LLAMA_CPP_DIR / "gguf-py"))
            import gguf

            reader = gguf.GGUFReader(str(f16_gguf))
            kv = {k: field.contents() for k, field in reader.fields.items()}
            self.assertEqual(kv["general.architecture"], "granitehybrid")
            self.assertEqual(kv["tokenizer.ggml.pre"], "qwen2")
            self.assertEqual(kv["granitehybrid.block_count"], 16)
            self.assertEqual(kv["granitehybrid.expert_count"], 4)
            self.assertEqual(kv["granitehybrid.expert_used_count"], 1)
            self.assertEqual(kv["granitehybrid.expert_shared_feed_forward_length"], 256)
            self.assertTrue(bool(kv["granitehybrid.rope.scaling.finetuned"]))

            # Verify numerical parity between PyTorch F16 model and llama.cpp F16 GGUF via greedy generation!
            # Cast model weights to f16 then fp32 to match the f16 weights stored in f16_gguf
            model_f16 = Franok1ForCausalLM(cfg).eval()
            model_f16.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
            f16_report = verify_gguf_parity(
                model_f16,
                f16_gguf,
                llama_cpp_dir=DEFAULT_LLAMA_CPP_DIR,
                tokenizer_path=paths["unrolled_hf"],
                prompt="Hello, Franok 2026!",
                n_predict=6,
                run_bench=False,
            )
            self.assertTrue(f16_report["pytorch_logits_finite"])
            self.assertTrue(f16_report["llama_cli_ran"])
            self.assertGreater(len(f16_report["pytorch_generated_text_clean"].strip()), 0)
            self.assertTrue(
                f16_report["llama_cli_greedy_match"],
                f"PyTorch vs llama.cpp F16 greedy output mismatch!\n"
                f"PyTorch: {f16_report['pytorch_generated_text_clean']!r}\n"
                f"llama-cli: {f16_report['llama_cli_output']!r}",
            )

            # Verify quantized Q4_K_M GGUF runs cleanly in llama-cli + llama-bench
            q4_report = verify_gguf_parity(
                model,
                q4_gguf,
                llama_cpp_dir=DEFAULT_LLAMA_CPP_DIR,
                tokenizer_path=paths["unrolled_hf"],
                prompt="Merhaba Franok!",
                n_predict=6,
                run_bench=True,
            )
            self.assertTrue(q4_report["llama_cli_ran"])
            self.assertIsNotNone(q4_report["llama_bench"])
            self.assertGreater(q4_report["llama_bench"]["pp_tok_s"], 0.0)
            self.assertGreater(q4_report["llama_bench"]["tg_tok_s"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
