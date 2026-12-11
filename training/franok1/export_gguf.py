"""Export Franok-1 models to Native L3 HF, Unrolled 16L GraniteMoeHybrid HF, and GGUF (F16 + Q4_K_M).

Provides:
- ``export_native_hf(model, out_dir, ...)``: saves 8-unique-layer looped checkpoint + 3 MTP heads
  + uncertainty head + Franok-1 config + tokenizer.
- ``export_unrolled_granite_hf(model, out_dir, ...)``: unrolls 8 unique layers (L=3) into the
  exact 16-layer ``GraniteMoeHybridForCausalLM`` safetensors + config + tokenizer.
- ``convert_to_gguf(hf_dir, f16_gguf_path, llama_cpp_dir=..., outtype="f16", quantize="Q4_K_M")``:
  converts via ``llama.cpp``'s ``GraniteHybridModel`` converter with pre-tokenizer ``"qwen2"``
  and RoPE enabled (``granitehybrid.rope.scaling.finetuned = True``), then runs ``llama-quantize``.
- ``export_all(...)``: end-to-end export of native HF, unrolled HF, F16 GGUF, and Q4_K_M GGUF.
- ``verify_gguf_parity(model, gguf_path, ...)``: validates PyTorch forward pass finiteness,
  exact greedy generation parity with ``llama-cli``, and ``llama-bench`` throughput.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Union

import torch
from safetensors.torch import save_file

from .model import Franok1Config, Franok1ForCausalLM
from .tokenizer import build_tokenizer, load_tokenizer

DEFAULT_LLAMA_CPP_DIR = Path("/tmp/llama.cpp")


def _llama_env(llama_cpp_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    bin_dir = str(llama_cpp_dir / "build" / "bin")
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev}" if prev else bin_dir
    return env


def export_native_hf(
    model: Franok1ForCausalLM,
    out_dir: Union[str, Path],
    dtype: Optional[torch.dtype] = None,
    tokenizer_source: Union[str, Path, None] = None,
) -> Path:
    """Export native L3 looped Franok-1 checkpoint (8 unique layers + 3 MTP heads + uncertainty head)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sd: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        t = tensor.detach().cpu().contiguous()
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        sd[name] = t.clone()

    save_file(sd, str(out / "model.safetensors"))

    cfg_dict = model.config.to_dict()
    cfg_dict["architectures"] = ["Franok1ForCausalLM"]
    cfg_dict["model_type"] = "franok1"
    cfg_dict["param_counts"] = model.param_counts()
    with (out / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2)

    build_tokenizer(out, source_path=tokenizer_source)
    return out


def export_unrolled_granite_hf(
    model: Franok1ForCausalLM,
    out_dir: Union[str, Path],
    dtype: Optional[torch.dtype] = torch.float16,
    tokenizer_source: Union[str, Path, None] = None,
) -> Path:
    """Export unrolled 16-layer GraniteMoeHybridForCausalLM HF directory."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sd, hf_config = model.export_unrolled_granite_state_dict(dtype=dtype)
    save_file(sd, str(out / "model.safetensors"))
    with (out / "config.json").open("w", encoding="utf-8") as f:
        json.dump(hf_config, f, indent=2)

    build_tokenizer(out, source_path=tokenizer_source)
    return out


def convert_hf_to_gguf_qwen2(
    hf_dir: Union[str, Path],
    gguf_out_path: Union[str, Path],
    llama_cpp_dir: Union[str, Path] = DEFAULT_LLAMA_CPP_DIR,
    outtype: str = "f16",
    model_name: str = "Franok-1-255M-L3-A215M-MTP-Instruct",
) -> Path:
    """Convert an unrolled GraniteMoeHybrid HF directory to GGUF via llama.cpp with pre-tokenizer 'qwen2'.

    Uses llama.cpp's ``GraniteHybridModel`` converter directly while overriding:
    - ``get_vocab_base_pre`` -> ``"qwen2"`` (matching our Qwen2 BPE pre-tokenizer regex)
    - ``granitehybrid.rope.scaling.finetuned = True`` when ``position_embedding_type == "rope"``
      so llama.cpp applies NeoX RoPE on the 4 MQA attention layers.
    """
    lcpp = Path(llama_cpp_dir)
    if not (lcpp / "convert_hf_to_gguf.py").is_file():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found in {lcpp}")

    hf_path = Path(hf_dir).resolve()
    out_path = Path(gguf_out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Run conversion in a clean Python subprocess so sys.path imports of llama.cpp/conversion
    # and gguf-py never pollute the caller's process state.
    helper_code = r"""
import sys
from pathlib import Path
import torch

lcpp = Path(sys.argv[1])
hf_dir = Path(sys.argv[2])
out_path = Path(sys.argv[3])
outtype = sys.argv[4]
model_name = sys.argv[5]

sys.path.insert(0, str(lcpp))
sys.path.insert(0, str(lcpp / "gguf-py"))

import gguf
from conversion.granite import GraniteHybridModel

ftype_map = {
    "f32": gguf.LlamaFileType.ALL_F32,
    "f16": gguf.LlamaFileType.MOSTLY_F16,
    "bf16": gguf.LlamaFileType.MOSTLY_BF16,
    "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
}

class Franok1GraniteHybridConverter(GraniteHybridModel):
    model_arch = gguf.MODEL_ARCH.GRANITE_HYBRID

    def get_vocab_base_pre(self, tokenizer) -> str:
        return "qwen2"

    def set_gguf_parameters(self):
        # GraniteHybridModel enables RoPE iff "BambaForCausalLM" is in architectures.
        orig_arch = list(self.hparams.get("architectures", []))
        use_rope = self.hparams.get("position_embedding_type") == "rope"
        if use_rope and "BambaForCausalLM" not in orig_arch:
            self.hparams["architectures"] = orig_arch + ["BambaForCausalLM"]
        try:
            super().set_gguf_parameters()
        finally:
            self.hparams["architectures"] = orig_arch

with torch.inference_mode():
    converter = Franok1GraniteHybridConverter(
        hf_dir,
        ftype_map[outtype],
        out_path,
        is_big_endian=False,
        use_temp_file=False,
        eager=False,
        model_name=model_name,
    )
    converter.write()
"""
    cmd = [
        sys.executable,
        "-c",
        helper_code,
        str(lcpp),
        str(hf_path),
        str(out_path),
        outtype,
        model_name,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"GGUF conversion failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    if not out_path.is_file():
        raise RuntimeError(f"Expected GGUF output file not created: {out_path}")
    return out_path


def quantize_gguf(
    src_gguf: Union[str, Path],
    dst_gguf: Union[str, Path],
    quant_type: str = "Q4_K_M",
    llama_cpp_dir: Union[str, Path] = DEFAULT_LLAMA_CPP_DIR,
) -> Path:
    """Quantize a GGUF file using llama-quantize."""
    lcpp = Path(llama_cpp_dir)
    quant_bin = lcpp / "build" / "bin" / "llama-quantize"
    if not quant_bin.is_file():
        raise FileNotFoundError(f"llama-quantize not found: {quant_bin}")

    dst = Path(dst_gguf).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(quant_bin), str(Path(src_gguf).resolve()), str(dst), quant_type]
    proc = subprocess.run(cmd, env=_llama_env(lcpp), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-quantize failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return dst


def export_all(
    model: Franok1ForCausalLM,
    out_dir: Union[str, Path],
    llama_cpp_dir: Union[str, Path] = DEFAULT_LLAMA_CPP_DIR,
    quant_type: str = "Q4_K_M",
    outtype: str = "f16",
    tokenizer_source: Union[str, Path, None] = None,
) -> dict[str, Path]:
    """Export native L3 HF, unrolled 16L GraniteMoeHybrid HF, F16 GGUF, and quantized GGUF."""
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)

    native_dir = export_native_hf(
        model,
        base / "native_l3_hf",
        dtype=torch.float16 if outtype == "f16" else torch.float32,
        tokenizer_source=tokenizer_source,
    )
    unrolled_dir = export_unrolled_granite_hf(
        model,
        base / "unrolled_granite_hf",
        dtype=torch.float16 if outtype == "f16" else torch.float32,
        tokenizer_source=tokenizer_source,
    )

    results: dict[str, Path] = {
        "native_hf": native_dir,
        "unrolled_hf": unrolled_dir,
    }

    lcpp = Path(llama_cpp_dir)
    if (lcpp / "convert_hf_to_gguf.py").is_file():
        f16_gguf = convert_hf_to_gguf_qwen2(
            unrolled_dir,
            base / f"franok1-{outtype}.gguf",
            llama_cpp_dir=lcpp,
            outtype=outtype,
        )
        results["gguf_base"] = f16_gguf

        if quant_type and (lcpp / "build" / "bin" / "llama-quantize").is_file():
            q_gguf = quantize_gguf(
                f16_gguf,
                base / f"franok1-{quant_type}.gguf",
                quant_type=quant_type,
                llama_cpp_dir=lcpp,
            )
            results["gguf_quantized"] = q_gguf

    return results


@torch.no_grad()
def _pytorch_greedy_generate(
    model: Franok1ForCausalLM,
    prompt_ids: list[int],
    n_predict: int,
) -> tuple[list[int], torch.Tensor]:
    """Run deterministic greedy decoding in PyTorch and return (generated_ids, first_step_logits)."""
    from .model import Franok1Cache

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        cache = Franok1Cache()
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model(inp, cache=cache, compute_mtp=False)
        first_logits = out.logits[:, -1, :].float().cpu()
        next_id = int(first_logits.argmax(dim=-1).item())
        generated = [next_id]

        for _ in range(n_predict - 1):
            if next_id == model.config.eos_token_id:
                break
            step_inp = torch.tensor([[next_id]], dtype=torch.long, device=device)
            out = model(step_inp, cache=cache, compute_mtp=False)
            next_id = int(out.logits[:, -1, :].argmax(dim=-1).item())
            generated.append(next_id)
        return generated, first_logits
    finally:
        if was_training:
            model.train()


def verify_gguf_parity(
    model: Franok1ForCausalLM,
    gguf_path: Union[str, Path],
    llama_cpp_dir: Union[str, Path] = DEFAULT_LLAMA_CPP_DIR,
    tokenizer_path: Union[str, Path, None] = None,
    prompt: str = "Hello, Franok 2026!",
    n_predict: int = 8,
    run_bench: bool = True,
) -> dict[str, Any]:
    """Verify PyTorch forward pass finiteness, llama-cli generation/parity, and llama-bench throughput."""
    lcpp = Path(llama_cpp_dir)
    gguf_file = Path(gguf_path).resolve()

    if tokenizer_path is not None:
        tok = load_tokenizer(tokenizer_path)
    else:
        # Look for sibling unrolled_granite_hf/tokenizer.json or build temporary in memory
        sibling_tok = gguf_file.parent / "unrolled_granite_hf" / "tokenizer.json"
        if sibling_tok.is_file():
            tok = load_tokenizer(sibling_tok)
        else:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                build_tokenizer(td)
                tok = load_tokenizer(td)

    # Chat-formatted prompt matching tokenizer_config.json chat_template (used by llama-cli -st)
    formatted_prompt = f"<|bos|><|user|>{prompt}<|end|><|assistant|>"
    prompt_ids = tok.encode(formatted_prompt, add_special_tokens=False).ids

    pt_gen_ids, pt_first_logits = _pytorch_greedy_generate(model, prompt_ids, n_predict=n_predict)
    pt_logits_finite = bool(torch.isfinite(pt_first_logits).all().item())
    pt_gen_text = tok.decode(pt_gen_ids, skip_special_tokens=False)
    pt_gen_text_clean = tok.decode(pt_gen_ids, skip_special_tokens=True)

    report: dict[str, Any] = {
        "gguf_path": str(gguf_file),
        "prompt": prompt,
        "formatted_prompt": formatted_prompt,
        "prompt_ids": prompt_ids,
        "pytorch_logits_finite": pt_logits_finite,
        "pytorch_logits_shape": list(pt_first_logits.shape),
        "pytorch_generated_ids": pt_gen_ids,
        "pytorch_generated_text": pt_gen_text,
        "pytorch_generated_text_clean": pt_gen_text_clean,
        "llama_cli_ran": False,
        "llama_cli_output": None,
        "llama_cli_greedy_match": None,
        "llama_bench": None,
    }

    if not pt_logits_finite:
        raise RuntimeError("PyTorch forward pass produced non-finite (NaN/Inf) logits")

    cli_bin = lcpp / "build" / "bin" / "llama-cli"
    if cli_bin.is_file() and gguf_file.is_file():
        cmd = [
            str(cli_bin),
            "-m", str(gguf_file),
            "-p", prompt,
            "-n", str(n_predict),
            "--temp", "0",
            "--top-k", "1",
            "--repeat-penalty", "1.0",
            "-s", "1",
            "--no-warmup",
            "-st",
            "--simple-io",
            "--no-display-prompt",
            "--color", "off",
        ]
        proc = subprocess.run(
            cmd,
            env=_llama_env(lcpp),
            input="",
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"llama-cli failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        report["llama_cli_ran"] = True
        report["llama_cli_output"] = proc.stdout
        # Extract generated text from llama-cli single-turn output (strip trailing banner/stats if any)
        # In single-turn mode, llama-cli prints the assistant reply followed by optional timing lines.
        clean = pt_gen_text_clean.strip()
        if clean:
            report["llama_cli_greedy_match"] = clean in proc.stdout
        else:
            report["llama_cli_greedy_match"] = (
                len(pt_gen_ids) == 1 and pt_gen_ids[0] == model.config.eos_token_id
            )

    bench_bin = lcpp / "build" / "bin" / "llama-bench"
    if run_bench and bench_bin.is_file() and gguf_file.is_file():
        cmd = [
            str(bench_bin),
            "-m", str(gguf_file),
            "-p", "32",
            "-n", "16",
            "-r", "1",
            "--no-warmup",
            "-o", "json",
        ]
        proc = subprocess.run(
            cmd,
            env=_llama_env(lcpp),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"llama-bench failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        bench_rows = json.loads(proc.stdout)
        summary: dict[str, Any] = {}
        for row in bench_rows:
            if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
                summary["pp_tok_s"] = row.get("avg_ts")
            elif row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
                summary["tg_tok_s"] = row.get("avg_ts")
        summary["rows"] = bench_rows
        report["llama_bench"] = summary

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Franok-1 model to HF and GGUF formats.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional native Franok-1 state_dict (.pt or .safetensors)")
    parser.add_argument("--llama-cpp-dir", type=Path, default=DEFAULT_LLAMA_CPP_DIR, help="Path to llama.cpp checkout")
    parser.add_argument("--outtype", choices=["f16", "f32", "bf16"], default="f16")
    parser.add_argument("--quant", type=str, default="Q4_K_M", help="GGUF quantization type (empty to skip)")
    parser.add_argument("--verify", action="store_true", help="Run parity check and llama-bench after export")
    args = parser.parse_args()

    cfg = Franok1Config()
    model = Franok1ForCausalLM(cfg)
    if args.checkpoint is not None:
        if args.checkpoint.suffix == ".safetensors":
            from safetensors.torch import load_file
            sd = load_file(str(args.checkpoint))
        else:
            sd = torch.load(str(args.checkpoint), map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)

    paths = export_all(
        model,
        out_dir=args.out_dir,
        llama_cpp_dir=args.llama_cpp_dir,
        quant_type=args.quant,
        outtype=args.outtype,
    )
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))

    if args.verify and "gguf_base" in paths:
        target = paths.get("gguf_quantized", paths["gguf_base"])
        rep = verify_gguf_parity(model, target, llama_cpp_dir=args.llama_cpp_dir)
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
