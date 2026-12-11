"""Local CLI for running Franok-1-255M-L3-A215M-MTP-Instruct (GGUF via llama-cli or native PyTorch).

Supports:
  - GGUF backend: invokes llama-cli with -ngl 0 -c 16384 -ctk q8_0 -ctv q8_0 and the
    exact <|bos|><|user|>...<|end|><|assistant|> chat template.
  - Native PyTorch backend: loads native_hf/ into Franok1ForCausalLM, runs 4-token
    speculative MTP decoding via Franok1Cache + draft_verify_step, applies final-layer
    scalar uncertainty thresholding for <|abstain|>, and reports generation statistics.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GGUF_FILENAME = "Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf"
DEFAULT_MODEL_DIR = Path("work/franok1/out")
DEFAULT_LLAMA_CLI = Path("/tmp/llama.cpp/build/bin/llama-cli")


def format_chat_prompt(history: list[tuple[str, str]]) -> str:
    """Format turn history using Franok-1's exact chat template."""
    parts = ["<|bos|>"]
    for role, content in history:
        parts.append(f"<|{role}|>{content}<|end|>")
    parts.append("<|assistant|>")
    return "".join(parts)


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_llama_cli(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Resolve llama-cli binary from explicit arg, env var, /tmp/llama.cpp, or PATH."""
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if not _is_executable_file(p):
            raise FileNotFoundError(f"Specified --llama-cli is not an executable file: {p}")
        return p.resolve()

    env_path = os.environ.get("FRANOK1_LLAMA_CLI")
    if env_path:
        p = Path(env_path).expanduser()
        if _is_executable_file(p):
            return p.resolve()

    if _is_executable_file(DEFAULT_LLAMA_CLI):
        return DEFAULT_LLAMA_CLI.resolve()

    which_path = shutil.which("llama-cli")
    if which_path:
        p = Path(which_path)
        if _is_executable_file(p):
            return p.resolve()

    return None


def find_gguf_path(model_dir: Path) -> Optional[Path]:
    if model_dir.is_file() and model_dir.suffix == ".gguf":
        return model_dir.resolve()
    candidate = model_dir / GGUF_FILENAME
    if candidate.is_file():
        return candidate.resolve()
    if model_dir.is_dir():
        ggufs = sorted(model_dir.glob("*.gguf"))
        if len(ggufs) == 1 and ggufs[0].is_file():
            return ggufs[0].resolve()
    return None


def find_native_dir(model_dir: Path) -> Optional[Path]:
    for candidate in (model_dir / "native_hf", model_dir):
        if (
            candidate.is_dir()
            and (candidate / "config.json").is_file()
            and (candidate / "model.safetensors").is_file()
            and (candidate / "tokenizer.json").is_file()
        ):
            return candidate.resolve()
    return None


def resolve_backend(
    model_dir: Path,
    backend: str,
    explicit_llama_cli: Optional[str],
) -> tuple[str, Optional[Path], Optional[Path], Optional[Path]]:
    """Return (resolved_backend, gguf_path, llama_cli_path, native_dir)."""
    llama_cli = find_llama_cli(explicit_llama_cli)
    gguf_path = find_gguf_path(model_dir)
    native_dir = find_native_dir(model_dir)

    if backend == "gguf":
        if gguf_path is None:
            raise FileNotFoundError(
                f"GGUF model not found under {model_dir} (expected {GGUF_FILENAME})"
            )
        if llama_cli is None:
            raise FileNotFoundError(
                "llama-cli not found. Set --llama-cli, FRANOK1_LLAMA_CLI, or install llama-cli on PATH."
            )
        return "gguf", gguf_path, llama_cli, native_dir

    if backend == "native":
        if native_dir is None:
            raise FileNotFoundError(
                f"Native PyTorch checkpoint not found under {model_dir} "
                "(expected native_hf/{config.json,model.safetensors,tokenizer.json})"
            )
        return "native", gguf_path, llama_cli, native_dir

    # auto: prefer GGUF via llama-cli when both are available, else native PyTorch.
    if gguf_path is not None and llama_cli is not None:
        return "gguf", gguf_path, llama_cli, native_dir
    if native_dir is not None:
        return "native", gguf_path, llama_cli, native_dir

    missing = []
    if gguf_path is None:
        missing.append(f"GGUF ({model_dir / GGUF_FILENAME})")
    if llama_cli is None:
        missing.append("llama-cli binary")
    if native_dir is None:
        missing.append(f"native_hf/ checkpoint ({model_dir / 'native_hf'})")
    raise FileNotFoundError(
        f"No runnable Franok-1 backend found in {model_dir}; missing: {', '.join(missing)}"
    )


class GgufBackend:
    """Runs the unrolled 16L granitehybrid Q4_K_M GGUF via llama-cli."""

    def __init__(self, gguf_path: Path, llama_cli: Path) -> None:
        self.gguf_path = gguf_path
        self.llama_cli = llama_cli
        self.env = os.environ.copy()
        bin_dir = str(self.llama_cli.parent)
        prev_ld = self.env.get("LD_LIBRARY_PATH", "")
        self.env["LD_LIBRARY_PATH"] = f"{bin_dir}{os.pathsep}{prev_ld}" if prev_ld else bin_dir

    def build_command(self, formatted_prompt: str, max_tokens: int) -> list[str]:
        return [
            str(self.llama_cli),
            "-ngl",
            "0",
            "-m",
            str(self.gguf_path),
            "-c",
            "16384",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "-n",
            str(max_tokens),
            "-p",
            formatted_prompt,
            "--temp",
            "0",
            "--no-display-prompt",
            "--simple-io",
            "--special",
            "--color",
            "off",
            "-st",
        ]

    @staticmethod
    def _clean_output(raw_stdout: str) -> str:
        text = raw_stdout
        # Strip llama-cli interactive banner and echoed prompt line when present.
        marker = "<|assistant|>"
        idx = text.rfind(marker)
        if idx >= 0:
            text = text[idx + len(marker) :]
        for stop in ("\n[ Prompt:", "\nExiting..."):
            cut = text.find(stop)
            if cut >= 0:
                text = text[:cut]
        text = text.strip()
        if text.endswith("<|end|>"):
            text = text[: -len("<|end|>")].rstrip()
        return text

    def generate(self, formatted_prompt: str, max_tokens: int) -> tuple[str, dict[str, Any]]:
        cmd = self.build_command(formatted_prompt, max_tokens)
        started = time.monotonic()
        proc = subprocess.run(
            cmd,
            env=self.env,
            input="",
            text=True,
            capture_output=True,
            check=False,
        )
        elapsed = time.monotonic() - started
        if proc.returncode != 0:
            err_tail = (proc.stderr or "").strip()[-2000:]
            raise RuntimeError(f"llama-cli failed with exit code {proc.returncode}:\n{err_tail}")
        reply = self._clean_output(proc.stdout)
        return reply, {
            "backend": "gguf",
            "elapsed_s": elapsed,
            "gguf": self.gguf_path.name,
        }


class NativeBackend:
    """Runs native_hf/ in PyTorch with 4-token MTP draft_verify_step + uncertainty head."""

    def __init__(self, native_dir: Path, uncertainty_threshold: float) -> None:
        import torch
        from safetensors.torch import load_file
        from training.franok1.model import Franok1Cache, Franok1Config, Franok1ForCausalLM
        from training.franok1.tokenizer import load_tokenizer

        self._torch = torch
        self._cache_cls = Franok1Cache
        self.native_dir = native_dir
        self.uncertainty_threshold = uncertainty_threshold

        cfg_dict = json.loads((native_dir / "config.json").read_text(encoding="utf-8"))
        self.config = Franok1Config.from_dict(cfg_dict)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Franok1ForCausalLM(self.config)
        state = load_file(str(native_dir / "model.safetensors"), device="cpu")
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.tokenizer = load_tokenizer(native_dir)

    def generate(self, formatted_prompt: str, max_tokens: int) -> tuple[str, dict[str, Any]]:
        torch = self._torch
        prompt_ids = self.tokenizer.encode(formatted_prompt, add_special_tokens=False).ids
        if not prompt_ids:
            raise ValueError("Encoded prompt is empty.")
        if len(prompt_ids) >= self.config.max_position_embeddings:
            raise ValueError(
                f"Prompt length ({len(prompt_ids)}) exceeds max_position_embeddings "
                f"({self.config.max_position_embeddings})."
            )

        eos_id = self.config.eos_token_id
        abstain_id = self.config.abstain_token_id
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        cache = self._cache_cls()

        started = time.monotonic()
        generated: list[int] = []
        accepted_mtp_drafts = 0
        mtp_draft_attempts = 0
        mtp_steps = 0

        with torch.inference_mode():
            out = self.model(
                input_ids,
                cache=cache,
                compute_mtp=False,
                uncertainty_threshold=self.uncertainty_threshold,
            )
            uncertainty_prob = float(torch.sigmoid(out.uncertainty_logits[0, -1]).item())
            cur_tok = out.logits[:, -1:, :].argmax(dim=-1)
            cur_h = out.hidden_states[:, -1:, :]

            first_id = int(cur_tok.item())
            if first_id != eos_id:
                generated.append(first_id)
                n_heads = len(self.model.mtp_heads)
                while len(generated) < max_tokens:
                    step = self.model.draft_verify_step(
                        cur_tok,
                        cur_h,
                        cache,
                        temperature=0.0,
                        uncertainty_threshold=self.uncertainty_threshold,
                    )
                    accepted_mtp_drafts += int(step["accepted_draft_count"])
                    mtp_draft_attempts += n_heads
                    mtp_steps += 1

                    stopped = False
                    for tok_id in step["emitted_tokens"]:
                        if tok_id == eos_id:
                            stopped = True
                            break
                        generated.append(tok_id)
                        if len(generated) >= max_tokens:
                            stopped = True
                            break
                    if stopped:
                        break
                    cur_tok = step["next_token_id"]
                    cur_h = step["next_hidden"]

        elapsed = time.monotonic() - started
        reply = self.tokenizer.decode(generated, skip_special_tokens=False)
        return reply, {
            "backend": "native",
            "device": str(self.device),
            "tokens": len(generated),
            "accepted_mtp_drafts": accepted_mtp_drafts,
            "mtp_draft_attempts": mtp_draft_attempts,
            "mtp_steps": mtp_steps,
            "uncertainty_probability": uncertainty_prob,
            "uncertainty_threshold": self.uncertainty_threshold,
            "abstained": abstain_id in generated,
            "elapsed_s": elapsed,
        }


def format_stats(stats: dict[str, Any]) -> str:
    if stats.get("backend") == "native":
        return (
            f"[native:{stats['device']} | tokens={stats['tokens']} "
            f"| accepted_mtp_drafts={stats['accepted_mtp_drafts']}/{stats['mtp_draft_attempts']} "
            f"| uncertainty_prob={stats['uncertainty_probability']:.4f} "
            f"(threshold={stats['uncertainty_threshold']:.2f}, abstained={stats['abstained']}) "
            f"| {stats['elapsed_s']:.2f}s]"
        )
    return f"[gguf:{stats.get('gguf', 'model')} | {stats['elapsed_s']:.2f}s]"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Franok-1-255M-L3-A215M-MTP-Instruct locally via llama-cli (GGUF) or native PyTorch."
    )
    p.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Export directory with GGUF and/or native_hf/ (default: {DEFAULT_MODEL_DIR})",
    )
    p.add_argument(
        "--backend",
        choices=("auto", "gguf", "native"),
        default="auto",
        help="Execution backend (default: auto -> GGUF via llama-cli if found, else native PyTorch)",
    )
    p.add_argument(
        "--llama-cli",
        default=None,
        help="Optional path to llama-cli binary (auto-detects FRANOK1_LLAMA_CLI, /tmp/llama.cpp/build/bin/llama-cli, PATH)",
    )
    p.add_argument(
        "--prompt",
        default=None,
        help="Single-shot user prompt. Omit to start an interactive REPL.",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Maximum tokens to generate per turn (default: 128)",
    )
    p.add_argument(
        "--uncertainty-threshold",
        type=float,
        default=0.5,
        help="Scalar uncertainty threshold for <|abstain|> logit shifting in native backend (default: 0.5)",
    )
    return p.parse_args(argv)


def run_repl(runner: Any, backend_name: str, max_tokens: int) -> int:
    print(f"Franok-1 REPL (backend={backend_name}). Commands: /reset, /quit")
    history: list[tuple[str, str]] = []
    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            return 0
        if user_text in ("/reset", "/clear"):
            history.clear()
            print("Conversation reset.")
            continue

        turn_history = [*history, ("user", user_text)]
        formatted = format_chat_prompt(turn_history)
        try:
            reply, stats = runner.generate(formatted, max_tokens=max_tokens)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            continue

        print(reply)
        print(format_stats(stats))
        history.append(("user", user_text))
        history.append(("assistant", reply))


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.max_tokens < 1:
        sys.exit("--max-tokens must be >= 1")
    if not (0.0 <= args.uncertainty_threshold <= 1.0):
        sys.exit("--uncertainty-threshold must be between 0.0 and 1.0")

    try:
        backend_name, gguf_path, llama_cli, native_dir = resolve_backend(
            args.model_dir,
            args.backend,
            args.llama_cli,
        )
        if backend_name == "gguf":
            assert gguf_path is not None and llama_cli is not None
            runner: Any = GgufBackend(gguf_path, llama_cli)
        else:
            assert native_dir is not None
            runner = NativeBackend(native_dir, uncertainty_threshold=args.uncertainty_threshold)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Failed to initialize Franok-1 CLI: {exc}")

    if args.prompt is not None:
        formatted = format_chat_prompt([("user", args.prompt)])
        try:
            reply, stats = runner.generate(formatted, max_tokens=args.max_tokens)
        except (OSError, ValueError, RuntimeError) as exc:
            sys.exit(f"Generation failed: {exc}")
        print(reply)
        print(format_stats(stats))
        return 0

    return run_repl(runner, backend_name, max_tokens=args.max_tokens)


if __name__ == "__main__":
    raise SystemExit(main())
