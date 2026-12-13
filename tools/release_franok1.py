"""Validate, render model card, and publish Franok-1-255M-L3-A215M-MTP-Instruct.

Reads an export directory (--out-dir, default work/franok1/out) containing:
  - Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf
  - native_hf/ (config.json, model.safetensors, tokenizer.json, tokenizer_config.json)
  - granite_hf/ (optional unrolled 16L GraniteMoeHybrid HF directory)
  - metrics.json (real training telemetry)
  - verify_report.json (optional real verification report)
  - For a merged instruction release, the matching WebGPU shards, adapter,
    evaluation, source manifest and reviewed card described in metrics.json.

Default mode is dry-run: validates artifacts, computes SHA-256 digests, renders a
zero-fabrication README.md model card, prints the upload plan, and writes
release_receipt.json into --out-dir without making network calls.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Optional

MODEL_NAME = "Franok-1-255M-L3-A215M-MTP-Instruct"
GGUF_FILENAME = "Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf"
DEFAULT_OUT_DIR = Path("work/franok1/out")
DEFAULT_REPO = "yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct"
MODELSCOPE_ENDPOINT = "https://www.modelscope.ai"
MODELSCOPE_LOGIN = "uv run --no-project --with modelscope modelscope login"

NATIVE_HF_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)
GRANITE_HF_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)
STAGE_ORDER = ("pretrain", "anneal", "longctx", "sft", "dpo")
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

NOT_MEASURED = "not measured"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json_dict(path: Path, label: str) -> dict[str, Any]:
    _require(path.is_file(), f"Missing {label}: {path}")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    _require(isinstance(parsed, dict), f"Expected JSON object in {label}: {path}")
    return parsed


def _fmt_mib(size_bytes: int) -> str:
    return f"{size_bytes / (1024 * 1024):.2f} MiB"


def _fmt_int(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return NOT_MEASURED
    return f"{value:,}"


def _fmt_float(value: Any, decimals: int = 4, suffix: str = "") -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return NOT_MEASURED
    return f"{value:.{decimals}f}{suffix}"


def _fmt_seconds(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return NOT_MEASURED
    return f"{value:.1f} s"


def instruction_files(root: Path, release: dict[str, Any]) -> list[tuple[str, Path]]:
    """Keep a merged release reproducible without publishing private recovery files."""
    version = release.get("version")
    _require(isinstance(version, str) and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version),
             "Invalid instruction release version")
    prefix = f"adapters/{version}"
    adapter = _read_json_dict(root / prefix / "adapter.json", "adapter.json")
    _require(adapter.get("base_sha256") == release.get("base_sha256")
             and SHA256_RE.fullmatch(str(adapter.get("base_sha256"))), "Wrong adapter base")
    for key in ("config", "tokenizer"):
        _require(adapter.get(key + "_sha256") == sha256_file(root / "native_hf" / (key + ".json")),
                 f"Adapter {key} mismatch")
    names = [f"{prefix}/{file}" for file in (
        "adapter.json", "adapter.safetensors", "sources.json", "events.jsonl"
    )]
    names += ["webgpu/manifest.json", "webgpu/ref_check.json"]
    gpu = _read_json_dict(root / "webgpu/manifest.json", "WebGPU manifest")
    shards = gpu.get("shards", {})
    expected = {"global", *(f"layer-{i}" for i in range(8))}
    _require(isinstance(shards, dict) and set(shards) == expected and not gpu.get("polish"),
             "Expected nine merged WebGPU shards without a separate Polish layer")
    total = 0
    for key in sorted(expected):
        meta = shards[key]
        name = f"webgpu/{key}.bin"
        path = root / name
        _require(meta.get("file") == path.name and path.stat().st_size == meta.get("bytes")
                 and sha256_file(path) == meta.get("sha256"), f"Invalid shard {key}")
        total += path.stat().st_size
        names.append(name)
    _require(total == gpu.get("totalBytes"), "WebGPU total size mismatch")
    for name in names:
        path = root / name
        _require(path.is_file() and path.stat().st_size and path.resolve().is_relative_to(root),
                 f"Missing or invalid release asset {name}")
    return [(name, root / name) for name in names]


def validate_export(out_dir: Path) -> dict[str, Any]:
    """Validate all required and optional artifacts in out_dir and compute digests."""
    out_dir = out_dir.resolve()
    _require(out_dir.is_dir(), f"Export directory not found: {out_dir}")

    gguf_path = out_dir / GGUF_FILENAME
    _require(gguf_path.is_file(), f"Missing GGUF file: {gguf_path}")
    gguf_size = gguf_path.stat().st_size
    _require(gguf_size > 0, f"GGUF file is empty: {gguf_path}")
    gguf_sha256 = sha256_file(gguf_path)

    native_dir = out_dir / "native_hf"
    _require(native_dir.is_dir(), f"Missing native_hf directory: {native_dir}")
    plan: list[tuple[str, Path]] = [(GGUF_FILENAME, gguf_path)]
    for name in NATIVE_HF_FILES:
        path = native_dir / name
        _require(path.is_file(), f"Missing native_hf/{name}: {path}")
        _require(path.stat().st_size > 0, f"Empty file native_hf/{name}: {path}")
        if name.endswith(".json"):
            _read_json_dict(path, f"native_hf/{name}")
        plan.append((f"native_hf/{name}", path))

    granite_dir = out_dir / "granite_hf"
    has_granite_hf = granite_dir.is_dir()
    if has_granite_hf:
        for name in GRANITE_HF_FILES:
            path = granite_dir / name
            _require(path.is_file(), f"granite_hf/ exists but is missing {name}: {path}")
            _require(path.stat().st_size > 0, f"Empty file granite_hf/{name}: {path}")
            if name.endswith(".json"):
                _read_json_dict(path, f"granite_hf/{name}")
            plan.append((f"granite_hf/{name}", path))

    metrics_path = out_dir / "metrics.json"
    metrics = _read_json_dict(metrics_path, "metrics.json")
    plan.append(("metrics.json", metrics_path))

    # Cross-check GGUF metadata inside metrics.json when present.
    metrics_gguf = metrics.get("gguf")
    if isinstance(metrics_gguf, dict):
        expected_size = metrics_gguf.get("size_bytes")
        if expected_size is not None:
            _require(
                isinstance(expected_size, int) and not isinstance(expected_size, bool) and expected_size == gguf_size,
                f"metrics.json gguf.size_bytes ({expected_size}) != actual file size ({gguf_size})",
            )
        expected_sha = metrics_gguf.get("sha256")
        if expected_sha is not None:
            _require(
                isinstance(expected_sha, str) and SHA256_RE.fullmatch(expected_sha) is not None,
                f"metrics.json gguf.sha256 is not a valid SHA-256 hex digest: {expected_sha!r}",
            )
            _require(
                expected_sha == gguf_sha256,
                f"metrics.json gguf.sha256 ({expected_sha}) != actual file SHA-256 ({gguf_sha256})",
            )

    verify_path = out_dir / "verify_report.json"
    verify_report: Optional[dict[str, Any]] = None
    if verify_path.is_file():
        verify_report = _read_json_dict(verify_path, "verify_report.json")
        plan.append(("verify_report.json", verify_path))

    instruction = metrics.get("instruction_release")
    if instruction is not None:
        _require(isinstance(instruction, dict) and verify_report is not None,
                 "Instruction releases require a verification report")
        plan.extend(instruction_files(out_dir, instruction))

    file_records: list[dict[str, Any]] = []
    for repo_path, local_path in plan:
        digest = gguf_sha256 if repo_path == GGUF_FILENAME else sha256_file(local_path)
        size = gguf_size if repo_path == GGUF_FILENAME else local_path.stat().st_size
        file_records.append(
            {
                "repo_path": repo_path,
                "local_path": local_path,
                "size_bytes": size,
                "sha256": digest,
            }
        )

    if instruction is not None:
        digests = {f["repo_path"]: f["sha256"] for f in file_records if f["repo_path"] != "metrics.json"}
        digests["README.md"] = sha256_file(out_dir / "README.md")
        _require(digests == instruction.get("sha256"), "Instruction release digest mismatch")
        _require(verify_report.get("model_sha256") == digests["native_hf/model.safetensors"],
                 "Verification report belongs to a different model")

    return {
        "out_dir": out_dir,
        "gguf_path": gguf_path,
        "gguf_size_bytes": gguf_size,
        "gguf_sha256": gguf_sha256,
        "has_granite_hf": has_granite_hf,
        "metrics": metrics,
        "verify_report": verify_report,
        "plan": plan,
        "files": file_records,
    }


def _extract_bench_speed(
    bench_entry: Any,
    *,
    n_prompt: Optional[int] = None,
    n_gen: Optional[int] = None,
) -> str:
    if not isinstance(bench_entry, dict):
        return NOT_MEASURED
    if "error" in bench_entry:
        return f"failed ({bench_entry['error']})"
    rc = bench_entry.get("returncode")
    if rc is not None and rc != 0:
        return f"failed (returncode {rc})"
    rows = bench_entry.get("rows")
    if not isinstance(rows, list):
        return NOT_MEASURED
    for row in rows:
        if not isinstance(row, dict):
            continue
        if n_prompt is not None and row.get("n_prompt") != n_prompt:
            continue
        if n_gen is not None and row.get("n_gen") != n_gen:
            continue
        avg_ts = row.get("avg_ts")
        if isinstance(avg_ts, (int, float)) and not isinstance(avg_ts, bool):
            stddev_ts = row.get("stddev_ts")
            if isinstance(stddev_ts, (int, float)) and not isinstance(stddev_ts, bool) and stddev_ts > 0:
                return f"{avg_ts:.2f} +/- {stddev_ts:.2f} tok/s"
            return f"{avg_ts:.2f} tok/s"
    return NOT_MEASURED


def _extract_peak_rss(entry: Any) -> str:
    if not isinstance(entry, dict):
        return NOT_MEASURED
    if "error" in entry:
        return NOT_MEASURED
    rc = entry.get("returncode")
    if rc is not None and rc != 0:
        return NOT_MEASURED
    kib = entry.get("peak_rss_kib")
    if isinstance(kib, (int, float)) and not isinstance(kib, bool) and kib > 0:
        return f"{kib / 1024:.1f} MiB ({int(kib):,} KiB)"
    return NOT_MEASURED


def _format_stage_losses(final_losses: Any) -> str:
    if not isinstance(final_losses, dict) or not final_losses:
        return NOT_MEASURED
    parts = []
    for k, v in final_losses.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            parts.append(f"`{k}`={v:.4f}")
        elif v is None:
            parts.append(f"`{k}`={NOT_MEASURED}")
    return ", ".join(parts) if parts else NOT_MEASURED


def render_model_card(bundle: dict[str, Any], repo: str) -> str:
    """Render a zero-fabrication HF + ModelScope compatible README.md model card."""
    metrics: dict[str, Any] = bundle["metrics"]
    if "instruction_release" in metrics:
        # The legacy template describes the original English training run.
        card = (bundle["out_dir"] / "README.md").read_text(encoding="utf-8")
        _require(sha256_bytes(card.encode()) == metrics["instruction_release"]["sha256"]["README.md"],
                 "Reviewed card changed after validation")
        return card
    verify: Optional[dict[str, Any]] = bundle["verify_report"]
    gguf_size: int = bundle["gguf_size_bytes"]
    gguf_sha: str = bundle["gguf_sha256"]

    lines: list[str] = [
        "---",
        "license: mit",
        "language:",
        "- en",
        "pipeline_tag: text-generation",
        "tasks:",
        "- text-generation",
        "frameworks:",
        "- pytorch",
        "tags:",
        "- mamba2",
        "- moe",
        "- hybrid",
        "- mtp",
        "- gguf",
        "- llama.cpp",
        "- franok",
        "---",
        "",
        f"# {MODEL_NAME}",
        "",
        (
            f"**{MODEL_NAME}** is a looped hybrid Mamba-2 + Multi-Query Attention (MQA) "
            "Mixture-of-Experts instruction model with Multi-Token Prediction (MTP) lookahead "
            "heads and a learned scalar uncertainty head. Its abstention bias is disabled by default because it rejects too many answerable questions."
        ),
        "",
        "## Architecture",
        "",
        (
            "- **Parameters**: 256.3M unique parameters (8 unique layers unrolled into 16 virtual "
            "layers via `L=3` core weight-tying)."
        ),
        (
            "- **Virtual layer schedule (16 layers)**: 2 entry layers (`[Mamba-2, Mamba-2]`), "
            "4 weight-tied core layers (`[Mamba-2, Mamba-2, Mamba-2, MQA]`) iterated 3 times, "
            "and 2 exit layers (`[Mamba-2, MQA]`) — **12 Mamba-2 + 4 MQA** virtual layers in total."
        ),
        "- **Attention**: MQA with RoPE base `500,000` and `16,384`-token context length.",
        "- **Feed-forward / MoE**: 1 shared SwiGLU expert + 4 top-1 routed MoE experts per block.",
        "- **Multi-Token Prediction (MTP)**: 3 chained MTP lookahead heads for 4-token parallel speculative draft/verify.",
        "- **Abstention head**: Final-layer scalar uncertainty head biasing `<|abstain|>` logits above threshold.",
        "- **Tokenizer & embeddings**: 16,384-token Franok BPE vocabulary (`d_model=960`) with tied input/output embeddings.",
        "",
        "### Architectural & Runtime Note",
        "",
        (
            f"Stock `llama.cpp` executes the unrolled 16-layer `granitehybrid` Q4_K_M GGUF backbone "
            f"(`~313 MiB` nominal; this artifact is `{_fmt_mib(gguf_size)}`, `{gguf_size:,}` bytes). "
            "4-token MTP parallel speculative draft/verify and final-layer scalar uncertainty head "
            "logit biasing are not part of the `granitehybrid` GGUF graph and run in the native "
            "PyTorch checkpoint (`native_hf/`)."
        ),
        "",
        "## Measured Parameter Counts",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]

    param_counts = metrics.get("param_counts") if isinstance(metrics.get("param_counts"), dict) else {}
    for label, key in (
        ("Unique parameters", "unique_params"),
        ("Unrolled 16-layer parameters", "unrolled_params"),
        ("Active parameters per token", "active_params_per_token"),
    ):
        lines.append(f"| {label} | {_fmt_int(param_counts.get(key))} |")

    # Training telemetry section (exclusively from metrics.json)
    hardware = metrics.get("hardware") if isinstance(metrics.get("hardware"), str) and metrics.get("hardware") else NOT_MEASURED
    lines.extend(
        [
            "",
            "## Training Telemetry",
            "",
            "All values below are read directly from `metrics.json`.",
            "",
            f"- **Hardware**: {hardware}",
            f"- **Total wall time**: {_fmt_seconds(metrics.get('wall_seconds'))}",
            f"- **Export time**: {_fmt_seconds(metrics.get('export_seconds'))}",
            f"- **Verification time**: {_fmt_seconds(metrics.get('verify_seconds'))}",
            "",
            "| Stage | Steps | Tokens | Duration | Final losses |",
            "| --- | --- | --- | --- | --- |",
        ]
    )

    stages = metrics.get("stages") if isinstance(metrics.get("stages"), dict) else {}
    seen_stages: list[str] = list(STAGE_ORDER)
    for extra in stages:
        if extra not in seen_stages:
            seen_stages.append(extra)
    for stage_name in seen_stages:
        st = stages.get(stage_name)
        if isinstance(st, dict):
            lines.append(
                f"| `{stage_name}` | {_fmt_int(st.get('steps'))} | {_fmt_int(st.get('tokens'))} "
                f"| {_fmt_seconds(st.get('seconds'))} | {_format_stage_losses(st.get('final_losses'))} |"
            )
        else:
            lines.append(
                f"| `{stage_name}` | {NOT_MEASURED} | {NOT_MEASURED} | {NOT_MEASURED} | {NOT_MEASURED} |"
            )

    # Verification & Benchmarks section (exclusively from verify_report.json)
    lines.extend(
        [
            "",
            "## Verification & Benchmarks",
            "",
            "All values below are read directly from `verify_report.json` (`not measured` when absent or not run).",
            "",
        ]
    )

    if isinstance(verify, dict) and isinstance(verify.get("gguf_status"), str):
        lines.append(f"- **GGUF verification status**: {verify['gguf_status']}")
        lines.append("")

    benchmarks = verify.get("benchmarks") if isinstance(verify, dict) and isinstance(verify.get("benchmarks"), dict) else {}
    short_bench = benchmarks.get("short")
    ctx16k_bench = benchmarks.get("context_16k")

    pp128 = _extract_bench_speed(short_bench, n_prompt=128, n_gen=0)
    tg64 = _extract_bench_speed(short_bench, n_prompt=0, n_gen=64)
    short_rss = _extract_peak_rss(short_bench)
    pp16k = _extract_bench_speed(ctx16k_bench, n_prompt=16384, n_gen=0)
    ctx16k_rss = _extract_peak_rss(ctx16k_bench)

    # Needle-in-a-Haystack summary
    needle_str = NOT_MEASURED
    if isinstance(verify, dict) and isinstance(verify.get("needle"), list) and verify["needle"]:
        entries = [x for x in verify["needle"] if isinstance(x, dict)]
        evaluated = [x for x in entries if isinstance(x.get("passed"), bool)]
        if evaluated:
            passed = sum(1 for x in evaluated if x["passed"])
            details = ", ".join(
                f"depth={x.get('depth')}: {'pass' if x['passed'] else 'fail'} ({x.get('prompt_tokens', '?')} tok)"
                for x in evaluated
            )
            needle_str = f"{passed}/{len(evaluated)} passed ({details})"

    # Reasoning probe summary
    reasoning_acc_str = NOT_MEASURED
    reasoning_think_str = NOT_MEASURED
    if isinstance(verify, dict) and isinstance(verify.get("reasoning"), list) and verify["reasoning"]:
        entries = [x for x in verify["reasoning"] if isinstance(x, dict)]
        eval_corr = [x for x in entries if isinstance(x.get("correct"), bool)]
        if eval_corr:
            reasoning_acc_str = f"{sum(1 for x in eval_corr if x['correct'])}/{len(eval_corr)}"
        eval_think = [x for x in entries if isinstance(x.get("think_activated"), bool)]
        if eval_think:
            reasoning_think_str = f"{sum(1 for x in eval_think if x['think_activated'])}/{len(eval_think)}"

    # Abstention summary
    abstain_summary = (
        verify.get("abstention_summary")
        if isinstance(verify, dict) and isinstance(verify.get("abstention_summary"), dict)
        else {}
    )
    abstain_auc = _fmt_float(abstain_summary.get("auc"), 4)
    abstain_acc = _fmt_float(abstain_summary.get("accuracy_at_0_5"), 4)
    abstain_emit = _fmt_float(abstain_summary.get("emission_accuracy"), 4)

    # Native draft_verify check
    native_dv = (
        verify.get("native", {}).get("draft_verify")
        if isinstance(verify, dict) and isinstance(verify.get("native"), dict)
        else None
    )
    if isinstance(native_dv, dict):
        acc_cnt = _fmt_int(native_dv.get("accepted_draft_count"))
        emitted = native_dv.get("emitted_tokens")
        emitted_cnt = str(len(emitted)) if isinstance(emitted, list) else NOT_MEASURED
        unc_p = _fmt_float(native_dv.get("uncertainty_probability"), 4)
        native_dv_str = f"accepted_drafts={acc_cnt}, emitted={emitted_cnt}, uncertainty_prob={unc_p}"
    else:
        native_dv_str = NOT_MEASURED

    lines.extend(
        [
            "| Check | Result |",
            "| --- | --- |",
            f"| `llama-bench` prompt processing (pp128, CPU) | {pp128} |",
            f"| `llama-bench` token generation (tg64, CPU) | {tg64} |",
            f"| `llama-bench` short peak RSS | {short_rss} |",
            f"| `llama-bench` 16K context prefill (pp16384, q8_0 KV) | {pp16k} |",
            f"| `llama-bench` 16K context peak RSS | {ctx16k_rss} |",
            f"| Needle probes (input lengths below) | {needle_str} |",
            f"| Reasoning probes accuracy | {reasoning_acc_str} |",
            f"| Reasoning `<think>` activation | {reasoning_think_str} |",
            f"| Abstention uncertainty AUC | {abstain_auc} |",
            f"| Abstention accuracy @ threshold 0.5 | {abstain_acc} |",
            f"| Abstention `<|abstain|>` emission accuracy | {abstain_emit} |",
            f"| Native PyTorch MTP `draft_verify_step` smoke | {native_dv_str} |",
            "",
            "## Files & Checksums",
            "",
            "| File | Size | SHA-256 |",
            "| --- | --- | --- |",
        ]
    )

    for rec in bundle["files"]:
        lines.append(
            f"| `{rec['repo_path']}` | {_fmt_mib(rec['size_bytes'])} ({rec['size_bytes']:,} B) | `{rec['sha256']}` |"
        )

    lines.extend(
        [
            "",
            "## Usage",
            "",
            "### 1. Run with `llama.cpp` (`llama-cli`)",
            "",
            "```bash",
            f"llama-cli -ngl 0 -m {GGUF_FILENAME} \\",
            "  -c 16384 -ctk q8_0 -ctv q8_0 \\",
            '  -p "<|bos|><|user|>What is 17 + 25?<|end|><|assistant|>" \\',
            "  -n 128 --temp 0 --special",
            "```",
            "",
            "### 2. Run with Franok Local CLI (`franok/franok1_cli.py`)",
            "",
            "```bash",
            "# Auto backend (uses llama-cli GGUF if available, otherwise native PyTorch)",
            'python3 franok/franok1_cli.py --model-dir work/franok1/out --prompt "What is 17 + 25?"',
            "",
            "# Native PyTorch backend (4-token MTP draft/verify + scalar uncertainty abstention head)",
            "python3 franok/franok1_cli.py --model-dir work/franok1/out --backend native \\",
            '  --prompt "What is 17 + 25?"',
            "",
            "# Interactive REPL",
            "python3 franok/franok1_cli.py --model-dir work/franok1/out",
            "```",
            "",
            "## Repository",
            "",
            f"- Hugging Face: `https://huggingface.co/{repo}`",
            f"- ModelScope: `{MODELSCOPE_ENDPOINT}/models/{repo}`",
            f"- GGUF SHA-256: `{gguf_sha}`",
            "",
            "## License",
            "",
            "MIT for the model and code. The separately distributed dictionary files retain their [data licenses](https://github.com/yunusemrejr/Franok/blob/main/docs/lexicons.md).",
            "",
        ]
    )
    # Retain the reviewed, release-specific runtime and adapter evidence when
    # regenerating this checkpoint's card. Never attach it to other weights.
    card = "\n".join(lines)
    reviewed = Path(__file__).resolve().parents[1] / "docs/franok-1.md"
    if reviewed.exists():
        saved = reviewed.read_text(encoding="utf-8")
        if gguf_sha in saved:
            for title, following in (("Bilingual language checkpoint", "Architecture"), ("Franok Polish (optional layer for the browser WebGPU runtime)", "Repository")):
                start, end = f"## {title}\n", f"## {following}\n"
                if start in saved and end in saved.split(start, 1)[1]:
                    card = card.replace(end, start + saved.split(start, 1)[1].split(end, 1)[0] + end, 1)
    return card


def stage_upload_dir(plan: list[tuple[str, Path]], card_text: str, dest: Path) -> None:
    """Stage exact upload files + README.md into a clean temporary directory."""
    for repo_path, local_path in plan:
        target = dest / repo_path
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(local_path, target)
        except OSError:
            shutil.copy2(local_path, target)
    (dest / "README.md").write_text(card_text, encoding="utf-8")


def publish_hf(repo: str, plan: list[tuple[str, Path]], card_text: str) -> tuple[str, str]:
    """Create/update Hugging Face model repo and upload staged artifacts."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --target hf --publish. Install huggingface-hub first."
        ) from exc

    api = HfApi()
    try:
        api.whoami()
    except Exception as exc:
        raise RuntimeError(
            f"Hugging Face login missing or invalid ({type(exc).__name__}). Run: hf auth login"
        ) from exc

    api.create_repo(repo_id=repo, repo_type="model", exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="franok1-hf-") as tmp:
        stage_dir = Path(tmp)
        stage_upload_dir(plan, card_text, stage_dir)
        commit_info = api.upload_folder(
            repo_id=repo,
            repo_type="model",
            folder_path=stage_dir,
            commit_message=f"Publish {MODEL_NAME}",
        )

    commit_sha = getattr(commit_info, "oid", None)
    if not isinstance(commit_sha, str) or not commit_sha:
        raise RuntimeError(f"Unexpected Hugging Face commit response without oid: {commit_info!r}")
    pinned_gguf_url = f"https://huggingface.co/{repo}/resolve/{commit_sha}/{GGUF_FILENAME}"
    print(f"Hugging Face commit SHA: {commit_sha}", flush=True)
    print(f"Hugging Face pinned GGUF URL: {pinned_gguf_url}", flush=True)
    return commit_sha, pinned_gguf_url


def publish_modelscope(repo: str, plan: list[tuple[str, Path]], card_text: str) -> str:
    """Mirror tools/release_v2_modelscope.py pattern to publish to ModelScope."""
    try:
        from modelscope_hub.api import HubApi
    except ImportError as exc:
        raise RuntimeError(
            "The modelscope package is missing. Run this target as:\n"
            "  uv run --no-project --with modelscope python3 tools/release_franok1.py [options] --target modelscope --publish"
        ) from exc

    api = HubApi(endpoint=MODELSCOPE_ENDPOINT)
    if hasattr(api, "whoami"):
        try:
            api.whoami()
        except Exception as exc:
            raise RuntimeError(
                f"ModelScope login missing or invalid ({type(exc).__name__}). Run: {MODELSCOPE_LOGIN}"
            ) from exc

    if not api.repo_exists(repo, "model"):
        api.create_repo(
            repo,
            "model",
            visibility="public",
            license="mit",
            description=(
                f"{MODEL_NAME}: looped hybrid Mamba-2 + MQA MoE language model "
                "(256.3M unique params, 16 virtual layers, 3 MTP heads, scalar uncertainty head)."
            ),
        )
    with tempfile.TemporaryDirectory(prefix="franok1-ms-") as tmp:
        stage_upload_dir(plan, card_text, Path(tmp))
        result = api.upload_folder(
            repo,
            "model",
            tmp,
            commit_message=f"Publish {MODEL_NAME}",
        )
    print(result, flush=True)
    print(f"{MODELSCOPE_ENDPOINT}/models/{repo}", flush=True)
    return str(result)


def write_receipt(
    out_dir: Path,
    repo: str,
    targets: tuple[str, ...],
    publish: bool,
    bundle: dict[str, Any],
    card_bytes: bytes,
    hf_revision: Optional[str],
    pinned_gguf_url: Optional[str],
    modelscope_result: Optional[str],
) -> Path:
    receipt_files = [
        {
            "repo_path": "README.md",
            "size_bytes": len(card_bytes),
            "sha256": sha256_bytes(card_bytes),
        }
    ]
    for rec in bundle["files"]:
        receipt_files.append(
            {
                "repo_path": rec["repo_path"],
                "size_bytes": rec["size_bytes"],
                "sha256": rec["sha256"],
            }
        )

    receipt_path = out_dir / "release_receipt.json"
    existing: dict[str, Any] = {}
    if receipt_path.is_file():
        try:
            loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, ValueError):
            existing = {}

    merged_hf_rev = hf_revision if hf_revision is not None else existing.get("hf_revision")
    merged_hf_gguf = (
        pinned_gguf_url
        if pinned_gguf_url is not None
        else (existing.get("urls") or {}).get("huggingface_gguf")
    )
    merged_ms = (
        modelscope_result
        if modelscope_result is not None
        else existing.get("modelscope_result")
    )
    merged_targets = list(
        dict.fromkeys([*(existing.get("targets") or []), *targets])
    ) if (publish and existing.get("mode") == "publish") else list(targets)

    receipt = {
        "model": MODEL_NAME,
        "repo": repo,
        "mode": "publish" if publish else "dry-run",
        "targets": merged_targets,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "urls": {
            "huggingface": f"https://huggingface.co/{repo}",
            "huggingface_gguf": merged_hf_gguf,
            "modelscope": f"{MODELSCOPE_ENDPOINT}/models/{repo}",
        },
        "hf_revision": merged_hf_rev,
        "modelscope_result": merged_ms,
        "gguf": {
            "filename": GGUF_FILENAME,
            "size_bytes": bundle["gguf_size_bytes"],
            "sha256": bundle["gguf_sha256"],
        },
        "files": receipt_files,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validate, render model card, and publish Franok-1-255M-L3-A215M-MTP-Instruct."
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Export directory containing GGUF, native_hf/, metrics.json (default: {DEFAULT_OUT_DIR})",
    )
    p.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"Target repository ID owner/name (default: {DEFAULT_REPO})",
    )
    p.add_argument(
        "--target",
        choices=("hf", "modelscope", "all"),
        default="all",
        help="Target hub(s) (default: all)",
    )
    p.add_argument(
        "--publish",
        action="store_true",
        help="Upload to selected hub(s). Without this flag, runs dry-run validation and card rendering.",
    )
    p.add_argument(
        "--write-card",
        type=Path,
        default=None,
        help="Optional local path to also write the rendered README.md model card.",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if not REPO_RE.fullmatch(args.repo):
        sys.exit(f"Invalid --repo format (expected owner/name): {args.repo!r}")

    targets = ("hf", "modelscope") if args.target == "all" else (args.target,)

    try:
        bundle = validate_export(args.out_dir)
    except (OSError, ValueError) as exc:
        sys.exit(f"Validation failed: {exc}")

    card_text = render_model_card(bundle, args.repo)
    card_bytes = card_text.encode("utf-8")

    # Save rendered README.md inside --out-dir and optional --write-card path.
    out_card_path = bundle["out_dir"] / "README.md"
    out_card_path.write_text(card_text, encoding="utf-8")
    if args.write_card is not None:
        args.write_card.parent.mkdir(parents=True, exist_ok=True)
        args.write_card.write_text(card_text, encoding="utf-8")

    total_bytes = len(card_bytes) + sum(r["size_bytes"] for r in bundle["files"])
    print(
        f"Validated {MODEL_NAME}: {len(bundle['files']) + 1} files "
        f"({_fmt_mib(total_bytes)}, {total_bytes:,} B) -> targets={','.join(targets)}"
    )
    print(
        f"GGUF: {GGUF_FILENAME} ({_fmt_mib(bundle['gguf_size_bytes'])}, "
        f"{bundle['gguf_size_bytes']:,} B) sha256={bundle['gguf_sha256']}"
    )

    hf_revision: Optional[str] = None
    pinned_gguf_url: Optional[str] = None
    modelscope_result: Optional[str] = None

    if not args.publish:
        print("\nDRY RUN upload plan (no network calls):")
        print(f"  README.md ({len(card_bytes):,} B) sha256={sha256_bytes(card_bytes)}")
        for rec in bundle["files"]:
            print(f"  {rec['repo_path']} ({rec['size_bytes']:,} B) sha256={rec['sha256']}")
        if args.write_card is not None:
            print(f"Wrote card to: {args.write_card}")
        existing_receipt = bundle["out_dir"] / "release_receipt.json"
        if not existing_receipt.is_file():
            receipt_path = write_receipt(
                bundle["out_dir"],
                args.repo,
                targets,
                False,
                bundle,
                card_bytes,
                hf_revision,
                pinned_gguf_url,
                modelscope_result,
            )
            print(f"Wrote dry-run receipt to: {receipt_path}")
        else:
            print(f"Preserved existing receipt: {existing_receipt}")
        print("\n--- Rendered README.md ---")
        print(card_text, end="")
        return 0

    try:
        if "hf" in targets:
            hf_revision, pinned_gguf_url = publish_hf(args.repo, bundle["plan"], card_text)
            receipt_path = write_receipt(
                bundle["out_dir"],
                args.repo,
                ("hf",),
                True,
                bundle,
                card_bytes,
                hf_revision,
                pinned_gguf_url,
                modelscope_result,
            )
            print(f"Updated receipt after HF: {receipt_path}")
        if "modelscope" in targets:
            modelscope_result = publish_modelscope(args.repo, bundle["plan"], card_text)
            receipt_path = write_receipt(
                bundle["out_dir"],
                args.repo,
                ("modelscope",),
                True,
                bundle,
                card_bytes,
                hf_revision,
                pinned_gguf_url,
                modelscope_result,
            )
            print(f"Updated receipt after ModelScope: {receipt_path}")
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"Publish failed: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
