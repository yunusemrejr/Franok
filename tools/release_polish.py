"""Publish the Franok Polish layer next to Franok-1-255M-L3-A215M-MTP-Instruct on Hugging Face and ModelScope.

Uploads, without touching existing files:
  webgpu/polish.bin, webgpu/polish.json   (what the browser runtime loads, built by tools/export_polish.py)
  polish/polish.safetensors, polish/polish_config.json, polish/RESULTS.md, polish/README.md

Dry run (default): validates the files and prints the plan.
Publish:  python3 tools/release_polish.py --polish-dir work/v9/out --packed-dir /tmp/polish-packed --publish --target all
ModelScope target needs: uv run --no-project --with modelscope python3 tools/release_polish.py ... --target modelscope --publish
Prints the Hugging Face commit SHA; pin web/release.json `hfRevision` and the webgpu `baseUrl` to it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = "yunusemrejr/Franok-1-255M-L3-A215M-MTP-Instruct"
ENDPOINT = "https://www.modelscope.ai"
ROOT = Path(__file__).resolve().parents[1]
MESSAGE = "Add Franok Polish layer (trained residual SwiGLU head layer for Franok-1)"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plan(polish_dir: Path, packed_dir: Path) -> list[tuple[str, Path]]:
    entries = [
        ("webgpu/polish.bin", packed_dir / "polish.bin"),
        ("webgpu/polish.json", packed_dir / "polish.json"),
        ("polish/polish.safetensors", polish_dir / "polish.safetensors"),
        ("polish/polish_config.json", polish_dir / "polish_config.json"),
        ("polish/RESULTS.md", ROOT / "eval" / "franok1" / "RESULTS.md"),
        ("polish/README.md", ROOT / "docs" / "franok-polish.md"),
    ]
    missing = [str(path) for _, path in entries if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise SystemExit("Missing release files:\n  " + "\n  ".join(missing))
    manifest = json.loads((packed_dir / "polish.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "franok1-polish-v1":
        raise SystemExit("polish.json is not format franok1-polish-v1")
    if manifest.get("sha256") != sha256_file(packed_dir / "polish.bin"):
        raise SystemExit("polish.json sha256 does not match polish.bin")
    return entries


def stage(entries: list[tuple[str, Path]], dest: Path) -> None:
    for repo_path, local in entries:
        target = dest / repo_path
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(local, target)
        except OSError:
            shutil.copy2(local, target)


def publish_hf(entries) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.whoami()
    with tempfile.TemporaryDirectory(prefix="polish-hf-") as tmp:
        stage(entries, Path(tmp))
        info = api.upload_folder(repo_id=REPO, repo_type="model", folder_path=tmp, commit_message=MESSAGE)
    sha = getattr(info, "oid", None)
    if not isinstance(sha, str) or not sha:
        raise SystemExit(f"Unexpected Hugging Face response: {info!r}")
    print(f"Hugging Face commit SHA: {sha}", flush=True)
    return sha


def publish_modelscope(entries) -> None:
    from modelscope_hub.api import HubApi

    api = HubApi(endpoint=ENDPOINT)
    with tempfile.TemporaryDirectory(prefix="polish-ms-") as tmp:
        stage(entries, Path(tmp))
        print(api.upload_folder(REPO, "model", tmp, commit_message=MESSAGE), flush=True)
    print(f"{ENDPOINT}/models/{REPO}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--polish-dir", type=Path, default=ROOT / "work" / "v9" / "out")
    parser.add_argument("--packed-dir", type=Path, required=True, help="directory with polish.bin + polish.json from tools/export_polish.py")
    parser.add_argument("--target", choices=("hf", "modelscope", "all"), default="all")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    entries = plan(args.polish_dir, args.packed_dir)
    for repo_path, local in entries:
        print(f"{repo_path:32} {local.stat().st_size:>12,} B  {sha256_file(local)[:16]}")
    if not args.publish:
        print("Dry run: nothing uploaded.")
        return 0
    if args.target in ("hf", "all"):
        publish_hf(entries)
    if args.target in ("modelscope", "all"):
        publish_modelscope(entries)
    return 0


if __name__ == "__main__":
    sys.exit(main())
