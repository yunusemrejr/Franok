"""Publish the Franok 2.2.0 Thread network (web/thread/thread.json + thread.bin) to Hugging Face and ModelScope.

Both mirrors get releases/v2.2.0/thread/{thread.json, thread.bin} plus metrics.json (docs/thread-metrics.json) and
thread.md (docs/thread.md) when those exist. Every upload is downloaded back and compared by SHA-256.

Dry run (default):  python3 tools/release_thread.py [--web DIR]
Publish:            only through bash deploy/release-2.2.sh --publish ... thread (it sets FRANOK_RELEASE_CHAIN=1)
Needs a Hugging Face login and, for ModelScope, `uv run --with modelscope modelscope login` (international site).
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_v2_hf import MAX_WEIGHT_BYTES, REPO, ROOT, SHA256_RE, checksum, read_json, require  # noqa: E402

VERSION = "2.2.0"
FORMAT = "franok-thread-v1"
FOLDER = f"releases/v{VERSION}/thread"
ENDPOINT = "https://www.modelscope.ai"
MODELSCOPE_LOGIN = "uv run --with modelscope modelscope login"
OPTIONAL = (
    ("metrics.json", ROOT / "docs/thread-metrics.json"),
    ("thread.md", ROOT / "docs/thread.md"),
)


def validate_thread(web):
    """Check manifest, weights and the release.json entry against each other; return (manifest, files)."""
    web = Path(web)
    manifest_path, weights_path = web / "thread/thread.json", web / "thread/thread.bin"
    manifest = read_json(manifest_path)
    require(
        manifest.get("format") == FORMAT,
        f"thread.json: expected format {FORMAT!r}, got {manifest.get('format')!r}",
    )
    size, digest = manifest.get("bytes"), manifest.get("sha256")
    require(
        type(size) is int and 0 < size < MAX_WEIGHT_BYTES,
        f"thread.json: bytes must be in (0, {MAX_WEIGHT_BYTES}), got {size!r}",
    )
    require(isinstance(digest, str) and SHA256_RE.fullmatch(digest) is not None, "thread.json: invalid sha256 digest")
    tensors = manifest.get("tensors")
    require(isinstance(tensors, dict) and bool(tensors), "thread.json: empty tensor table")
    for key, tensor in tensors.items():
        for field in ("offset", "scales"):
            if field in tensor:
                require(
                    type(tensor[field]) is int and 0 <= tensor[field] < size,
                    f"thread.json: tensor {key} has {field} outside the {size:,} byte weights file",
                )
    require(weights_path.is_file(), f"Missing {weights_path}")
    actual_size = weights_path.stat().st_size
    require(actual_size == size, f"thread.bin: file size {actual_size:,} != manifest bytes {size:,}")
    actual_digest = checksum(weights_path)
    require(actual_digest == digest, f"thread.bin: SHA-256 mismatch ({actual_digest} != {digest})")

    release = read_json(web / "release.json")
    entry = release.get("thread")
    require(isinstance(entry, dict), "release.json has no thread entry")
    require(
        (entry.get("manifest"), entry.get("weights")) == ("./thread/thread.json", "./thread/thread.bin"),
        f"release.json thread paths are {entry.get('manifest')!r} and {entry.get('weights')!r}",
    )
    require(
        (entry.get("bytes"), entry.get("sha256")) == (size, digest),
        "release.json thread entry differs from thread.json (bytes or sha256)",
    )
    params = entry.get("parameters")
    require(type(params) is int and params > 0, f"release.json thread.parameters must be a positive integer, got {params!r}")

    files = [("thread.json", manifest_path), ("thread.bin", weights_path)]
    for name, path in OPTIONAL:
        if path.is_file():
            if path.suffix == ".json":
                read_json(path)
            files.append((name, path))
    return manifest, params, [(f"{FOLDER}/{name}", path) for name, path in files]


def check_hf_login():
    from huggingface_hub import HfApi

    try:
        HfApi().whoami()
    except Exception as exc:
        sys.exit(f"Hugging Face login missing or invalid ({type(exc).__name__}). Run: hf auth login")


def modelscope_api():
    try:
        from modelscope_hub.api import HubApi
    except ImportError:
        sys.exit(
            "The modelscope package is missing. Run this target as:\n"
            "  uv run --no-project --with modelscope python3 tools/release_thread.py [options] --target modelscope"
        )
    api = HubApi(endpoint=ENDPOINT)
    try:
        api.whoami()
    except Exception as exc:
        sys.exit(f"ModelScope login missing or invalid ({type(exc).__name__}). Run: {MODELSCOPE_LOGIN}")
    return api


def verify_download(label, repo_path, expected, fetch):
    """Fetch repo_path back through the mirror and require the uploaded digest."""
    got = checksum(Path(fetch(repo_path)))
    require(got == expected, f"{label}: {repo_path} downloaded back as {got}, uploaded {expected}")
    print(f"{label} OK: {repo_path} sha256 {got}")


def publish_hf(plan, digests):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    check_hf_login()
    info = HfApi().create_commit(
        repo_id=REPO,
        operations=[CommitOperationAdd(path_in_repo=p, path_or_fileobj=local) for p, local in plan],
        commit_message=f"Publish the Franok {VERSION} Thread network",
    )
    with tempfile.TemporaryDirectory(prefix="franok-thread-hf-") as tmp:
        for repo_path, local in plan:
            verify_download(
                "Hugging Face", repo_path, digests[repo_path],
                lambda p: hf_hub_download(REPO, p, revision=info.oid, cache_dir=tmp),
            )
    print(f"Hugging Face commit {info.oid}", flush=True)


def publish_modelscope(plan, digests):
    import os
    import shutil

    api = modelscope_api()
    with tempfile.TemporaryDirectory(prefix="franok-thread-ms-") as tmp:
        stage, back = Path(tmp) / "upload", Path(tmp) / "download"
        for repo_path, local in plan:
            target = stage / repo_path
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(local, target)
            except OSError:
                shutil.copy2(local, target)
        api.upload_folder(REPO, "model", stage, commit_message=f"Publish the Franok {VERSION} Thread network")
        for repo_path, local in plan:
            verify_download(
                "ModelScope", repo_path, digests[repo_path],
                lambda p: api.download_file(REPO, "model", p, local_dir=back, force=True),
            )
    print(f"{ENDPOINT}/models/{REPO}/files", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="validate and list; the default")
    mode.add_argument("--publish", action="store_true", help="upload, then download back and verify")
    mode.add_argument("--check", action="store_true", help="validate the files and exit")
    mode.add_argument("--check-login", action="store_true", help="verify the logins of the chosen targets and exit")
    p.add_argument("--web", type=Path, default=ROOT / "web", help="web bundle holding thread/ and release.json")
    p.add_argument("--target", choices=("hf", "modelscope", "all"), default="all",
                   help="mirror to publish or check; modelscope needs the modelscope package")
    args = p.parse_args(argv)
    targets = ("hf", "modelscope") if args.target == "all" else (args.target,)

    try:
        if args.check_login:
            if "hf" in targets:
                check_hf_login()
            if "modelscope" in targets:
                modelscope_api()
            print(f"Logins OK: {', '.join(targets)}")
            return
        _, params, plan = validate_thread(args.web)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Thread release failed: {exc}")

    total = sum(local.stat().st_size for _, local in plan)
    print(f"validated {FORMAT} ({params:,} params): {len(plan)} files, {total:,} bytes -> releases/v{VERSION}/thread")
    if args.check:
        return
    if not args.publish:
        for target in targets:
            for repo_path, local in plan:
                print(f"DRY RUN: {target} {repo_path} <- {local.relative_to(ROOT) if local.is_relative_to(ROOT) else local} "
                      f"({local.stat().st_size:,} B)")
        print("DRY RUN: no network calls")
        return
    # Uploads happen only inside deploy/release-2.2.sh, after its clean-tree, version and receipt guards.
    if os.environ.get("FRANOK_RELEASE_CHAIN") != "1":
        sys.exit("Publish through the release chain: bash deploy/release-2.2.sh --publish --staging DIR thread")
    # The digests are taken once, before any upload, so a file that changes during the upload fails the readback.
    digests = {repo_path: checksum(local) for repo_path, local in plan}
    try:
        if "hf" in targets:
            publish_hf(plan, digests)
        if "modelscope" in targets:
            publish_modelscope(plan, digests)
    except (OSError, ValueError) as exc:
        sys.exit(f"Thread release failed: {exc}")


if __name__ == "__main__":
    main()
