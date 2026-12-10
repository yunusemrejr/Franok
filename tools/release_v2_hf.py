"""Stage, validate, seal, and publish Franok 2.0.0 dual-model (v2 + v2-logic) releases."""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
from io import BytesIO
from math import prod
from pathlib import Path
from urllib.parse import urlsplit

REPO = "yunusemrejr/Franok"
VERSION = "2.0.0"
HF_FOLDER = f"releases/v{VERSION}"
FORMAT = "franok-echo-v4"
FORMATS = ("q4", "q8", "f16")
MAX_WEIGHT_BYTES = 100_000_000
MODEL_SPECS = (
    ("v2", "Franok 2", "General English & Turkish"),
    ("v2-logic", "Franok 2 Logic", "Logic, maths & CS"),
)
DEFAULT_HOLD = 0.45
DRY_RUN_REVISION = "DRY_RUN_REVISION"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REV_RE = re.compile(r"^[0-9a-f]{40}$")
ROOT = Path(__file__).resolve().parents[1]

WEB_FILES = (
    "app.mjs",
    "blot.css",
    "blot.mjs",
    "calculator.mjs",
    "config.mjs",
    "convert.mjs",
    "diagram.mjs",
    "engine.mjs",
    "fonts/archivo-OFL.txt",
    "fonts/archivo.woff2",
    "fonts/newsreader-OFL.txt",
    "fonts/newsreader-ext.woff2",
    "fonts/newsreader.woff2",
    "fonts/plex-mono-OFL.txt",
    "fonts/plex-mono.woff2",
    "franok.svg",
    "franok.wasm",
    "franok-relaxed.wasm",
    "franok-threads.wasm",
    "franok-relaxed-threads.wasm",
    "index.html",
    "inside.css",
    "language.mjs",
    "make.css",
    "make.mjs",
    "planview.mjs",
    "reply.mjs",
    "sampling.mjs",
    "semantic.mjs",
    "session.mjs",
    "signature.mjs",
    "store.mjs",
    "style.css",
    "threads.mjs",
    "tokenizer.mjs",
    "worker.mjs",
)

RETIRED_WEB_FILES = frozenset(
    {
        "conversation.mjs",
        "reader.mjs",
        "reader.safetensors",
        "model.json",
        "model-f32.json",
        "recall.bin",
        "search-worker.mjs",
        "cup.svg",
        "fonts/instrument-sans.woff2",
        "fonts/instrument-sans-OFL.txt",
        "installer.json",
    }
)

HELM_REQUIRED_TENSORS = (
    "helm.norm_a.weight",
    "helm.norm_m.weight",
    "helm.trunk.weight",
    "helm.mode_norm.weight",
    "helm.mode.weight",
    "helm.mode.bias",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    require(path.is_file(), f"Missing JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_url(revision, model_id, kind):
    return f"https://huggingface.co/{REPO}/resolve/{revision}/{HF_FOLDER}/{model_id}/model.{kind}"


def validate_v2_export(folder, label, *, verify_weights=True):
    """Validate one Franok 2 (franok-echo-v4) export directory (q4, q8, f16 + tokenizer.json)."""
    folder = Path(folder)
    require(folder.is_dir(), f"{label}: export directory not found: {folder}")

    tok_path = folder / "tokenizer.json"
    tok = read_json(tok_path)
    vocab_map = (tok.get("model") or {}).get("vocab")
    added = tok.get("added_tokens") or []
    require(isinstance(vocab_map, dict) and isinstance(added, list), f"{label}: invalid tokenizer.json")
    require(
        all(type(tid) is int and tid >= 0 for tid in vocab_map.values()),
        f"{label}: tokenizer.json model.vocab contains invalid token IDs",
    )
    added_ids = set()
    for entry in added:
        if isinstance(entry, dict) and "id" in entry:
            tid = entry["id"]
            require(
                type(tid) is int and tid >= 0,
                f"{label}: tokenizer.json added_tokens contains invalid id {tid!r}",
            )
            added_ids.add(tid)
    ids = set(vocab_map.values()) | added_ids
    require(
        bool(ids) and min(ids) == 0 and max(ids) + 1 == len(ids),
        f"{label}: tokenizer.json token IDs are not contiguous 0..N-1",
    )
    tok_vocab = len(ids)

    manifests = {}
    for kind in FORMATS:
        manifest_name = f"model-{kind}.json"
        manifest_path = folder / manifest_name
        manifest = read_json(manifest_path)

        require(
            manifest.get("format") == FORMAT,
            f"{label}/{manifest_name}: expected format {FORMAT!r}, got {manifest.get('format')!r}",
        )
        require(
            manifest.get("weights") == kind,
            f"{label}/{manifest_name}: expected weights {kind!r}, got {manifest.get('weights')!r}",
        )
        expected_embed = "f16" if kind == "f16" else "q8"
        require(
            manifest.get("embed") == expected_embed,
            f"{label}/{manifest_name}: expected embed {expected_embed!r}, got {manifest.get('embed')!r}",
        )

        m_bytes = manifest.get("bytes")
        require(
            type(m_bytes) is int and 0 < m_bytes < MAX_WEIGHT_BYTES,
            f"{label}/{manifest_name}: bytes must be in (0, {MAX_WEIGHT_BYTES}), got {m_bytes!r}",
        )
        m_sha = manifest.get("sha256")
        require(
            isinstance(m_sha, str) and SHA256_RE.fullmatch(m_sha) is not None,
            f"{label}/{manifest_name}: invalid sha256 digest",
        )

        config = manifest.get("config")
        require(isinstance(config, dict), f"{label}/{manifest_name}: missing config")
        require(config.get("vocab") == tok_vocab, f"{label}/{manifest_name}: tokenizer vocab mismatch ({tok_vocab} != {config.get('vocab')})")
        require(config.get("window") == 1024, f"{label}/{manifest_name}: expected window 1024, got {config.get('window')!r}")
        require(isinstance(config.get("helm"), dict), f"{label}/{manifest_name}: missing Helm config")
        require(not config.get("vault_layers"), f"{label}/{manifest_name}: unexpected vault_layers in v2 export")
        require(not config.get("lora_adapters"), f"{label}/{manifest_name}: unexpected lora_adapters in v2 export")

        tensors = manifest.get("tensors")
        require(isinstance(tensors, dict) and bool(tensors), f"{label}/{manifest_name}: empty tensor table")
        valid_types = {"q4", "q8", "f16", "f32"}
        for key, tensor in tensors.items():
            shape = tensor.get("shape")
            offset = tensor.get("offset")
            t_bytes = tensor.get("bytes")
            require(
                tensor.get("type") in valid_types
                and isinstance(shape, list)
                and bool(shape)
                and all(type(n) is int and n > 0 for n in shape)
                and type(offset) is int
                and offset >= 0
                and type(t_bytes) is int
                and t_bytes > 0
                and offset + t_bytes <= m_bytes,
                f"{label}/{manifest_name}: invalid tensor entry {key}",
            )
        for req_tensor in HELM_REQUIRED_TENSORS:
            require(req_tensor in tensors, f"{label}/{manifest_name}: missing Helm tensor {req_tensor}")

        if verify_weights:
            blob_path = folder / f"model.{kind}"
            require(blob_path.is_file(), f"{label}: missing weight file {blob_path.name}")
            actual_size = blob_path.stat().st_size
            require(
                actual_size < MAX_WEIGHT_BYTES,
                f"{label}/{blob_path.name}: file size {actual_size:,} >= {MAX_WEIGHT_BYTES:,} byte limit",
            )
            require(
                actual_size == m_bytes,
                f"{label}/{blob_path.name}: file size {actual_size:,} != manifest bytes {m_bytes:,}",
            )
            actual_sha = checksum(blob_path)
            require(
                actual_sha == m_sha,
                f"{label}/{blob_path.name}: SHA-256 mismatch ({actual_sha} != {m_sha})",
            )

        manifests[kind] = manifest

    first = manifests[FORMATS[0]]
    shapes = {key: tensor["shape"] for key, tensor in first["tensors"].items()}
    for kind, manifest in manifests.items():
        require(manifest["config"] == first["config"], f"{label}/{kind}: config differs across formats")
        require(
            {key: tensor["shape"] for key, tensor in manifest["tensors"].items()} == shapes,
            f"{label}/{kind}: tensor shapes differ across formats",
        )

    parameters = sum(prod(shape) for shape in shapes.values())
    return manifests, parameters


def validate_both_exports(export_v2, export_logic, *, verify_weights=True):
    v2_manifests, v2_params = validate_v2_export(export_v2, "v2", verify_weights=verify_weights)
    logic_manifests, logic_params = validate_v2_export(export_logic, "v2-logic", verify_weights=verify_weights)
    return (v2_manifests, v2_params), (logic_manifests, logic_params)


def weights_upload_plan(export_v2, export_logic):
    """Return ordered list of (path_in_repo, local_path) for releases/v2.0.0/{v2,v2-logic}."""
    plan = []
    for model_id, folder in (("v2", Path(export_v2)), ("v2-logic", Path(export_logic))):
        for kind in FORMATS:
            plan.append((f"{HF_FOLDER}/{model_id}/model.{kind}", folder / f"model.{kind}"))
        for kind in FORMATS:
            plan.append((f"{HF_FOLDER}/{model_id}/model-{kind}.json", folder / f"model-{kind}.json"))
        plan.append((f"{HF_FOLDER}/{model_id}/tokenizer.json", folder / "tokenizer.json"))
    return plan


def weights_v2(args):
    (v2_manifests, v2_params), (logic_manifests, logic_params) = validate_both_exports(
        args.export_v2, args.export_logic, verify_weights=True
    )
    plan = weights_upload_plan(args.export_v2, args.export_logic)
    model_card = ROOT / "docs/MODEL_CARD.md"

    if args.dry_run:
        print(
            f"DRY RUN: validated v2 ({v2_params:,} params) and v2-logic ({logic_params:,} params) "
            f"against {FORMAT}, <{MAX_WEIGHT_BYTES:,} B, SHA-256"
        )
        total_bytes = 0
        for repo_path, local_path in plan:
            size = local_path.stat().st_size
            total_bytes += size
            print(f"DRY RUN: {REPO} <- {repo_path} ({size:,} bytes)")
        if model_card.is_file():
            print(f"DRY RUN: skip README.md <- {model_card.relative_to(ROOT)} (model card skipped in --dry-run)")
        print(f"DRY RUN: {len(plan)} files, {total_bytes:,} bytes total (no network/HF calls)")
        print(DRY_RUN_REVISION, flush=True)
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    ops = [
        CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=local_path)
        for repo_path, local_path in plan
    ]
    if model_card.is_file():
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=model_card))

    info = HfApi().create_commit(
        repo_id=REPO,
        operations=ops,
        commit_message=f"Publish Franok {VERSION} weights (v2 and v2-logic)",
    )
    print(info.oid, flush=True)


def _build_model_record(model_id, name, role, manifests, parameters, revision):
    formats = {
        kind: {
            "manifest": f"./{model_id}/model-{kind}.json",
            "bytes": manifests[kind]["bytes"],
            "sha256": manifests[kind]["sha256"],
            "url": model_url(revision, model_id, kind),
        }
        for kind in FORMATS
    }
    return {
        "name": name,
        "role": role,
        "default": "q4",
        "parameters": parameters,
        "tokenizer": f"./{model_id}/tokenizer.json",
        "formats": formats,
    }


def _copy_web_tree(src_web, dest_web):
    root_resolved = ROOT.resolve()
    src_resolved = src_web.resolve()
    dest_resolved = dest_web.resolve()
    require(
        not dest_resolved.is_relative_to(root_resolved)
        and root_resolved not in dest_resolved.parents
        and dest_resolved not in root_resolved.parents
        and dest_resolved != src_resolved
        and src_resolved not in dest_resolved.parents
        and dest_resolved not in src_resolved.parents
        and dest_resolved != dest_resolved.parent,
        f"Refusing unsafe staging destination: {dest_resolved}",
    )
    if dest_web.exists():
        shutil.rmtree(dest_web)

    def ignore(dirpath, names):
        rel_dir = Path(dirpath).resolve().relative_to(src_resolved)
        ignored = []
        for name in names:
            rel = (rel_dir / name).as_posix() if rel_dir != Path(".") else name
            if rel in RETIRED_WEB_FILES or rel in ("v2", "v2-logic"):
                ignored.append(name)
        return ignored

    shutil.copytree(src_web, dest_web, ignore=ignore)


def stage_v2(args):
    require(REV_RE.fullmatch(args.revision) is not None, "Expected a 40-character lowercase hex HF commit SHA")
    require(
        math.isfinite(args.tokens_per_second) and args.tokens_per_second > 0,
        "Expected positive finite --tokens-per-second",
    )
    require(math.isfinite(args.hold) and 0.0 <= args.hold <= 1.0, "Expected --hold in 0..1")
    for field_name, val in (
        ("--device", args.device),
        ("--evaluation-summary", args.evaluation_summary),
        ("--role-v2", args.role_v2),
        ("--role-logic", args.role_logic),
    ):
        require(
            isinstance(val, str) and bool(val.strip()) and val.strip().upper() != "TODO",
            f"Expected a non-empty value for {field_name}",
        )
    parsed_url = urlsplit(args.evaluation_url.strip())
    require(
        parsed_url.scheme == "https"
        and bool(parsed_url.hostname)
        and not parsed_url.username
        and not parsed_url.password,
        "Expected a public HTTPS --evaluation-url",
    )

    (v2_manifests, v2_params), (logic_manifests, logic_params) = validate_both_exports(
        args.export_v2, args.export_logic, verify_weights=True
    )
    v2_window = v2_manifests["q4"]["config"]["window"]
    logic_window = logic_manifests["q4"]["config"]["window"]
    require(v2_window == logic_window == 1024, f"Window mismatch: v2={v2_window}, v2-logic={logic_window}")

    src_web = ROOT / "web"
    for rel in WEB_FILES:
        require((src_web / rel).is_file(), f"Missing source web file: {rel}")

    dest_web = (args.staging / "web") if args.staging is not None else args.web
    _copy_web_tree(src_web, dest_web)

    for model_id, export_dir in (("v2", args.export_v2), ("v2-logic", args.export_logic)):
        model_dir = dest_web / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        for kind in FORMATS:
            shutil.copyfile(export_dir / f"model-{kind}.json", model_dir / f"model-{kind}.json")
        shutil.copyfile(export_dir / "tokenizer.json", model_dir / "tokenizer.json")

    # Legacy fallback copies from v2 at web root so older readers / post-receive checks never see 0.8 files.
    shutil.copyfile(dest_web / "v2/tokenizer.json", dest_web / "tokenizer.json")
    for kind in FORMATS:
        shutil.copyfile(dest_web / f"v2/model-{kind}.json", dest_web / f"model-{kind}.json")

    deb_name = f"franok_{VERSION}_amd64.deb"
    v2_entry = _build_model_record(
        "v2", "Franok 2", args.role_v2.strip(), v2_manifests, v2_params, args.revision
    )
    logic_entry = _build_model_record(
        "v2-logic", "Franok 2 Logic", args.role_logic.strip(), logic_manifests, logic_params, args.revision
    )

    release = {
        "version": VERSION,
        "defaultModel": "v2",
        "default": "q4",
        "revision": args.revision,
        "architectureWindow": v2_window,
        "parameters": v2_params,
        "benchmark": {
            "tokensPerSecond": args.tokens_per_second,
            "device": args.device.strip(),
        },
        "evaluation": {
            "summary": args.evaluation_summary.strip(),
            "url": args.evaluation_url.strip(),
        },
        "models": {
            "v2": v2_entry,
            "v2-logic": logic_entry,
        },
        "formats": {kind: dict(entry) for kind, entry in v2_entry["formats"].items()},
        "installer": {
            "file": deb_name,
            "version": VERSION,
            "url": f"https://franok.yunusemrevurgun.com/downloads/{deb_name}",
        },
        "plan": {
            "hold": args.hold,
        },
    }

    (dest_web / "release.json").write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    print(
        f"Staged {dest_web}: v2={v2_params:,} params, v2-logic={logic_params:,} params, "
        f"HF revision {args.revision}"
    )


def seal_v2(web, deb, version=VERSION):
    web = Path(web)
    deb = Path(deb)
    release_file = web / "release.json"
    release = read_json(release_file)
    require(release.get("version") == version, f"Expected release version {version}, got {release.get('version')!r}")
    require(deb.is_file(), f"Installer package not found: {deb}")
    require(
        deb.name == release["installer"]["file"],
        f"Installer filename {deb.name!r} does not match staged release {release['installer']['file']!r}",
    )
    receipt = {
        "file": deb.name,
        "bytes": deb.stat().st_size,
        "sha256": checksum(deb),
    }
    release["installer"].update(receipt)
    for path, data in ((release_file, release), (web / "installer.json", receipt)):
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (deb.parent / "SHA256SUMS").write_text(f"{receipt['sha256']}  {deb.name}\n", encoding="utf-8")
    print(f"{receipt['sha256']}  {deb.name}")


def stage_app(web, version, weights_revision):
    """Prepare an app-layer release of the published 2.0.0 weights: check every weight pin in the staged web tree
    and point release.json at the new installer. The weights stay on Hugging Face under HF_FOLDER at weights_revision."""
    web = Path(web).resolve(strict=True)
    release_file = web / "release.json"
    release = read_json(release_file)
    require(REV_RE.fullmatch(weights_revision) is not None, "Expected a 40-character lowercase hex weights revision")
    require(release.get("version") == version, f"Expected release version {version}, got {release.get('version')!r}")
    require(
        release.get("revision") == weights_revision,
        f"release.json revision {release.get('revision')!r} is not the published weights revision {weights_revision}",
    )
    models = release.get("models")
    require(
        isinstance(models, dict) and set(models) == {spec[0] for spec in MODEL_SPECS},
        "release.json must list exactly the v2 and v2-logic models",
    )
    # Tokenizer ids, manifest schema and Helm tensors, without the weight files, which stay on Hugging Face.
    validate_both_exports(web / "v2", web / "v2-logic", verify_weights=False)
    for model_id, spec in models.items():
        require(set(spec["formats"]) == set(FORMATS), f"{model_id}: wrong formats")
        for kind, asset in spec["formats"].items():
            manifest_path = (web / asset["manifest"]).resolve()
            require(manifest_path.is_relative_to(web) and manifest_path.is_file(), f"{model_id}/{kind}: missing manifest")
            manifest = read_json(manifest_path)
            require(
                (asset["bytes"], asset["sha256"]) == (manifest["bytes"], manifest["sha256"]),
                f"{model_id}/{kind}: release.json differs from {asset['manifest']}",
            )
            require(asset["url"] == model_url(weights_revision, model_id, kind), f"{model_id}/{kind}: unexpected url {asset['url']}")
    require(release.get("formats") == models["v2"]["formats"], "top-level formats must alias models.v2.formats")
    for name in ("tokenizer.json", *(f"model-{kind}.json" for kind in FORMATS)):
        require((web / name).read_bytes() == (web / "v2" / name).read_bytes(), f"web/{name} differs from web/v2/{name}")
    deb_name = f"franok_{version}_amd64.deb"
    release["installer"] = {
        "file": deb_name,
        "version": version,
        "url": f"https://franok.yunusemrevurgun.com/downloads/{deb_name}",
    }
    release_file.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    # The receipt of the previous release must not travel with this one; seal-v2 writes the new receipt.
    (web / "installer.json").unlink(missing_ok=True)
    print(f"Staged {web}: Franok {version} on the published weights {HF_FOLDER}@{weights_revision[:12]}")


def publish_installer_v2(deb, *, dry_run=False, version=VERSION):
    deb = Path(deb)
    expected = f"franok_{version}_amd64.deb"
    require(deb.is_file(), f"Installer package not found: {deb}")
    require(deb.name == expected, f"Expected installer {expected!r}, got {deb.name!r}")
    if dry_run:
        print(f"DRY RUN: {REPO} <- desktop/{deb.name} ({deb.stat().st_size:,} bytes)")
        print(DRY_RUN_REVISION, flush=True)
        return
    from huggingface_hub import HfApi

    info = HfApi().upload_file(
        repo_id=REPO,
        path_or_fileobj=deb,
        path_in_repo=f"desktop/{deb.name}",
        commit_message=f"Mirror the verified Franok {version} Ubuntu installer",
    )
    print(info.oid, flush=True)


def publish_source_v2(*, dry_run=False, version=VERSION):
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    paths = [
        p
        for p in subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", "-z", rev], cwd=ROOT
        )
        .decode("utf-8")
        .split("\0")
        if p
    ]
    prefix = f"releases/v{version}/source"
    if dry_run:
        print(f"DRY RUN: {REPO} <- {prefix}/ ({len(paths)} tracked files from {rev[:12]})")
        print(DRY_RUN_REVISION, flush=True)
        return
    from huggingface_hub import CommitOperationAdd, HfApi

    ops = []
    for rel_path in paths:
        content = subprocess.check_output(["git", "show", f"{rev}:{rel_path}"], cwd=ROOT)
        ops.append(CommitOperationAdd(path_in_repo=f"{prefix}/{rel_path}", path_or_fileobj=BytesIO(content)))
    info = HfApi().create_commit(
        repo_id=REPO,
        operations=ops,
        commit_message=f"Publish Franok {version} source tree from {rev[:12]}",
    )
    print(info.oid, flush=True)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)

    weights = commands.add_parser("weights-v2", help="Validate and upload v2 & v2-logic weights to HF")
    weights.add_argument("--export-v2", type=Path, required=True)
    weights.add_argument("--export-logic", type=Path, required=True)
    weights.add_argument("--dry-run", action="store_true")

    stage = commands.add_parser("stage-v2", help="Stage web/, manifests, tokenizers, and release.json")
    stage.add_argument("--export-v2", type=Path, required=True)
    stage.add_argument("--export-logic", type=Path, required=True)
    dest = stage.add_mutually_exclusive_group(required=True)
    dest.add_argument("--staging", type=Path, help="Staging root directory (writes into STAGING/web)")
    dest.add_argument("--web", type=Path, help="Direct staged web directory")
    stage.add_argument("--revision", required=True)
    stage.add_argument("--role-v2", default=MODEL_SPECS[0][2])
    stage.add_argument("--role-logic", default=MODEL_SPECS[1][2])
    stage.add_argument("--tokens-per-second", type=float, required=True)
    stage.add_argument("--device", required=True)
    stage.add_argument("--evaluation-summary", required=True)
    stage.add_argument("--evaluation-url", required=True)
    stage.add_argument("--hold", type=float, default=DEFAULT_HOLD)

    app = commands.add_parser("stage-app", help="Check the pinned weights and set the installer in a staged web tree")
    app.add_argument("web", type=Path)
    app.add_argument("--version", required=True)
    app.add_argument("--weights-revision", required=True)

    seal = commands.add_parser("seal-v2", help="Seal installer bytes & SHA-256 into release.json and installer.json")
    seal.add_argument("web", type=Path)
    seal.add_argument("deb", type=Path)
    seal.add_argument("--version", default=VERSION)

    installer = commands.add_parser("installer-v2", help="Mirror franok_VERSION_amd64.deb to HF")
    installer.add_argument("deb", type=Path)
    installer.add_argument("--dry-run", action="store_true")
    installer.add_argument("--version", default=VERSION)

    source = commands.add_parser("source-v2", help="Mirror committed Git source tree under releases/vVERSION/source")
    source.add_argument("--dry-run", action="store_true")
    source.add_argument("--version", default=VERSION)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "weights-v2":
            weights_v2(args)
        elif args.command == "stage-v2":
            stage_v2(args)
        elif args.command == "stage-app":
            stage_app(args.web, args.version, args.weights_revision)
        elif args.command == "seal-v2":
            seal_v2(args.web, args.deb, args.version)
        elif args.command == "installer-v2":
            publish_installer_v2(args.deb, dry_run=args.dry_run, version=args.version)
        elif args.command == "source-v2":
            publish_source_v2(dry_run=args.dry_run, version=args.version)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Release operation failed: {exc}\n")


if __name__ == "__main__":
    main()
