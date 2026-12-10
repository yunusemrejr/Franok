"""Mirror the Franok 2.0.0 weights (v2 + v2-logic) to ModelScope (modelscope.ai).

Same layout as the Hugging Face release (releases/v2.0.0/{v2,v2-logic}/ plus README.md from
docs/MODEL_CARD.md), validated by the same checks as tools/release_v2_hf.py.

Dry run (default):  python3 tools/release_v2_modelscope.py --export-v2 DIR --export-logic DIR
Publish:            uv run --with modelscope python3 tools/release_v2_modelscope.py ... --publish
Needs a prior `modelscope login` against the international site (token in ~/.modelscope).
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_v2_hf import ROOT, VERSION, validate_both_exports, weights_upload_plan  # noqa: E402

REPO = "yunusemrejr/Franok"
ENDPOINT = "https://www.modelscope.ai"


def modelscope_card(text):
    """ModelScope reads its task from `tasks:` in the front matter; add it beside the HF keys."""
    if not text.startswith("---\n") or "\ntasks:" in text.split("\n---", 2)[1]:
        return text
    return "---\ntasks:\n- text-generation\nframeworks:\n- other\n" + text[4:]


def stage(plan, card, dest):
    for repo_path, local_path in plan:
        target = dest / repo_path
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(local_path, target)
        except OSError:
            shutil.copy2(local_path, target)
    (dest / "README.md").write_text(modelscope_card(card.read_text(encoding="utf-8")), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--export-v2", type=Path, required=True)
    p.add_argument("--export-logic", type=Path, required=True)
    p.add_argument("--publish", action="store_true", help="upload; without it only validate and list")
    args = p.parse_args(argv)

    (_, v2_params), (_, logic_params) = validate_both_exports(args.export_v2, args.export_logic)
    plan = weights_upload_plan(args.export_v2, args.export_logic)
    card = ROOT / "docs/MODEL_CARD.md"
    if not card.is_file():
        sys.exit("missing docs/MODEL_CARD.md")
    total = sum(local.stat().st_size for _, local in plan)
    print(f"validated v2 ({v2_params:,} params) and v2-logic ({logic_params:,} params)")
    print(f"{len(plan) + 1} files, {total:,} bytes -> {ENDPOINT}/models/{REPO}")
    if not args.publish:
        for repo_path, local in plan:
            print(f"DRY RUN: {repo_path} ({local.stat().st_size:,} B)")
        print("DRY RUN: README.md <- docs/MODEL_CARD.md (+ ModelScope tasks)")
        return

    from modelscope_hub.api import HubApi

    api = HubApi(endpoint=ENDPOINT)
    if not api.repo_exists(REPO, "model"):
        api.create_repo(REPO, "model", visibility="public", license="mit",
                        description="Franok 2: a from-scratch sub-100 MB English/Turkish language model "
                                    "(v2 general, v2-logic for logic, maths and CS) that runs in the browser.")
    with tempfile.TemporaryDirectory(prefix="franok-ms-") as tmp:
        stage(plan, card, Path(tmp))
        result = api.upload_folder(REPO, "model", tmp,
                                   commit_message=f"Publish Franok {VERSION} weights (v2 and v2-logic)")
    print(result)
    print(f"{ENDPOINT}/models/{REPO}")


if __name__ == "__main__":
    main()
