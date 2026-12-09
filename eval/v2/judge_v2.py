#!/usr/bin/env python3
"""Blind rubric + sensibleness judge adapter for Franok V2 evaluations.

Adapts tools/judge.py (google/gemma-4-31B-it) to eval/v2/prompts.jsonl and one or more
predictions (<pred.json>) or graded (<scored.json>) files for blind multi-system comparison.

Backends:
  - vllm:            Runs local vLLM via tools.judge.make_ask (for Colab/A100 runs).
  - export-prompts:  Writes shuffled blind prompt JSONL + unblinding key JSON.
  - import-verdicts: Unblinds externally scored verdicts JSONL using the key JSON.
  - http:            Calls an OpenAI-compatible endpoint (API key strictly from
                     FRANOK_JUDGE_API_KEY env var; never defaults to flagship commercial models).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL = "google/gemma-4-31B-it"
LANGUAGES = {"en": "English", "tr": "Turkish"}

RUBRIC_TEMPLATE = """You are a strict judge of a small chat assistant. The conversation below is in {language}. Decide whether the assistant's last reply satisfies the requirement.
Requirement: {rubric}
Answer FAIL if the reply is garbled, off-topic, self-contradictory, in the wrong language, ignores the user's latest message, or does not meet the requirement. A short correct reply is fine.
Answer with one word: PASS or FAIL.

{chat}"""

SENSIBLE_TEMPLATE = """You are a strict judge of a small chat assistant. The conversation below is in {language}. Decide whether the assistant's last reply is sensible: coherent, on the topic of the user's latest message, and written in {language}.
Answer FAIL if the reply is garbled, off-topic, self-contradictory, in the wrong language, or ignores the user's latest message. A short correct reply is fine.
Answer with one word: PASS or FAIL.

{chat}"""


def load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        pid = obj.get("id")
        if not isinstance(pid, str) or not pid:
            raise SystemExit(f"Invalid prompt id on line {lineno} of {path}")
        if pid in seen:
            raise SystemExit(f"Duplicate prompt id {pid!r} on line {lineno} of {path}")
        seen.add(pid)
        prompts.append(obj)
    return prompts


def load_transcript(name: str, path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise SystemExit(f"Transcript {name} ({path}) must be a JSON object with an 'items' list")
    by_id: dict[str, dict[str, Any]] = {}
    for item in data["items"]:
        pid = item.get("id")
        if not isinstance(pid, str):
            raise SystemExit(f"Transcript {name} ({path}) contains an item without string 'id'")
        by_id[pid] = item
    return by_id


def parse_named_transcripts(raw_list: list[str]) -> list[tuple[str, Path]]:
    named: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for raw in raw_list:
        name, sep, path_str = raw.partition("=")
        if not (name and sep and path_str):
            raise SystemExit(f"--transcripts entries must have NAME=PATH form, got {raw!r}")
        if name in seen:
            raise SystemExit(f"Duplicate transcript system name: {name!r}")
        seen.add(name)
        named.append((name, Path(path_str)))
    return named


def render_chat(prompt_text: str, reply: str, turns: list[dict[str, Any]] | None = None) -> str:
    if isinstance(turns, list) and turns:
        lines = [f"{'User' if t.get('role') == 'user' else 'Assistant'}: {t.get('text', t.get('content', ''))}" for t in turns]
    else:
        lines = [f"User: {prompt_text}"]
    lines.append(f"Assistant (reply to judge): {reply}")
    return "\n".join(lines)


def build_judge_items(
    prompts: list[dict[str, Any]],
    transcripts: dict[str, dict[str, dict[str, Any]]],
    categories: set[str] | None = None,
    ids_filter: set[str] | None = None,
    only_with_rubric: bool = False,
) -> list[dict[str, Any]]:
    # Restrict to prompt IDs present in every transcript (or fail if none overlap).
    selected_prompts = prompts
    if categories:
        selected_prompts = [p for p in selected_prompts if p.get("category") in categories]
    if ids_filter:
        selected_prompts = [p for p in selected_prompts if p["id"] in ids_filter]
    if only_with_rubric:
        selected_prompts = [p for p in selected_prompts if str(p.get("rubric") or "").strip()]

    common_ids = set(p["id"] for p in selected_prompts)
    for sys_name, by_id in transcripts.items():
        missing = [p["id"] for p in selected_prompts if p["id"] not in by_id]
        if missing and len(missing) == len(selected_prompts):
            raise SystemExit(f"Transcript {sys_name!r} shares zero prompt IDs with selected prompts")
        common_ids &= set(by_id.keys())

    ordered_prompts = [p for p in selected_prompts if p["id"] in common_ids]
    if not ordered_prompts:
        raise SystemExit("No overlapping prompt IDs across all transcripts")

    items: list[dict[str, Any]] = []
    for p in ordered_prompts:
        pid = p["id"]
        lang = p.get("lang") if p.get("lang") in LANGUAGES else "en"
        rubric = str(p.get("rubric") or "").strip()
        reference = str(p.get("reference") or "").strip()
        for sys_name, by_id in transcripts.items():
            rec = by_id[pid]
            grade_obj = rec.get("grade") if isinstance(rec.get("grade"), dict) else None
            det_passed = grade_obj.get("passed") if grade_obj and grade_obj.get("applicable") else None
            items.append(
                {
                    "id": pid,
                    "system": sys_name,
                    "category": p.get("category"),
                    "subcategory": p.get("subcategory"),
                    "variant_focus": p.get("variant_focus"),
                    "lang": lang,
                    "pair_id": p.get("pair_id"),
                    "style": p.get("style"),
                    "grading": p.get("grading"),
                    "prompt": p["prompt"],
                    "turns": p.get("turns"),
                    "reply": rec.get("reply") or "",
                    "rubric": rubric,
                    "reference": reference,
                    "deterministic": det_passed,
                }
            )
    return items


def prompts_for_item(item: dict[str, Any]) -> dict[str, str]:
    language = LANGUAGES[item["lang"]]
    chat = render_chat(item["prompt"], item["reply"], item.get("turns"))
    out: dict[str, str] = {"sensible": SENSIBLE_TEMPLATE.format(language=language, chat=chat)}
    if item["rubric"]:
        req = item["rubric"]
        if item["reference"] and item["reference"] not in req:
            req = f"{req}\nReference answer: {item['reference']}"
        out["rubric"] = RUBRIC_TEMPLATE.format(language=language, rubric=req, chat=chat)
    return out


def build_blind_tasks(items: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        rendered = prompts_for_item(item)
        for kind, text in rendered.items():
            tasks.append({"item_index": idx, "kind": kind, "prompt": text})
    rng = random.Random(seed)
    rng.shuffle(tasks)
    for k, task in enumerate(tasks, 1):
        task["blind_id"] = f"b{k:06d}"
    return tasks


def parse_verdict(raw: str) -> bool:
    cleaned = str(raw or "").strip().upper()
    # Handle leading punctuation/markdown like "**PASS**" or "PASS."
    cleaned = cleaned.lstrip("*_` \t\n\r")
    return cleaned.startswith("PASS")


def assemble_rows(items: list[dict[str, Any]], tasks: list[dict[str, Any]], raw_by_blind_id: dict[str, str]) -> list[dict[str, Any]]:
    verdicts: dict[tuple[int, str], str] = {}
    missing: list[str] = []
    for task in tasks:
        bid = task["blind_id"]
        if bid not in raw_by_blind_id:
            missing.append(bid)
            continue
        verdicts[(task["item_index"], task["kind"])] = raw_by_blind_id[bid]
    if missing:
        raise SystemExit(f"Missing {len(missing)} verdict(s), first few: {', '.join(missing[:5])}")

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        row = {k: v for k, v in item.items() if k != "turns"}
        for kind in ("rubric", "sensible"):
            if (idx, kind) in verdicts:
                raw = verdicts[(idx, kind)]
                row[f"{kind}_raw"] = raw
                row[kind] = parse_verdict(raw)
            else:
                row[f"{kind}_raw"] = None
                row[kind] = None
        rows.append(row)
    return rows


def tally(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    valid = [r for r in rows if r.get(key) is not None]

    def _count(sub: list[dict[str, Any]]) -> dict[str, Any]:
        p = sum(1 for r in sub if bool(r[key]))
        n = len(sub)
        return {"passed": p, "of": n, "rate": round(p / n, 4) if n else None}

    result: dict[str, Any] = _count(valid)
    for lang in LANGUAGES:
        result[lang] = _count([r for r in valid if r["lang"] == lang])
    return result


def compute_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    systems = list(dict.fromkeys(r["system"] for r in rows))
    out: dict[str, Any] = {}
    for sys_name in systems:
        sys_rows = [r for r in rows if r["system"] == sys_name]
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_vf: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sys_rows:
            by_cat[str(r.get("category") or "unknown")].append(r)
            by_vf[str(r.get("variant_focus") or "unknown")].append(r)
        out[sys_name] = {
            "rubric_passed": tally(sys_rows, "rubric"),
            "sensible_passed": tally(sys_rows, "sensible"),
            "deterministic_passed": tally(sys_rows, "deterministic"),
            "by_category": {
                cat: {
                    "rubric": tally(sub, "rubric"),
                    "sensible": tally(sub, "sensible"),
                    "deterministic": tally(sub, "deterministic"),
                }
                for cat, sub in sorted(by_cat.items())
            },
            "by_variant_focus": {
                vf: {
                    "rubric": tally(sub, "rubric"),
                    "sensible": tally(sub, "sensible"),
                    "deterministic": tally(sub, "deterministic"),
                }
                for vf, sub in sorted(by_vf.items())
            },
        }
    return out


def format_table(summary: dict[str, Any]) -> str:
    def cell(t: dict[str, Any]) -> str:
        return f"{t['passed']}/{t['of']} (en {t['en']['passed']}/{t['en']['of']}, tr {t['tr']['passed']}/{t['tr']['of']})"

    width = max((len(s) for s in summary), default=6)
    lines = [f"{'system':<{width}}  {'rubric':<32}  {'sensible':<32}  deterministic"]
    for sys_name, t in summary.items():
        lines.append(
            f"{sys_name:<{width}}  {cell(t['rubric_passed']):<32}  {cell(t['sensible_passed']):<32}  {cell(t['deterministic_passed'])}"
        )
    return "\n".join(lines)


def format_markdown_summary(payload: dict[str, Any]) -> str:
    summary = payload["totals"]
    lines = [
        "# Franok V2 Blind Judge Summary",
        "",
        f"- **Backend**: `{payload['backend']}` | **Model**: `{payload.get('model')}` | **Seed**: `{payload['seed']}`",
        "",
        "| System | Rubric (EN / TR) | Sensible (EN / TR) | Deterministic (EN / TR) |",
        "| --- | --- | --- | --- |",
    ]

    def md_cell(t: dict[str, Any]) -> str:
        pct = f"{t['rate'] * 100:.1f}%" if t["rate"] is not None else "-"
        return f"{t['passed']}/{t['of']} ({pct}; en {t['en']['passed']}/{t['en']['of']}, tr {t['tr']['passed']}/{t['tr']['of']})"

    for sys_name, t in summary.items():
        lines.append(
            f"| `{sys_name}` | {md_cell(t['rubric_passed'])} | {md_cell(t['sensible_passed'])} | {md_cell(t['deterministic_passed'])} |"
        )
    return "\n".join(lines) + "\n"


def make_vllm_ask(args: argparse.Namespace):
    from tools.judge import make_ask  # Reuse repo's exact vLLM Gemma-4 adapter.

    return make_ask(args)


def make_http_ask(args: argparse.Namespace):
    if not args.base_url:
        raise SystemExit("--base-url is required for --backend http (e.g. http://127.0.0.1:8000/v1)")
    api_key = os.environ.get("FRANOK_JUDGE_API_KEY", "").strip()
    url = args.base_url.rstrip("/") + "/chat/completions"

    def ask(prompts: list[str]) -> list[str]:
        answers: list[str] = []
        for i, prompt_text in enumerate(prompts, 1):
            body = json.dumps(
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt_text}],
                    "temperature": 0.0,
                    "max_tokens": 8,
                }
            ).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=args.http_timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:300]
                raise SystemExit(f"HTTP judge error {e.code} on prompt {i}/{len(prompts)}: {detail}") from e
            except urllib.error.URLError as e:
                raise SystemExit(f"HTTP judge connection error on prompt {i}/{len(prompts)}: {e.reason}") from e
            choices = data.get("choices") or []
            content = (choices[0].get("message") or {}).get("content", "") if choices else ""
            answers.append(str(content))
            if i % 50 == 0 or i == len(prompts):
                sys.stderr.write(f"[judge_v2 http] {i}/{len(prompts)}\n")
        return answers

    return ask


def run_export_prompts(args: argparse.Namespace) -> None:
    if not args.transcripts:
        raise SystemExit("--transcripts is required for --backend export-prompts")
    prompts = load_prompts(args.prompts)
    named = parse_named_transcripts(args.transcripts)
    transcripts = {name: load_transcript(name, p) for name, p in named}
    categories = set(args.categories.split(",")) if args.categories else None
    ids_filter = set(args.ids.split(",")) if args.ids else None

    items = build_judge_items(prompts, transcripts, categories=categories, ids_filter=ids_filter, only_with_rubric=args.only_rubric)
    tasks = build_blind_tasks(items, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps({"blind_id": task["blind_id"], "prompt": task["prompt"]}, ensure_ascii=False) + "\n")

    key_path = args.key or args.out.with_suffix(".key.json")
    key_payload = {
        "seed": args.seed,
        "prompts_file": str(args.prompts),
        "model_recommended": args.model,
        "systems": [name for name, _ in named],
        "items": [{k: v for k, v in it.items() if k != "turns"} for it in items],
        "tasks": [{"blind_id": t["blind_id"], "item_index": t["item_index"], "kind": t["kind"]} for t in tasks],
    }
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(tasks)} blind prompts ({len(items)} system-item pairs) to {args.out} (key: {key_path})")


def run_import_verdicts(args: argparse.Namespace) -> None:
    if not args.verdicts or not args.key:
        raise SystemExit("--verdicts and --key are required for --backend import-verdicts")
    key_data = json.loads(args.key.read_text(encoding="utf-8"))
    items = key_data["items"]
    tasks = key_data["tasks"]

    raw_by_blind_id: dict[str, str] = {}
    for lineno, raw in enumerate(args.verdicts.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        bid = obj.get("blind_id")
        if not isinstance(bid, str):
            raise SystemExit(f"Missing 'blind_id' on line {lineno} of {args.verdicts}")
        val = None
        for k in ("response", "verdict", "output", "text", "answer"):
            if k in obj and obj[k] is not None:
                val = str(obj[k])
                break
        if val is None:
            raise SystemExit(f"Missing verdict text on line {lineno} of {args.verdicts}")
        raw_by_blind_id[bid] = val

    rows = assemble_rows(items, tasks, raw_by_blind_id)
    summary = compute_totals(rows)
    payload = {
        "backend": "import-verdicts",
        "model": args.model or key_data.get("model_recommended"),
        "seed": key_data.get("seed", 0),
        "verdicts_file": str(args.verdicts),
        "key_file": str(args.key),
        "totals": summary,
        "items": rows,
    }
    write_verdict_outputs(args, payload)


def run_live_judge(args: argparse.Namespace) -> None:
    if not args.transcripts:
        raise SystemExit(f"--transcripts is required for --backend {args.backend}")
    prompts = load_prompts(args.prompts)
    named = parse_named_transcripts(args.transcripts)
    transcripts = {name: load_transcript(name, p) for name, p in named}
    categories = set(args.categories.split(",")) if args.categories else None
    ids_filter = set(args.ids.split(",")) if args.ids else None

    items = build_judge_items(prompts, transcripts, categories=categories, ids_filter=ids_filter, only_with_rubric=args.only_rubric)
    tasks = build_blind_tasks(items, args.seed)

    ask = make_vllm_ask(args) if args.backend == "vllm" else make_http_ask(args)
    answers = ask([t["prompt"] for t in tasks])
    if len(answers) != len(tasks):
        raise RuntimeError(f"Judge backend returned {len(answers)} answers for {len(tasks)} prompts")

    raw_by_blind_id = {t["blind_id"]: a for t, a in zip(tasks, answers)}
    rows = assemble_rows(items, tasks, raw_by_blind_id)
    summary = compute_totals(rows)
    payload = {
        "backend": args.backend,
        "model": args.model,
        "revision": args.revision,
        "seed": args.seed,
        "totals": summary,
        "items": rows,
    }
    write_verdict_outputs(args, payload)


def write_verdict_outputs(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(format_markdown_summary(payload), encoding="utf-8")
    print(format_table(payload["totals"]))


def main() -> None:
    p = argparse.ArgumentParser(description="Blind rubric + sensibleness judge for Franok V2 evaluations.")
    p.add_argument("--backend", choices=("vllm", "export-prompts", "import-verdicts", "http"), default="vllm")
    p.add_argument("--prompts", type=Path, default=Path("eval/v2/prompts.jsonl"))
    p.add_argument("--transcripts", nargs="+", default=None, metavar="NAME=PATH")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=None)
    p.add_argument("--quantization", default=None)
    p.add_argument("--gpu-util", type=float, default=0.9)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--base-url", default=None, help="OpenAI-compatible base URL for --backend http")
    p.add_argument("--http-timeout", type=float, default=60.0)
    p.add_argument("--verdicts", type=Path, default=None, help="Scored verdicts JSONL for --backend import-verdicts")
    p.add_argument("--key", type=Path, default=None, help="Unblinding key JSON path (export-prompts output / import-verdicts input)")
    p.add_argument("--categories", default=None, help="Optional comma-separated category filter")
    p.add_argument("--ids", default=None, help="Optional comma-separated prompt ID filter")
    p.add_argument("--only-rubric", action="store_true", help="Only judge prompts that have a non-empty rubric")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--summary", type=Path, default=None)
    args = p.parse_args()

    if args.backend == "export-prompts":
        run_export_prompts(args)
    elif args.backend == "import-verdicts":
        run_import_verdicts(args)
    else:
        run_live_judge(args)


if __name__ == "__main__":
    main()
