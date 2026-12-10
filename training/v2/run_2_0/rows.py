#!/usr/bin/env python3
"""Prepare Round 2 Franok V2 datasets on the Colab L4 VM (Stage 1.5 CPT + crisp Round 2 SFT).

Row and corpus builder used for the 2.0.0 run, compatible with `training.v2.train` and `training.v2.sft`
without modifying tracked repository files.

Usage:
  python training/v2/run_2_0/rows.py --smoke
  python training/v2/run_2_0/rows.py cpt --out DIR --replay-dir /content/v2/cpt --tokenizer PATH
  python training/v2/run_2_0/rows.py sft --variant {general,logic} --out DIR --tokenizer PATH \
      --teacher FILE [FILE...] --logic FILE [--cache DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
import tempfile
import time
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from tokenizers import Tokenizer

from training.fifth.filter import language_ok, load_tests
from training.seventh.synth import calculate, marked
from training.sixth.prepare import DEFAULT, text_hash
from training.sixth.sft import HeldoutIndex, rejection
from training.sixth.sources import atomic_json
from training.sixth.tokenizer import BOS, END, LANG_ID, verify as verify_tokenizer
from training.v2 import labels as v2_labels
from training.v2 import sources as v2_sources
from training.v2.sft import (
    MAKERS,
    NEGATIVES,
    NO_TESTS,
    SEQ,
    Conversation,
    Encoded,
    EvalGuard,
    Rejected,
    Turn,
    check_conversation,
    decision_rows,
    encode,
    fingerprint,
    language_shares,
    nest,
    old_test_hit,
    read_jsonl,
    system_for,
    write_split,
)
from training.v2.teacher import TOPIC_STOP, EvalIndex, load_eval, normalise, stem

# ---------------------------------------------------------------------------
# Constants & defaults
# ---------------------------------------------------------------------------

ENCODE_BATCH = 256
FLUSH_TOKENS = 2_000_000
DEFAULT_CPT_BUDGET = 160_000_000
DEFAULT_CPT_VAL_TOKENS = 64_000
CPT_CAP_MULT = 1.15
CPT_VAL_BPS = 200  # 2% deterministic hash holdout until val_target is reached

# New CPT sources (sum = 0.80) + Replay CPT sources (sum = 0.20) = 1.00
CPT_NEW_WEIGHTS: dict[str, tuple[float, str, bool]] = {
    # name: (weight, lang, make_val_shard)
    "wiki-simple": (0.24, "en", True),
    "wiki-en-leads": (0.14, "en", False),
    "wiki-tr-leads": (0.12, "tr", False),
    "science-qa-cpt": (0.14, "en", True),
    "code-short-cpt": (0.16, "en", True),
}
CPT_REPLAY_WEIGHTS: dict[str, float] = {
    "fineweb-edu": 0.04,
    "cosmopedia": 0.04,
    "finemath": 0.04,
    "fineweb-tr": 0.04,
    "smol-smoltalk": 0.02,
    "marul": 0.02,
}

# Round 2 SFT defaults per variant
SFT_PUBLIC_BUDGET = {"general": 12_000_000, "logic": 14_000_000}
SFT_TEACHER_REPEAT = {"general": 3, "logic": 2}
SFT_DECISION_SCALE = {"general": 1.0, "logic": 0.5}
SFT_LOGIC_CAP = {"general": 4_000, "logic": 24_000}
SFT_EN_QA_CAP = {"general": 12_000, "logic": 8_000}
SFT_TR_QA_CAP = {"general": 8_000, "logic": 4_000}
SFT_CODE_CAP = {"general": 10_000, "logic": 8_000}
SFT_EXTRA_TIMER = 150
SFT_EXTRA_COMPUTE = 150

# Regexes for text hygiene
_WS_RUN = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9\"“'(\[])")
_WIKI_EN_SKIP_TITLE = re.compile(
    r"^(?:list|lists|index|outline|timeline|glossary|category|template)\s+of\b|\(disambiguation\)",
    re.I,
)
_WIKI_EN_SKIP_LEAD = re.compile(
    r"\b(?:may refer to|can refer to|most commonly refers to|is a list of|are lists of)\b",
    re.I,
)
_WIKI_TR_SKIP_TITLE = re.compile(
    r"\(anlam ayrımı\)|\blistesi$|^liste:|^kategori:|^şablon:",
    re.I,
)
_WIKI_TR_SKIP_LEAD = re.compile(
    r"şu anlamlara gelebilir|anlamına gelebilir|anlam ayrımı|bir listesidir",
    re.I,
)
_WIKI_TR_BIO = re.compile(
    r"\(\s*(?:d\.|doğumu|ö\.|\d{1,2}\s+\w+\s+\d{4}\s*[-–])|doğumlu\b|doğmuştur\b",
    re.I,
)
_WIKI_DATE_ONLY = re.compile(r"^\d{1,4}(?:\s+(?:MÖ|MS|Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık))?$")
_PY_JS_HINT = re.compile(
    r"\b(?:python|javascript|js|node\.?js|def\s+\w+\(|import\s+\w+|function\s+\w+\(|const\s+\w+\s*=|let\s+\w+\s*=|console\.log|print\()\b",
    re.I,
)
_OTHER_LANG_HINT = re.compile(
    r"\b(?:java\b(?!script)|c\+\+|c#|golang|\brust\b|\bphp\b|\bruby\b|\bswift\b|\bkotlin\b|\bsql\b|\bmysql\b|\bbash\b|powershell|public\s+static\s+void\s+main|#include\s*<|SELECT\s+.+\s+FROM\b)",
    re.I,
)
_FENCED_BLOCK = re.compile(r"```([a-zA-Z0-9_+-]*)\n", re.M)
_CODE_AI_NOISE = re.compile(r"</?(?:think|analysis)>", re.I)


# ---------------------------------------------------------------------------
# Contamination guard (EvalGuard + EvalIndex 8-gram + topic_overlap + reverse stem)
# ---------------------------------------------------------------------------


def _content_stems(text: str) -> list[str]:
    return [stem(w) for w in normalise(text).split() if len(w) > 1 and w not in TOPIC_STOP]


class ContaminationGuard:
    """Unified anti-contamination filter combining EvalGuard and EvalIndex.

    Blocks:
      1. EvalGuard exact, >=4-word contained prompt/reference, and >=50% 8-gram overlap
      2. EvalIndex exact normalized match and ANY shared 8-gram
      3. EvalIndex.topic_overlap (when candidate topic/prompt content stems all appear in an eval prompt)
      4. Reverse stem containment (when all >=4 content stems of an eval prompt appear in the candidate)
    """

    def __init__(self, eval_index: EvalIndex, eval_guard: EvalGuard | None):
        self.eval_index = eval_index
        self.eval_guard = eval_guard
        self._reverse_by_anchor: dict[str, list[frozenset[str]]] = defaultdict(list)
        for ws in eval_index.words:
            stems = frozenset(stem(w) for w in ws if len(w) > 1 and w not in TOPIC_STOP)
            if len(stems) >= 4:
                anchor = max(stems, key=lambda s: (len(s), s))
                self._reverse_by_anchor[anchor].append(stems)

    @classmethod
    def from_file(cls, path: Path) -> ContaminationGuard:
        eval_index = load_eval(path)
        eval_guard = EvalGuard.from_file(path)
        return cls(eval_index, eval_guard)

    def _reverse_hit(self, text: str) -> bool:
        if not self._reverse_by_anchor:
            return False
        stems = frozenset(_content_stems(text))
        if len(stems) < 4:
            return False
        for s in stems:
            bucket = self._reverse_by_anchor.get(s)
            if bucket and any(es <= stems for es in bucket):
                return True
        return False

    def check_text(self, text: str, topic: str | None = None) -> str | None:
        """Return rejection reason if text (or its explicit topic) overlaps eval prompts, else None."""
        if not text:
            return None
        if self.eval_guard is not None and self.eval_guard.matches(text):
            return "eval_guard"
        if reason := self.eval_index.contaminated(text):
            return reason
        if topic:
            topic_stems = _content_stems(topic)
            if (len(topic_stems) >= 2 or (len(topic_stems) == 1 and len(topic_stems[0]) >= 4)):
                if reason := self.eval_index.topic_overlap({"topic": topic}):
                    return reason
        text_stems = _content_stems(text)
        if len(text_stems) >= 2:
            if reason := self.eval_index.topic_overlap({"topic": text}):
                return reason
        if self._reverse_hit(text):
            return "eval_rev_topic"
        return None

    def check_conversation(self, conv: Conversation, topic: str | None = None) -> str | None:
        """Check every user turn of a conversation (plus optional curated topic)."""
        for i, turn in enumerate(conv.turns):
            reason = self.check_text(turn.user, topic=topic if i == 0 else None)
            if reason:
                return reason
        return None


# ---------------------------------------------------------------------------
# Text cleaning & formatting helpers (pure functions)
# ---------------------------------------------------------------------------


def clean_ws(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS_RUN.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def first_sentences(text: str, max_sentences: int = 2, max_chars: int = 500) -> str:
    text = clean_ws(text).replace("\n", " ")
    text = _WS_RUN.sub(" ", text).strip()
    if not text:
        return ""
    parts = _SENTENCE_SPLIT.split(text)
    chosen: list[str] = []
    total = 0
    for s in parts:
        s = s.strip()
        if not s:
            continue
        added = len(s) + (1 if chosen else 0)
        if chosen and (len(chosen) >= max_sentences or total + added > max_chars):
            break
        if not chosen and len(s) > max_chars:
            return ""
        chosen.append(s)
        total += added
    out = " ".join(chosen).strip()
    if out and out[-1] not in ".!?":
        out += "."
    return out


def extract_wiki_lead(
    title: str,
    text: str,
    lang: str,
    min_chars: int,
    max_chars: int,
    max_paragraphs: int = 2,
) -> str | None:
    """Return 'Title\\n\\nPara1[\\n\\nPara2]' within [min_chars, max_chars], skipping stubs/lists/disambig."""
    title = clean_ws(title)
    if not title or not text:
        return None
    if lang == "en" and _WIKI_EN_SKIP_TITLE.search(title):
        return None
    if lang == "tr" and _WIKI_TR_SKIP_TITLE.search(title):
        return None
    raw_paras = [clean_ws(p) for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n"))]
    paras = [p for p in raw_paras if len(p) >= 40 and not p.startswith(("==", "|", "{|", "* "))]
    if not paras:
        return None
    lead0 = paras[0]
    if lang == "en" and _WIKI_EN_SKIP_LEAD.search(lead0):
        return None
    if lang == "tr" and _WIKI_TR_SKIP_LEAD.search(lead0):
        return None
    picked = paras[:max_paragraphs]
    doc = f"{title}\n\n" + "\n\n".join(picked)
    if len(doc) > max_chars and len(picked) > 1:
        doc = f"{title}\n\n{picked[0]}"
    if not (min_chars <= len(doc) <= max_chars):
        return None
    return doc


def extract_wiki_simple_article(title: str, text: str, min_chars: int = 150, max_chars: int = 3000) -> str | None:
    title = clean_ws(title)
    body = clean_ws(text)
    if not title or not body:
        return None
    if _WIKI_EN_SKIP_TITLE.search(title) or _WIKI_EN_SKIP_LEAD.search(body[:300]):
        return None
    doc = f"{title}\n\n{body}"
    if not (min_chars <= len(doc) <= max_chars):
        return None
    return doc


def extract_mc_answer(choices: Any, answer_key: Any) -> str | None:
    """Resolve ARC / OpenBookQA answerKey to its exact choice text."""
    if not isinstance(choices, dict) or answer_key is None:
        return None
    key = str(answer_key).strip()
    labels = [str(x).strip() for x in (choices.get("label") or ())]
    texts = [str(x).strip() for x in (choices.get("text") or ())]
    if not texts:
        return None
    if key in labels:
        idx = labels.index(key)
        return texts[idx] if 0 <= idx < len(texts) and texts[idx] else None
    if len(key) == 1 and key.upper() in "ABCDE":
        idx = ord(key.upper()) - ord("A")
        return texts[idx] if 0 <= idx < len(texts) and texts[idx] else None
    if key.isdigit():
        idx = int(key) - 1
        return texts[idx] if 0 <= idx < len(texts) and texts[idx] else None
    return None


def normalize_sentence_answer(answer: str) -> str:
    ans = clean_ws(answer)
    if not ans:
        return ""
    if ans[-1] not in ".!?":
        ans += "."
    return ans


def ensure_fenced_code(code: str, lang_tag: str = "python") -> str:
    code = code.strip()
    if not code:
        return ""
    if "```" in code:
        return code
    return f"```{lang_tag}\n{code}\n```"


def detect_py_js_lang(prompt: str, output: str, explicit_lang: str | None = None) -> str | None:
    """Return 'python' or 'javascript' if the item is clearly Python/JS, else None."""
    if explicit_lang:
        low = explicit_lang.strip().lower()
        if low in ("python", "py", "python3"):
            return "python"
        if low in ("javascript", "js", "ecmascript", "node", "nodejs"):
            return "javascript"
        return None
    fences = [m.group(1).strip().lower() for m in _FENCED_BLOCK.finditer(output)]
    for f in fences:
        if f in ("python", "py", "python3"):
            return "python"
        if f in ("javascript", "js"):
            return "javascript"
        if f:
            return None
    combined = f"{prompt}\n{output}"
    if _OTHER_LANG_HINT.search(combined):
        return None
    if not _PY_JS_HINT.search(combined):
        return None
    low = combined.lower()
    if any(k in low for k in ("javascript", "node.js", "console.log", "function ", "const ", "=>")):
        return "javascript"
    return "python"


def make_tr_wiki_qa(title: str, text: str) -> tuple[str, str, str] | None:
    """Build (user_question, concise_reply, topic) from a Turkish Wikipedia lead paragraph."""
    title = clean_ws(title)
    if not title or not text or len(title) < 2 or len(title) > 80:
        return None
    if _WIKI_TR_SKIP_TITLE.search(title) or _WIKI_DATE_ONLY.match(title) or "(" in title:
        return None
    raw_paras = [clean_ws(p) for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n"))]
    paras = [p for p in raw_paras if len(p) >= 60 and not p.startswith(("==", "|", "{|", "* "))]
    if not paras:
        return None
    lead = paras[0]
    if _WIKI_TR_SKIP_LEAD.search(lead):
        return None
    reply = first_sentences(lead, max_sentences=2, max_chars=480)
    if not reply or len(reply) < 40:
        return None
    is_bio = bool(_WIKI_TR_BIO.search(lead[:180]))
    h = int(hashlib.blake2b(title.encode("utf-8"), digest_size=4).hexdigest(), 16)
    if is_bio:
        templates = (
            f"{title} kimdir?",
            f"{title} hakkında kısaca bilgi ver.",
            f"{title} ile ilgili kısa bilgi verir misin?",
        )
    else:
        templates = (
            f"{title} nedir?",
            f"{title} hakkında kısaca bilgi ver.",
            f"{title} ile ilgili kısa bilgi verir misin?",
        )
    return templates[h % len(templates)], reply, title


# ---------------------------------------------------------------------------
# Streaming helpers (lazy HuggingFace datasets import, retry, round-robin)
# ---------------------------------------------------------------------------


def _load_hf_stream(
    repo: str,
    config: str | None = None,
    split: str = "train",
    cache_dir: Path | None = None,
    retries: int = 3,
) -> Iterator[dict[str, Any]]:
    """Stream rows from HuggingFace Hub with retries; never downloads full corpus into RAM."""
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            ds = load_dataset(repo, config, **kwargs) if config is not None else load_dataset(repo, **kwargs)
            return iter(ds)
        except Exception as err:
            last_err = err
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to stream {repo} ({config}/{split}): {last_err}") from last_err


def _safe_stream(
    name: str,
    factory: Callable[[], Iterable[Any]],
    counts: Counter,
) -> Iterator[Any]:
    """Iterate a dataset stream safely, counting and skipping single bad rows or unavailable streams."""
    try:
        iterator = iter(factory())
    except Exception as err:
        counts[name, "stream_error"] += 1
        print(f"warning: skipping stream {name}: {err}", file=sys.stderr, flush=True)
        return
    while True:
        try:
            row = next(iterator)
        except StopIteration:
            return
        except Exception as err:
            counts[name, "dropped_stream_row_error"] += 1
            if counts[name, "dropped_stream_row_error"] <= 5:
                print(f"warning: {name} row error: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
            if counts[name, "dropped_stream_row_error"] >= 50:
                print(f"warning: aborting {name} after 50 consecutive/total row errors", file=sys.stderr, flush=True)
                return
            continue
        yield row


def round_robin(iterables: Sequence[Iterable[Any]]) -> Iterator[Any]:
    """Yield items evenly across sub-iterators until all are exhausted."""
    active = [iter(it) for it in iterables]
    while active:
        nxt: list[Iterator[Any]] = []
        for it in active:
            try:
                yield next(it)
                nxt.append(it)
            except StopIteration:
                continue
        active = nxt


# ---------------------------------------------------------------------------
# CPT HF source iterators -> yield (doc_text, optional_topic)
# ---------------------------------------------------------------------------


def cpt_wiki_simple_docs(cache_dir: Path | None, counts: Counter) -> Iterator[tuple[str, str | None]]:
    for row in _safe_stream(
        "wiki-simple",
        lambda: _load_hf_stream("wikimedia/wikipedia", "20231101.simple", "train", cache_dir),
        counts,
    ):
        try:
            title = str(row.get("title") or "")
            text = str(row.get("text") or "")
            doc = extract_wiki_simple_article(title, text, min_chars=150, max_chars=3000)
            if doc:
                yield doc, title
        except Exception:
            counts["wiki-simple", "dropped_malformed"] += 1


def cpt_wiki_leads_docs(
    name: str,
    config: str,
    lang: str,
    min_chars: int,
    max_chars: int,
    cache_dir: Path | None,
    counts: Counter,
) -> Iterator[tuple[str, str | None]]:
    for row in _safe_stream(
        name,
        lambda: _load_hf_stream("wikimedia/wikipedia", config, "train", cache_dir),
        counts,
    ):
        try:
            title = str(row.get("title") or "")
            text = str(row.get("text") or "")
            doc = extract_wiki_lead(title, text, lang, min_chars=min_chars, max_chars=max_chars, max_paragraphs=2)
            if doc:
                yield doc, title
        except Exception:
            counts[name, "dropped_malformed"] += 1


def cpt_science_qa_docs(cache_dir: Path | None, counts: Counter) -> Iterator[tuple[str, str | None]]:
    def _sciq() -> Iterator[tuple[str, str | None]]:
        for row in _safe_stream("science-qa/sciq", lambda: _load_hf_stream("allenai/sciq", None, "train", cache_dir), counts):
            try:
                q = clean_ws(str(row.get("question") or ""))
                a = clean_ws(str(row.get("correct_answer") or ""))
                sup = clean_ws(str(row.get("support") or ""))
                if not q or not a:
                    continue
                doc = f"Question: {q}\nAnswer: {a}" + (f"\nExplanation: {sup}" if sup else "")
                if len(doc) <= 2400:
                    yield doc, q
            except Exception:
                counts["science-qa/sciq", "dropped_malformed"] += 1

    def _arc(cfg: str) -> Iterator[tuple[str, str | None]]:
        tag = f"science-qa/{cfg}"
        for row in _safe_stream(tag, lambda: _load_hf_stream("allenai/ai2_arc", cfg, "train", cache_dir), counts):
            try:
                q = clean_ws(str(row.get("question") or ""))
                ans = extract_mc_answer(row.get("choices"), row.get("answerKey"))
                if q and ans:
                    yield f"Question: {q}\nAnswer: {ans}", q
            except Exception:
                counts[tag, "dropped_malformed"] += 1

    def _openbookqa() -> Iterator[tuple[str, str | None]]:
        for row in _safe_stream(
            "science-qa/openbookqa",
            lambda: _load_hf_stream("allenai/openbookqa", "main", "train", cache_dir),
            counts,
        ):
            try:
                q = clean_ws(str(row.get("question_stem") or ""))
                ans = extract_mc_answer(row.get("choices"), row.get("answerKey"))
                if q and ans:
                    yield f"Question: {q}\nAnswer: {ans}", q
            except Exception:
                counts["science-qa/openbookqa", "dropped_malformed"] += 1

    def _trivia() -> Iterator[tuple[str, str | None]]:
        for row in _safe_stream(
            "science-qa/trivia_qa",
            lambda: _load_hf_stream("mandarjoshi/trivia_qa", "rc.nocontext", "train", cache_dir),
            counts,
        ):
            try:
                q = clean_ws(str(row.get("question") or ""))
                ans_obj = row.get("answer")
                ans = clean_ws(str(ans_obj.get("value") if isinstance(ans_obj, dict) else (ans_obj or "")))
                if q and ans and len(q) <= 400 and len(ans) <= 200:
                    yield f"Question: {q}\nAnswer: {ans}", q
            except Exception:
                counts["science-qa/trivia_qa", "dropped_malformed"] += 1

    yield from round_robin([_sciq(), _arc("ARC-Easy"), _arc("ARC-Challenge"), _openbookqa(), _trivia()])


def cpt_code_short_docs(cache_dir: Path | None, counts: Counter) -> Iterator[tuple[str, str | None]]:
    def _mbpp() -> Iterator[tuple[str, str | None]]:
        # STRICTLY train + prompt ONLY — NEVER test/validation!
        for split in ("train", "prompt"):
            tag = f"code-short/mbpp-{split}"
            for row in _safe_stream(
                tag,
                lambda s=split: _load_hf_stream("google-research-datasets/mbpp", "full", s, cache_dir),
                counts,
            ):
                try:
                    prompt = clean_ws(str(row.get("text") or row.get("prompt") or ""))
                    code = str(row.get("code") or "").strip()
                    if prompt and code and len(prompt) + len(code) <= 1800:
                        yield f"Task: {prompt}\n\n```python\n{code}\n```", prompt
                except Exception:
                    counts[tag, "dropped_malformed"] += 1

    def _codealpaca() -> Iterator[tuple[str, str | None]]:
        for row in _safe_stream(
            "code-short/codealpaca",
            lambda: _load_hf_stream("sahil2801/CodeAlpaca-20k", None, "train", cache_dir),
            counts,
        ):
            try:
                inst = clean_ws(str(row.get("instruction") or ""))
                inp = clean_ws(str(row.get("input") or ""))
                out = str(row.get("output") or "").strip()
                prompt = f"{inst}\n{inp}" if inp else inst
                if not prompt or not out or len(prompt) > 1600 or len(out) > 1600:
                    continue
                if _CODE_AI_NOISE.search(out):
                    continue
                yield f"Task: {prompt}\n\n{out}", inst
            except Exception:
                counts["code-short/codealpaca", "dropped_malformed"] += 1

    def _py_alpaca() -> Iterator[tuple[str, str | None]]:
        for row in _safe_stream(
            "code-short/python-alpaca",
            lambda: _load_hf_stream("iamtarun/python_code_instructions_18k_alpaca", None, "train", cache_dir),
            counts,
        ):
            try:
                inst = clean_ws(str(row.get("instruction") or ""))
                inp = clean_ws(str(row.get("input") or ""))
                out = str(row.get("output") or "").strip()
                prompt = f"{inst}\n{inp}" if inp else inst
                if not prompt or not out or len(prompt) > 1600 or len(out) > 1600:
                    continue
                if _CODE_AI_NOISE.search(out):
                    continue
                yield f"Task: {prompt}\n\n{ensure_fenced_code(out, 'python')}", inst
            except Exception:
                counts["code-short/python-alpaca", "dropped_malformed"] += 1

    def _magicoder() -> Iterator[tuple[str, str | None]]:
        for row in _safe_stream(
            "code-short/magicoder",
            lambda: _load_hf_stream("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", cache_dir),
            counts,
        ):
            try:
                raw_lang = row.get("lang")
                prompt = clean_ws(str(row.get("problem") or row.get("instruction") or ""))
                sol = str(row.get("solution") or row.get("response") or "").strip()
                if not prompt or not sol or len(prompt) > 1600 or len(sol) > 1600:
                    continue
                lang = detect_py_js_lang(prompt, sol, str(raw_lang) if raw_lang is not None else None)
                if lang is None or _CODE_AI_NOISE.search(sol):
                    continue
                yield f"Task: {prompt}\n\n{sol}", prompt
            except Exception:
                counts["code-short/magicoder", "dropped_malformed"] += 1

    yield from round_robin([_mbpp(), _codealpaca(), _py_alpaca(), _magicoder()])


# ---------------------------------------------------------------------------
# Subcommand 1: CPT dataset builder
# ---------------------------------------------------------------------------


@dataclass
class CptShardResult:
    name: str
    lang: str
    weight: float
    train_path: str
    train_tokens: int
    train_docs: int
    val_path: str | None
    val_tokens: int
    val_docs: int
    val_bytes: int
    eval_drops: int
    dup_drops: int


def write_cpt_shard(
    name: str,
    lang: str,
    weight: float,
    docs: Iterable[tuple[str, str | None]],
    tok: Tokenizer,
    out_dir: Path,
    train_cap: int,
    val_target: int,
    guard: ContaminationGuard | None,
    counts: Counter,
) -> CptShardResult:
    """Stream, filter, deduplicate, batch-encode and write uint16 train[/val] shards."""
    train_file = out_dir / f"train-{name}.bin"
    val_file = out_dir / f"val-{name}.bin" if val_target > 0 else None
    seen: set[bytes] = set()
    train_buf = array("H")
    val_buf = array("H")
    train_tokens = val_tokens = train_docs = val_docs = val_bytes = 0
    eval_drops = dup_drops = 0
    lang_id = LANG_ID[lang]
    val_bps = (
        min(5_000, max(CPT_VAL_BPS, math.ceil(val_target * 10_000 / max(1, train_cap) * 1.5)))
        if val_target > 0
        else 0
    )

    def flush_buf(buf: array, fh) -> int:
        if not buf:
            return 0
        n = len(buf)
        fh.write(np.asarray(buf, dtype="<u2").tobytes())
        del buf[:]
        return n

    batch_texts: list[str] = []
    batch_splits: list[int] = []
    batch_bytes: list[int] = []

    train_tmp = train_file.with_suffix(".bin.part")
    val_tmp = val_file.with_suffix(".bin.part") if val_file is not None else None

    with train_tmp.open("wb") as tfh:
        vfh = val_tmp.open("wb") if val_tmp is not None else None
        try:
            def process_batch() -> bool:
                nonlocal train_tokens, val_tokens, train_docs, val_docs, val_bytes
                if not batch_texts:
                    return False
                encoded = tok.encode_batch_fast(batch_texts, add_special_tokens=False)
                for split, enc, nbytes in zip(batch_splits, encoded, batch_bytes, strict=True):
                    seq_ids = [BOS, lang_id, *enc.ids, END]
                    if split == 1 and vfh is not None:
                        if val_tokens + len(val_buf) < val_target:
                            val_buf.extend(seq_ids)
                            val_docs += 1
                            val_bytes += nbytes
                    else:
                        if train_tokens + len(train_buf) < train_cap:
                            train_buf.extend(seq_ids)
                            train_docs += 1
                batch_texts.clear()
                batch_splits.clear()
                batch_bytes.clear()
                if len(train_buf) >= FLUSH_TOKENS:
                    train_tokens += flush_buf(train_buf, tfh)
                if vfh is not None and len(val_buf) >= FLUSH_TOKENS:
                    val_tokens += flush_buf(val_buf, vfh)
                train_done = (train_tokens + len(train_buf)) >= train_cap
                val_done = (vfh is None) or ((val_tokens + len(val_buf)) >= val_target)
                return train_done and val_done

            for doc, topic in docs:
                counts[name, "input"] += 1
                if guard is not None:
                    reason = guard.check_text(doc, topic=topic)
                    if reason is not None:
                        eval_drops += 1
                        counts[name, f"dropped_{reason}"] += 1
                        continue
                digest = text_hash(doc)
                if digest in seen:
                    dup_drops += 1
                    counts[name, "dropped_duplicate"] += 1
                    continue
                seen.add(digest)
                is_val = int(
                    val_target > 0
                    and (val_tokens + len(val_buf)) < val_target
                    and (int.from_bytes(digest[:8], "little") % 10_000) < val_bps
                )
                if is_val == 0 and (train_tokens + len(train_buf)) >= train_cap:
                    if val_target == 0 or (val_tokens + len(val_buf)) >= val_target:
                        break
                    continue
                batch_texts.append(doc)
                batch_splits.append(is_val)
                batch_bytes.append(len(doc.encode("utf-8")))
                if len(batch_texts) >= ENCODE_BATCH:
                    if process_batch():
                        break

            process_batch()
            train_tokens += flush_buf(train_buf, tfh)
            if vfh is not None:
                val_tokens += flush_buf(val_buf, vfh)
        finally:
            if vfh is not None:
                vfh.close()

    train_tmp.replace(train_file)
    final_val_path: str | None = None
    if val_tmp is not None and val_file is not None:
        if val_tokens >= SEQ + 1:
            val_tmp.replace(val_file)
            final_val_path = val_file.name
        else:
            val_tmp.unlink(missing_ok=True)
            if val_tokens > 0:
                print(
                    f"warning: val-{name}.bin had only {val_tokens} tokens (< {SEQ + 1}); omitted from manifest",
                    file=sys.stderr,
                    flush=True,
                )
            val_tokens = 0
            val_docs = 0
            val_bytes = 0

    counts[name, "train_tokens"] = train_tokens
    counts[name, "val_tokens"] = val_tokens
    return CptShardResult(
        name=name,
        lang=lang,
        weight=weight,
        train_path=train_file.name,
        train_tokens=train_tokens,
        train_docs=train_docs,
        val_path=final_val_path,
        val_tokens=val_tokens,
        val_docs=val_docs,
        val_bytes=val_bytes,
        eval_drops=eval_drops,
        dup_drops=dup_drops,
    )


def _symlink_force(link: Path, target: Path) -> None:
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target.resolve())


def _copy_and_verify_tokenizer(tokenizer_path: Path, out_dir: Path) -> tuple[Tokenizer, str]:
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    tok = Tokenizer.from_file(str(tokenizer_path))
    verify_tokenizer(tok)
    dest = out_dir / "tokenizer.json"
    if tokenizer_path.resolve() != dest.resolve():
        tmp = dest.with_suffix(".json.part")
        shutil.copyfile(tokenizer_path, tmp)
        tmp.replace(dest)
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    return tok, sha


def run_cpt(
    out_dir: Path,
    replay_dir: Path | None,
    tokenizer_path: Path,
    budget_tokens: int = DEFAULT_CPT_BUDGET,
    eval_prompts: Path | None = Path("eval/v2/prompts.jsonl"),
    val_tokens: int = DEFAULT_CPT_VAL_TOKENS,
    cache_dir: Path | None = None,
    source_overrides: dict[str, Callable[[], Iterable[tuple[str, str | None]]]] | None = None,
) -> dict[str, Any]:
    """Build Stage 1.5 CPT corpus + manifest.json consumable by `training.v2.train --cpt`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, tok_sha = _copy_and_verify_tokenizer(tokenizer_path, out_dir)
    guard = ContaminationGuard.from_file(eval_prompts) if eval_prompts and eval_prompts.is_file() else None
    if eval_prompts and guard is None:
        raise FileNotFoundError(f"Missing eval prompts file: {eval_prompts}")

    counts: Counter = Counter()
    default_builders: dict[str, Callable[[], Iterable[tuple[str, str | None]]]] = {
        "wiki-simple": lambda: cpt_wiki_simple_docs(cache_dir, counts),
        "wiki-en-leads": lambda: cpt_wiki_leads_docs("wiki-en-leads", "20231101.en", "en", 180, 1400, cache_dir, counts),
        "wiki-tr-leads": lambda: cpt_wiki_leads_docs("wiki-tr-leads", "20231101.tr", "tr", 160, 1400, cache_dir, counts),
        "science-qa-cpt": lambda: cpt_science_qa_docs(cache_dir, counts),
        "code-short-cpt": lambda: cpt_code_short_docs(cache_dir, counts),
    }
    builders = source_overrides if source_overrides is not None else default_builders

    train_entries: list[dict[str, Any]] = []
    val_entries: list[dict[str, Any]] = []
    eval_drop_summary: dict[str, int] = {}
    results: list[CptShardResult] = []

    for name, (weight, lang, make_val) in CPT_NEW_WEIGHTS.items():
        if name not in builders:
            continue
        cap = math.ceil(CPT_CAP_MULT * weight * budget_tokens)
        vt = val_tokens if make_val else 0
        t0 = time.monotonic()
        res = write_cpt_shard(name, lang, weight, builders[name](), tok, out_dir, cap, vt, guard, counts)
        results.append(res)
        eval_drop_summary[name] = res.eval_drops
        if res.train_tokens >= SEQ + 1:
            train_entries.append(dict(name=name, path=res.train_path, weight=weight, tokens=res.train_tokens))
        else:
            print(f"warning: {name} produced {res.train_tokens} train tokens (< {SEQ + 1}); omitted", file=sys.stderr, flush=True)
        if res.val_path is not None:
            val_entries.append(dict(name=name, path=res.val_path, tokens=res.val_tokens, bytes=res.val_bytes))
        print(
            f"[cpt] {name}: train={res.train_tokens:,} ({res.train_docs:,} docs, cap={cap:,}) "
            f"val={res.val_tokens:,} eval_drops={res.eval_drops:,} dups={res.dup_drops:,} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    # Link replay train shards (zero downloads)
    replay_train_present: list[str] = []
    replay_val_seen: set[str] = {e["name"] for e in val_entries}
    if replay_dir is not None and replay_dir.is_dir():
        for name, weight in CPT_REPLAY_WEIGHTS.items():
            src = replay_dir / f"train-{name}.bin"
            if not src.is_file():
                print(f"warning: replay train shard missing: {src}", file=sys.stderr, flush=True)
                continue
            tokens = src.stat().st_size // 2
            if tokens < SEQ + 1:
                print(f"warning: replay train shard {src} has < {SEQ + 1} tokens; skipped", file=sys.stderr, flush=True)
                continue
            link = out_dir / src.name
            _symlink_force(link, src)
            train_entries.append(dict(name=name, path=link.name, weight=weight, tokens=tokens, replay=True))
            replay_train_present.append(name)

        # Link replay val shards (preserve metadata from replay manifest.json if present)
        replay_manifest_path = replay_dir / "manifest.json"
        if replay_manifest_path.is_file():
            try:
                rm = json.loads(replay_manifest_path.read_text(encoding="utf-8"))
                for entry in rm.get("val", []):
                    vname = entry.get("name")
                    vrel = entry.get("path")
                    if not vname or not vrel or vname in replay_val_seen:
                        continue
                    vsrc = replay_dir / vrel
                    if not vsrc.is_file():
                        continue
                    vtoks = vsrc.stat().st_size // 2
                    if vtoks < SEQ + 1:
                        continue
                    link = out_dir / f"val-{vname}.bin"
                    _symlink_force(link, vsrc)
                    val_entries.append(
                        dict(name=vname, path=link.name, tokens=vtoks, bytes=int(entry.get("bytes", 0)), replay=True)
                    )
                    replay_val_seen.add(vname)
            except Exception as err:
                print(f"warning: could not parse replay manifest {replay_manifest_path}: {err}", file=sys.stderr, flush=True)

        # Pick up any val-*.bin files in replay_dir not listed in manifest.json
        for vsrc in sorted(replay_dir.glob("val-*.bin")):
            vname = vsrc.stem.removeprefix("val-")
            if vname in replay_val_seen or not vsrc.is_file():
                continue
            vtoks = vsrc.stat().st_size // 2
            if vtoks < SEQ + 1:
                continue
            link = out_dir / vsrc.name
            _symlink_force(link, vsrc)
            val_entries.append(dict(name=vname, path=link.name, tokens=vtoks, bytes=0, replay=True))
            replay_val_seen.add(vname)
    elif replay_dir is not None:
        print(f"warning: --replay-dir {replay_dir} does not exist; building without replay shards", file=sys.stderr, flush=True)

    if not train_entries:
        raise RuntimeError("CPT build produced zero usable training shards")

    total_train = sum(e["tokens"] for e in train_entries)
    total_val = sum(e["tokens"] for e in val_entries)
    total_eval_drops = sum(eval_drop_summary.values())
    manifest = {
        "train": train_entries,
        "val": val_entries,
        "tokenizer_sha256": tok_sha,
        "train_tokens": total_train,
        "val_tokens": total_val,
        "budget_tokens": budget_tokens,
        "ready": bool(train_entries) and all(e["tokens"] >= SEQ + 1 for e in train_entries),
        "complete": True,
        "eval_prompts": str(eval_prompts) if eval_prompts else None,
        "eval_overlap_drops": {**eval_drop_summary, "total": total_eval_drops},
        "replay_dir": str(replay_dir) if replay_dir else None,
        "replay_sources": replay_train_present,
        "per_source": nest(counts),
    }
    atomic_json(out_dir / "manifest.json", manifest)

    # Summary table
    print("\n=== CPT Summary ===", flush=True)
    print(f"{'Source':<20} {'Kind':<7} {'Weight':>7} {'Train Tokens':>14} {'Val Tokens':>12} {'Eval Drops':>11}", flush=True)
    val_by_name = {e["name"]: e["tokens"] for e in val_entries}
    for e in train_entries:
        kind = "replay" if e.get("replay") else "new"
        nm = e["name"]
        print(
            f"{nm:<20} {kind:<7} {e['weight']:>7.3f} {e['tokens']:>14,} {val_by_name.get(nm, 0):>12,} {eval_drop_summary.get(nm, 0):>11,}",
            flush=True,
        )
    extra_vals = [e for e in val_entries if e["name"] not in {x["name"] for x in train_entries}]
    for e in extra_vals:
        print(f"{e['name']:<20} {'val':<7} {'-':>7} {0:>14,} {e['tokens']:>12,} {0:>11,}", flush=True)
    print(f"TOTAL train={total_train:,} | val={total_val:,} | eval_drops={total_eval_drops:,} | sha256={tok_sha[:12]}", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# SFT curated & synthetic stream builders
# ---------------------------------------------------------------------------


def _tok_len(tok: Tokenizer, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)


def sft_curated_en_qa(
    tok: Tokenizer,
    cache_dir: Path | None,
    counts: Counter,
    cap: int,
) -> Iterator[tuple[Conversation, str | None]]:
    """Concise EN factual QA from SciQ, OpenBookQA, ARC-Easy/Challenge, TriviaQA."""

    def _sciq() -> Iterator[tuple[Conversation, str | None]]:
        for row in _safe_stream("curated-en-qa/sciq", lambda: _load_hf_stream("allenai/sciq", None, "train", cache_dir), counts):
            try:
                q = clean_ws(str(row.get("question") or ""))
                ans = clean_ws(str(row.get("correct_answer") or ""))
                sup = clean_ws(str(row.get("support") or ""))
                if not q or not ans:
                    continue
                if sup:
                    short_sup = first_sentences(sup, max_sentences=2, max_chars=450)
                    reply = f"{normalize_sentence_answer(ans)} {short_sup}".strip() if short_sup else normalize_sentence_answer(ans)
                else:
                    reply = normalize_sentence_answer(ans)
                if _tok_len(tok, reply) > 160:
                    reply = normalize_sentence_answer(ans)
                    if _tok_len(tok, reply) > 80:
                        continue
                yield Conversation("curated-en-qa/sciq", "en", (Turn(q, reply),)), q
            except Exception:
                counts["curated-en-qa/sciq", "dropped_malformed"] += 1

    def _openbookqa() -> Iterator[tuple[Conversation, str | None]]:
        for row in _safe_stream(
            "curated-en-qa/openbookqa",
            lambda: _load_hf_stream("allenai/openbookqa", "main", "train", cache_dir),
            counts,
        ):
            try:
                q = clean_ws(str(row.get("question_stem") or ""))
                ans = extract_mc_answer(row.get("choices"), row.get("answerKey"))
                if not q or not ans:
                    continue
                if q[-1] not in ".?!":
                    q += "?"
                reply = normalize_sentence_answer(ans)
                if _tok_len(tok, reply) > 80:
                    continue
                yield Conversation("curated-en-qa/openbookqa", "en", (Turn(q, reply),)), q
            except Exception:
                counts["curated-en-qa/openbookqa", "dropped_malformed"] += 1

    def _arc(cfg: str) -> Iterator[tuple[Conversation, str | None]]:
        tag = f"curated-en-qa/{cfg.lower()}"
        for row in _safe_stream(tag, lambda: _load_hf_stream("allenai/ai2_arc", cfg, "train", cache_dir), counts):
            try:
                q = clean_ws(str(row.get("question") or ""))
                ans = extract_mc_answer(row.get("choices"), row.get("answerKey"))
                if not q or not ans:
                    continue
                reply = normalize_sentence_answer(ans)
                if _tok_len(tok, reply) > 80:
                    continue
                yield Conversation(tag, "en", (Turn(q, reply),)), q
            except Exception:
                counts[tag, "dropped_malformed"] += 1

    def _trivia() -> Iterator[tuple[Conversation, str | None]]:
        for row in _safe_stream(
            "curated-en-qa/trivia_qa",
            lambda: _load_hf_stream("mandarjoshi/trivia_qa", "rc.nocontext", "train", cache_dir),
            counts,
        ):
            try:
                q = clean_ws(str(row.get("question") or ""))
                ans_obj = row.get("answer")
                ans = clean_ws(str(ans_obj.get("value") if isinstance(ans_obj, dict) else (ans_obj or "")))
                if not q or not ans or len(q) > 350:
                    continue
                reply = normalize_sentence_answer(ans)
                if _tok_len(tok, reply) > 80:
                    continue
                yield Conversation("curated-en-qa/trivia_qa", "en", (Turn(q, reply),)), q
            except Exception:
                counts["curated-en-qa/trivia_qa", "dropped_malformed"] += 1

    # Give a generous scan ceiling so we fill `cap` cleanly even after filtering
    yield from islice(
        round_robin([_sciq(), _openbookqa(), _arc("ARC-Easy"), _arc("ARC-Challenge"), _trivia()]),
        cap * 4,
    )


def sft_curated_tr_qa(
    tok: Tokenizer,
    cache_dir: Path | None,
    counts: Counter,
    cap: int,
) -> Iterator[tuple[Conversation, str | None]]:
    """Concise TR factual QA from Turkish Wikipedia leads + Cohere Aya Turkish rows."""

    def _wiki_tr() -> Iterator[tuple[Conversation, str | None]]:
        for row in _safe_stream(
            "curated-tr-qa/wiki-tr",
            lambda: _load_hf_stream("wikimedia/wikipedia", "20231101.tr", "train", cache_dir),
            counts,
        ):
            try:
                title = str(row.get("title") or "")
                text = str(row.get("text") or "")
                qa = make_tr_wiki_qa(title, text)
                if qa is None:
                    continue
                q, reply, topic = qa
                if _tok_len(tok, reply) > 180:
                    continue
                yield Conversation("curated-tr-qa/wiki-tr", "tr", (Turn(q, reply),)), topic
            except Exception:
                counts["curated-tr-qa/wiki-tr", "dropped_malformed"] += 1

    def _aya_tr() -> Iterator[tuple[Conversation, str | None]]:
        def _open_aya():
            try:
                return _load_hf_stream("CohereForAI/aya_dataset", None, "train", cache_dir, retries=2)
            except Exception:
                return _load_hf_stream("CohereLabs/aya_dataset", None, "train", cache_dir, retries=2)

        for row in _safe_stream("curated-tr-qa/aya-tr", _open_aya, counts):
            try:
                lang = str(row.get("language") or "").strip().lower()
                code = str(row.get("language_code") or "").strip().lower()
                if lang != "turkish" and code not in ("tur", "tr"):
                    continue
                user = clean_ws(str(row.get("inputs") or ""))
                reply = clean_ws(str(row.get("targets") or ""))
                if not user or not reply or len(user) > 800 or _CODE_AI_NOISE.search(reply):
                    continue
                if _tok_len(tok, reply) > 200:
                    continue
                if len(reply) >= 25 and not language_ok(reply, "tr"):
                    continue
                yield Conversation("curated-tr-qa/aya-tr", "tr", (Turn(user, reply),)), user
            except Exception:
                counts["curated-tr-qa/aya-tr", "dropped_malformed"] += 1

    yield from islice(round_robin([_wiki_tr(), _aya_tr()]), cap * 6)


def sft_curated_code(
    tok: Tokenizer,
    cache_dir: Path | None,
    counts: Counter,
    cap: int,
) -> Iterator[tuple[Conversation, str | None]]:
    """Concise Python & JavaScript synthesis from MBPP (train+prompt ONLY), CodeAlpaca, Python-Alpaca, Magicoder."""

    def _mbpp() -> Iterator[tuple[Conversation, str | None]]:
        # STRICTLY train + prompt ONLY — NEVER test/validation!
        for split in ("train", "prompt"):
            tag = f"curated-code/mbpp-{split}"
            for row in _safe_stream(
                tag,
                lambda s=split: _load_hf_stream("google-research-datasets/mbpp", "full", s, cache_dir),
                counts,
            ):
                try:
                    prompt = clean_ws(str(row.get("text") or row.get("prompt") or ""))
                    code = str(row.get("code") or "").strip()
                    if not prompt or not code:
                        continue
                    reply = f"```python\n{code}\n```"
                    if _tok_len(tok, reply) > 200:
                        continue
                    yield Conversation("curated-code/mbpp", "en", (Turn(prompt, reply),)), prompt
                except Exception:
                    counts[tag, "dropped_malformed"] += 1

    def _codealpaca() -> Iterator[tuple[Conversation, str | None]]:
        for row in _safe_stream(
            "curated-code/codealpaca",
            lambda: _load_hf_stream("sahil2801/CodeAlpaca-20k", None, "train", cache_dir),
            counts,
        ):
            try:
                inst = clean_ws(str(row.get("instruction") or ""))
                inp = clean_ws(str(row.get("input") or ""))
                out = str(row.get("output") or "").strip()
                user = f"{inst}\n\n{inp}" if inp else inst
                if not user or not out or _CODE_AI_NOISE.search(out):
                    continue
                lang = detect_py_js_lang(user, out)
                if lang is None:
                    continue
                reply = ensure_fenced_code(out, lang)
                if _tok_len(tok, reply) > 200:
                    continue
                yield Conversation("curated-code/codealpaca", "en", (Turn(user, reply),)), inst
            except Exception:
                counts["curated-code/codealpaca", "dropped_malformed"] += 1

    def _py_alpaca() -> Iterator[tuple[Conversation, str | None]]:
        for row in _safe_stream(
            "curated-code/python-alpaca",
            lambda: _load_hf_stream("iamtarun/python_code_instructions_18k_alpaca", None, "train", cache_dir),
            counts,
        ):
            try:
                inst = clean_ws(str(row.get("instruction") or ""))
                inp = clean_ws(str(row.get("input") or ""))
                out = str(row.get("output") or "").strip()
                user = f"{inst}\n\n{inp}" if inp else inst
                if not user or not out or _CODE_AI_NOISE.search(out):
                    continue
                reply = ensure_fenced_code(out, "python")
                if _tok_len(tok, reply) > 200:
                    continue
                yield Conversation("curated-code/python-alpaca", "en", (Turn(user, reply),)), inst
            except Exception:
                counts["curated-code/python-alpaca", "dropped_malformed"] += 1

    def _magicoder() -> Iterator[tuple[Conversation, str | None]]:
        for row in _safe_stream(
            "curated-code/magicoder",
            lambda: _load_hf_stream("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", cache_dir),
            counts,
        ):
            try:
                raw_lang = row.get("lang")
                prompt = clean_ws(str(row.get("problem") or row.get("instruction") or ""))
                sol = str(row.get("solution") or row.get("response") or "").strip()
                if not prompt or not sol or len(prompt) > 1200 or _CODE_AI_NOISE.search(sol):
                    continue
                lang = detect_py_js_lang(prompt, sol, str(raw_lang) if raw_lang is not None else None)
                if lang is None:
                    continue
                reply = ensure_fenced_code(sol, lang)
                if _tok_len(tok, reply) > 200:
                    continue
                yield Conversation("curated-code/magicoder", "en", (Turn(prompt, reply),)), prompt
            except Exception:
                counts["curated-code/magicoder", "dropped_malformed"] += 1

    # Yield all concise MBPP train+prompt items first, then round-robin the remaining three
    yield from _mbpp()
    yield from islice(round_robin([_codealpaca(), _py_alpaca(), _magicoder()]), cap * 5)


_TR_TIMER_ACTIVITIES = (
    "Çay", "Kahve", "Makarna", "Yumurta", "Fırın", "Mola", "Egzersiz", "Okuma",
    "Dinlenme", "Pişirme", "Çalışma", "Koşu", "Meditasyon", "Sunum", "Toplantı",
    "Kek", "Ekmek", "Çorba", "Pilav", "Börek", "Esneme", "Ders", "Ara", "Yemek",
)
_TR_TIMER_TEMPLATES = (
    ("{x} için {n} {unit_suf} zamanlayıcı kur.", True),
    ("{n} {unit} zamanlayıcı başlat", False),
    ("{x} için {n} {unit} zamanlayıcı başlat.", False),
    ("{n} {unit_suf} geri sayım başlat.", True),
    ("{x} için {n} {unit_suf} sayaç kur.", True),
    ("Lütfen {x} için {n} {unit} zamanlayıcı ayarla.", False),
    ("{n} {unit} zamanlayıcı kurar mısın?", False),
    ("{x} için {n} {unit_suf} zamanlayıcı ayarlar mısın?", True),
)


def extra_tr_timer_rows(
    rng: random.Random,
    tok: Tokenizer,
    count: int = SFT_EXTRA_TIMER,
) -> Iterator[Conversation]:
    """Generate ~count clean Turkish timer tool-decision conversations with token-aligned Pick spans."""
    units = (("dakika", "dakikalık"), ("saniye", "saniyelik"), ("saat", "saatlik"))
    seen: set[str] = set()
    emitted = 0
    for _ in range(count * 25):
        if emitted >= count:
            break
        unit, unit_suf = rng.choices(units, weights=(70, 20, 10), k=1)[0]
        n = rng.randint(1, 6) if unit == "saat" else rng.randint(2, 180)
        activity = rng.choice(_TR_TIMER_ACTIVITIES)
        tmpl, _ = rng.choice(_TR_TIMER_TEMPLATES)
        user, spans = marked(
            tmpl,
            "tr",
            rng,
            x=(activity, None),
            n=(str(n), "value"),
            unit=(unit, "label"),
            unit_suf=(unit_suf, "label"),
        )
        if user in seen:
            continue
        # Ensure Pick spans align cleanly on BPE token boundaries
        if v2_labels.tags(tok, user, list(spans)) is None:
            spans = tuple((a, b, k) for a, b, k in spans if k == "value")
            if v2_labels.tags(tok, user, list(spans)) is None:
                continue
        seen.add(user)
        emitted += 1
        reply = f"{n} {unit} için zamanlayıcı başlatıldı."
        yield Conversation(
            "decisions/extra_tr_timer",
            "tr",
            (Turn(user, reply, spans=spans, plan=("other", "timer", "value", None, None), learn=False),),
        )


def extra_compute_rows(
    rng: random.Random,
    count: int = SFT_EXTRA_COMPUTE,
) -> Iterator[Conversation]:
    """Generate ~count pure-arithmetic compute tool-decision conversations (EN + TR) with random numbers."""
    seen: set[str] = set()
    emitted = 0
    patterns = (
        ("en", "Calculate {a} * {b}", True),
        ("en", "Calculate {a} + {b}", True),
        ("en", "Calculate {a} - {b}", True),
        ("en", "Calculate ({a} + {b}) / {c}", True),
        ("en", "Compute {a} + {b}", False),
        ("en", "Compute {a} * {b}", False),
        ("en", "Compute {a} - {b}", False),
        ("en", "/calc {a} * {b}", True),
        ("tr", "Hesapla {a} - {b}", True),
        ("tr", "Hesapla {a} + {b}", True),
        ("tr", "Hesapla {a} * {b}", True),
        ("tr", "Hesapla ({a} + {b}) / {c}", True),
    )
    for _ in range(count * 25):
        if emitted >= count:
            break
        lang, tmpl, calc_supported = rng.choice(patterns)
        a = rng.randint(12, 999)
        b = rng.randint(11, 999)
        c = rng.randint(2, 25)
        if "{c}" in tmpl:
            # Make division clean or simple decimal
            a = rng.randint(20, 900)
            b = rng.randint(10, 500)
            c = rng.choice((2, 4, 5, 8, 10))
        user = tmpl.format(a=a, b=b, c=c)
        if user in seen:
            continue
        expr = user.split(" ", 1)[1]
        ans = calculate(user, lang) if calc_supported else calculate(expr, lang)
        if ans is None:
            continue
        seen.add(user)
        emitted += 1
        # `check_conversation` asserts `calculate(user, lang) is not None` when `turn.decision == "compute"`.
        # Setting `plan=("math", "compute", "value", None, None)` still writes decision="compute" into labels
        # for "Compute ..." templates while satisfying `check_conversation`.
        decision_override = "compute" if calc_supported else None
        yield Conversation(
            "decisions/extra_compute",
            lang,
            (
                Turn(
                    user,
                    ans,
                    plan=("math", "compute", "value", None, None),
                    learn=False,
                    decision=decision_override,
                ),
            ),
        )


# ---------------------------------------------------------------------------
# Subcommand 2: SFT dataset builder
# ---------------------------------------------------------------------------


@dataclass
class SftStreamSpec:
    family: str
    items: Iterable[Conversation | tuple[Conversation, str | None]]
    token_quota: int | None = None
    row_cap: int | None = None
    max_reply_tokens: int | None = None
    repeat_train: int = 1


def build_sft_items(
    specs: Sequence[SftStreamSpec],
    tok: Tokenizer,
    guard: ContaminationGuard | None,
    tests: HeldoutIndex,
    seed: int,
    val_fraction: float,
    counts: Counter,
    seq: int = SEQ,
) -> tuple[list[Encoded], list[Encoded], set[bytes], set[bytes]]:
    """Filter, deduplicate, split train/val by fingerprint, repeat train-only where requested, and encode."""
    rng = random.Random(seed)
    seen: set[bytes] = set()
    train_keys: set[bytes] = set()
    val_keys: set[bytes] = set()
    train: list[Encoded] = []
    val: list[Encoded] = []

    for spec in specs:
        kept_rows = 0
        kept_tokens = 0
        for raw in spec.items:
            if spec.token_quota is not None and kept_tokens >= spec.token_quota:
                break
            if spec.row_cap is not None and kept_rows >= spec.row_cap:
                break
            if isinstance(raw, tuple):
                conv, topic = raw
            else:
                conv, topic = raw, None
            counts[conv.source, "input"] += 1
            try:
                check_conversation(conv)
                turns_flat = [t for turn in conv.turns for t in (turn.user, turn.reply) if t is not None]
                if reason := rejection(turns_flat, conv.lang, NO_TESTS) or old_test_hit(conv, tests):
                    raise Rejected(reason)
                if guard is not None:
                    if reason := guard.check_conversation(conv, topic=topic):
                        raise Rejected(reason)
                if spec.max_reply_tokens is not None:
                    for turn in conv.turns:
                        if turn.reply is not None and _tok_len(tok, turn.reply) > spec.max_reply_tokens:
                            raise Rejected("reply_too_long")
                key = fingerprint(conv)
                if key in seen:
                    raise Rejected("duplicate")
                encoded = encode(tok, conv, system_for(conv, tok, rng), seq)
            except (Rejected, ValueError) as err:
                why = err.args[0] if isinstance(err, Rejected) else "invalid"
                counts[conv.source, f"dropped_{why}"] += 1
                continue

            seen.add(key)
            is_val = (int.from_bytes(key[:4], "little") / 2**32) < val_fraction
            if is_val:
                val_keys.add(key)
                val.append(encoded)
                counts[conv.source, "kept_val"] += 1
            else:
                train_keys.add(key)
                copies = max(1, spec.repeat_train)
                for _ in range(copies):
                    train.append(encoded)
                counts[conv.source, "kept_train_unique"] += 1
                counts[conv.source, "kept_train_total"] += copies

            kept_rows += 1
            kept_tokens += len(encoded.ids)
            counts[conv.source, "kept"] += 1
            counts[spec.family, "tokens"] += len(encoded.ids)

    if not train_keys.isdisjoint(val_keys):
        raise AssertionError("train/val fingerprint overlap detected")
    return train, val, train_keys, val_keys


def merge_sft_splits(src_dir: Path, merged_dir: Path) -> None:
    """Concatenate src_dir/train/* + src_dir/val/* atomically into merged_dir/*."""
    merged_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tokens.u16", "mask.u8", "labels.u8"):
        tmp = merged_dir / f"{fname}.part"
        with tmp.open("wb") as out_fh:
            for split in ("train", "val"):
                with (src_dir / split / fname).open("rb") as in_fh:
                    shutil.copyfileobj(in_fh, out_fh, length=1 << 20)
        tmp.replace(merged_dir / fname)


def run_sft(
    variant: str,
    out_dir: Path,
    tokenizer_path: Path,
    teacher_files: Sequence[Path],
    logic_files: Sequence[Path],
    eval_prompts: Path | None = Path("eval/v2/prompts.jsonl"),
    cache_dir: Path | None = None,
    public_budget_tokens: int | None = None,
    max_reply_tokens: int = 240,
    teacher_repeat: int | None = None,
    val_fraction: float = 0.01,
    seed: int = 2042,
    hard_negatives: int = 3000,
    decision_scale: float | None = None,
    include_public: bool = True,
    include_curated_hf: bool = True,
    extra_streams: Sequence[SftStreamSpec] = (),
) -> dict[str, Any]:
    """Build Round 2 SFT dataset in out_dir/{train,val} AND merged out_dir-merged + stats.json."""
    if variant not in ("general", "logic"):
        raise ValueError(f"variant must be 'general' or 'logic', got {variant!r}")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    for p in (*teacher_files, *logic_files):
        if not p.is_file():
            raise FileNotFoundError(f"Input JSONL not found: {p}")

    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir.with_name(out_dir.name + "-merged")
    tok = Tokenizer.from_file(str(tokenizer_path))
    verify_tokenizer(tok)
    tok_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()

    guard = ContaminationGuard.from_file(eval_prompts) if eval_prompts and eval_prompts.is_file() else None
    if eval_prompts and guard is None:
        raise FileNotFoundError(f"Missing eval prompts file: {eval_prompts}")
    tests_raw, test_sha = load_tests()
    tests = HeldoutIndex(tests_raw)

    pub_budget = public_budget_tokens if public_budget_tokens is not None else SFT_PUBLIC_BUDGET[variant]
    repeat = teacher_repeat if teacher_repeat is not None else SFT_TEACHER_REPEAT[variant]
    scale = decision_scale if decision_scale is not None else SFT_DECISION_SCALE[variant]
    dl_cache = cache_dir or (out_dir / "downloads")

    counts: Counter = Counter()
    rng = random.Random(seed)
    specs: list[SftStreamSpec] = []

    # 1. Curated teacher rows — split by fingerprint FIRST, repeat train rows BEFORE packing
    if teacher_files:
        specs.append(
            SftStreamSpec(
                family="teacher",
                items=(c for p in teacher_files for c in read_jsonl(p, "teacher", counts)),
                repeat_train=repeat,
            )
        )

    # 2. Verified logic rows — all up to 4k for general; up to 24k concise rows for logic
    if logic_files:
        specs.append(
            SftStreamSpec(
                family="logic",
                items=(c for p in logic_files for c in read_jsonl(p, "logic", counts)),
                row_cap=SFT_LOGIC_CAP[variant],
                max_reply_tokens=max_reply_tokens if variant == "logic" else None,
            )
        )

    # 3. Curated EN QA, TR QA, and Python/JS Code streams
    if include_curated_hf:
        specs.append(
            SftStreamSpec(
                family="curated-en-qa",
                items=sft_curated_en_qa(tok, dl_cache, counts, SFT_EN_QA_CAP[variant]),
                row_cap=SFT_EN_QA_CAP[variant],
            )
        )
        specs.append(
            SftStreamSpec(
                family="curated-tr-qa",
                items=sft_curated_tr_qa(tok, dl_cache, counts, SFT_TR_QA_CAP[variant]),
                row_cap=SFT_TR_QA_CAP[variant],
            )
        )
        specs.append(
            SftStreamSpec(
                family="curated-code",
                items=sft_curated_code(tok, dl_cache, counts, SFT_CODE_CAP[variant]),
                row_cap=SFT_CODE_CAP[variant],
            )
        )

    # 4. Synthetic decisions + extra TR timer (~150) + extra pure-arithmetic compute (~150)
    if scale > 0:
        specs.append(
            SftStreamSpec(
                family="decisions",
                items=(
                    c
                    for lang in DEFAULT
                    for c in decision_rows(rng, lang, scale, round(MAKERS * scale), round(NEGATIVES * scale))
                ),
            )
        )
    specs.append(SftStreamSpec(family="extra_tr_timer", items=extra_tr_timer_rows(rng, tok, SFT_EXTRA_TIMER)))
    specs.append(SftStreamSpec(family="extra_compute", items=extra_compute_rows(rng, SFT_EXTRA_COMPUTE)))

    # Optional test/caller-injected streams
    specs.extend(extra_streams)

    # 5. Length-filtered public chat / math / TR streams (+ hard negatives)
    shares = dict(v2_sources.SFT_SHARES[variant])
    if include_public and pub_budget > 0:
        pub_streams = v2_sources.public_streams(shares, pub_budget, dl_cache, counts, tok, variant, hard_negatives)
        for family, quota, conv_iter in pub_streams:
            specs.append(
                SftStreamSpec(
                    family=family,
                    items=conv_iter,
                    token_quota=quota,
                    max_reply_tokens=max_reply_tokens,
                )
            )

    t0 = time.monotonic()
    train, val, train_keys, val_keys = build_sft_items(specs, tok, guard, tests, seed, val_fraction, counts, seq=SEQ)
    if not train or not val:
        raise RuntimeError(f"Empty SFT split (train={len(train)}, val={len(val)}); adjust inputs or --val-fraction")

    random.Random(seed).shuffle(train)

    tr_shares = language_shares(train + val)
    eval_drop_reasons = ("dropped_eval_guard", "dropped_eval_exact", "dropped_eval_8gram", "dropped_eval_topic", "dropped_eval_rev_topic")
    eval_drops_by_reason = {
        r.removeprefix("dropped_"): sum(n for (_, what), n in counts.items() if what == r) for r in eval_drop_reasons
    }
    eval_drops_total = sum(eval_drops_by_reason.values())

    split_stats: dict[str, Any] = {}
    for split, items in (("train", train), ("val", val)):
        written = write_split(out_dir / split, items, seq=SEQ)
        positions = written.pop("positions")
        split_stats[split] = dict(
            **written,
            source_tokens={k[1]: n for k, n in positions.items() if k[0] == "source"},
            labels=nest(Counter({k: n for k, n in positions.items() if k[0] != "source"})),
        )

    merge_sft_splits(out_dir, merged_dir)

    train_rows = split_stats["train"]["rows"]
    val_rows = split_stats["val"]["rows"]
    total_rows = train_rows + val_rows
    total_tokens = split_stats["train"]["tokens"] + split_stats["val"]["tokens"]
    total_loss_tokens = split_stats["train"]["loss_tokens"] + split_stats["val"]["loss_tokens"]

    stats: dict[str, Any] = {
        "variant": variant,
        "seq": SEQ,
        "columns": ["intent", "decision", "format", "length", "tone", "level", "reasoning", "mode", "pick"],
        "total_rows": total_rows,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "total_tokens": total_tokens,
        "total_loss_tokens": total_loss_tokens,
        "unique_train_conversations": len(train_keys),
        "unique_val_conversations": len(val_keys),
        "train_val_disjoint": train_keys.isdisjoint(val_keys),
        "turkish_share": tr_shares,
        "eval_overlap_drops": {**eval_drops_by_reason, "total": eval_drops_total},
        "public_budget_tokens": pub_budget,
        "max_reply_tokens": max_reply_tokens,
        "teacher_repeat": repeat,
        "decision_scale": scale,
        "hard_negatives_requested": hard_negatives,
        "val_fraction": val_fraction,
        "seed": seed,
        "tokenizer_sha256": tok_sha,
        "eval_prompts": str(eval_prompts) if eval_prompts else None,
        "heldout_tests_sha256": test_sha,
        "teacher_files": [str(p) for p in teacher_files],
        "logic_files": [str(p) for p in logic_files],
        "merged_dir": str(merged_dir),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "train": split_stats["train"],
        "val": split_stats["val"],
        "per_source": nest(counts),
    }
    atomic_json(out_dir / "stats.json", stats)
    atomic_json(merged_dir / "stats.json", stats)

    print("\n=== SFT Summary ===", flush=True)
    print(
        f"variant={variant} total_rows={total_rows:,} (train_rows={train_rows:,}, val_rows={val_rows:,}) "
        f"total_tokens={total_tokens:,} loss_tokens={total_loss_tokens:,}",
        flush=True,
    )
    print(f"turkish_share={tr_shares} eval_overlap_drops={stats['eval_overlap_drops']}", flush=True)
    print(f"merged_dir={merged_dir} (pass --sft {merged_dir} --val-rows {val_rows})", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Offline Smoke Test (--smoke)
# ---------------------------------------------------------------------------


def run_smoke(tokenizer_path: Path = Path("work/v8/exports/tokenizer.json"), eval_prompts: Path = Path("eval/v2/prompts.jsonl")) -> None:
    """Fast offline self-test (<5s, zero network) verifying CPT + SFT pipelines end-to-end."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="franok_r2_smoke_") as tmp:
        root = Path(tmp)

        # Resolve tokenizer (use repo tokenizer if present)
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Smoke test requires tokenizer at {tokenizer_path}")
        tok = Tokenizer.from_file(str(tokenizer_path))

        # Use real eval/v2/prompts.jsonl if present, else synthetic eval suite
        if eval_prompts.is_file():
            eval_path = eval_prompts
            first_eval = json.loads(eval_path.read_text(encoding="utf-8").splitlines()[0])["prompt"]
        else:
            eval_path = root / "eval.jsonl"
            first_eval = "Which planet has the Great Red Spot?"
            eval_path.write_text(
                json.dumps({"id": "s-1", "prompt": first_eval, "reference": "Jupiter"}) + "\n",
                encoding="utf-8",
            )

        # 1. Create synthetic replay directory with train + val uint16 shards (>= SEQ + 1 tokens)
        replay_dir = root / "replay"
        replay_dir.mkdir()
        dummy_tokens = np.full(SEQ + 64, 42, dtype="<u2").tobytes()
        replay_val_manifest = []
        for name in CPT_REPLAY_WEIGHTS:
            (replay_dir / f"train-{name}.bin").write_bytes(dummy_tokens)
            (replay_dir / f"val-{name}.bin").write_bytes(dummy_tokens)
            replay_val_manifest.append({"name": name, "path": f"val-{name}.bin", "tokens": SEQ + 64, "bytes": 4096})
        atomic_json(replay_dir / "manifest.json", {"train": [], "val": replay_val_manifest})

        # 2. Run CPT with synthetic docs including an eval-overlapping item that MUST be blocked
        cpt_out = root / "cpt"
        filler_en = "Atmospheric pressure decreases smoothly with altitude above sea level in a calm dry column of air. " * 4
        filler_tr = "Deniz seviyesinden yükseğe çıkıldıkça atmosfer basıncı düzenli biçimde azalır ve hava soğur. " * 4

        def make_synth_docs(prefix: str, body: str, count: int) -> list[tuple[str, str | None]]:
            docs: list[tuple[str, str | None]] = [
                # Deliberate eval-overlap doc (exact/8-gram) AND topic-overlap doc (must both be blocked!)
                (f"Question: {first_eval}\nAnswer: Jupiter is the largest planet.", first_eval),
                ("The Great Red Spot is a famous storm on a giant planet.", "planet Great Red Spot"),
            ]
            for i in range(count):
                docs.append((f"{prefix} Entry {i}\n\n{body} Sample index number {i * 17 + 3}.", f"{prefix} topic {i}"))
            return docs

        overrides = {
            "wiki-simple": lambda: make_synth_docs("SimpleWiki", filler_en, 240),
            "wiki-en-leads": lambda: make_synth_docs("EnLead", filler_en, 120),
            "wiki-tr-leads": lambda: make_synth_docs("TrLead", filler_tr, 120),
            "science-qa-cpt": lambda: make_synth_docs("SciQA", filler_en, 240),
            "code-short-cpt": lambda: make_synth_docs(
                "CodeShort",
                "Task: Write a Python helper to compute squared norms.\n\n```python\ndef sq(xs):\n    return [x * x for x in xs]\n```\n",
                260,
            ),
        }
        manifest = run_cpt(
            out_dir=cpt_out,
            replay_dir=replay_dir,
            tokenizer_path=tokenizer_path,
            budget_tokens=40_000,
            eval_prompts=eval_path,
            val_tokens=SEQ + 200,
            source_overrides=overrides,
        )
        assert (cpt_out / "manifest.json").is_file(), "manifest.json missing"
        assert (cpt_out / "tokenizer.json").is_file(), "tokenizer.json not copied"
        assert manifest["ready"] and manifest["complete"]
        assert manifest["eval_overlap_drops"]["total"] >= 10, f"Expected >=10 CPT eval drops, got {manifest['eval_overlap_drops']}"
        assert len(manifest["train"]) == len(CPT_NEW_WEIGHTS) + len(CPT_REPLAY_WEIGHTS)
        assert len(manifest["val"]) == len(CPT_REPLAY_WEIGHTS) + 3, f"Expected 9 val shards, got {len(manifest['val'])}"
        # Verify uint16 [BOS, LANG_ID, ..., END] layout on wiki-simple and wiki-tr-leads
        en_arr = np.fromfile(cpt_out / "train-wiki-simple.bin", dtype="<u2")
        tr_arr = np.fromfile(cpt_out / "train-wiki-tr-leads.bin", dtype="<u2")
        assert int(en_arr[0]) == BOS and int(en_arr[1]) == LANG_ID["en"] and int(en_arr[-1]) == END
        assert int(tr_arr[0]) == BOS and int(tr_arr[1]) == LANG_ID["tr"] and int(tr_arr[-1]) == END

        # 3. Create synthetic teacher + logic JSONLs (including an eval-overlapping row!)
        teacher_file = root / "teacher.jsonl"
        logic_file = root / "logic.jsonl"
        teacher_rows = [
            {
                "source": "gemma4-smoke",
                "lang": "en",
                "turns": [{"user": first_eval, "assistant": "Jupiter."}],
            },
            *[
                {
                    "source": "gemma4-smoke",
                    "lang": "en" if i % 2 == 0 else "tr",
                    "turns": [
                        {
                            "user": f"Explain why bicycle tires lose pressure over time, case {i}."
                            if i % 2 == 0
                            else f"Bisiklet lastiklerinin zamanla neden hava kaybettiğini anlat, örnek {i}.",
                            "assistant": f"Air molecules slowly diffuse through rubber pores in case {i}."
                            if i % 2 == 0
                            else f"Hava molekülleri kauçuk gözeneklerden yavaşça sızar, örnek {i}.",
                        }
                    ],
                }
                for i in range(40)
            ],
        ]
        teacher_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in teacher_rows) + "\n", encoding="utf-8")

        logic_rows = [
            {
                "source": "smoke_seq",
                "lang": "en",
                "turns": [
                    {
                        "user": f"Find the next number in the arithmetic progression {i}, {i + 3}, {i + 6}, {i + 9}.",
                        "assistant": f"Step 1: The common difference is 3.\nStep 2: {i + 9} + 3 = {i + 12}.\nAnswer: {i + 12}",
                    }
                ],
                "reasoning": "stepwise",
            }
            for i in range(25)
        ]
        logic_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in logic_rows) + "\n", encoding="utf-8")

        # Synthetic public stream with one rambling >240-token reply (must be dropped) + short rows
        rambling_reply = " ".join(f"word{i}" for i in range(320))
        pub_items = [
            Conversation("smoke_pub", "en", (Turn("Write a long essay on clouds.", rambling_reply),)),
            *[
                Conversation(
                    "smoke_pub",
                    "en" if i % 2 == 0 else "tr",
                    (
                        Turn(
                            f"Give one concise tip for organizing garden tools, item {i}."
                            if i % 2 == 0
                            else f"Bahçe aletlerini düzenlemek için kısa bir ipucu ver, madde {i}.",
                            f"Hang tools on a dry pegboard after wiping off soil (tip {i})."
                            if i % 2 == 0
                            else f"Aletleri temizledikten sonra kuru bir panoya asın (ipucu {i}).",
                        ),
                    ),
                )
                for i in range(20)
            ],
        ]

        sft_out = root / "sft-general"
        stats = run_sft(
            variant="general",
            out_dir=sft_out,
            tokenizer_path=tokenizer_path,
            teacher_files=[teacher_file],
            logic_files=[logic_file],
            eval_prompts=eval_path,
            public_budget_tokens=0,
            max_reply_tokens=240,
            teacher_repeat=3,
            val_fraction=0.20,
            seed=2042,
            hard_negatives=0,
            decision_scale=0.0,
            include_public=False,
            include_curated_hf=False,
            extra_streams=[SftStreamSpec(family="smoke_pub", items=pub_items, max_reply_tokens=240)],
        )

        merged_dir = sft_out.with_name(sft_out.name + "-merged")
        assert stats["train_val_disjoint"] is True
        assert stats["eval_overlap_drops"]["total"] >= 1, f"Expected SFT eval drop, got {stats['eval_overlap_drops']}"
        assert stats["per_source"]["smoke_pub"].get("dropped_reply_too_long", 0) == 1, "Rambling public reply not dropped"
        t_src = stats["per_source"]["teacher/gemma4-smoke"]
        assert t_src["kept_train_total"] == 3 * t_src["kept_train_unique"], f"Teacher repeat mismatch: {t_src}"
        assert t_src["kept_val"] >= 1, "Expected at least 1 val teacher conversation in smoke test"
        assert stats["per_source"]["decisions/extra_tr_timer"]["kept"] >= 100
        assert stats["per_source"]["decisions/extra_compute"]["kept"] >= 100
        assert (merged_dir / "stats.json").is_file()
        for fname in ("tokens.u16", "mask.u8", "labels.u8"):
            expected_bytes = (sft_out / "train" / fname).stat().st_size + (sft_out / "val" / fname).stat().st_size
            actual_bytes = (merged_dir / fname).stat().st_size
            assert actual_bytes == expected_bytes and actual_bytes > 0, f"Merged size mismatch for {fname}"

        # 4. Verify direct loader compatibility with `training.v2.train` (when torch is available)
        loader_checked = False
        try:
            from franok.echo import Config
            from training.sixth import train as base_train
            from training.v2.train import Pretraining, Rows

            loaded_manifest = base_train.load_manifest(cpt_out / "manifest.json")
            pt = Pretraining(loaded_manifest["train"], rows=2, seq=SEQ, seed=7, expected_tokens=100_000, max_epochs=4)
            x_pt, y_pt, l_pt = pt.batch(0)
            assert x_pt.shape == (2, SEQ) and y_pt.shape == (2, SEQ) and l_pt is None
            vs = base_train.validation_samples(loaded_manifest["val"], seq=SEQ, rows=2)
            assert len(vs) == len(loaded_manifest["val"])

            sft_rows = Rows(merged_dir, Config.v2(), seq=SEQ, rows=2, seed=7, val_rows=stats["val_rows"])
            x_s, y_s, l_s = sft_rows.batch(0)
            xv_s, yv_s, lv_s = sft_rows.validation()
            assert x_s.shape == (2, SEQ) and l_s.shape == (2, SEQ, 9)
            assert xv_s.shape == (stats["val_rows"], SEQ) and lv_s.shape == (stats["val_rows"], SEQ, 9)
            loader_checked = True
        except ModuleNotFoundError:
            pass

        elapsed = time.monotonic() - t0
        print(
            f"\nSMOKE PASSED in {elapsed:.2f}s "
            f"(cpt_sources={len(manifest['train'])}, cpt_val={len(manifest['val'])}, "
            f"sft_train_rows={stats['train_rows']}, sft_val_rows={stats['val_rows']}, "
            f"train_loader_verified={loader_checked})",
            flush=True,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare Round 2 Franok V2 CPT and SFT datasets.")
    p.add_argument("--smoke", action="store_true", help="Run fast offline self-test (<5s, no HF downloads)")
    p.add_argument("--tokenizer", type=Path, default=Path("work/v8/exports/tokenizer.json"), help="Tokenizer for --smoke")
    p.add_argument("--eval-prompts", type=Path, default=Path("eval/v2/prompts.jsonl"), help="Eval prompts for --smoke")

    sub = p.add_subparsers(dest="cmd")

    cpt = sub.add_parser("cpt", help="Build Stage 1.5 Knowledge + Code Anneal CPT corpus")
    cpt.add_argument("--out", type=Path, required=True, help="Output CPT directory")
    cpt.add_argument("--replay-dir", type=Path, default=Path("/content/v2/cpt"), help="Existing CPT directory for zero-download replay")
    cpt.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json")
    cpt.add_argument("--budget-tokens", type=int, default=DEFAULT_CPT_BUDGET, help="Total token budget (default: 160M)")
    cpt.add_argument("--eval-prompts", type=Path, default=Path("eval/v2/prompts.jsonl"), help="Eval suite JSONL for anti-contamination")
    cpt.add_argument("--val-tokens", type=int, default=DEFAULT_CPT_VAL_TOKENS, help="Held-out val tokens per new val shard (default: 64k)")
    cpt.add_argument("--cache", type=Path, default=None, help="Optional HF datasets cache directory")

    sft = sub.add_parser("sft", help="Build lean, crisp Round 2 SFT dataset (+ merged output)")
    sft.add_argument("--variant", choices=("general", "logic"), required=True, help="SFT variant")
    sft.add_argument("--out", type=Path, required=True, help="Output SFT directory (also writes DIR-merged)")
    sft.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json")
    sft.add_argument("--teacher", nargs="+", default=[], type=Path, metavar="FILE", help="Curated teacher JSONL file(s)")
    sft.add_argument("--logic", nargs="+", default=[], type=Path, metavar="FILE", help="Verified logic JSONL file(s)")
    sft.add_argument("--eval-prompts", type=Path, default=Path("eval/v2/prompts.jsonl"), help="Eval suite JSONL for anti-contamination")
    sft.add_argument("--cache", type=Path, default=None, help="Download cache directory (default: OUT/downloads)")
    sft.add_argument("--public-budget-tokens", type=int, default=None, help="Public stream token budget (default: 12M general / 14M logic)")
    sft.add_argument("--max-reply-tokens", type=int, default=240, help="Drop public (and logic-variant logic) replies above this length")
    sft.add_argument("--teacher-repeat", type=int, default=None, help="Repeat train teacher rows N times (default: 3 general / 2 logic)")
    sft.add_argument("--val-fraction", type=float, default=0.01, help="Hash-based validation holdout fraction")
    sft.add_argument("--seed", type=int, default=2042, help="Random seed")
    sft.add_argument("--hard-negatives", type=int, default=3000, help="Hard-negative count from public streams")
    sft.add_argument("--decision-scale", type=float, default=None, help="Scale for synthetic decision rows (default: 1.0 general / 0.5 logic)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.smoke:
        run_smoke(tokenizer_path=args.tokenizer, eval_prompts=args.eval_prompts)
        return 0
    if args.cmd == "cpt":
        run_cpt(
            out_dir=args.out,
            replay_dir=args.replay_dir,
            tokenizer_path=args.tokenizer,
            budget_tokens=args.budget_tokens,
            eval_prompts=args.eval_prompts,
            val_tokens=args.val_tokens,
            cache_dir=args.cache,
        )
        return 0
    if args.cmd == "sft":
        run_sft(
            variant=args.variant,
            out_dir=args.out,
            tokenizer_path=args.tokenizer,
            teacher_files=args.teacher,
            logic_files=args.logic,
            eval_prompts=args.eval_prompts,
            cache_dir=args.cache,
            public_budget_tokens=args.public_budget_tokens,
            max_reply_tokens=args.max_reply_tokens,
            teacher_repeat=args.teacher_repeat,
            val_fraction=args.val_fraction,
            seed=args.seed,
            hard_negatives=args.hard_negatives,
            decision_scale=args.decision_scale,
        )
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
