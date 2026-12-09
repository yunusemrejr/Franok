"""Franok 2 source specs: continued-pretraining and Logic-anneal mixes, and the SFT streams.

Every spec is a training.sixth.sources.Spec, so pinning (dataset commit, declared licence, permissive-code check)
and streaming are the 0.6 code. Shares are nominal token shares; load_specs() pins each source and renormalizes
over what is available, keeping each group's share (code, chat per language, STEM Cosmopedia) within its group.
"""
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from itertools import islice

from training.sixth.sources import CATALOG, FINEWEB_TR, Spec, atomic_json, messages, pin, stream_rows


def _catalog(name):
    """The 0.6 spec called name; FineWeb-2 Turkish is a tuple of alternatives, tried in order."""
    for entry in CATALOG:
        if isinstance(entry, tuple):
            if entry[0].name == name:
                return entry
        elif entry.name == name:
            return entry
    raise KeyError(name)


def _share(entry, share):
    return tuple(replace(s, share=share) for s in entry) if isinstance(entry, tuple) else replace(entry, share=share)


def _from_catalog(shares):
    return tuple(_share(_catalog(name), share) for name, share in shares.items())


# Code: 0.6's permissive instruction-code set plus Magicoder Evol-Instruct (Apache-2.0, decontaminated by its authors).
CODE = (
    _share(_catalog("python-code"), .5),
    Spec("evol-code", "ise-uiuc/Magicoder-Evol-Instruct-110K", "data-evol_instruct-decontaminated.jsonl", "en", "code", .5, "apache-2.0"),
)
# Cosmopedia v1 keeps its seed-data subsets as separate files; these four are the STEM ones.
STEM = tuple(
    Spec(f"cosmo-{name}", "HuggingFaceTB/cosmopedia", f"data/{name}/*.parquet", "en", "edu", 1., "apache-2.0")
    for name in ("auto_math_text", "khanacademy", "openstax", "stanford")
)

# Nominal token shares from work/v2/PLAN.md, "Stage 1" (instruction text 13% split by language).
CPT = (
    *_from_catalog({"fineweb-edu": .28, "cosmopedia": .18, "finemath": .10}),
    *(replace(s, share=s.share * .08) for s in CODE),
    *_from_catalog({"wiki-en": .06}),
    tuple(replace(s, share=.12) for s in FINEWEB_TR),
    *_from_catalog({"wiki-tr": .05, "smol-smoltalk": .055, "everyday-en": .005, "marul": .02, "turkish-chat-v3": .01,
                    "turkish-chat-max": .01, "openorca-tr": .025, "everyday-tr": .005}),
)
# Stage 3 anneal: math, STEM text, code and Wikipedia, with 15% general replay.
LOGIC = (
    *_from_catalog({"finemath": .38}),
    *(replace(s, share=.22 / len(STEM)) for s in STEM),
    *(replace(s, share=s.share * .13) for s in CODE),
    *_from_catalog({"wiki-en": .09, "wiki-tr": .03}),
    # general replay, 15%
    *_from_catalog({"fineweb-edu": .05}),
    tuple(replace(s, share=.04) for s in FINEWEB_TR),
    *_from_catalog({"smol-smoltalk": .02, "marul": .02, "openorca-tr": .02}),
)
SETS = {"cpt": (CPT, 2_400_000_000), "logic": (LOGIC, 450_000_000)}

# Pinned sources that fail (renamed, gated, no licence) hand their share to the rest of their group first.
GROUP = {"python-code": "code", "evol-code": "code", "marul": "chat-tr", "turkish-chat-v3": "chat-tr",
         "turkish-chat-max": "chat-tr", "openorca-tr": "chat-tr", "everyday-tr": "chat-tr",
         "smol-smoltalk": "chat-en", "everyday-en": "chat-en", **{s.name: "stem" for s in STEM}}


def flat(entries):
    return [s for entry in entries for s in (entry if isinstance(entry, tuple) else (entry,))]


def normalize(nominal, survivors):
    """Shares of the surviving specs: each group keeps its nominal total while any member lives, the mass of dead
    groups is spread over the rest, and the result sums to 1.

    nominal: {name: share} of the intended mix; survivors: names that pinned."""
    group = lambda name: GROUP.get(name, name)  # noqa: E731
    total, alive = defaultdict(float), defaultdict(float)
    for name, share in nominal.items():
        total[group(name)] += share
        if name in survivors:
            alive[group(name)] += share
    if not alive:
        raise RuntimeError("no source of the mix is available")
    scale = 1 / sum(total[g] for g in alive)
    return {name: nominal[name] * total[group(name)] / alive[group(name)] * scale for name in survivors}


def load_specs(path, entries, workers=8):
    """Pinned specs for entries (written to path, reused on a rerun so a resumed run keeps its revisions)."""
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return [Spec(**{**x, "files": tuple(x["files"])}) for x in data["sources"]], data["unavailable"]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(pin, entries))
    notes = [note for _, errors in results for note in errors]
    for note in notes:
        print(f"Unavailable candidate: {note}", flush=True)
    found = [spec for spec, _ in results if spec is not None]
    nominal = {entry[0].name if isinstance(entry, tuple) else entry.name: (entry[0] if isinstance(entry, tuple) else entry).share
               for entry in entries}
    shares = normalize(nominal, {s.name for s in found})
    specs = [replace(s, share=shares[s.name]) for s in found]
    atomic_json(path, dict(sources=[asdict(s) for s in specs], unavailable=notes))
    return specs, notes


# ---- SFT streams ------------------------------------------------------------------------------------------------

SFT_BUDGET = {"general": 100_000_000, "logic": 60_000_000}
DECISION_SCALE = {"general": 1.0, "logic": .25}  # the 0.7 synthetic decision families, scaled from their own sizes
SCAN_LIMIT = 300_000  # rows read per family when looking for hard negatives
# Turkish first; within a language, math sets (every row is algebra or a word problem), then chat sets
HARD_FAMILIES = {"tr": ("turkish-v3", "turkish-max", "marul", "everyday-tr", "openorca-tr"),
                 "en": ("metamath", "orca-math", "gsm8k", "numina", "magpie", "constraints", "self-oss", "everyday-en")}
MAX_SYSTEM_CHARS = 600
# Longest reply, in tokens, of any turn of a family. The app generates 80-256 new tokens, so worked solutions stop at 250.
MAX_REPLY_TOKENS = {"magpie": 700, "numina": 250, "metamath": 250, "orca-math": 250, "gsm8k": 250}
LANGUAGE = {"en": ("smol-smoltalk", "everyday-en", "metamathqa", "orca-math", "numina", "gsm8k"),
            "tr": ("marul", "turkish-chat-v3", "turkish-chat-max", "openorca-tr", "everyday-tr")}

SFT_SPECS = {
    **{s.name: replace(s, share=1.) for s in flat(CPT) if s.kind == "chat"},
    "metamathqa": Spec("metamathqa", "meta-math/MetaMathQA", "MetaMathQA-395K.json", "en", "chat", 1., "mit"),
    "orca-math": Spec("orca-math", "microsoft/orca-math-word-problems-200k", "data/train-*.parquet", "en", "chat", 1., "mit"),
    "numina": Spec("numina", "AI-MO/NuminaMath-CoT", "data/train-*.parquet", "en", "chat", 1., "apache-2.0"),
    "gsm8k": Spec("gsm8k", "openai/gsm8k", "main/train-*.parquet", "en", "chat", 1., "mit"),
    # train split only: XQuAD and the SQuAD dev split are the held-out side of the same passages
    "squad": Spec("squad", "rajpurkar/squad", "plain_text/train-*.parquet", "en", "chat", 1., "cc-by-sa-4.0"),
}
# family -> (stream spec, values of the smol-smoltalk `source` column, or None for the whole spec). The value strings are
# the dataset's own, typo included. HuggingFaceTB/smoltalk itself (systemchats, per-subset configs) declares no licence
# and is not used; MetaMathQA and NuminaMath-CoT come from their own repositories.
FAMILIES = {
    "magpie": ("smol-smoltalk", ("smol-magpie-ultra-short",)), "constraints": ("smol-smoltalk", ("smol-contraints",)),
    "rewrite": ("smol-smoltalk", ("smollm-rewrite-30k",)), "summarize": ("smol-smoltalk", ("smol-summarize-20k", "smol-summarize-5k")),
    "self-oss": ("smol-smoltalk", ("self-oss-instruct",)), "everyday-en": ("everyday-en", None),
    "reading": ("squad", None), "metamath": ("metamathqa", None), "orca-math": ("orca-math", None), "numina": ("numina", None), "gsm8k": ("gsm8k", None),
    "marul": ("marul", None), "turkish-v3": ("turkish-chat-v3", None), "turkish-max": ("turkish-chat-max", None),
    "openorca-tr": ("openorca-tr", None), "everyday-tr": ("everyday-tr", None),
}
# SQuAD (87,599 rows, ordered by article): at most this many rows per variant, taken at this stride so they span every article
READING = {"general": (12_000, 7), "logic": (4_000, 21)}
GENERAL = {"reading": .04, "everyday-en": .01, "magpie": .17, "constraints": .06, "rewrite": .04, "summarize": .04, "self-oss": .06,
           "metamath": .05, "numina": .05, "marul": .06, "turkish-v3": .05, "turkish-max": .05, "openorca-tr": .08, "everyday-tr": .01}
MATH = {"metamath": .17, "orca-math": .13, "numina": .17, "gsm8k": .03}
REPLAY = .25  # of the Logic budget, split over the general families in their general proportions
_REPLAY = {k: v for k, v in GENERAL.items() if k not in MATH and k != "reading"}  # math families have their own shares in Logic
SFT_SHARES = {
    "general": {**dict.fromkeys(MATH, 0.), **GENERAL},
    "logic": {**{k: round(v * REPLAY / sum(_REPLAY.values()), 5) for k, v in _REPLAY.items()}, **MATH, "reading": .02},
}


ANNOTATION = re.compile(r"<<[^<>]*>>")
FINAL = re.compile(r"\s*####\s*(.+?)\s*$")


def text(value):
    return value.strip() if isinstance(value, str) else ""


def gsm8k_reply(answer):
    """GSM8K worked answer without its calculator annotations, ending 'The answer is N.'"""
    answer = ANNOTATION.sub("", answer)
    final = FINAL.search(answer)
    return answer if final is None else f"{answer[:final.start()].rstrip()}\nThe answer is {final[1]}."


def from_messages(sequence):
    """(system text or None, ((user, reply), ...)) of a messages list; None for anything but alternating user/assistant."""
    system, parts = None, []
    for i, message in enumerate(sequence if isinstance(sequence, list) else ()):
        if not isinstance(message, dict) or message.get("tool_calls"):
            return None
        role, content = message.get("role"), text(message.get("content"))
        if i == 0 and role == "system":
            if not content or len(content) > MAX_SYSTEM_CHARS:
                return None
            system = content
            continue
        if not content or role != ("user", "assistant")[len(parts) % 2]:
            return None
        parts.append(content)
    return (system, tuple(zip(parts[::2], parts[1::2]))) if parts and len(parts) % 2 == 0 else None


SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")


def answer_sentence(context, answers):
    """The one sentence of context that holds the first gold answer, or None when the answer spans sentences."""
    try:
        gold, start = answers["text"][0], answers["answer_start"][0]
    except (KeyError, IndexError, TypeError):
        return None
    bounds, left = [], 0
    for m in SENTENCE_END.finditer(context):
        bounds.append((left, m.start()))
        left = m.end()
    bounds.append((left, len(context)))
    end = start + len(gold)
    sentence = next((context[a:b] for a, b in bounds if a <= start and end <= b), None)
    return sentence if sentence and gold in sentence and len(sentence) <= 400 else None


def pairs(spec, row):
    """(system, ((user, reply), ...)) of one raw row of a stream spec, or None when the row is not a usable chat."""
    if spec.name == "squad":
        context, question = text(row.get("context")), text(row.get("question"))
        reply = answer_sentence(context, row.get("answers"))
        return (None, ((f"{context}\n\n{question}", reply),)) if context and question and reply else None
    if spec.name in ("metamathqa", "orca-math", "gsm8k"):
        user, reply = (text(row.get(k)) for k in {"metamathqa": ("query", "response")}.get(spec.name, ("question", "answer")))
        reply = gsm8k_reply(reply) if spec.name == "gsm8k" else reply
        return (None, ((user, reply),)) if user and reply else None
    if spec.lang == "en":
        return from_messages(row.get("messages"))
    turns = messages(row, spec)  # the 0.6 Turkish readers: per-dataset filters and column names
    return (None, tuple(zip(turns[::2], turns[1::2]))) if turns else None


def family_stream(family, spec, selector, cache, limit, tok):
    """Conversations of one family, in file order. limit: most tokens in any reply (None = no limit)."""
    from .sft import Conversation, Turn
    with closing(stream_rows(spec, cache, prefetch=False)) as rows:
        for _, row in rows:
            if selector is not None and row.get("source") not in selector:
                continue
            got = pairs(spec, row)
            if got is None:
                continue
            system, turns = got
            if limit is not None and any(len(tok.encode(reply, add_special_tokens=False).ids) > limit for _, reply in turns):
                continue
            category = row.get("kategori") or row.get("task_type") or row.get("category") or row.get("source")
            yield Conversation(family, spec.lang, tuple(Turn(u, a) for u, a in turns), system, None if category is None else str(category))


WORD_PROBLEM_SHARE = .25  # of the algebra group: plain word problems from the math sets; the rest hold an equation, derivative or limit


def hard_negative_stream(total, conversations):
    """Conversations the language model must answer itself, though a tool head could take them for a tool call:
    algebra, calculus and word problems; poems and short creative pieces; base conversions. All carry decision=answer.

    conversations(family) -> iterable of Conversation. Turkish families are read first so English tops up what
    Turkish lacks; each of the three groups aims at total / 3 (+15% for rows the filters drop later). A row of a math
    family is algebra when it holds an equation, derivative or limit, a base conversion when labels says so, and
    otherwise a word problem (at most WORD_PROBLEM_SHARE of the algebra group); the other families are matched by
    labels.hard_negative_kind. Shortfalls show in the per-source counts."""
    from dataclasses import replace as swap

    from . import labels
    group_size = -(-int(total * 1.15) // len(labels.HARD_KINDS))
    found, word_problems = Counter(), Counter()  # (group, lang) -> rows; lang -> word problems

    def wanted(group, lang):
        return group_size - (found[group, "tr"] if lang == "en" else 0)

    for lang in ("tr", "en"):
        for family in HARD_FAMILIES[lang]:
            for scanned, conv in enumerate(conversations(family)):
                if scanned >= SCAN_LIMIT or all(found[g, lang] >= wanted(g, lang) for g in labels.HARD_KINDS):
                    break
                kind = labels.hard_negative_kind(conv.turns[-1].user, conv.lang)
                if family in MATH and kind not in ("algebra", "base_conversion"):
                    kind = "word_problem"
                group = "algebra" if kind == "word_problem" else kind
                if kind is None or found[group, lang] >= wanted(group, lang):
                    continue
                if kind == "word_problem":
                    if word_problems[lang] >= group_size * WORD_PROBLEM_SHARE:
                        continue
                    word_problems[lang] += 1
                found[group, lang] += 1
                last = swap(conv.turns[-1], decision="answer")
                yield swap(conv, source=f"hardneg/{kind}/{lang}", turns=(*conv.turns[:-1], last))


def public_streams(shares, budget, cache, counts, tok, variant="general", hard_negatives=0):
    """(family, token quota, conversations) for every family with a positive share, hard negatives first; a source that
    cannot be pinned is reported in counts under ('unavailable', name) and skipped."""
    pinned = {}

    def spec_for(family):
        name = FAMILIES[family][0]
        if name not in pinned:
            pinned[name], notes = pin(SFT_SPECS[name])
            for note in notes:
                print(f"Unavailable candidate: {note}", flush=True)
        if pinned[name] is None:
            counts["unavailable", family] += 1
        return pinned[name]

    def stream(family, rows=None, stride=1):
        spec = spec_for(family)
        if spec is None:
            return iter(())
        rows_iter = family_stream(family, spec, FAMILIES[family][1], cache, MAX_REPLY_TOKENS.get(family), tok)
        return islice(rows_iter, 0, None, stride) if rows is None else islice(rows_iter, 0, rows * stride, stride)

    streams = [("hardneg", None, hard_negative_stream(hard_negatives, stream))] if hard_negatives else []
    for family, share in shares.items():
        if share > 0:
            streams.append((family, int(share * budget), stream(family, *READING[variant]) if family == "reading" else stream(family)))
    return streams
