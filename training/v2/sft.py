"""Build Franok 2 SFT rows: whole conversations packed into rows of 2048 tokens, with reply masks and Helm labels.

python -m training.v2.sft --variant {general,logic} --out DIR [--teacher JSONL ...] [--logic JSONL ...]

Writes DIR/{train,val}/{tokens.u16 [N,2048], mask.u8 [N,2048], labels.u8 [N,2048,9]} (little-endian, C order) and
DIR/stats.json. mask is 1 on reply tokens and their END. labels columns: the seven turn heads (intent, decision,
format, length, tone, level, reasoning) at each ASSISTANT token, then mode (the mode of the next token, at every
position from ASSISTANT to the last reply token), then pick (on user tokens); 255 means no label.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from franok.echo import PICK_CLASSES, PLAN_CLASSES, PLAN_HEADS
from training.fifth.filter import load_tests
from training.fourth.filter import words
from training.seventh.synth import calculate
from training.sixth.prepare import DEFAULT, chat_ids
from training.sixth.sft import HeldoutIndex, rejection
from training.sixth.tokenizer import ASSISTANT, END, PAD, USER
from training.seventh.data import NO_SYSTEM

from . import labels
from .labels import LEVELS, MODES, NONE, REASONING

SEQ = 2048
TURN_HEADS = (*PLAN_HEADS, "level", "reasoning")
MODE_COLUMN, PICK_COLUMN = len(TURN_HEADS), len(TURN_HEADS) + 1
COLUMNS = PICK_COLUMN + 1
CLASSES = {**PLAN_CLASSES, "level": LEVELS, "reasoning": REASONING}
INDEX = {head: {name: i for i, name in enumerate(names)} for head, names in CLASSES.items()}
DECISION_COLUMN = PLAN_HEADS.index("decision")
GRAM = 8
MAKERS, NEGATIVES = 4000, 3000  # per language at scale 1: the 0.7 maker requests and look-alike negatives
MIN_CONTAINED_WORDS = 4  # a shorter eval prompt must match a whole user turn; it would hit too many rows inside longer text


@dataclass(frozen=True)
class Turn:
    """One user message and its reply. reply None leaves the turn open: the row ends at ASSISTANT (heads only)."""
    user: str
    reply: str | None
    spans: tuple = ()      # (start, end, kind) in user, for the Pick head
    plan: tuple | None = None  # five 0.7 head names (None = no label) instead of the rules; length still comes from the reply
    learn: bool = True     # False keeps the reply out of the language-model mask
    level: str | None = None
    reasoning: str | None = None
    decision: str | None = None


@dataclass(frozen=True)
class Conversation:
    source: str
    lang: str
    turns: tuple
    system: str | None = None
    category: str | None = None


@dataclass
class Encoded:
    source: str
    lang: str
    ids: np.ndarray     # uint16 [n]
    mask: np.ndarray    # uint8 [n]
    labels: np.ndarray  # uint8 [n, COLUMNS]


class Rejected(Exception):
    """A conversation dropped for the reason in args[0]; it is counted, never silent."""


def fingerprint(conv):
    h = hashlib.blake2b(digest_size=16)
    for text in (conv.system or "", *(t for turn in conv.turns for t in (turn.user, turn.reply or ""))):
        h.update(" ".join(words(text)).encode())
        h.update(b"\x00")
    return h.digest()


class EvalGuard:
    """Drops text that matches a held-out eval prompt or reference answer: same normalized words, or >= half of the shorter side's 8-grams."""

    def __init__(self, prompts):
        self.exact, self.contained, self.sizes, self.index = set(), defaultdict(list), [], defaultdict(set)
        for prompt in prompts:
            w = tuple(words(prompt))
            if not w:
                continue
            self.exact.add(w)
            if len(w) >= MIN_CONTAINED_WORDS:
                self.contained[w[0]].append(w)
            grams = self.grams(w)
            self.sizes.append(len(grams))
            for gram in grams:
                self.index[gram].add(len(self.sizes) - 1)

    @staticmethod
    def grams(w):
        return {w[i:i + GRAM] for i in range(len(w) - GRAM + 1)} if len(w) >= GRAM else ({w} if w else set())

    @classmethod
    def from_file(cls, path):
        if not path.is_file():
            print(f"warning: {path} not found; no eval prompts are protected", file=sys.stderr, flush=True)
            return None
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls([text for row in rows for text in (row["prompt"], row.get("reference")) if isinstance(text, str)])

    def matches(self, text):
        w = tuple(words(text))
        if w in self.exact:
            return True
        for i, word in enumerate(w):
            if any(w[i:i + len(p)] == p for p in self.contained.get(word, ())):
                return True
        grams = self.grams(w)
        hits = Counter(i for gram in grams for i in self.index.get(gram, ()))
        return any(n >= .5 * min(len(grams), self.sizes[i]) for i, n in hits.items())


NO_TESTS = HeldoutIndex([])
GREETING_WORDS = 2  # an exact match with a 0.x test turn this short is a greeting ("hi", "merhaba"), not leakage


def old_test_hit(conv, tests):
    """Why a user turn matches the 0.x test files (None if none does): exact matches of one or two words are exempt."""
    for turn in conv.turns:
        why = tests.contaminated(turn.user)
        if why and not (why == "test_exact" and len(words(turn.user)) <= GREETING_WORDS):
            return why
    return None


def check_conversation(conv):
    """Raises ValueError for a malformed conversation (an unexpected label name, an empty turn, a bad language)."""
    if conv.lang not in DEFAULT:
        raise ValueError(f"lang must be en or tr, not {conv.lang!r}")
    if not conv.turns or any(not t.user.strip() or (t.reply is not None and not t.reply.strip()) for t in conv.turns):
        raise ValueError("empty turn")
    if any(t.reply is None for t in conv.turns[:-1]):
        raise ValueError("only the last turn may be open")
    last = conv.turns[-1]
    for head, name in (("level", last.level), ("reasoning", last.reasoning), ("decision", last.decision)):
        if name is not None and name not in INDEX[head]:
            raise ValueError(f"{head} must be one of {tuple(INDEX[head])}, not {name!r}")
    if last.decision == "compute" and calculate(last.user, conv.lang) is None:
        raise ValueError("decision compute is for pure arithmetic the calculator can evaluate")


def turn_labels(turn, history, conv, reply_tokens):
    """The seven turn-head indices at this turn's ASSISTANT token."""
    if turn.plan is None:
        plan = [int(x) for x in labels.seventh.plan_labels(turn.user, turn.reply or "", history, conv.lang, reply_tokens or 0, conv.category)]
        if reply_tokens is None:
            plan[3] = NONE
    else:
        intent, decision, form, _, tone = turn.plan
        length = None if reply_tokens is None else PLAN_CLASSES["length"][labels.seventh.reply_length(reply_tokens)]
        plan = list(labels.named(intent, decision, form, length, tone))
    if turn.decision is not None:
        plan[DECISION_COLUMN] = INDEX["decision"][turn.decision]
    level = turn.level or labels.level(turn.user, conv.lang)
    steps = NONE if turn.reply is None else INDEX["reasoning"][turn.reasoning or labels.reasoning(turn.reply)]
    return [*plan, INDEX["level"][level], steps]


def encode(tok, conv, system_ids, seq=SEQ):
    """Token ids, loss mask and [n, 9] labels of one conversation in the chat layout of training.sixth.prepare."""
    texts = [t for turn in conv.turns for t in (turn.user, turn.reply) if t is not None]
    encodings = iter(tok.encode_batch(texts, add_special_tokens=False))
    done = [(next(encodings), turn, None if turn.reply is None else next(encodings)) for turn in conv.turns]
    parts = [x for user, _, reply in done for x in (user.ids, *(() if reply is None else (reply.ids,)))]
    closed = len(parts) - len(parts) % 2
    ids, mask = chat_ids(conv.lang, parts[:closed], system_ids)
    if closed != len(parts):  # the open last turn
        ids = [*ids, USER, *parts[-1], END, ASSISTANT]
        mask = bytearray(mask) + bytes(len(parts[-1]) + 3)
    if len(ids) > seq:
        raise Rejected("too_long")
    out = np.full((len(ids), COLUMNS), NONE, np.uint8)
    pos, history = 2 + (len(system_ids) + 2 if system_ids is not None else 0), []
    for user, turn, reply in done:
        u = len(user.ids)
        picks = labels.tags(tok, turn.user, list(turn.spans))
        if picks is None:
            raise Rejected("misaligned_span")
        out[pos + 1:pos + 1 + u, PICK_COLUMN] = picks[1]
        a = pos + u + 2
        if ids[pos] != USER or ids[a] != ASSISTANT:
            raise AssertionError("chat layout does not match the label positions")
        out[a, :MODE_COLUMN] = turn_labels(turn, history, conv, None if reply is None else len(reply.ids))
        if reply is not None:
            r = len(reply.ids)
            out[a:a + r + 1, MODE_COLUMN] = labels.reply_mode_labels(turn.reply, reply.offsets)
            if not turn.learn:
                mask[a + 1:a + r + 2] = bytes(r + 1)
            history.append((turn.user, turn.reply))
            pos = a + r + 2
    return Encoded(conv.source, conv.lang, np.asarray(ids, np.uint16), np.frombuffer(bytes(mask), np.uint8).copy(), out)


def system_for(conv, tok, rng):
    """Ids of the conversation's own system text, else the default prompt (without it for NO_SYSTEM of the rows)."""
    if conv.system is not None:
        return tok.encode(conv.system, add_special_tokens=False).ids
    return None if rng.random() < NO_SYSTEM else tok.encode(DEFAULT[conv.lang], add_special_tokens=False).ids


def pack(items, seq=SEQ, window=16):
    """Best-fit packing into rows of at most seq tokens; each conversation goes whole into one row.

    Keeps `window` rows open and emits the fullest when a new one is needed, so input order barely matters."""
    rows = []  # [free, items]
    for item in items:
        n = len(item.ids)
        if n > seq:
            raise ValueError(f"a conversation of {n} tokens does not fit a row of {seq}")
        fits = [r for r in rows if r[0] >= n]
        if fits:
            row = min(fits, key=lambda r: r[0])
        else:
            if len(rows) >= window:
                full = min(rows, key=lambda r: r[0])
                rows.remove(full)
                yield full[1]
            row = [seq, []]
            rows.append(row)
        row[0] -= n
        row[1].append(item)
    for _, members in sorted(rows, key=lambda r: r[0]):
        yield members


def write_split(directory, items, seq=SEQ):
    """Pack items and write the three arrays; returns the label and size statistics of what was written."""
    directory.mkdir(parents=True, exist_ok=True)
    stats = dict(rows=0, tokens=0, loss_tokens=0, conversations=0, positions=Counter())
    with (directory / "tokens.u16").open("wb") as tokens, (directory / "mask.u8").open("wb") as masks, \
            (directory / "labels.u8").open("wb") as lab:
        for members in pack(items, seq):
            row_t, row_m = np.full(seq, PAD, "<u2"), np.zeros(seq, np.uint8)
            row_l = np.full((seq, COLUMNS), NONE, np.uint8)
            at = 0
            for e in members:
                n = len(e.ids)
                row_t[at:at + n], row_m[at:at + n], row_l[at:at + n] = e.ids, e.mask, e.labels
                at += n
                stats["positions"]["source", e.source] += n
            tokens.write(row_t.tobytes())
            masks.write(row_m.tobytes())
            lab.write(row_l.tobytes())
            stats["rows"] += 1
            stats["tokens"] += at
            stats["loss_tokens"] += int(row_m.sum())
            stats["conversations"] += len(members)
            for column, head in enumerate((*TURN_HEADS, "mode", "pick")):
                names = CLASSES.get(head) or (MODES if head == "mode" else PICK_CLASSES)
                values, counts = np.unique(row_l[:, column], return_counts=True)
                for v, c in zip(values, counts):
                    if v != NONE:
                        stats["positions"][head, names[v]] += int(c)
    return stats


def nest(counter):
    out = {}
    for key, n in sorted(counter.items(), key=lambda kv: str(kv[0])):
        node = out
        for part in key[:-1]:
            node = node.setdefault(part, {})
        node[key[-1]] = n
    return out


def build(streams, tok, guard, tests, seed, val_fraction, seq=SEQ):
    """Filter, deduplicate and encode conversations; returns (train, val, counts).

    streams: (family, token quota or None, conversations). A family stops being read at its quota, so a quota bounds
    the download too; duplicates are removed across families."""
    rng = random.Random(seed)
    seen, train, val, counts = set(), [], [], Counter()
    for family, quota, conversations in streams:
        for conv in conversations:
            if quota is not None and counts[family, "tokens"] >= quota:
                break
            counts[conv.source, "input"] += 1
            try:
                check_conversation(conv)
                turns = [t for turn in conv.turns for t in (turn.user, turn.reply) if t is not None]
                if reason := rejection(turns, conv.lang, NO_TESTS) or old_test_hit(conv, tests):
                    raise Rejected(reason)
                if guard is not None and any(guard.matches(turn.user) for turn in conv.turns):
                    raise Rejected("eval_prompt")
                key = fingerprint(conv)
                if key in seen:
                    raise Rejected("duplicate")
                encoded = encode(tok, conv, system_for(conv, tok, rng), seq)
            except (Rejected, ValueError) as err:
                counts[conv.source, f"dropped_{err.args[0] if isinstance(err, Rejected) else 'invalid'}"] += 1
                continue
            seen.add(key)
            (val if int.from_bytes(key[:4], "little") / 2**32 < val_fraction else train).append(encoded)
            counts[conv.source, "kept"] += 1
            counts[family, "tokens"] += len(encoded.ids)
    return train, val, counts


def read_jsonl(path, family, counts):
    """Conversations of a teacher or logic JSONL file; a malformed line is counted and skipped.

    Line: {"source", "lang", "turns": [{"user", "assistant"}...], optional "system", "level", "reasoning", "decision"}.
    level, reasoning and decision apply to the last turn; earlier turns get the rule labels."""
    with Path(path).open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                pairs = [(t["user"], t["assistant"]) for t in row["turns"]]
                if not all(isinstance(x, str) for pair in pairs for x in pair) or not isinstance(row["source"], str):
                    raise ValueError("source, user and assistant must be strings")
                extra = {k: row.get(k) for k in ("level", "reasoning", "decision")}
                turns = tuple(Turn(u, a) for u, a in pairs[:-1]) + (Turn(*pairs[-1], **extra),)
                conv = Conversation(f"{family}/{row['source']}", row["lang"], turns, row.get("system"))
                check_conversation(conv)
            except (ValueError, KeyError, TypeError, IndexError) as err:
                counts[f"{family}/{Path(path).name}", "dropped_malformed"] += 1
                print(f"warning: {path}:{number}: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
                continue
            yield conv


def decision_rows(rng, lang, scale, makers, negatives):
    """The 0.7 synthetic decision conversations (makers, arithmetic, language, recall, negatives) as Conversations."""
    from training.seventh.data import synthetic
    for kind, turns, spans, names, learn in synthetic(rng, lang, scale, makers, negatives):
        earlier = tuple(Turn(u, a) for u, a in zip(turns[:-2:2], turns[1:-2:2]))
        final = dict(spans=tuple(spans), learn=learn)
        if names is None:
            final.update(plan=None)
        elif names == "negative":
            final.update(decision="answer")
        else:
            final.update(plan=names)
        yield Conversation(f"decisions/{kind}", lang, (*earlier, Turn(turns[-2], turns[-1], **final)))


def language_shares(items):
    """Turkish share of the rows: all conversations, loss tokens, and the math/logic/CS rows from the logic and teacher files."""
    total, tr = Counter(), Counter()
    for e in items:
        tracked = {"conversations": 1, "loss_tokens": int(e.mask.sum())}
        if e.source.split("/")[0] in ("logic", "teacher"):
            tracked["curated_conversations"] = 1
        for key, n in tracked.items():
            total[key] += n
            tr[key] += n * (e.lang == "tr")
    return {key: round(tr[key] / total[key], 4) if total[key] else None for key in ("conversations", "loss_tokens", "curated_conversations")}


def parse_shares(items, defaults):
    """Defaults overridden by NAME=FRACTION command-line items."""
    shares = dict(defaults)
    for item in items:
        name, _, value = item.partition("=")
        if name not in shares:
            raise SystemExit(f"--share: unknown family {name!r}; known: {', '.join(sorted(shares))}")
        try:
            shares[name] = float(value)
        except ValueError:
            raise SystemExit(f"--share {item!r}: expected NAME=FRACTION") from None
        if not 0 <= shares[name] <= 1:
            raise SystemExit(f"--share {item!r}: the fraction must be between 0 and 1")
    return shares


def main():
    from . import sources
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variant", choices=("general", "logic"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--teacher", nargs="*", default=[], type=Path, metavar="JSONL", help="teacher rows, all kept")
    p.add_argument("--logic", nargs="*", default=[], type=Path, metavar="JSONL", help="logic-puzzle rows, all kept")
    p.add_argument("--budget-tokens", type=int, help=f"public-data tokens to keep (default: {sources.SFT_BUDGET})")
    p.add_argument("--share", action="append", default=[], metavar="FAMILY=FRACTION", help="override a family's share of the budget")
    p.add_argument("--hard-negatives", type=int, default=3000, help="rows of algebra/calculus, creative and base-conversion requests labelled decision=answer (0 = none)")
    p.add_argument("--decision-scale", type=float, default=1.0, help="scales the 0.7 synthetic decision families")
    p.add_argument("--min-tr-logic", type=float, default=.06, help="logic variant: warn when Turkish rows from --logic/--teacher are below this share of all rows")
    p.add_argument("--val-fraction", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=2042)
    p.add_argument("--tokenizer", type=Path, default=Path("work/v8/exports/tokenizer.json"))
    p.add_argument("--eval-prompts", type=Path, default=Path("eval/v2/prompts.jsonl"))
    p.add_argument("--cache", type=Path, help="download folder (default OUT/downloads)")
    args = p.parse_args()
    if not 0 < args.val_fraction < 1 or args.decision_scale < 0:
        p.error("--val-fraction must be in (0, 1) and --decision-scale >= 0")
    for path in (*args.teacher, *args.logic):
        if not path.is_file():
            p.error(f"{path} is not a file")
    args.out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tokenizer))
    budget = args.budget_tokens or sources.SFT_BUDGET[args.variant]
    shares = parse_shares(args.share, sources.SFT_SHARES[args.variant])
    guard = EvalGuard.from_file(args.eval_prompts)
    tests, test_sha = load_tests()
    counts, rng = Counter(), random.Random(args.seed)
    scale = args.decision_scale * sources.DECISION_SCALE[args.variant]
    streams = [("teacher", None, (c for path in args.teacher for c in read_jsonl(path, "teacher", counts))),
               ("logic", None, (c for path in args.logic for c in read_jsonl(path, "logic", counts))),
               ("decisions", None, (c for lang in DEFAULT for c in decision_rows(rng, lang, scale, round(MAKERS * scale), round(NEGATIVES * scale))))]
    streams += sources.public_streams(shares, budget, args.cache or args.out / "downloads", counts, tok, args.variant, args.hard_negatives)
    train, val, built = build(streams, tok, guard, HeldoutIndex(tests), args.seed, args.val_fraction)
    counts.update(built)
    empty = sorted(f for f, share in shares.items() if share > 0 and not counts[f, "kept"])
    if empty:
        print(f"warning: no usable rows from {', '.join(empty)}", file=sys.stderr, flush=True)
    if not val:
        raise SystemExit("no validation rows: raise --val-fraction")
    random.Random(args.seed).shuffle(train)
    effective = language_shares(train + val)
    tr_logic = sum(e.lang == "tr" and e.source.split("/")[0] in ("logic", "teacher") for e in train + val) / (len(train) + len(val))
    if args.variant == "logic" and tr_logic < args.min_tr_logic:
        print(f"warning: Turkish logic/teacher rows are {tr_logic:.1%} of all rows, below the {args.min_tr_logic:.0%} reserve; "
              "add Turkish rows to --logic/--teacher", file=sys.stderr, flush=True)
    hard = {src: n for (src, what), n in sorted(counts.items()) if src.startswith("hardneg/") and what == "kept"}
    stats = dict(hard_negatives=dict(hard, total=sum(hard.values()), requested=args.hard_negatives),
                 turkish_share=dict(effective, logic_rows_of_all_rows=round(tr_logic, 4)),
                 eval_prompt_drops=sum(n for (_, what), n in counts.items() if what == "dropped_eval_prompt"), variant=args.variant, seq=SEQ, columns=["intent", "decision", "format", "length", "tone", "level", "reasoning", "mode", "pick"],
                 budget_tokens=budget, shares=shares, empty_families=empty, seed=args.seed, tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                 eval_prompts=None if guard is None else str(args.eval_prompts), heldout_tests_sha256=test_sha,
                 teacher_files=[str(x) for x in args.teacher], logic_files=[str(x) for x in args.logic])
    for split, items in (("train", train), ("val", val)):
        written = write_split(args.out / split, items)
        positions = written.pop("positions")
        stats[split] = dict(**written, source_tokens={k[1]: n for k, n in positions.items() if k[0] == "source"},
                            labels=nest(Counter({k: n for k, n in positions.items() if k[0] != "source"})))
    stats["per_source"] = nest(counts)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({s: {k: stats[s][k] for k in ("rows", "tokens", "loss_tokens", "conversations")} for s in ("train", "val")}), flush=True)


if __name__ == "__main__":
    main()
