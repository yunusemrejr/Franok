"""Franok 2 data pipeline checks, no network: .venv/bin/python -m tests.v2_data"""
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from franok.echo import PICK_CLASSES, PLAN_CLASSES
from training.sixth.prepare import DEFAULT
from training.sixth.sft import HeldoutIndex
from training.sixth.tokenizer import ASSISTANT, BOS, END, PAD, USER
from training.v2 import labels, sft, sources

TOK = Tokenizer.from_file("work/v8/exports/tokenizer.json")
NONE = 255


def test_level():
    cases = [
        ("Explain gravity like I'm five", "en", "simple"), ("ELI5: how does TCP work?", "en", "simple"),
        ("Can you explain it in simple terms?", "en", "simple"), ("Explain DNS for a child", "en", "simple"),
        ("I'm a beginner, what is a loop?", "en", "standard"),  # "beginner" alone is not "for a beginner"
        ("Give a rigorous proof that sqrt(2) is irrational", "en", "technical"),
        ("A technical, in depth comparison of B-trees and LSM trees", "en", "technical"),
        ("Write a formal email to my landlord", "en", "standard"),
        ("Contact technical support", "en", "standard"),
        ("Explain it in simple terms but rigorously", "en", "standard"),  # both asked: contradictory
        ("What is the capital of France?", "en", "standard"),
        ("Bunu basitçe anlat", "tr", "simple"), ("Çocuğa anlatır gibi açıkla", "tr", "simple"),
        ("Sade bir dille anlatır mısın?", "tr", "simple"), ("ELI5 TCP nedir?", "tr", "simple"),
        ("Teknik ve ayrıntılı bir açıklama istiyorum", "tr", "technical"), ("TEKNİK olarak açıkla", "tr", "technical"),
        ("Sadece kısa yaz", "tr", "standard"),  # "sadece" (only) is not "sade"
        ("Fransa'nın başkenti neresi?", "tr", "standard"),
    ]
    for text, lang, want in cases:
        assert labels.level(text, lang) == want, (text, labels.level(text, lang), want)
    try:
        labels.level("hi", "de")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown language must fail")


def test_reasoning():
    assert labels.reasoning("1. Add the numbers.\n2. Divide by two.") == "direct"  # a procedure is format=steps, not worked reasoning
    assert labels.reasoning("Step 1: factor.\nStep 2: cancel.") == "stepwise"
    assert labels.reasoning("Adım 1: topla.\nAdım 2: böl.") == "stepwise"
    assert labels.reasoning("x + 3 = 7\nx = 7 - 3\nx = 4") == "stepwise"  # three equation lines
    assert labels.reasoning("x + 3 = 7\nx = 4") == "direct"
    assert labels.reasoning("1. Mars\n2. Venus\n3. Earth") == "direct"  # a list of items is not worked steps
    assert labels.reasoning("1. Mercury is the smallest planet.\n2. Venus is the hottest planet.") == "direct"
    assert labels.reasoning("1. Add 3 + 4 = 7.\n2. Double it: 7 * 2 = 14.") == "stepwise"  # numbered lines that compute
    assert labels.reasoning("Call 555-1234 or see the 1990-2000 report.") == "direct"
    assert labels.reasoning("```python\nx = 1\ny = 2\nz = x + y\n```") == "direct"  # code is not a worked solution
    assert labels.reasoning("1. Only one item.") == "direct"
    assert labels.reasoning("The answer is 4.") == "direct"
    assert labels.reasoning("Total = 12 apples\nCost = 5 dollars\nDone = yes") == "direct"  # equations hold words


def reply_modes(text):
    enc = TOK.encode(text, add_special_tokens=False)
    return enc, [labels.MODES[m] for m in labels.token_modes(text, enc.offsets)]


def test_modes():
    text = ("Use this:\n```python\nx = 1\nprint(x)\n```\nThe area is $\\pi r^2$ and it costs $5 or $10.\n"
            "- first\n* second\n3. third\nx = 2y + 3\n\\[\na^2 + b^2\n\\]\nDone.")
    got = {(a, b): m for a, b, m in labels.mode_spans(text)}
    pieces = [(text[a:b], m) for (a, b), m in got.items()]
    assert ("```python\nx = 1\nprint(x)\n```\n", "code") in pieces
    assert ("$\\pi r^2$", "math") in pieces
    assert ("- first\n* second\n3. third\n", "list") in pieces
    assert ("x = 2y + 3\n\\[\na^2 + b^2\n\\]\n", "math") in pieces
    assert not any(m == "math" and "$5" in s for s, m in pieces), "currency is not math"
    assert pieces[0] == ("Use this:\n", "prose") and pieces[-1] == ("Done.", "prose")
    assert "".join(s for s, _ in pieces) == text, "spans cover the text exactly"
    unclosed = labels.mode_spans("a\n```\ncode with no end")
    assert unclosed[-1][2] == "code" and unclosed[-1][1] == len("a\n```\ncode with no end")
    # per-token labels: the label at position t is the mode of token t+1
    enc, modes = reply_modes(text)
    out = labels.reply_mode_labels(text, enc.offsets)
    assert len(out) == len(enc.ids) + 1 and out[-1] == NONE
    for t in range(len(enc.ids)):
        assert out[t] == labels.MODE_INDEX[modes[t]], t  # position t (counting ASSISTANT as 0) names token t
    assert modes[0] == "prose" and "code" in modes and "math" in modes and "list" in modes
    assert out[0] == labels.MODE_INDEX["prose"]  # ASSISTANT sits before the reply: it names the first reply token


def fixture():
    c = sft.Conversation
    t = sft.Turn
    return [
        c("everyday", "en", (t("Hi there!", "Hello! How can I help you today?"),)),
        c("math", "en", (t("What is 12 times 3? Show your steps.", "1. Multiply 12 by 3: 12 * 3 = 36.\n2. Check: 36 / 3 = 12.\nThe answer is 36."),)),
        c("tr-chat", "tr", (t("Merhaba, bugün hava nasıl?", "Merhaba! Hava durumunu göremiyorum ama sana başka konuda yardımcı olabilirim."),
                            t("Peki Ankara'nın nüfusu kaç?", "Ankara'nın nüfusu yaklaşık beş milyondur."))),
        c("code", "en", (t("Write a function that adds two numbers.", "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```"),)),
        c("teacher/levels", "en", (t("Explain recursion", "A function that calls itself until a stop condition.", level="simple", reasoning="direct"),),
          system="You are a patient tutor."),
        c("decisions/chart", "en", (t("Make a chart of sales", "[chart]", spans=((16, 21, "value"),),
                                      plan=("transform", "chart", "value", None, None), learn=False),)),
        c("decisions/plain", "en", (t("Open the door", None, plan=("chat", "answer", None, None, None)),)),
    ]


def build_fixture(guard=None, val_fraction=0.3):
    tests = HeldoutIndex([])
    streams = [("fixture", None, fixture())]
    return sft.build(streams, TOK, guard, tests, seed=7, val_fraction=val_fraction)


def test_rows():
    train, val, counts = build_fixture(val_fraction=0.0)
    assert not val and counts["fixture", "tokens"] == sum(len(e.ids) for e in train)
    assert counts["everyday", "kept"] == counts["decisions/plain", "kept"] == 1
    by_source = {e.source: e for e in train}
    for e in train:
        assert e.ids.dtype == np.uint16 and e.mask.dtype == np.uint8 and e.labels.dtype == np.uint8
        assert e.labels.shape == (len(e.ids), sft.COLUMNS) and e.ids[0] == BOS
    # everyday: heads sit on ASSISTANT only, the mask covers exactly the reply and its END
    e = by_source["everyday"]
    a = int(np.flatnonzero(e.ids == ASSISTANT)[0])
    assert list(np.flatnonzero(e.mask)) == list(range(a + 1, len(e.ids))) and e.ids[-1] == END
    assert e.mask[:a + 1].sum() == 0
    heads = e.labels[:, :sft.MODE_COLUMN]
    assert (heads[np.arange(len(e.ids)) != a] == NONE).all() and (heads[a] != NONE).sum() >= 5
    assert heads[a, 5] == labels.LEVELS.index("standard") and heads[a, 6] == labels.REASONING.index("direct")
    assert PLAN_CLASSES["length"][heads[a, 3]] in ("brief", "short")
    mode = e.labels[:, sft.MODE_COLUMN]
    assert (mode[:a] == NONE).all() and (mode[a:len(e.ids) - 2] == labels.MODE_INDEX["prose"]).all() and mode[-2] == mode[-1] == NONE
    assert (e.labels[:, sft.PICK_COLUMN][a:] == NONE).all()
    # the steps reply is labelled stepwise, and its level comes from the user text
    m = by_source["math"]
    assert m.labels[int(np.flatnonzero(m.ids == ASSISTANT)[0]), 6] == labels.REASONING.index("stepwise")
    # two turns: two ASSISTANT positions with their own heads
    tr = by_source["tr-chat"]
    positions = np.flatnonzero(tr.ids == ASSISTANT)
    assert len(positions) == 2 and (tr.labels[positions, 1] != NONE).all()
    user_ids = np.flatnonzero(tr.ids == USER)
    assert tr.mask[user_ids].sum() == 0 and tr.mask[positions].sum() == 0 and (tr.mask[positions + 1] == 1).all()
    # code reply: the fenced block is code, labels shifted by one
    c = by_source["code"]
    modes = c.labels[:, sft.MODE_COLUMN]
    assert labels.MODE_INDEX["code"] in set(modes.tolist()) and labels.MODE_INDEX["prose"] in set(modes.tolist())
    # explicit teacher fields beat the rules; the system text is encoded
    t = by_source["teacher/levels"]
    at = int(np.flatnonzero(t.ids == ASSISTANT)[0])
    assert t.labels[at, 5] == labels.LEVELS.index("simple") and t.ids[2] == 7 and t.ids[3] != END
    # maker row: explicit plan names, pick tags on the value span, reply kept out of the LM mask
    d = by_source["decisions/chart"]
    at = int(np.flatnonzero(d.ids == ASSISTANT)[0])
    assert PLAN_CLASSES["decision"][d.labels[at, 1]] == "chart" and d.mask.sum() == 0
    picks = d.labels[:, sft.PICK_COLUMN]
    assert PICK_CLASSES.index("value") in set(picks.tolist())
    # open final turn: the row ends at ASSISTANT with heads and no reply
    o = by_source["decisions/plain"]
    assert o.ids[-1] == ASSISTANT and o.mask.sum() == 0 and o.labels[-1, 6] == NONE and o.labels[-1, 1] != NONE
    # written arrays round-trip with the contract shapes and dtypes
    with tempfile.TemporaryDirectory() as tmp:
        stats = sft.write_split(Path(tmp), train)
        n = stats["rows"]
        tokens = np.fromfile(Path(tmp) / "tokens.u16", "<u2").reshape(n, sft.SEQ)
        mask = np.fromfile(Path(tmp) / "mask.u8", np.uint8).reshape(n, sft.SEQ)
        lab = np.fromfile(Path(tmp) / "labels.u8", np.uint8).reshape(n, sft.SEQ, sft.COLUMNS)
        assert stats["conversations"] == len(train) and int(mask.sum()) == stats["loss_tokens"] == sum(int(e.mask.sum()) for e in train)
        assert (tokens == BOS).sum() == len(train)  # one BOS per conversation, nothing split
        assert (lab[tokens == PAD] == NONE).all() and (mask[tokens == PAD] == 0).all()
        assert stats["tokens"] == int((tokens != PAD).sum())


def test_compute_is_pure_arithmetic():
    def decision(user, reply):
        conv = sft.Conversation("x", "en", (sft.Turn(user, reply),))
        e = sft.encode(TOK, conv, None)
        return PLAN_CLASSES["decision"][e.labels[int(np.flatnonzero(e.ids == ASSISTANT)[0]), 1]], \
            labels.REASONING[e.labels[int(np.flatnonzero(e.ids == ASSISTANT)[0]), 6]]
    assert decision("calculate 12 * 7", "84")[0] == "compute"
    for user in ("solve 2x+3=11", "Find the derivative of x^2 sin x", "A shop sells 3 pens for 12 dollars. How much do 7 pens cost?"):
        assert decision(user, "x = 4")[0] != "compute", user
    assert decision("solve 2x+3=11", "2x = 11 - 3\nx = 8 / 2\nx = 4")[1] == "stepwise"
    bad = sft.Conversation("t", "en", (sft.Turn("solve 2x+3=11", "x = 4", decision="compute"),))
    train, _, counts = sft.build([("t", None, [bad])], TOK, None, HeldoutIndex([]), 1, 0.0)
    assert not train and counts["t", "dropped_invalid"] == 1


def test_mask_matches_chat_layout():
    from training.sixth.prepare import chat_ids
    user, reply = TOK.encode("Hello", add_special_tokens=False).ids, TOK.encode("Hi", add_special_tokens=False).ids
    system = TOK.encode(DEFAULT["en"], add_special_tokens=False).ids
    conv = sft.Conversation("x", "en", (sft.Turn("Hello", "Hi"),))
    e = sft.encode(TOK, conv, system)
    ids, mask = chat_ids("en", [user, reply], system)
    assert e.ids.tolist() == ids and e.mask.tolist() == list(mask)


def test_dedup_and_guard():
    dup = [sft.Conversation("a", "en", (sft.Turn("Hello  World?", "Hi."),)), sft.Conversation("b", "en", (sft.Turn("hello world", "hi"),)),
           sft.Conversation("c", "en", (sft.Turn("Which planet has the Great Red Spot?", "Jupiter."),)),
           sft.Conversation("d", "en", (sft.Turn("Tell me: which planet has the Great Red Spot? Quick please.", "Jupiter."),)),
           sft.Conversation("e", "en", (sft.Turn("Is the sea salty?", "Yes."),))]
    guard = sft.EvalGuard(["Which planet has the Great Red Spot?"])
    train, val, counts = sft.build([("t", None, dup)], TOK, guard, HeldoutIndex([]), 1, 0.0)
    assert [e.source for e in train] == ["a", "e"], [e.source for e in train]
    assert counts["b", "dropped_duplicate"] == 1 and counts["c", "dropped_eval_prompt"] == 1 and counts["d", "dropped_eval_prompt"] == 1
    # 8-grams: half of the prompt's grams shared flags a long paraphrase-free copy; a different question passes
    long_prompt = "Please summarize the following passage about rivers in exactly three short sentences for a young reader today"
    g = sft.EvalGuard([long_prompt])
    assert g.matches(long_prompt + " thanks") and g.matches("hey " + long_prompt)
    assert not g.matches("Please summarize the following passage about mountains in exactly two paragraphs for an expert")
    assert sft.EvalGuard.from_file(Path("/nonexistent/prompts.jsonl")) is None
    real = sft.EvalGuard.from_file(Path("eval/v2/prompts.jsonl"))
    if real is not None:
        first = json.loads(Path("eval/v2/prompts.jsonl").read_text().splitlines()[0])["prompt"]
        assert real.matches(first) and not real.matches("Zorlu bir akşam yemeği için tarif öner")


def test_packing():
    rng = random.Random(3)
    items = [sft.Encoded(str(i), "en", np.zeros(n, np.uint16), np.zeros(n, np.uint8), np.zeros((n, sft.COLUMNS), np.uint8))
             for i, n in enumerate(rng.choice([20, 90, 300, 700, 1200, 2048]) for _ in range(300))]
    rows = list(sft.pack(items, 2048))
    assert sorted(int(e.source) for r in rows for e in r) == list(range(300)), "every conversation lands in exactly one row"
    assert all(sum(len(e.ids) for e in r) <= 2048 for r in rows)
    used = sum(len(e.ids) for e in items) / (2048 * len(rows))
    assert used > 0.9, used
    try:
        list(sft.pack([sft.Encoded("x", "en", np.zeros(2049, np.uint16), np.zeros(2049, np.uint8), np.zeros((2049, 9), np.uint8))]))
    except ValueError:
        pass
    else:
        raise AssertionError("an over-long conversation must not be split or silently kept")


def test_too_long_and_invalid():
    long = sft.Conversation("long", "en", (sft.Turn("Tell me a story " * 40, "Once upon a time. " * 400),))
    bad = [sft.Conversation("lang", "de", (sft.Turn("Hallo", "Hi"),)),
           sft.Conversation("level", "en", (sft.Turn("Hi", "Hello", level="expert"),))]
    train, _, counts = sft.build([("t", None, [long, *bad])], TOK, None, HeldoutIndex([]), 1, 0.0)
    assert not train and counts["long", "dropped_too_long"] == 1 and counts["lang", "dropped_invalid"] == 1 and counts["level", "dropped_invalid"] == 1


def test_teacher_jsonl():
    rows = [dict(source="qwen-explain", lang="en", system="Be brief.", level="technical", reasoning="stepwise", decision="clarify",
                 turns=[dict(user="Explain entropy", assistant="Which kind do you mean?")]),
            dict(source="qwen-tr", lang="tr", turns=[dict(user="Selam", assistant="Merhaba!"), dict(user="Nasılsın?", assistant="İyiyim.")]),
            dict(source="bad", lang="fr", turns=[dict(user="a", assistant="b")]),
            dict(source="bad", lang="en", turns=[]),
            dict(lang="en", turns=[dict(user="a", assistant="b")]),
            dict(source="bad", lang="en", level="expert", turns=[dict(user="a", assistant="b")])]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
        counts = Counter()
        convs = list(sft.read_jsonl(path, "teacher", counts))
    assert [c.source for c in convs] == ["teacher/qwen-explain", "teacher/qwen-tr"] and counts["teacher/t.jsonl", "dropped_malformed"] == 5
    last = convs[0].turns[-1]
    assert (last.level, last.reasoning, last.decision) == ("technical", "stepwise", "clarify") and convs[0].system == "Be brief."
    assert convs[1].turns[0].level is None  # earlier turns take the rules
    train, _, _ = sft.build([("teacher", None, convs)], TOK, None, HeldoutIndex([]), 1, 0.0)
    e = next(x for x in train if x.source == "teacher/qwen-explain")
    at = int(np.flatnonzero(e.ids == ASSISTANT)[0])
    assert PLAN_CLASSES["decision"][e.labels[at, 1]] == "clarify" and e.labels[at, 6] == labels.REASONING.index("stepwise")


def test_decision_rows():
    convs = list(sft.decision_rows(random.Random(1), "en", 0.01, 20, 20))
    assert convs and {c.source.split("/")[0] for c in convs} == {"decisions"}
    train, _, counts = sft.build([("decisions", None, convs)], TOK, None, HeldoutIndex([]), 1, 0.0)
    assert train and sum(n for (_, what), n in counts.items() if what == "kept") == len(train)
    chart = [e for e in train if e.source == "decisions/chart"]
    assert chart and all(e.mask.sum() == 0 for e in chart)
    assert any(PICK_CLASSES.index("topic") in set(e.labels[:, sft.PICK_COLUMN].tolist()) for e in chart)


def test_sources():
    for entries in (sources.CPT, sources.LOGIC):
        specs = sources.flat(entries)
        names = {s.name for s in specs}
        total = sum((e[0] if isinstance(e, tuple) else e).share for e in entries)
        assert abs(total - 1.0) < 1e-9, total
        assert all(s.license for s in specs) and len(names) == len(entries)
    shares = sources.normalize({"a": .5, "python-code": .25, "evol-code": .25}, {"a", "python-code"})
    assert abs(sum(shares.values()) - 1) < 1e-9 and abs(shares["python-code"] - .5) < 1e-9, shares  # the code group keeps its 50%
    dead = sources.normalize({"a": .5, "b": .3, "python-code": .1, "evol-code": .1}, {"a", "b"})
    assert abs(dead["a"] - .625) < 1e-9 and abs(dead["b"] - .375) < 1e-9, dead  # a dead group's mass goes to the rest


def test_hard_negative_kind():
    from training.v2 import labels
    cases = [("Solve for x: 5x + 7 = 42", "en", "algebra"), ("Solve for $x$: $2x + 3 = 11$", "en", "algebra"),
             ("3x + 5 = 26 ise x kaçtır?", "tr", "algebra"), ("What is f'(0) if f(x) = x^2?", "en", "algebra"),
             ("Write three lines of poetry about rain", "en", "creative"), ("Yağmur hakkında bir şiir yaz", "tr", "creative"),
             ("Convert 255 to binary", "en", "base_conversion"), ("255 sayısını ikilik tabana çevir", "tr", "base_conversion"),
             ("What is $101_2$ in base 10?", "en", "base_conversion"), ("What is 1/2 as a decimal?", "en", None),
             ("2 den 7 çıkınca onluklar 4 kalmıştı", "tr", None), ("What is the capital of France?", "en", None),
             ("Make a chart of sales by month", "en", None)]
    for text, lang, kind in cases:
        assert labels.hard_negative_kind(text, lang) == kind, text
    assert labels.hard_negative_kind("Solve for x: " + "word " * 100, "en") is None  # a long message is a document


def test_hard_negative_stream():
    from collections import Counter
    from training.v2 import sources
    from training.v2.sft import Conversation, Turn

    def conv(family, lang, user):
        return Conversation(family, lang, (Turn(user, "Fine."),))
    data = {"metamath": [conv("metamath", "en", "Solve for x: 2x + 3 = 11"), conv("metamath", "en", "Tom has 3 apples and buys 4 more. How many now?"),
                         conv("metamath", "en", "What is $101_2$ in base 10?"), conv("metamath", "en", "Ann has 2 pens and finds 5 more. How many?")],
            "magpie": [conv("magpie", "en", "Write a haiku about autumn"), conv("magpie", "en", "What is the capital of France?")],
            "marul": [conv("marul", "tr", "Bana bir şiir yazar mısın?")]}
    families = sources.HARD_FAMILIES
    sources.HARD_FAMILIES = {"tr": ("marul",), "en": ("metamath", "magpie")}
    try:
        got = list(sources.hard_negative_stream(6, lambda family: data[family]))
    finally:
        sources.HARD_FAMILIES = families
    assert Counter(c.source for c in got) == {"hardneg/creative/tr": 1, "hardneg/algebra/en": 1, "hardneg/word_problem/en": 1,
                                              "hardneg/base_conversion/en": 1, "hardneg/creative/en": 1}
    assert all(c.turns[-1].decision == "answer" for c in got)
    assert data["metamath"][0].turns[-1].decision is None  # the input conversations are not changed


def test_old_test_exemption():
    from training.sixth.sft import HeldoutIndex
    from training.v2.sft import Conversation, Turn, old_test_hit
    index = HeldoutIndex([("hi", ("hi",), ()), ("describe photosynthesis chloroplast thylakoid", ("describe", "photosynthesis", "chloroplast", "thylakoid"), ())])

    def hit(user):
        return old_test_hit(Conversation("t", "en", (Turn(user, "ok"),)), index)
    assert hit("hi") is None  # a one-word greeting that is also a test item is kept
    assert hit("describe photosynthesis chloroplast thylakoid") == "test_exact"  # a longer test item is leakage
    assert hit("something else entirely") is None


def test_reading_rows():
    from training.v2 import sources
    context = "Paris is the capital of France. It lies on the Seine. The city has two million residents."
    answer = {"text": ["the Seine"], "answer_start": [context.index("the Seine")]}
    assert sources.answer_sentence(context, answer) == "It lies on the Seine."
    assert sources.answer_sentence(context, {"text": ["France. It lies"], "answer_start": [context.index("France. It")]}) is None
    spec = sources.SFT_SPECS["squad"]
    got = sources.pairs(spec, {"context": context, "question": "Where does Paris lie?", "answers": answer})
    assert got == (None, ((f"{context}\n\nWhere does Paris lie?", "It lies on the Seine."),))
    assert spec.repo == "rajpurkar/squad" and "/train-" in spec.pattern and "validation" not in spec.pattern  # the train split only
    assert sources.READING["general"][0] == 12_000 and sources.READING["logic"][0] == 4_000
    assert all(sources.SFT_SHARES[v]["reading"] > 0 for v in ("general", "logic"))


def test_teacher_topic_guard():
    from training.v2.teacher import load_eval
    evals = load_eval()
    def hit(*terms):
        return evals.topic_overlap(dict(topic=" / ".join(terms), terms=list(terms)))
    for terms in (("mass", "weight"), ("virus", "bacteria"), ("kütle", "ağırlık"), ("hava durumu", "iklim"), ("how rainbows form",)):
        assert hit(*terms) == "eval_topic", terms
    for terms in (("its", "it’s"), ("TCP", "IP"), ("pH ölçeği",), ("lava", "magma")):
        assert hit(*terms) is None, terms


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("tests.v2_data passed")
