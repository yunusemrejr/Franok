"""Seeded bilingual session recall, paired across Echo settings and the 0.5 baseline."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import random
import re

from training.extended.dialogue import DEFAULT

DEPTHS = (1024, 4096, 16384, 65536)
QUICK_DEPTHS = (192, 256, 384, 512)
NAMES = {
    "en": ("Maren", "Flynn", "Tessa", "Gareth", "Nola", "Blaine", "Leona", "Reid"),
    "tr": ("Ilgın", "Berkay", "Dicle", "Gökçe", "Yalın", "Selen", "Çınar", "İdil"),
}
NUMBERS = ("7139", "2864", "65371", "49826", "917305", "380642", "8514", "275069")
PHRASES = {
    "en": (
        "paper lantern",
        "silver sparrow",
        "quiet harbor",
        "cedar moon",
        "yellow compass",
        "copper kite",
    ),
    "tr": (
        "kâğıt fener",
        "gümüş serçe",
        "sessiz liman",
        "sedir ayı",
        "sarı pusula",
        "bakır uçurtma",
    ),
}
INTRO = {
    "en": "Please remember three details for later. The contact's name is {0}. The reference number is {1}. The phrase is {2}.",
    "tr": "Sonra sormak üzere üç bilgiyi aklında tut. İrtibat kişisinin adı {0}. Referans numarası {1}. Akılda tutulacak ifade {2}.",
}
ACK = {
    "en": "I'll keep those details in mind.",
    "tr": "Bu bilgileri aklımda tutacağım.",
}
QUESTIONS = {
    "en": (
        "What was the contact's name? Reply with the name only.",
        "What was the reference number? Reply with the number only.",
        "What was the phrase I asked you to remember? Reply with the phrase only.",
    ),
    "tr": (
        "İrtibat kişisinin adı neydi? Sadece adı yaz.",
        "Referans numarası neydi? Sadece numarayı yaz.",
        "Aklında tutmanı istediğim ifade neydi? Sadece ifadeyi yaz.",
    ),
}
FACTS = ("name", "number", "phrase")
LIMIT = 24


def turn(role, content):
    return dict(role=role, content=content)


def filler(paths):
    pools = {lang: [] for lang in NAMES}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for r in data["conversations"]:
                for u, a in zip(r["turns"][::2], r["turns"][1::2], strict=True):
                    if (u["role"], a["role"]) != ("user", "assistant"):
                        raise ValueError(
                            f"Expected alternating user/assistant turns in {path}"
                        )
                    if u["content"].strip() and a["content"].strip():
                        pools[r["lang"]].append([u, a])
        else:
            for lang, user, reply, _foil in data:
                if user.strip() and reply.strip():
                    pools[lang].append([turn("user", user), turn("assistant", reply)])
    if not all(pools.values()):
        raise ValueError("Need nonempty held-out filler turns in both languages")
    return pools


@contextmanager
def without_echo(model):
    recalls = [
        (block, block.recall) for block in model.blocks if block.recall is not None
    ]
    if not recalls:
        raise ValueError("The checkpoint needs at least one Echo block for an ablation")
    # Removing only the residual branch is equivalent to adding a zero output.
    try:
        for block, _ in recalls:
            block.recall = None
        yield
    finally:
        for block, recall in recalls:
            block.recall = recall


@dataclass
class Session:
    lang: str
    facts: tuple
    turns: list
    questions: list
    filler_pairs: int


def session(lang, seed, depth, pool, systems):
    rng = random.Random(seed)
    facts = (rng.choice(NAMES[lang]), rng.choice(NUMBERS), rng.choice(PHRASES[lang]))
    turns = [turn("user", INTRO[lang].format(*facts)), turn("assistant", ACK[lang])]
    questions = [turn("user", q) for q in QUESTIONS[lang]]
    leak = re.compile(
        r"(?<!\w)(?:"
        + "|".join(map(re.escape, (x.casefold() for x in facts)))
        + r")(?!\w)"
    )
    pool = [
        pair
        for pair in pool
        if not any(leak.search(t["content"].casefold()) for t in pair)
    ]
    if not pool:
        raise ValueError(f"No eligible filler pairs for {lang}")
    system = DEFAULT[lang]
    sizes = [
        max(len(prefix(turns + [q], lang, system)) for q in questions)
        for prefix in systems
    ]
    costs = [
        [
            len(prefix(pair, lang, system)) - len(prefix([], lang, system))
            for prefix in systems
        ]
        for pair in pool
    ]
    limits = [depth] * len(systems)
    if len(systems) == 2:
        limits[1] = min(depth, DEPTHS[0] - LIMIT)
    if any(size > limit for size, limit in zip(sizes, limits, strict=True)):
        raise ValueError(f"Factual setup ({sizes} tokens) exceeds target {depth}")
    count = 0
    while True:
        order = list(range(len(pool)))
        rng.shuffle(order)
        for i in order:
            lengths = [a + b for a, b in zip(sizes, costs[i], strict=True)]
            if any(
                length > limit for length, limit in zip(lengths, limits, strict=True)
            ):
                return Session(lang, facts, turns, questions, count)
            turns.extend(pool[i])
            sizes = lengths
            count += 1


def evaluate(sixth, legacy, filler_paths, *, quick=False, seed=17941, count=8):
    pools = filler(filler_paths)
    rng = random.Random(seed)
    seeds = {lang: [rng.getrandbits(64) for _ in range(count)] for lang in NAMES}
    rows = []
    for d, depth in enumerate(QUICK_DEPTHS if quick else DEPTHS):
        prefixes = [sixth.prefix] + ([legacy.prefix] if d == 0 else [])
        sessions = [
            (i, session(lang, case_seed, depth, pools[lang], prefixes))
            for lang in NAMES
            for i, case_seed in enumerate(seeds[lang])
        ]
        for setting in (
            ("echo_on", "echo_off", "franok05") if d == 0 else ("echo_on", "echo_off")
        ):
            system = legacy if setting == "franok05" else sixth

            def run():
                batch_meta, requests = [], []

                def flush():
                    for row, (answer, tokens, _) in zip(
                        batch_meta,
                        system.generate(requests, repeat=0, block=False),
                        strict=True,
                    ):
                        rows.append(
                            dict(
                                **row,
                                answer=answer,
                                generated_tokens=tokens,
                                exact=answer == row["expected"],
                            )
                        )
                    batch_meta.clear()
                    requests.clear()

                for index, s in sessions:
                    for label, gold, q in zip(FACTS, s.facts, s.questions, strict=True):
                        head = system.prefix(s.turns + [q], s.lang, DEFAULT[s.lang])
                        batch_meta.append(
                            dict(
                                depth=depth,
                                lang=s.lang,
                                setting=setting,
                                case=index,
                                fact=label,
                                expected=gold,
                                prompt_tokens=len(head),
                                filler_pairs=s.filler_pairs,
                            )
                        )
                        requests.append((head, min(LIMIT, 4) if quick else LIMIT, 0, 0))
                        if len(requests) == system.batch_size:
                            flush()
                if requests:
                    flush()

            if setting == "echo_off":
                with without_echo(sixth.model):
                    run()
            else:
                run()
        print(f"recall: depth {depth} complete", flush=True)
    summary = {}
    for r in rows:
        cell = (
            summary.setdefault(str(r["depth"]), {})
            .setdefault(r["lang"], {})
            .setdefault(r["setting"], dict(exact=0, count=0))
        )
        cell["exact"] += r["exact"]
        cell["count"] += 1
        cell["accuracy"] = cell["exact"] / cell["count"]
    return dict(
        seed=seed,
        cases_per_language=count,
        filler=[str(path) for path in filler_paths],
        weights={"franok06": sixth.digest, "franok05": legacy.digest},
        summary=summary,
        items=rows,
    )


if __name__ == "__main__":
    from tools.sixth_eval import main

    main(default_part="recall")
