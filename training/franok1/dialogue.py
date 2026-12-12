"""Build Franok-1's bilingual assistant-only supervision corpus.

Remote inputs use immutable public Hugging Face revisions. The manifest credits
the sources, records checksums and counts, and describes the overlap filter.
Use a new output directory for each training experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
import heapq
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import unicodedata
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
TRAIN_LIMITS = {
    "smol-magpie-ultra": 32_000,
    "smol-constraints": 15_000,
    "smol-rewrite": 12_000,
    "smol-summarize": 12_000,
}


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    filename: str
    license: str
    attribution: str

    @property
    def url(self):
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{self.filename}"


def source_files():
    files = {
        "oasst": Source(
            "OpenAssistant/oasst1", "fdf72ae0827c1cda404aff25b6603abec9e3399b",
            "data/train-00000-of-00001-b42a775f407cee45.parquet", "Apache-2.0",
            "OpenAssistant Conversations (Köpf et al., 2023)"),
        "aya": Source(
            "CohereLabs/aya_dataset", "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
            "data/train-00000-of-00001.parquet", "Apache-2.0", "Aya Dataset (Singh et al., 2024)"),
        "gsm8k": Source(
            "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
            "main/train-00000-of-00001.parquet", "MIT", "GSM8K (Cobbe et al., 2021)"),
        "ropes": Source(
            "allenai/ropes", "d59f1e2ee2b423d7c6ba71edd47fceb4158b07dd",
            "plain_text/train-00000-of-00001.parquet", "CC-BY-4.0",
            "Reasoning Over Paragraph Effects in Situations (Lin et al., 2019)"),
    }
    for name in TRAIN_LIMITS:
        shard = "train-00000-of-00006.parquet" if name == "smol-magpie-ultra" else "train-00000-of-00001.parquet"
        files[name] = Source(
            "HuggingFaceTB/smoltalk", "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
            f"data/{name}/{shard}", "Apache-2.0", "SmolTalk (Hugging Face LLM team)")
    for task in (
        "casual_conversation", "creative_writing", "extractive_qa", "grammatical_error_correction",
        "information_extraction", "instruction_following", "machine_translation", "math_and_logic",
        "natural_language_inference", "open_qa", "planning", "summarization", "text_classification",
    ):
        files[f"turkish-{task}"] = Source(
            "cisimcik/turkish-chat-max-25k", "7cf29049fd24970df3a32fb19a49eedd937128b9",
            f"data/{task}/train.parquet", "Apache-2.0", "Turkish Chat Max 25K (cisimcik)")
    for config in ("ARC-Easy", "ARC-Challenge"):
        for split in ("validation", "test"):
            files[f"arc-{config.lower()}-{split}"] = Source(
                "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
                f"{config}/{split}-00000-of-00001.parquet", "CC-BY-SA-4.0",
                "AI2 Reasoning Challenge (Clark et al., 2018), overlap filtering only")
    return files


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cached_path(key, source, directory):
    identity = digest(f"{source.repo}@{source.revision}/{source.filename}").hex()
    return directory / f"{key}-{identity}.parquet"


def download(key, source, directory):
    path = cached_path(key, source, directory)
    if path.exists():
        return path
    # Keep partial downloads away from the cache path and avoid hub token lookup.
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
        temp = Path(output.name)
        try:
            with urlopen(source.url, timeout=90) as stream:
                shutil.copyfileobj(stream, output, length=1024 * 1024)
            output.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def parquet_rows(path, columns=None):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def digest(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


WORD_REGEX = re.compile(r"[^\W_]+")


def words(value):
    value = value.casefold()
    if not value.isascii():
        value = unicodedata.normalize("NFKD", value.replace("ı", "i"))
        value = "".join(char for char in value if not unicodedata.combining(char))
    return tuple(WORD_REGEX.findall(value))


def canonical_content(messages):
    # Keep operators and punctuation that can distinguish valid code or answers.
    return "\0".join(" ".join(unicodedata.normalize("NFC", m["content"]).casefold().split()) for m in messages)


class BenchmarkFilter:
    def __init__(self, phrases=(), arc_questions=()):
        self.phrases = defaultdict(set)
        self.arc_windows = set()
        for phrase in phrases:
            tokenized = words(phrase)
            if tokenized:
                self.phrases[tokenized[0]].add(tokenized)
        for question in arc_questions:
            tokenized = words(question)
            if len(tokenized) <= 8:
                if tokenized:
                    self.phrases[tokenized[0]].add(tokenized)
            else:
                self.arc_windows.update(tokenized[i:i + 8] for i in range(len(tokenized) - 7))
        self.arc_first = {window[0] for window in self.arc_windows}

    def matches(self, content):
        tokens = words(content)
        for index, token in enumerate(tokens):
            prefixes = self.phrases.get(token)
            if prefixes and any(tokens[index:index + len(prefix)] == prefix for prefix in prefixes):
                return True
            if token in self.arc_first and tokens[index:index + 8] in self.arc_windows:
                return True
        return False


def load_benchmarks(eval_dir, arc_files):
    phrases = []
    for name in ("dev.tsv", "heldout.tsv", "paraphrase.tsv"):
        with (eval_dir / name).open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source, delimiter="\t"):
                phrases.extend(row["reserved topic phrases"].split("|"))
                phrases.extend([row["English question"], row["Turkish question"]])
    questions = (row["question"] for path in arc_files for row in parquet_rows(path, ["question"]))
    return BenchmarkFilter(phrases, questions)


# Do not let external content create role tokens or introduce obvious raw
# contact details. Generated abstentions carry a separate supervision label.
REJECT_TEXT = re.compile(
    r"<\|[^\r\n<>]{1,80}\|>|</?think>|\x00|"
    r"(?<!\w)[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?!\w)|"
    r"\b(?:access token|api key)\s*[:=]\s*[A-Z0-9_-]{16,}\b",
    re.IGNORECASE,
)


def row(messages, domain, lang, abstain=False):
    if not isinstance(messages, (tuple, list)):
        return None
    cleaned = []
    for index, m in enumerate(messages):
        if not isinstance(m, dict):
            return None
        role = "assistant" if index % 2 else "user"
        content = m.get("content")
        if m.get("role") != role or not isinstance(content, str):
            return None
        content = unicodedata.normalize("NFC", content.strip())
        if not content or len(content) > 60_000 or REJECT_TEXT.search(content):
            return None
        cleaned.append({"role": role, "content": content})
    if len(cleaned) < 2 or len(cleaned) % 2:
        return None
    return dict(messages=cleaned, domain=domain, lang=lang, abstain=bool(abstain))


def alternating(*parts):
    return [{"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(parts)]


def chat(messages, domain, lang, abstain=False):
    if not isinstance(messages, (tuple, list)) or not messages:
        return None
    if any(not isinstance(m, dict) or m.get("tool_calls") for m in messages):
        return None
    if messages[0].get("role") == "system":
        # Preserve an explicit task instruction with its user text. Removing it
        # changes the target task on e.g. SmolTalk rewrite and summary inputs.
        if len(messages) < 3 or messages[1].get("role") != "user":
            return None
        instruction = messages[0].get("content")
        prompt = messages[1].get("content")
        if not isinstance(instruction, str) or not isinstance(prompt, str):
            return None
        messages = [{"role": "user", "content": f"{instruction.strip()}\n\n{prompt.strip()}"}] + messages[2:]
    return row(messages, domain, lang, abstain)


def source_group(prompt):
    # The final paragraph of the initial user turn is invariant when a system
    # instruction is prefixed to the user message as a separate paragraph.
    return " ".join(words(re.split(r"\n\s*\n", prompt.strip())[-1]))


def converted_chat(messages, domain, lang, abstain=False):
    example = chat(messages, domain, lang, abstain)
    group = source_group(example["messages"][0]["content"]) if example is not None else ""
    return group, example


def oasst_rows(path):
    columns = ["role", "message_id", "message_tree_id", "parent_id", "text", "lang", "review_result",
               "deleted", "synthetic", "rank", "labels"]
    messages = {}
    for m in parquet_rows(path, columns):
        if m["lang"] not in ("en", "tr") or m["deleted"] or m["synthetic"] or not m["review_result"]:
            continue
        labels = dict(zip(m["labels"]["name"], m["labels"]["value"])) if m["labels"] else {}
        if any(labels.get(key, 0) > 0.3 for key in (
            "spam", "lang_mismatch", "pii", "not_appropriate", "hate_speech", "sexual_content", "toxicity",
        )):
            continue
        if m["role"] == "assistant" and (m["rank"] not in (None, 0) or labels.get("quality", 0.5) < 0.5):
            continue
        messages[m["message_id"]] = m

    for m in messages.values():
        if m["role"] != "assistant":
            continue
        turns = [m]
        current = m
        while current["parent_id"] and len(turns) <= 80:
            current = messages.get(current["parent_id"])
            if current is None or current["message_tree_id"] != m["message_tree_id"] or current["lang"] != m["lang"]:
                break
            turns.append(current)
        if current and current["parent_id"] is None:
            content = alternating(*(t["text"] for t in reversed(turns)))
            if [t["role"] for t in reversed(turns)] != [
                "prompter" if t["role"] == "user" else "assistant" for t in content
            ]:
                continue
            yield source_group(content[0]["content"]), row(content, "chat", m["lang"])


GSM_CALC = re.compile(r"<<[^<>]*>>")


def source_rows(name, path):
    if name == "oasst":
        yield from oasst_rows(path)
        return
    for data in parquet_rows(path):
        if name == "aya":
            lang = data["language_code"]
            if lang not in ("eng", "tur"):
                continue
            lang = {"eng": "en", "tur": "tr"}[lang]
            prompt, answer = data["inputs"], data["targets"]
            if not isinstance(prompt, str) or not isinstance(answer, str):
                continue
            yield source_group(prompt), row(alternating(prompt, answer), "instruction", lang)
        elif name == "gsm8k":
            prompt = data["question"]
            solution, separator, answer = data["answer"].rpartition("####")
            if not separator or not answer.strip():
                continue
            output = f"{GSM_CALC.sub('', solution).strip()}\n\nAnswer: {answer.strip()}."
            yield source_group(prompt), row(alternating(prompt, output), "math", "en")
        elif name == "ropes":
            question, background, situation = (data[k] for k in ("question", "background", "situation"))
            if not all((question, background, situation)) or not data["answers"]["text"]:
                continue
            prompt = f"Use the background to answer the question about the situation.\n\nBackground: {background}\n\nSituation: {situation}\n\nQuestion: {question}"
            yield " ".join(words(background)), row(alternating(prompt, data["answers"]["text"][0]), "grounded_qa", "en")
        elif name.startswith("turkish-"):
            if data["has_tools"] or data["prompt_language"] not in ("tr", None):
                continue
            domain = name.removeprefix("turkish-")
            abstain = data["answerability"] == "unanswerable"
            yield converted_chat(data["messages"], domain, "tr", abstain)
        else:
            messages = data["messages"]
            if name == "smol-magpie-ultra" and (
                data["quality"] not in ("good", "excellent") or (data["reward_model_score"] or 0) < 0
            ):
                continue
            domain = name.removeprefix("smol-")
            if domain == "magpie-ultra":
                domain = str(data["category"] or "instruction").casefold().replace(" ", "_")
            yield converted_chat(messages, domain, "en")


def localize(lang, en, tr):
    return en if lang == "en" else tr


# Topic vocabularies are disjoint between the built-in training and development
# groups. These are created tasks. Values never come from a current user chat.
ENTITIES = {
    "train": (
        "Ada", "Atlas", "Bambu", "Bulut", "Delta", "Fener", "Güneş", "Irmak", "Kavak",
        "Kıvılcım", "Kumru", "Lale", "Liman", "Mercan", "Mimoza", "Pera", "Poyraz",
        "Rüzgâr", "Sahil", "Sedir", "Ufuk", "Yamaç", "Yonca", "Yunus", "Zeytin",
    ),
    "dev": ("Ardıç", "Defne", "Işık", "Mavi", "Nilüfer", "Pınar", "Yakut"),
}
FIELDS = (
    ("room", "salon", "R"), ("shelf", "raf", "SH"), ("archive code", "arşiv kodu", "AR"),
    ("locker number", "dolap numarası", "LK"), ("batch reference", "parti numarası", "BT"),
    ("catalog code", "katalog kodu", "CT"), ("delivery code", "teslimat kodu", "DL"),
)
TOPICS = (
    ("workshop", "atölye"), ("art club", "sanat kulübü"), ("book fair", "kitap fuarı"),
    ("volunteer group", "gönüllü grubu"), ("school play", "okul tiyatrosu"),
    ("repair request", "onarım talebi"), ("bike tour", "bisiklet turu"),
    ("library event", "kütüphane etkinliği"), ("recording session", "kayıt oturumu"),
)
ACKS = (
    ("Got it.", "Tamam."),
    ("I’ve added that to the notes.", "Bunu notlara ekledim."),
    ("I’ll use this entry in the rest of our conversation.", "Sohbetin devamında bu kaydı esas alacağım."),
    ("I’ve recorded the details you shared.", "Paylaştığın ayrıntıları kaydettim."),
    ("Understood. We can continue from there.", "Anladım. Buradan devam edebiliriz."),
)
MISSING = (
    ("The conversation doesn't give that detail.", "Bu ayrıntı konuşmada geçmiyor."),
    ("I don't have a current value for that field.", "Bu alanın güncel değeri elimde yok."),
    ("Could you share the missing detail so I can answer?", "Yanıtlayabilmem için eksik ayrıntıyı paylaşır mısın?"),
    ("There is no confirmed value in the notes you provided.", "Paylaştığın notlarda doğrulanmış bir değer yok."),
)
WITHDRAWN = (
    ("The previous value was canceled. You haven't provided a replacement.",
     "Önceki değer iptal edildi. Yerine yeni bir değer vermedin."),
    ("You canceled the earlier entry, so the field is currently unset.",
     "Önceki kaydı iptal ettin. Bu alanın şu anda geçerli bir değeri yok."),
)


def turn_log(rng, lang, entity, field, value):
    en, tr, _ = field
    topic_en, topic_tr = rng.choice(TOPICS)
    return localize(lang, rng.choice((
        f"Add to the {topic_en} notes: {entity}, {en} = {value}.",
        f"A quick update for {entity}. Its {en} is {value}.",
        f"Save this detail for the {entity} record. Use {value} as the {en}.",
        f"I just checked the {topic_en} list. Under {entity} the {en} reads {value}.",
    )), rng.choice((
        f"{topic_tr.capitalize()} notlarına şunu ekle: {entity}, {tr} = {value}.",
        f"Bir not düşeyim. {entity} kaydında {tr} olarak {value} yazıyor.",
        f"{entity} için şu bilgiyi sakla: {tr} alanına {value} yaz.",
        f"{topic_tr.capitalize()} listesini kontrol ettim. {entity} için {tr} {value}.",
    )))


def replacement(rng, lang, entity, field, value):
    en, tr, _ = field
    return localize(lang, rng.choice((
        f"Correction to {entity}: replace the earlier {en} with {value}.",
        f"The {en} I gave for {entity} has changed. Use {value} from now on.",
        f"Please update {entity}. The new value for {en} is {value}.",
        f"I confirmed the {en} for {entity} a moment ago. The correct entry is {value}.",
    )), rng.choice((
        f"{entity} kaydını düzelteyim: {tr} alanındaki önceki değeri {value} ile değiştir.",
        f"{entity} için verdiğim {tr} değişti. Bundan sonra {value} geçerli.",
        f"{entity} kaydını günceller misin? Yeni {tr} {value}.",
        f"Az önce teyit ettim. {entity} için doğru {tr} {value}.",
    )))


def recall_prompt(rng, lang, entity, field):
    en, tr, _ = field
    return localize(lang, rng.choice((
        f"Remind me of the current {en} for {entity}.",
        f"What should I put in the {en} field for {entity}?",
        f"In the latest notes, what is {entity}'s {en}?",
        f"Can you check which {en} we have on record for {entity}?",
        f"I’m filling out the form now. What {en} did we settle on for {entity}?",
        f"Go back to {entity} for a moment. Which {en} is still valid?",
    )), rng.choice((
        f"{entity} kaydındaki güncel {tr} neydi?",
        f"{entity} için {tr} alanına ne yazayım?",
        f"Son notlarımıza bakar mısın? {entity} için {tr} nedir?",
        f"Konuşmadaki {entity} kaydında hangi {tr} geçiyor?",
        f"Formu dolduruyorum. {entity} için hangi {tr} üzerinde anlaşmıştık?",
        f"{entity} konusuna dönelim. Hangi {tr} hâlâ geçerli?",
    )))


def record_dialogue(rng, lang, split, length):
    names = ENTITIES[split]
    entity = rng.choice(names)
    others = tuple(n for n in names if n != entity)
    observed = rng.choice(FIELDS)
    asked = observed
    action = rng.choices(("recall", "replace", "missing", "withdraw"), (31, 47, 14, 8))[0]
    code_numbers = range(1000, 99999) if split == "train" else range(100_000, 999_999)
    old, new = rng.sample(code_numbers, 2)
    original, latest = (f"{observed[2]}-{v}" for v in (old, new))
    if action == "missing":
        asked = rng.choice(tuple(f for f in FIELDS if f != observed))

    if length == "short":
        neighbors = rng.randrange(0, 7)
    elif length == "medium":
        neighbors = rng.randrange(7, 25)
    elif length == "long":
        neighbors = rng.randrange(29, 95)
    else:
        neighbors = rng.randrange(140, 220)
    history = []
    seen = set()
    used_codes = {original, latest}
    for _ in range(neighbors):
        name = rng.choice(others)
        field = rng.choice(FIELDS)
        code = f"{field[2]}-{rng.choice(code_numbers)}"
        while code in used_codes:
            code = f"{field[2]}-{rng.choice(code_numbers)}"
        used_codes.add(code)
        if rng.random() < 0.26 and (name, field) in seen:
            prompt = replacement(rng, lang, name, field, code)
        else:
            prompt = turn_log(rng, lang, name, field, code)
        seen.add((name, field))
        if rng.random() < 0.3:
            en, tr, _ = field
            reply = localize(lang, f"The {en} for {name} is {code}.", f"{name} için {tr} {code}.")
        else:
            reply = localize(lang, *rng.choice(ACKS))
        history.append((prompt, reply))
    position = rng.randrange(len(history) + 1)
    history.insert(position, (turn_log(rng, lang, entity, observed, original), localize(lang, *rng.choice(ACKS))))
    if action in ("replace", "withdraw"):
        if action == "replace":
            prompt = replacement(rng, lang, entity, observed, latest)
        else:
            en, tr, _ = observed
            prompt = localize(lang,
                f"Cancel the {en} for {entity}. We don't have a replacement yet.",
                f"{entity} için verdiğim {tr} iptal edildi. Henüz yeni bir değer belirlemedik.")
        position = rng.randrange(position + 1, len(history) + 1)
        history.insert(position, (prompt, localize(lang, *rng.choice(ACKS))))
    query = recall_prompt(rng, lang, entity, asked)
    abstain = action in ("missing", "withdraw")
    en, tr, _ = asked
    code = latest if action == "replace" else original
    if abstain:
        answer = localize(lang, *rng.choice(WITHDRAWN if action == "withdraw" else MISSING))
    else:
        answer = localize(lang, rng.choice((
            code, f"The current {en} for {entity} is {code}.", f"Use {code} for {entity}.",
        )), rng.choice((
            code, f"{entity} için güncel {tr} {code}.", f"{entity} için {code} kullan.",
        )))
    messages = alternating(*(text for pair in history for text in pair), query, answer)
    return row(messages, "conversation_memory", lang, abstain)


def grounded_records(rng, lang, split):
    names = rng.sample(ENTITIES[split], rng.randrange(3, 7))
    values = rng.sample(range(12, 401), len(names))
    total = sum(values)
    entries = list(zip(names, values))
    layouts = rng.randrange(4)
    if layouts == 0:
        records = "\n".join(f"| {name} | {value} |" for name, value in entries)
        context = localize(lang, "| Hall | Chairs |\n|---|---:|", "| Salon | Sandalye |\n|---|---:|") + "\n" + records
    elif layouts == 1:
        context = "\n".join(localize(lang, f"{name} has {value} chairs.", f"{name} salonunda {value} sandalye var.") for name, value in entries)
    elif layouts == 2:
        context = localize(lang, "Hall, chairs", "Salon, sandalye") + "\n" + "\n".join(f"{n}, {v}" for n, v in entries)
    else:
        context = "\n".join(localize(lang, f"- {name}: {value} chairs", f"- {name}: {value} sandalye") for name, value in entries)
    query_type = rng.randrange(6)
    index = rng.randrange(len(values))
    name, value = entries[index]
    threshold = rng.randrange(min(values) + 1, max(values))
    qualifying = [n for n, v in entries if v >= threshold]
    if query_type == 0:
        query = localize(lang, f"How many chairs are in {name}?", f"{name} salonunda kaç sandalye var?")
        answer = localize(lang, f"{value} chairs.", f"{value} sandalye.")
    elif query_type == 1:
        query = localize(lang, "Which hall has the most chairs?", "En çok sandalye hangi salonda?")
        name, value = max(entries, key=lambda pair: pair[1])
        answer = localize(lang, f"{name} has the most chairs, with {value}.", f"En çok sandalye {name} salonunda: {value}.")
    elif query_type == 2:
        query = localize(lang, "How many chairs are there across all the listed halls?", "Listedeki salonlarda toplam kaç sandalye var?")
        answer = localize(lang, f"There are {total} chairs in total.", f"Toplam {total} sandalye var.")
    elif query_type == 3:
        query = localize(lang, f"List the halls that have at least {threshold} chairs, in the same order.", f"En az {threshold} sandalyesi olan salonları listedeki sırayla yaz.")
        answer = ", ".join(qualifying) + "."
    elif query_type == 4:
        name2, value2 = rng.choice([entry for entry in entries if entry[0] != name])
        query = localize(lang, f"How many more chairs are in {name if value > value2 else name2} than in {name2 if value > value2 else name}?", f"{name} ile {name2} salonlarının sandalye sayıları arasındaki fark kaç?")
        answer = localize(lang, f"The difference is {abs(value - value2)} chairs.", f"Aradaki fark {abs(value - value2)} sandalye.")
    else:
        absent = rng.choice([n for n in ENTITIES[split] if n not in names])
        query = localize(lang, f"How many chairs does {absent} have?", f"{absent} salonunda kaç sandalye var?")
        answer = localize(lang,
            f"The list has no entry for {absent}. I can’t infer its chair count.",
            f"Listede {absent} salonu yok. Sandalye sayısı bu bilgilerden çıkarılamaz.")
    prompt = localize(lang, "Answer using this inventory:", "Bu envantere göre yanıtla:") + f"\n\n{context}\n\n{query}"
    if rng.random() < 0.35:
        prompt = localize(lang, "I'll ask about this inventory in a moment.\n\n", "Birazdan bu envanterle ilgili bir şey soracağım.\n\n") + context
        messages = alternating(prompt, localize(lang, *rng.choice(ACKS)), query, answer)
    else:
        messages = alternating(prompt, answer)
    return row(messages, "grounded_records", lang, query_type == 5)


def arithmetic_dialogue(rng, lang, split):
    # Numerical ranges differ across the synthetic partitions. Corrections use
    # the previous assumptions except for the one quantity explicitly changed.
    a, b, c = rng.sample(range(4, 90) if split == "train" else range(101, 191), 3)
    name = rng.choice(ENTITIES[split])
    task = rng.randrange(5)
    if task == 0:
        n, value, replacement_value = a % 12 + 2, b, c
        first = localize(lang,
            f"The {name} club has {n} shelves, each with {value} books. How many books is that?",
            f"{name} kulübünde {n} raf var. Her rafta {value} kitap olduğuna göre toplam kaç kitap var?")
        update = localize(lang,
            f"Each shelf actually has {replacement_value} books. What's the corrected total?",
            f"Her rafta aslında {replacement_value} kitap var. Doğru toplam kaç?")
        initial, revised = n * value, n * replacement_value
        unit = localize(lang, "books", "kitap")
    elif task == 1:
        first = localize(lang,
            f"{name} has {a + b} tickets and gives {b} away. How many remain?",
            f"{name} grubunun {a + b} bileti vardı. {b} tanesini dağıttılar. Kaç bilet kaldı?")
        update = localize(lang,
            f"We found {c} additional tickets and added them to the tickets that were left. How many do we have now?",
            f"Kalan biletlere bulduğumuz {c} bileti de ekledik. Şimdi kaç biletimiz var?")
        initial, revised = a, a + c
        unit = localize(lang, "tickets", "bilet")
    elif task == 2:
        first = localize(lang,
            f"The {name} route is {a} km by road and {b} km on a trail. How far is it in total?",
            f"{name} rotasında {a} km yol ve {b} km patika var. Toplam mesafe kaç kilometre?")
        update = localize(lang,
            f"Replace the road segment with a {c} km detour. The trail stays the same. What is the new total?",
            f"Yol bölümünün yerine {c} km uzunluğunda bir sapak kullanacağız. Patika aynı. Yeni toplam mesafe kaç kilometre?")
        initial, revised = a + b, c + b
        unit = "km"
    elif task == 3:
        n = a % 12 + 2
        first = localize(lang,
            f"{name} gets {a*n} flyers in {n} equally sized packs. How many are in each pack?",
            f"{name} ekibine {n} eşit pakette toplam {a*n} broşür geldi. Bir pakette kaç broşür var?")
        update = localize(lang,
            f"The shipment was counted again. The real total was {c*n} flyers, with the same number of packs. How many per pack?",
            f"Sevkiyatı tekrar saydık. Paket sayısı değişmedi ama toplam {c*n} broşür var. Bir pakette kaç broşür var?")
        initial, revised = a, c
        unit = localize(lang, "flyers", "broşür")
    else:
        first = localize(lang,
            f"{name} has a {a} minute rehearsal, then a {b} minute break. How many minutes are those together?",
            f"{name} ekibi {a} dakika prova yapıp {b} dakika mola verecek. Toplam kaç dakika eder?")
        update = localize(lang,
            f"The break will take {c} minutes. Keep the rehearsal time. What is the total now?",
            f"Mola {c} dakika sürecek. Provanın süresi aynı. Yeni toplam kaç dakika?")
        initial, revised = a + b, a + c
        unit = localize(lang, "minutes", "dakika")
    turns = alternating(first, f"{initial} {unit}.", update, f"{revised} {unit}.")
    return row(turns if rng.random() < 0.7 else turns[:2], "math", lang)


def synthetic_dialogues(count, seed):
    for split, size in [("train", count), ("dev", max(2, count // 100) if count else 0)]:
        rng = random.Random(f"{seed}-{split}")
        for index in range(size):
            lang = "en" if index % 2 == 0 else "tr"
            recipe = rng.choices(("memory", "grounds", "math"), (4, 3, 3))[0]
            if recipe == "memory":
                length = rng.choices(("short", "medium", "long", "extended"), (70, 22, 7, 1))[0]
                example = record_dialogue(rng, lang, split, length)
            elif recipe == "grounds":
                example = grounded_records(rng, lang, split)
            else:
                example = arithmetic_dialogue(rng, lang, split)
            if example is None:
                raise ValueError(f"Invalid generated training example {index} in {split}")
            yield split, example


def chosen_split(group, seed):
    return "dev" if int.from_bytes(digest(f"{seed}:{group}")[:4], "big") % 100 == 0 else "train"


def tokenized_sizes(tokenizer, examples):
    encoded = iter(tokenizer.encode_batch(
        [turn["content"] for example in examples for turn in example["messages"]],
        add_special_tokens=False,
    ))
    for example in examples:
        lengths = [len(next(encoded).ids) for _ in example["messages"]]
        # Inputs start at BOS and omit the final target EOS. Abstention is a
        # separate decision label. The reply loss includes that final EOS.
        yield sum(length + 2 for length in lengths), lengths[-1] + 1


def build(out, cache, eval_dir, tokenizer_path, seed, synthetic_examples, synthetic_only=False, max_tokens=16_384):
    from tokenizers import Tokenizer

    if synthetic_examples < 0 or (synthetic_only and synthetic_examples < 2):
        raise ValueError("Invalid synthetic example count")
    if not 128 <= max_tokens <= 16_384:
        raise ValueError("Maximum corpus context must be between 128 and 16,384")
    out, cache = Path(out).resolve(), Path(cache).resolve()
    if out.exists():
        raise FileExistsError(f"Use a fresh corpus output directory: {out}")
    if cache.is_relative_to(out):
        raise ValueError("Place the source cache outside the corpus output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    specs = {} if synthetic_only else source_files()
    with ThreadPoolExecutor(max_workers=4) as workers:
        tasks = {key: workers.submit(download, key, source, cache) for key, source in specs.items()}
        paths = {key: future.result() for key, future in tasks.items()}
    benchmarks = load_benchmarks(eval_dir, [path for name, path in paths.items() if name.startswith("arc-")])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rng = random.Random(seed)
    ready = defaultdict(list)
    seen = set()
    dropped = defaultdict(Counter)
    accepted = defaultdict(Counter)
    counts = {split: Counter() for split in ("train", "dev")}
    total_tokens = Counter()
    reply_tokens = Counter()

    def add(source, candidates, limit=None):
        def batches():
            batch = []
            for split, example in candidates:
                if split == "train" and limit is not None and accepted[source][split] >= limit:
                    continue
                if example is None:
                    dropped[source]["format_or_quality"] += 1
                    continue
                if any(benchmarks.matches(m["content"]) for m in example["messages"]):
                    dropped[source]["eval_overlap"] += 1
                    continue
                batch.append((split, example))
                if len(batch) == 96:
                    yield batch
                    batch = []
            if batch:
                yield batch

        for batch in batches():
            sizes = tokenized_sizes(tokenizer, [example for _, example in batch])
            for (split, example), (size, supervision) in zip(batch, sizes):
                if size > max_tokens or supervision > min(768, max_tokens // 2):
                    dropped[source]["length"] += 1
                    continue
                key = digest(canonical_content(example["messages"]))
                if key in seen:
                    dropped[source]["duplicate"] += 1
                    continue
                if split == "train" and limit is not None and accepted[source][split] >= limit:
                    continue
                seen.add(key)
                ready[split].append(json.dumps(example, ensure_ascii=False, separators=(",", ":")))
                accepted[source][split] += 1
                count = counts[split]
                count[f'lang:{example["lang"]}'] += 1
                count[f'domain:{example["domain"]}'] += 1
                count["total"] += 1
                count["multi_turn"] += len(example["messages"]) > 2
                count["abstain"] += int(example["abstain"])
                bucket = next(bound for bound in (128, 256, 512, 1024, 2048, 4096, 8192, 16384) if size <= bound)
                count[f"length_bucket:{bucket}"] += 1
                count["max_length"] = max(count["max_length"], size)
                total_tokens[split] += size
                reply_tokens[split] += supervision

    for name, path in paths.items():
        if name.startswith("arc-"):
            continue
        candidates = source_rows(name, path)
        if name in TRAIN_LIMITS:
            limit = TRAIN_LIMITS[name]
            # Select with a fixed content hash so shard order cannot bias the cap.
            # A surplus of candidates allows subsequent length/overlap filtering.
            candidates = heapq.nsmallest(
                limit * 2, ((group, example) for group, example in candidates if example is not None),
                key=lambda pair: digest(f'{seed}:{pair[0]}:{pair[1]["messages"][-1]["content"]}'),
            )
        add(name, ((chosen_split(group, seed), example) for group, example in candidates), TRAIN_LIMITS.get(name))
        print(f"{name} train={accepted[name]['train']} dev={accepted[name]['dev']}", flush=True)
    add("franok-generated", synthetic_dialogues(synthetic_examples, seed))
    if not ready["train"] or not ready["dev"]:
        raise ValueError("The training and development splits must both contain examples")

    with tempfile.TemporaryDirectory(prefix=f".{out.name}-build-", dir=out.parent) as staging:
        staging = Path(staging)
        links = {}
        for split in ("train", "dev"):
            rng.shuffle(ready[split])
            filename = f"{split}.jsonl"
            with (staging / filename).open("w", encoding="utf-8") as output:
                output.writelines(line + "\n" for line in ready[split])
            links[split] = {
                "path": filename, "sha256": sha256(staging / filename),
                "counts": dict(counts[split]), "tokens": total_tokens[split], "reply_tokens": reply_tokens[split],
            }
        manifest = {
            "seed": seed, "synthetic_only": synthetic_only, "synthetic_train_requested": synthetic_examples,
            "max_tokens": max_tokens, "tokenizer_sha256": sha256(tokenizer_path),
            "split_method": ("BLAKE2b of the normalized final paragraph of the initial user prompt, or background for ROPES. "
                             "Generated examples use disjoint entity vocabularies and numerical draws."),
            "eval_overlap_filter": ("Normalized reserved topics and questions from Franok's TSV files. "
                                    "Full ARC questions up to eight words and all eight-word windows in longer questions."),
            "sources": {
                name: dict(asdict(spec), url=spec.url, sha256=sha256(paths[name]), accepted=dict(accepted[name]),
                           dropped=dict(dropped[name]), purpose="overlap filter" if name.startswith("arc-") else "training")
                for name, spec in specs.items()
            },
            "franok_generated": {
                "license": "MIT", "accepted": dict(accepted["franok-generated"]),
                "dropped": dict(dropped["franok-generated"]),
            },
            "splits": links,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staging.rename(out)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Use a separate directory for the pinned dataset files.")
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "eval/franok1")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "web/franok1/tokenizer.json")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--max-tokens", type=int, default=16_384)
    parser.add_argument("--synthetic-examples", type=int, default=36_000)
    parser.add_argument("--synthetic-only", action="store_true", help="Offline exercise with generated examples only.")
    args = parser.parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cache = args.cache or args.out.with_name(f"{args.out.name}-sources")
    manifest = build(args.out, cache, args.eval_dir, args.tokenizer, args.seed,
                     args.synthetic_examples, args.synthetic_only, args.max_tokens)
    for split, spec in manifest["splits"].items():
        print(f"{split}: {spec['counts']['total']:,} rows, {spec['tokens']:,} tokens, "
              f"{spec['reply_tokens']:,} reply tokens, SHA-256 {spec['sha256']}", flush=True)


if __name__ == "__main__":
    main()
