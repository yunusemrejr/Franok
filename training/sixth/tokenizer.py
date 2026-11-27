"""Train and verify the byte-level tokenizer shared by Python and the browser."""

import argparse
import json
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

PATTERN = r" ?[\p{L}\p{M}]+| ?\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"
PAD, BOS, END, USER, ASSISTANT, EN, TR, SYSTEM = range(8)
LANG_ID = {"en": EN, "tr": TR}
SPECIAL = tuple(f"<|{name}|>" for name in (
    "pad", "bos", "end", "user", "assistant", "en", "tr", "system",
    *(f"reserved_{i}" for i in range(8, 16)),
))
VOCAB_SIZE = 16_384
PROBES = (" Işık, İĞDE 123\t\t café 👋\n\n", "  word  ", "é中文\r\n", *SPECIAL)


def splits():
    return pre_tokenizers.Split(Regex(PATTERN), "isolated")


def train_tokenizer(texts, vocab_size=VOCAB_SIZE):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        splits(), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=list(SPECIAL),
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()), max_token_length=64,
    ))
    spec = json.loads(tok.to_str())
    # Reserve these indices in the model but don't recognise literal markers in input.
    spec["added_tokens"] = []
    tok = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
    verify(tok)
    return tok


def decode_text(tok, ids):
    return tok.decode([i for i in ids if i >= len(SPECIAL)])


def verify(tok, samples=PROBES):
    model = json.loads(tok.to_str())["model"]
    vocab, merges = model["vocab"], model["merges"]
    if any(vocab.get(s) != i for i, s in enumerate(SPECIAL)):
        raise ValueError("Invalid reserved token IDs")
    if any(c not in vocab for c in pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError("Tokenizer lacks byte coverage")
    for pair in merges:
        a, b = pair.split(" ") if isinstance(pair, str) else pair
        if any(vocab.get(s, -1) < len(SPECIAL) for s in (a, b, a + b)):
            raise ValueError("Invalid browser BPE merge")
    for text, encoding in zip(samples, tok.encode_batch(list(samples)), strict=True):
        if any(i < len(SPECIAL) for i in encoding.ids) or decode_text(tok, encoding.ids) != text:
            raise ValueError(f"Lossy or reserved-token encoding for {text[:40]!r}")


def read_samples(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def measure(tok, paths):
    report = {}
    for kind, path in paths.items():
        texts = list(read_samples(path))  # Each holdout stratum is bounded during collection.
        verify(tok, texts[:16])
        nbytes = sum(len(s.encode("utf-8")) for s in texts)
        n = sum(len(x.ids) for x in tok.encode_batch(texts))
        if not n:
            raise ValueError(f"Empty tokenizer benchmark: {kind}")
        report[kind] = dict(bytes=nbytes, tokens=n, bytes_per_token=nbytes / n)
    return report


def train_pair(sample_dir, out):
    paths = sorted(sample_dir.glob("train-*.jsonl"))
    test = {kind: sample_dir / f"held-{kind}.jsonl" for kind in ("en", "tr", "code", "chat")}
    if not paths or not all(path.is_file() for path in test.values()):
        raise ValueError(f"Missing training or held-out sample files in {sample_dir}")
    report = {}
    for size, filename in ((VOCAB_SIZE, "tokenizer.json"), (8192, "tokenizer-8192.json")):
        tok = train_tokenizer((text for path in paths for text in read_samples(path)), size)
        if tok.get_vocab_size() != size:
            raise ValueError(f"Expected {size} pieces, trained {tok.get_vocab_size()}")
        report[str(size)] = measure(tok, test)
        path = out / filename
        tmp = path.with_suffix(".json.part")
        tok.save(str(tmp))
        Tokenizer.from_file(str(tmp))
        tmp.replace(path)
        print(json.dumps({"vocab_size": size, **report[str(size)]}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = train_pair(args.samples, args.out)
    (args.out / "tokenizer-metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
