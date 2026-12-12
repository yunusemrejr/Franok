"""Train a compact autoregressive specialist on Franok-1's frozen output embeddings.

python -m training.franok1.fact_head --model work/franok1/out/native_hf
"""

import argparse
import collections
import json
import math
from pathlib import Path
import re
import struct

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from eval.franok1.score import load_benchmark, normalize


def features(q):
    words = normalize(q).split()
    return set(
        words
        + [
            "#" + w[i : i + 3]
            for word in words
            for w in ["^" + word + "$"]
            for i in range(len(w) - 2)
        ]
    )


def examples():
    directory = Path("web/mind/knowledge")
    tables = (
        json.loads((directory / "facts.json").read_text())
        + json.loads((directory / "space.json").read_text())["questions"]
    )
    excluded, prompts = set(), set()
    for split in ("dev", "heldout", "paraphrase"):
        topics, rows = load_benchmark(
            Path("eval/franok1") / (split + ".tsv"), minimum=100
        )
        if split != "paraphrase":
            excluded.update(phrase for phrases in topics.values() for phrase in phrases)
        prompts.update(normalize(r["question"]) for r in rows)
    reserved = re.compile(
        r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(excluded))) + r")(?!\w)"
    )
    seen = set()
    for row in tables:
        for lang in ("en", "tr"):
            answer = row["a"][lang]
            for q in row["q"][lang]:
                key = normalize(q)
                if (
                    key in prompts
                    or key in seen
                    or reserved.search(key + " " + normalize(answer))
                ):
                    continue
                seen.add(key)
                yield row["id"], lang, q, answer


class FactHead(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.lex = nn.EmbeddingBag(size, 96, mode="sum")
        nn.init.normal_(self.lex.weight, std=0.02)
        self.pos = nn.Embedding(40, 32)
        self.prompt = nn.Linear(96, 192)
        self.last = nn.Linear(192, 192)
        self.step = nn.Linear(32, 192)
        self.out = nn.Linear(192, 192)

    def encode(self, ids, offsets, values):
        return F.normalize(self.lex(ids, offsets, per_sample_weights=values), dim=-1)

    def forward(self, q, p, last, projection):
        h = (
            self.prompt(q * 10)
            + self.last(projection[last] * 12)
            + self.step(self.pos(p))
        )
        return F.normalize(self.out(F.silu(h)), dim=-1) @ projection[:-1].T * 36


@torch.no_grad()
def export(dest, meta, model, queries, projection):
    # Fold the position embedding into its linear transform and use per-row int8.
    matrices = [
        model.lex.weight,
        queries,
        projection,
        model.prompt.weight * 10,
        model.last.weight * 12,
        model.step(model.pos.weight) + model.prompt.bias + model.last.bias,
        model.out.weight,
        model.out.bias[None],
    ]
    header = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode()
    out = bytearray(b"FRQ1" + struct.pack("<I", len(header)) + header)
    for m in matrices:
        if not torch.isfinite(m).all():
            raise ValueError("Nonfinite weights")
        scales = m.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
        out.extend(scales.numpy().astype("<f4").tobytes())
        out.extend(
            (m / scales).round().clamp(-127, 127).to(torch.int8).numpy().tobytes()
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(out)
    print("bytes", len(out), "parameters", sum(p.numel() for p in model.parameters()))


def train(root, dest):
    torch.manual_seed(431)
    torch.set_num_threads(4)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    rows = list(examples())
    df = collections.Counter(c for _, _, q, _ in rows for c in features(q))
    vocab = {key: i for i, key in enumerate(sorted(df))}
    idf = [
        math.log((1 + len(rows)) / (1 + df[k])) * (0.58 if k[0] == "#" else 1.4)
        for k in vocab
    ]
    ids, offsets = [], []
    for _, _, q, _ in rows:
        offsets.append(len(ids))
        ids.extend(sorted(vocab[k] for k in features(q)))
    ids = torch.tensor(ids)
    x = (ids, torch.tensor(offsets), torch.tensor(idf)[ids])
    labels = [
        tokenizer.encode(a, add_special_tokens=False).ids + [2] for _, _, _, a in rows
    ]
    if any(len(a) > 40 or any(i < 16 for i in a[:-1]) for a in labels):
        raise ValueError("Invalid target length or control ID")
    tokens = sorted(set(i for a in labels for i in a))
    # Assistant marker 4 is the initial decoder input, never an output class.
    index = {i: j for j, i in enumerate(tokens + [4])}
    with safe_open(root / "model.safetensors", framework="pt") as f:
        embeddings = f.get_tensor("embed_tokens.weight")
        if embeddings.shape != (16384, 960):
            raise ValueError("Unexpected embedding dimensions")
        projection = F.normalize(embeddings[list(index), :192].float(), dim=-1)
    targets = torch.tensor(
        [
            (i, j, index[4 if j == 0 else a[j - 1]], index[y])
            for i, a in enumerate(labels)
            for j, y in enumerate(a)
        ]
    )
    model = FactHead(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    print(
        "questions",
        len(rows),
        "tokens",
        len(targets),
        "vocabulary",
        len(tokens),
        flush=True,
    )
    for ep in range(45):
        if ep == 30:
            opt.param_groups[0]["lr"] = 0.0018
        for idx in torch.randperm(len(targets)).split(768):
            i, p, last, y = targets[idx].T
            q = model.encode(*x)
            loss = F.cross_entropy(model(q[i], p, last, projection), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in [0, 14, 29, 44]:
            print("epoch", ep + 1, "last batch CE", loss.item(), flush=True)
    export(
        dest,
        dict(
            features=list(vocab),
            idf=[round(w, 7) for w in idf],
            anchors=[[k, l] for k, l, _, _ in rows],
            tokens=tokens,
            pieces=[tokenizer.id_to_token(i) for i in tokens],
        ),
        model,
        model.encode(*x),
        projection,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("work/franok1/out/native_hf")
    )
    parser.add_argument("--out", type=Path, default=Path("web/franok1/fact-head.bin"))
    args = parser.parse_args()
    train(args.model, args.out)
