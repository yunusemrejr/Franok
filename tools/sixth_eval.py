"""Evaluate a Franok 0.6 FP32 checkpoint on the release suites."""

import argparse
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders
import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask

from franok import echo
from franok.incremental import Decoder
from franok.model import Config as LegacyConfig, Franok
from training.sixth.prepare import chat_ids
from training.sixth.tokenizer import (
    ASSISTANT,
    BOS,
    END,
    SPECIAL,
    USER,
    VOCAB_SIZE,
    decode_text,
)
from . import byte_fluency, compare_chat, long_session

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "docs/evaluation/v5"
CHAT_SUITES = ("v5_conversations", "v5_user_conversations")
PARTS = ("chat", "byte", "belebele", "xquad", "recall")
PRECISION = {
    "cpu": "float32",
    "cuda": "float32 except bfloat16 gated-delta kernel inputs and output",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_weights(model, path, device):
    weights = load_file(str(path))
    if any(t.dtype != torch.float32 for t in weights.values()):
        raise ValueError(f"Expected float32 tensors in {path}")
    model.load_state_dict(weights, assign=True)
    return model.to(device).eval()


@lru_cache(maxsize=32)
def sparse_window_mask(length, window, device):
    # Build the mask directly on the block grid; a token-by-token 64k mask is quadratic.
    size = 128
    n = (length + size - 1) // size
    idx = torch.arange(n, device=device)
    offset = (idx[:, None] - idx) * size
    allowed = (offset >= 0) & (offset - (size - 1) < window)
    order = torch.where(allowed, idx, idx + n).argsort(dim=-1).int()[None, None]
    return BlockMask.from_kv_blocks(
        allowed.sum(-1, dtype=torch.int32)[None, None],
        order,
        BLOCK_SIZE=size,
        mask_mod=lambda b, h, q, k: (q >= k) & (q - k < window),
        seq_lengths=(length, length),
    )


@contextmanager
def prefill_kernels(device, on_delta=None):
    if device.type == "cpu":
        if on_delta is None:
            yield
            return

        def reference(q, k, v, g, beta):
            state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
            out = []
            for p in range(q.shape[1]):
                state, o = echo.delta_step(
                    state, q[:, p], k[:, p], v[:, p], g[:, p], beta[:, p]
                )
                out.append(o)
            on_delta(state)
            return torch.stack(out, 1)

        with patch.object(echo, "delta_rule", reference):
            yield
        return

    kernel = echo.chunk_gated_delta_rule
    if kernel is None:
        raise RuntimeError(
            "CUDA prefill requires flash-linear-attention, as in 0.6 training"
        )

    def fast(q, k, v, *, g, beta, **kwargs):
        # The FLA chunk kernel does not support float32 activations. Keep the
        # rest of the model (and the recurrent state for step()) in float32.
        out, state = kernel(
            q.bfloat16(),
            k.bfloat16(),
            v.bfloat16(),
            g=g,
            beta=beta.bfloat16(),
            output_final_state=on_delta is not None,
            **kwargs,
        )
        if on_delta is not None:
            on_delta(state.float())
        return out.float(), state

    def window_size(length, window, device):
        return window

    def chunked_window_sdpa(q, k, v, *, block_mask, enable_gqa=True):
        window = block_mask
        T = q.shape[2]
        dev = q.device
        if T <= 1024:
            i = torch.arange(T, device=dev)
            mask = (i[:, None] >= i) & (i[:, None] - i < window)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)
        chunks = []
        step = 512
        for start in range(0, T, step):
            end = min(T, start + step)
            k_start = max(0, start - window + 1)
            qi = torch.arange(start, end, device=dev)[:, None]
            ki = torch.arange(k_start, end, device=dev)[None, :]
            mask = (qi >= ki) & (qi - ki < window)
            chunks.append(
                F.scaled_dot_product_attention(
                    q[:, :, start:end],
                    k[:, :, k_start:end],
                    v[:, :, k_start:end],
                    attn_mask=mask,
                    enable_gqa=enable_gqa,
                )
            )
        return torch.cat(chunks, dim=2)

    with (
        patch.object(echo, "chunk_gated_delta_rule", fast),
        patch.object(echo, "window_mask", window_size),
        patch.object(echo, "flex", chunked_window_sdpa),
    ):
        yield


class History:
    """Expose prompt projections and newly appended projections to Recall.step."""

    def __init__(self, base):
        self.base = base
        self.tail = []

    def __getitem__(self, pos):
        n = self.base.shape[0]
        return self.base[pos] if pos < n else self.tail[pos - n]

    def append(self, value):
        self.tail.append(value)


def seed_echo(recall, memory, ids, u):
    _, keys, values = recall.project(u)
    memory.ke, memory.ve = History(keys[0]), History(values[0])
    memory.tokens = list(ids)
    memory.doc = max((p for p, token in enumerate(ids) if token == BOS), default=0)
    c = recall.c
    for n, index in zip(c.orders, memory.index, strict=True):
        first = max(memory.doc + n - 1, len(ids) - c.echo_cap)
        powers = [c.vocab**i for i in range(n)]
        for p in range(first, len(ids)):
            code = sum(ids[p - i] * power for i, power in enumerate(powers))
            slots = index.setdefault(code, [])
            slots.append(p)
            if len(slots) > c.matches:
                del slots[0]


def hook_input(stack, module, fn):
    def hook(_, args):
        fn(args[0])

    stack.callback(module.register_forward_pre_hook(hook).remove)


def pack_states(model, states):
    device = model.embed.weight.device
    positions = torch.tensor([st.position for st in states], device=device)
    layers = []
    for block, *parts in zip(model.blocks, *(st.layers for st in states), strict=True):
        mixes = [p["mixer"] for p in parts]
        if isinstance(block.mixer, echo.GatedDelta):
            mix = dict(
                S=torch.cat([m["S"] for m in mixes]),
                conv=[
                    torch.cat(ts)
                    for ts in zip(*(m["conv"] for m in mixes), strict=True)
                ],
            )
        else:
            length = max(t["k"].shape[1] for t in mixes)
            mix = {
                key: torch.cat(
                    [
                        F.pad(t[key], (0, 0, 0, 0, length - t[key].shape[1], 0))
                        for t in mixes
                    ]
                )
                for key in ("k", "v")
            }
        layers.append(
            dict(
                mixer=mix,
                recall=[p["recall"][0] for p in parts]
                if block.recall is not None
                else None,
            )
        )
    return echo.State(positions, layers)


def batched_window_step(self, u, st, positions):
    # The reference step assumes one absolute position for all rows. Here each
    # keeps its own RoPE position and masks left padding in the merged cache.
    cos, sin = echo.rope_table(positions, self.dim)
    q, k, v = self.project(u, cos[:, None], sin[:, None])
    st["k"] = torch.cat((st["k"], k[:, None]), 1)[:, -self.window :]
    st["v"] = torch.cat((st["v"], v[:, None]), 1)[:, -self.window :]
    q = q.unflatten(1, (self.kv_heads, -1))
    n = st["k"].shape[1]
    valid = torch.arange(n, device=u.device) >= (n - positions[:, None] - 1)
    logits = torch.einsum("bkgd,bnkd->bkgn", q, st["k"]) * self.dim**-0.5
    a = logits.masked_fill(~valid[:, None, None], -torch.inf).softmax(-1)
    return self.w_o(torch.einsum("bkgn,bnkd->bkgd", a, st["v"]).flatten(1))


class Sixth:
    def __init__(self, run, device, quick, batch_size):
        c = echo.Config.from_dict(read_json(run / "config.json"))
        tokenizer = run / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        if c.vocab != self.tokenizer.get_vocab_size() or (
            not quick and c.vocab != VOCAB_SIZE
        ):
            raise ValueError(
                "Checkpoint and tokenizer vocabulary sizes must match (16,384 outside --quick)"
            )
        if any(
            self.tokenizer.token_to_id(token) != i for i, token in enumerate(SPECIAL)
        ):
            raise ValueError(
                "Tokenizer does not have the 0.6 reserved symbols at IDs 0–15"
            )
        self.tokenizer_digest = digest(tokenizer)
        weights = run / "model.safetensors"
        self.digest = digest(weights)
        self.model = load_weights(echo.Model(c), weights, device)
        self.device = device
        self.batch_size = batch_size

    @lru_cache(maxsize=4096)
    def encode(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if any(i < len(SPECIAL) for i in ids):
            raise ValueError("Ordinary text encoded to a reserved 0.6 token")
        return ids

    def decode(self, tokens):
        return decode_text(self.tokenizer, tokens)

    def prefix(self, turns, lang, system):
        complete = len(turns) // 2 * 2
        if any(
            t["role"] != ("assistant" if i % 2 else "user") for i, t in enumerate(turns)
        ):
            raise ValueError("Chat turns must alternate user and assistant")
        ids, _ = chat_ids(
            lang,
            [self.encode(t["content"]) for t in turns[:complete]],
            self.encode(system) if system else None,
        )
        if complete < len(turns):
            ids.extend([USER, *self.encode(turns[-1]["content"]), END, ASSISTANT])
        return ids

    def forward(self, ids):
        with prefill_kernels(self.device):
            return self.model(ids)

    def prefill(self, ids):
        state = self.model.init_state()
        state.position = len(ids)
        x = torch.tensor([ids], device=self.device)
        gated = iter(
            st["mixer"]
            for block, st in zip(self.model.blocks, state.layers, strict=True)
            if isinstance(block.mixer, echo.GatedDelta)
        )

        def save_conv(mixer, st, u):
            keep = echo.CONV - 1
            st["conv"] = [
                F.pad(w(u[:, -keep:]), (0, 0, max(0, keep - len(ids)), 0))
                for w in (mixer.w_q, mixer.w_k, mixer.w_v)
            ]

        def save_window(mixer, st, u):
            start = max(0, len(ids) - mixer.window)
            cos, sin = echo.rope_table(
                torch.arange(start, len(ids), device=self.device), mixer.dim
            )
            _, st["k"], st["v"] = mixer.project(
                u[:, start:], cos[:, None], sin[:, None]
            )

        with ExitStack() as stack:
            stack.enter_context(
                prefill_kernels(self.device, lambda S: next(gated).update(S=S))
            )
            for block, st in zip(self.model.blocks, state.layers, strict=True):
                mix = block.mixer
                save = save_conv if isinstance(mix, echo.GatedDelta) else save_window
                hook_input(
                    stack, mix, lambda u, fn=save, m=mix, ms=st["mixer"]: fn(m, ms, u)
                )
                if block.recall is not None:
                    hook_input(
                        stack,
                        block.recall,
                        lambda u, r=block.recall, mem=st["recall"][0]: seed_echo(
                            r, mem, ids, u
                        ),
                    )
            # Only the last position needs a vocabulary projection during prefill.
            stack.callback(
                self.model.norm.register_forward_pre_hook(
                    lambda _, args: (args[0][:, -1:],)
                ).remove
            )
            logits = self.model(x)[0, -1]
        return logits, state

    def generate(self, requests, *, repeat=0.55, block=True):
        if not requests:
            return []
        first, states = zip(*(self.prefill(ids) for ids, *_ in requests), strict=True)
        logits = torch.stack(first)
        state = pack_states(self.model, states)
        invalid = set(range(len(SPECIAL))) - {END}
        finished = [False] * len(requests)
        generated = [[] for _ in requests]
        seeds = [req[3] for req in requests]
        with patch.object(echo.WindowAttention, "step", batched_window_step):
            while not all(finished):
                tokens = [END] * len(requests)
                for i, row in enumerate(logits.float().cpu().numpy()):
                    _, limit, temp, _ = requests[i]
                    if finished[i] or len(generated[i]) >= limit:
                        finished[i] = True
                        continue
                    token, seeds[i] = compare_chat.choose(
                        row, generated[i], invalid, temp, repeat, seeds[i], block=block
                    )
                    if token == END:
                        finished[i] = True
                    else:
                        tokens[i] = token
                        generated[i].append(token)
                        finished[i] = len(generated[i]) >= limit
                if not all(finished):
                    logits, state = self.model.step(
                        torch.tensor(tokens, device=self.device), state
                    )
        return [
            (self.decode(ids).strip(), len(ids), seed)
            for ids, seed in zip(generated, seeds, strict=True)
        ]


class Legacy:
    batch_size = 1

    def __init__(self, run, tokenizer, device, quick):
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.decoder = decoders.ByteLevel()
        if quick and run is None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(17941)
                c = LegacyConfig(
                    vocab=self.tokenizer.get_vocab_size(),
                    width=16,
                    layers=1,
                    heads=2,
                    kv_heads=1,
                    hidden=24,
                    banks=2,
                    window=1024,
                )
                self.model = Franok(c).to(device).eval()
            self.digest = "random-init-v5-smoke-seed-17941"
        else:
            c = LegacyConfig(**read_json(run / "config.json"))
            weights = run / "model.safetensors"
            self.model = load_weights(Franok(c), weights, device)
            self.digest = digest(weights)
        if c.vocab != self.tokenizer.get_vocab_size() or c.window != 1024:
            raise ValueError("Expected the 0.5 tokenizer and a 1,024-token checkpoint")

    def prefix(self, turns, lang, system):
        return compare_chat.legacy_prefix(
            lambda text: self.tokenizer.encode(text).ids,
            turns,
            lang,
            system,
            conditioned=True,
        )

    def generate(self, requests, *, repeat, block):
        for head, limit, temp, seed in requests:
            if len(head) + limit > self.model.c.window:
                raise ValueError("0.5 recall request exceeds its 1,024-token window")
            decoder = Decoder(self.model)
            logits = decoder.prefill(head)
            tokens = []
            for j in range(limit):
                token, seed = compare_chat.choose(
                    logits.float().cpu().numpy(),
                    tokens,
                    {0, 1, 3, 4, 5, 6},
                    temp,
                    repeat,
                    seed,
                    block=block,
                )
                if token == END:
                    break
                tokens.append(token)
                if j + 1 < limit:
                    logits = decoder.step(token)
            yield self.tokenizer.decode(tokens).strip(), len(tokens), seed


def historical_samples(data, tokenizer, quick):
    if data is None:
        for lang, pre, suffix in (
            ("en", "The café opens at eight.", " We can meet there before work."),
            (
                "tr",
                "Kütüphane saat sekizde açılıyor.",
                " İşten önce orada buluşabiliriz.",
            ),
        ):
            ident = hashlib.sha256((pre + suffix).encode()).hexdigest()
            yield lang, "smoke-fixture", pre, suffix, dict(sha256=ident)
        return
    source_tok = Tokenizer.from_file(str(tokenizer))
    source_tok.decoder = decoders.ByteLevel()
    prior = read_json(HISTORICAL / "franok05-byte.json")["items"]
    rows = (
        [next(r for r in prior if r["lang"] == lang) for lang in ("en", "tr")]
        if quick
        else prior
    )
    for row in rows:
        lang, name, offset = row["lang"], row["collection"], row["offset"]
        path = data / lang / row["file"]
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing historical 0.5 byte-fluency shard: {path}"
            )
        with path.open("rb") as file:
            file.seek(2 * offset)
            raw = file.read(1024)
        text = (
            byte_fluency.text_window(
                source_tok, np.frombuffer(raw, dtype="<u2").astype(int)
            )
            if len(raw) == 1024
            else None
        )
        if text is None or (
            hashlib.sha256("".join(text).encode()).hexdigest(),
            len(text[1].encode()),
        ) != (row["sha256"], row["bytes"]):
            raise ValueError(
                f"Historical bytes differ from the 0.5 report: {path} at token {offset}"
            )
        yield lang, name, *text, {key: row[key] for key in ("file", "offset", "sha256")}


def reading(sixth, suite, quick):
    from . import transfer

    ids = read_json(ROOT / "tests/transfer_ids.json")[suite]
    if quick:
        ids = ids[:2]
    items = list(transfer.cases(suite, ids))
    rows = []
    for pos in range(0, len(items), sixth.batch_size):
        batch = items[pos : pos + sixth.batch_size]
        heads = [
            sixth.prefix(
                [dict(role="user", content=item["prompt"])],
                item["lang"],
                transfer.SYSTEM[item["lang"]],
            )
            for item in batch
        ]
        outputs = (
            sixth.generate(
                [(h, 4 if quick else 24, 0, 0) for h in heads], repeat=0, block=False
            )
            if suite == "xquad"
            else [None] * len(heads)
        )
        for item, head, outcome in zip(batch, heads, outputs, strict=True):
            row = dict(
                weights=sixth.digest,
                lang=item["lang"],
                key=item["key"],
                prompt_tokens=len(head),
            )
            if outcome is not None:
                row.update(
                    answer=outcome[0],
                    **transfer.grade(outcome[0], item["answers"], item["lang"]),
                )
            else:
                tails = [sixth.encode(choice) for choice in item["choices"]]
                inputs = [
                    torch.tensor(head + t[:-1], device=sixth.device) for t in tails
                ]
                logits = sixth.forward(
                    torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
                )[:, len(head) - 1 :]
                scores = [
                    float(
                        logits[j, : len(t)]
                        .log_softmax(-1)
                        .gather(1, torch.tensor(t, device=sixth.device)[:, None])
                        .sum()
                    )
                    / len(item["choices"][j])
                    for j, t in enumerate(tails)
                ]
                prediction = int(np.argmax(scores))
                row.update(
                    gold=item["gold"],
                    prediction=prediction,
                    correct=prediction == item["gold"],
                    scores=scores,
                )
            rows.append(row)
    metrics = ("correct",) if suite == "belebele" else ("exact", "f1")
    summary = {}
    for lang in ("en", "tr"):
        subset = [r for r in rows if r["lang"] == lang]
        summary[lang] = dict(
            count=len(subset),
            **{key: sum(r[key] for r in subset) / len(subset) for key in metrics},
        )
    return dict(
        suite=suite,
        dataset_revision=transfer.REV if suite == "belebele" else transfer.XQUAD,
        weights=sixth.digest,
        summary=summary,
        items=rows,
    )


@torch.inference_mode()
def main(default_part="all"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        type=Path,
        required=True,
        help="0.6 config, FP32 weights and tokenizer directory",
    )
    p.add_argument("--out", type=Path, required=True, help="Output directory")
    p.add_argument("--part", choices=("all", *PARTS), default=default_part)
    p.add_argument(
        "--data",
        type=Path,
        help="The historical work/third/data directory for byte fluency",
    )
    p.add_argument(
        "--v5-run", type=Path, help="The released 0.5 FP32 checkpoint directory"
    )
    p.add_argument(
        "--v5-tokenizer", type=Path, default=ROOT / "work/v5/export/tokenizer.json"
    )
    p.add_argument(
        "--filler",
        type=Path,
        action="append",
        help="Held-out dialogue fixture or transcript JSON; repeat for multiple files",
    )
    p.add_argument("--device", choices=("cuda", "cpu"))
    p.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    p.add_argument(
        "--batch-size", type=int, help="Maximum number of simultaneous cached decodes"
    )
    p.add_argument("--seed", type=int, default=17941, help="Recall case seed")
    p.add_argument(
        "--recall-cases",
        type=int,
        help="Recall cases per language (default 8, or 1 in quick mode)",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test with subsets and short recall depths; not a benchmark",
    )
    a = p.parse_args()
    parts = PARTS if a.part == "all" else (a.part,)
    device = torch.device(a.device or ("cpu" if a.quick else "cuda"))
    batch_size = (
        a.batch_size
        if a.batch_size is not None
        else (4 if device.type == "cuda" else 1)
    )
    count = a.recall_cases if a.recall_cases is not None else (1 if a.quick else 8)
    if batch_size < 1 or count < 1:
        p.error("--batch-size and --recall-cases must be positive")
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; the local smoke test uses --quick --device cpu")
    if not a.quick and device.type != "cuda":
        p.error("The full evaluation requires CUDA; use --quick for CPU")
    if not a.quick and "byte" in parts and a.data is None:
        p.error("--data is required for full byte fluency; use the 0.5 held-out shards")
    if not a.quick and "recall" in parts and a.v5_run is None:
        p.error("--v5-run is required for the 1k recall baseline")
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    sixth = Sixth(a.run, device, a.quick, batch_size)
    manifest = dict(
        quick=a.quick,
        device=device.type,
        precision=PRECISION[device.type],
        weights=sixth.digest,
        tokenizer_sha256=sixth.tokenizer_digest,
        results={},
    )
    for part in parts:
        if part == "chat":
            for suite in CHAT_SUITES:
                cases = read_json(ROOT / "tests" / (suite + ".json"))
                if a.quick:
                    cases = [
                        dict(next(sc for sc in cases if sc["lang"] == lang), maxNew=4)
                        for lang in ("en", "tr")
                    ]
                rows = compare_chat.conversations(
                    cases, sixth.prefix, sixth.generate, 0, batch_size=batch_size
                )
                filename = suite + ".json"
                write_json(
                    a.out / filename,
                    dict(
                        model="Franok",
                        weights_sha256=sixth.digest,
                        storage=["float32"],
                        conversations=rows,
                    ),
                )
                manifest["results"][filename] = dict(
                    cases=len(rows), turns=sum(len(row["checks"]) for row in rows)
                )
            continue
        if part == "byte":
            samples = historical_samples(a.data, a.v5_tokenizer, a.quick)
            result = byte_fluency.measure(
                samples,
                sixth.encode,
                sixth.decode,
                sixth.forward,
                sixth.digest,
                [BOS],
                device,
            )
        elif part in ("belebele", "xquad"):
            result = reading(sixth, part, a.quick)
        else:
            legacy = Legacy(a.v5_run, a.v5_tokenizer, device, a.quick)
            filler = a.filler or [
                HISTORICAL / f"franok05-{suffix}-conversations.json"
                for suffix in ("user", "v5")
            ]
            result = long_session.evaluate(
                sixth, legacy, filler, quick=a.quick, seed=a.seed, count=count
            )
        filename = part + ".json"
        write_json(a.out / filename, result)
        manifest["results"][filename] = result["summary"]
    write_json(
        a.out / ("summary.json" if a.part == "all" else f"summary-{a.part}.json"),
        manifest,
    )
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
