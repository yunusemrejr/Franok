"""Run the same conversation script on an unquantized Franok checkpoint or its peer."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer, decoders
from safetensors.torch import load_file
from franok.model import Config, Franok
from franok.incremental import Decoder
from training.extended.dialogue import DEFAULT
from .reading import PEERS


def normal(text):
    s = unicodedata.normalize("NFKC", text).replace("I", "ı").replace("İ", "i").lower()
    return re.sub(r"[^\w:.]+", " ", s).strip().rstrip(".")


def meets(answer, criteria, case):
    if criteria is None:
        return None
    return any(
        (
            answer == c
            if case.get("verbatim")
            else normal(answer) == normal(c)
            if case.get("exact")
            else normal(c) in normal(answer)
        )
        for c in criteria
    )


def legacy_prefix(encode, turns, lang, system, *, conditioned):
    ids = [1, 5 if lang == "en" else 6]
    if conditioned:
        ids.extend(encode(system) + [2])
    for t in turns:
        is_user = t["role"] == "user"
        ids.extend(([3] if is_user else [4]) + encode(t["content"]) + ([] if is_user else [2]))
    return ids + [4]


def choose(logits, generated, invalid, temperature, repeat_penalty, seed, *, block=True):
    logits[list(invalid)] = -np.inf
    if repeat_penalty and generated:
        logits[list(set(generated[-32:]))] -= repeat_penalty
    if block and len(generated) >= 3:
        for k in range(3, len(generated)):
            if generated[k - 3 : k] == generated[-3:]:
                logits[generated[k]] = -np.inf
    if temperature == 0:
        return int(np.argmax(logits)), seed
    best = np.argpartition(-logits, 48)[:48]
    best = best[np.argsort(-logits[best])]
    prob = np.exp((logits[best] - logits[best[0]]) / temperature, dtype="float64")
    n = 1 + np.searchsorted(prob.cumsum(), 0.89 * prob.sum())
    prob = prob[:n]
    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
    return int(best[np.searchsorted(prob.cumsum(), (seed / 4294967296) * prob.sum())]), seed


def conversations(cases, prefix, generate, temperature, *, peer=None, batch_size=1):
    out = []
    for start in range(0, len(cases), batch_size):
        group = cases[start : start + batch_size]
        rows = [dict(id=sc["case"], lang=sc["lang"], turns=[], checks=[]) for sc in group]
        seeds = [17941] * len(group)
        for j in range(max(len(sc["turns"]) for sc in group)):
            pending = []
            for i, (sc, row) in enumerate(zip(group, rows, strict=True)):
                if j >= len(sc["turns"]):
                    continue
                lang = sc["lang"]
                row["turns"].append(dict(role="user", content=sc["turns"][j]))
                guide = DEFAULT[lang]
                if peer:
                    name = "SmolLM" if peer == "smollm2" else "LFM2"
                    guide = guide.replace("Franok'sun", f"{name}'sin").replace("Franok", name)
                ids = prefix(row["turns"], lang, sc.get("system", guide))
                pending.append((i, (ids, sc.get("maxNew", 64), sc.get("temperature", temperature), seeds[i])))
            for (i, _), (answer, count, seed) in zip(pending, generate([req for _, req in pending]), strict=True):
                sc, row = group[i], rows[i]
                seeds[i] = seed
                row["turns"].append(dict(role="assistant", content=answer))
                criteria = sc["expect"][j]
                if peer and criteria == ["franok"]:
                    criteria = ["smollm", "smol lm"] if peer == "smollm2" else ["lfm2", "lfm 2"]
                row["checks"].append(dict(criterion=criteria, passed=meets(answer, criteria, sc), tokens=count))
        out.extend(rows)
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path)
    p.add_argument("--peer", nargs="?", const="smollm2", choices=PEERS)
    p.add_argument("--cases", type=Path, default=Path("tests/conversations.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--temperature", type=float, default=0.58, help="sampling temperature for cases that do not set one")
    p.add_argument("--repeat-penalty", type=float, default=0.55, help="subtracted from the logit of each token generated in the last 32 steps")
    args = p.parse_args()
    if args.peer:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        repo, revision = PEERS[args.peer]
        tk = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            repo, revision=revision, local_files_only=True
        ).eval()
        stop = tk.eos_token_id
        invalid = set(tk.all_special_ids) - {stop}

        def prefix(turns, lang, system):
            return tk.apply_chat_template(
                [{"role": "system", "content": system}, *turns],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )

        def decode(x):
            return tk.decode(x, skip_special_tokens=True)

        def step(ids, prev):
            o = model(torch.tensor([ids]), past_key_values=prev, use_cache=True)
            return o.logits[0, -1].float().numpy().copy(), o.past_key_values

    else:
        cfg = Config(**json.loads((args.run / "config.json").read_text()))
        model = Franok(cfg).eval()
        weights = args.run / "model.safetensors"
        tensors = load_file(str(weights))
        storage = sorted(
            {str(t.dtype).removeprefix("torch.") for t in tensors.values()}
        )
        model.load_state_dict(tensors)
        del tensors
        with weights.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        tk = Tokenizer.from_file("work/data/tokenizer.json")
        tk.decoder = decoders.ByteLevel()
        stop = 2
        invalid = {0, 1, 3, 4, 5, 6}

        def prefix(turns, lang, system):
            ids = legacy_prefix(lambda text: tk.encode(text).ids, turns, lang, system, conditioned=cfg.window >= 1024)
            return (
                ids
                if len(ids) < cfg.window - 64
                else ids[:2] + ids[-(cfg.window - 66) :]
            )

        def decode(x):
            return tk.decode(x)

        def step(ids, prev):
            if prev is None:
                prev = Decoder(model)
                next_logits = prev.prefill(ids)
            else:
                next_logits = prev.step(ids[0])
            return next_logits.float().numpy().copy(), prev

    def generate(requests):
        for ids, limit, temp, seed in requests:
            cache = None
            generated = []
            for _ in range(limit):
                logits, cache = step(ids, cache)
                token, seed = choose(logits, generated, invalid, temp, args.repeat_penalty, seed)
                if token == stop:
                    break
                generated.append(token)
                ids = [token]
            yield decode(generated).strip(), len(generated), seed

    out = conversations(json.loads(args.cases.read_text()), prefix, generate, args.temperature, peer=args.peer)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(
            dict(
                model=repo.split("/")[-1] if args.peer else "Franok",
                **(
                    {"revision": revision}
                    if args.peer
                    else {"weights_sha256": digest, "storage": storage}
                ),
                conversations=out,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
