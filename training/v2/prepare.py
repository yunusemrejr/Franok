"""Build the Franok 2 pretraining token shards and the manifest that training.sixth.train samples from.

python -m training.v2.prepare --set cpt --out DIR [--budget-tokens N] [--workers 16]
python -m training.v2.prepare --set logic --out DIR2 ...

Stages the tokenizer into DIR, pins every source (dataset commit and licence, written to DIR/sources.json), then runs the
0.6 streaming writer: documents are streamed (nothing is downloaded whole except small chat files), deduplicated by
hash, tokenized and appended to DIR/train-<source>.bin and val-<source>.bin, with a resumable state file per source.
DIR/manifest.json lists every source with its weight (the nominal token share after pinning).
"""
import argparse
import fcntl
import hashlib
import json
import math
import shutil
from pathlib import Path

from tokenizers import Tokenizer

from training.sixth.prepare import pretrain

from .sources import SETS, load_specs

TOKENIZER = Path("work/v8/exports/tokenizer.json")


def stage_tokenizer(source, root):
    """Copy the tokenizer next to the shards; a different tokenizer already there means the shards would not match."""
    target = root / "tokenizer.json"
    if not source.is_file():
        raise FileNotFoundError(f"tokenizer not found: {source}")
    if target.exists() and hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest():
        raise ValueError(f"{target} differs from {source}; use a new output directory")
    shutil.copyfile(source, target)
    return Tokenizer.from_file(str(target))


def describe(specs, budget):
    """One line per source: nominal share, shard target (1.2x the share, as write_source caps it) and licence."""
    lines = []
    for s in specs:
        lines.append(f"{s.name:18} {s.share:6.1%}  <= {math.ceil(1.2 * s.share * budget):>14,} tokens  {s.license}  {s.repo}@{s.revision[:10]}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--set", choices=sorted(SETS), required=True, help="cpt: shared continued pretraining; logic: the Logic anneal")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget-tokens", type=int, help="tokens the trainer will consume (default: 2.4e9 for cpt, 4.5e8 for logic); each source is written up to 1.2x its share")
    p.add_argument("--workers", type=int, default=16, help="sources written in parallel")
    p.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    p.add_argument("--pin-only", action="store_true", help="pin the sources and print the plan without downloading text")
    args = p.parse_args()
    entries, default_budget = SETS[args.set]
    budget = args.budget_tokens or default_budget
    if min(budget, args.workers) < 1:
        p.error("--budget-tokens and --workers must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another prepare run holds {args.out}") from None
        tok = stage_tokenizer(args.tokenizer, args.out)
        specs, unavailable = load_specs(args.out / "sources.json", entries, min(args.workers, 8))
        print(describe(specs, budget), flush=True)
        if args.pin_only:
            return
        pretrain(specs, tok, args.out, args.out / "downloads", budget, args.workers, unavailable)
    manifest = json.loads((args.out / "manifest.json").read_text())
    print(f"done: {manifest['train_tokens']:,} train tokens, complete={manifest['complete']}", flush=True)


if __name__ == "__main__":
    main()
