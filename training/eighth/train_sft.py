"""Assistant-only supervised fine-tuning for Franok 0.8."""
import argparse
import shutil
from pathlib import Path

import torch
from tokenizers import Tokenizer

from training.eighth.common import load_model
from training.eighth.train_base import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True); p.add_argument('--tokenizer', required=True)
    p.add_argument('--out', required=True); p.add_argument('--steps', type=int, default=1200)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.init, device='cuda' if torch.cuda.is_available() else 'cpu')
    tok = Tokenizer.from_file(args.tokenizer)
    shutil.copyfile(args.tokenizer, out / 'tokenizer.json')
    train(model, tok, out, [(args.steps // 2, 2048), (args.steps - args.steps // 2, 4096)], stage='B', resume=args.resume)


if __name__ == '__main__':
    main()
