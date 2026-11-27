"""Builds a small random Franok 0.6 model, exports it three ways and records PyTorch reference logits."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from franok.echo import BOS, Config, Model
from training.sixth.export import export

SMALL = dict(
    vocab=128, width=64, layers=4, kinds="GSGS", echo_layers=(1, 3), g_heads=2, g_dim=32, s_heads=4, s_kv_heads=2,
    s_dim=16, window=16, ffn=96, echo_heads=2, echo_dim=16, echo_cap=64,
)


def token_stream(vocab, seed=7):
    g = torch.Generator().manual_seed(seed)
    draw = lambda n: torch.randint(16, vocab, (n,), generator=g).tolist()
    head = draw(60)
    ids = [BOS] + head
    ids += head[5:17] + draw(9) + head[5:17] + draw(30)  # repeated 12-grams, one of them beyond the echo cap
    ids += ids[-40:-28] + draw(70) + head[20:30] + draw(20)
    ids += [BOS] + draw(14) + head[5:17] + draw(25)  # a new document: earlier text must not match
    tail = ids[-30:-18]
    ids += tail + draw(8) + tail + [ids[3]] * 4 + draw(30)
    return ids


def build(config):
    torch.manual_seed(3)
    model = Model(Config.from_dict(config)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1 and name.endswith("weight"):
                p.mul_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith(("w_o.weight", "w_down.weight")):
                p.mul_(2.5)
            elif name.endswith("w_eo.weight"):
                p.mul_(12)
            elif name.endswith(("slot_bias", "dist_bias", "null_bias")):
                p.copy_(torch.randn_like(p))
    return model


def main(out):
    out = Path(out)
    model = build(SMALL)
    run = out / "run"
    run.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(run / "model.safetensors"))
    (run / "config.json").write_text(json.dumps(model.c.to_dict()))
    ids = token_stream(SMALL["vocab"])
    state, logits = model.init_state(), []
    for token in ids:
        step, state = model.step(torch.tensor([token]), state)
        logits.append(step[0].tolist())
    for weights, embed in (("f32", 32), ("q8", 8), ("q4", 8), ("q4", 4)):
        export(run, out / f"{weights}{embed}", weights, embed)
    (out / "reference.json").write_text(json.dumps({"ids": ids, "logits": logits}))


if __name__ == "__main__":
    main(sys.argv[1])
