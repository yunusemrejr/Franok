"""Builds a small random Franok 0.7 model, exports it three ways and records the PyTorch step() reference: logits, plan, pick and sense."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from franok.echo import ASSISTANT, BOS, END, USER, Config, Model
from training.sixth.export import export

SMALL = dict(
    vocab=128, width=64, layers=4, kinds="GSGS", echo_layers=(1, 3), g_heads=2, g_dim=32, s_heads=4, s_kv_heads=2,
    s_dim=16, window=16, ffn=96, echo_heads=2, echo_dim=16, echo_cap=64,
    plan_layer=1, plan_width=32, sense_width=16, sense_tokens=12,  # plan_heads and plan_pick keep their 0.7 defaults
)
FORCE = {"decision": 7, "format": 2, "tone": 3}  # applied at every ASSISTANT token of the forced run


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
    # chat turns: an ASSISTANT with no USER before it, two replies ended by END, a reply cut off, a USER while a register is held
    ids += [BOS, ASSISTANT] + draw(5) + [END, USER] + draw(12) + [ASSISTANT] + draw(14) + [END, USER] + draw(6)
    ids += [ASSISTANT] + draw(9) + [USER] + draw(5) + [ASSISTANT] + draw(7) + [END]
    return ids


def build(config):
    torch.manual_seed(3)
    model = Model(Config.from_dict(config)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1 and name.endswith("weight"):
                p.mul_(1 + 0.2 * torch.randn_like(p))
            elif name.startswith(("plan.", "sense.")):
                continue
            elif name.endswith(("w_o.weight", "w_down.weight")):
                p.mul_(2.5)
            elif name.endswith("w_eo.weight"):
                p.mul_(12)
            elif name.endswith(("slot_bias", "dist_bias", "null_bias")):
                p.copy_(torch.randn_like(p))
        # every Plan and Sense parameter non-trivial: norms around 1, matrices and biases drawn wide enough to move the logits
        for name, p in list(model.plan.named_parameters()) + list(model.sense.named_parameters()):
            if name.startswith(("norm_", "pick_norm")):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name == "salience":
                p.copy_(0.5 + torch.randn_like(p))
            elif p.ndim > 1:
                p.copy_((2.0 if name.startswith("lang") else 0.3) * torch.randn_like(p))
            else:
                p.copy_(0.3 * torch.randn_like(p))
    return model


def record(model, ids, force=None):
    """step() over ids: logits, and per token the plan (own and register probabilities at ASSISTANT tokens, else None), the active flag and the pick logits."""
    state, logits, plan, active, pick = model.init_state(), [], [], [], []
    for token in ids:
        step, state = model.step(torch.tensor([token]), state, force)
        logits.append(step[0].tolist())
        asst = token == ASSISTANT
        plan.append({"own": state.plan["own"][0].tolist(), "register": state.plan["p"][0].tolist()} if asst else None)
        active.append(bool(state.plan["active"][0]))
        pick.append(state.plan["pick"][0].tolist())
    return {"logits": logits, "plan": plan, "active": active, "pick": pick}


def main(out):
    out = Path(out)
    model = build(SMALL)
    run = out / "run"
    run.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(run / "model.safetensors"))
    (run / "config.json").write_text(json.dumps(model.c.to_dict()))
    ids = token_stream(SMALL["vocab"])
    plain = record(model, ids)
    forced = record(model, ids, FORCE)
    g = torch.Generator().manual_seed(5)
    rows = [torch.randint(0, SMALL["vocab"], (n,), generator=g).tolist() for n in (0, 1, 7, 12, 30)] + [[1, 2, 3, 15]]
    with torch.no_grad():
        meaning, lang = model.sense(rows)
    reference = {
        "ids": ids, **plain,
        "forced": {"force": FORCE, **forced},
        "sense": {"rows": rows, "meaning": meaning.tolist(), "lang": lang.tolist()},
    }
    (out / "reference.json").write_text(json.dumps(reference))
    for weights, embed in (("f32", 32), ("q8", 8), ("q4", 8), ("q4", 4)):
        export(run, out / f"{weights}{embed}", weights, embed)


if __name__ == "__main__":
    main(sys.argv[1])
