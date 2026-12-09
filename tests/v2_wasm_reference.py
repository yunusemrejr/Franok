"""Create v4 exports and step references using the exact exported f16 weights."""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from franok.echo import Config, Model
from training.v2.export import export
from tests.v2_model import SMALL, randomize_couplings

IDS = [1, 5, 6, 22, 2, 3, 17, 18, 19, 2, 4] + [20 + i % 40 for i in range(18)] + [2, 3, 41, 42, 43, 2, 4] + [24 + i % 40 for i in range(28)]
FORCE = {"level": 2, "reasoning": 1, "mode": 2}
assert len(IDS) == 64

def reference(model):
    model.eval()
    state = model.init_state()
    result = []
    for i, token in enumerate(IDS):
        force = FORCE if i >= 30 else None
        logits, state = model.step(torch.tensor([token]), state, force=force)
        p = state.plan
        result.append({"logits": logits[0].tolist(), "own": p["own"][0].tolist(), "mode": p["mode"][0].tolist(),
                       "reg": p["p"][0].tolist() + p["mode_register"][0].tolist(), "active": bool(p["active"][0]), "pick": int(p["pick"][0].argmax())})
    return result

def main(directory):
    torch.set_num_threads(1)
    out = Path(directory)
    torch.manual_seed(43)
    model = randomize_couplings(Model(Config.v2(**SMALL)).eval())
    run = out / 'run'
    run.mkdir()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, run / 'model.safetensors')
    (run / 'config.json').write_text(json.dumps(model.c.to_dict()))
    (run / 'tokenizer.json').write_text('{}')
    for fmt in ('f16', 'q8', 'q4'):
        export(run, out / fmt, fmt)
    model.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
    (out / 'reference.json').write_text(json.dumps({'ids': IDS, 'force': FORCE, 'steps': reference(model)}))
    real_run, real_out = Path('/tmp/v2init'), Path('/tmp/v2out')
    if real_run.is_dir() and real_out.is_dir():
        model = Model(Config.from_dict(json.loads((real_run / 'config.json').read_text()))).eval()
        model.load_state_dict({k: v.half().float() for k, v in load_file(real_run / 'model.safetensors').items()})
        (out / 'real.json').write_text(json.dumps({'ids': IDS, 'force': FORCE, 'steps': reference(model)}))

if __name__ == '__main__':
    main(sys.argv[1])
