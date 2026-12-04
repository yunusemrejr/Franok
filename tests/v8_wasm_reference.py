"""Generate a deterministic, non-degenerate v3 WASM parity fixture."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from tests.echo_reference import SMALL, build
from training.sixth.export import export


def main(directory):
    torch.set_num_threads(1)
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(
        SMALL, sink_tokens=4, vault_layers=(1, 3), vault_heads=4,
        vault_kv_heads=2, vault_dim=16, vault_chunk=32, vault_topk=2,
        lora_adapters=4, lora_rank=16, lora_alpha=16.0,
        lora_names=("general", "reason", "memory", "turkish"),
    )
    model = build(config)
    weights = torch.tensor([0.25, 0.35, 0.15, 0.25])
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("vault.out.weight") or name.endswith(("lora.up_B", "lora.down_B")):
                parameter.normal_(0, 0.05)
        run = out / "run"
        run.mkdir()
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, run / "model.safetensors")
        (run / "config.json").write_text(json.dumps(model.c.to_dict()))
        ids = [1, 3, 17, 18, 4] + [16 + (i * 37 % 112) for i in range(59)]
        state = model.init_state()
        logits = []
        for token in ids:
            result, state = model.step(torch.tensor([token]), state, lora_weights=weights)
            logits.append(result[0].tolist())
        (out / "reference.json").write_text(json.dumps({"ids": ids, "weights": weights.tolist(), "logits": logits}))
        for fmt, embed in (("f32", 32), ("q8", 8), ("q4", 8)):
            export(run, out / fmt, fmt, embed)


if __name__ == "__main__":
    main(sys.argv[1])
