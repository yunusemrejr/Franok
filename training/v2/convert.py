"""Build the Franok 2 initial checkpoint from a Franok 0.8 (franok-echo-v3) or 0.7 (franok-echo-v2) f32 export.

python -m training.v2.convert --manifest model-f32.json --weights model.f32 --out RUN [--check-tokens tokens.u16]

--manifest and --weights are local files or https URLs; the weights size and sha256 must match the manifest. The backbone, Sense and
Plan's trunk, norms, heads and Pick head are copied (Plan's steer columns into the first 38 columns of Helm's steer maps), Vault and
the LoRA bank are dropped, Helm's gates and the steer columns of its new classes start at zero, its new heads small random.
The converted network reproduces the source's logits without Vault and LoRA. RUN holds model.safetensors, config.json and, when the
manifest's folder has one, tokenizer.json: the folder that training.v2.train --init and training.v2.export read.
"""

import argparse
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch

from franok.echo import Config, Model
from training.seventh.convert import fail, fetch, probe_ids, read_f32, tensor_layout
from training.sixth.train import open_tokens, save_checkpoint

TIMEOUT = 60
FORMATS = ("franok-echo-v2", "franok-echo-v3")
MAX_LOGIT_DIFF = 1e-3  # the only difference is the summation order over 47 register columns instead of 38
DROPPED = ("vault", "vault_norm", "lora")


def read_text(source):
    if source.startswith("https://"):
        with urllib.request.urlopen(urllib.request.Request(source), timeout=TIMEOUT) as response:
            return response.read().decode()
    if "://" in source:
        fail("--manifest must be a local file or an https URL")
    return Path(source).read_text()


def is_dropped(name):
    """Export names of the Vault and LoRA tensors: blocks.N.vault.*, blocks.N.lora.*."""
    parts = name.split(".")
    return len(parts) > 2 and parts[0] == "blocks" and parts[2] in DROPPED


def source_configs(manifest):
    """(the source network without Vault and LoRA, the Franok 2 network)."""
    source = Config.from_dict(manifest["config"])
    if source.plan_layer < 0 or not source.plan_pick or not source.sense_width:
        fail("the source has no Plan, Pick or Sense circuit: convert a 0.7 or 0.8 export")
    if source.helm:
        fail("the source is already a Helm model")
    plain = {**source.to_dict(), "vault_layers": (), "lora_adapters": 0, "lora_names": ()}
    return Config.from_dict(plain), Config.from_dict({**plain, "helm": True})


def read_circuits(manifest, payload, reference):
    """plan.* and sense.* tensors of the f32 payload by their own names, shapes checked against `reference`, a state dict."""
    state = {}
    for name, entry in manifest["tensors"].items():
        if not name.startswith(("plan.", "sense.")):
            continue
        shape = tuple(entry["shape"])
        if name not in reference or shape != tuple(reference[name].shape):
            fail(f"tensor {name} has shape {shape}, the 0.8 network without Vault and LoRA needs {tuple(reference[name].shape) if name in reference else 'none'}")
        if entry["type"] != "f32" or entry["bytes"] != 4 * int(np.prod(shape)) or entry["offset"] + entry["bytes"] > len(payload):
            fail(f"tensor {name} is not f32 inside the file")
        array = np.frombuffer(payload[entry["offset"] : entry["offset"] + entry["bytes"]], dtype="<f4").reshape(shape)
        state[name] = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    return state


def helm_state(plan_state, config):
    """Source Plan tensors under Helm's names; each steer map [width, 38] gains zero columns for the new classes."""
    state = {}
    for name, tensor in plan_state.items():
        if name.startswith("plan.steer."):
            padded = torch.zeros(tensor.shape[0], config.register_size)
            padded[:, : tensor.shape[1]] = tensor
            tensor = padded
        state[name.replace("plan.", "helm.", 1)] = tensor
    return state


def next_token_loss(model, path, seq, rows):
    """Mean next-token cross entropy of `model` on the first `rows` windows of `seq`+1 tokens of a uint16 file."""
    tokens = open_tokens(path, seq + 1)
    count = min(rows, (len(tokens) - 1) // seq)
    ids = torch.from_numpy(np.stack([tokens[i * seq : i * seq + seq + 1] for i in range(count)]).astype(np.int64))
    with torch.no_grad():
        logits = model(ids[:, :-1])
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).item(), count * seq


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, help="model-f32.json of the 0.8 or 0.7 release, file or https URL")
    p.add_argument("--weights", required=True, help="model.f32 file or its https URL")
    p.add_argument("--out", required=True, help="new checkpoint folder (must not hold files yet)")
    p.add_argument("--sha256", help="expected sha256 of the weights file; default: the manifest's own")
    p.add_argument("--seed", type=int, default=1842, help="seed of the new heads")
    p.add_argument("--check-tokens", help="uint16 token file: report the mean next-token loss of the converted model on it")
    p.add_argument("--check-seq", type=int, default=256)
    p.add_argument("--check-rows", type=int, default=8)
    args = p.parse_args(argv)

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        fail(f"{out} already holds files; give a new folder")
    manifest = json.loads(read_text(args.manifest))
    if manifest.get("format") not in FORMATS or manifest.get("weights") != "f32" or manifest.get("embed") != "f32":
        fail(f"{args.manifest} is not a franok-echo f32 export of format {' or '.join(FORMATS)}")
    plain, new = source_configs(manifest)
    backbone = Config.from_dict({**plain.to_dict(), "plan_layer": -1, "sense_width": 0})
    layout = tensor_layout(backbone)
    unknown = sorted(n for n in manifest["tensors"] if n not in layout and not is_dropped(n) and not n.startswith(("plan.", "sense.")))
    if unknown:
        fail(f"manifest tensors outside the Echo layout: {unknown}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".convert-") as work:
        weights = fetch(args.weights, work, manifest["bytes"], args.sha256 or manifest["sha256"])
        payload = np.memmap(weights, dtype="u1", mode="r")
        kept = {**manifest, "tensors": {n: t for n, t in manifest["tensors"].items() if n in layout}}
        state = read_f32(kept, weights, backbone)
        reference = Model(plain)
        circuits = read_circuits(manifest, payload, reference.state_dict())
        missing = sorted(set(reference.state_dict()) - set(state) - set(circuits))
        if missing:
            fail(f"the export lacks tensors of the 0.8 network: {missing}")
        reference.load_state_dict({**state, **circuits})

        torch.manual_seed(args.seed)
        model = Model(new)
        plan_keys = {k: v for k, v in circuits.items() if k.startswith("plan.")}
        result = model.load_state_dict(
            {**state, **{k: v for k, v in circuits.items() if k.startswith("sense.")}, **helm_state(plan_keys, new)}, strict=False
        )
        fresh = {k for k in model.state_dict() if k.startswith(("helm.level.", "helm.reasoning.", "helm.mode.", "helm.mode_norm.", "helm.gate."))}
        if result.unexpected_keys or set(result.missing_keys) != fresh:
            fail(f"state mismatch: missing {sorted(set(result.missing_keys) - fresh)}, unexpected {result.unexpected_keys}")
        model.eval(), reference.eval()
        ids = probe_ids(new)
        with torch.no_grad():
            difference = (model(ids) - reference(ids)).abs().max().item()
        if difference > MAX_LOGIT_DIFF:
            fail(f"the converted model differs from the source without Vault and LoRA by {difference:.3g} in logits")
        loss = next_token_loss(model, args.check_tokens, args.check_seq, args.check_rows) if args.check_tokens else None
        save_checkpoint(out, model)
        tokenizer = Path(args.manifest).parent / "tokenizer.json"
        if "://" not in args.manifest and tokenizer.is_file():
            (out / "tokenizer.json").write_bytes(tokenizer.read_bytes())

    total = sum(p.numel() for p in model.parameters())
    print(f"wrote {out}: {total:,} parameters, source logits reproduced to {difference:.3g} (max abs difference)")
    if loss:
        print(f"next-token loss {loss[0]:.4f} over {loss[1]} tokens of {args.check_tokens}")
    if not (out / "tokenizer.json").is_file():
        print("note: no tokenizer.json beside the manifest; pass --tokenizer to training.v2.export", file=sys.stderr)


if __name__ == "__main__":
    main()
