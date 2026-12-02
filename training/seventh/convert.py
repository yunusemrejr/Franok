"""Build a Franok 0.7 checkpoint from the released Franok 0.6 f32 export.

python -m training.seventh.convert --manifest web/model-f32.json --weights PATH_OR_URL --out RUN

The 0.6 weights are copied unchanged; the Plan and Sense parameters start as work/v7/spec.md says (steering zero).
--weights is the model.f32 file or its https URL (web/release.json formats.f32.url); its size and sha256 must match the manifest.
"""

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from franok.echo import ASSISTANT, END, USER, Config, Model
from training.sixth.train import save_checkpoint

CHUNK = 1 << 20
TIMEOUT = 60


def fail(message):
    sys.exit(f"error: {message}")


def tensor_layout(c):
    """Export tensor name -> checkpoint keys in row order (the inverse of training.sixth.export, f32 only)."""
    layout = {"embed": ["embed.weight"], "norm": ["norm.weight"]}
    for i, kind in enumerate(c.kinds):
        p = f"blocks.{i}."
        layout[p + "norm1"], layout[p + "norm2"] = [p + "norm1.weight"], [p + "norm2.weight"]
        layout[p + "ffn.up"] = [p + "ffn.w_gate.weight", p + "ffn.w_up.weight"]
        layout[p + "ffn.down"] = [p + "ffn.w_down.weight"]
        if kind == "G":
            layout[p + "g.in"] = [p + f"mixer.w_{x}.weight" for x in "qkvg"]
            layout[p + "g.ba"] = [p + "mixer.w_b.weight", p + "mixer.w_a.weight"]
            layout[p + "g.conv"] = [p + f"mixer.conv_{x}" for x in "qkv"]
            layout[p + "g.a_log"], layout[p + "g.dt_bias"] = [p + "mixer.a_log"], [p + "mixer.dt_bias"]
            layout[p + "g.norm"], layout[p + "g.out"] = [p + "mixer.norm.weight"], [p + "mixer.w_o.weight"]
        else:
            layout[p + "s.in"] = [p + f"mixer.w_{x}.weight" for x in "qkv"]
            layout[p + "s.qnorm"], layout[p + "s.knorm"] = [p + "mixer.norm_q.weight"], [p + "mixer.norm_k.weight"]
            layout[p + "s.out"] = [p + "mixer.w_o.weight"]
        if i in c.echo_layers:
            layout[p + "e.norm"] = [p + "norm_e.weight"]
            layout[p + "e.in"] = [p + f"recall.w_e{x}.weight" for x in "qkv"]
            layout[p + "e.qnorm"], layout[p + "e.knorm"] = [p + "recall.norm_q.weight"], [p + "recall.norm_k.weight"]
            for x in ("slot_bias", "dist_bias", "null_bias"):
                layout[p + "e." + x] = [p + "recall." + x]
            layout[p + "e.out"] = [p + "recall.w_eo.weight"]
    return layout


def read_f32(manifest, weights, c):
    """The 0.6 state dict from the f32 payload (a memory-mapped file) and its manifest; any Plan or Sense tensor in it is an error."""
    reference = Model(c).state_dict()
    layout = tensor_layout(c)
    if set(layout) != set(manifest["tensors"]):
        fail(f"manifest tensors differ from the 0.6 layout: missing {sorted(set(layout) - set(manifest['tensors']))}, extra {sorted(set(manifest['tensors']) - set(layout))}")
    payload = np.memmap(weights, dtype="u1", mode="r")
    state = {}
    for name, keys in layout.items():
        entry = manifest["tensors"][name]
        if entry["type"] != "f32" or entry["offset"] + entry["bytes"] > len(payload):
            fail(f"tensor {name} is not f32 inside the file")
        shape = tuple(entry["shape"])
        if entry["bytes"] != 4 * int(np.prod(shape)):
            fail(f"tensor {name}: {entry['bytes']} bytes do not fit shape {shape}")
        array = np.frombuffer(payload[entry["offset"] : entry["offset"] + entry["bytes"]], dtype="<f4").reshape(shape)
        if name.endswith("g.conv"):
            array = array.T  # exported as [CONV, 3 * inner]
        rows = [reference[key].shape[0] for key in keys]
        for key, piece in zip(keys, np.split(array, np.cumsum(rows)[:-1], 0)):
            if tuple(piece.shape) != tuple(reference[key].shape):
                fail(f"{key}: export holds shape {tuple(piece.shape)}, the 0.6 model needs {tuple(reference[key].shape)}")
            state[key] = torch.from_numpy(np.ascontiguousarray(piece, dtype=np.float32))
    if set(state) != set(reference):
        fail(f"0.6 keys not covered by the export: {sorted(set(reference) - set(state))}")
    return state


def fetch(source, directory, size, sha256):
    """Return a local path of the verified weights file; an https URL is streamed to `directory` first."""
    if source.startswith("https://"):
        path = Path(directory) / "model.f32.download"
        digest = hashlib.sha256()
        with urllib.request.urlopen(urllib.request.Request(source), timeout=TIMEOUT) as response, path.open("wb") as dest:
            while chunk := response.read(CHUNK):
                dest.write(chunk)
                digest.update(chunk)
    elif "://" in source:
        fail("--weights must be a local file or an https URL")
    else:
        path = Path(source)
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256")
    if path.stat().st_size != size or digest.hexdigest() != sha256:
        fail(f"{source}: expected {size} bytes with sha256 {sha256}, found {path.stat().st_size} bytes with sha256 {digest.hexdigest()}")
    return path


def probe_ids(c):
    g = torch.Generator().manual_seed(0)
    body = lambda n: torch.randint(16, c.vocab, (n,), generator=g).tolist()
    return torch.tensor([[1, USER, *body(6), ASSISTANT, *body(5), END, USER, *body(4), ASSISTANT, *body(6)]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, help="model-f32.json of the 0.6 release")
    p.add_argument("--weights", required=True, help="model.f32 file or its https URL")
    p.add_argument("--out", required=True, help="new checkpoint folder (must not hold files yet)")
    p.add_argument("--config", help='JSON object overriding the Plan and Sense Config fields, e.g. \'{"plan_layer": 1}\'')
    p.add_argument("--sha256", help="expected sha256 of the weights file; default: the manifest's own")
    p.add_argument("--seed", type=int, default=1842)
    args = p.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        fail(f"{out} already holds files; give a new folder")
    manifest = json.loads(Path(args.manifest).read_text())
    if manifest.get("format") not in ("franok-echo-v1", "franok-echo-v2") or manifest.get("weights") != "f32" or manifest.get("embed") != "f32":
        fail(f"{args.manifest} is not a franok-echo f32 export")
    old = Config.from_dict({**manifest["config"], "plan_layer": -1, "sense_width": 0})
    new = Config.from_dict({**manifest["config"], **json.loads(args.config or "{}")})
    if new.plan_layer < 0 and new.sense_width == 0:
        fail("the target config has neither a Plan nor a Sense circuit")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".convert-") as work:
        weights = fetch(args.weights, work, manifest["bytes"], args.sha256 or manifest["sha256"])
        state = read_f32(manifest, weights, old)
        torch.manual_seed(args.seed)
        model = Model(new)
        result = model.load_state_dict(state, strict=False)
        fresh = {k for k in model.state_dict() if k.startswith(("plan.", "sense."))}
        if result.unexpected_keys or set(result.missing_keys) != fresh:
            fail(f"state mismatch: missing {sorted(set(result.missing_keys) - fresh)}, unexpected {result.unexpected_keys}")
        base = Model(old).eval()
        base.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            ids = probe_ids(old)
            same = torch.equal(model(ids), base(ids))
        if not same:
            fail("the converted model does not reproduce the 0.6 logits exactly")
        save_checkpoint(out, model)

    total = sum(p.numel() for p in model.parameters())
    added = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("plan.", "sense.")))
    print(f"wrote {out}: {total:,} parameters, {added:,} new, 0.6 logits reproduced exactly")


if __name__ == "__main__":
    main()
