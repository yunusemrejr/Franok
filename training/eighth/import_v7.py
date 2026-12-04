"""Download Franok 0.7.0 f32 release from Hugging Face and convert to a safetensors checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

from franok.echo import Config, Model
from training.seventh.convert import tensor_layout


def convert_v7_release(out_dir, repo_id="yunusemrejr/Franok", prefix="releases/v0.7.0"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model.safetensors").is_file() and (out / "config.json").is_file() and (out / "tokenizer.json").is_file():
        cfg = json.loads((out / "config.json").read_text())
        if cfg.get("vocab") == 16384:
            print("base_v7 already ready", flush=True)
            return
    m_path = hf_hub_download(repo_id, f"{prefix}/model-f32.json", local_dir=str(out / "raw"))
    w_path = hf_hub_download(repo_id, f"{prefix}/model.f32", local_dir=str(out / "raw"))
    t_path = hf_hub_download(repo_id, f"{prefix}/tokenizer.json", local_dir=str(out / "raw"))
    manifest = json.loads(Path(m_path).read_text())
    c = Config.from_dict(manifest["config"])
    ref = Model(c).state_dict()
    layout = tensor_layout(c)
    for name in manifest["tensors"]:
        if name not in layout:
            layout[name] = [name]
    payload = np.memmap(w_path, dtype="u1", mode="r")
    state = {}
    for name, keys in layout.items():
        entry = manifest["tensors"][name]
        shape = tuple(entry["shape"])
        arr = np.frombuffer(payload[entry["offset"] : entry["offset"] + entry["bytes"]], dtype="<f4").reshape(shape)
        if name.endswith("g.conv"):
            arr = arr.T
        if len(keys) == 1:
            state[keys[0]] = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        else:
            rows = [ref[k].shape[0] for k in keys]
            for k, piece in zip(keys, np.split(arr, np.cumsum(rows)[:-1], 0)):
                state[k] = torch.from_numpy(np.ascontiguousarray(piece, dtype=np.float32))
    # Sense shares embed.weight in Franok 0.7; safetensors requires independent storage or omission of alias.
    if "sense.embed.weight" in ref and "sense.embed.weight" not in state:
        state["sense.embed.weight"] = state["embed.weight"].clone()
    save_file({k: v.contiguous().clone() for k, v in state.items()}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(c.to_dict(), indent=2) + "\n")
    (out / "tokenizer.json").write_bytes(Path(t_path).read_bytes())
    print(f"Converted Franok 0.7.0 ({len(state)} tensors, vocab={c.vocab}) -> {out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    convert_v7_release(args.out)
