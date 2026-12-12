#!/usr/bin/env python3
"""Export the Franok-1 backbone as aligned WebGPU Q4 SoA shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.franok1.model import Franok1Cache, Franok1Config, Franok1ForCausalLM

SOURCE = ROOT / 'work/franok1/out/native_hf'
OUTPUT = ROOT / 'work/franok1/out/webgpu'
WEB = ROOT / 'web/franok1'
SCHEDULE = [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]
LAYERS = [('entry_layers.0', 'mamba'), ('entry_layers.1', 'mamba'),
          ('core_layers.0', 'mamba'), ('core_layers.1', 'mamba'),
          ('core_layers.2', 'mamba'), ('core_layers.3', 'attention'),
          ('exit_layers.0', 'mamba'), ('exit_layers.1', 'attention')]
# name, checkpoint suffix, format, exported shape
COMMON = [
 ('input_norm', 'input_layernorm.weight', 'f32', (960,)),
 ('post_norm', 'post_attention_layernorm.weight', 'f32', (960,)),
 ('router', 'ffn.router.layer.weight', 'f32', (4, 960)),
 ('moe_in', 'ffn.input_linear', 'q4', (4, 3584, 960)),
 ('moe_out', 'ffn.output_linear', 'q4', (4, 960, 1792)),
 ('shared_in', 'ffn.shared_mlp.input_linear.weight', 'q4', (1792, 960)),
 ('shared_out', 'ffn.shared_mlp.output_linear.weight', 'q4', (960, 896)),
]
MAMBA = [
 ('in_proj', 'mamba.in_proj.weight', 'q4', (3998, 960)),
 ('out_proj', 'mamba.out_proj.weight', 'q4', (960, 1920)),
 ('conv_w', 'mamba.conv1d.weight', 'f32', (2048, 4)),
 ('conv_b', 'mamba.conv1d.bias', 'f32', (2048,)),
 ('dt_bias', 'mamba.dt_bias', 'f32', (30,)),
 ('A_log', 'mamba.A_log', 'f32', (30,)),
 ('D', 'mamba.D', 'f32', (30,)),
 ('mamba_norm', 'mamba.norm.weight', 'f32', (1920,)),
]
ATTENTION = [(n, f'self_attn.{n}.weight', 'q4', shape) for n, shape in
             [('q_proj', (960, 960)), ('k_proj', (64, 960)),
              ('v_proj', (64, 960)), ('o_proj', (960, 960))]]
GLOBAL = [('embed_tokens', 'embed_tokens.weight', 'q4', (16384, 960)),
          ('norm', 'norm.weight', 'f32', (960,)),
          ('uncertainty_weight', 'uncertainty_head.weight', 'f32', (960,)),
          ('uncertainty_bias', 'uncertainty_head.bias', 'f32', (1,))]


def quantize_q4_soa(tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return little-endian packed 8-nibble words and per-group float32 scales."""
    if tensor.ndim < 2 or tensor.shape[-1] % 32:
        raise ValueError('Q4 requires at least two dimensions and K divisible by 32')
    w = tensor.detach().to(dtype=torch.float32, device='cpu').contiguous().reshape(-1, 32)
    scale = w.abs().amax(dim=-1).clamp(min=1e-8) / 7.0
    q = torch.round(w / scale[:, None]).clamp(-8, 7).to(torch.int32).numpy().astype(np.uint32) + 8
    q = q.reshape(-1, 8)
    words = np.zeros(len(q), dtype='<u4')
    for i in range(8):
        words |= q[:, i] << (4 * i)
    return words, scale.numpy().astype('<f4', copy=False)


def read_dequant(path: Path, meta: dict) -> torch.Tensor:
    with path.open('rb') as f:
        f.seek(meta['qsOffset'])
        words = np.frombuffer(f.read(meta['qsBytes']), dtype='<u4')
        f.seek(meta['scalesOffset'])
        scales = np.frombuffer(f.read(meta['scalesBytes']), dtype='<f4')
    q = np.empty((words.size, 8), dtype=np.float32)
    for i in range(8):
        q[:, i] = ((words >> (4 * i)) & 15).astype(np.float32) - 8
    q = q.reshape(-1, 32) * scales[:, None]
    return torch.from_numpy(q.reshape(meta['shape']))


def run_tokens(model, ids):
    cache = Franok1Cache()
    outputs = []
    with torch.inference_mode():
        for token in ids:
            outputs.append(model(torch.tensor([[token]], dtype=torch.long), cache=cache, compute_mtp=False))
    return cache, outputs[-1]


def export_webgpu(source: Path, output: Path, web: Path):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output.mkdir(parents=True, exist_ok=True)
    web.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / 'config.json').read_text())
    cfg = Franok1Config(**{f.name: config[f.name] for f in fields(Franok1Config) if f.name in config})
    if not cfg.tie_word_embeddings or cfg.n_loop != 3:
        raise ValueError('Exporter requires tied embeddings and three core loops')
    if list(cfg.entry_layer_types + cfg.core_layer_types + cfg.exit_layer_types) != [x[1] for x in LAYERS]:
        raise ValueError('Unexpected layer topology')
    state = load_file(str(source / 'model.safetensors'), device='cpu')
    tokenizer = Tokenizer.from_file(str(source / 'tokenizer.json'))
    prompt_ids = tokenizer.encode('<|bos|><|user|>Hello!<|end|><|assistant|>', add_special_tokens=False).ids
    model = Franok1ForCausalLM(cfg)
    model.load_state_dict(state, strict=True, assign=True)
    model = model.float().eval()
    del state
    print('Running original checkpoint reference', flush=True)
    _, original = run_tokens(model, prompt_ids)
    original_logits = original.logits[0, -1].detach().clone()
    del original
    model_state = model.state_dict()
    shards = {}
    mappings = []
    groups = [('global', '', GLOBAL, None)] + [
        (f'layer-{i}', prefix + '.', COMMON + (MAMBA if kind == 'mamba' else ATTENTION), kind)
        for i, (prefix, kind) in enumerate(LAYERS)]
    for shard_name, prefix, specs, kind in groups:
        path = output / f'{shard_name}.bin'
        tensors = {}
        with path.open('wb') as f:
            def section(data):
                f.write(b'\0' * (-f.tell() % 256))
                offset = f.tell()
                f.write(data)
                return offset, len(data)
            for name, suffix, fmt, shape in specs:
                key = prefix + suffix
                t = model_state[key]
                if t.numel() != int(np.prod(shape)) or (tuple(t.shape) != shape and name not in ('conv_w', 'uncertainty_weight')):
                    raise ValueError(f'Unexpected shape for {key}: {tuple(t.shape)} expected {shape}')
                t = t.reshape(shape)
                entry = {'type': fmt, 'shape': list(shape)}
                if fmt == 'q4':
                    words, scales = quantize_q4_soa(t)
                    entry['qsOffset'], entry['qsBytes'] = section(words.tobytes())
                    entry['scalesOffset'], entry['scalesBytes'] = section(scales.tobytes())
                    mappings.append((key, path, entry))
                else:
                    entry['offset'], entry['bytes'] = section(t.detach().cpu().numpy().astype('<f4', copy=False).tobytes())
                tensors[name] = entry
        data = path.read_bytes()
        if len(data) > 20 * 1024 * 1024:
            raise ValueError(f'{path} exceeds 20 MiB')
        shard = {'file': path.name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'tensors': tensors}
        if kind:
            shard['type'] = kind
        shards[shard_name] = shard
        print(f'{path.name}: {len(data)} bytes', flush=True)
    manifest = {'format': 'franok1-webgpu-q4-soa-v1', 'config': {**config, 'virtual_layers': SCHEDULE},
                'totalBytes': sum(x['bytes'] for x in shards.values()), 'shards': shards}
    for shard in shards.values():
        for entry in shard['tensors'].values():
            for k in ('offset', 'qsOffset', 'scalesOffset'):
                if k in entry and entry[k] % 256:
                    raise AssertionError(f'Unaligned {k}')
    encoded = json.dumps(manifest, indent=2) + '\n'
    (output / 'manifest.json').write_text(encoded)
    (web / 'model-q4.json').write_text(encoded)
    shutil.copyfile(source / 'tokenizer.json', web / 'tokenizer.json')
    print('Loading dequantized bytes from shards', flush=True)
    with torch.no_grad():
        for key, path, entry in mappings:
            model_state[key].copy_(read_dequant(path, entry).reshape(model_state[key].shape))
    cache, out = run_tokens(model, prompt_ids)
    cosine = torch.nn.functional.cosine_similarity(original_logits, out.logits[0, -1], dim=0).item()
    steps = []
    with torch.inference_mode():
        token = prompt_ids[-1]
        for i in range(3):
            logits = out.logits[0, -1].float()
            values, indices = torch.topk(logits, 10)
            next_token = int(indices[0])
            steps.append({'token_in': token, 'top10_ids': indices.tolist(), 'top10_logits': values.tolist(),
                          'logits_sample': logits[:64].tolist(),
                          'uncertainty_prob': torch.sigmoid(out.uncertainty_logits[0, -1].float()).item(),
                          'next_token_id': next_token})
            if i < 2:
                token = next_token
                out = model(torch.tensor([[token]], dtype=torch.long), cache=cache, compute_mtp=False)
    (output / 'ref_check.json').write_text(json.dumps({'prompt_ids': prompt_ids, 'steps': steps}, indent=2) + '\n')
    print(f'Total: {manifest["totalBytes"]} bytes; cosine: {cosine:.9f}', flush=True)
    print('Reference:', [(s['token_in'], s['next_token_id'], s['uncertainty_prob']) for s in steps], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--web', type=Path, default=WEB)
    options = parser.parse_args()
    protected = {OUTPUT.resolve(), WEB.resolve()}
    targets = {options.output.resolve(), options.web.resolve()}
    if options.native.resolve() != SOURCE.resolve() and protected & targets:
        parser.error('Supply separate --output and --web directories for a candidate checkpoint')
    export_webgpu(options.native, options.output, options.web)


if __name__ == '__main__':
    main()
