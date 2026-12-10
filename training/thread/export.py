"""Export a Thread checkpoint to the browser format `franok-thread-v1`, plus reference outputs for the parity test.

  thread.bin   tensors back to back, each 4-byte aligned. Matrices (the embedding and every Linear weight, PyTorch
               [out, in] layout) are int8 with one f32 scale per row stored right after the int8 block; every other
               tensor is f32. Little-endian.
  thread.json  {"format", "config", "tensors": {name: {"offset", "shape", "type": "i8"|"f32", "scales"?}}, "bytes", "sha256"}
  reference.json  inputs and the PyTorch outputs of the dequantized model, for tests/thread.mjs.

usage: python -m training.thread.export --ckpt thread.pt --out DIR [--tokenizer web/v2/tokenizer.json]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from training.thread import model as M

QUANTIZED = ('embed.weight', 'proj.weight', '.qkv.weight', '.out.weight', '.up.weight', '.down.weight', 'act1.weight',
             'act2.weight', 'bow.weight', 'carry.weight')


def quantize(w):
    scale = np.maximum(np.abs(w).max(axis=1), 1e-8) / 127.0
    q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def export(state, out):
    out.mkdir(parents=True, exist_ok=True)
    blob, tensors, dequant = bytearray(), {}, {}
    for name, t in state.items():
        if name.startswith('distill.'):
            continue
        w = t.detach().float().cpu().numpy()
        entry = {'offset': len(blob), 'shape': list(w.shape)}
        if w.ndim == 2 and name.endswith(QUANTIZED):
            q, s = quantize(w)
            blob += q.tobytes()
            blob += b'\0' * (-len(blob) % 4)
            entry.update(type='i8', scales=len(blob))
            blob += s.tobytes()
            dequant[name] = torch.from_numpy(q.astype(np.float32) * s[:, None])
        else:
            entry['type'] = 'f32'
            blob += w.astype('<f4').tobytes()
            dequant[name] = torch.from_numpy(w.astype(np.float32))
        tensors[name] = entry
    (out / 'thread.bin').write_bytes(bytes(blob))
    config = {k: getattr(M, k) for k in ('VOCAB', 'EMBED', 'WIDTH', 'LAYERS', 'HEADS', 'FFN', 'MAX_LEN', 'HISTORY_TURNS',
                                         'USER_TOKENS', 'ASSISTANT_TOKENS', 'MESSAGE_TOKENS')}
    config['ACTS'] = M.ACTS
    manifest = {'format': 'franok-thread-v1', 'config': config, 'tensors': tensors, 'bytes': len(blob),
                'sha256': hashlib.sha256(blob).hexdigest()}
    (out / 'thread.json').write_text(json.dumps(manifest, indent=1) + '\n')
    return dequant


def reference(dequant, tokenizer, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    cases = [
        {'history': [], 'message': 'What is photosynthesis?'},
        {'history': [('user', 'What is photosynthesis?'), ('assistant', 'Photosynthesis is the process by which plants use light energy to turn carbon dioxide and water into sugar.')],
         'message': 'What do plants need for it?'},
        {'history': [('user', 'Write a short poem about the sea.'), ('assistant', 'The sea is wide, the sea is deep,\nit sings the shore to sleep.'),
                     ('user', 'Nice!'), ('assistant', 'Thank you!')], 'message': 'Make it funnier.'},
        {'history': [('user', "Python'da liste nedir?"), ('assistant', 'Liste, sıralı ve değiştirilebilir bir veri yapısıdır.')],
         'message': 'Peki demet ile farkı ne?'},
    ]
    m = M.Thread()
    m.load_state_dict({**{k: v for k, v in m.state_dict().items() if k.startswith('distill.')}, **dequant})
    m.eval()
    rows = []
    with torch.no_grad():
        for c in cases:
            history = [(r, enc(t)) for r, t in c['history']]
            ids, seg, hist = M.layout(history, enc(c['message']))
            t = lambda v: torch.tensor([v])
            act, carry, bow, _ = m(t(ids), t(seg), torch.ones(1, len(ids), dtype=torch.bool))
            top = torch.topk(bow[0], 20)
            rows.append({'history': [{'role': r, 'ids': i} for r, i in history], 'message': enc(c['message']), 'ids': ids, 'seg': seg,
                         'act': act[0].tolist(), 'carry': carry[0].tolist(), 'bow_top': top.indices.tolist(),
                         'bow_top_values': top.values.tolist(), 'bow_mean': bow[0].mean().item()})
    (out / 'reference.json').write_text(json.dumps(rows) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', help='state dict from training.thread.train; omitted = a seeded random model (format tests)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tokenizer', default='web/v2/tokenizer.json')
    a = ap.parse_args()
    if a.ckpt:
        state = torch.load(a.ckpt, map_location='cpu')
    else:
        torch.manual_seed(3)
        m = M.Thread()
        with torch.no_grad():  # a random model with non-trivial norms and biases, so the test exercises every tensor
            for n, p in m.named_parameters():
                if p.ndim == 1:
                    p.add_(torch.randn_like(p) * 0.1)
        state = m.state_dict()
    out = Path(a.out)
    dequant = export(state, out)
    reference(dequant, a.tokenizer, out)
    print('exported', out, (out / 'thread.bin').stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
