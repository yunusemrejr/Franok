"""Train rank-stabilized residuals once per physical Franok block.

The same factors are reused on every core pass. Deployment folds each delta
into the original tensor so native, GGUF and WebGPU keep the same graph.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import QATLinear


class RankAdapter(nn.Module):
    def __init__(self, base: QATLinear, rank: int, alpha: float, dropout: float):
        super().__init__()
        if not 0 < rank <= min(base.in_features, base.out_features) or not 0 < alpha < math.inf:
            raise ValueError("Invalid adapter rank or scale")
        if base.qat_enabled:
            raise ValueError("Install adapters on floating-point weights before quantization")
        self.base = base.requires_grad_(False)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / math.sqrt(rank)
        self.a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(self.dropout(x), self.a), self.b)
        return self.base(x) + self.scale * delta

    @torch.no_grad()
    def merged_weight(self):
        return self.base.weight.float() + self.scale * (self.b.float() @ self.a.float())


def attach(model, rank=32, alpha=8., dropout=.05):
    """Tune attention, state projections and shared experts, plus the decision head."""
    if any(isinstance(m, RankAdapter) for m in model.modules()):
        raise ValueError("Adapters already attached")
    candidates = {}
    for name, layer in model.named_modules():
        if isinstance(layer, QATLinear) and any(
                part in name for part in ('.mamba.', '.self_attn.', '.ffn.shared_mlp.')):
            candidates[name] = RankAdapter(layer, rank, alpha, dropout)
    if not candidates:
        raise ValueError("No compatible Franok projections")
    model.requires_grad_(False)
    for name, layer in candidates.items():
        model.set_submodule(name, layer)
    model.uncertainty_head.requires_grad_(True)
    return candidates


@torch.no_grad()
def merged_state(model, dtype=torch.bfloat16):
    """Build an independent CPU checkpoint without mutating the trainable model."""
    result = {}
    for name, tensor in model.state_dict().items():
        if name.endswith(('.a', '.b')):
            continue
        if name.endswith('.base.weight'):
            prefix = name.removesuffix('.base.weight')
            tensor = model.get_submodule(prefix).merged_weight()
            name = prefix + '.weight'
        else:
            name = name.replace('.base.bias', '.bias')
        result[name] = tensor.detach().to(device='cpu', dtype=dtype, copy=True).contiguous()
    return result
