"""Muon for the hidden weight matrices, AdamW for everything else."""

import torch
from torch import nn

MIN_HIDDEN = 16


def orthogonalize(grad, steps=5):
    """Newton-Schulz iteration towards the nearest matrix with unit singular values."""
    a, b, c = 3.4445, -4.7750, 2.0315
    tall = grad.shape[0] > grad.shape[1]
    x = grad.bfloat16().T if tall else grad.bfloat16()
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return (x.T if tall else x).to(grad.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.1):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p)
                state["momentum"].mul_(group["momentum"]).add_(p.grad)
                update = orthogonalize(p.grad.add(state["momentum"], alpha=group["momentum"]))
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"] * max(1, p.shape[0] / p.shape[1]) ** 0.5)


def build(model, name, lr_muon, lr_adam, weight_decay):
    """Optimizers for `model`: 'muon' puts hidden matrices on Muon, 'adamw' puts everything on AdamW.

    Weight decay applies to linear weights only; norms, biases, convolutions, A_log, dt_bias,
    the embedding and the echo bias tables are never decayed. Every group carries its base_lr.
    """
    linear = [m.weight for m in model.modules() if isinstance(m, nn.Linear)]
    hidden = [p for p in linear if name == "muon" and min(p.shape) >= MIN_HIDDEN]
    taken = {id(p) for p in hidden}
    decayed = [p for p in linear if id(p) not in taken]
    linear_ids = {id(p) for p in linear}
    plain = [p for p in model.parameters() if id(p) not in linear_ids]
    optimizers = []
    if hidden:
        optimizers.append(Muon(hidden, lr_muon, weight_decay=weight_decay))
    groups = [
        {"params": decayed, "weight_decay": weight_decay},
        {"params": plain, "weight_decay": 0.0},
    ]
    optimizers.append(
        torch.optim.AdamW(
            [g for g in groups if g["params"]], lr=lr_adam, betas=(0.9, 0.95),
            fused=next(model.parameters()).is_cuda,
        )
    )
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["base_lr"] = group["lr"]
    return optimizers


def scale_lr(optimizers, factor):
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
