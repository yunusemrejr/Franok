"""Franok-1-255M-L3-A215M-MTP-Instruct PyTorch model implementation.

Architecture:
- Looped Hybrid Backbone (8 unique layers -> 16 virtual layers):
  - entry_layers: 2 unique layers [mamba, mamba] -> virtual 0..1
  - core_layers: 4 unique layers [mamba, mamba, mamba, attention] iterated L=3 -> virtual 2..13
  - exit_layers: 2 unique layers [mamba, attention] -> virtual 14..15
  - Total: 16 virtual layers (12 Mamba-2 + 4 MQA), each with its own (layer_id, loop_step) cache slot.
- Exact mathematical parity with HF GraniteMoeHybridForCausalLM and llama.cpp
  ``src/models/granite-hybrid.cpp`` + ``src/models/mamba-base.cpp``.
- 3 chained MTP lookahead heads + 4-token parallel speculative ``draft_verify_step()``.
- Final-layer scalar uncertainty head with BCE supervision and abstain logit bias shift.
- Straight-Through Estimator (STE) group-32 symmetric INT4 QAT via ``set_qat(enabled)``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined as _mamba_chunk_scan_combined
except Exception:
    _mamba_chunk_scan_combined = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Franok1Config:
    vocab_size: int = 16384
    d_model: int = 960
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-5

    # Mamba-2 SSM parameters
    mamba_expand: int = 2
    mamba_n_heads: int = 30
    mamba_d_head: int = 64
    mamba_d_state: int = 64
    mamba_d_conv: int = 4
    mamba_n_groups: int = 1
    mamba_chunk_size: int = 64

    # MQA Attention parameters
    n_head: int = 15
    n_kv_head: int = 1
    head_dim: int = 64
    rope_theta: float = 500000.0
    max_position_embeddings: int = 16384

    # Internal MoE + Shared SwiGLU FFN parameters
    num_local_experts: int = 4
    num_experts_per_tok: int = 1
    d_exp: int = 1792
    d_shared: int = 896

    # Looped hybrid topology
    n_loop: int = 3
    entry_layer_types: tuple[str, ...] = ("mamba", "mamba")
    core_layer_types: tuple[str, ...] = ("mamba", "mamba", "mamba", "attention")
    exit_layer_types: tuple[str, ...] = ("mamba", "attention")

    # Multi-Token Prediction (MTP) heads
    n_mtp_heads: int = 3
    d_mtp: int = 1280

    # Special token IDs
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    think_start_id: int = 8
    think_end_id: int = 9
    abstain_token_id: int = 10

    # Loss & QAT settings
    moe_aux_loss_coef: float = 0.01
    mtp_loss_weight: float = 0.3
    uncertainty_loss_weight: float = 0.1
    qat_group_size: int = 32
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if isinstance(self.entry_layer_types, list):
            self.entry_layer_types = tuple(self.entry_layer_types)
        if isinstance(self.core_layer_types, list):
            self.core_layer_types = tuple(self.core_layer_types)
        if isinstance(self.exit_layer_types, list):
            self.exit_layer_types = tuple(self.exit_layer_types)

        if self.d_inner != self.mamba_n_heads * self.mamba_d_head:
            raise ValueError(
                f"d_inner ({self.d_inner}) must equal mamba_n_heads * mamba_d_head "
                f"({self.mamba_n_heads * self.mamba_d_head})"
            )
        if self.mamba_n_heads % self.mamba_n_groups != 0:
            raise ValueError("mamba_n_heads must be divisible by mamba_n_groups")
        if self.d_model != self.n_head * self.head_dim:
            raise ValueError(
                f"d_model ({self.d_model}) must equal n_head * head_dim ({self.n_head * self.head_dim})"
            )
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.num_experts_per_tok < 1 or self.num_experts_per_tok > self.num_local_experts:
            raise ValueError("num_experts_per_tok must be in [1, num_local_experts]")

    @property
    def d_inner(self) -> int:
        return self.mamba_expand * self.d_model

    @property
    def num_unique_layers(self) -> int:
        return len(self.entry_layer_types) + len(self.core_layer_types) + len(self.exit_layer_types)

    @property
    def unrolled_layer_types(self) -> list[str]:
        return (
            list(self.entry_layer_types)
            + list(self.core_layer_types) * self.n_loop
            + list(self.exit_layer_types)
        )

    @property
    def num_virtual_layers(self) -> int:
        return len(self.unrolled_layer_types)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["entry_layer_types"] = list(self.entry_layer_types)
        d["core_layer_types"] = list(self.core_layer_types)
        d["exit_layer_types"] = list(self.exit_layer_types)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Franok1Config":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# 4-bit Group-32 Symmetric STE QAT
# ---------------------------------------------------------------------------


def fake_quant_int4_group32(weight: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Symmetric group-32 INT4 fake quantization with Straight-Through Estimator."""
    orig_dtype = weight.dtype
    w_fp32 = weight.float()
    in_dim = w_fp32.shape[-1]

    if in_dim % group_size == 0:
        w_g = w_fp32.reshape(*w_fp32.shape[:-1], in_dim // group_size, group_size)
        scale = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        w_q = (torch.round(w_g / scale).clamp(-7.0, 7.0) * scale).reshape_as(w_fp32)
    else:
        scale = w_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        w_q = torch.round(w_fp32 / scale).clamp(-7.0, 7.0) * scale

    w_q = w_q.to(orig_dtype)
    return weight + (w_q - weight).detach()


class QATLinear(nn.Linear):
    """Linear layer with optional group-32 symmetric INT4 STE fake quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        qat_group_size: int = 32,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.qat_enabled: bool = False
        self.qat_group_size: int = qat_group_size

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w = (
            fake_quant_int4_group32(self.weight, self.qat_group_size)
            if self.qat_enabled
            else self.weight
        )
        return F.linear(input, w, self.bias)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms * self.weight.float()).to(orig_dtype)


class RMSNormGated(nn.Module):
    """Gated grouped RMSNorm matching llama.cpp mamba-base.cpp (gate first, then grouped RMSNorm)."""

    def __init__(self, hidden_size: int, n_groups: int = 1, eps: float = 1e-5) -> None:
        super().__init__()
        if hidden_size % n_groups != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by n_groups ({n_groups})")
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.n_groups = n_groups
        self.group_size = hidden_size // n_groups
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_dtype = x.dtype
        y = x.float()
        if gate is not None:
            y = y * F.silu(gate.float())
        if self.n_groups > 1:
            y_g = y.reshape(*y.shape[:-1], self.n_groups, self.group_size)
            inv_rms = torch.rsqrt(y_g.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            y = (y_g * inv_rms).reshape_as(y)
        else:
            inv_rms = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            y = y * inv_rms
        return (y * self.weight.float()).to(orig_dtype)


# ---------------------------------------------------------------------------
# Hybrid Recurrent + KV Cache (keyed by (layer_id, loop_step))
# ---------------------------------------------------------------------------


@dataclass
class Franok1Cache:
    """Per-slot recurrent SSM/conv states and attention KV caches for all 16 virtual layers.

    Slots are indexed by ``(layer_id, loop_step)`` so the 4 core layers iterated
    L=3 times maintain completely separate recurrent states and KV caches per loop.
    """

    mamba_states: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    kv_caches: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    seq_len: int = 0

    def get_mamba(self, slot: tuple[int, int]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        return self.mamba_states.get(slot)

    def set_mamba(self, slot: tuple[int, int], conv_state: torch.Tensor, ssm_state: torch.Tensor) -> None:
        self.mamba_states[slot] = (conv_state, ssm_state)

    def get_kv(self, slot: tuple[int, int]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        return self.kv_caches.get(slot)

    def set_kv(self, slot: tuple[int, int], k: torch.Tensor, v: torch.Tensor) -> None:
        self.kv_caches[slot] = (k, v)

    def snapshot(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "mamba_states": {k: (v[0].clone(), v[1].clone()) for k, v in self.mamba_states.items()},
            "kv_caches": {k: (v[0].clone(), v[1].clone()) for k, v in self.kv_caches.items()},
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.seq_len = snap["seq_len"]
        self.mamba_states = {k: (v[0].clone(), v[1].clone()) for k, v in snap["mamba_states"].items()}
        self.kv_caches = {k: (v[0].clone(), v[1].clone()) for k, v in snap["kv_caches"].items()}


# ---------------------------------------------------------------------------
# Mamba-2 Mixer (exact parity with llama.cpp mamba-base.cpp + GraniteMoeHybrid)
# ---------------------------------------------------------------------------


def _chunked_ssd_scan_pytorch(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch BF16-safe chunked parallel SSD scan with FP32 state accumulation.

    Matches the exact recurrence implemented in llama.cpp ``ggml_compute_forward_ssm_scan_f32``:
        s_t = exp(dt_t * A) * s_{t-1} + (dt_t * x_t) (x) B_t
        y_t = <s_t, C_t>

    Args:
        x:  [batch, seq_len, n_heads, head_dim]
        dt: [batch, seq_len, n_heads]  (already softplus-activated, > 0)
        A:  [n_heads]                  (negative: -exp(A_log))
        B:  [batch, seq_len, n_groups, d_state]
        C:  [batch, seq_len, n_groups, d_state]
        chunk_size: SSD block size (default 64)
        initial_state: optional [batch, n_heads, head_dim, d_state]

    Returns:
        y:           [batch, seq_len, n_heads, head_dim] (FP32)
        final_state: [batch, n_heads, head_dim, d_state] (FP32)
    """
    bsz, seq_len, n_heads, head_dim = x.shape
    n_groups = B.shape[2]
    d_state = B.shape[3]
    heads_per_group = n_heads // n_groups

    x_f = x.float()
    dt_f = dt.float()
    A_f = A.float()
    B_f = B.float()
    C_f = C.float()

    if n_groups == 1:
        # Franok shares a single B/C pair across all heads. Keep that axis
        # singleton so the intra-chunk C @ B.T is computed only once.
        B_h, C_h = B_f, C_f
    elif heads_per_group > 1:
        B_h = B_f.repeat_interleave(heads_per_group, dim=2)
        C_h = C_f.repeat_interleave(heads_per_group, dim=2)
    else:
        B_h = B_f
        C_h = C_f

    if initial_state is None:
        prev_state = x_f.new_zeros((bsz, n_heads, head_dim, d_state))
    else:
        prev_state = initial_state.float()

    # Fast exact single-token autoregressive step
    if seq_len == 1:
        dt_0 = dt_f[:, 0, :]  # [B, H]
        dA = torch.exp(dt_0 * A_f.unsqueeze(0))  # [B, H]
        x_dt = x_f[:, 0] * dt_0.unsqueeze(-1)  # [B, H, P]
        B_0 = B_h[:, 0]  # [B, H, N]
        C_0 = C_h[:, 0]  # [B, H, N]
        new_state = prev_state * dA[:, :, None, None] + x_dt.unsqueeze(-1) * B_0.unsqueeze(-2)
        y_0 = torch.einsum("bhpn,bhn->bhp", new_state, C_0).unsqueeze(1)
        return y_0, new_state

    # Use effective chunk size <= seq_len to avoid unnecessary padding on short sequences
    Q = min(chunk_size, seq_len)
    pad_len = (Q - (seq_len % Q)) % Q
    if pad_len > 0:
        # Zero padding on x, dt, B, C yields dA = exp(0) = 1 and dx = 0, so final_state at T is exact!
        x_f = F.pad(x_f, (0, 0, 0, 0, 0, pad_len))
        dt_f = F.pad(dt_f, (0, 0, 0, pad_len))
        B_h = F.pad(B_h, (0, 0, 0, 0, 0, pad_len))
        C_h = F.pad(C_h, (0, 0, 0, 0, 0, pad_len))

    padded_len = x_f.shape[1]
    n_chunks = padded_len // Q

    x_c = x_f.reshape(bsz, n_chunks, Q, n_heads, head_dim)
    dt_c = dt_f.reshape(bsz, n_chunks, Q, n_heads)
    B_c = B_h.reshape(bsz, n_chunks, Q, B_h.shape[2], d_state)
    C_c = C_h.reshape(bsz, n_chunks, Q, C_h.shape[2], d_state)

    x_scaled = x_c * dt_c.unsqueeze(-1)  # [B, C, Q, H, P]
    dA = dt_c * A_f.view(1, 1, 1, n_heads)  # [B, C, Q, H] (<= 0)
    dA_cumsum = torch.cumsum(dA, dim=2)  # [B, C, Q, H]

    # 1. Intra-chunk (diagonal) output
    tril_mask = torch.ones((Q, Q), dtype=torch.bool, device=x.device).tril()
    dA_ch = dA_cumsum.permute(0, 1, 3, 2)  # [B, C, H, Q]
    diff = dA_ch.unsqueeze(-1) - dA_ch.unsqueeze(-2)  # [B, C, H, Q, Q]
    # Mask before exp so upper triangle never overflows to inf -> NaN in backward
    L_mat = torch.exp(diff.masked_fill(~tril_mask, -torch.inf))

    # CB: [B, C, 1 or H, Q, Q]
    CB = torch.einsum("bclhn,bcshn->bchls", C_c, B_c)
    M_mat = L_mat * CB  # [B, C, H, Q, Q]
    Y_diag = torch.einsum("bchls,bcshp->bclhp", M_mat, x_scaled)

    # 2. Within-chunk final state contributions
    decay_states = torch.exp(dA_cumsum[:, :, -1:, :] - dA_cumsum)  # [B, C, Q, H]
    chunk_states = torch.einsum("bclhn,bclhp->bchpn", decay_states.unsqueeze(-1) * B_c, x_scaled)

    # 3. Inter-chunk state propagation (exact FP32 recurrence, zero exp-sum underflow)
    chunk_decay = torch.exp(dA_cumsum[:, :, -1, :])  # [B, C, H]
    prev_states_list: list[torch.Tensor] = []
    cur_state = prev_state
    # Unbind once. Independently indexing each chunk would allocate a full
    # sequence gradient for every iteration during long-conversation training.
    for decay, contribution in zip(chunk_decay.unbind(1), chunk_states.unbind(1)):
        prev_states_list.append(cur_state)
        cur_state = cur_state * decay[:, :, None, None] + contribution
    final_state = cur_state
    prev_states = torch.stack(prev_states_list, dim=1)  # [B, C, H, P, N]

    # 4. Off-diagonal (inter-chunk) output
    state_decay_out = torch.exp(dA_cumsum)  # [B, C, Q, H]
    Y_off = torch.einsum("bclhn,bchpn->bclhp", state_decay_out.unsqueeze(-1) * C_c, prev_states)

    y = (Y_diag + Y_off).reshape(bsz, padded_len, n_heads, head_dim)
    if pad_len > 0:
        y = y[:, :seq_len]
    return y, final_state


class Mamba2Mixer(nn.Module):
    """Mamba-2 SSM layer matching HF GraniteMoeHybridMambaLayer and llama.cpp mamba-base.cpp."""

    def __init__(self, config: Franok1Config) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_inner = config.d_inner
        self.n_heads = config.mamba_n_heads
        self.head_dim = config.mamba_d_head
        self.d_state = config.mamba_d_state
        self.d_conv = config.mamba_d_conv
        self.n_groups = config.mamba_n_groups
        self.chunk_size = config.mamba_chunk_size

        self.conv_dim = self.d_inner + 2 * self.n_groups * self.d_state
        self.in_proj_dim = 2 * self.d_inner + 2 * self.n_groups * self.d_state + self.n_heads

        self.in_proj = QATLinear(
            self.d_model,
            self.in_proj_dim,
            bias=False,
            qat_group_size=config.qat_group_size,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=True,
            kernel_size=self.d_conv,
            groups=self.conv_dim,
            padding=self.d_conv - 1,
        )

        # Standard Mamba-2 initializations: dt in [0.001, 0.1], A in [1, 16]
        dt = torch.exp(
            torch.linspace(math.log(0.001), math.log(0.1), self.n_heads)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)

        A = torch.linspace(1.0, 16.0, self.n_heads)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.n_heads))

        self.norm = RMSNormGated(
            self.d_inner,
            n_groups=self.n_groups,
            eps=config.rms_norm_eps,
        )
        self.out_proj = QATLinear(
            self.d_inner,
            self.d_model,
            bias=False,
            qat_group_size=config.qat_group_size,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Optional[Franok1Cache] = None,
        cache_slot: Optional[tuple[int, int]] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        orig_dtype = hidden_states.dtype

        # 1. Input projection: [z (d_inner), x (d_inner), B (ng*ds), C (ng*ds), dt (n_heads)]
        zxBCdt = self.in_proj(hidden_states)
        z, xBC, dt_raw = torch.split(
            zxBCdt,
            [self.d_inner, self.conv_dim, self.n_heads],
            dim=-1,
        )

        # 2. Causal depthwise conv1d + SiLU (with optional recurrent conv_state)
        prev_conv: Optional[torch.Tensor] = None
        prev_ssm: Optional[torch.Tensor] = None
        if cache is not None and cache_slot is not None:
            cached = cache.get_mamba(cache_slot)
            if cached is not None:
                prev_conv, prev_ssm = cached

        xBC_t = xBC.transpose(1, 2)  # [B, conv_dim, T]
        if cache is not None and cache_slot is not None:
            if prev_conv is None:
                prev_conv = xBC_t.new_zeros((bsz, self.conv_dim, self.d_conv - 1))
            conv_in = torch.cat([prev_conv, xBC_t], dim=-1)  # [B, conv_dim, d_conv - 1 + T]
            new_conv = conv_in[..., -(self.d_conv - 1):].detach()
            xBC_conv = F.conv1d(
                conv_in,
                self.conv1d.weight,
                self.conv1d.bias,
                groups=self.conv_dim,
            )  # [B, conv_dim, T]
        else:
            new_conv = None
            xBC_conv = self.conv1d(xBC_t)[..., :seq_len]

        xBC_act = F.silu(xBC_conv.transpose(1, 2))  # [B, T, conv_dim]

        # Split activated x, B, C
        x_flat, B_flat, C_flat = torch.split(
            xBC_act,
            [self.d_inner, self.n_groups * self.d_state, self.n_groups * self.d_state],
            dim=-1,
        )
        x = x_flat.reshape(bsz, seq_len, self.n_heads, self.head_dim)
        B = B_flat.reshape(bsz, seq_len, self.n_groups, self.d_state)
        C = C_flat.reshape(bsz, seq_len, self.n_groups, self.d_state)

        # 3. Discretization parameters: dt = softplus(dt + dt_bias), A = -exp(A_log)
        dt = F.softplus(dt_raw.float() + self.dt_bias.float())
        A = -torch.exp(self.A_log.float())

        # 4. SSD scan (Triton fast path on CUDA if mamba_ssm is installed, else pure PyTorch chunked SSD)
        if (
            _mamba_chunk_scan_combined is not None
            and x.is_cuda
            and seq_len > 1
        ):
            y_ssm_out = _mamba_chunk_scan_combined(
                x,
                dt.to(x.dtype),
                A,
                B,
                C,
                chunk_size=self.chunk_size,
                D=None,
                z=None,
                initial_states=prev_ssm,
                return_final_states=(cache is not None and cache_slot is not None),
            )
            if cache is not None and cache_slot is not None:
                y_ssm, new_ssm = y_ssm_out
            else:
                y_ssm, new_ssm = y_ssm_out, None
        else:
            y_ssm, new_ssm = _chunked_ssd_scan_pytorch(
                x,
                dt,
                A,
                B,
                C,
                chunk_size=self.chunk_size,
                initial_state=prev_ssm,
            )

        if cache is not None and cache_slot is not None:
            assert new_conv is not None and new_ssm is not None
            cache.set_mamba(cache_slot, new_conv, new_ssm.detach())

        # 5. Residual skip D broadcast over heads
        y = y_ssm.float() + x.float() * self.D.float().view(1, 1, self.n_heads, 1)
        y = y.reshape(bsz, seq_len, self.d_inner)

        # 6. Gated RMSNorm: norm(y * silu(z)) matching mamba-base.cpp
        y = self.norm(y, z).to(orig_dtype)

        # 7. Output projection
        return self.out_proj(y)


# ---------------------------------------------------------------------------
# MQA Attention with Half-Split NeoX RoPE (base=500000.0)
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope_neox(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply standard half-split NeoX RoPE (matches llama.cpp granite-hybrid with undo_permute=True)."""
    # positions: [T] or [B, T]; inv_freq: [head_dim // 2]
    freqs = torch.einsum("...t,d->...td", positions.float(), inv_freq.float())
    emb = torch.cat([freqs, freqs], dim=-1)  # [..., T, head_dim]
    cos = emb.cos()
    sin = emb.sin()
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, D]
        sin = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos = cos.unsqueeze(1)  # [B, 1, T, D]
        sin = sin.unsqueeze(1)

    q_out = (q.float() * cos + _rotate_half(q.float()) * sin).to(q.dtype)
    k_out = (k.float() * cos + _rotate_half(k.float()) * sin).to(k.dtype)
    return q_out, k_out


class MQAAttention(nn.Module):
    """Multi-Query Attention (15 Q heads, 1 KV head, head_dim=64) with NeoX RoPE."""

    def __init__(self, config: Franok1Config) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope_theta = config.rope_theta

        self.q_proj = QATLinear(
            self.d_model,
            self.n_head * self.head_dim,
            bias=False,
            qat_group_size=config.qat_group_size,
        )
        self.k_proj = QATLinear(
            self.d_model,
            self.n_kv_head * self.head_dim,
            bias=False,
            qat_group_size=config.qat_group_size,
        )
        self.v_proj = QATLinear(
            self.d_model,
            self.n_kv_head * self.head_dim,
            bias=False,
            qat_group_size=config.qat_group_size,
        )
        self.o_proj = QATLinear(
            self.n_head * self.head_dim,
            self.d_model,
            bias=False,
            qat_group_size=config.qat_group_size,
        )

        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Franok1Cache] = None,
        cache_slot: Optional[tuple[int, int]] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        past_len = 0
        if cache is not None and cache_slot is not None:
            kv = cache.get_kv(cache_slot)
            if kv is not None:
                past_len = kv[0].shape[2]

        if position_ids is None:
            positions = torch.arange(past_len, past_len + seq_len, device=hidden_states.device)
        else:
            positions = position_ids

        q, k = _apply_rope_neox(q, k, positions, self.inv_freq)

        if cache is not None and cache_slot is not None:
            kv = cache.get_kv(cache_slot)
            if kv is not None:
                k = torch.cat([kv[0], k], dim=2)
                v = torch.cat([kv[1], v], dim=2)
            cache.set_kv(cache_slot, k.detach(), v.detach())

        total_len = k.shape[2]

        # Build SDPA mask only when needed (padding mask or multi-token decode with past KV cache)
        sdpa_mask: Optional[torch.Tensor] = None
        use_is_causal = False

        if attention_mask is not None:
            # attention_mask: [B, total_len] with 1 for keep, 0 for mask
            q_pos = torch.arange(past_len, past_len + seq_len, device=hidden_states.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=hidden_states.device).unsqueeze(0)
            causal = k_pos <= q_pos  # [T, total_len]
            key_keep = attention_mask[:, None, None, :total_len].bool()
            sdpa_mask = causal[None, None, :, :] & key_keep
            # Guard against all-False rows (e.g., left-padded query positions) to prevent SDPA NaNs
            all_masked = ~sdpa_mask.any(dim=-1, keepdim=True)
            if all_masked.any():
                sdpa_mask = sdpa_mask | (all_masked & (k_pos == q_pos)[None, None, :, :])
        elif past_len == 0:
            use_is_causal = seq_len > 1
        elif seq_len > 1:
            q_pos = torch.arange(past_len, past_len + seq_len, device=hidden_states.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=hidden_states.device).unsqueeze(0)
            sdpa_mask = (k_pos <= q_pos)[None, None, :, :]

        # Broadcast the shared KV head as a view. This also permits the
        # memory-efficient SDPA backend on GPUs without native GQA support.
        if self.n_kv_head == 1:
            k = k.expand(-1, self.n_head, -1, -1)
            v = v.expand(-1, self.n_head, -1, -1)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=0.0,
            is_causal=use_is_causal,
            scale=self.scale,
            enable_gqa=(k.size(1) != self.n_head),
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(attn_out)


# ---------------------------------------------------------------------------
# Internal MoE + Shared SwiGLU FFN (GraniteMoeHybrid tensor layout)
# ---------------------------------------------------------------------------


class _SharedMLP(nn.Module):
    def __init__(self, d_model: int, d_shared: int, qat_group_size: int = 32) -> None:
        super().__init__()
        self.input_linear = QATLinear(d_model, 2 * d_shared, bias=False, qat_group_size=qat_group_size)
        self.output_linear = QATLinear(d_shared, d_model, bias=False, qat_group_size=qat_group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.input_linear(x).chunk(2, dim=-1)
        return self.output_linear(F.silu(gate) * up)


class _MoERouter(nn.Module):
    def __init__(self, d_model: int, num_local_experts: int, qat_group_size: int = 32) -> None:
        super().__init__()
        self.layer = QATLinear(d_model, num_local_experts, bias=False, qat_group_size=qat_group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class InternalMoEFFN(nn.Module):
    """Shared always-active SwiGLU + 4 top-1 routed experts in exact GraniteMoeHybrid layout.

    Matches llama.cpp ``granite-hybrid.cpp`` line 260 (``norm_w=true``,
    ``LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX``) and HF ``GraniteMoeHybridTopKGating``:
    top-k softmax probabilities are normalized by their sum (clamped at 6.103515625e-5),
    which evaluates to 1.0 for top-1 while retaining straight-through router gradients
    during training.
    """

    def __init__(self, config: Franok1Config) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.num_local_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.d_exp = config.d_exp
        self.d_shared = config.d_shared
        self.qat_enabled: bool = False
        self.qat_group_size: int = config.qat_group_size

        self.shared_mlp = _SharedMLP(config.d_model, config.d_shared, qat_group_size=config.qat_group_size)
        self.router = _MoERouter(config.d_model, config.num_local_experts, qat_group_size=config.qat_group_size)

        # GraniteMoeHybridParallelExperts parameter shapes: [E, 2*d_exp, d_model] and [E, d_model, d_exp]
        self.input_linear = nn.Parameter(
            torch.empty(config.num_local_experts, 2 * config.d_exp, config.d_model)
        )
        self.output_linear = nn.Parameter(
            torch.empty(config.num_local_experts, config.d_model, config.d_exp)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        x_flat = x.reshape(-1, d_model)
        n_tokens = x_flat.shape[0]

        # Shared expert (always active)
        shared_out = self.shared_mlp(x)

        # Router logits & softmax probabilities over all experts
        router_logits = self.router(x_flat)  # [N, E]
        probs = F.softmax(router_logits.float(), dim=-1)  # [N, E]
        top_w, top_idx = probs.topk(self.top_k, dim=-1)  # [N, k]

        # Match llama.cpp build_moe_ffn(..., norm_w=true, SOFTMAX):
        # weights = top_w / clamp(sum(top_w), 6.103515625e-5, inf)
        # For top_k == 1, forward value is exact normalized weight (~1.0), and STE preserves
        # clean unit-Jacobian gradient to router probabilities during training.
        w_sum = top_w.sum(dim=-1, keepdim=True).clamp(min=6.103515625e-5)
        if self.top_k == 1:
            top_w_norm = (top_w / w_sum).detach() + (top_w - top_w.detach())
        else:
            top_w_norm = top_w / w_sum
        top_w_norm = top_w_norm.to(x.dtype)

        # Switch-style load balancing auxiliary loss: E * sum_i (f_i * P_i)
        one_hot = F.one_hot(top_idx, num_classes=self.num_local_experts).float()  # [N, k, E]
        f_i = one_hot.mean(dim=(0, 1))  # [E]
        P_i = probs.mean(dim=0)  # [E]
        aux_balance_loss = (self.num_local_experts * (f_i * P_i).sum()).to(x.dtype)

        # QAT weight view when enabled
        w_in = (
            fake_quant_int4_group32(self.input_linear, self.qat_group_size)
            if self.qat_enabled
            else self.input_linear
        )
        w_out = (
            fake_quant_int4_group32(self.output_linear, self.qat_group_size)
            if self.qat_enabled
            else self.output_linear
        )

        # Unbind once. Backward through four separate slices otherwise allocates
        # four full expert-bank gradients per projection and virtual pass.
        inputs, outputs = w_in.unbind(0), w_out.unbind(0)
        moe_out = torch.zeros_like(x_flat)
        for e in range(self.num_local_experts):
            tok_pos, k_pos = torch.where(top_idx == e)
            if tok_pos.numel() == 0:
                continue
            tok_x = x_flat.index_select(0, tok_pos)
            h = F.linear(tok_x, inputs[e])
            gate, up = h.chunk(2, dim=-1)
            e_out = F.linear(F.silu(gate) * up, outputs[e])
            e_w = top_w_norm[tok_pos, k_pos].unsqueeze(-1)
            moe_out.index_add_(0, tok_pos, e_out * e_w)

        out = moe_out.view(bsz, seq_len, d_model) + shared_out
        return out, aux_balance_loss, router_logits.view(bsz, seq_len, self.num_local_experts)


# ---------------------------------------------------------------------------
# Hybrid Decoder Block
# ---------------------------------------------------------------------------


class Franok1Block(nn.Module):
    """Single hybrid block: pre-RMSNorm -> (Mamba2Mixer | MQAAttention) -> residual -> pre-RMSNorm -> InternalMoEFFN -> residual."""

    def __init__(self, config: Franok1Config, layer_type: str) -> None:
        super().__init__()
        if layer_type not in ("mamba", "attention"):
            raise ValueError(f"Unsupported layer_type: {layer_type!r}")
        self.layer_type = layer_type
        self.input_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        if layer_type == "mamba":
            self.mamba: Optional[Mamba2Mixer] = Mamba2Mixer(config)
            self.self_attn: Optional[MQAAttention] = None
        else:
            self.mamba = None
            self.self_attn = MQAAttention(config)

        self.ffn = InternalMoEFFN(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Franok1Cache] = None,
        cache_slot: Optional[tuple[int, int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normed = self.input_layernorm(hidden_states)
        if self.mamba is not None:
            if attention_mask is not None:
                m_keep = attention_mask[:, -normed.shape[1] :].to(normed.dtype).unsqueeze(-1)
                normed = normed * m_keep
            mixed = self.mamba(normed, cache=cache, cache_slot=cache_slot)
        else:
            assert self.self_attn is not None
            mixed = self.self_attn(
                normed,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cache=cache,
                cache_slot=cache_slot,
            )
        hidden_states = hidden_states + mixed

        ffn_in = self.post_attention_layernorm(hidden_states)
        ffn_out, aux_loss, router_logits = self.ffn(ffn_in)
        hidden_states = hidden_states + ffn_out
        return hidden_states, aux_loss, router_logits


# ---------------------------------------------------------------------------
# Multi-Token Prediction (MTP) Lookahead Head
# ---------------------------------------------------------------------------


class MTPHead(nn.Module):
    """Lightweight MTP lookahead head: eh_proj(cat([enorm(e), hnorm(h)])) -> RMSNorm + SwiGLU FFN."""

    def __init__(self, config: Franok1Config) -> None:
        super().__init__()
        self.enorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.eh_proj = QATLinear(
            2 * config.d_model,
            config.d_model,
            bias=False,
            qat_group_size=config.qat_group_size,
        )
        self.ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.gate_up_proj = QATLinear(
            config.d_model,
            2 * config.d_mtp,
            bias=False,
            qat_group_size=config.qat_group_size,
        )
        self.down_proj = QATLinear(
            config.d_mtp,
            config.d_model,
            bias=False,
            qat_group_size=config.qat_group_size,
        )
        self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

    def forward(
        self,
        h_prev: torch.Tensor,
        next_tok_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused = torch.cat([self.enorm(next_tok_emb), self.hnorm(h_prev)], dim=-1)
        x = self.eh_proj(fused)
        g, u = self.gate_up_proj(self.ffn_norm(x)).chunk(2, dim=-1)
        h_out = x + self.down_proj(F.silu(g) * u)
        return h_out, self.out_norm(h_out)


# ---------------------------------------------------------------------------
# Full Model: Franok-1-255M-L3-A215M-MTP-Instruct
# ---------------------------------------------------------------------------


@dataclass
class Franok1Output:
    logits: torch.Tensor
    hidden_states: torch.Tensor
    uncertainty_logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    main_loss: Optional[torch.Tensor] = None
    mtp_loss: Optional[torch.Tensor] = None
    moe_aux_loss: Optional[torch.Tensor] = None
    uncertainty_loss: Optional[torch.Tensor] = None
    cache: Optional[Franok1Cache] = None
    router_logits: Optional[list[torch.Tensor]] = None


class Franok1ForCausalLM(nn.Module):
    """Franok-1-255M-L3-A215M-MTP-Instruct looped hybrid causal language model."""

    def __init__(self, config: Optional[Franok1Config] = None) -> None:
        super().__init__()
        self.config = config if config is not None else Franok1Config()
        cfg = self.config

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.entry_layers = nn.ModuleList([Franok1Block(cfg, t) for t in cfg.entry_layer_types])
        self.core_layers = nn.ModuleList([Franok1Block(cfg, t) for t in cfg.core_layer_types])
        self.exit_layers = nn.ModuleList([Franok1Block(cfg, t) for t in cfg.exit_layer_types])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        if cfg.tie_word_embeddings:
            self.lm_head: Optional[nn.Linear] = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.mtp_heads = nn.ModuleList([MTPHead(cfg) for _ in range(cfg.n_mtp_heads)])
        self.uncertainty_head = nn.Linear(cfg.d_model, 1, bias=True)

        self._qat_enabled: bool = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = self.config.initializer_range
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=std)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

        for module in self.modules():
            if isinstance(module, (QATLinear, nn.Linear)):
                if module is self.uncertainty_head:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            elif isinstance(module, InternalMoEFFN):
                nn.init.normal_(module.input_linear, mean=0.0, std=std)
                nn.init.normal_(module.output_linear, mean=0.0, std=std)
            elif isinstance(module, nn.Conv1d):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def set_qat(self, enabled: bool) -> None:
        """Enable or disable group-32 symmetric INT4 STE fake quantization on Linear and MoE weights."""
        self._qat_enabled = bool(enabled)
        for module in self.modules():
            if isinstance(module, QATLinear):
                module.qat_enabled = self._qat_enabled
            elif isinstance(module, InternalMoEFFN):
                module.qat_enabled = self._qat_enabled

    @property
    def qat_enabled(self) -> bool:
        return self._qat_enabled

    def project_lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            return F.linear(hidden_states, self.embed_tokens.weight)
        return self.lm_head(hidden_states)

    def apply_uncertainty_bias(
        self,
        logits: torch.Tensor,
        uncertainty_logits: torch.Tensor,
        threshold: float = 0.5,
        bias_scale: float = 10.0,
    ) -> torch.Tensor:
        """Shift abstain_token_id logit upward whenever sigmoid(uncertainty_logit) > threshold."""
        u_prob = torch.sigmoid(uncertainty_logits)
        shift = torch.where(
            u_prob > threshold,
            bias_scale * (u_prob - threshold) / max(1.0 - threshold, 1e-6),
            torch.zeros_like(u_prob),
        )
        out = logits.clone()
        out[..., self.config.abstain_token_id] = out[..., self.config.abstain_token_id] + shift.to(out.dtype)
        return out

    def _iter_virtual_layers(self) -> list[tuple[int, int, int, Franok1Block]]:
        """Yield (virtual_idx, unique_layer_id, loop_step, block) for all 16 virtual layers."""
        schedule: list[tuple[int, int, int, Franok1Block]] = []
        v_idx = 0
        n_entry = len(self.entry_layers)
        n_core = len(self.core_layers)

        for i, block in enumerate(self.entry_layers):
            schedule.append((v_idx, i, 0, block))
            v_idx += 1

        for loop_step in range(self.config.n_loop):
            for i, block in enumerate(self.core_layers):
                schedule.append((v_idx, n_entry + i, loop_step, block))
                v_idx += 1

        for i, block in enumerate(self.exit_layers):
            schedule.append((v_idx, n_entry + n_core + i, 0, block))
            v_idx += 1

        return schedule

    def forward_backbone(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Franok1Cache] = None,
        return_router_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[list[torch.Tensor]]]:
        hidden_states = self.embed_tokens(input_ids)
        aux_losses: list[torch.Tensor] = []
        all_router_logits: Optional[list[torch.Tensor]] = [] if return_router_logits else None

        for _v_idx, layer_id, loop_step, block in self._iter_virtual_layers():
            hidden_states, aux_loss, r_logits = block(
                hidden_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cache=cache,
                cache_slot=(layer_id, loop_step),
            )
            aux_losses.append(aux_loss)
            if all_router_logits is not None:
                all_router_logits.append(r_logits)

        if cache is not None:
            cache.seq_len += input_ids.shape[1]

        h_final = self.norm(hidden_states)
        moe_aux_loss = torch.stack(aux_losses).mean()
        return h_final, moe_aux_loss, all_router_logits

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Franok1Cache] = None,
        uncertainty_targets: Optional[torch.Tensor] = None,
        uncertainty_threshold: Optional[float] = None,
        uncertainty_bias_scale: float = 10.0,
        compute_mtp: Optional[bool] = None,
        return_router_logits: bool = False,
    ) -> Franok1Output:
        h_final, moe_aux_loss, router_logits = self.forward_backbone(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            return_router_logits=return_router_logits,
        )

        logits = self.project_lm_head(h_final)
        uncertainty_logits = self.uncertainty_head(h_final).squeeze(-1)  # [B, T]

        if uncertainty_threshold is not None:
            logits = self.apply_uncertainty_bias(
                logits,
                uncertainty_logits,
                threshold=uncertainty_threshold,
                bias_scale=uncertainty_bias_scale,
            )

        main_loss: Optional[torch.Tensor] = None
        mtp_loss: Optional[torch.Tensor] = None
        uncertainty_loss: Optional[torch.Tensor] = None
        total_loss: Optional[torch.Tensor] = None

        if labels is not None:
            # Shards supply one extra target so each input position can predict
            # the next token without extending the attention context.
            context_len = input_ids.shape[1]
            label_len = labels.shape[1] if labels.ndim == 2 else 0
            if labels.ndim != 2 or labels.shape[0] != input_ids.shape[0] or label_len not in (context_len, context_len + 1):
                raise ValueError("labels must match input_ids or include one additional next token per row")
            if label_len > 1:
                tgt_main = labels[:, 1:].reshape(-1)
                if (tgt_main != -100).any():
                    main_loss = F.cross_entropy(
                        logits[:, :label_len - 1, :].reshape(-1, self.config.vocab_size).float(),
                        tgt_main,
                        ignore_index=-100,
                    )
                else:
                    main_loss = logits.sum() * 0.0
            else:
                main_loss = logits.sum() * 0.0

            total_loss = main_loss + self.config.moe_aux_loss_coef * moe_aux_loss

            use_mtp = (self.config.n_mtp_heads > 0) if compute_mtp is None else compute_mtp
            if use_mtp and self.config.n_mtp_heads > 0:
                mtp_losses: list[torch.Tensor] = []
                h_mtp = h_final
                for k, head in enumerate(self.mtp_heads):
                    valid_len = label_len - (k + 2)
                    if valid_len <= 0:
                        break
                    tok_in = input_ids[:, k + 1 : label_len - 1]
                    emb_k = self.embed_tokens(tok_in)
                    h_mtp_raw, h_mtp_norm = head(h_mtp[:, :valid_len, :], emb_k)
                    h_mtp = h_mtp_raw
                    mtp_logits_k = self.project_lm_head(h_mtp_norm)
                    tgt_k = labels[:, k + 2 :]
                    if (tgt_k != -100).any():
                        loss_k = F.cross_entropy(
                            mtp_logits_k.reshape(-1, self.config.vocab_size).float(),
                            tgt_k.reshape(-1),
                            ignore_index=-100,
                        )
                        mtp_losses.append(loss_k)
                if mtp_losses:
                    mtp_loss = torch.stack(mtp_losses).mean()
                    total_loss = total_loss + self.config.mtp_loss_weight * mtp_loss

        if uncertainty_targets is not None:
            # Supports float targets in {0.0, 1.0} with negative or NaN values ignored.
            t = uncertainty_targets.float()
            valid_mask = (~torch.isnan(t)) & (t >= 0.0)
            if valid_mask.any():
                uncertainty_loss = F.binary_cross_entropy_with_logits(
                    uncertainty_logits.float()[valid_mask],
                    t[valid_mask],
                )
                if total_loss is None:
                    total_loss = uncertainty_loss
                else:
                    total_loss = total_loss + self.config.uncertainty_loss_weight * uncertainty_loss

        return Franok1Output(
            logits=logits,
            hidden_states=h_final,
            uncertainty_logits=uncertainty_logits,
            loss=total_loss,
            main_loss=main_loss,
            mtp_loss=mtp_loss,
            moe_aux_loss=moe_aux_loss,
            uncertainty_loss=uncertainty_loss,
            cache=cache,
            router_logits=router_logits,
        )

    @torch.no_grad()
    def draft_verify_step(
        self,
        last_token_id: torch.Tensor,
        last_hidden: torch.Tensor,
        cache: Franok1Cache,
        temperature: float = 0.0,
        uncertainty_threshold: Optional[float] = None,
        uncertainty_bias_scale: float = 10.0,
    ) -> dict[str, Any]:
        """4-token parallel speculative drafting and verification step using the 3 MTP heads.

        Preconditions:
            - ``cache`` contains the processed prefix up to position ``t``.
            - ``last_hidden`` ([1, 1, d_model]) is the final post-norm hidden state at position ``t``.
            - ``last_token_id`` ([1, 1]) is token ``d0`` predicted at position ``t`` (not yet in ``cache``).

        Procedure:
            1. Sequentially draft 3 lookahead tokens ``[d1, d2, d3]`` via the 3 MTP heads,
               forming a 4-token draft block ``[d0, d1, d2, d3]``.
            2. Verify all 4 tokens in ONE parallel forward pass of the 16-virtual-layer backbone.
            3. Accept the longest verified prefix (exact greedy match when ``temperature <= 0``,
               or speculative rejection sampling when ``temperature > 0``) plus the next target
               token, leaving ``cache`` in the exact state after the verified prefix and returning
               ``next_token_id`` and ``next_hidden`` ready for the next ``draft_verify_step()``.
        """
        if last_token_id.shape != (1, 1):
            raise ValueError(f"draft_verify_step expects batch size 1, token shape (1, 1); got {tuple(last_token_id.shape)}")
        if last_hidden.shape != (1, 1, self.config.d_model):
            raise ValueError(f"Expected last_hidden shape (1, 1, {self.config.d_model}); got {tuple(last_hidden.shape)}")

        def _sample(logits_1v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if temperature <= 0.0:
                probs = F.softmax(logits_1v.float(), dim=-1)
                tok = logits_1v.argmax(dim=-1, keepdim=True)
                return tok, probs
            probs = F.softmax(logits_1v.float() / temperature, dim=-1)
            tok = torch.multinomial(probs, num_samples=1)
            return tok, probs

        # 1. Draft d1, d2, d3 using the 3 MTP heads
        draft_tokens: list[torch.Tensor] = [last_token_id]
        draft_probs: list[torch.Tensor] = []
        h_mtp = last_hidden
        tok_prev = last_token_id
        for head in self.mtp_heads:
            emb = self.embed_tokens(tok_prev)
            h_mtp_raw, h_mtp_norm = head(h_mtp, emb)
            h_mtp = h_mtp_raw
            d_logits = self.project_lm_head(h_mtp_norm)[:, 0, :]
            d_tok, d_prob = _sample(d_logits)
            draft_tokens.append(d_tok)
            draft_probs.append(d_prob)
            tok_prev = d_tok

        draft_seq = torch.cat(draft_tokens, dim=1)  # [1, 1 + n_mtp_heads] = [1, 4]
        n_draft = len(self.mtp_heads)

        # 2. Snapshot cache and verify all 4 tokens in one parallel forward pass
        pre_snap = cache.snapshot()
        out = self.forward(
            draft_seq,
            cache=cache,
            uncertainty_threshold=uncertainty_threshold,
            uncertainty_bias_scale=uncertainty_bias_scale,
            compute_mtp=False,
        )

        # 3. Verify d1..d3 against target logits at positions 0..2, plus bonus at position 3
        accepted_new: list[int] = []
        n_accepted_draft = 0
        next_token_id: Optional[torch.Tensor] = None

        for i in range(n_draft):
            t_logits = out.logits[:, i, :]
            d_id = int(draft_seq[0, i + 1].item())
            if temperature <= 0.0:
                t_id = int(t_logits.argmax(dim=-1).item())
                if t_id == d_id:
                    accepted_new.append(d_id)
                    n_accepted_draft += 1
                else:
                    next_token_id = torch.tensor([[t_id]], device=draft_seq.device, dtype=draft_seq.dtype)
                    break
            else:
                p_target = F.softmax(t_logits.float() / temperature, dim=-1)
                p_draft = draft_probs[i]
                ratio = (p_target[0, d_id] / p_draft[0, d_id].clamp(min=1e-12)).clamp(max=1.0)
                if torch.rand((), device=draft_seq.device) < ratio:
                    accepted_new.append(d_id)
                    n_accepted_draft += 1
                else:
                    residual = (p_target - p_draft).clamp(min=0.0)
                    r_sum = residual.sum(dim=-1, keepdim=True)
                    if r_sum.item() > 1e-8:
                        next_token_id = torch.multinomial(residual / r_sum, num_samples=1)
                    else:
                        next_token_id = torch.multinomial(p_target, num_samples=1)
                    break

        if next_token_id is None:
            # All 3 draft tokens were accepted -> emit bonus token from position 3!
            bonus_tok, _ = _sample(out.logits[:, n_draft, :])
            next_token_id = bonus_tok
            next_hidden = out.hidden_states[:, n_draft : n_draft + 1, :]
            # Cache already reflects all 4 tokens [d0, d1, d2, d3] -> zero rollback needed!
        else:
            # Roll back cache to exact accepted prefix [d0, ..., d_{n_accepted_draft}]
            n_commit = 1 + n_accepted_draft
            cache.restore(pre_snap)
            commit_out = self.forward(
                draft_seq[:, :n_commit],
                cache=cache,
                compute_mtp=False,
            )
            next_hidden = commit_out.hidden_states[:, -1:, :]

        # Emitted tokens this step: accepted drafts + next_token_id (1 to 4 tokens per verify pass)
        emitted_tokens = accepted_new + [int(next_token_id.item())]
        return {
            "draft_tokens": [int(x) for x in draft_seq[0].tolist()],
            "accepted_draft_count": n_accepted_draft,
            "emitted_tokens": emitted_tokens,
            "next_token_id": next_token_id,
            "next_hidden": next_hidden,
            "cache": cache,
        }

    # -----------------------------------------------------------------------
    # Parameter accounting
    # -----------------------------------------------------------------------

    def param_counts(self) -> dict[str, int]:
        """Return exact unique_params, unrolled_params, and active_params_per_token."""
        def _count(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters())

        def _block_active(block: Franok1Block) -> int:
            # Norms + mixer + shared_mlp + router + top_k routed experts
            norm_p = _count(block.input_layernorm) + _count(block.post_attention_layernorm)
            mixer_p = _count(block.mamba) if block.mamba is not None else _count(block.self_attn)
            shared_p = _count(block.ffn.shared_mlp)
            router_p = _count(block.ffn.router)
            per_expert_p = (
                block.ffn.input_linear.numel() // block.ffn.num_local_experts
                + block.ffn.output_linear.numel() // block.ffn.num_local_experts
            )
            return norm_p + mixer_p + shared_p + router_p + block.ffn.top_k * per_expert_p

        embed_p = _count(self.embed_tokens) + (_count(self.lm_head) if self.lm_head is not None else 0)
        final_norm_p = _count(self.norm)
        mtp_p = _count(self.mtp_heads)
        unc_p = _count(self.uncertainty_head)

        entry_p = sum(_count(b) for b in self.entry_layers)
        core_p = sum(_count(b) for b in self.core_layers)
        exit_p = sum(_count(b) for b in self.exit_layers)

        unique_backbone_params = embed_p + entry_p + core_p + exit_p + final_norm_p
        unique_params = unique_backbone_params + mtp_p + unc_p

        unrolled_backbone_params = embed_p + entry_p + self.config.n_loop * core_p + exit_p + final_norm_p
        unrolled_params = unrolled_backbone_params + mtp_p + unc_p

        active_backbone_layers = (
            sum(_block_active(b) for b in self.entry_layers)
            + self.config.n_loop * sum(_block_active(b) for b in self.core_layers)
            + sum(_block_active(b) for b in self.exit_layers)
        )
        active_params_per_token = embed_p + active_backbone_layers + final_norm_p

        return {
            "unique_params": unique_params,
            "unique_backbone_params": unique_backbone_params,
            "unrolled_params": unrolled_params,
            "unrolled_backbone_params": unrolled_backbone_params,
            "active_params_per_token": active_params_per_token,
            "mtp_params": mtp_p,
            "uncertainty_params": unc_p,
        }

    # -----------------------------------------------------------------------
    # Unrolled GraniteMoeHybridForCausalLM export
    # -----------------------------------------------------------------------

    def export_unrolled_granite_state_dict(
        self,
        dtype: Optional[torch.dtype] = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Unroll the 8 unique layers (L=3) into a 16-layer GraniteMoeHybridForCausalLM state_dict + config.json.

        Every tensor name and shape matches HuggingFace ``GraniteMoeHybridForCausalLM``
        and llama.cpp ``conversion/granite.py`` (``GraniteHybridModel``) exactly.
        """
        cfg = self.config

        def _cast(t: torch.Tensor) -> torch.Tensor:
            out = t.detach().cpu().contiguous()
            if dtype is not None and out.is_floating_point():
                out = out.to(dtype)
            return out.clone()

        sd: dict[str, torch.Tensor] = {}
        sd["model.embed_tokens.weight"] = _cast(self.embed_tokens.weight)

        for v_idx, _layer_id, _loop_step, block in self._iter_virtual_layers():
            pfx = f"model.layers.{v_idx}"
            sd[f"{pfx}.input_layernorm.weight"] = _cast(block.input_layernorm.weight)
            sd[f"{pfx}.post_attention_layernorm.weight"] = _cast(block.post_attention_layernorm.weight)

            if block.mamba is not None:
                m = block.mamba
                sd[f"{pfx}.mamba.in_proj.weight"] = _cast(m.in_proj.weight)
                sd[f"{pfx}.mamba.conv1d.weight"] = _cast(m.conv1d.weight)
                assert m.conv1d.bias is not None
                sd[f"{pfx}.mamba.conv1d.bias"] = _cast(m.conv1d.bias)
                sd[f"{pfx}.mamba.dt_bias"] = _cast(m.dt_bias)
                sd[f"{pfx}.mamba.A_log"] = _cast(m.A_log)
                sd[f"{pfx}.mamba.D"] = _cast(m.D)
                sd[f"{pfx}.mamba.norm.weight"] = _cast(m.norm.weight)
                sd[f"{pfx}.mamba.out_proj.weight"] = _cast(m.out_proj.weight)
            else:
                assert block.self_attn is not None
                a = block.self_attn
                sd[f"{pfx}.self_attn.q_proj.weight"] = _cast(a.q_proj.weight)
                sd[f"{pfx}.self_attn.k_proj.weight"] = _cast(a.k_proj.weight)
                sd[f"{pfx}.self_attn.v_proj.weight"] = _cast(a.v_proj.weight)
                sd[f"{pfx}.self_attn.o_proj.weight"] = _cast(a.o_proj.weight)

            f = block.ffn
            sd[f"{pfx}.block_sparse_moe.router.layer.weight"] = _cast(f.router.layer.weight)
            sd[f"{pfx}.block_sparse_moe.input_linear.weight"] = _cast(f.input_linear)
            sd[f"{pfx}.block_sparse_moe.output_linear.weight"] = _cast(f.output_linear)
            sd[f"{pfx}.shared_mlp.input_linear.weight"] = _cast(f.shared_mlp.input_linear.weight)
            sd[f"{pfx}.shared_mlp.output_linear.weight"] = _cast(f.shared_mlp.output_linear.weight)

        sd["model.norm.weight"] = _cast(self.norm.weight)
        if not cfg.tie_word_embeddings and self.lm_head is not None:
            sd["lm_head.weight"] = _cast(self.lm_head.weight)

        hf_config: dict[str, Any] = {
            "architectures": ["GraniteMoeHybridForCausalLM"],
            "model_type": "granitemoehybrid",
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.d_model,
            "intermediate_size": cfg.d_exp,
            "shared_intermediate_size": cfg.d_shared,
            "num_hidden_layers": cfg.num_virtual_layers,
            "num_attention_heads": cfg.n_head,
            "num_key_value_heads": cfg.n_kv_head,
            "num_local_experts": cfg.num_local_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "layer_types": cfg.unrolled_layer_types,
            "mamba_expand": cfg.mamba_expand,
            "mamba_n_heads": cfg.mamba_n_heads,
            "mamba_d_head": cfg.mamba_d_head,
            "mamba_d_state": cfg.mamba_d_state,
            "mamba_d_conv": cfg.mamba_d_conv,
            "mamba_n_groups": cfg.mamba_n_groups,
            "mamba_chunk_size": cfg.mamba_chunk_size,
            "mamba_conv_bias": True,
            "mamba_proj_bias": False,
            "hidden_act": "silu",
            "rms_norm_eps": cfg.rms_norm_eps,
            "max_position_embeddings": cfg.max_position_embeddings,
            "position_embedding_type": "rope",
            "rope_theta": cfg.rope_theta,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attention_multiplier": 1.0 / math.sqrt(cfg.head_dim),
            "embedding_multiplier": 1.0,
            "residual_multiplier": 1.0,
            "logits_scaling": 1.0,
            "tie_word_embeddings": cfg.tie_word_embeddings,
            "bos_token_id": cfg.bos_token_id,
            "eos_token_id": cfg.eos_token_id,
            "pad_token_id": cfg.pad_token_id,
            "router_aux_loss_coef": cfg.moe_aux_loss_coef,
            "torch_dtype": "float16" if dtype == torch.float16 else ("bfloat16" if dtype == torch.bfloat16 else "float32"),
        }
        return sd, hf_config
