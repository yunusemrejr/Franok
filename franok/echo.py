"""Franok Echo: gated-delta and sliding-window layers with attention sinks, exact n-gram recall, Sense, Plan (0.7, 0.8) or Helm (2),
and in 0.8 VaultMemory and a Multi-LoRA FFN."""

from dataclasses import asdict, dataclass, fields
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.gated_delta_rule.naive import naive_chunk_gated_delta_rule
except ImportError:
    chunk_gated_delta_rule = None
    naive_chunk_gated_delta_rule = None

BOS = 1
END = 2
USER = 3
ASSISTANT = 4
CONV = 4
SENSE_MIN_ID = 16
SALIENCE_INIT = 0.5413  # softplus(0.5413) = 1
NO_LABEL = 255

PLAN_CLASSES = {
    "intent": ("chat", "identity", "fact", "explain", "howto", "math", "code", "write", "transform", "advice", "recall", "other"),
    "decision": ("answer", "compute", "recall", "clarify", "decline", "language", "chart", "design", "convert", "timer"),
    "format": ("line", "paragraph", "steps", "list", "code", "value"),
    "length": ("brief", "short", "medium", "long"),
    "tone": ("warm", "cool", "earth", "night", "vivid", "soft"),
}
PLAN_HEADS = tuple(PLAN_CLASSES)
PICK_CLASSES = ("none", "label", "value", "topic")
HELM_EXTRA_CLASSES = {"level": ("simple", "standard", "technical"), "reasoning": ("direct", "stepwise")}  # Helm turn heads after the 0.7 five
MODE_CLASSES = ("prose", "code", "math", "list")  # Helm mode head: the mode of the token being predicted


@dataclass(frozen=True)
class Config:
    vocab: int = 16384
    width: int = 512
    layers: int = 12
    kinds: str = "GGGSGGGSGGGS"
    echo_layers: tuple = (7,)
    g_heads: int = 4
    g_dim: int = 128
    s_heads: int = 8
    s_kv_heads: int = 2
    s_dim: int = 64
    window: int = 512
    ffn: int = 1408
    echo_heads: int = 2
    echo_dim: int = 64
    orders: tuple = (1, 2, 3, 4)
    matches: int = 2
    buckets: int = 11
    echo_cap: int = 262144
    plan_layer: int = 7  # Plan reads the residual stream after this block; -1 = no Plan circuit
    plan_width: int = 256
    plan_heads: tuple = (12, 10, 6, 4, 6)  # intent, decision, format, length, tone
    plan_pick: int = 4  # per-token slot classes of the Pick head; 0 = no Pick head
    sense_width: int = 96  # 0 = no Sense circuit
    sense_tokens: int = 160
    sink_tokens: int = 0  # 0.8 uses 16
    vault_layers: tuple = ()  # 0.8 uses (3, 7, 11)
    vault_heads: int = 4
    vault_kv_heads: int = 2
    vault_dim: int = 64
    vault_chunk: int = 32
    vault_topk: int = 8
    lora_adapters: int = 0  # 0.8 uses 4
    lora_rank: int = 16
    lora_alpha: float = 16.0
    lora_names: tuple = ()  # 0.8 uses ("general", "reason", "memory", "turkish")
    helm: bool = False  # Helm (franok/helm.py) replaces Plan; it reads the stream after plan_layer
    helm_gate: bool = True  # Helm also gates the SwiGLU hidden units of the blocks above plan_layer

    def __post_init__(self):
        if len(self.kinds) != self.layers or set(self.kinds) - {"G", "S"}:
            raise ValueError(f"kinds {self.kinds!r} must be {self.layers} letters of G or S")
        if not set(self.echo_layers) <= set(range(self.layers)):
            raise ValueError(f"echo_layers {self.echo_layers} outside 0..{self.layers - 1}")
        if self.s_heads % self.s_kv_heads:
            raise ValueError("s_heads must be a multiple of s_kv_heads")
        if self.vocab ** max(self.orders) >= 2**63:
            raise ValueError("n-gram codes overflow int64")
        if self.plan_layer != -1:
            if not 0 <= self.plan_layer <= self.layers - 2:
                raise ValueError(f"plan_layer {self.plan_layer} must be -1 or in 0..{self.layers - 2}")
            if len(self.plan_heads) != len(PLAN_HEADS) or min(self.plan_heads) < 1 or self.plan_width < 1 or self.plan_pick < 0:
                raise ValueError(f"plan_heads {self.plan_heads} must hold {len(PLAN_HEADS)} positive class counts, plan_width must be positive and plan_pick >= 0")
        if self.sense_width < 0 or (self.sense_width and self.sense_tokens < 1):
            raise ValueError("sense_width must be >= 0 and sense_tokens >= 1")
        if self.sink_tokens < 0:
            raise ValueError("sink_tokens must be >= 0")
        if self.helm and self.plan_layer == -1:
            raise ValueError("helm needs plan_layer >= 0: it reads the stream after that block")
        if not set(self.vault_layers) <= set(range(self.layers)):
            raise ValueError(f"vault_layers {self.vault_layers} outside 0..{self.layers - 1}")
        if self.vault_layers:
            if self.vault_heads < 1 or self.vault_kv_heads < 1 or self.vault_heads % self.vault_kv_heads:
                raise ValueError("vault_heads must be a positive multiple of vault_kv_heads")
            if self.vault_dim < 1 or self.vault_chunk < 1 or self.vault_topk < 1:
                raise ValueError("vault_dim, vault_chunk and vault_topk must be >= 1")
        if self.lora_adapters < 0:
            raise ValueError("lora_adapters must be >= 0")
        if self.lora_adapters:
            if self.lora_rank < 1:
                raise ValueError("lora_rank must be >= 1")
            if self.lora_names and len(self.lora_names) != self.lora_adapters:
                raise ValueError(f"lora_names length {len(self.lora_names)} must match lora_adapters {self.lora_adapters}")

    @classmethod
    def v8(cls, **overrides):
        """Franok 0.8.0 default architecture config."""
        defaults = dict(
            vocab=16384,
            width=512,
            layers=12,
            kinds="GGGSGGGSGGGS",
            echo_layers=(7,),
            plan_layer=7,
            sense_width=96,
            window=1024,
            sink_tokens=16,
            vault_layers=(3, 7, 11),
            vault_heads=4,
            vault_kv_heads=2,
            vault_dim=64,
            vault_chunk=32,
            vault_topk=8,
            lora_adapters=4,
            lora_rank=16,
            lora_alpha=16.0,
            lora_names=("general", "reason", "memory", "turkish"),
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def v2(cls, **overrides):
        """Franok 2: the 0.8 backbone with Helm in place of Plan, and without Vault and the LoRA bank."""
        return cls.v8(**{**dict(vault_layers=(), lora_adapters=0, lora_names=(), helm=True), **overrides})

    @property
    def plan_classes(self):
        return sum(self.plan_heads)

    @property
    def helm_heads(self):
        """Class counts of the Helm turn heads: the five Plan heads, then level and reasoning."""
        return tuple(self.plan_heads) + tuple(len(classes) for classes in HELM_EXTRA_CLASSES.values())

    @property
    def register_size(self):
        """Width of the Helm register: every turn class, then the mode classes."""
        return sum(self.helm_heads) + len(MODE_CLASSES)

    @classmethod
    def from_dict(cls, d):
        """Also reads the exported manifest form of Helm, {"turn_heads": ..., "mode": ..., "gate": bool}."""
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        d = dict(d)
        if isinstance(d.get("helm"), dict):
            d["helm_gate"], d["helm"] = d["helm"]["gate"], True
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})

    def to_dict(self):
        return asdict(self)


@dataclass
class State:
    position: int
    layers: list
    plan: dict = None  # sum [B, 512] (float64), count [B] (-1 before the first USER), own and p [B, P], active [B], pick [B, plan_pick]


class EchoMemory:
    """Everything one session row has seen, as the echo sub-block needs it."""

    def __init__(self, orders):
        self.tokens, self.ke, self.ve = [], [], []
        self.doc = 0
        self.index = [{} for _ in orders]
        self.attention = None


def rope_table(positions, dim):
    """cos and sin of position * 10000^(-2j/dim), angles in float64."""
    freq = 10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float64, device=positions.device) / dim)
    angle = positions.double()[:, None] * freq
    return angle.cos().float(), angle.sin().float()


def rope(x, cos, sin):
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), -1).flatten(-2)


def unit(x):
    x = x.float()
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def causal_conv(x, w):
    """x [B, T, C], w [C, CONV]: out_t = sum_i w[c, i] * x_{t-CONV+1+i}."""
    y = F.conv1d(F.pad(x.transpose(1, 2), (CONV - 1, 0)), w[:, None], groups=x.shape[-1])
    return y.transpose(1, 2)


def delta_step(S, q, k, v, g, beta):
    """One gated delta rule update. S [B, H, K, V]; q, k [B, H, K]; v [B, H, V]; g, beta [B, H]."""
    S = g.exp()[..., None, None] * S
    delta = beta[..., None] * (v - (S * k[..., None]).sum(-2))
    S = S + k[..., None] * delta[..., None, :]
    return S, (S * q[..., None]).sum(-2) * q.shape[-1] ** -0.5


def delta_rule(q, k, v, g, beta):
    """The same recurrence over a whole sequence. q, k [B, T, H, K]; v [B, T, H, V]; g, beta [B, T, H]."""
    S = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
    out = []
    for t in range(q.shape[1]):
        S, o = delta_step(S, q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t])
        out.append(o)
    return torch.stack(out, 1)


class GatedDelta(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.dim = c.g_heads, c.g_dim
        inner = self.heads * self.dim
        self.w_q, self.w_k, self.w_v, self.w_g = (nn.Linear(c.width, inner, bias=False) for _ in range(4))
        self.w_b = nn.Linear(c.width, self.heads, bias=False)
        self.w_a = nn.Linear(c.width, self.heads, bias=False)
        self.w_o = nn.Linear(inner, c.width, bias=False)
        self.conv_q, self.conv_k, self.conv_v = (nn.Parameter(torch.empty(inner, CONV)) for _ in range(3))
        self.norm = nn.RMSNorm(self.dim, eps=1e-5)
        self.a_log = nn.Parameter(torch.empty(self.heads))
        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        with torch.no_grad():
            for conv in (self.conv_q, self.conv_k, self.conv_v):
                conv.uniform_(-0.5, 0.5)
            self.a_log.copy_(torch.empty(self.heads).uniform_(1, 16).log())
            dt = torch.empty(self.heads).uniform_(math.log(1e-3), math.log(1e-1)).exp().clamp(min=1e-4)
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def gates(self, u):
        beta = torch.sigmoid(self.w_b(u).float())
        g = -self.a_log.float().exp() * F.softplus(self.w_a(u).float() + self.dt_bias.float())
        return beta, g

    def finish(self, o, u):
        return self.w_o(self.norm(o).flatten(-2) * F.silu(self.w_g(u)))

    def forward(self, u, fast):
        B, T, _ = u.shape
        heads = (B, T, self.heads, self.dim)
        q, k, v = (
            F.silu(causal_conv(w(u), conv)).reshape(heads)
            for w, conv in ((self.w_q, self.conv_q), (self.w_k, self.conv_k), (self.w_v, self.conv_v))
        )
        q, k = unit(q), unit(k)
        beta, g = self.gates(u)
        if fast:
            if chunk_gated_delta_rule is None:
                raise RuntimeError("pip install flash-linear-attention, or set model.fast = False")
            use_chunk_py = (
                u.is_cuda and torch.cuda.get_device_capability(u.device)[0] < 8
                and naive_chunk_gated_delta_rule is not None
            )
            if use_chunk_py:
                with torch.amp.autocast("cuda", enabled=False):
                    o, _ = naive_chunk_gated_delta_rule(
                        q.float(), k.float(), v.float(), g=g.float(), beta=beta.float(),
                        scale=self.dim**-0.5, chunk_size=64,
                    )
            else:
                o, _ = chunk_gated_delta_rule(
                    q.to(v.dtype), k.to(v.dtype), v, g=g, beta=beta.to(v.dtype),
                    scale=self.dim**-0.5, use_qk_l2norm_in_kernel=False,
                )
        else:
            o = delta_rule(q, k, v.float(), g, beta)
        return self.finish(o, u)

    def init_state(self, batch, device):
        inner = self.heads * self.dim
        return {
            "conv": [torch.zeros(batch, CONV - 1, inner, device=device) for _ in range(3)],
            "S": torch.zeros(batch, self.heads, self.dim, self.dim, device=device),
        }

    def step(self, u, st, position):
        qkv = []
        for i, (w, conv) in enumerate(((self.w_q, self.conv_q), (self.w_k, self.conv_k), (self.w_v, self.conv_v))):
            window = torch.cat((st["conv"][i], w(u)[:, None]), 1)
            st["conv"][i] = window[:, 1:]
            qkv.append(F.silu((window * conv.T).sum(1)).unflatten(-1, (self.heads, self.dim)))
        q, k, v = qkv
        beta, g = self.gates(u)
        st["S"], o = delta_step(st["S"], unit(q), unit(k), v, g, beta)
        return self.finish(o, u)


_window_masks = {}
_flex = None


def window_mask(T, window, device, sink_tokens=0):
    key = (T, window, sink_tokens, device)
    if key not in _window_masks:
        if sink_tokens > 0:
            _window_masks[key] = create_block_mask(
                lambda b, h, q, k: (q >= k) & ((k < sink_tokens) | (q - k < window)), None, None, T, T, device=device
            )
        else:
            _window_masks[key] = create_block_mask(
                lambda b, h, q, k: (q >= k) & (q - k < window), None, None, T, T, device=device
            )
    return _window_masks[key]


def flex(*args, **kwargs):
    global _flex
    _flex = _flex or torch.compile(flex_attention)
    return _flex(*args, **kwargs)


class WindowAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.kv_heads, self.dim, self.window = c.s_heads, c.s_kv_heads, c.s_dim, c.window
        self.sink_tokens = c.sink_tokens
        self.w_q = nn.Linear(c.width, self.heads * self.dim, bias=False)
        self.w_k = nn.Linear(c.width, self.kv_heads * self.dim, bias=False)
        self.w_v = nn.Linear(c.width, self.kv_heads * self.dim, bias=False)
        self.w_o = nn.Linear(self.heads * self.dim, c.width, bias=False)
        self.norm_q = nn.RMSNorm(self.dim, eps=1e-5)
        self.norm_k = nn.RMSNorm(self.dim, eps=1e-5)

    def project(self, u, cos, sin):
        """u [..., d] to q [..., heads, dim], k and v [..., kv_heads, dim]; cos, sin broadcast over heads."""
        q = rope(self.norm_q(self.w_q(u).unflatten(-1, (self.heads, self.dim))), cos, sin)
        k = rope(self.norm_k(self.w_k(u).unflatten(-1, (self.kv_heads, self.dim))), cos, sin)
        return q, k, self.w_v(u).unflatten(-1, (self.kv_heads, self.dim))

    def forward(self, u, fast):
        T = u.shape[1]
        cos, sin = rope_table(torch.arange(T, device=u.device), self.dim)
        q, k, v = (a.transpose(1, 2) for a in self.project(u, cos[:, None], sin[:, None]))
        q, k = q.to(v.dtype), k.to(v.dtype)
        if fast and T >= 256 and T % 128 == 0:
            o = flex(q, k, v, block_mask=window_mask(T, self.window, u.device, self.sink_tokens), enable_gqa=True)
        else:
            i = torch.arange(T, device=u.device)
            allowed = (i[:, None] >= i) & ((i < self.sink_tokens) | (i[:, None] - i < self.window))
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, enable_gqa=True)
        return self.w_o(o.transpose(1, 2).flatten(2))

    def init_state(self, batch, device):
        st = {
            "k": torch.zeros(batch, 0, self.kv_heads, self.dim, device=device),
            "v": torch.zeros(batch, 0, self.kv_heads, self.dim, device=device),
        }
        if self.sink_tokens > 0:
            st["sink_k"] = torch.zeros(batch, 0, self.kv_heads, self.dim, device=device)
            st["sink_v"] = torch.zeros(batch, 0, self.kv_heads, self.dim, device=device)
        return st

    def step(self, u, st, position):
        cos, sin = rope_table(torch.tensor([position], device=u.device), self.dim)
        q, k, v = self.project(u, cos, sin)
        if self.sink_tokens > 0:
            if position < self.sink_tokens:
                st["sink_k"] = torch.cat((st["sink_k"], k[:, None]), 1)
                st["sink_v"] = torch.cat((st["sink_v"], v[:, None]), 1)
            else:
                st["k"] = torch.cat((st["k"], k[:, None]), 1)[:, -self.window :]
                st["v"] = torch.cat((st["v"], v[:, None]), 1)[:, -self.window :]
            if st["k"].shape[1] > 0:
                k_all = torch.cat((st["sink_k"], st["k"]), 1)
                v_all = torch.cat((st["sink_v"], st["v"]), 1)
            else:
                k_all, v_all = st["sink_k"], st["sink_v"]
        else:
            st["k"] = torch.cat((st["k"], k[:, None]), 1)[:, -self.window :]
            st["v"] = torch.cat((st["v"], v[:, None]), 1)[:, -self.window :]
            k_all, v_all = st["k"], st["v"]
        q = q.unflatten(1, (self.kv_heads, -1))
        a = torch.einsum("bkgd,bnkd->bkgn", q, k_all).mul(self.dim**-0.5).softmax(-1)
        return self.w_o(torch.einsum("bkgn,bnkd->bkgd", a, v_all).flatten(1))


@dataclass
class VaultState:
    """Streaming state for VaultMemory: completed chunks, their gists, and the in-progress chunk."""

    k_chunks: torch.Tensor  # [B, N, C, kv_heads, dim]
    v_chunks: torch.Tensor  # [B, N, C, kv_heads, dim]
    k_gists: torch.Tensor  # [B, N, kv_heads, dim]
    v_gists: torch.Tensor  # [B, N, kv_heads, dim]
    cur_k: list  # pending [B, kv_heads, dim] tensors in current incomplete chunk
    cur_v: list  # pending [B, kv_heads, dim] tensors in current incomplete chunk
    cur_sal: list  # pending [B] salience logits in current incomplete chunk


class VaultMemory(nn.Module):
    """Coarse-to-fine episodic landmark cross-attention over strictly prior completed chunks (NoPE)."""

    Q_BLOCK = 256

    def __init__(self, c):
        super().__init__()
        self.heads = c.vault_heads
        self.kv_heads = c.vault_kv_heads
        self.group = self.heads // self.kv_heads
        self.dim = c.vault_dim
        self.chunk = c.vault_chunk
        self.topk = c.vault_topk
        self.q_proj = nn.Linear(c.width, self.heads * self.dim, bias=False)
        self.kv_proj = nn.Linear(c.width, 2 * self.kv_heads * self.dim, bias=False)
        self.sal_proj = nn.Linear(c.width, 1, bias=False)
        self.qnorm = nn.RMSNorm(self.dim, eps=1e-5)
        self.knorm = nn.RMSNorm(self.dim, eps=1e-5)
        self.null_bias = nn.Parameter(torch.zeros(self.heads))
        self.gist_bias = nn.Parameter(torch.zeros(self.heads))
        self.out = nn.Linear(self.heads * self.dim, c.width, bias=False)
        nn.init.zeros_(self.out.weight)

    def _project(self, u):
        q = self.qnorm(self.q_proj(u).unflatten(-1, (self.heads, self.dim))).float()
        k_raw, v = self.kv_proj(u).unflatten(-1, (2, self.kv_heads, self.dim)).unbind(-3)
        k = self.knorm(k_raw).float()
        v = v.float()
        sal = self.sal_proj(u).squeeze(-1).float()
        return q, k, v, sal

    def forward(self, u):
        B, T, _ = u.shape
        C = self.chunk
        num_chunks = (T - 1) // C
        if num_chunks <= 0:
            return u.new_zeros(u.shape)
        q, k, v, sal = self._project(u)
        scale = self.dim**-0.5
        H, HKV, G, D = self.heads, self.kv_heads, self.group, self.dim

        kc = k[:, : num_chunks * C].view(B, num_chunks, C, HKV, D)
        vc = v[:, : num_chunks * C].view(B, num_chunks, C, HKV, D)
        sal_c = sal[:, : num_chunks * C].view(B, num_chunks, C)
        w = sal_c.softmax(dim=-1)
        k_gist = self.knorm((w[..., None, None] * kc).sum(dim=2)).float()
        v_gist = (w[..., None, None] * vc).sum(dim=2)

        b_idx = torch.arange(B, device=u.device)[:, None, None]
        out_blocks = [u.new_zeros(B, C, u.shape[-1])]
        for start in range(C, T, self.Q_BLOCK):
            end = min(start + self.Q_BLOCK, T)
            Q = end - start
            ct = torch.arange(start, end, device=u.device) // C  # [Q], values in 1..num_chunks
            max_c = int(ct[-1].item())
            M = min(self.topk, max_c)

            qbg = q[:, start:end].view(B, Q, HKV, G, D)
            kg = k_gist[:, :max_c]
            vg = v_gist[:, :max_c]

            gist_logit = (torch.einsum("bqkgd,bckd->bqkgc", qbg, kg) * scale).reshape(B, Q, H, max_c)
            valid_c = torch.arange(max_c, device=u.device)[None, :] < ct[:, None]  # [Q, max_c]

            coarse = gist_logit.mean(dim=2).masked_fill(~valid_c[None, :, :], -torch.inf)
            _, top_idx = coarse.topk(M, dim=-1)  # [B, Q, M]
            top_valid = top_idx < ct[None, :, None]
            safe_top_idx = torch.where(top_valid, top_idx, torch.zeros_like(top_idx))

            k_fine = kc[b_idx, safe_top_idx].reshape(B, Q, M * C, HKV, D)
            v_fine = vc[b_idx, safe_top_idx].reshape(B, Q, M * C, HKV, D)
            fine_logit = (torch.einsum("bqkgd,bqmkd->bqkgm", qbg, k_fine) * scale).reshape(B, Q, H, M * C)
            fine_valid = top_valid[..., None].expand(B, Q, M, C).reshape(B, Q, 1, M * C)
            fine_logit = fine_logit.masked_fill(~fine_valid, -torch.inf)

            null_logit = self.null_bias[None, None, :, None].expand(B, Q, H, 1)
            gist_slot_logit = (gist_logit + self.gist_bias[None, None, :, None]).masked_fill(
                ~valid_c[None, :, None, :], -torch.inf
            )
            probs = torch.cat((null_logit, gist_slot_logit, fine_logit), dim=-1).softmax(dim=-1)
            p_gist = probs[..., 1 : 1 + max_c].view(B, Q, HKV, G, max_c)
            p_fine = probs[..., 1 + max_c :].view(B, Q, HKV, G, M * C)

            o_gist = torch.einsum("bqkgc,bckd->bqkgd", p_gist, vg)
            o_fine = torch.einsum("bqkgm,bqmkd->bqkgd", p_fine, v_fine)
            out_blocks.append(self.out((o_gist + o_fine).reshape(B, Q, H * D).to(u.dtype)))
        return torch.cat(out_blocks, dim=1)

    def init_state(self, batch, device):
        return VaultState(
            k_chunks=torch.zeros(batch, 0, self.chunk, self.kv_heads, self.dim, device=device),
            v_chunks=torch.zeros(batch, 0, self.chunk, self.kv_heads, self.dim, device=device),
            k_gists=torch.zeros(batch, 0, self.kv_heads, self.dim, device=device),
            v_gists=torch.zeros(batch, 0, self.kv_heads, self.dim, device=device),
            cur_k=[],
            cur_v=[],
            cur_sal=[],
        )

    def step(self, u, st):
        B = u.shape[0]
        q, k, v, sal = self._project(u)
        N = st.k_gists.shape[1]
        if N == 0:
            out = u.new_zeros(u.shape)
        else:
            C = self.chunk
            H, HKV, G, D = self.heads, self.kv_heads, self.group, self.dim
            scale = self.dim**-0.5
            M = min(self.topk, N)
            qg = q.view(B, HKV, G, D)

            gist_logit = (torch.einsum("bkgd,bckd->bkgc", qg, st.k_gists) * scale).reshape(B, H, N)
            coarse = gist_logit.mean(dim=1)
            _, top_idx = coarse.topk(M, dim=-1)  # [B, M]

            b_idx = torch.arange(B, device=u.device)[:, None]
            k_fine = st.k_chunks[b_idx, top_idx].reshape(B, M * C, HKV, D)
            v_fine = st.v_chunks[b_idx, top_idx].reshape(B, M * C, HKV, D)
            fine_logit = (torch.einsum("bkgd,bmkd->bkgm", qg, k_fine) * scale).reshape(B, H, M * C)

            null_logit = self.null_bias[None, :, None].expand(B, H, 1)
            gist_slot_logit = gist_logit + self.gist_bias[None, :, None]
            probs = torch.cat((null_logit, gist_slot_logit, fine_logit), dim=-1).softmax(dim=-1)
            p_gist = probs[..., 1 : 1 + N].view(B, HKV, G, N)
            p_fine = probs[..., 1 + N :].view(B, HKV, G, M * C)

            o_gist = torch.einsum("bkgc,bckd->bkgd", p_gist, st.v_gists)
            o_fine = torch.einsum("bkgm,bmkd->bkgd", p_fine, v_fine)
            out = self.out((o_gist + o_fine).reshape(B, H * D).to(u.dtype))

        st.cur_k.append(k)
        st.cur_v.append(v)
        st.cur_sal.append(sal)
        if len(st.cur_k) == self.chunk:
            kc = torch.stack(st.cur_k, dim=1)
            vc = torch.stack(st.cur_v, dim=1)
            sc = torch.stack(st.cur_sal, dim=1)
            w = sc.softmax(dim=-1)
            kg = self.knorm((w[..., None, None] * kc).sum(dim=1)).float()
            vg = (w[..., None, None] * vc).sum(dim=1)
            st.k_chunks = torch.cat((st.k_chunks, kc[:, None]), dim=1)
            st.v_chunks = torch.cat((st.v_chunks, vc[:, None]), dim=1)
            st.k_gists = torch.cat((st.k_gists, kg[:, None]), dim=1)
            st.v_gists = torch.cat((st.v_gists, vg[:, None]), dim=1)
            st.cur_k.clear()
            st.cur_v.clear()
            st.cur_sal.clear()
        return out


@torch.no_grad()
def find_matches(ids, orders, matches, base, cap):
    """Positions s of the most recent equal n-grams earlier in the same document, -1 where missing.

    ids [B, T] int64; returns [B, T, len(orders) * matches], slot = matches * order_index + r.
    A row without BOS counts as one document starting at position 0.
    """
    ids = ids.long()
    T = ids.shape[1]
    pos = torch.arange(T, device=ids.device)
    doc = torch.cummax(torch.where(ids == BOS, pos, 0), 1).values
    slots = []
    for n in orders:
        code = sum(F.pad(ids, (i, 0))[:, :T] * base**i for i in range(n))
        code = torch.where(pos - n + 1 >= doc, code, -1)
        sorted_code, order = code.sort(dim=1, stable=True)
        same = (sorted_code[:, 1:] == sorted_code[:, :-1]) & (sorted_code[:, 1:] >= 0)
        previous = torch.full_like(ids, -1).scatter_(1, order[:, 1:], torch.where(same, order[:, :-1], -1))
        match = previous
        for _ in range(matches):
            slots.append(torch.where((match >= doc) & (match > pos - cap), match, -1))
            match = torch.where(match >= 0, previous.gather(1, match.clamp(min=0)), -1)
    return torch.stack(slots, -1)


class Recall(nn.Module):
    """Echo: attention over the values that followed earlier occurrences of the current n-grams."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.heads, self.dim = c.echo_heads, c.echo_dim
        inner = self.heads * self.dim
        self.w_eq, self.w_ek, self.w_ev = (nn.Linear(c.width, inner, bias=False) for _ in range(3))
        self.w_eo = nn.Linear(inner, c.width, bias=False)
        self.norm_q = nn.RMSNorm(self.dim, eps=1e-5)
        self.norm_k = nn.RMSNorm(self.dim, eps=1e-5)
        self.slot_bias = nn.Parameter(torch.zeros(self.heads, len(c.orders) * c.matches))
        self.dist_bias = nn.Parameter(torch.zeros(self.heads, c.buckets))
        self.null_bias = nn.Parameter(torch.zeros(self.heads))

    def project(self, u):
        shape = u.shape[:-1] + (self.heads, self.dim)
        qe = self.norm_q(self.w_eq(u).reshape(shape)).float()
        ke = self.norm_k(self.w_ek(u).reshape(shape)).float()
        return qe, ke, self.w_ev(u).reshape(shape).float()

    def forward(self, u, matches):
        B, T, _ = u.shape
        qe, ke, ve = self.project(u)
        valid = matches >= 0
        row = torch.arange(B, device=u.device)[:, None, None]
        pos = torch.arange(T, device=u.device)[None, :, None]
        key = ke[row, matches.clamp(min=0)]
        value = ve[row, matches + 1]
        bucket = ((pos - matches)[..., None] >= 2 ** torch.arange(1, self.c.buckets, device=u.device)).sum(-1)
        logit = (qe[:, :, None] * key).sum(-1) * self.dim**-0.5 + self.slot_bias.T + self.dist_bias.T[bucket]
        logit = torch.cat((self.null_bias.expand(B, T, 1, -1), logit.masked_fill(~valid[..., None], -torch.inf)), 2)
        a = logit.softmax(2)
        o = (a[:, :, 1:, :, None] * value).sum(2)
        return self.w_eo(o.flatten(2))

    def step(self, u, memories, tokens):
        qe, ke, ve = self.project(u)
        c = self.c
        base = c.vocab
        out = []
        for b, mem in enumerate(memories):
            t = len(mem.tokens)
            mem.tokens.append(int(tokens[b]))
            if mem.tokens[t] == BOS:
                mem.doc = t
            mem.ke.append(ke[b])
            mem.ve.append(ve[b])
            found = []
            for oi, n in enumerate(c.orders):
                if t - n + 1 < mem.doc:
                    continue
                history = mem.index[oi].setdefault(sum(mem.tokens[t - i] * base**i for i in range(n)), [])
                for r, s in enumerate(reversed(history)):
                    if r == c.matches or s < mem.doc or t - s >= c.echo_cap:
                        break
                    found.append((oi * c.matches + r, s))
                history.append(t)
            logits = [self.null_bias]
            for slot, s in found:
                bucket = min((t - s).bit_length() - 1, c.buckets - 1)
                logits.append((qe[b] * mem.ke[s]).sum(-1) * self.dim**-0.5 + self.slot_bias[:, slot] + self.dist_bias[:, bucket])
            a = torch.stack(logits).softmax(0)
            o = sum((a[i + 1][:, None] * mem.ve[s + 1] for i, (_, s) in enumerate(found)), torch.zeros_like(qe[b]))
            mem.attention = {
                "slots": {slot: (s + 1, a[i + 1].tolist()) for i, (slot, s) in enumerate(found)},
                "null": a[0].tolist(),
            }
            out.append(self.w_eo(o.flatten()))
        return torch.stack(out)

    def init_state(self, batch):
        return [EchoMemory(self.c.orders) for _ in range(batch)]


class LoRABank(nn.Module):
    """Multi-LoRA adapter bank on SwiGLU FFN: exact sum_k w_k * B_k(A_k(x)) * scale."""

    def __init__(self, c):
        super().__init__()
        self.adapters = c.lora_adapters
        self.rank = c.lora_rank
        self.scale = c.lora_alpha / c.lora_rank
        self.up_A = nn.Parameter(torch.empty(self.adapters, self.rank, c.width))
        self.up_B = nn.Parameter(torch.zeros(self.adapters, 2 * c.ffn, self.rank))
        self.down_A = nn.Parameter(torch.empty(self.adapters, self.rank, c.ffn))
        self.down_B = nn.Parameter(torch.zeros(self.adapters, c.width, self.rank))
        with torch.no_grad():
            up_bound = math.sqrt(3.0 / c.width)
            down_bound = math.sqrt(3.0 / c.ffn)
            self.up_A.uniform_(-up_bound, up_bound)
            self.down_A.uniform_(-down_bound, down_bound)

    def prepare_weights(self, lora_weights, x):
        """Normalize [K], [B, K], or [B, T, K] weights to broadcast with x [..., d]; None if skipped."""
        if lora_weights is None:
            return None
        w = torch.as_tensor(lora_weights, device=x.device, dtype=x.dtype)
        if w.shape[-1] != self.adapters:
            raise ValueError(f"lora_weights last dim {w.shape[-1]} must match lora_adapters {self.adapters}")
        if not w.requires_grad and not w.any():
            return None
        if x.ndim == 3:
            if w.ndim == 1:
                return w[None, None, :]
            if w.ndim == 2:
                if w.shape[0] != x.shape[0]:
                    raise ValueError(f"lora_weights batch {w.shape[0]} != x batch {x.shape[0]}")
                return w[:, None, :]
            if w.ndim == 3:
                if w.shape[:2] != x.shape[:2]:
                    raise ValueError(f"lora_weights shape {tuple(w.shape[:2])} != x shape {tuple(x.shape[:2])}")
                return w
        elif x.ndim == 2:
            if w.ndim == 1:
                return w[None, :]
            if w.ndim == 2:
                if w.shape[0] != x.shape[0]:
                    raise ValueError(f"lora_weights batch {w.shape[0]} != x batch {x.shape[0]}")
                return w
        raise ValueError(f"unsupported lora_weights shape {tuple(w.shape)} for input shape {tuple(x.shape)}")

    @staticmethod
    def _project(x, A, B, w, scale):
        # Exact sum_k w_k * B_k(A_k(x)) * scale = sum_k B_k((w_k * scale) * A_k(x))
        h = torch.einsum("...i,kri->...kr", x, A.to(x.dtype))
        h = h * (w[..., None] * scale)
        return torch.einsum("...kr,kor->...o", h, B.to(x.dtype))

    def up(self, u, w):
        return self._project(u, self.up_A, self.up_B, w, self.scale)

    def down(self, h, w):
        return self._project(h, self.down_A, self.down_B, w, self.scale)


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w_gate = nn.Linear(c.width, c.ffn, bias=False)
        self.w_up = nn.Linear(c.width, c.ffn, bias=False)
        self.w_down = nn.Linear(c.ffn, c.width, bias=False)
        self.lora = LoRABank(c) if c.lora_adapters > 0 else None

    @property
    def lora_up_A(self):
        return None if self.lora is None else self.lora.up_A

    @property
    def lora_up_B(self):
        return None if self.lora is None else self.lora.up_B

    @property
    def lora_down_A(self):
        return None if self.lora is None else self.lora.down_A

    @property
    def lora_down_B(self):
        return None if self.lora is None else self.lora.down_B

    def forward(self, u, lora_weights=None, hidden_gate=None):
        """hidden_gate [..., ffn]: Helm's multiplicative gate on the hidden units, applied before the down projection."""
        gate = self.w_gate(u)
        up = self.w_up(u)
        if self.lora is not None and lora_weights is not None:
            w = self.lora.prepare_weights(lora_weights, u)
            if w is not None:
                d_gate, d_up = self.lora.up(u, w).chunk(2, dim=-1)
                hidden = F.silu(gate + d_gate) * (up + d_up)
                if hidden_gate is not None:
                    hidden = hidden * hidden_gate
                return self.w_down(hidden) + self.lora.down(hidden, w)
        hidden = F.silu(gate) * up
        if hidden_gate is not None:
            hidden = hidden * hidden_gate
        return self.w_down(hidden)


class Block(nn.Module):
    def __init__(self, c, kind, echo, vault=False):
        super().__init__()
        self.norm1 = nn.RMSNorm(c.width, eps=1e-5)
        self.mixer = GatedDelta(c) if kind == "G" else WindowAttention(c)
        self.vault_norm = nn.RMSNorm(c.width, eps=1e-5) if vault else None
        self.vault = VaultMemory(c) if vault else None
        self.norm_e = nn.RMSNorm(c.width, eps=1e-5) if echo else None
        self.recall = Recall(c) if echo else None
        self.norm2 = nn.RMSNorm(c.width, eps=1e-5)
        self.ffn = SwiGLU(c)

    def forward(self, x, matches, fast, lora_weights=None, hidden_gate=None):
        x = x + self.mixer(self.norm1(x), fast)
        if self.vault is not None:
            x = x + self.vault(self.vault_norm(x))
        if self.recall is not None:
            x = x + self.recall(self.norm_e(x), matches)
        return x + self.ffn(self.norm2(x), lora_weights, hidden_gate)

    def init_state(self, batch, device):
        st = {
            "mixer": self.mixer.init_state(batch, device),
            "recall": self.recall.init_state(batch) if self.recall is not None else None,
        }
        if self.vault is not None:
            st["vault"] = self.vault.init_state(batch, device)
        return st

    def step(self, x, st, tokens, position, lora_weights=None, hidden_gate=None):
        x = x + self.mixer.step(self.norm1(x), st["mixer"], position)
        if self.vault is not None:
            x = x + self.vault.step(self.vault_norm(x), st["vault"])
        if self.recall is not None:
            x = x + self.recall.step(self.norm_e(x), st["recall"], tokens)
        return x + self.ffn(self.norm2(x), lora_weights, hidden_gate)


def last_position(flag):
    """[B, T] bool -> index of the latest True at or before each position, -1 where none."""
    pos = torch.arange(flag.shape[1], device=flag.device)
    return torch.cummax(torch.where(flag, pos, -1), 1).values


def turn_mean(h, ids):
    """Running mean of h [B, T, d] over the current user message: tokens after the last USER, ASSISTANT excluded, this token included.

    At an ASSISTANT position that is exactly the spec's mean over u < s < a. Zero when the span is empty or no USER came before.
    The cumulative sum runs in float64, so rows of 8192 tokens stay exact.
    """
    user = ids == USER
    start = last_position(user)
    take = (start >= 0) & ~user & (ids != ASSISTANT)
    total = torch.cumsum(h.double() * take[..., None], 1)
    count = torch.cumsum(take.long(), 1)
    base = start.clamp(min=0)
    total = total - total.gather(1, base[..., None].expand(-1, -1, h.shape[-1]))
    count = count - count.gather(1, base)
    return (total / count.clamp(min=1)[..., None]).float()


def force_table(force, classes, batch, device):
    """{head: class | per-row sequence (None or -1 = keep)} -> {head: (row mask [B] bool, class [B] long)}."""
    table = {}
    for name, value in (force or {}).items():
        if name not in classes:
            raise ValueError(f"force names unknown head {name!r}; heads are {list(classes)}")
        rows = torch.as_tensor([-1 if v is None else v for v in value] if isinstance(value, (list, tuple)) else value, device=device)
        rows = rows.long().expand(batch) if rows.ndim == 0 else rows.long()
        if rows.shape != (batch,):
            raise ValueError(f"force[{name!r}] must be one class or {batch} entries, got shape {tuple(rows.shape)}")
        if (rows >= classes[name]).any() or (rows < -1).any():
            raise ValueError(f"force[{name!r}] outside 0..{classes[name] - 1}")
        table[name] = (rows >= 0, rows.clamp(min=0))
    return table


class Plan(nn.Module):
    """Reads the residual stream at each ASSISTANT token and steers the layers above it (work/v7/spec.md)."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.classes = dict(zip(PLAN_HEADS, c.plan_heads))
        self.norm_a = nn.RMSNorm(c.width, eps=1e-5)
        self.norm_m = nn.RMSNorm(c.width, eps=1e-5)
        self.trunk = nn.Linear(2 * c.width, c.plan_width, bias=False)
        for name, classes in self.classes.items():
            setattr(self, name, nn.Linear(c.plan_width, classes))
        self.steer = nn.ModuleDict(
            {str(layer): nn.Linear(c.plan_classes, c.width, bias=False) for layer in range(c.plan_layer + 1, c.layers)}
        )
        if c.plan_pick:
            self.pick_norm = nn.RMSNorm(c.width, eps=1e-5)
            self.pick = nn.Linear(c.width, c.plan_pick)

    def couplings(self):
        """The linear maps from the register into the stream, zero at initialisation."""
        return list(self.steer.values())

    def logits(self, h, m):
        """Head logits {name: [..., K]} from the residual h and the turn mean m, both [..., width]."""
        z = F.silu(self.trunk(torch.cat((self.norm_a(h.float()), self.norm_m(m.float())), -1)))
        return {name: getattr(self, name)(z).float() for name in PLAN_HEADS}

    def pick_logits(self, h):
        """Slot class logits [..., plan_pick] of every token from its residual h [..., width]."""
        return self.pick(self.pick_norm(h.float())).float()

    def distribution(self, logits, replace):
        """(own [..., P], register [..., P]): the model's softmaxes, and the same with replaced segments one-hot.

        replace: {head: (mask [...] bool, class [...] long)}.
        """
        own, register = [], []
        for name, classes in self.classes.items():
            p = logits[name].softmax(-1)
            own.append(p)
            if name in replace:
                mask, cls = replace[name]
                p = torch.where(mask[..., None], F.one_hot(cls, classes).to(p.dtype), p)
            register.append(p)
        return torch.cat(own, -1), torch.cat(register, -1)

    def forward(self, h, ids, labels=None, gold_mix=0.0, force=None):
        """Parallel pass: (head logits at every position, plus "pick" logits when there is a Pick head; register [B, T, P] to steer with, detached)."""
        B, T = ids.shape
        asst = ids == ASSISTANT
        logits = self.logits(h, turn_mean(h, ids))
        if self.c.plan_pick:
            logits["pick"] = self.pick_logits(h)
        replace = {}
        if gold_mix > 0:
            if labels is None or labels.shape != (B, T, len(PLAN_HEADS)):
                raise ValueError(f"gold_mix needs plan_labels of shape {(B, T, len(PLAN_HEADS))}")
            labels = labels.long().to(ids.device)
            draw = torch.rand(B, T, device=ids.device) < gold_mix  # one draw per reply, shared by format and length
            for k in (PLAN_HEADS.index("format"), PLAN_HEADS.index("length")):
                name = PLAN_HEADS[k]
                labelled = asst & draw & (labels[..., k] != NO_LABEL)
                if (labelled & (labels[..., k] >= self.classes[name])).any():
                    raise ValueError(f"plan_labels hold a {name} class outside 0..{self.classes[name] - 1}")
                replace[name] = (labelled, labels[..., k].clamp(max=self.classes[name] - 1))
        for name, (rows, cls) in force_table(force, self.classes, B, ids.device).items():
            replace[name] = (asst & rows[:, None], cls[:, None].expand(B, T))
        _, register = self.distribution(logits, replace)
        # r_t = p(a) from the last ASSISTANT a <= t, until an END token after a
        a, e = last_position(asst), last_position(ids == END)
        held = register.detach().gather(1, a.clamp(min=0)[..., None].expand(-1, -1, register.shape[-1]))
        return logits, torch.where((a > e)[..., None], held, torch.zeros_like(held))

    def init_state(self, batch, device):
        return {
            "sum": torch.zeros(batch, self.c.width, dtype=torch.float64, device=device),
            "count": torch.full((batch,), -1, dtype=torch.long, device=device),  # -1: no USER seen yet
            "own": torch.zeros(batch, self.c.plan_classes, device=device),
            "p": torch.zeros(batch, self.c.plan_classes, device=device),
            "active": torch.zeros(batch, dtype=torch.bool, device=device),
            "pick": torch.zeros(batch, self.c.plan_pick, device=device),  # pick logits of the last processed token
        }

    def step(self, h, tokens, st, force=None):
        """One token per row: update the turn mean and register in st, return the register r [B, P] to steer with."""
        user, asst, end = tokens == USER, tokens == ASSISTANT, tokens == END
        count = st["count"]
        mean = torch.where((count > 0)[:, None], st["sum"] / count.clamp(min=1)[:, None], 0.0)
        own, register = self.distribution(
            self.logits(h, mean), force_table(force, self.classes, tokens.shape[0], tokens.device)
        )
        take = (count >= 0) & ~user & ~asst
        st["sum"] = torch.where(user[:, None], 0.0, st["sum"] + take[:, None] * h.double())
        st["count"] = torch.where(user, 0, count + take)
        st["own"] = torch.where(asst[:, None], own, st["own"])
        st["p"] = torch.where(asst[:, None], register, st["p"])
        st["active"] = (st["active"] | asst) & ~end
        if self.c.plan_pick:
            st["pick"] = self.pick_logits(h)
        return torch.where(st["active"][:, None], st["p"], 0.0)

    def read(self, st):
        """Per row: None before the first ASSISTANT token, else the model's own probabilities and the register, per head."""
        edges = torch.tensor(self.c.plan_heads).cumsum(0).tolist()
        split = lambda p: {name: p[a:b].tolist() for name, a, b in zip(PLAN_HEADS, [0] + edges, edges)}
        return [
            None if not own.any() else {"own": split(own), "register": split(p), "active": bool(active)}
            for own, p, active in zip(st["own"], st["p"], st["active"])
        ]


class Sense(nn.Module):
    """Language and a meaning vector from the tied embedding alone; no layer runs."""

    def __init__(self, c, embed):
        super().__init__()
        self.c = c
        self._tied = [embed]  # a list keeps the shared embedding out of this module's own parameters
        self.salience = nn.Parameter(torch.full((c.vocab,), SALIENCE_INIT))
        self.project = nn.Linear(c.width, c.sense_width, bias=False)
        self.lang = nn.Linear(c.width, 2)

    def forward(self, rows):
        """rows: list of token-id lists -> (meaning [n, sense_width] unit vectors, lang [n, 2] probabilities, en then tr)."""
        c = self.c
        kept = [[int(t) for t in row if t >= SENSE_MIN_ID][: c.sense_tokens] for row in rows]
        if any(not 0 <= t < c.vocab for row in kept for t in row):
            raise ValueError(f"token ids must be below the vocabulary size {c.vocab}")
        embed = self._tied[0].weight.detach()  # trained separately on a frozen embedding
        ids = torch.zeros(len(kept), max(map(len, kept), default=0), dtype=torch.long, device=embed.device)
        for i, row in enumerate(kept):
            ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        count = torch.tensor([len(row) for row in kept], device=embed.device)
        valid = torch.arange(ids.shape[1], device=embed.device) < count[:, None]
        e = embed[ids].float()
        a = F.softplus(self.salience[ids]) * valid
        pooled = (a[..., None] * e).sum(1) / a.sum(1, keepdim=True).clamp(min=1e-30)
        meaning = unit(self.project(pooled))
        mean = (e * valid[..., None]).sum(1) / count.clamp(min=1)[:, None]
        lang = self.lang(mean).softmax(-1)
        empty = (count == 0)[:, None]
        return torch.where(empty, 0.0, meaning), torch.where(empty, 0.5, lang)


DEFAULT_LORA_NAMES = ("general", "reason", "memory", "turkish")


def route_lora(plan_probs, sense_lang=None, *, lora_names=None, lora_adapters=None, plan_heads=None, general_floor=0.20):
    """Deterministic differentiable router from Plan + Sense probabilities to [..., K] LoRA weights.

    Enforces general weight >= general_floor (default 0.20), top-2 sparsity (general + top-1 specialist), and sum == 1.
    plan_probs may be a flat register tensor [..., sum(plan_heads)], a dict {head: Tensor[..., C_h]}, or None.
    sense_lang may be [..., 2] (en, tr probabilities) or [...] (Turkish probability), or None.
    """
    if lora_names:
        names = tuple(lora_names)
        K = len(names)
        if lora_adapters is not None and lora_adapters != K:
            raise ValueError(f"lora_names length {K} != lora_adapters {lora_adapters}")
    elif lora_adapters is not None:
        K = int(lora_adapters)
        if K < 1:
            raise ValueError("lora_adapters must be >= 1 to route LoRA weights")
        names = tuple(DEFAULT_LORA_NAMES[i] if i < len(DEFAULT_LORA_NAMES) else f"adapter_{i}" for i in range(K))
    else:
        names = DEFAULT_LORA_NAMES
        K = len(names)

    probs = {}
    ref = None
    if isinstance(plan_probs, dict):
        for head, val in plan_probs.items():
            t = torch.as_tensor(val)
            probs[head] = t
            if ref is None:
                ref = t
    elif plan_probs is not None:
        flat = torch.as_tensor(plan_probs)
        ref = flat
        heads = plan_heads or Config().plan_heads
        if flat.shape[-1] != sum(heads):
            raise ValueError(f"plan_probs last dim {flat.shape[-1]} != sum(plan_heads) {sum(heads)}")
        probs = dict(zip(PLAN_HEADS, flat.split(heads, dim=-1)))

    if ref is not None:
        batch_shape, device, dtype = ref.shape[:-1], ref.device, ref.dtype if ref.is_floating_point() else torch.float32
    elif sense_lang is not None:
        sl = torch.as_tensor(sense_lang)
        device, dtype = sl.device, sl.dtype if sl.is_floating_point() else torch.float32
        batch_shape = sl.shape[:-1] if sl.ndim >= 2 and sl.shape[-1] == 2 else sl.shape
    else:
        raise ValueError("route_lora requires plan_probs or sense_lang")

    if K == 1:
        return torch.ones(*batch_shape, 1, device=device, dtype=dtype)

    zeros = torch.zeros(batch_shape, device=device, dtype=dtype)

    def pick(head, indices):
        if head not in probs:
            return zeros
        t = probs[head].to(device=device, dtype=dtype)
        valid = [i for i in indices if i < t.shape[-1]]
        return t[..., valid].sum(dim=-1) if valid else zeros

    p_tr = None
    if sense_lang is not None:
        sl = torch.as_tensor(sense_lang, device=device, dtype=dtype)
        p_tr = sl[..., 1] if (sl.ndim == len(batch_shape) + 1 and sl.shape[-1] == 2) else sl
        while p_tr.ndim < len(batch_shape):
            p_tr = p_tr.unsqueeze(-1)
        p_tr = p_tr.expand(batch_shape)

    score_map = {
        "general": pick("intent", (0, 1, 2, 7, 8, 9, 11)),
        "reason": 0.50 * pick("intent", (3, 4, 5, 6)) + 0.30 * pick("decision", (1, 8)) + 0.20 * pick("format", (2, 4)),
        "memory": 0.50 * pick("intent", (10,)) + 0.50 * pick("decision", (2,)),
        "turkish": (0.85 * p_tr + 0.15 * pick("decision", (5,))) if p_tr is not None else pick("decision", (5,)),
    }

    general_idx = names.index("general") if "general" in names else 0
    s_gen = score_map.get(names[general_idx], zeros).clamp(min=0.0)
    spec_indices = [i for i in range(K) if i != general_idx]
    spec_scores = torch.stack([score_map.get(names[i], zeros).clamp(min=0.0) for i in spec_indices], dim=-1)

    best_val, best_pos = spec_scores.max(dim=-1)
    idx_table = torch.tensor(spec_indices, device=device, dtype=torch.long)
    best_full = idx_table[best_pos]

    denom = s_gen + best_val
    w_gen_raw = torch.where(denom > 1e-8, s_gen / denom.clamp(min=1e-8), torch.ones_like(denom))
    w_gen = general_floor + (1.0 - general_floor) * w_gen_raw
    w_best = 1.0 - w_gen

    gen_onehot = F.one_hot(torch.full(batch_shape, general_idx, device=device, dtype=torch.long), K).to(dtype)
    best_onehot = F.one_hot(best_full, K).to(dtype)
    return gen_onehot * w_gen[..., None] + best_onehot * w_best[..., None]


class _RouteLoraDescriptor:
    def __get__(self, obj, objtype=None):
        if obj is None:
            return route_lora

        def bound(plan_probs, sense_lang=None, **kwargs):
            kwargs.setdefault("lora_names", obj.c.lora_names)
            kwargs.setdefault("lora_adapters", obj.c.lora_adapters)
            kwargs.setdefault("plan_heads", obj.c.plan_heads)
            return route_lora(plan_probs, sense_lang, **kwargs)

        return bound


class Model(nn.Module):
    route_lora = _RouteLoraDescriptor()

    def __init__(self, c=Config()):
        super().__init__()
        self.c = c
        self.fast = True
        self.embed = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(
            Block(c, kind, i in c.echo_layers, i in c.vault_layers) for i, kind in enumerate(c.kinds)
        )
        self.norm = nn.RMSNorm(c.width, eps=1e-5)
        nn.init.normal_(self.embed.weight, std=0.02)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if name.endswith("vault.out"):
                    nn.init.zeros_(m.weight)
                else:
                    residual = name.endswith(("w_o", "w_eo", "w_down"))
                    nn.init.normal_(m.weight, std=0.02 / math.sqrt(2 * c.layers) if residual else 0.02)
        # built after the 0.6 initialisation so that it draws the same numbers as Franok 0.6
        self.plan = Plan(c) if c.plan_layer >= 0 and not c.helm else None
        if c.helm:
            from franok.helm import Helm  # franok.helm builds on this module's helpers

            self.helm = Helm(c)
        else:
            self.helm = None
        self.sense = Sense(c, self.embed) if c.sense_width else None
        for module in (self.circuit, self.sense):
            for m in module.modules() if module is not None else ():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        if self.circuit is not None:
            for coupling in self.circuit.couplings():
                nn.init.zeros_(coupling.weight)

    @property
    def circuit(self):
        """The decision circuit that steers the upper blocks: Helm, Plan, or None."""
        return self.helm if self.helm is not None else self.plan

    @property
    def split(self):
        """Blocks run before the Plan or Helm reads the stream: those up to and including plan_layer."""
        return self.c.plan_layer + 1 if self.circuit is not None else len(self.blocks)

    def lower(self, ids, lora_weights=None):
        """Embedding and the blocks up to the Plan layer: (x, matches, fast), the input of upper()."""
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("expected a nonempty [batch, time] tensor of token ids")
        c = self.c
        matches = find_matches(ids, c.orders, c.matches, c.vocab, c.echo_cap) if c.echo_layers else None
        x = self.embed(ids)
        fast = self.fast and ids.is_cuda
        for block in self.blocks[: self.split]:
            x = block(x, matches, fast, lora_weights)
        return x, matches, fast

    def upper(self, x, ids, matches, fast, plan_labels=None, gold_mix=0.0, return_plan=False, force=None, steering=True, lora_weights=None):
        """Plan or Helm and the steered blocks above it, then the logits (and the head logits [B, T, K] per head if return_plan)."""
        circuit, heads = self.circuit, None
        if circuit is None:
            if return_plan or force or gold_mix or plan_labels is not None:
                raise ValueError("this model has no Plan circuit (plan_layer = -1)")
            register = None
        else:
            heads, register = circuit(x, ids, plan_labels, gold_mix, force)
            register = register if steering else None
        for i in range(self.split, len(self.blocks)):
            extra = {}  # keyword only when set: checkpoint_blocks (training/eighth) wraps Block.forward with a fixed positional signature
            if register is not None:
                x = x + circuit.steer[str(i)](register)
                if self.helm is not None and self.helm.gate:
                    extra["hidden_gate"] = self.helm.hidden_gate(i, register)
            x = self.blocks[i](x, matches, fast, lora_weights, **extra)
        logits = F.linear(self.norm(x), self.embed.weight)
        return (logits, heads) if return_plan else logits

    def forward(self, ids, plan_labels=None, gold_mix=0.0, return_plan=False, force=None, steering=True, lora_weights=None):
        """ids [B, T] -> logits [B, T, vocab].

        plan_labels [B, T, 5] (intent, decision, format, length, tone; 255 = none) and gold_mix: with that probability per reply the
        format and length segments of the register are the labelled one-hot classes. force {head: class or per-row list} sets a
        head's register segment at every ASSISTANT token. return_plan also returns the head logits {head: [B, T, K]} and "pick" [B, T, plan_pick]; only the
        ASSISTANT positions are part of the contract. steering=False leaves the register out: the 0.6 network above the Plan.
        lora_weights [K], [B, K], or [B, T, K] activates the Multi-LoRA FFN bank when lora_adapters > 0.

        With Helm (config.helm) plan_labels is [B, T, 8]: the seven turn heads, then the mode of the next token; return_plan also holds
        "mode" [B, T, 4]; force may name "mode", which applies at every reply token. See franok/helm.py.
        """
        x, matches, fast = self.lower(ids, lora_weights)
        return self.upper(x, ids, matches, fast, plan_labels, gold_mix, return_plan, force, steering, lora_weights)

    def init_state(self, batch=1):
        device = self.embed.weight.device
        return State(
            0,
            [block.init_state(batch, device) for block in self.blocks],
            self.circuit.init_state(batch, device) if self.circuit is not None else None,
        )

    @torch.no_grad()
    def step(self, token_ids, state, force=None, lora_weights=None):
        """Decode one token per row: token_ids [B] -> logits [B, vocab]; state is updated in place.

        state.plan["pick"] [B, plan_pick] holds the Pick logits of the processed token.

        force {head: class or per-row list (None = keep)} overrides that head's register segment on rows whose token is ASSISTANT.
        """
        circuit = self.circuit
        if force and circuit is None:
            raise ValueError("this model has no Plan circuit (plan_layer = -1)")
        x = self.embed(token_ids)
        register = None
        for i, (block, st) in enumerate(zip(self.blocks, state.layers)):
            if circuit is not None and i == self.split:
                register = circuit.step(x, token_ids, state.plan, force)
            extra = {}
            if register is not None:
                x = x + circuit.steer[str(i)](register)
                if self.helm is not None and self.helm.gate:
                    extra["hidden_gate"] = self.helm.hidden_gate(i, register)
            x = block.step(x, st, token_ids, state.position, lora_weights, **extra)
        state.position += 1
        return F.linear(self.norm(x), self.embed.weight), state

    def read_plan(self, state):
        """Plan or Helm of the last ASSISTANT token per row: None, or {"own": {head: probabilities}, "register": {head: probabilities}, "active": bool}."""
        if self.circuit is None:
            raise ValueError("this model has no Plan circuit (plan_layer = -1)")
        return self.circuit.read(state.plan)

    def echo_attention(self, state):
        """Echo attention of the last step: {layer: [per row {"slots": {slot: (position, weights per head)}, "null": weights per head}]}."""
        return {
            i: [mem.attention for mem in st["recall"]]
            for i, st in enumerate(state.layers)
            if st["recall"] is not None
        }


Echo = Model


def _strip_wrapper_prefix(key):
    changed = True
    while changed:
        changed = False
        for prefix in ("_orig_mod.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def _is_v8_new_key(key):
    parts = key.split(".")
    if len(parts) >= 3 and parts[0] == "blocks":
        if parts[2] in ("vault", "vault_norm"):
            return True
        if len(parts) >= 4 and parts[2] == "ffn" and parts[3] == "lora":
            return True
    return False


def upgrade_v7_to_v8(state_dict, cfg_v8=None):
    """Warm-start a Franok 0.8 Model from a 0.6 or 0.7 state_dict, verifying all base/plan/sense weights load cleanly."""
    cfg_v8 = Config.v8() if cfg_v8 is None else cfg_v8
    clean = {_strip_wrapper_prefix(k): v for k, v in state_dict.items()}
    model = Model(cfg_v8)
    result = model.load_state_dict(clean, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"unexpected keys when upgrading to v8: {sorted(result.unexpected_keys)}")

    has_plan = any(k.startswith("plan.") for k in clean)
    has_sense = any(k.startswith("sense.") for k in clean)
    bad_missing = []
    for k in result.missing_keys:
        if _is_v8_new_key(k):
            continue
        if not has_plan and k.startswith("plan."):
            continue
        if not has_sense and k.startswith("sense."):
            continue
        bad_missing.append(k)
    if bad_missing:
        raise ValueError(f"missing base/plan/sense weights when upgrading to v8: {sorted(bad_missing)}")

    # Guarantee zero-init invariants on newly added residual modules
    missing_set = set(result.missing_keys)
    for idx, block in enumerate(model.blocks):
        if block.vault is not None and f"blocks.{idx}.vault.out.weight" in missing_set:
            nn.init.zeros_(block.vault.out.weight)
        if block.ffn.lora is not None:
            if f"blocks.{idx}.ffn.lora.up_B" in missing_set:
                nn.init.zeros_(block.ffn.lora.up_B)
            if f"blocks.{idx}.ffn.lora.down_B" in missing_set:
                nn.init.zeros_(block.ffn.lora.down_B)
    return model
