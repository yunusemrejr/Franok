"""Franok 0.6: gated-delta and sliding-window layers with exact n-gram recall."""

from dataclasses import asdict, dataclass, fields
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
except ImportError:
    chunk_gated_delta_rule = None

BOS = 1
CONV = 4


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

    def __post_init__(self):
        if len(self.kinds) != self.layers or set(self.kinds) - {"G", "S"}:
            raise ValueError(f"kinds {self.kinds!r} must be {self.layers} letters of G or S")
        if not set(self.echo_layers) <= set(range(self.layers)):
            raise ValueError(f"echo_layers {self.echo_layers} outside 0..{self.layers - 1}")
        if self.s_heads % self.s_kv_heads:
            raise ValueError("s_heads must be a multiple of s_kv_heads")
        if self.vocab ** max(self.orders) >= 2**63:
            raise ValueError("n-gram codes overflow int64")

    @classmethod
    def from_dict(cls, d):
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})

    def to_dict(self):
        return asdict(self)


@dataclass
class State:
    position: int
    layers: list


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


def window_mask(T, window, device):
    key = (T, window, device)
    if key not in _window_masks:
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
        if fast:
            o = flex(q, k, v, block_mask=window_mask(T, self.window, u.device), enable_gqa=True)
        else:
            i = torch.arange(T, device=u.device)
            allowed = (i[:, None] >= i) & (i[:, None] - i < self.window)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, enable_gqa=True)
        return self.w_o(o.transpose(1, 2).flatten(2))

    def init_state(self, batch, device):
        return {"k": torch.zeros(batch, 0, self.kv_heads, self.dim, device=device), "v": torch.zeros(batch, 0, self.kv_heads, self.dim, device=device)}

    def step(self, u, st, position):
        cos, sin = rope_table(torch.tensor([position], device=u.device), self.dim)
        q, k, v = self.project(u, cos, sin)
        st["k"] = torch.cat((st["k"], k[:, None]), 1)[:, -self.window :]
        st["v"] = torch.cat((st["v"], v[:, None]), 1)[:, -self.window :]
        q = q.unflatten(1, (self.kv_heads, -1))
        a = torch.einsum("bkgd,bnkd->bkgn", q, st["k"]).mul(self.dim**-0.5).softmax(-1)
        return self.w_o(torch.einsum("bkgn,bnkd->bkgd", a, st["v"]).flatten(1))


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


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w_gate = nn.Linear(c.width, c.ffn, bias=False)
        self.w_up = nn.Linear(c.width, c.ffn, bias=False)
        self.w_down = nn.Linear(c.ffn, c.width, bias=False)

    def forward(self, u):
        return self.w_down(F.silu(self.w_gate(u)) * self.w_up(u))


class Block(nn.Module):
    def __init__(self, c, kind, echo):
        super().__init__()
        self.norm1 = nn.RMSNorm(c.width, eps=1e-5)
        self.mixer = GatedDelta(c) if kind == "G" else WindowAttention(c)
        self.norm_e = nn.RMSNorm(c.width, eps=1e-5) if echo else None
        self.recall = Recall(c) if echo else None
        self.norm2 = nn.RMSNorm(c.width, eps=1e-5)
        self.ffn = SwiGLU(c)

    def forward(self, x, matches, fast):
        x = x + self.mixer(self.norm1(x), fast)
        if self.recall is not None:
            x = x + self.recall(self.norm_e(x), matches)
        return x + self.ffn(self.norm2(x))

    def init_state(self, batch, device):
        return {
            "mixer": self.mixer.init_state(batch, device),
            "recall": self.recall.init_state(batch) if self.recall is not None else None,
        }

    def step(self, x, st, tokens, position):
        x = x + self.mixer.step(self.norm1(x), st["mixer"], position)
        if self.recall is not None:
            x = x + self.recall.step(self.norm_e(x), st["recall"], tokens)
        return x + self.ffn(self.norm2(x))


class Model(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.c = c
        self.fast = True
        self.embed = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(Block(c, kind, i in c.echo_layers) for i, kind in enumerate(c.kinds))
        self.norm = nn.RMSNorm(c.width, eps=1e-5)
        nn.init.normal_(self.embed.weight, std=0.02)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                residual = name.endswith(("w_o", "w_eo", "w_down"))
                nn.init.normal_(m.weight, std=0.02 / math.sqrt(2 * c.layers) if residual else 0.02)

    def forward(self, ids):
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("expected a nonempty [batch, time] tensor of token ids")
        c = self.c
        matches = find_matches(ids, c.orders, c.matches, c.vocab, c.echo_cap) if c.echo_layers else None
        x = self.embed(ids)
        fast = self.fast and ids.is_cuda
        for block in self.blocks:
            x = block(x, matches, fast)
        return F.linear(self.norm(x), self.embed.weight)

    def init_state(self, batch=1):
        device = self.embed.weight.device
        return State(0, [block.init_state(batch, device) for block in self.blocks])

    @torch.no_grad()
    def step(self, token_ids, state):
        """Decode one token per row: token_ids [B] -> logits [B, vocab]; state is updated in place."""
        x = self.embed(token_ids)
        for block, st in zip(self.blocks, state.layers):
            x = block.step(x, st, token_ids, state.position)
        state.position += 1
        return F.linear(self.norm(x), self.embed.weight), state

    def echo_attention(self, state):
        """Echo attention of the last step: {layer: [per row {"slots": {slot: (position, weights per head)}, "null": weights per head}]}."""
        return {
            i: [mem.attention for mem in st["recall"]]
            for i, st in enumerate(state.layers)
            if st["recall"] is not None
        }
