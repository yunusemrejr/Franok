"""Franok 0.7: gated-delta and sliding-window layers with exact n-gram recall, plus the Plan and Sense circuits (work/v7/spec.md)."""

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

    @property
    def plan_classes(self):
        return sum(self.plan_heads)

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
        # built after the 0.6 initialisation so that it draws the same numbers as Franok 0.6
        self.plan = Plan(c) if c.plan_layer >= 0 else None
        self.sense = Sense(c, self.embed) if c.sense_width else None
        for module in (self.plan, self.sense):
            for m in module.modules() if module is not None else ():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        if self.plan is not None:
            for steer in self.plan.steer.values():
                nn.init.zeros_(steer.weight)

    @property
    def split(self):
        """Blocks run before the Plan reads the stream: those up to and including plan_layer."""
        return self.c.plan_layer + 1 if self.plan is not None else len(self.blocks)

    def lower(self, ids):
        """Embedding and the blocks up to the Plan layer: (x, matches, fast), the input of upper()."""
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("expected a nonempty [batch, time] tensor of token ids")
        c = self.c
        matches = find_matches(ids, c.orders, c.matches, c.vocab, c.echo_cap) if c.echo_layers else None
        x = self.embed(ids)
        fast = self.fast and ids.is_cuda
        for block in self.blocks[: self.split]:
            x = block(x, matches, fast)
        return x, matches, fast

    def upper(self, x, ids, matches, fast, plan_labels=None, gold_mix=0.0, return_plan=False, force=None, steering=True):
        """Plan and the steered blocks above it, then the logits (and the head logits [B, T, K] per head if return_plan)."""
        plan = None
        if self.plan is None:
            if return_plan or force or gold_mix or plan_labels is not None:
                raise ValueError("this model has no Plan circuit (plan_layer = -1)")
            register = None
        else:
            plan, register = self.plan(x, ids, plan_labels, gold_mix, force)
            register = register if steering else None
        for i in range(self.split, len(self.blocks)):
            if register is not None:
                x = x + self.plan.steer[str(i)](register)
            x = self.blocks[i](x, matches, fast)
        logits = F.linear(self.norm(x), self.embed.weight)
        return (logits, plan) if return_plan else logits

    def forward(self, ids, plan_labels=None, gold_mix=0.0, return_plan=False, force=None, steering=True):
        """ids [B, T] -> logits [B, T, vocab].

        plan_labels [B, T, 5] (intent, decision, format, length, tone; 255 = none) and gold_mix: with that probability per reply the
        format and length segments of the register are the labelled one-hot classes. force {head: class or per-row list} sets a
        head's register segment at every ASSISTANT token. return_plan also returns the head logits {head: [B, T, K]} and "pick" [B, T, plan_pick]; only the
        ASSISTANT positions are part of the contract. steering=False leaves the register out: the 0.6 network above the Plan.
        """
        x, matches, fast = self.lower(ids)
        return self.upper(x, ids, matches, fast, plan_labels, gold_mix, return_plan, force, steering)

    def init_state(self, batch=1):
        device = self.embed.weight.device
        return State(
            0,
            [block.init_state(batch, device) for block in self.blocks],
            self.plan.init_state(batch, device) if self.plan is not None else None,
        )

    @torch.no_grad()
    def step(self, token_ids, state, force=None):
        """Decode one token per row: token_ids [B] -> logits [B, vocab]; state is updated in place.

        state.plan["pick"] [B, plan_pick] holds the Pick logits of the processed token.

        force {head: class or per-row list (None = keep)} overrides that head's register segment on rows whose token is ASSISTANT.
        """
        if force and self.plan is None:
            raise ValueError("this model has no Plan circuit (plan_layer = -1)")
        x = self.embed(token_ids)
        register = None
        for i, (block, st) in enumerate(zip(self.blocks, state.layers)):
            if self.plan is not None and i == self.split:
                register = self.plan.step(x, token_ids, state.plan, force)
            if register is not None:
                x = x + self.plan.steer[str(i)](register)
            x = block.step(x, st, token_ids, state.position)
        state.position += 1
        return F.linear(self.norm(x), self.embed.weight), state

    def read_plan(self, state):
        """Plan of the last ASSISTANT token per row: None, or {"own": {head: probabilities}, "register": {head: probabilities}, "active": bool}."""
        if self.plan is None:
            raise ValueError("this model has no Plan circuit (plan_layer = -1)")
        return self.plan.read(state.plan)

    def echo_attention(self, state):
        """Echo attention of the last step: {layer: [per row {"slots": {slot: (position, weights per head)}, "null": weights per head}]}."""
        return {
            i: [mem.attention for mem in st["recall"]]
            for i, st in enumerate(state.layers)
            if st["recall"] is not None
        }
