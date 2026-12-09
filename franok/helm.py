"""Helm: the decision stream of Franok 2 (work/v2/PLAN.md), trained jointly with the backbone.

It reads the residual stream after block plan_layer and does three things.
- Turn heads, at each ASSISTANT token, from [RMSNorm(h_a); RMSNorm(mean of the user message)] through a SiLU trunk:
  intent, decision, format, length, tone (the 0.7 classes), level and reasoning.
- A mode head at every token t from RMSNorm(h_t) alone: the mode (prose, code, math, list) of token t+1, the one being predicted.
- A pick head at every token, as in 0.7.
The register r_t holds the turn probabilities from the ASSISTANT token until its END, followed by the mode probabilities at t.
It is detached and zero outside replies. Blocks plan_layer+1 and above read it twice, both maps zero at initialisation:
x += W_l r_t, and the SwiGLU hidden units are scaled by 1 + tanh(G_l r_t).
"""

import torch
from torch import nn
from torch.nn import functional as F

from franok.echo import (
    ASSISTANT, END, HELM_EXTRA_CLASSES, MODE_CLASSES, NO_LABEL, PLAN_CLASSES, USER, Plan, force_table, last_position, turn_mean,
)

TURN_CLASSES = {**PLAN_CLASSES, **HELM_EXTRA_CLASSES}
TURN_HEADS = tuple(TURN_CLASSES)
MODE_LABEL = len(TURN_HEADS)  # plan_labels [B, T, 8]: the seven turn heads, then the mode of the next token


def check_labels(labels, config):
    """Raise on a turn or mode class outside its head; labels [..., 8] hold classes or 255 = none."""
    heads = (*zip(TURN_HEADS, config.helm_heads), ("mode", len(MODE_CLASSES)))
    for k, (name, classes) in enumerate(heads):
        if ((labels[..., k] >= classes) & (labels[..., k] != NO_LABEL)).any():
            raise ValueError(f"plan_labels hold a {name} class outside 0..{classes - 1}")


class Helm(nn.Module):
    # Reads only self.classes, so Plan's softmax-and-replace serves the turn heads unchanged.
    distribution = Plan.distribution

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.classes = dict(zip(TURN_HEADS, c.helm_heads))
        self.modes = len(MODE_CLASSES)
        self.norm_a = nn.RMSNorm(c.width, eps=1e-5)
        self.norm_m = nn.RMSNorm(c.width, eps=1e-5)
        self.trunk = nn.Linear(2 * c.width, c.plan_width, bias=False)
        for name, classes in self.classes.items():
            setattr(self, name, nn.Linear(c.plan_width, classes))
        self.mode_norm = nn.RMSNorm(c.width, eps=1e-5)
        self.mode = nn.Linear(c.width, self.modes)
        if c.plan_pick:
            self.pick_norm = nn.RMSNorm(c.width, eps=1e-5)
            self.pick = nn.Linear(c.width, c.plan_pick)
        layers = [str(layer) for layer in range(c.plan_layer + 1, c.layers)]
        self.steer = nn.ModuleDict({layer: nn.Linear(c.register_size, c.width, bias=False) for layer in layers})
        self.gate = nn.ModuleDict({layer: nn.Linear(c.register_size, c.ffn, bias=False) for layer in layers} if c.helm_gate else {})

    def couplings(self):
        """The register-to-stream maps, zero at initialisation so that a warm start keeps its function."""
        return [*self.steer.values(), *self.gate.values()]

    def hidden_gate(self, layer, register):
        """1 + tanh(G r) [..., ffn] for the SwiGLU hidden units of block `layer`, or None without a gate. Float32: it sits near 1."""
        if not self.gate:
            return None
        return 1 + torch.tanh(self.gate[str(layer)](register).float())

    def turn_logits(self, h, m):
        """Turn head logits {name: [..., K]} from the residual h and the turn mean m, both [..., width]."""
        z = F.silu(self.trunk(torch.cat((self.norm_a(h.float()), self.norm_m(m.float())), -1)))
        return {name: getattr(self, name)(z).float() for name in TURN_HEADS}

    def mode_logits(self, h):
        """Mode logits [..., 4] of the next token from the residual h [..., width] of this one."""
        return self.mode(self.mode_norm(h.float())).float()

    def pick_logits(self, h):
        """Slot class logits [..., plan_pick] of every token from its residual h [..., width]."""
        return self.pick(self.pick_norm(h.float())).float()

    def forward(self, h, ids, labels=None, gold_mix=0.0, force=None):
        """Parallel pass: (logits {head: [B, T, K]} for the turn heads, "mode" and "pick"; register [B, T, register_size], detached).

        With labels, each reply is drawn twice with probability gold_mix (a float or a 0-dim tensor): once for its turn segment, which
        becomes the labelled one-hot classes, and once, independently, for its mode segment, which becomes the labelled mode of each of
        its tokens. labels [B, T, 8] hold the seven turn classes at the ASSISTANT positions and the mode of the next token inside
        replies; 255 = keep the model's own probabilities.
        force {head: class or per-row list}: a turn head's segment is one-hot at the ASSISTANT token; "mode" at every reply token.
        """
        B, T = ids.shape
        asst = ids == ASSISTANT
        a, e = last_position(asst), last_position(ids == END)
        inside = a > e  # ASSISTANT up to, not including, its END
        turn = self.turn_logits(h, turn_mean(h, ids))
        mode = self.mode_logits(h)
        logits = {**turn, "mode": mode}
        if self.c.plan_pick:
            logits["pick"] = self.pick_logits(h)
        replace, gold = {}, None
        if labels is None and isinstance(gold_mix, (int, float)) and gold_mix > 0:
            raise ValueError("gold_mix needs plan_labels")
        if labels is not None:  # a tensor gold_mix of zero draws nothing; the branch must not depend on its value, for torch.compile
            if labels.shape != (B, T, MODE_LABEL + 1):
                raise ValueError(f"plan_labels must have shape {(B, T, MODE_LABEL + 1)}, not {tuple(labels.shape)}")
            labels = labels.long().to(ids.device)
            if not torch.compiler.is_compiling():
                check_labels(labels, self.c)
            draw_turn = torch.rand(B, T, device=ids.device) < gold_mix  # drawn at the ASSISTANT token, one per reply
            draw_mode = torch.rand(B, T, device=ids.device) < gold_mix
            for k, (name, classes) in enumerate(self.classes.items()):
                replace[name] = (asst & draw_turn & (labels[..., k] != NO_LABEL), labels[..., k].clamp(max=classes - 1))
            held_draw = draw_mode.gather(1, a.clamp(min=0))
            gold = (inside & held_draw & (labels[..., MODE_LABEL] != NO_LABEL), labels[..., MODE_LABEL].clamp(max=self.modes - 1))
        for name, (rows, cls) in force_table(force, {**self.classes, "mode": self.modes}, B, ids.device).items():
            if name == "mode":
                gold = (inside & rows[:, None], cls[:, None].expand(B, T))
            else:
                replace[name] = (asst & rows[:, None], cls[:, None].expand(B, T))
        _, turn_register = self.distribution(turn, replace)
        mode_register = mode.softmax(-1)
        if gold is not None:
            mode_register = torch.where(gold[0][..., None], F.one_hot(gold[1], self.modes).to(mode_register.dtype), mode_register)
        held = turn_register.detach().gather(1, a.clamp(min=0)[..., None].expand(-1, -1, turn_register.shape[-1]))
        register = torch.cat((held, mode_register.detach()), -1)
        return logits, torch.where(inside[..., None], register, torch.zeros_like(register))

    def init_state(self, batch, device):
        return {
            "sum": torch.zeros(batch, self.c.width, dtype=torch.float64, device=device),
            "count": torch.full((batch,), -1, dtype=torch.long, device=device),  # -1: no USER seen yet
            "own": torch.zeros(batch, sum(self.c.helm_heads), device=device),  # turn probabilities at the last ASSISTANT
            "p": torch.zeros(batch, sum(self.c.helm_heads), device=device),  # the turn segment of the register
            "active": torch.zeros(batch, dtype=torch.bool, device=device),
            "mode": torch.zeros(batch, self.modes, device=device),  # the mode head's own probabilities at the last token
            "mode_register": torch.zeros(batch, self.modes, device=device),  # and the mode segment used there
            "pick": torch.zeros(batch, self.c.plan_pick, device=device),  # pick logits of the last processed token
        }

    @torch.no_grad()
    def step(self, h, tokens, st, force=None):
        """One token per row: update the turn mean and register in st, return the register r [B, register_size] to steer with."""
        user, asst, end = tokens == USER, tokens == ASSISTANT, tokens == END
        count = st["count"]
        mean = torch.where((count > 0)[:, None], st["sum"] / count.clamp(min=1)[:, None], 0.0)
        table = force_table(force, {**self.classes, "mode": self.modes}, tokens.shape[0], tokens.device)
        mode_force = table.pop("mode", None)
        own, register = self.distribution(self.turn_logits(h, mean), table)
        take = (count >= 0) & ~user & ~asst
        st["sum"] = torch.where(user[:, None], 0.0, st["sum"] + take[:, None] * h.double())
        st["count"] = torch.where(user, 0, count + take)
        st["own"] = torch.where(asst[:, None], own, st["own"])
        st["p"] = torch.where(asst[:, None], register, st["p"])
        st["active"] = (st["active"] | asst) & ~end
        st["mode"] = self.mode_logits(h).softmax(-1)
        st["mode_register"] = st["mode"]
        if mode_force is not None:
            rows, cls = mode_force
            st["mode_register"] = torch.where(rows[:, None], F.one_hot(cls, self.modes).to(st["mode"].dtype), st["mode"])
        if self.c.plan_pick:
            st["pick"] = self.pick_logits(h)
        active = st["active"][:, None]
        return torch.cat((torch.where(active, st["p"], 0.0), torch.where(active, st["mode_register"], 0.0)), -1)

    def read(self, st):
        """Per row: None before the first ASSISTANT token, else the model's own probabilities and the register, per head
        (turn heads at the last ASSISTANT, "mode" at the last token), and whether a reply is open."""
        edges = torch.tensor(self.c.helm_heads).cumsum(0).tolist()

        def split(p):
            return {name: p[a:b].tolist() for name, a, b in zip(TURN_HEADS, [0] + edges, edges)}

        return [
            None if not own.any() else {"own": {**split(own), "mode": m.tolist()}, "register": {**split(p), "mode": r.tolist()}, "active": bool(active)}
            for own, p, m, r, active in zip(st["own"], st["p"], st["mode"], st["mode_register"], st["active"])
        ]
