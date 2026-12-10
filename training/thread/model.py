"""Thread: a 3.5M-parameter conversation reader that sits beside any Franok model with the shared 16k tokenizer
(0.8, 2, 2 Logic). One pass per user turn reads the recent conversation and gives
  act    what the latest message does (ACTS),
  carry  for every token of the earlier turns, whether the latest message refers back to it,
  bow    a distribution over the vocabulary for the reply (what the answer should talk about),
from which the app builds a standalone question, chooses context and grounding, and biases Franok's logits.

Layout of one input (web/thread.mjs builds the same):
  BOS, then the last HISTORY_TURNS earlier turns, oldest first, each ROLE + text (user <= USER_TOKENS,
  assistant <= ASSISTANT_TOKENS) + END, then USER + latest message (<= MESSAGE_TOKENS) + END.
  Segments: 0 = BOS and older turns, 1 = the last exchange, 2 = the latest message.
All operations are plain LayerNorm, GELU (tanh form), softmax attention without masks, so the browser port is exact.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTS = ['new', 'follow', 'deeper', 'simpler', 'rewrite', 'switch', 'correct', 'social']
BOS, END, USER, ASSISTANT = 1, 2, 3, 4
VOCAB, EMBED, WIDTH, LAYERS, HEADS, FFN, MAX_LEN = 16384, 96, 192, 4, 4, 768, 352
HISTORY_TURNS, USER_TOKENS, ASSISTANT_TOKENS, MESSAGE_TOKENS = 4, 40, 72, 64
DISTILL = 384  # multilingual-e5-small width


def layout(history, message):
    """history: [(role, token ids)], message: token ids -> (ids, segments, is_history_text)."""
    ids, seg, hist = [BOS], [0], [False]
    turns = history[-HISTORY_TURNS:]
    for i, (role, toks) in enumerate(turns):
        cap = USER_TOKENS if role == 'user' else ASSISTANT_TOKENS
        s = 1 if i >= len(turns) - 2 else 0
        body = list(toks[:cap])
        ids += [USER if role == 'user' else ASSISTANT] + body + [END]
        seg += [s] * (len(body) + 2)
        hist += [False] + [True] * len(body) + [False]
    body = list(message[:MESSAGE_TOKENS])
    ids += [USER] + body + [END]
    seg += [2] * (len(body) + 2)
    hist += [False] * (len(body) + 2)
    return ids, seg, hist


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.up = nn.Linear(WIDTH, FFN)
        self.down = nn.Linear(FFN, WIDTH)

    def forward(self, x, pad):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=pad)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, WIDTH))
        return x + self.down(F.gelu(self.up(self.norm2(x)), approximate='tanh'))


class Thread(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, EMBED)
        self.proj = nn.Linear(EMBED, WIDTH, bias=False)
        self.pos = nn.Embedding(MAX_LEN, WIDTH)
        self.seg = nn.Embedding(3, WIDTH)
        self.norm0 = nn.LayerNorm(WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.act1 = nn.Linear(2 * WIDTH, WIDTH)
        self.act2 = nn.Linear(WIDTH, len(ACTS))
        self.carry = nn.Linear(WIDTH, 1)
        self.bow = nn.Linear(2 * WIDTH, EMBED)
        self.bow_bias = nn.Parameter(torch.zeros(VOCAB))
        self.distill = nn.Linear(WIDTH, DISTILL)
        nn.init.normal_(self.pos.weight, std=0.02)
        nn.init.normal_(self.seg.weight, std=0.02)

    def encode(self, ids, seg, mask):
        T = ids.shape[1]
        x = self.proj(self.embed(ids)) + self.pos.weight[:T] + self.seg(seg)
        x = self.norm0(x)
        pad = mask[:, None, None, :]
        for b in self.blocks:
            x = b(x, pad)
        return self.norm(x)

    def pooled(self, h, seg, mask):
        cur = ((seg == 2) & mask).float()
        mean = (h * cur[..., None]).sum(1) / cur.sum(1, keepdim=True).clamp(min=1)
        return torch.cat([h[:, 0], mean], -1)

    def forward(self, ids, seg, mask):
        h = self.encode(ids, seg, mask)
        p = self.pooled(h, seg, mask)
        act = self.act2(F.gelu(self.act1(p), approximate='tanh'))
        carry = self.carry(h).squeeze(-1)
        bow = self.bow(p) @ self.embed.weight.T + self.bow_bias
        return act, carry, bow, h

    def sentence(self, ids, seg, mask):
        """Mean-pooled vector projected to the e5 width, for distillation."""
        h = self.encode(ids, seg, mask)
        m = mask.float()[..., None]
        return self.distill((h * m).sum(1) / m.sum(1).clamp(min=1))


def parameters(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == '__main__':
    m = Thread()
    print('parameters', parameters(m), 'without distill head', parameters(m) - sum(p.numel() for p in m.distill.parameters()))
    ids, seg, hist = layout([('user', [100, 101]), ('assistant', [200, 201, 202])], [300, 301])
    t = lambda v: torch.tensor([v])
    act, carry, bow, _ = m(t(ids), t(seg), torch.ones(1, len(ids), dtype=torch.bool))
    print(act.shape, carry.shape, bow.shape, math.isfinite(bow.sum().item()))
