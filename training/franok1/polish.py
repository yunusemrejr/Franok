"""Train and export a residual adapter on frozen Franok-1 states."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .data import ABSTAIN, ASSISTANT, BOS, EOS, PAD, USER
from .model import Franok1Config, Franok1ForCausalLM, RMSNorm
from .tokenizer import SPECIAL_TOKENS, load_tokenizer

BACKBONE_WIDTH = 960
EPS = 1e-5
MAX_ANSWER_TOKENS = 200
MAX_SAMPLE_TOKENS = 320
WEIGHTS = 'polish.safetensors'
CONFIG_FILE = 'polish_config.json'


class PolishBlock(nn.Module):
    def __init__(self, d_model, hidden, eps):
        super().__init__()
        self.norm = RMSNorm(d_model, eps=eps)
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        self.alpha = nn.Parameter(torch.ones(1))
        nn.init.zeros_(self.down.weight)

    def forward(self, h):
        u = self.norm(h)
        return h + self.alpha * self.down(F.silu(self.gate(u)) * self.up(u))


def make_config(hidden=2048, blocks=2):
    """The export contract: tools/export_polish.py and the browser read exactly these four keys."""
    if not all(type(n) is int and n > 0 for n in (hidden, blocks)):
        raise ValueError('Polish hidden width and block count must be positive integers')
    return dict(d_model=BACKBONE_WIDTH, hidden=hidden, blocks=blocks, eps=EPS)


class Polish(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList(PolishBlock(config['d_model'], config['hidden'], config['eps'])
                                    for _ in range(config['blocks']))

    def forward(self, h):
        for block in self.blocks:
            h = block(h)
        return h


class MountedPolish(nn.Module):
    def __init__(self, backbone, polish=None):
        super().__init__()
        if backbone.config.d_model != BACKBONE_WIDTH or not backbone.config.tie_word_embeddings:
            raise ValueError('Polish requires the tied 960-dimensional Franok-1 backbone')
        self.backbone = backbone.requires_grad_(False).eval()
        self.polish = polish if polish is not None else Polish(make_config())

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def hidden(self, ids, cache=None):
        return self.backbone.forward_backbone(ids, cache=cache)[0]

    def project(self, h, polished=True):
        return self.backbone.project_lm_head(self.polish(h) if polished else h)

    def forward(self, ids, cache=None, polished=True):
        h = self.hidden(ids, cache=cache)
        with torch.no_grad():
            uncertainty = self.backbone.uncertainty_head(h).squeeze(-1)
        return self.project(h, polished), uncertainty


def load_backbone(directory, device):
    cfg = Franok1Config.from_dict(json.loads((directory / 'config.json').read_text()))
    model = Franok1ForCausalLM(cfg)
    model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
    return model.to(device).requires_grad_(False).eval()


def load_polish(directory):
    config = json.loads((directory / CONFIG_FILE).read_text())
    if not isinstance(config, dict) or config != make_config(config.get('hidden'), config.get('blocks')):
        raise ValueError(f'Incompatible Polish config in {directory}')
    polish = Polish(config)
    weights = load_file(str(directory / WEIGHTS))
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in weights.values()):
        raise ValueError(f'Polish weights must be finite float32 in {directory}')
    polish.load_state_dict(weights, strict=True)
    return polish


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def save_polish(polish, directory):
    directory.mkdir(parents=True, exist_ok=True)
    weights = {name: t.detach().cpu().float().contiguous() for name, t in polish.state_dict().items()}
    if any(not torch.isfinite(t).all() for t in weights.values()):
        raise ValueError('Refusing to export non-finite Polish weights')
    temp = directory / (WEIGHTS + '.tmp')
    save_file(weights, str(temp))
    write_json(directory / CONFIG_FILE, polish.config)
    temp.replace(directory / WEIGHTS)


@torch.no_grad()
def write_vectors(directory):
    polish = load_polish(directory).eval()
    h = torch.randn(4, polish.config['d_model'], generator=torch.Generator().manual_seed(960))
    y = polish(h)
    write_json(directory / 'polish_vectors.json', {'dtype': 'float32', 'h': h.tolist(), 'output': y.tolist()})


def autocast(device):
    if device.type != 'cuda':
        return torch.autocast(device.type, enabled=False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    return torch.autocast(device.type, dtype=dtype)


def encode_turn(tokenizer, value, *, allow_abstain=False):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Conversation turns must contain text')
    ids = tokenizer.encode(value, add_special_tokens=False).ids
    if not ids or any(t < len(SPECIAL_TOKENS) for t in ids[1:]) or (
        ids[0] < len(SPECIAL_TOKENS) and not (allow_abstain and ids[0] == ABSTAIN)
    ):
        raise ValueError('Unexpected control token in conversation text')
    return ids


def encode_pair(tokenizer, question, answer, history=()):
    """Format completed user/assistant turns with loss on the final reply only."""
    if not isinstance(history, (list, tuple)) or len(history) % 2:
        raise ValueError('History must contain complete user/assistant turns')
    prompt = [BOS]
    for index, turn in enumerate(history):
        role, marker = ('user', USER) if index % 2 == 0 else ('assistant', ASSISTANT)
        if not isinstance(turn, dict) or turn.get('role') != role:
            raise ValueError('History must alternate user and assistant turns')
        prompt.extend([marker, *encode_turn(tokenizer, turn.get('content'), allow_abstain=role == 'assistant'), EOS])
    prompt.extend([USER, *encode_turn(tokenizer, question), EOS, ASSISTANT])
    return prompt, [*encode_turn(tokenizer, answer, allow_abstain=True), EOS]


def batches(rows, batch_size, seed):
    rng = random.Random(seed)
    while True:
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size * 32):
            group = sorted(indices[start:start + batch_size * 32], key=lambda i: sum(map(len, rows[i])))
            chunks = [group[i:i + batch_size] for i in range(0, len(group), batch_size)]
            rng.shuffle(chunks)
            for chunk in chunks:
                yield [rows[i] for i in chunk]


def pack(rows, device):
    length = max(len(p) + len(a) - 1 for p, a in rows)
    ids, targets = [], []
    for prompt, answer in rows:
        n_pad = length - len(prompt) - len(answer) + 1
        ids.append(prompt + answer[:-1] + [PAD] * n_pad)
        targets.append([-100] * (len(prompt) - 1) + answer + [-100] * n_pad)
    return tuple(torch.tensor(data, device=device) for data in (ids, targets))


def read_pairs(path, tokenizer, max_sample_tokens=MAX_SAMPLE_TOKENS):
    pairs = []
    with path.open(encoding='utf-8') as handle:
        for i, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                pair = encode_pair(tokenizer, row['question'], row['answer'], row.get('history', ()))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{path}:{i}: invalid QA row: {exc}') from exc
            if len(pair[1]) > MAX_ANSWER_TOKENS + 1 or sum(map(len, pair)) - 1 > max_sample_tokens:
                raise ValueError(f'{path}:{i}: sample exceeds token budget')
            pairs.append(pair)
    return pairs


def check_dev_pairs(rows, dev):
    train_prompts = {tuple(prompt) for prompt, _ in rows}
    if any(tuple(prompt) in train_prompts for prompt, _ in dev):
        raise ValueError('Training and development data share a tokenized prompt')


@torch.no_grad()
def answer_ce(model, pairs, batch_size, device, polished):
    """Mean cross-entropy per answer token under teacher forcing."""
    total = count = 0
    for start in range(0, len(pairs), batch_size):
        ids, targets = pack(pairs[start:start + batch_size], device)
        valid = targets != -100
        with autocast(device):
            logits = model.project(model.hidden(ids)[valid], polished).float()
        total += F.cross_entropy(logits, targets[valid], reduction='sum').item()
        count += int(valid.sum())
    return total / count


def lr_at(step, args):
    """Linear warmup, then cosine decay to a tenth of the peak."""
    if step <= args.warmup:
        return args.lr * step / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def train(args):
    if min(args.steps, args.batch, args.save_every, args.threads, args.hidden, args.blocks, args.warmup, args.dev_every, args.max_sample_tokens) < 1 \
            or not (math.isfinite(args.lr) and args.lr > 0) or not (math.isfinite(args.first_weight) and args.first_weight >= 1) \
            or not (math.isfinite(args.weight_decay) and args.weight_decay >= 0):
        raise ValueError('Training numeric arguments must be positive (first-weight at least 1)')
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.model / 'tokenizer.json')
    config = Franok1Config.from_dict(json.loads((args.model / 'config.json').read_text()))
    if args.max_sample_tokens > config.max_position_embeddings:
        raise ValueError('Sample token budget exceeds backbone context')
    rows = read_pairs(args.data, tokenizer, args.max_sample_tokens)
    dev = read_pairs(args.dev, tokenizer, args.max_sample_tokens) if args.dev else []
    if not rows or (args.dev and not dev) or (args.smoke and (args.steps < 2 or args.init)):
        raise ValueError('Training and any requested dev split need examples; smoke needs two steps and a fresh adapter')
    if dev:
        check_dev_pairs(rows, dev)
    polish = load_polish(args.init) if args.init else Polish(make_config(args.hidden, args.blocks))
    model = MountedPolish(load_backbone(args.model, device), polish).to(device).train()
    print(f'config={polish.config} parameters={sum(p.numel() for p in polish.parameters())} rows={len(rows)} dev={len(dev)}', flush=True)
    optimizer = torch.optim.AdamW(model.polish.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    fp16 = device.type == 'cuda' and not torch.cuda.is_bf16_supported(including_emulation=False)
    scaler = torch.amp.GradScaler(device.type, enabled=fp16)
    stream = batches(rows, args.batch, args.seed)
    smoke_pack = pack(next(stream), device) if args.smoke else None
    if not args.init:
        with torch.no_grad(), autocast(device):
            ids = (smoke_pack or pack(next(stream), device))[0][:2, :64]
            baseline = model.backbone(ids, compute_mtp=False)
            adapted, uncertainty = model(ids)
            identity = (baseline.logits - adapted).abs().max().item()
            torch.testing.assert_close(baseline.logits, adapted, atol=1e-5, rtol=0)
            torch.testing.assert_close(baseline.uncertainty_logits, uncertainty, atol=0, rtol=0)
        print(f'identity at init max_abs={identity:.8g}; uncertainty unchanged', flush=True)
    best = math.inf
    if dev:
        base_dev = answer_ce(model, dev, args.batch, device, polished=False)
        best = answer_ce(model, dev, args.batch, device, polished=True) if args.init else base_dev
        if not (math.isfinite(base_dev) and math.isfinite(best)):
            raise ValueError('Non-finite initial development loss')
        save_polish(model.polish, args.out / 'best')
        write_json(args.out / 'best' / 'step.json', dict(step=0, dev_ce=best, base_dev_ce=base_dev))
        print(f'dev base answer CE={base_dev:.5f} initial adapter CE={best:.5f}', flush=True)
    started = time.monotonic()
    first_loss = None
    for step in range(1, args.steps + 1):
        for group in optimizer.param_groups:
            group['lr'] = lr_at(step, args)
        ids, targets = smoke_pack if smoke_pack is not None else pack(next(stream), device)
        valid = targets != -100
        # The first answer token decides between answering and abstaining; weight it up.
        first = valid & ~F.pad(valid.int(), (1, 0))[:, :-1].bool()
        weights = 1 + (args.first_weight - 1) * first[valid].float()
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            h = model.hidden(ids)[valid]
            per_token = F.cross_entropy(model.project(h).float(), targets[valid], reduction='none')
        loss = (per_token * weights).sum() / weights.sum()
        value = per_token.mean().item()
        if not math.isfinite(value):
            raise ValueError(f'Non-finite loss at step {step}')
        first_loss = value if first_loss is None else first_loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.polish.parameters(), 1.0, error_if_nonfinite=not fp16)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f'step={step} lr={lr_at(step, args):.2e} answer_tokens={int(valid.sum())} CE={value:.5f} elapsed_s={time.monotonic()-started:.1f}', flush=True)
        if dev and (step % args.dev_every == 0 or step == args.steps):
            model.eval()
            dev_ce = answer_ce(model, dev, args.batch, device, polished=True)
            model.train()
            if not math.isfinite(dev_ce):
                raise ValueError(f'Non-finite development loss at step {step}')
            print(f'step={step} dev answer CE={dev_ce:.5f} (base {base_dev:.5f})', flush=True)
            if dev_ce < best:
                best = dev_ce
                save_polish(model.polish, args.out / 'best')
                write_json(args.out / 'best' / 'step.json', dict(step=step, dev_ce=dev_ce, base_dev_ce=base_dev))
        if step % args.save_every == 0 or step == args.steps:
            save_polish(model.polish, args.out / f'step-{step:06d}')
    if args.smoke and (value >= first_loss or any(p.grad is not None for p in model.backbone.parameters())):
        raise RuntimeError('Smoke run did not lower CE, or frozen parameters accumulated gradients')
    # Keep the final step as a numbered checkpoint and export the best dev
    # state as the default artifact when a development set was supplied.
    if dev:
        model.polish.load_state_dict(load_polish(args.out / 'best').state_dict())
    save_polish(model.polish, args.out)
    reloaded = load_polish(args.out)
    for key, tensor in model.polish.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], tensor.cpu(), atol=0, rtol=0)
    write_vectors(args.out)
    print(f'Export and exact reload verified: {args.out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'data', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--dev', type=Path, help='held-aside JSONL rows; export the lowest answer cross-entropy checkpoint')
    parser.add_argument('--init', type=Path)
    parser.add_argument('--hidden', type=int, default=2048)
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--max-sample-tokens', type=int, default=MAX_SAMPLE_TOKENS, help='token budget including conversation history')
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--dev-every', type=int, default=500)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--first-weight', type=float, default=1.0, help='loss weight of the first answer token')
    parser.add_argument('--seed', type=int, default=721)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--smoke', action='store_true')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
