"""Calibrate Plan/Pick and train independently gated domain adapters."""
import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from training.sixth.tokenizer import ASSISTANT, BOS, END, EN, TR, SYSTEM, USER
from training.eighth.common import amp_dtype, batch_from_examples, checkpoint_blocks, load_model, loss_for, save_json, save_weights

DOMAINS = ('general', 'reason', 'memory', 'turkish')


def calibrate(model, tokenizer, steps, device):
    """Refresh bilingual decision heads and Pick with explicit token-level labels."""
    prompts = [
        ('en', 'Which file should I open?', 'clarify', None),
        ('tr', 'Hangi dosyayı açmamı istiyorsun?', 'clarify', None),
        ('en', 'What is the secret password in my notebook?', 'decline', None),
        ('tr', 'Defterimdeki gizli şifre nedir?', 'decline', None),
        ('en', 'Remember the code ', 'recall', '4172'),
        ('tr', 'Şu kodu hatırla: ', 'recall', '4172'),
        ('en', 'What is 7 plus 8?', 'compute', None),
        ('tr', '7 ile 8 toplamı kaç?', 'compute', None),
    ]
    if not model.plan or not steps:
        return
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith('plan.') and not name.startswith('plan.steer.'))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
    decisions = {'clarify': 3, 'decline': 4, 'recall': 2, 'compute': 1}
    for step in range(steps):
        lang, prompt, decision, value = prompts[step % len(prompts)]
        prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
        val = tokenizer.encode(value, add_special_tokens=False).ids if value else []
        ids = [BOS, EN if lang == 'en' else TR, SYSTEM, END, USER, *prefix, *val, END, ASSISTANT]
        x = torch.tensor([ids], device=device)
        with torch.no_grad():
            h, _, _ = model.lower(x)
        heads, _ = model.plan(h.detach(), x)
        label = torch.tensor([decisions[decision]], device=device)
        loss = F.cross_entropy(heads['decision'][:, -1], label)
        if val and model.c.plan_pick > 2:
            pick = torch.zeros(len(prefix) + len(val), dtype=torch.long, device=device)
            pick[len(prefix):] = 2
            logits = heads['pick'][0, 5:5 + len(pick)]
            loss = loss + F.cross_entropy(logits, pick)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def train(model, tokenizer, out, steps_per_adapter=350, calibration_steps=250, seq=2048):
    from training.eighth.data import example
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    if model.c.lora_adapters != 4 or tuple(model.c.lora_names) != DOMAINS:
        raise ValueError('expected four adapters named general, reason, memory, turkish')
    calibrate(model, tokenizer, calibration_steps, device)
    checkpoint_blocks(model)
    for name, p in model.named_parameters():
        p.requires_grad_('.ffn.lora.' in name)
    params = [p for p in model.parameters() if p.requires_grad]
    report = {}
    for k, domain in enumerate(DOMAINS):
        choice = F.one_hot(torch.tensor(k, device=device), 4).float()
        def assess(weights):
            model.eval(); total = count = 0
            with torch.no_grad():
                for i in range(4):
                    row = example(tokenizer, 'C', i, seq, split='val_sft', domain=domain)
                    ids, mask, w = batch_from_examples([row], device)
                    loss, n = loss_for(model, ids, mask, w, weights)
                    total += loss.item() * n; count += n
            model.train()
            return total / count
        zero = assess(None)
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.)
        use_scaler = torch.cuda.is_available() and amp_dtype(device) == torch.float16
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
        for step in range(steps_per_adapter):
            row = example(tokenizer, 'C', step, seq, split='train', domain=domain)
            ids, mask, w = batch_from_examples([row], device)
            opt.zero_grad(set_to_none=True)
            loss, _ = loss_for(model, ids, mask, w, choice)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite adapter loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            # LoRA banks are tensors whose first axis is the adapter; protect the other slices.
            for p in params:
                if p.grad is not None:
                    p.grad[:k] = 0
                    p.grad[k + 1:] = 0
            torch.nn.utils.clip_grad_norm_(params, 1.)
            scaler.step(opt)
            scaler.update()
        candidate = assess(choice)
        kept = candidate < zero
        if not kept:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if '.ffn.lora.' in n and n.endswith(('_B', '.up_B', '.down_B')):
                        p[k].zero_()
        report[domain] = {'base_val_loss': zero, 'adapter_val_loss': candidate, 'kept': kept}
        print(json.dumps({domain: report[domain]}), flush=True)
    save_weights(model, out / 'model.safetensors')
    save_json(out / 'config.json', model.c.to_dict())
    save_json(out / 'lora_report.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True); p.add_argument('--tokenizer', required=True)
    p.add_argument('--out', required=True); p.add_argument('--steps-per-adapter', type=int, default=350)
    p.add_argument('--calibration-steps', type=int, default=250)
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.init, device='cuda' if torch.cuda.is_available() else 'cpu')
    tok = Tokenizer.from_file(args.tokenizer)
    train(model, tok, out, args.steps_per_adapter, args.calibration_steps)
    shutil.copyfile(args.tokenizer, out / 'tokenizer.json')


if __name__ == '__main__':
    main()
