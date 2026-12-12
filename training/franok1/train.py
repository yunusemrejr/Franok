"""Time-bounded Franok-1 training. Run from the repository root."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from training.franok1.model import Franok1Config, Franok1ForCausalLM
from training.franok1.tokenizer import build_tokenizer, load_tokenizer
from training.franok1.data import (build_pretrain_shard, build_anneal_shard, build_longctx_shard,
    build_sft_dataset, build_dpo_dataset, MemmapShardDataset, SFTDataset, DPODataset, PAD)
from training.franok1.export_gguf import export_all


def collate(rows, device):
    n = max(len(r['ids']) for r in rows)
    ids = torch.full((len(rows), n), PAD, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    uncertainty = torch.full((len(rows), n), -1., device=device)
    for i, r in enumerate(rows):
        k = len(r['ids']); ids[i, :k] = r['ids'].to(device); mask[i, :k] = r['loss_mask'].to(device)
        uncertainty[i, :k][mask[i, :k]] = float(r['abstain'])
        # Also supervise the <|assistant|> prompt-boundary token so uncertainty predicts abstention before token 1.
        reply_idx = torch.nonzero(mask[i, :k], as_tuple=False)
        if len(reply_idx) > 0 and int(reply_idx[0].item()) > 0:
            uncertainty[i, int(reply_idx[0].item()) - 1] = float(r['abstain'])
    labels = ids.masked_fill(~mask, -100)
    if not (labels[:, 1:] != -100).any():
        raise ValueError('Batch has no supervised reply tokens; increase max_len')
    return ids, labels, uncertainty, torch.tensor([r['domain'] for r in rows], device=device)


def pair_logp(model, row, key, device, uncertainty=False):
    prompt = row['prompt_ids'].to(device); reply = row[key].to(device)
    if not len(reply) or not len(prompt): raise ValueError('DPO pair has empty prompt or reply')
    ids = torch.cat((prompt, reply))[None, :]
    targets = None
    if uncertainty:
        targets = torch.full_like(ids, -1, dtype=torch.float32)
        targets[:, len(prompt)-1:] = float(row['abstain'])
    out = model(ids, compute_mtp=False, uncertainty_targets=targets)
    logits = out.logits[:, len(prompt)-1:-1].float()
    logp = F.log_softmax(logits, dim=-1).gather(-1, reply[None, :, None]).sum()
    return logp, out.uncertainty_loss


def enable_checkpointing(model, min_length=0):
    # Wrap each unique block once; bound methods retain their own block/forward.
    for _, _, _, block in model._iter_virtual_layers():
        if getattr(block, '_train_checkpoint_wrapped', False): continue
        original = block.forward
        def wrapped(hidden_states, _original=original, **kwargs):
            if not torch.is_grad_enabled() or hidden_states.shape[1] < min_length: return _original(hidden_states, **kwargs)
            return checkpoint(lambda x: _original(x, **kwargs), hidden_states, use_reentrant=False)
        block.forward = wrapped
        block._train_checkpoint_wrapped = True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work-dir', default='/content/franok1_run')
    p.add_argument('--total-minutes', type=float, default=45.)
    p.add_argument('--llama-cpp-dir', default='/content/llama.cpp')
    p.add_argument('--tokenizer-source', default='web/v2/tokenizer.json')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--no-compile', action='store_true')
    p.add_argument('--resume-from', default='')
    p.add_argument('--start-stage', default='pretrain', choices=['pretrain', 'anneal', 'longctx', 'sft', 'dpo'])
    args = p.parse_args()
    if args.total_minutes <= 0: p.error('--total-minutes must be positive')
    if args.dry_run:
        os.environ['FRANOK1_OFFLINE'] = '1'; torch.set_num_threads(1)
    root = Path(args.work_dir); shards = root / 'shards'; shards.mkdir(parents=True, exist_ok=True)
    tok_dir = root / 'tokenizer'; build_tokenizer(tok_dir, source_path=args.tokenizer_source); tok = load_tokenizer(tok_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not args.dry_run: raise RuntimeError('Production training requires a CUDA GPU')
    cfg = Franok1Config() if not args.dry_run else Franok1Config(d_model=32, mamba_n_heads=2, mamba_d_head=32,
        mamba_d_state=8, mamba_chunk_size=8, n_head=2, head_dim=16, d_exp=64, d_shared=32, d_mtp=32,
        entry_layer_types=('mamba',), core_layer_types=('attention',), exit_layer_types=('mamba',), n_loop=1)
    model = Franok1ForCausalLM(cfg).to(device)
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'], strict=True)
        print(f'resumed model weights from {args.resume_from}', flush=True)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    orig_forwards = {}
    if device.type == 'cuda' and not args.no_compile and not args.dry_run and args.start_stage in ('pretrain', 'anneal'):
        # Compile individual block forwards for fixed-shape pretrain/anneal; unwrap before longctx/sft/dpo.
        for _, _, _, block in model._iter_virtual_layers():
            if not getattr(block, '_compiled_once', False):
                orig_forwards[id(block)] = block.forward
                block.forward = torch.compile(block.forward, dynamic=True); block._compiled_once = True
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=.1, fused=(device.type == 'cuda'))
    names = ['pretrain', 'anneal', 'longctx', 'sft', 'dpo']
    paths = {n: shards / (n + ('.bin' if n in names[:3] else '.jsonl')) for n in names}
    readys = {n: shards / f'{n}.ready' for n in names}
    events = {n: threading.Event() for n in names}; errors = {}
    external_builder = os.environ.get('FRANOK1_EXTERNAL_SHARDS') == '1'
    def prefetch():
        min_bytes = {
            'pretrain': 512 if args.dry_run else 20_000_000 * 2,
            'anneal': 512 if args.dry_run else 20_000_000 * 2,
            'longctx': 256 if args.dry_run else 8_000_000 * 2,
            'sft': 100 if args.dry_run else 100_000,
            'dpo': 100 if args.dry_run else 100_000,
        }
        builders = [lambda p: build_pretrain_shard(tok,p,512 if args.dry_run else 40_000_000),
            lambda p: build_anneal_shard(tok,p,512 if args.dry_run else 30_000_000),
            lambda p: build_longctx_shard(tok,p,256 if args.dry_run else 12_000_000,seq_len=128 if args.dry_run else 16384),
            lambda p: build_sft_dataset(tok,p,20 if args.dry_run else 20000),
            lambda p: build_dpo_dataset(tok,p,20 if args.dry_run else 6000)]
        for n, build in zip(names, builders):
            try:
                if external_builder and not args.dry_run:
                    while not (readys[n].is_file() and paths[n].is_file() and paths[n].stat().st_size >= min_bytes[n]):
                        time.sleep(2)
                else:
                    if not (readys[n].is_file() and paths[n].is_file() and paths[n].stat().st_size >= min_bytes[n]):
                        if paths[n].exists(): paths[n].unlink()
                        if readys[n].exists(): readys[n].unlink()
                        build(paths[n])
                        readys[n].write_text(f'{paths[n].stat().st_size}\n')
                print(f'data ready: {n} ({paths[n].stat().st_size:,} bytes)', flush=True)
            except Exception as e: errors[n] = repr(e)
            finally: events[n].set()
    threading.Thread(target=prefetch, daemon=True).start()
    def wait(n):
        while not events[n].wait(10): print(f'waiting for {n} data', flush=True)
        if n in errors: raise RuntimeError(f'{n} data failed: {errors[n]}')
    started = time.monotonic(); metrics = {'hardware': str(torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'), 'stages': {}, 'param_counts': model.param_counts()}
    reserve = min(240., args.total_minutes*60*.15); train_budget = max(1., args.total_minutes*60-reserve)
    fractions = [.50,.22,.11,.10,.07]
    autocast = lambda: torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else contextlib.nullcontext()
    start_idx = names.index(args.start_stage)
    active_names = names[start_idx:]
    active_fracs = fractions[start_idx:]
    frac_sum = sum(active_fracs)
    for stage, fraction in zip(active_names, [f / frac_sum for f in active_fracs]):
        wait(stage); t0 = time.monotonic(); duration = train_budget*fraction; step = 0; tokens = 0; last_log = 0.; final = {}
        if stage in names[:3]:
            seq = (16 if stage != 'longctx' else 32) if args.dry_run else (16384 if stage == 'longctx' else 2048)
            dataset = MemmapShardDataset(paths[stage],seq)
        elif stage == 'sft': dataset = SFTDataset(paths[stage],max_len=256 if args.dry_run else 1024)
        else: dataset = DPODataset(paths[stage],max_len=128 if args.dry_run else 1024)
        if not len(dataset): raise RuntimeError(f'{stage} dataset is empty')
        if stage in ('longctx', 'sft', 'dpo') and orig_forwards:
            # Unwrap compiled blocks so gradient checkpointing and variable-length SFT/DPO run eagerly without recompile stalls.
            for _, _, _, block in model._iter_virtual_layers():
                if id(block) in orig_forwards:
                    block.forward = orig_forwards.pop(id(block))
        if stage == 'longctx':
            model.set_qat(True)
            enable_checkpointing(model)
        if stage in ('sft', 'dpo'): model.set_qat(True)
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        memory = torch.cuda.get_device_properties(0).total_memory if device.type == 'cuda' else 0
        micro = 1 if args.dry_run or stage in ('longctx','dpo') else (12 if memory >= 80*1024**3 else 4)
        accum = 1 if args.dry_run else (4 if stage == 'longctx' else (2 if stage == 'sft' else (1 if stage == 'dpo' else max(1,32//micro))))
        # The reference log probabilities are computed once before any DPO updates, on a fixed bounded subset.
        refs = []
        if stage == 'dpo':
            model.eval()
            with torch.no_grad(), autocast():
                for i in range(min(len(dataset), 2 if args.dry_run else 128)):
                    row = dataset[i]; c,_ = pair_logp(model,row,'chosen_ids',device); r,_ = pair_logp(model,row,'rejected_ids',device)
                    refs.append((c.item(),r.item()))
            model.train()
        while (step < 2 if args.dry_run else time.monotonic()-t0 < duration):
            progress = min(1., (time.monotonic()-t0)/max(duration,1e-6))
            if stage == 'pretrain': lr = 6e-4*min(1., max(.01, progress/.05))
            elif stage == 'anneal':
                lr = 6e-4 + (6e-5-6e-4)*progress
                if progress >= .5 or args.dry_run and step >= 1: model.set_qat(True)
            elif stage == 'longctx': lr = 1e-4 + (3e-5-1e-4)*progress
            else: lr = 3e-5
            for group in opt.param_groups: group['lr'] = lr
            opt.zero_grad(set_to_none=True)
            for a in range(accum):
                with autocast():
                    if stage in names[:3]:
                        x = torch.stack([dataset[(step*accum*micro+a*micro+i)%len(dataset)] for i in range(micro)]).to(device)
                        out = model(x[:, :-1], labels=x); loss = out.loss; tokens += x[:, :-1].numel()
                        final = {'lm_loss':out.main_loss.item(), 'mtp_loss':out.mtp_loss.item() if out.mtp_loss is not None else None, 'aux_loss':out.moe_aux_loss.item()}
                    elif stage == 'sft':
                        rows = [dataset[(step*accum*micro+a*micro+i)%len(dataset)] for i in range(micro)]
                        ids,labels,unc,domains = collate(rows,device)
                        out = model(ids,labels=labels,uncertainty_targets=unc,return_router_logits=True)
                        # Each router emits [batch, sequence, experts]. Supervise reply positions only.
                        losses = [F.cross_entropy(r.reshape(-1,r.shape[-1]).float(),domains[:,None].expand_as(ids).reshape(-1), reduction='none').reshape_as(ids)[labels != -100].mean() for r in out.router_logits]
                        loss = out.loss + .05*torch.stack(losses).mean(); tokens += int((labels != -100).sum()); final={'loss':loss.item(),'uncertainty_loss':out.uncertainty_loss.item()}
                    else:
                        i = step % len(refs); row = dataset[i]; chosen,unc = pair_logp(model,row,'chosen_ids',device,True); rejected,_ = pair_logp(model,row,'rejected_ids',device)
                        loss = -F.logsigmoid(.1*((chosen-rejected)-(refs[i][0]-refs[i][1]))) + cfg.uncertainty_loss_weight*unc
                        tokens += len(row['chosen_ids'])+len(row['rejected_ids']); final={'loss':loss.item(),'uncertainty_loss':unc.item()}
                    if not torch.isfinite(loss): raise RuntimeError(f'non-finite loss in {stage}')
                    (loss/accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); step += 1
            now = time.monotonic()
            if now-last_log >= 10 or args.dry_run:
                print(json.dumps({'stage':stage,'step':step,'tokens_seen':tokens,'tok_per_s':tokens/max(now-t0,1e-6),'lr':lr,'elapsed':now-t0,**final}),flush=True); last_log=now
        metrics['stages'][stage] = {'seconds':time.monotonic()-t0,'steps':step,'tokens':tokens,'final_losses':final}
        if stage != 'pretrain': torch.save({'model':model.state_dict(),'config':cfg.to_dict(),'optimizer':opt.state_dict(),'stage':stage},root / ('ckpt_final.pt' if stage == 'dpo' else f'ckpt_{stage}.pt'))
    export_start = time.monotonic()
    model.eval(); model.set_qat(False)
    outdir = root/'out'; outdir.mkdir(exist_ok=True)
    results = export_all(model,outdir,llama_cpp_dir=args.llama_cpp_dir,tokenizer_source=args.tokenizer_source)
    for key, name in [('native_hf','native_hf'),('unrolled_hf','granite_hf'),('gguf_quantized','Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf')]:
        if key in results:
            dest = outdir/name
            if results[key] != dest:
                if dest.exists(): raise FileExistsError(dest)
                shutil.move(str(results[key]),str(dest))
            results[key] = dest
    if not args.dry_run and 'gguf_quantized' not in results: raise RuntimeError('GGUF export unavailable: build llama.cpp converter and llama-quantize')
    if 'gguf_quantized' in results:
        path = results['gguf_quantized']; h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        metrics['gguf']={'size_bytes':path.stat().st_size,'sha256':h.hexdigest()}
    metrics['export_seconds'] = time.monotonic()-export_start
    metrics['wall_seconds_before_verification'] = time.monotonic()-started
    (outdir/'metrics.json').write_text(json.dumps(metrics,indent=2))
    verify_cmd = [sys.executable, str(Path(__file__).with_name('verify.py')), '--out-dir', str(outdir), '--llama-cpp-dir', args.llama_cpp_dir]
    if args.dry_run: verify_cmd.append('--native-only')
    verify_start = time.monotonic()
    try:
        subprocess.run(verify_cmd, check=True)
    finally:
        metrics['verify_seconds'] = time.monotonic()-verify_start
        metrics['wall_seconds'] = time.monotonic()-started
        (outdir/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(f'Exported and verified in {outdir}',flush=True)

if __name__ == '__main__': main()
