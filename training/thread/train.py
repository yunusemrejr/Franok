"""Train the Thread layer: the frozen Franok models are never touched; only this 3.5M encoder learns.

  1. init     token embeddings from the principal components of Franok 2's own embedding table, so the layer
              starts in the base model's view of the vocabulary;
  2. distill  sentence meaning from multilingual-e5-small (EN and TR) into the encoder, mean-pooled, cosine loss;
  3. tasks    act (class-weighted cross-entropy), carry (token tagging, labels from the teacher's carried terms and
              from rewrite diffs, QuReTeC-style), bow (bag-of-words loss over the reply's tokens, IDF-weighted, as in
              dialogue CVAEs), plus unrelated-history negatives so a fresh question after a long chat reads as new.
Held-out conversations (5% by id) give the numbers in metrics.json.

usage: python -m training.thread.train --data annotated.jsonl --tokenizer tokenizer.json --franok-embed model.f16 --out DIR
"""
import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from training.thread import model as M

WORD = re.compile(r'\w+', re.U)
STOP = set('''a an the and or but if of to in on at by for with from as is are was were be been being it its this that these those
i you he she we they me him her us them my your his our their what which who whom whose how why when where do does did can could
would should will shall may might must not no yes so than then too very just about into over under again more most some any all each
also there here only own same such both few other up down out off once what's it's i'm ve ll re d s t
bir ve ile bu şu o da de mi mı mu mü ne için gibi daha çok en ama fakat veya ya ki ise olarak olan var yok ben sen biz siz onlar
bunu şunu onu bunun onun nasıl neden niçin nedir peki her hiç'''.split())
REPLY_TOKENS = 160


def words(text):
    return [w.lower() for w in WORD.findall(text)]


def carry_words(row):
    msg = set(words(row['message']))
    hist = set(w for t in row['history'] for w in words(t['text']))
    out = set()
    for phrase in row.get('carry') or []:
        out |= set(words(phrase))
    for alt in (row.get('standalone'), row.get('rewrite')):
        if alt:
            out |= set(words(alt)) - msg
    return {w for w in out if w in hist and w not in STOP and not w.isdigit() or (w.isdigit() and w in hist and w not in msg)}


class Encoder:
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(path))

    def __call__(self, text):
        e = self.tok.encode(text, add_special_tokens=False)
        return e.ids, e.offsets


def example(row, enc, history=None, carry=None):
    history = row['history'] if history is None else history
    turns, labels_by_turn = [], []
    cw = carry_words(row) if (history is row['history'] if carry is None else carry) else set()
    for t in history:
        ids, offs = enc(t['text'])
        turns.append(('user' if t['role'] == 'user' else 'assistant', ids))
        hot = [(m.start(), m.end()) for m in WORD.finditer(t['text']) if m.group(0).lower() in cw] if cw else []
        lab = [float(any(s < b and a < e for s, e in hot)) for a, b in offs] if hot else [0.0] * len(ids)
        labels_by_turn.append(lab)
    msg, _ = enc(row['message'])
    ids, seg, hist = M.layout(turns, msg)
    # carry labels aligned to layout positions (layout keeps the first `cap` tokens of each of the last turns)
    carry = [-1.0] * len(ids)
    kept = turns[-M.HISTORY_TURNS:]
    labs = labels_by_turn[-M.HISTORY_TURNS:]
    pos = 1
    for (role, toks), lab in zip(kept, labs):
        cap = M.USER_TOKENS if role == 'user' else M.ASSISTANT_TOKENS
        n = min(cap, len(toks))
        pos += 1
        for j in range(n):
            carry[pos + j] = lab[j]
        pos += n + 1
    return {'ids': ids, 'seg': seg, 'carry': carry}


def pca_embedding(path):
    raw = np.fromfile(path, dtype='<f2', count=M.VOCAB * 512).astype(np.float32).reshape(M.VOCAB, 512)
    raw -= raw.mean(0)
    u, s, vt = np.linalg.svd(raw, full_matrices=False)
    e = raw @ vt[:M.EMBED].T
    e /= e.std(0, keepdims=True)
    return torch.from_numpy(e * 0.5)


def batches(items, size, rng):
    order = list(range(len(items)))
    rng.shuffle(order)
    for i in range(0, len(order), size):
        yield [items[j] for j in order[i:i + size]]


def collate(group, device):
    T = max(len(g['ids']) for g in group)
    B = len(group)
    ids = torch.zeros(B, T, dtype=torch.long)
    seg = torch.zeros(B, T, dtype=torch.long)
    mask = torch.zeros(B, T, dtype=torch.bool)
    carry = torch.full((B, T), -1.0)
    for i, g in enumerate(group):
        n = len(g['ids'])
        ids[i, :n] = torch.tensor(g['ids'])
        seg[i, :n] = torch.tensor(g['seg'])
        mask[i, :n] = True
        if 'carry' in g:
            carry[i, :n] = torch.tensor(g['carry'])
    return ids.to(device), seg.to(device), mask.to(device), carry.to(device)


def distill(model, texts, enc, device, minutes, log):
    from sentence_transformers import SentenceTransformer
    teacher = SentenceTransformer('intfloat/multilingual-e5-small', device=device)
    t0 = time.time()
    target = teacher.encode(['query: ' + t for t in texts], batch_size=512, convert_to_tensor=True, normalize_embeddings=True).float()
    del teacher
    log(f'distill targets {len(texts)} in {time.time() - t0:.0f}s')
    items = []
    for i, t in enumerate(texts):
        ids, _ = enc(t)
        lay, seg, _ = M.layout([], ids[:M.MAX_LEN - 3])
        items.append({'ids': lay, 'seg': seg, 'i': i})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    rng, step, t0 = random.Random(1), 0, time.time()
    while time.time() - t0 < minutes * 60:
        for group in batches(items, 256, rng):
            ids, seg, mask, _ = collate(group, device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                v = model.sentence(ids, seg, mask)
            loss = 1 - F.cosine_similarity(v.float(), target[[g['i'] for g in group]], dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 200 == 0:
                log(f'distill step {step} loss {loss.item():.4f}')
            if time.time() - t0 > minutes * 60:
                break
    log(f'distill done: {step} steps, last loss {loss.item():.4f}')


def evaluate(model, items, device):
    model.eval()
    acts, preds, langs = [], [], []
    tp = fp = fn = 0
    recall50, bow_loss = [], []
    with torch.no_grad():
        for i in range(0, len(items), 256):
            group = items[i:i + 256]
            ids, seg, mask, carry = collate(group, device)
            act, c, bow, _ = model(ids, seg, mask)
            preds += act.argmax(-1).tolist()
            acts += [g['act'] for g in group]
            langs += [g['lang'] for g in group]
            valid = carry >= 0
            p = (c > 0) & valid
            tp += (p & (carry > 0.5)).sum().item()
            fp += (p & (carry < 0.5)).sum().item()
            fn += (~p & valid & (carry > 0.5)).sum().item()
            context = bow - model.bow_bias  # what this conversation adds to the reply's vocabulary
            top = context.topk(50, -1).indices.tolist()
            logp = F.log_softmax(bow.float(), -1)
            for g, t, lp in zip(group, top, logp):
                tgt = [v for v in g['bow'] if g['idf'].get(v, 0) > 3.0]
                if tgt:
                    recall50.append(len(set(tgt) & set(t)) / min(len(tgt), 50))
                bow_loss.append(-lp[g['bow']].mean().item())
    model.train()
    per = {}
    for a, p, l in zip(acts, preds, langs):
        for key in (M.ACTS[a], f'{l}'):
            d = per.setdefault(key, [0, 0])
            d[0] += a == p
            d[1] += 1
    confusion = [[0] * len(M.ACTS) for _ in M.ACTS]
    for a, p in zip(acts, preds):
        confusion[a][p] += 1
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {'act_accuracy': sum(a == p for a, p in zip(acts, preds)) / len(acts),
            'act_recall': {k: round(v[0] / v[1], 4) for k, v in per.items()}, 'confusion': confusion,
            'carry_precision': round(prec, 4), 'carry_recall': round(rec, 4), 'carry_f1': round(2 * prec * rec / max(prec + rec, 1e-9), 4),
            'bow_content_recall_at_50': round(float(np.mean(recall50)), 4), 'bow_loss': round(float(np.mean(bow_loss)), 4), 'count': len(items)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--franok-embed', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--distill-minutes', type=float, default=8)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'train.log', 'a')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = 'cuda'
    enc = Encoder(a.tokenizer)
    rows = [json.loads(l) for l in open(a.data)]
    held = lambda r: int(hashlib.md5(r['id'].replace('-tr', '').encode()).hexdigest(), 16) % 20 == 0
    log(f'rows {len(rows)}, held out {sum(map(held, rows))}')

    model = M.Thread().to(device)
    with torch.no_grad():
        model.embed.weight.copy_(pca_embedding(a.franok_embed).to(device))
    log(f'parameters {M.parameters(model)}')

    texts = set()
    for r in rows:
        if held(r):
            continue
        texts |= {r['message'], r['standalone'], r['reply'][:500]} | {t['text'][:500] for t in r['history']}
    texts = sorted(t for t in texts if t.strip())
    rng.shuffle(texts)
    distill(model, texts[:300000], enc, device, a.distill_minutes, log)

    # reply vocabulary targets with IDF weights
    reply_ids = {}
    df = np.zeros(M.VOCAB)
    for r in rows:
        ids = [v for v in enc(r['reply'])[0][:REPLY_TOKENS] if v >= 16]
        reply_ids[r['id']] = sorted(set(ids))
        df[reply_ids[r['id']]] += 1
    idf = np.log(len(rows) / (1 + df))
    idf_map = {v: float(idf[v]) for v in range(M.VOCAB)}
    weight_vec = torch.tensor(np.clip(idf, 0.5, None), dtype=torch.float32, device=device)

    def make(r, history=None, act=None, keep_carry=False):
        e = example(r, enc, history, carry=True if keep_carry else None)
        e.update(act=M.ACTS.index(act or r['act']), lang=r['lang'], bow=reply_ids[r['id']], idf=idf_map)
        if history is not None and not keep_carry:
            e['carry'] = [-1.0 if c < 0 else 0.0 for c in e['carry']]
        return e

    train_items, val_items = [], []
    for r in rows:
        if r['act'] not in M.ACTS or not reply_ids[r['id']]:
            continue
        (val_items if held(r) else train_items).append(make(r))
    # unrelated-history negatives: a first message placed after someone else's conversation is still a new request
    fresh = [r for r in rows if not r['history'] and r['act'] == 'new' and not held(r)]
    others = [r for r in rows if len(r['history']) >= 2 and not held(r)]
    for r in rng.sample(fresh, min(len(fresh), 5000)):
        o = rng.choice(others)
        if o['lang'] == r['lang']:
            train_items.append(make(r, history=o['history'] + [{'role': 'user', 'text': o['message']}, {'role': 'assistant', 'text': o['reply'][:700]}], act='new'))
    # Short chats. Real conversations with Franok are one or two short exchanges, while most training windows carry
    # long assistant turns. Half of the follow-ups also appear with only their last exchange and that reply cut to
    # two sentences, kept only when a word the message refers back to survives the cut.
    def cut(text):
        return ' '.join(re.split(r'(?<=[.!?])\s+', text.strip())[:2])[:260]

    def short(h):
        return [dict(t, text=cut(t['text']) if t['role'] == 'assistant' else t['text']) for t in h[-2:]]

    n_short = 0
    for r in rows:
        if held(r) or r['act'] not in M.ACTS or r['act'] in ('new', 'switch') or len(r['history']) < 2 or not reply_ids[r['id']]:
            continue
        if rng.random() < 0.5:
            continue
        e = make(r, history=short(r['history']), keep_carry=True)
        if r['act'] in ('follow', 'deeper', 'simpler', 'correct') and not any(c > 0 for c in e['carry']):
            continue
        train_items.append(e)
        n_short += 1
    # Unrelated questions after a short chat: a self-contained question (a first message, or the teacher's standalone
    # rewrite of a follow-up) placed after another conversation's last exchange starts a new topic.
    pool = [r for r in rows if not held(r) and r['act'] in M.ACTS and reply_ids[r['id']] and (r.get('standalone') or not r['history'])]
    hosts = [r for r in rows if r['history'] and not held(r)]
    n_new = 0
    for r in rng.sample(pool, min(len(pool), 16000)):
        o = rng.choice(hosts)
        if o['lang'] != r['lang'] or o['id'] == r['id']:
            continue
        h = short(o['history'] + [{'role': 'user', 'text': o['message']}, {'role': 'assistant', 'text': o['reply']}])
        train_items.append(make(dict(r, message=r.get('standalone') or r['message']), history=h, act='new'))
        n_new += 1
    log(f'short-chat views {n_short}, unrelated new {n_new}')
    counts = np.bincount([e['act'] for e in train_items], minlength=len(M.ACTS))
    log('train acts ' + json.dumps(dict(zip(M.ACTS, counts.tolist()))) + f' val {len(val_items)}')
    act_weight = torch.tensor((counts.sum() / np.maximum(counts, 1) / len(M.ACTS)) ** 0.5, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)
    total = a.epochs * math.ceil(len(train_items) / 128)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    best, step = None, 0
    for epoch in range(a.epochs):
        for group in batches(train_items, 128, rng):
            ids, seg, mask, carry = collate(group, device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                act, c, bow, _ = model(ids, seg, mask)
            act_t = torch.tensor([g['act'] for g in group], device=device)
            l_act = F.cross_entropy(act.float(), act_t, weight=act_weight, label_smoothing=0.05)
            valid = carry >= 0
            l_carry = F.binary_cross_entropy_with_logits(c.float()[valid], carry[valid], pos_weight=torch.tensor(4.0, device=device)) if valid.any() else act.sum() * 0
            logp = F.log_softmax(bow.float(), -1)
            l_bow = torch.stack([-(logp[i, g['bow']] * weight_vec[g['bow']]).sum() / weight_vec[g['bow']].sum() for i, g in enumerate(group)]).mean()
            loss = l_act + 0.7 * l_carry + 0.25 * l_bow
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0:
                log(f'step {step} act {l_act.item():.3f} carry {l_carry.item():.3f} bow {l_bow.item():.3f}')
        m = evaluate(model, val_items, device)
        log(f'epoch {epoch} ' + json.dumps({k: v for k, v in m.items() if k not in ('confusion', 'act_recall')}))
        score = m['act_accuracy'] + m['carry_f1'] + m['bow_content_recall_at_50']
        if best is None or score > best[0]:
            best = (score, m)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / 'thread.pt')
    best[1]['acts'] = M.ACTS
    (out / 'metrics.json').write_text(json.dumps(best[1], indent=1) + '\n')
    log('BEST ' + json.dumps(best[1]['act_recall']))
    log('TRAIN-DONE')


if __name__ == '__main__':
    main()
