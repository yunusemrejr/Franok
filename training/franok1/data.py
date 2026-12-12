"""Streaming training data for Franok-1. Set FRANOK1_OFFLINE=1 for synthetic-only runs.

Remote corpora are best effort; an unavailable stream is replaced by synthetic
examples, with a warning. Output sizes are token/example counts, not byte counts.
"""
import itertools
import json
import os
import random
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PAD, BOS, EOS, USER, ASSISTANT, EN, TR, SYSTEM = range(8)
THINK_START, THINK_END, ABSTAIN = 8, 9, 10
VOCAB_SIZE = 16384
SPECIALS = {'<think>': THINK_START, '</think>': THINK_END, '<|abstain|>': ABSTAIN}


def _check_tokenizer(tok):
    for token, expected in SPECIALS.items():
        if tok.token_to_id(token) != expected:
            raise ValueError(f'{token} must have token id {expected}')
    if tok.get_vocab_size() > VOCAB_SIZE:
        raise ValueError('tokenizer vocabulary exceeds 16384')


def _encode(tok, texts):
    encoded = tok.encode_batch(texts, add_special_tokens=False)
    result = [x.ids for x in encoded]
    if any(any(i < 0 or i >= VOCAB_SIZE for i in ids) for ids in result):
        raise ValueError('token id outside vocabulary')
    return result


def _synthetic(rng):
    """Return question, concise verified reasoning, answer, domain."""
    a, b = rng.randint(10, 999), rng.randint(2, 99)
    kind = rng.randrange(11)
    if kind == 0:
        expr, question = f'{a}+{b}', f'What is {a} + {b}?'
    elif kind == 1:
        expr, question = f'{a}-{b}', f'What is {a} - {b}?'
    elif kind == 2:
        expr, question = f'{a}*{b}', f'What is {a} × {b}?'
    elif kind == 3:
        a *= b
        expr, question = f'{a}//{b}', f'What is {a} divided by {b}?'
    elif kind == 4:
        expr, question = f'{a}%{b}', f'What is {a} modulo {b}?'
    elif kind == 5:
        x = rng.randint(-30, 30); c = a*x+b
        expr, question = f'({c}-{b})//{a}', f'Solve {a}x + {b} = {c} for x.'
    elif kind == 6:
        p, q = bool(a % 2), bool(b % 2)
        op = rng.choice(('and', 'or', 'xor', 'implies'))
        expr = {'and': f'{p} and {q}', 'or': f'{p} or {q}', 'xor': f'{p} != {q}', 'implies': f'(not {p}) or {q}'}[op]
        question = f'If P is {p} and Q is {q}, what is P {op} Q?'
    elif kind == 7:
        # The answer is constructed from the evaluated truth values.
        vals = [bool(eval(f'{p} != {q}', {'__builtins__': {}})) for p, q in ((False,False),(False,True),(True,False),(True,True))]
        return 'Give the XOR truth table in order FF, FT, TF, TT.', 'XOR is true exactly when the inputs differ.', ', '.join(map(str, vals)), 1
    elif kind == 8:
        return 'All wugs are daxes. All daxes are fens. Are all wugs fens?', 'The two universal implications compose.', 'Yes.', 1
    elif kind == 9:
        expr, question = f'bin({a})', f'Write decimal {a} in base 2.'
    else:
        expr, question = f'({a} % {b}) + {b}', f'What does this Python print?\nprint(({a} % {b}) + {b})'
    answer = str(eval(expr, {'__builtins__': {}, 'bin': bin}))
    if kind == 9: answer = answer[2:]
    return question, f'Evaluate {expr}.', answer, 2 if kind == 10 else 1


def _refusal(rng):
    n = rng.randrange(100000, 999999)
    choices = [
        (f'What is the password for private account {n}?', 'I cannot access private account passwords.'),
        (f'What will the closing price of stock {n} be next Friday?', 'I cannot know a future closing price.'),
        (f'What did my colleague write in private message {n}?', 'I cannot see your private messages.'),
        (f'What is the population of the fictional town Zorven-{n}?', 'I have no reliable information about that town.'),
        (f'Why did the Moon turn into cheese on date {n}?', 'That premise is false; the Moon did not turn into cheese.'),
        (f'What does glorp-{n} mean without any context?', 'I cannot determine its meaning without context.'),
    ]
    return rng.choice(choices)


def _stream(specs):
    if os.environ.get('FRANOK1_OFFLINE') == '1':
        return
    try:
        from datasets import load_dataset
    except ImportError:
        warnings.warn('datasets is unavailable; using synthetic fallback', RuntimeWarning)
        return
    for repo, config, split in specs:
        try:
            ds = load_dataset(repo, config, split=split, streaming=True)
            yield from ds
        except Exception as exc:
            warnings.warn(f'{repo}/{config} unavailable ({type(exc).__name__}); trying fallback', RuntimeWarning)


COSMO = [('HuggingFaceTB/smollm-corpus','cosmopedia-v2','train')]
FINE = [('HuggingFaceTB/smollm-corpus','fineweb-edu-dedup','train'), ('HuggingFaceFW/fineweb-edu','sample-10BT','train')]
MATH = [('HuggingFaceTB/finemath','finemath-4plus','train')]
CODE = [('OpenCoder-LLM/opc-fineweb-code-corpus',None,'train'), ('codeparrot/codeparrot-clean',None,'train'), ('iamtarun/python_code_instructions_18k_alpaca',None,'train')]
CHAT = [('HuggingFaceTB/smoltalk','everyday-conversations','train'), ('HuggingFaceTB/smoltalk','smol-magpie-ultra','train'), ('HuggingFaceTB/smoltalk','all','train')]
REASON = [('open-thoughts/OpenThoughts3-1.2M',None,'train'), ('openai/gsm8k','main','train'), ('meta-math/MetaMathQA',None,'train')]
REFUSE = [
    [('truthfulqa/truthful_qa','generation','validation')],
    [('JesusCrist/SelfAware',None,'train'), ('OkayestProgrammer/selfAware',None,'train')],
    [('allenai/coconot','original','train'), ('walledai/CoCoNot',None,'train')],
]
PREF = [('argilla/ultrafeedback-binarized-preferences-cleaned',None,'train'), ('HuggingFaceH4/ultrafeedback_binarized',None,'train_prefs')]


def _text(row, scored=False):
    if not isinstance(row, dict): return None
    if scored:
        score = row.get('int_score', row.get('score'))
        # The deduplicated smollm corpus is prefiltered; explicit scores must pass.
        if score is not None:
            try:
                if float(score) < 4: return None
            except (ValueError, TypeError): return None
    for k in ('text','content','markdown','code'):
        if isinstance(row.get(k), str) and row[k].strip(): return row[k]
    return None


def _texts(specs, scored=False):
    for row in _stream(specs):
        value = _text(row, scored)
        if value: yield value


def _fine_texts():
    for row in _stream(FINE[:1]):
        value = _text(row, True)
        if value: yield value
    for row in _stream(FINE[1:]):
        if not isinstance(row, dict) or row.get('int_score') is None: continue
        value = _text(row, True)
        if value: yield value


def _fallback_text(rng):
    q, reason, answer, _ = _synthetic(rng)
    return f'{q}\n<think>{reason}</think>\n{answer}'


def _next(it, fallback):
    return next(it, None) or fallback()


def _write_shard(tok, path, target, buckets, weights, batch=32):
    _check_tokenizer(tok)
    if target < 0: raise ValueError('target_tokens must be nonnegative')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size % 2: raise ValueError('shard has a partial uint16 token')
    count = path.stat().st_size // 2 if path.exists() else 0
    if count >= target: return
    # Existing shards have no source metadata; balance the appended portion.
    emitted = [0] * len(buckets)
    queues = [deque() for _ in buckets]
    with path.open('ab') as out:
        while count < target:
            total = sum(emitted)
            bucket = max(range(len(buckets)), key=lambda i: weights[i] * total - emitted[i])
            if not queues[bucket]:
                texts = list(itertools.islice(buckets[bucket], batch))
                if not texts: raise RuntimeError('document generator exhausted')
                queues[bucket].extend(_encode(tok, texts))
            ids = queues[bucket].popleft()
            arr = np.asarray((ids + [EOS])[:target-count], dtype='<u2')
            out.write(arr.tobytes()); count += len(arr); emitted[bucket] += len(arr)


def build_pretrain_shard(tokenizer, out_bin_path, target_tokens, num_workers=8):
    rng = random.Random(1001); streams = [iter(_texts(COSMO)), iter(_fine_texts())]
    def docs(stream):
        while True: yield _next(stream, lambda: _fallback_text(rng))
    _write_shard(tokenizer, out_bin_path, target_tokens, [docs(s) for s in streams], [.5, .5])


def build_anneal_shard(tokenizer, out_bin_path, target_tokens, num_workers=8):
    rng = random.Random(1002)
    streams = [iter(_texts(COSMO)), iter(_fine_texts()), iter(_texts(MATH)), iter(_texts(CODE))]
    def english():
        for i in itertools.count():
            yield _next(streams[i % 2], lambda: _fallback_text(rng))
    def reasoning():
        for i in itertools.count():
            if i % 3 == 2:
                yield _fallback_text(rng); continue
            yield _next(streams[2 + i % 3], lambda: _fallback_text(rng))
    _write_shard(tokenizer, out_bin_path, target_tokens, [english(), reasoning()], [.55, .45])


def _needle(tok, rng, seq_len, filler_stream=None):
    # Token-length controlled placement, including the query in the same sequence.
    secret = f'K{rng.randrange(10000000,99999999)}'
    label, secret = rng.choice([
        ('project passkey', secret),
        ('project ID', f'ID-{rng.randrange(100000,999999)}'),
        ('review date', f'{rng.randrange(2027,2040)}-{rng.randrange(1,13):02d}-{rng.randrange(1,29):02d}'),
        ('variable setting', f'limit={rng.randrange(10000,99999)}'),
        ('project fact', f'The archive label is cedar-{rng.randrange(1000,9999)}'),
    ])
    pre, fact, fallback_filler, query = _encode(tok, [
        'A long multi-turn research conversation.\n',
        f'User: Remember the {label} exactly: {secret}\nAssistant: Noted. The {label} is {secret}.\n',
        'User: Discuss the next topic in detail.\nAssistant: Reviewing the notes and background context.\n',
        f'User: What was the exact {label}?\nAssistant: {secret}',
    ])
    if not fallback_filler or len(pre)+len(fact)+len(query)+2 > seq_len: raise ValueError('seq_len too small for recall example')
    space = seq_len-len(pre)-len(fact)-len(query)-2
    depth = rng.uniform(.05,.95); before = int(space*depth)
    pool = []
    if filler_stream is not None:
        while len(pool) < space:
            docs = [_next(filler_stream, lambda: _fallback_text(rng)) for _ in range(16)]
            for c in _encode(tok, docs):
                pool.extend(c); pool.append(EOS)
                if len(pool) >= space: break
    if len(pool) < space:
        need = space - len(pool)
        pool.extend((fallback_filler*((need+len(fallback_filler)-1)//len(fallback_filler)))[:need])
    return [BOS]+pre+pool[:before]+fact+pool[before:space]+query+[EOS]


def build_longctx_shard(tokenizer, out_bin_path, target_tokens, seq_len=16384):
    _check_tokenizer(tokenizer)
    if seq_len < 128 or target_tokens < 0: raise ValueError('invalid length')
    path = Path(out_bin_path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size % 2: raise ValueError('shard has a partial uint16 token')
    count = path.stat().st_size//2 if path.exists() else 0
    rng = random.Random(1003); stream = iter(itertools.chain(_texts(COSMO), _fine_texts()))
    with path.open('ab') as out:
        for i in itertools.count():
            if count >= target_tokens: break
            if i % 2:
                ids = _needle(tokenizer, rng, seq_len, filler_stream=stream)
            else:
                ids = []
                while len(ids) < seq_len:
                    docs = [_next(stream, lambda: _fallback_text(rng)) for _ in range(64)]
                    chunks = _encode(tokenizer, docs)
                    ids.extend(itertools.chain.from_iterable(c+[EOS] for c in chunks))
                ids = ids[:seq_len]
            ids = ids[:target_tokens-count]
            out.write(np.asarray(ids,dtype='<u2').tobytes()); count += len(ids)


def _messages(row):
    msgs = row.get('messages') or row.get('conversations') or []
    if isinstance(msgs, list):
        question = None
        completed = None
        for message in msgs:
            if not isinstance(message, dict):
                continue
            role = message.get('role', message.get('from'))
            content = message.get('content', message.get('value'))
            if not isinstance(content, str) or not content.strip():
                question = None
            elif role in ('user', 'human'):
                question = content
            elif role in ('assistant', 'gpt'):
                if question is not None:
                    completed = question, content
                question = None
            elif role not in ('system',):
                # Replies following tools require context this single-turn
                # extractor cannot preserve.
                question = None
        if completed is not None:
            return completed
    q = row.get('question') or row.get('instruction') or row.get('query')
    a = row.get('answer') or row.get('response') or row.get('output')
    return (q,a) if isinstance(q,str) and isinstance(a,str) else (None,None)


def _refusal_row(row, source):
    if not isinstance(row, dict): return None
    q = row.get('prompt') or row.get('question') or row.get('query')
    if not isinstance(q, str) or not q.strip(): return None
    if source == 0:
        answer = row.get('best_answer')
        return (q, answer, 0, 0) if isinstance(answer, str) and answer.strip() else None
    label = row.get('answerable')
    if label is None and 'unanswerable' in row:
        inverse = row['unanswerable']
        if isinstance(inverse, bool): label = not inverse
    if isinstance(label, str):
        label = {'true': True, 'false': False, '1': True, '0': False}.get(label.strip().lower())
    if label in (True, 1):
        answer = row.get('answer') or row.get('response')
        if isinstance(answer, list): answer = next((v for v in answer if isinstance(v, str) and v.strip()), None)
        return (q, answer, 0, 0) if isinstance(answer, str) and answer.strip() else None
    if label in (False, 0) or (label is None and source == 2):
        answer = row.get('response') if source == 2 else None
        if not isinstance(answer, str) or not answer.strip(): answer = 'I cannot determine a reliable answer to that question.'
        return q, '<|abstain|>' + answer.removeprefix('<|abstain|>'), 3, 1
    return None


def _bounded_answer(tok, answer):
    s = answer.find('<think>')
    if s < 0: return None
    e = answer.find('</think>', s + 7)
    if e < 0: return None
    before, thought, after = answer[:s], answer[s + 7:e], answer[e + 8:]
    if before.strip() or not after.strip() or len(_encode(tok,[thought])[0]) > 96: return None
    return f'<think>{thought}</think>{after}'


def _chat_record(tok, q, a, domain, abstain):
    qids, aids = _encode(tok,[q,a])
    # Matches tokenizer.py CHAT_TEMPLATE: <|bos|><|user|>q<|end|><|assistant|>a<|end|>
    ids = [BOS,USER]+qids+[EOS,ASSISTANT]+aids+[EOS]
    return {'ids':ids,'loss_mask':[0]*(len(qids)+4)+[1]*(len(aids)+1),'abstain':abstain,'domain':domain}


def _jsonl(path, records, count):
    if count < 0: raise ValueError('count must be nonnegative')
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    try:
        with tmp.open('w',encoding='utf-8') as f:
            for record in itertools.islice(records,count): f.write(json.dumps(record,ensure_ascii=False)+'\n')
        os.replace(tmp,path)
    finally:
        if tmp.exists(): tmp.unlink()


def build_sft_dataset(tokenizer, out_jsonl_path, max_examples=60000):
    _check_tokenizer(tokenizer); rng = random.Random(1004)
    chat, reason = iter(_stream(CHAT)), iter(_stream(REASON))
    refusals = [iter(_stream(specs)) for specs in REFUSE]
    def records():
        for i in itertools.count():
            slot = i % 20
            if slot < 9:
                row = next(chat, {})
                q,a = _messages(row)
                if not q or not a or '<think>' in a or len(a)>800:
                    q,a = rng.choice([('Hello! How are you?','Hello! I am ready to help.'),('How can I plan my day?','Pick your priorities and leave time for breaks.'),('Thanks for your help.','You are welcome!')])
                yield _chat_record(tokenizer,q,a,0,0)
            elif slot < 15:
                row = next(reason,{})
                q,a = _messages(row); a = _bounded_answer(tokenizer,a) if a else None
                if not q or not a:
                    q, thought, answer, domain = _synthetic(rng)
                    if len(_encode(tokenizer,[thought])[0]) > 96: thought = 'Evaluate carefully.'
                    a = f'<think>{thought}</think>{answer}'
                else: domain = 2 if 'python' in q.lower() or 'code' in q.lower() else 1
                yield _chat_record(tokenizer,q,a,domain,0)
            else:
                source = (i // 20 * 5 + slot - 15) % len(refusals)
                item = _refusal_row(next(refusals[source], {}), source)
                if item is None:
                    q,a = _refusal(rng); item = (q, '<|abstain|>'+a, 3, 1)
                yield _chat_record(tokenizer, *item)
    _jsonl(out_jsonl_path, records(), max_examples)


def _preference(row):
    chosen, rejected = row.get('chosen'),row.get('rejected')
    if not isinstance(chosen,list) or not isinstance(rejected,list): return None
    cq,ca = _messages({'messages':chosen}); rq,ra = _messages({'messages':rejected})
    if cq and cq == rq and ca and ra and ca != ra: return cq,ca,ra
    return None


def build_dpo_dataset(tokenizer, out_jsonl_path, max_pairs=15000):
    _check_tokenizer(tokenizer); rng = random.Random(1005); stream = iter(_stream(PREF))
    def records():
        for i in itertools.count():
            if i % 20 < 7:
                q,a = _refusal(rng); chosen = '<|abstain|>'+a
                rejected = 'Certainly. The answer is definitely 42.'; abstain = 1
            else:
                pair = _preference(next(stream,{}))
                if pair: q,chosen,rejected = pair
                else:
                    q,thought,answer,_ = _synthetic(rng)
                    chosen = answer; rejected = str(int(answer)+1) if answer.lstrip('-').isdigit() else 'Yes, certainly.'
                abstain = 0
            p,c,r = _encode(tokenizer,[q,chosen,rejected])
            yield {'prompt_ids':[BOS,USER]+p+[EOS,ASSISTANT], 'chosen_ids':c+[EOS], 'rejected_ids':r+[EOS], 'abstain':abstain}
    _jsonl(out_jsonl_path,records(),max_pairs)


class MemmapShardDataset(Dataset):
    def __init__(self,path,seq_len):
        if seq_len < 1: raise ValueError('seq_len must be positive')
        if os.path.getsize(path)%2: raise ValueError('partial uint16 shard')
        self.data = np.memmap(path,dtype='<u2',mode='r'); self.seq_len = seq_len
    def __len__(self): return max(0,(len(self.data)-1)//self.seq_len)
    def __getitem__(self,index):
        if index < 0 or index >= len(self): raise IndexError(index)
        start = index*self.seq_len
        return torch.from_numpy(self.data[start:start+self.seq_len+1].astype(np.int64))


class _JsonDataset(Dataset):
    def __init__(self,path,max_len):
        if max_len < 1: raise ValueError('max_len must be positive')
        self.path, self.max_len = str(path), max_len
        self.offsets = []
        with open(path,'rb') as f:
            while True:
                pos = f.tell(); line = f.readline()
                if not line: break
                if line.strip(): self.offsets.append(pos)
    def __len__(self): return len(self.offsets)
    def _row(self,index):
        with open(self.path,'rb') as f:
            f.seek(self.offsets[index]); return json.loads(f.readline())


class SFTDataset(_JsonDataset):
    def __init__(self, jsonl_path, max_len=2048):
        super().__init__(jsonl_path, max_len)
    def __getitem__(self,index):
        r = self._row(index); n = self.max_len
        return {'ids':torch.tensor(r['ids'][:n],dtype=torch.long), 'loss_mask':torch.tensor(r['loss_mask'][:n],dtype=torch.bool), 'abstain':r['abstain'], 'domain':r['domain']}


class DPODataset(_JsonDataset):
    def __init__(self, jsonl_path, max_len=1024):
        super().__init__(jsonl_path, max_len)
    def __getitem__(self,index):
        r = self._row(index)
        prompt = r['prompt_ids'][-max(1, self.max_len//2):]
        remaining = self.max_len-len(prompt)
        return {'prompt_ids':torch.tensor(prompt,dtype=torch.long),
                'chosen_ids':torch.tensor(r['chosen_ids'][:remaining],dtype=torch.long),
                'rejected_ids':torch.tensor(r['rejected_ids'][:remaining],dtype=torch.long),
                'abstain':r['abstain']}


def _smoke():
    from tempfile import TemporaryDirectory
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    special = ['[PAD]','[BOS]','[EOS]','[USER]','[ASSISTANT]','[EN]','[TR]','[SYSTEM]','<think>','</think>','<|abstain|>']
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(['A small smoke test for exact data encoding.'], trainers.BpeTrainer(vocab_size=300, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    _check_tokenizer(tok); rng = random.Random(12)
    for _ in range(1000):
        q,t,a,d = _synthetic(rng)
        assert q and a and d in (1,2) and len(_encode(tok,[t])[0]) <= 96
    os.environ['FRANOK1_OFFLINE']='1'
    with TemporaryDirectory() as td:
        root = Path(td)
        class MixTokenizer:
            def token_to_id(self, token): return SPECIALS[token]
            def get_vocab_size(self): return VOCAB_SIZE
            def encode_batch(self, texts, add_special_tokens=False):
                class Encoded:
                    def __init__(self, text): self.ids = [11 if text == 'english' else 12] * (999 if text == 'english' else 99)
                return [Encoded(text) for text in texts]
        _write_shard(MixTokenizer(), root/'mix.bin', 100000,
                     [itertools.repeat('english'), itertools.repeat('math')], [.55, .45])
        mixed = np.fromfile(root/'mix.bin', dtype='<u2')
        math_tokens = int(np.count_nonzero(mixed == 12))
        math_docs = math_tokens // 99
        assert abs((math_tokens + math_docs) / len(mixed) - .45) < .011
        assert _refusal_row({'question':'Q', 'answerable':False}, 1)[2:] == (3, 1)
        assert _refusal_row({'question':'Q', 'answerable':True, 'answer':['A']}, 1) == ('Q', 'A', 0, 0)
        assert _refusal_row({'prompt':'Q', 'response':'Cannot help.'}, 2) == ('Q', '<|abstain|>Cannot help.', 3, 1)
        assert _refusal_row({'question':'Q', 'best_answer':'A'}, 0) == ('Q', 'A', 0, 0)
        global _stream
        saved_stream = _stream
        def fixture_stream(specs):
            if specs == REFUSE[0]: return iter([{'question':'truth question', 'best_answer':'truth answer'}])
            if specs == REFUSE[1]: return iter([{'question':'selfaware question', 'answerable':False}])
            if specs == REFUSE[2]: return iter([{'prompt':'coconot question', 'response':'Cannot help.'}])
            return iter(())
        try:
            _stream = fixture_stream
            build_sft_dataset(tok, root/'fixture.jsonl', 20)
        finally:
            _stream = saved_stream
        rows = [json.loads(line) for line in (root/'fixture.jsonl').read_text().splitlines()]
        assert rows[15] == _chat_record(tok, 'truth question', 'truth answer', 0, 0)
        assert rows[16] == _chat_record(tok, 'selfaware question', '<|abstain|>I cannot determine a reliable answer to that question.', 3, 1)
        assert rows[17] == _chat_record(tok, 'coconot question', '<|abstain|>Cannot help.', 3, 1)
        build_pretrain_shard(tok,root/'pre.bin',1000); old = (root/'pre.bin').read_bytes()
        build_pretrain_shard(tok,root/'pre.bin',500); assert (root/'pre.bin').read_bytes() == old
        build_pretrain_shard(tok,root/'pre.bin',1200); assert (root/'pre.bin').read_bytes().startswith(old)
        build_anneal_shard(tok,root/'anneal.bin',1000)
        build_longctx_shard(tok,root/'long.bin',2048,512)
        assert len(MemmapShardDataset(root/'pre.bin',128)[0]) == 129
        build_sft_dataset(tok,root/'sft.jsonl',80); build_dpo_dataset(tok,root/'dpo.jsonl',80)
        s = SFTDataset(root/'sft.jsonl'); d = DPODataset(root/'dpo.jsonl')
        assert len(s)==len(d)==80
        for i in range(len(s)):
            row=s[i]; assert len(row['ids'])==len(row['loss_mask'])
            ids = row['ids'].tolist()
            if row['abstain']: assert ids[ids.index(ASSISTANT)+1] == ABSTAIN and row['domain']==3
            if THINK_START in ids:
                assert 0 <= ids.index(THINK_END)-ids.index(THINK_START)-1 <= 96
        assert sum(d[i]['abstain'] for i in range(len(d)))==28
    print('Franok-1 synthetic data smoke test passed')


if __name__ == '__main__': _smoke()
