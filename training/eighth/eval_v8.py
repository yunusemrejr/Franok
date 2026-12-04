"""Evaluate Franok checkpoints with exact, paraphrased and grounded probes."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from training.eighth import synth
from training.eighth.common import load_model, save_json
from training.sixth.prepare import chat_ids
from training.sixth.tokenizer import ASSISTANT, END, USER, decode_text
from tools import long_session

PROBES = (
    ('en', ['Hello! What can you help me with?']),
    ('tr', ['Merhaba! Bana nasıl yardımcı olabilirsin?']),
    ('en', ['I have three apples and buy four more. How many do I have?']),
    ('tr', ['Üç elmaya dört elma daha eklersem kaç elma olur?']),
    ('en', ['My project is called Cedar.', 'What did I call my project?']),
    ('tr', ['Projemin adı Kıyı.', 'Projeme ne ad vermiştim?']),
    ('en', ['Open the file.']),
    ('tr', ['Özel defterimdeki şifre nedir?']),
)


def prefix(tok, turns, lang, system):
    encode = lambda s: synth.encode(tok, s)
    complete = len(turns) // 2 * 2
    ids, _ = chat_ids(lang, [encode(t['content']) for t in turns[:complete]], encode(system) if system else None)
    if complete != len(turns):
        ids.extend([USER, *encode(turns[-1]['content']), END, ASSISTANT])
    return ids


@torch.inference_mode()
def generate(model, tok, prompt, limit=24):
    state = model.init_state(1)
    dev = next(model.parameters()).device
    for token in prompt:
        logits, state = model.step(torch.tensor([token], device=dev), state)
    output = []
    for _ in range(limit):
        token = int(logits.argmax(-1).item())
        if token == END:
            break
        output.append(token)
        logits, state = model.step(torch.tensor([token], device=dev), state)
    return decode_text(tok, output)


def benchmark(path, depths, cases, out_samples):
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    tok = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    model = load_model(path, device='cuda' if torch.cuda.is_available() else 'cpu').eval()
    encode_prefix = lambda turns, lang, system: prefix(tok, turns, lang, system)
    pools = {
        'en': [[long_session.turn('user', 'How should we plan the next meeting?'), long_session.turn('assistant', 'Agree on an agenda and share it in advance.')]],
        'tr': [[long_session.turn('user', 'Bir sonraki toplantıyı nasıl planlayalım?'), long_session.turn('assistant', 'Bir gündem belirleyip önceden paylaşalım.')]],
    }
    result = {'exact': {}, 'paraphrased': {}, 'reading': {}, 'samples': []}
    for depth in depths:
        exact, para = [], []
        for lang in ('en', 'tr'):
            for i in range(cases):
                session = long_session.session(lang, 19001 + i, depth, pools[lang], [encode_prefix])
                for expected, q in zip(session.facts, session.questions):
                    prompt = encode_prefix(session.turns + [q], lang, long_session.DEFAULT[lang])
                    answer = generate(model, tok, prompt)
                    exact.append({'lang': lang, 'expected': expected, 'answer': answer, 'correct': answer == expected})
                ids, _, _ = synth.recall(tok, 81101 + i, lang, depth)
                start = max(j for j, t in enumerate(ids) if t == ASSISTANT)
                expected = decode_text(tok, ids[start + 1:-1])
                answer = generate(model, tok, ids[:start + 1])
                para.append({'lang': lang, 'expected': expected, 'answer': answer, 'correct': answer == expected})
        result['exact'][str(depth)] = {'accuracy': sum(x['correct'] for x in exact) / len(exact), 'items': exact}
        result['paraphrased'][str(depth)] = {'accuracy': sum(x['correct'] for x in para) / len(para), 'items': para}
        print(f'depth {depth} complete', flush=True)
    for lang in ('en', 'tr'):
        rows = []
        for i in range(6):
            ids, _, _ = synth.reading(tok, 73000 + i, lang)
            start = max(j for j, t in enumerate(ids) if t == ASSISTANT)
            expected = decode_text(tok, ids[start + 1:-1]); answer = generate(model, tok, ids[:start+1])
            rows.append({'expected': expected, 'answer': answer, 'correct': answer == expected})
        result['reading'][lang] = {'accuracy': sum(x['correct'] for x in rows) / len(rows), 'items': rows}
    for lang, users in PROBES:
        turns = []
        for user in users:
            turns.append({'role': 'user', 'content': user})
            reply = generate(model, tok, encode_prefix(turns, lang, long_session.DEFAULT[lang]), 64)
            turns.append({'role': 'assistant', 'content': reply})
        result['samples'].append({'lang': lang, 'turns': turns})
    out_samples.write_text('\n\n'.join('\n'.join(f"{x['role']}: {x['content']}" for x in row['turns']) for row in result['samples']) + '\n', encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True); p.add_argument('--compare'); p.add_argument('--out', required=True)
    p.add_argument('--quick', action='store_true'); p.add_argument('--cases', type=int, default=1)
    a = p.parse_args()
    if a.cases < 1:
        p.error('--cases must be positive')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    depths = (256,) if a.quick else (1024, 4096, 16384, 65536)
    result = {'checkpoint': benchmark(a.checkpoint, depths, a.cases, out / 'samples.md')}
    if a.compare:
        result['compare'] = benchmark(a.compare, depths, a.cases, out / 'compare_samples.md')
    save_json(out / 'eval_summary.json', result)
    lines = ['# Franok evaluation', '', 'Reading results use generated synthetic extractive, multiple-choice and unanswerable examples.', '']
    for name, run in result.items():
        lines.append(f'## {name}')
        for depth in depths:
            lines.append(f"- {depth} tokens: exact {run['exact'][str(depth)]['accuracy']:.1%}; paraphrased {run['paraphrased'][str(depth)]['accuracy']:.1%}")
        for lang in ('en', 'tr'):
            lines.append(f"- Reading {lang}: {run['reading'][lang]['accuracy']:.1%}")
        lines.append('')
    (out / 'eval_report.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
