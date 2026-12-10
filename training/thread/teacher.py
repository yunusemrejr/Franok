"""Teacher annotations for the Thread layer with Qwen3-30B-A3B-Instruct-2507 in vLLM.

Three passes over the conversation windows from training.thread.data:
  label      act, standalone rewrite and carried terms for every natural window;
  synth      new follow-ups written to order, so the rare acts (simpler, rewrite, switch, correct, social) are
             as common as the frequent ones, each with a short reply;
  translate  a share of both into Turkish, so the layer reads Turkish follow-ups too.
Output rows keep the window fields and add "act", "standalone", "carry", "origin" ("label" | "synth") and "lang".

usage: /content/vllm/bin/python -m training.thread.teacher --windows W.jsonl --out DIR [--synth-per-act 1800] [--translate 9000]
"""
import argparse
import json
import random
import re
from pathlib import Path

MODEL = 'Qwen/Qwen3-30B-A3B-Instruct-2507'
ACTS = {
    'new': 'a self-contained request that does not need the conversation to be understood',
    'follow': 'a further question on the same topic that needs the conversation to be understood (a pronoun such as "it", '
              'an ellipsis such as "and the smallest?", "what about X?")',
    'deeper': 'asks for more detail, more examples, or to continue or expand the previous answer',
    'simpler': 'asks to explain the previous answer again more simply, at another level, or in another way because it was unclear',
    'rewrite': 'asks to change the previous assistant reply itself: shorter, longer, funnier, as a list, a summary, another tone, '
               'translated, turned into a poem or haiku, or continued',
    'switch': 'explicitly leaves the topic and asks about something unrelated ("let\'s talk about something else", "new question:")',
    'correct': 'says the previous answer was wrong or missed the point, or clarifies what the user meant earlier',
    'social': 'thanks, greetings, small talk or reactions, with no new request',
}
ACT_LIST = '\n'.join(f'- {k}: {v}' for k, v in ACTS.items())


def show(history, message=None):
    lines = [f'{"User" if t["role"] == "user" else "Assistant"}: {t["text"]}' for t in history]
    if message is not None:
        lines.append(f'User (latest): {message}')
    return '\n'.join(lines) or '(no earlier turns)'


def label_prompt(w):
    return [{'role': 'user', 'content': f"""You annotate the latest user message of a chat.

Conversation:
{show(w['history'], w['message'])}

Acts:
{ACT_LIST}

Return only JSON: {{"act": "<one act>", "standalone": "<the latest message rewritten so it is understood without the conversation, in its own language, as close to the original wording as possible; copy it if it is already standalone>", "carry": ["<words or short phrases copied exactly from the earlier turns that the standalone version needed>"]}}"""}]


def synth_prompt(w, act):
    history = w['history'] + [{'role': 'user', 'text': w['message']}, {'role': 'assistant', 'text': w['reply'][:700]}]
    reply_rule = {
        'rewrite': 'the previous assistant reply transformed as asked',
        'social': 'one or two friendly sentences',
        'switch': 'a helpful answer to the new topic only',
    }.get(act, 'a helpful, specific answer')
    return [{'role': 'user', 'content': f"""Here is a chat between a user and an assistant.

{show(history[-6:])}

Write the user's next message so that its act is "{act}": {ACTS[act]}.
Write it the way people really type in a chat: often short, sometimes informal. Vary the wording; do not start with "Can you".
Then write the assistant's reply: {reply_rule}, at most 70 words, plain text.

Return only JSON: {{"message": "...", "standalone": "<the message rewritten so it is understood without the conversation>", "carry": ["<words or short phrases copied exactly from the earlier turns that the standalone version needed>"], "reply": "..."}}"""}]


def translate_prompt(row):
    item = {'history': [t['text'] for t in row['history']], 'message': row['message'], 'standalone': row['standalone'],
            'carry': row['carry'], 'reply': row['reply'][:900]}
    return [{'role': 'user', 'content': f"""Translate every string in this JSON into natural, fluent Turkish, the way a Turkish speaker would write in a chat. Keep the keys, the list lengths and the order. Each "carry" item must be the exact Turkish words used for it in the translated history. Keep code, numbers and names as they are.

{json.dumps(item, ensure_ascii=False)}

Return only the translated JSON."""}]


def parse(text):
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def clean_carry(carry, history):
    seen = ' '.join(t['text'] for t in history).lower()
    return [c.strip() for c in carry if isinstance(c, str) and c.strip() and c.strip().lower() in seen][:6] if isinstance(carry, list) else []


def run(llm, prompts, temperature, max_tokens):
    from vllm import SamplingParams
    params = SamplingParams(temperature=temperature, top_p=0.9, max_tokens=max_tokens, seed=11)
    outs = llm.chat(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--windows', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--synth-per-act', type=int, default=1800)
    ap.add_argument('--translate', type=int, default=9000)
    ap.add_argument('--limit', type=int, default=0, help='first N windows only (smoke test)')
    a = ap.parse_args()
    from vllm import LLM
    rng = random.Random(5)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    windows = [json.loads(l) for l in open(a.windows)]
    if a.limit:
        windows = windows[:a.limit]
    llm = LLM(model=MODEL, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.9, enable_prefix_caching=True)

    english = [w for w in windows if w['lang'] == 'en']
    rows, bad = [], 0
    for w, text in zip(windows, run(llm, [label_prompt(w) for w in windows], 0.2, 300)):
        j = parse(text)
        if not j or j.get('act') not in ACTS or not isinstance(j.get('standalone'), str):
            bad += 1
            continue
        rows.append({**w, 'act': j['act'], 'standalone': j['standalone'].strip(), 'carry': clean_carry(j.get('carry'), w['history']),
                     'origin': 'label'})
    print(f'label: {len(rows)} kept, {bad} unparsed', flush=True)

    seeds = [w for w in english if w['src'] in ('smoltalk', 'ultrachat', 'qrecc')]
    jobs = [(rng.choice(seeds), act) for act in ACTS for _ in range(a.synth_per_act if not a.limit else 8)]
    synth, bad = [], 0
    for (w, act), text in zip(jobs, run(llm, [synth_prompt(w, act) for w, act in jobs], 0.9, 400)):
        j = parse(text)
        if not j or not all(isinstance(j.get(k), str) and j[k].strip() for k in ('message', 'standalone', 'reply')):
            bad += 1
            continue
        history = (w['history'] + [{'role': 'user', 'text': w['message']}, {'role': 'assistant', 'text': w['reply'][:700]}])[-6:]
        synth.append({'id': f'synth-{act}-{len(synth)}', 'src': 'synth', 'lang': 'en', 'history': history, 'message': j['message'].strip(),
                      'reply': j['reply'].strip(), 'rewrite': None, 'act': act, 'standalone': j['standalone'].strip(),
                      'carry': clean_carry(j.get('carry'), history), 'origin': 'synth'})
    print(f'synth: {len(synth)} kept, {bad} unparsed', flush=True)
    rows += synth

    pool = [r for r in rows if r['lang'] == 'en']
    rng.shuffle(pool)
    picked = pool[:a.translate if not a.limit else 16]
    turkish, bad = [], 0
    for r, text in zip(picked, run(llm, [translate_prompt(r) for r in picked], 0.3, 1400)):
        j = parse(text)
        ok = j and isinstance(j.get('history'), list) and len(j['history']) == len(r['history']) and all(
            isinstance(j.get(k), str) and j[k].strip() for k in ('message', 'standalone', 'reply'))
        if not ok or not all(isinstance(t, str) and t.strip() for t in j['history']):
            bad += 1
            continue
        history = [{'role': t['role'], 'text': x.strip()} for t, x in zip(r['history'], j['history'])]
        turkish.append({**r, 'id': r['id'] + '-tr', 'lang': 'tr', 'history': history, 'message': j['message'].strip(),
                        'standalone': j['standalone'].strip(), 'reply': j['reply'].strip(), 'rewrite': None,
                        'carry': clean_carry(j.get('carry'), history)})
    print(f'translate: {len(turkish)} kept, {bad} unparsed', flush=True)
    rows += turkish

    with open(out / 'annotated.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    counts = {}
    for r in rows:
        counts[(r['lang'], r['act'])] = counts.get((r['lang'], r['act']), 0) + 1
    print('ACTS', json.dumps({f'{l}/{k}': v for (l, k), v in sorted(counts.items())}))
    print('TEACHER-DONE', len(rows))


if __name__ == '__main__':
    main()
