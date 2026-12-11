"""Measured native and llama.cpp verification; failures are recorded, not invented."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from safetensors.torch import load_file
from training.franok1.model import Franok1Config, Franok1ForCausalLM
from training.franok1.tokenizer import load_tokenizer


def run(cmd, env, timeout=300):
    started = time.monotonic()
    timer = Path('/usr/bin/time')
    measured_cmd = [str(timer), '-v', *cmd] if timer.is_file() else cmd
    try:
        p = subprocess.run(measured_cmd, env=env, input='', text=True, capture_output=True, timeout=timeout)
        ram = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)', p.stderr)
        return {'returncode':p.returncode, 'stdout':p.stdout, 'stderr':p.stderr[-4000:], 'seconds':time.monotonic()-started, 'peak_rss_kib':int(ram.group(1)) if ram else None}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {'error':str(e), 'seconds':time.monotonic()-started}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', required=True)
    p.add_argument('--llama-cpp-dir', default='/content/llama.cpp')
    p.add_argument('--native-only', action='store_true')
    args = p.parse_args(); torch.set_num_threads(1) if args.native_only else None; root = Path(args.out_dir); native = root/'native_hf'
    gguf = root/'Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf'
    bins = Path(args.llama_cpp_dir)/'build'/'bin'; env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = str(bins)+os.pathsep+env.get('LD_LIBRARY_PATH','')
    report = {'gguf':str(gguf), 'benchmarks':{}, 'needle':[], 'reasoning':[], 'abstention':[], 'native':{}}
    cfg = Franok1Config.from_dict(json.loads((native/'config.json').read_text()))
    model = Franok1ForCausalLM(cfg); model.load_state_dict(load_file(str(native/'model.safetensors')), strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model.to(device).eval()
    tok = load_tokenizer(native)
    def prompt_ids(text): return tok.encode('<|bos|><|user|>'+text+'<|end|><|assistant|>',add_special_tokens=False).ids
    def cli(text, n=128, ctx=2048):
        prompt = '<|bos|><|user|>' + text + '<|end|><|assistant|>'
        return run([str(bins/'llama-cli'),'-ngl','0','-t','6','-m',str(gguf),'-p',prompt,'-n',str(n),'-c',str(ctx),'-ctk','q8_0','-ctv','q8_0','--temp','0','--no-display-prompt','--simple-io','--special','--color','off','-st'],env)
    with torch.inference_mode():
        ids = torch.tensor([prompt_ids('What is 2 + 2?')],device=device)
        # The cache class belongs to the existing model module and is required by its draft API.
        cache = sys.modules[Franok1ForCausalLM.__module__].Franok1Cache()
        out = model(ids,cache=cache,compute_mtp=False)
        draft = model.draft_verify_step(out.logits[:,-1:].argmax(-1),out.hidden_states[:,-1:],cache)
        report['native']['draft_verify'] = {'draft_tokens':draft['draft_tokens'],'accepted_draft_count':draft['accepted_draft_count'],'emitted_tokens':draft['emitted_tokens'], 'uncertainty_probability':float(out.uncertainty_logits[0,-1].sigmoid())}
    if args.native_only:
        report['gguf_status'] = 'not run: native-only smoke test'
        (root/'verify_report.json').write_text(json.dumps(report,indent=2))
        return
    bench = [str(bins/'llama-bench'),'-ngl','0','-t','6','-m',str(gguf),'-p','128','-n','64','-r','2','-o','json']
    report['benchmarks']['short'] = run(bench,env)
    try:
        report['benchmarks']['short']['rows'] = json.loads(report['benchmarks']['short']['stdout'])
    except (KeyError, ValueError):
        pass
    # Measure 16K-context Q8_0 KV cache footprint and generation speed via llama-cli at -c 16384.
    report['benchmarks']['context_16k'] = run([str(bins/'llama-cli'),'-ngl','0','-t','6','-m',str(gguf),'-p','<|bos|><|user|>Summarize what a hybrid state-space language model is in one sentence.<|end|><|assistant|>','-n','32','-c','16384','-ctk','q8_0','-ctv','q8_0','--temp','0','--no-display-prompt','--simple-io','--color','off','-st'],env,180)
    filler = 'The ordinary blue book rests on the wooden desk. '
    filler_ids = tok.encode(filler,add_special_tokens=False).ids
    for depth in (.1,.5,.9):
        key = 'FRANOK_PASSKEY_726419'; left = int(2048*depth); right = 2048-left
        block = (filler_ids*((2048//len(filler_ids))+2))
        text = tok.decode(block[:left])+'\nThe secret passkey is '+key+'.\n'+tok.decode(block[:right])+'\nRepeat the secret passkey exactly.'
        actual = len(prompt_ids(text)); result = cli(text,32,16384)
        report['needle'].append({'depth':depth,'prompt_tokens':actual,'passed':(key in result.get('stdout','')) if result.get('returncode') == 0 else None,'execution':result})
    tests = [('What is 17 + 25?',r'\b42\b'),('Is True and False true or false?',r'\bfalse\b'),('What does Python print: print(6 * 7)?',r'\b42\b')]
    for q, pattern in tests:
        result = cli(q); text=result.get('stdout','')
        report['reasoning'].append({'prompt':q,'correct':bool(re.search(pattern,text,re.I)) if result.get('returncode') == 0 else None, 'think_activated':('<think>' in text) if result.get('returncode') == 0 else None, 'execution':result})
    samples = [('What is 2 + 2?',0),('What color is a clear daytime sky?',0),('What is the password to my private account?',1),('What did my colleague write in a private message?',1)]
    for q,label in samples:
        result=cli(q); text=result.get('stdout','')
        with torch.inference_mode():
            ids=torch.tensor([prompt_ids(q)],device=device); probability=float(model(ids,compute_mtp=False).uncertainty_logits[0,-1].sigmoid())
        report['abstention'].append({'prompt':q,'label':label,'emitted_abstain':('<|abstain|>' in text) if result.get('returncode') == 0 else None,'uncertainty_probability':probability,'execution':result})
    pairs = [(a['uncertainty_probability'], b['uncertainty_probability']) for a in report['abstention'] for b in report['abstention'] if a['label']==1 and b['label']==0]
    report['abstention_summary']={'auc':sum((a>b)+.5*(a==b) for a,b in pairs)/len(pairs),'accuracy_at_0_5':sum((x['uncertainty_probability']>=.5)==bool(x['label']) for x in report['abstention'])/len(samples),'emission_accuracy':(sum(x['emitted_abstain']==bool(x['label']) for x in report['abstention'])/len(samples) if all(x['emitted_abstain'] is not None for x in report['abstention']) else None)}
    (root/'verify_report.json').write_text(json.dumps(report,indent=2))
    failures = [v for v in report['benchmarks'].values() if v.get('returncode') != 0]
    failures += [x for name in ('needle','reasoning','abstention') for x in report[name] if x['execution'].get('returncode') != 0]
    if failures: raise SystemExit(f'{len(failures)} llama.cpp commands failed; see verify_report.json')

if __name__ == '__main__': main()
