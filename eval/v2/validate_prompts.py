#!/usr/bin/env python3
"""Validate the held-out prompt inventory and executable references."""
import ast
import collections
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
FILE = Path(__file__).with_name('prompts.jsonl')
COUNTS = {'factual_qa':(19,5),'question_understanding':(20,4),'code_gen':(17,3),'creative_writing':(13,3),'tool_decision':(20,4),'logic_algebra':(14,2),'logic_calculus':(12,2),'logic_puzzles':(13,3),'logic_cs':(14,2),'logic_trivia':(12,2),'style_pairs':(14,2)}
FIELDS = {'id','category','subcategory','variant_focus','lang','prompt','pair_id','style','grading','check','reference','rubric'}
errors=[]
def require(condition, message):
    if not condition: errors.append(message)
def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())
def strings(value):
    if isinstance(value,str): yield value
    elif isinstance(value,list):
        for v in value: yield from strings(v)
    elif isinstance(value,dict):
        for v in value.values(): yield from strings(v)
def external_strings():
    for base in ('training','docs/evaluation','tests'):
        for path in (ROOT/base).rglob('*'):
            if not path.is_file() or path.suffix not in ('.json','.jsonl','.py','.mjs','.md','.txt'): continue
            try: text=path.read_text(encoding='utf-8')
            except (UnicodeError,OSError): continue
            if path.suffix == '.json':
                try: yield from strings(json.loads(text))
                except json.JSONDecodeError: errors.append(f'Cannot parse {path.relative_to(ROOT)}')
            elif path.suffix == '.jsonl':
                for line in text.splitlines():
                    try: yield from strings(json.loads(line))
                    except json.JSONDecodeError: errors.append(f'Cannot parse JSONL {path.relative_to(ROOT)}'); break
            elif path.suffix == '.py':
                try:
                    tree=ast.parse(text)
                    for n in ast.walk(tree):
                        if isinstance(n,ast.Constant) and isinstance(n.value,str): yield n.value
                except SyntaxError:
                    print(f'WARN: skipping unparseable Python {path.relative_to(ROOT)} (likely mid-edit)', file=sys.stderr)
                    yield from text.splitlines()
            elif path.suffix == '.mjs':
                for match in re.finditer(r'''(["'`])((?:\\.|(?!\1).)*?)\1''', text):
                    yield match.group(2)
            else:
                yield from text.splitlines()

def main():
    try: lines=FILE.read_text(encoding='utf-8').splitlines()
    except OSError as exc: print(exc,file=sys.stderr); return 1
    rows=[]
    for i,line in enumerate(lines,1):
        try:
            row=json.loads(line)
            if not isinstance(row,dict): raise ValueError('row is not an object')
            rows.append(row)
        except (ValueError,TypeError) as exc: errors.append(f'line {i}: {exc}')
    require(len(lines)==len(rows)==200, f'Expected 200 JSON rows, got {len(lines)} lines and {len(rows)} objects')
    if any(set(r)!=FIELDS for r in rows):
        for i,r in enumerate(rows,1):
            if set(r)!=FIELDS: errors.append(f'line {i}: fields differ: {set(r)^FIELDS}')
        print('\n'.join(errors)); return 1
    require(len({r['id'] for r in rows})==len(rows),'Duplicate IDs')
    prompts=[norm(r['prompt']) for r in rows]
    require(len(set(prompts))==len(rows),'Duplicate normalized prompts')
    old={norm(s) for s in external_strings()}
    for r in rows: require(norm(r['prompt']) not in old,f"{r['id']}: prompt overlaps existing material")
    counts=collections.Counter((r['category'],r['lang']) for r in rows)
    for cat,(en,tr) in COUNTS.items():
        for lang,n in [('en',en),('tr',tr)]: require(counts[cat,lang]==n,f'{cat}/{lang}: expected {n}, got {counts[cat,lang]}')
    require(set(r['category'] for r in rows)==set(COUNTS),'Unexpected category')
    require(collections.Counter(r['lang'] for r in rows)=={'en':168,'tr':32},'Incorrect language totals')
    pairs=collections.defaultdict(list)
    node_cases=[]; code_count=0; regex_count=0
    for r in rows:
        ident=r['id']; cat=r['category']; check=r['check']; ref=r['reference']
        require(isinstance(r['prompt'],str) and bool(r['prompt'].strip()),f'{ident}: missing prompt')
        expected_focus='base' if cat=='creative_writing' else 'logic' if cat.startswith('logic_') or cat=='style_pairs' else 'both'
        require(r['variant_focus']==expected_focus,f'{ident}: wrong variant focus')
        if cat=='style_pairs': pairs[r['pair_id']].append(r)
        else: require(r['pair_id'] is None and r['style'] is None,f'{ident}: unexpected pair metadata')
        typ=check.get('type')
        require(typ in {'regex_any','regex_all','number','code_py','code_js','tool','creative_basic'},f'{ident}: unsupported check')
        if typ in ('regex_any','regex_all','number'):
            patterns=check.get('patterns',[]); forbid=check.get('forbid',[])
            require(bool(patterns),f'{ident}: no patterns')
            try:
                compiled=[re.compile(p,re.I) for p in patterns]; banned=[re.compile(p,re.I) for p in forbid]
                matches=[bool(p.search(ref)) for p in compiled]
                ok=all(matches) if typ=='regex_all' else any(matches)
                require(ok and not any(p.search(ref) for p in banned),f'{ident}: patterns do not accept reference')
                if typ=='number': require(isinstance(check.get('expected'),(int,float)) and math.isfinite(check['expected']) and check.get('tol',-1)>=0,f'{ident}: invalid number')
                regex_count+=1
            except (re.error,TypeError) as e: errors.append(f'{ident}: bad regex: {e}')
        if typ in ('code_py','code_js'):
            tests=check.get('tests',[]); code=check.get('reference_code',''); name=check.get('fn_name','')
            require(bool(name) and name in r['prompt'] and bool(tests) and bool(code),f'{ident}: incomplete code contract')
            cmd=[sys.executable,'-I','-c'] if typ=='code_py' else ['node','--input-type=commonjs','-e']
            try:
                result=subprocess.run(cmd+[code+'\n'+'\n'.join(tests)],cwd=ROOT,capture_output=True,text=True,timeout=5)
                require(result.returncode==0,f'{ident}: reference tests failed: {result.stderr[-500:]}')
            except (OSError,subprocess.TimeoutExpired) as exc: errors.append(f'{ident}: execution failed: {exc}')
            code_count+=1
        if typ=='tool':
            tool=check.get('expected_tool'); require(tool in {'compute','chart','timer','convert','none'},f'{ident}: invalid tool')
            if tool!='none': node_cases.append({'id':ident,'prompt':r['prompt'],'lang':r['lang'],'tool':tool})
        if typ=='creative_basic': require(all(isinstance(check.get(k),int) and check[k]>0 for k in ('min_words','max_words','min_lines')) and check['min_words']<=check['max_words'],f'{ident}: invalid creative bounds')
    require(set(pairs)=={f'pair-{i:02}' for i in range(1,9)},'Wrong pair IDs')
    for pid,ps in pairs.items():
        require(len(ps)==2 and {p['style'] for p in ps}=={'eli5','technical'} and len({p['lang'] for p in ps})==1,f'{pid}: invalid pair')
        if len(ps)==2:
            topics=[p['prompt'].split(': ',1)[-1] for p in ps]
            require(topics[0]==topics[1],f'{pid}: pair topics differ')
    q=[r for r in rows if r['category']=='question_understanding']
    require(collections.Counter((r['subcategory'],r['lang']) for r in q)=={('concept_confusion','en'):10,('concept_confusion','tr'):2,('trick_premise','en'):10,('trick_premise','tr'):2},'Wrong question subcategory split')
    require(collections.Counter(r['check']['type'] for r in rows if r['category']=='code_gen')=={'code_py':12,'code_js':8},'Wrong code language counts')
    tc=collections.Counter(r['check'].get('expected_tool') for r in rows if r['category']=='tool_decision')
    require(tc=={'compute':3,'chart':3,'timer':3,'convert':3,'none':12},f'Wrong tool split: {tc}')
    negatives=collections.Counter(r['subcategory'] for r in rows if r['category']=='tool_decision' and r['check'].get('expected_tool')=='none')
    require(negatives=={f'negative_{t}':3 for t in ('compute','chart','timer','convert')},f'Wrong negative tool families: {negatives}')
    expected_types={'factual_qa':{'regex_any','regex_all','number'},'question_understanding':{'regex_any','regex_all'},'code_gen':{'code_py','code_js'},'creative_writing':{'creative_basic'},'tool_decision':{'tool'},'logic_algebra':{'number','regex_any','regex_all'},'logic_calculus':{'number','regex_any','regex_all'},'logic_puzzles':{'number','regex_any','regex_all'},'logic_cs':{'number','regex_any','regex_all'},'logic_trivia':{'number','regex_any','regex_all'},'style_pairs':{'regex_any','regex_all'}}
    for row in rows:
        require(row['check'].get('type') in expected_types.get(row['category'],set()),f"{row['id']}: check type does not match category")
        if row['grading']=='auto+rubric': require(bool(row['rubric']),f"{row['id']}: missing rubric")
    for cat,grading in [('factual_qa','auto'),('question_understanding','auto+rubric'),('code_gen','code'),('creative_writing','rubric'),('tool_decision','tool'),('logic_algebra','auto'),('logic_calculus','auto'),('logic_puzzles','auto'),('logic_trivia','auto'),('style_pairs','auto+rubric')]:
        require(all(r['grading']==grading for r in rows if r['category']==cat),f'{cat}: wrong grading')
    require(all(r['grading'] in ('auto','auto+rubric') for r in rows if r['category']=='logic_cs'),'logic_cs: wrong grading')
    script=r'''import {calculate} from './web/calculator.mjs';
import {parse,parseDuration} from './web/convert.mjs';
import {build} from './web/make.mjs';
let input=''; for await (const chunk of process.stdin) input+=chunk;
for (const c of JSON.parse(input)) {
 let value;
 if(c.tool==='compute') value=calculate(c.prompt,c.lang);
 if(c.tool==='convert') value=parse(c.prompt,c.lang);
 if(c.tool==='timer') value=parseDuration(c.prompt,c.lang);
 if(c.tool==='chart') {
   const pairs=[...c.prompt.matchAll(/\b([A-Za-z]+)\s*:\s*(\d+(?:\.\d+)?)/g)];
   const pieces=pairs.flatMap(m=>[m[1],m[2]]), pick=pairs.flatMap(()=>['label','value']);
   value=pairs.length>=2 && build('chart',{text:c.prompt,lang:c.lang,pieces,pick});
   if(value && value.rows.length<2) value=null;
 }
 if(!value) { console.error(c.id+': '+c.tool+' did not parse'); process.exitCode=1; }
}'''
    try:
        proc=subprocess.run(['node','--input-type=module','-e',script],input=json.dumps(node_cases),cwd=ROOT,capture_output=True,text=True,timeout=15)
        require(proc.returncode==0,'Tool parser validation failed: '+proc.stderr.strip())
    except (OSError,subprocess.TimeoutExpired) as exc: errors.append(f'Tool execution failed: {exc}')
    if errors:
        print(f'FAIL: {len(errors)} issue(s)'); print('\n'.join(errors)); return 1
    print(f'PASS: {len(rows)} JSONL rows; 168 en / 32 tr; all 11 category splits and 8 style pairs')
    print(f'PASS: unique IDs/prompts; no exact normalized overlap with training, docs/evaluation, or tests')
    print(f'PASS: {regex_count} regex/number checks; {code_count} executable code references; {len(node_cases)} positive tool parses')
    print('PASS: 100% validation')
    return 0
if __name__=='__main__': sys.exit(main())
