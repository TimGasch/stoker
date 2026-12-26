"""Compares token output lines of rxrun logs with the llama-server reference: compare_ref.py PROMPT_INDEX LOG"""
import json,re,sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1].as_posix()
r=json.load(open(ROOT+'/results/baseline/ref_tokens_9b.json'))[int(sys.argv[1])]
for l in open(sys.argv[2],encoding='utf8',errors='replace'):
    if re.match(r'^\d+ \d+ ',l):
        o=[int(x) for x in l.split()][:len(r['out'])]; n=next((k for k in range(len(o)) if o[k]!=r['out'][k]),len(o))
        print(f'  same as llama.cpp for {n} of {len(o)} tokens'+('' if n==len(o) else f'; there its top two are {r["top"][n][:2]}, ours is {o[n]}'))
