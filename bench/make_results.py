"""Writes the tables of docs/RESULTS.md between the markers <!-- auto NAME --> and <!-- end --> from the JSON files in results/."""
import re,subprocess,sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1].as_posix()
P=ROOT+'/docs/RESULTS.md'; D={'9b':['results/final9b'],'q4':['results/q4fair'],'muse':['results/muse'],'nemo':['results/nemo_final'],'inkling':['results/fam_inkling'],'q35small':['results/fam_qwen35'],'q38':['results/fam_q38'],'gsq':['results/q4gsq']}
s=open(P,encoding='utf8').read()
for n,d in D.items():
    if f'<!-- auto {n} -->' not in s: continue
    t=subprocess.run([sys.executable,'bench/suite.py','table']+d,capture_output=True,check=True,cwd=ROOT,env=dict(__import__('os').environ,PYTHONIOENCODING='utf8')).stdout.decode('utf8')
    if not t.strip():
        print(f"Skipping {n}: no local logs, keeping existing tables")
        continue
    s=re.sub(rf'(<!-- auto {n} -->\n).*?(<!-- end -->)',lambda m: m[1]+t.strip()+'\n'+m[2],s,flags=re.S)
open(P,'w',encoding='utf8',newline='\n').write(s)
