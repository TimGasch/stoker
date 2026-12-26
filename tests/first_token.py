"""Token ids and first-token probabilities of llama.cpp for the ten prompts of the suite. Writes the ids (one prompt per line) for rxrun.
  python tests/first_token.py MODEL OUT.json OUT.ids     (inside a guarded job)"""
import json,math,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1].as_posix()
sys.path.insert(0,ROOT+'/bench'); from trim import Trim
g={'__file__':ROOT+'/bench/compare.py'}; exec(compile(open(ROOT+'/bench/compare.py',encoding='utf8').read().rsplit('main()',1)[0],'c','exec'),g)
U='http://127.0.0.1:18561'; post=lambda p,d: json.load(urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=300))
q=subprocess.Popen([ROOT+'/third_party_build/llama-current/bin/llama-server.exe','-m',sys.argv[1],'-c','4096','-np','1','--port','18561','--no-webui','--fit-target','3900','-t','6'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); t=Trim(q.pid); R={}
try:
    while True:
        try: urllib.request.urlopen(U+'/health',timeout=2); break
        except Exception:
            if q.poll() is not None: sys.exit('server ended')
            time.sleep(.3)
    t.stop()
    for k,p in g['prompts']().items():
        ids=post('/tokenize',{'content':p,'add_special':True,'parse_special':True})['tokens']; r=post('/completion',{'prompt':ids,'n_predict':1,'temperature':0,'n_probs':8,'cache_prompt':False}); c=r['completion_probabilities'][0]
        R[k]=dict(ids=ids,top=[(x['id'],x['logprob']) for x in c['top_logprobs']])
finally: q.terminate(); q.wait()
json.dump(R,open(sys.argv[2],'w')); open(sys.argv[3],'w',newline='\n').write('\n'.join(' '.join(map(str,v['ids'])) for v in R.values())+'\n')
