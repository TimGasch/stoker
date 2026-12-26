"""Needle prompt through llama.cpp: python bench/long_llama.py IDS OUT.txt MAX_NEW -- SERVER COMMAND...   (guarded job, port 18563)
One request with the whole prompt; timings of the server are printed."""
import json,subprocess,sys,time,urllib.request
from trim import Trim
ids=[int(x) for x in open(sys.argv[1]).read().split()]; U='http://127.0.0.1:18563'; q=subprocess.Popen(sys.argv[5:]+['--port','18563'],stdout=open(sys.argv[2]+'.server.log','w'),stderr=subprocess.STDOUT); t=Trim(q.pid)
def post(p,d): return json.load(urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=580))
try:
    while True:
        try: urllib.request.urlopen(U+'/health',timeout=2); break
        except Exception:
            if q.poll() is not None: sys.exit('server ended')
            time.sleep(.3)
    t.stop(); t0=time.time()
    for n in [len(ids)]:
        last=n==len(ids); r=post('/completion',dict(prompt=ids[:n],n_predict=int(sys.argv[3]),ignore_eos=True,temperature=0,cache_prompt=True)); x=r['timings']; print(f"{n} tokens: {x.get('prompt_n')} new at {x.get('prompt_per_second',0):.1f} t/s, {time.time()-t0:.0f} s since start",flush=True)
    print(f"prompt {len(ids)} tokens in {time.time()-t0-x['predicted_ms']/1e3:.1f} s = {len(ids)/(time.time()-t0-x['predicted_ms']/1e3):.1f} t/s; decode {x['predicted_n']} tokens at {x['predicted_per_second']:.2f} t/s"); open(sys.argv[2],'w',encoding='utf8').write(r['content'])
finally: q.terminate(); q.wait()
