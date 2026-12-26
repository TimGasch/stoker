"""Where our plain greedy output leaves llama.cpp's: how far apart are llama.cpp's own two best candidates there, and what does it give our token?

  python bench/near_ties.py SERVER DLL MODEL DIR     DIR holds prompts.json, s0-0.json, o0-0.json from bench/compare.sh
"""
import json,sys,os
sys.argv,a=[sys.argv[0],'none'],sys.argv[1:]
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import importlib.util
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'compare.py'),encoding='utf8').read().rsplit('main()',1)[0]; g={'__file__':os.path.abspath(__file__)}; exec(compile(src,'compare','exec'),g)
P=json.load(open(a[3]+'/prompts.json')); s=json.load(open(a[3]+'/s0-0.json'))['r']; o=json.load(open(a[3]+'/o0-0.json'))['r']; q=g['serve'](a[0],a[1],a[2],4096,[]); R={}
try:
    for k in P:
        x,y=s[k]['out'],o[k]['out']; i=next((i for i in range(min(len(x),len(y))) if x[i]!=y[i]),None)
        if i is None: print(f'{k:10} identical'); continue
        r=g['post']('/completion',{'prompt':P[k]+x[:i],'n_predict':1,'temperature':0,'n_probs':10,'cache_prompt':False}); t=[(c['id'],c['logprob']) for c in r['completion_probabilities'][0]['top_logprobs']]; d=dict(t)
        R[k]=dict(at=i,llama=x[i],ours=y[i],top=t[:3],gap=None if y[i] not in d else t[0][1]-d[y[i]]); print(f'{k:10} splits at {i:3}: llama.cpp chose {x[i]}, ours {y[i]}; top {[(c,round(l,3)) for c,l in t[:3]]}; our token is {R[k]["gap"]:.4f} nats below its best' if R[k]['gap'] is not None else f'{k} at {i}: OUR TOKEN NOT IN TOP 10')
finally: q.terminate(); q.wait()
json.dump(R,open(a[3]+'/near_ties.json','w'))
