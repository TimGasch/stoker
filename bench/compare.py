"""Fair speed comparison on identical token ids, greedy, one user: installed llama-server (plain and MTP) against this engine.

  python bench/compare.py prepare SERVER DLL MODEL OUT            tokenize the prompt set with llama-server
  python bench/compare.py stock  SERVER DLL MODEL PROMPTS OUT DRAFTS NGEN CTX
  python bench/compare.py own    RXRUN MODEL PROMPTS OUT DRAFTS NGEN CTX
  python bench/compare.py table  OUT...
"""
import json,os,re,statistics as st,subprocess,sys,time,urllib.request
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PORT='18557'; U='http://127.0.0.1:'+PORT
def chat(q): return '<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n'
def prompts():
    d=open(ROOT+'/refs/llama.cpp/docs/build.md',encoding='utf8').read(); c=open(ROOT+'/refs/llama.cpp/src/llama-sampler.cpp',encoding='utf8').read()
    return dict(code_new=chat('Write a Python class for an LRU cache with a time limit per entry, with type hints and a short test.'),
        code_edit=chat('Rename the variable `res` to `result` in this C++ code and return the full code:\n```cpp\n'+c[3000:6000]+'\n```'),
        code_raw=c[:4000], explain=chat('Explain how a hash table handles collisions. Keep it short.'), maths=chat('A train travels 120 km at 80 km/h and returns at 60 km/h. What is its average speed? Show the steps.'),
        german=chat('Erkläre in einfachen Worten, warum der Himmel blau ist und Sonnenuntergänge rot sind.'), story=chat('Write the opening scene of a mystery novel set in a lighthouse.'),
        prose_raw='The history of the Roman Empire began', summarise=chat('Summarise this document in five bullet points:\n'+d[:6000]), shell=chat('Give me a bash script that finds the ten largest files below a directory and prints sizes in MB.'))
def post(p,d): return json.load(urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=280))
def serve(srv,dll,model,ctx,extra):
    env=dict(os.environ)
    if dll!='-': env['GGML_BACKEND_PATH']=dll; env['PATH']=os.path.dirname(dll)+os.pathsep+env['PATH']
    q=subprocess.Popen([srv,'-m',model,'-ngl','99','-c',str(ctx),'-t','2','-np','1','--port',PORT,'--no-webui']+extra,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    for _ in range(600):
        try: urllib.request.urlopen(U+'/health',timeout=2); return q
        except Exception:
            if q.poll() is not None: sys.exit('server ended')
            time.sleep(.25)
def main():
    m,a=sys.argv[1],sys.argv[2:]
    if m=='prepare':
        q=serve(a[0],a[1],a[2],2048,[])
        try: json.dump({k:post('/tokenize',{'content':v})['tokens'] for k,v in prompts().items()},open(a[3],'w'))
        finally: q.terminate(); q.wait()
    elif m=='stock':
        srv,dll,model,pf,out,nd,gen,ctx=a; P=json.load(open(pf)); q=serve(srv,dll,model,ctx,['--spec-type','draft-mtp','--spec-draft-n-max',nd] if int(nd) else []); R={}
        try:
            post('/completion',{'prompt':list(P.values())[0],'n_predict':32,'temperature':0,'cache_prompt':False})
            for k,ids in P.items():
                x=post('/completion',{'prompt':ids,'n_predict':int(gen),'temperature':0,'ignore_eos':True,'cache_prompt':False,'return_tokens':True}); t=x['timings']; R[k]=dict(n_prompt=len(ids),tg=t['predicted_per_second'],pp=t['prompt_per_second'],out=x['tokens'])
        finally: q.terminate(); q.wait()
        json.dump(dict(engine='llama.cpp',drafts=int(nd),when=time.strftime('%F %T'),r=R),open(out,'w'))
    elif m=='own':
        exe,model,pf,out,nd,gen,ctx=a; P=json.load(open(pf)); x=subprocess.run([exe,model,ctx,gen,'512',nd],input='\n'.join(' '.join(map(str,v)) for v in P.values()),capture_output=True,text=True,cwd=ROOT)
        if x.returncode: sys.exit(x.stderr[-2000:])
        tg=[float(v) for v in re.findall(r'^decode \d+ tokens: ([\d.]+)',x.stderr,re.M)]; pp=[float(v) for v in re.findall(r'ms, ([\d.]+) t/s \(batch',x.stderr)]; o=[[int(t) for t in l.split()][:int(gen)] for l in x.stdout.splitlines() if l.strip()]
        json.dump(dict(engine='Stoker',drafts=int(nd),when=time.strftime('%F %T'),r={k:dict(n_prompt=len(P[k]),tg=tg[i],pp=pp[i],out=o[i]) for i,k in enumerate(P)}),open(out,'w'))
    else:
        G={}
        for f in a: d=json.load(open(f)); G.setdefault((d['engine'],d['drafts']),[]).append(d['r'])
        keys=list(next(iter(G.values()))[0]); base=G[('llama.cpp',0)]; cols=sorted(G); mean=lambda c,k,w: st.mean(r[k][w] for r in G[c])
        print('| prompt (tokens) | '+' | '.join(f'{e} {"plain" if not n else "MTP "+str(n)}' for e,n in cols)+' |\n|'+'---|'*(len(cols)+1))
        for k in keys: print(f'| {k} ({base[0][k]["n_prompt"]}) | '+' | '.join(f'{mean(c,k,"tg"):.1f}' for c in cols)+' |')
        print('| **harmonic mean** | '+' | '.join(f'**{st.harmonic_mean([mean(c,k,"tg") for k in keys]):.1f}**' for c in cols)+' |')
        L=[k for k in keys if base[0][k]['n_prompt']>500]
        print('| prefill t/s, prompts over 500 tokens | '+' | '.join(f'{st.harmonic_mean([mean(c,k,"pp") for k in L]):.0f}' for c in cols)+' |')
        print('| time to first token ms, median prompt under 100 tokens | '+' | '.join(f'{st.median([1e3*base[0][k]["n_prompt"]/mean(c,k,"pp") for k in keys if base[0][k]["n_prompt"]<100]):.0f}' for c in cols)+' |')
        print('runs per column:',{f'{c[0]} {c[1]}':len(G[c]) for c in cols}); own=G.get(('Stoker',0))
        def same(x,y): return next((i for i in range(min(len(x),len(y))) if x[i]!=y[i]),min(len(x),len(y)))
        for c in cols:
            if c[0]!='llama.cpp' and own: print(f'{c}: tokens equal to own plain run',[same(G[c][0][k]["out"],own[0][k]["out"]) for k in keys])
        if own: print('own plain vs llama.cpp plain, equal tokens',[same(own[0][k]["out"],base[0][k]["out"]) for k in keys])
        for c in cols:
            if c[0]=='llama.cpp' and c[1]: print(f'{c}: equal to llama.cpp plain',[same(G[c][0][k]["out"],base[0][k]["out"]) for k in keys])
main()
