"""Benchmark suite: engines as HTTP servers, same model file, same prompts, same client, wall clock of the client, streaming, one user.

  python bench/suite.py run OUTDIR MODELKEY ENGINE ROUND [--temp T] [--set mixed|depth] [--ctx N] [--gen N]
  python bench/suite.py table OUTDIR...
Engines and models are defined in bench/engines.json. Results: OUTDIR/<model>-<set>-t<temp>-<engine>-<round>.json
"""
import argparse,glob,json,os,statistics as st,subprocess,sys,time,urllib.request
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PORT='18559'; U='http://127.0.0.1:'+PORT; CFG=json.load(open(ROOT+'/bench/engines.json',encoding='utf8'))
MODELS = os.environ.get("STOKER_MODELS") or os.path.join(ROOT, "models")
CACHE = os.environ.get("STOKER_SSD") or os.path.expanduser("~/.stoker/cache")
FORK = os.environ.get("STOKER_FORK_SERVER") or os.path.join(ROOT, "third_party_build", "fork", "bin", "llama-server.exe")

def path(p):
    if not p:
        return ""
    cached = os.path.join(CACHE, os.path.basename(p))
    if os.path.isfile(cached):
        return cached
    if p.startswith(("F:", "M:")):
        return os.path.join(MODELS, p[2:])
    return os.path.expanduser(p)

g={'__file__':ROOT+'/bench/compare.py'}; exec(compile(open(ROOT+'/bench/compare.py',encoding='utf8').read().rsplit('main()',1)[0],'compare','exec'),g)
def depth_prompts(maxlen):
    """Real source code and documentation, cut by characters; the token count is what the server reports."""
    t=''.join(open(f,encoding='utf8',errors='ignore').read()+'\n' for f in [ROOT+'/refs/llama.cpp/'+x for x in ('docs/build.md','src/llama-sampler.cpp','tools/server/README.md','src/llama-vocab.cpp','src/llama-graph.cpp','common/arg.cpp')])
    return {f'ctx{n}':t[:int(n*3.3)]+'\n\nIn short, the text above describes' for n in (512,2048,4096,8192,16384,32768,65536) if n*1.12+300<maxlen}
def fresh_prompts():
    """Written on 2026-12-25 for the NemoChonk comparison, never used for tuning, for expert counts or in any earlier test."""
    chat=lambda t: '<|im_start|>user\n'+t+'<|im_end|>\n<|im_start|>assistant\n'; read=lambda f,a,n: open(ROOT+'/refs/llama.cpp/'+f,encoding='utf8',errors='ignore').read()[a:a+n]
    return dict(recipe=chat('How do I bake a sourdough bread with a crisp crust? Give quantities and times.'),sql=chat('Write an SQL query that returns, for every customer, the date and total of the latest order. The tables are customers(id, name) and orders(id, customer_id, day, total).'),
        history=chat('Why did the Hanseatic League lose its influence?'),rust=chat('Implement a thread-safe LRU cache in Rust and explain the choice of data structures.'),franzoesisch=chat('Explique en francais comment fonctionne une pompe a chaleur.'),
        physics=chat('A ball is thrown upwards at 12 m/s from a balcony 9 m above the ground. When does it hit the ground, and how fast is it then?'),review='Review the following C++ code and list its weaknesses.\n\n'+read('src/llama-kv-cache.cpp',20000,4000)+'\n\nReview:\n',manual=read('docs/multimodal.md',0,3000)+'\n\nThe most important points of this page are')
# Unrecorded requests before a series: file pages, compiled kernels and expert caches of both sides are warm, on other topics than the prompts.
WARM=['Write a letter to a landlord about a broken window.','Explain how a refrigerator works.','List the planets with one fact each.']
def ask(p,a,seed=7,n=None):
    d=dict(prompt=p,temperature=a.temp,top_k=20,top_p=0.95,min_p=0,max_tokens=n or a.gen,stream=True,ignore_eos=True,seed=seed,cache_prompt=False,stream_options={'include_usage':True}); t0=time.perf_counter(); first=last=None; u={}; text=''
    with urllib.request.urlopen(urllib.request.Request(U+'/v1/completions',json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=500) as r:
        for l in r:
            if not l.startswith(b'data: {'): continue
            j=json.loads(l[6:]); now=time.perf_counter(); u=j.get('usage') or u; c=j['choices'][0].get('text','') if j.get('choices') else ''
            if c: text+=c; last=now; first=first or now
    return dict(ttft=1e3*(first-t0),tps=(u['completion_tokens']-1)/(last-first),n=u['completion_tokens'],n_prompt=u['prompt_tokens'],text=text)
def cool(limit=76,longest=150):
    """Waits before a run until the graphics memory has cooled down (read-only sensors of coord/pc.py)."""
    sys.path.insert(0,ROOT+'/coord'); import pc; s=pc.Sensors(); t=time.time()
    while time.time()-t<longest and ((s.read() or {}).get('memory',0)>limit or (s.read() or {}).get('hotspot',0)>=60): time.sleep(3)
    print(f'cooled for {time.time()-t:.0f} s, now {s.read()}',flush=True)
def breathe(limit=78,longest=90):
    """Pause between two requests until the graphics memory has cooled down a little. Outside the timed part."""
    import pc; global SENS; SENS=globals().get('SENS') or pc.Sensors(); t=time.time()
    while time.time()-t<longest and ((SENS.read() or {}).get('memory',0)>limit or (SENS.read() or {}).get('hotspot',0)>62): time.sleep(1)
def run(a):
    cool(); import pc; ram0=pc.free_ram()
    m=CFG['models'][a.model]; e=CFG['engines'][a.engine]; sub=lambda s: s.format(root=ROOT,fork_server=FORK,model=path(m['file']),mtp=path(m.get('mtp','')),mtp_fork=path(m.get('mtp_fork','')),ctx=a.ctx,port=PORT,home=os.path.expanduser('~').replace('\\','/'))
    cmd=[sub(x) for x in e['cmd']+m.get('extra',{}).get(a.engine,[])]
    if '{mtp}' in ' '.join(e['cmd']) and not m.get('mtp'): i=next(i for i,x in enumerate(cmd) if x in('-md','--mtp')); del cmd[i:i+2]
    env=dict(os.environ); 
    for k,v in e.get('env',{}).items(): env[k]=sub(v)
    if e.get('path'): env['PATH']=sub(e['path'])+os.pathsep+env['PATH']
    log=open(f'{a.out}/{a.tag}.server.log','w'); q=subprocess.Popen(cmd,env=env,stdout=log,stderr=log); t0=time.time(); sys.path.insert(0,ROOT+'/bench'); from trim import Trim; tr=Trim(q.pid)
    try:
        while True:
            try: urllib.request.urlopen(U+'/health',timeout=2); break
            except Exception:
                if q.poll() is not None: sys.exit('server ended, see log')
                if time.time()-t0>400: sys.exit('load timeout')
                time.sleep(.25)
        load=time.time()-t0; tr.stop(); P=fresh_prompts() if a.set=='fresh' else g['prompts']() if a.set=='mixed' else {k:v for k,v in g['prompts']().items() if k in('german','code_new','summarise')} if a.set=='mini' else depth_prompts(a.ctx); ask('Hello, this is a warm-up request. '*60,a,1,48); [ask(w,a,1,128) for w in WARM if a.model!='9b']; R={}
        for k,v in P.items(): breathe(); R[k]=ask(v,a); print(f'{k:12} {R[k]["n_prompt"]:6} tokens  ttft {R[k]["ttft"]:8.1f} ms  {R[k]["tps"]:7.2f} t/s',flush=True)
        ram1=pc.free_ram()
        o=subprocess.run(['powershell','-NoProfile','-Command',f"$p=Get-Process -Id {q.pid}; $p.PeakWorkingSet64; $p.PrivateMemorySize64; ((Get-Counter '\\GPU Process Memory(pid_{q.pid}*)\\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum).Sum; ((Get-Counter '\\GPU Process Memory(pid_{q.pid}*)\\Shared Usage').CounterSamples | Measure-Object CookedValue -Sum).Sum"],capture_output=True,text=True).stdout.split(); f=lambda i: float(o[i].replace(',','.')) if len(o)>i else None
    finally: q.terminate(); q.wait()
    json.dump(dict(model=a.model,engine=a.engine,label=e['label'],set=a.set,temp=a.temp,ctx=a.ctx,gen=a.gen,round=a.round,when=time.strftime('%F %T'),load_s=load,ram_used=ram0-ram1,cmd=[os.path.basename(cmd[0])]+[os.path.basename(x) if '/' in x else x for x in cmd[1:]],private=f(1),vram=f(2),shared=f(3),r=R),open(f'{a.out}/{a.tag}.json','w'))
def table(dirs):
    G={}
    for d in dirs:
        for f in sorted(glob.glob(d+'/*.json')): x=json.load(open(f)); G.setdefault((x['model'],x['set'],x['temp'],x['ctx']),{}).setdefault(x['engine'],[]).append(x)
    order=list(CFG['engines'])
    for (m,s,t,c),E in sorted(G.items(),key=str):
        en=sorted(E,key=order.index); K=list(E[en[0]][0]['r']); med=lambda e,k,w: st.median(x['r'][k][w] for x in E[e]); base=en[0]
        print(f"\n### {CFG['models'][m]['name']}, {dict(mixed='mixed prompts',fresh='fresh prompts',mini='three prompts').get(s,'context length')}, temperature {t:g}, context {c}\n")
        print('Decode in tokens per second, median of the runs'+(' (lowest to highest run)' if s in('mixed','mini','fresh') else '')+f"; {E[en[0]][0]['gen']} generated tokens.\n")
        print('| prompt | tokens | '+' | '.join(CFG['engines'][e]['label'] for e in en)+' |\n|---|---|'+'---|'*len(en))
        for k in K: print(f"| {k} | {E[en[0]][0]['r'][k]['n_prompt']} | "+' | '.join(f"{med(e,k,'tps'):.1f} ({min(x['r'][k]['tps'] for x in E[e]):.0f}-{max(x['r'][k]['tps'] for x in E[e]):.0f})" for e in en)+' |')
        if s in('mixed','mini','fresh'): print('| **harmonic mean** | | '+' | '.join(f"**{st.harmonic_mean([med(e,k,'tps') for k in K]):.1f}**" for e in en)+' |')
        print('\nTime to first token in ms (prompt tokens per second in brackets).\n\n| prompt | tokens | '+' | '.join(CFG['engines'][e]['label'] for e in en)+' |\n|---|---|'+'---|'*len(en))
        for k in K: n=E[en[0]][0]['r'][k]['n_prompt']; print(f'| {k} | {n} | '+' | '.join(f"{med(e,k,'ttft'):.0f} ({1e3*n/med(e,k,'ttft'):.0f})" for e in en)+' |')
        print('| **GPU memory GB** | | '+' | '.join(f"{(E[e][0]['vram'] or 0)/1e9:.2f}" for e in en)+' |\n| drop of free RAM GB | | '+' | '.join(f"{E[e][-1]['ram_used']:.1f}" if 'ram_used' in E[e][-1] else '-' for e in en)+' |\n| private bytes GB (Windows counts VRAM allocations too) | | '+' | '.join(f"{(E[e][0]['private'] or 0)/1e9:.2f}" for e in en)+' |\n| runs | | '+' | '.join(str(len(E[e])) for e in en)+' |')
        if t==0:
            pre=lambda x,y: len(os.path.commonprefix([x,y])); print('\nGreedy text: characters equal to '+CFG['engines'][base]['label']+' before the first difference, of its total: '+'; '.join(f"{CFG['engines'][e]['label']}: "+', '.join(f"{pre(E[e][0]['r'][k]['text'],E[base][0]['r'][k]['text'])}/{len(E[base][0]['r'][k]['text'])}" for k in K) for e in en if e!=base))
if __name__!='__main__': pass
elif sys.argv[1]=='table': table(sys.argv[2:])
else:
    p=argparse.ArgumentParser(); p.add_argument('do'); p.add_argument('out'); p.add_argument('model'); p.add_argument('engine'); p.add_argument('round',type=int); p.add_argument('--temp',type=float,default=0); p.add_argument('--set',default='mixed'); p.add_argument('--ctx',type=int,default=4096); p.add_argument('--gen',type=int,default=256); a=p.parse_args()
    os.makedirs(a.out,exist_ok=True); a.tag=f'{a.model}-{a.set}-t{a.temp:g}-c{a.ctx}-{a.engine}-{a.round}'; run(a)
