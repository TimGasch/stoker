"""Both engines as HTTP servers, identical text prompts, identical client, client-side clock, streaming. One user.

  python bench/http_compare.py run NAME OUT TEMP CTX NGEN -- server command ...      (port 18559 must be part of the command)
  python bench/http_compare.py table OUT...
"""
import glob,json,os,statistics as st,subprocess,sys,time,urllib.request
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); src=open(root+'/bench/compare.py',encoding='utf8').read().rsplit('main()',1)[0]; g={'__file__':root+'/bench/compare.py'}; exec(compile(src,'compare','exec'),g); U='http://127.0.0.1:18559'
def ask(p,temp,n,seed):
    d=dict(prompt=p,temperature=temp,top_k=20,top_p=0.95,min_p=0,max_tokens=n,stream=True,ignore_eos=True,seed=seed,cache_prompt=False,stream_options={'include_usage':True}); t0=time.perf_counter(); first=last=None; used=0; text=''
    with urllib.request.urlopen(urllib.request.Request(U+'/v1/completions',json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=200) as r:
        for l in r:
            if not l.startswith(b'data: {'): continue
            j=json.loads(l[6:]); now=time.perf_counter()
            if j.get('usage'): used=j['usage']['completion_tokens']
            c=j['choices'][0].get('text','') if j.get('choices') else ''
            if c: text+=c; last=now; first=first or now
    return dict(ttft=1e3*(first-t0),tps=(used-1)/(last-first),total=last-t0,n=used,text=text)
if sys.argv[1]=='run':
    i=sys.argv.index('--'); name,out,temp,ctx,n=sys.argv[2:i]; env=dict(os.environ); ram=0
    q=subprocess.Popen(sys.argv[i+1:],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            try: urllib.request.urlopen(U+'/health',timeout=2); break
            except Exception:
                if q.poll() is not None: sys.exit('server ended')
                time.sleep(.25)
        ask('Hello, this is a warm-up request. '*20,float(temp),40,1); R={k:ask(v,float(temp),int(n),7) for k,v in g['prompts']().items()}
        o=subprocess.run(['powershell','-NoProfile','-Command',f"$p=Get-Process -Id {q.pid}; $p.PeakWorkingSet64; $p.PrivateMemorySize64; ((Get-Counter '\\GPU Process Memory(pid_{q.pid}*)\\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum).Sum"],capture_output=True,text=True).stdout.split()
    finally: q.terminate(); q.wait()
    json.dump(dict(name=name,temp=float(temp),when=time.strftime('%F %T'),ram_peak=int(o[0]) if o else None,private=int(o[1]) if len(o)>1 else None,vram=float(o[2].replace(',','.')) if len(o)>2 else None,r=R),open(out,'w'))
else:
    G={}
    for f in sys.argv[2:]: d=json.load(open(f)); G.setdefault((d['temp'],d['name']),[]).append(d)
    print('| temperature | engine | runs | decode t/s (harmonic mean of 10 prompts) | lowest / highest prompt | TTFT ms median, short prompts | TTFT ms, 1732 tokens | GPU memory GB | private RAM GB |\n|---|---|---|---|---|---|---|---|---|')
    for (t,n),D in sorted(G.items()):
        K=list(D[0]['r']); v=[st.mean(d['r'][k]['tps'] for d in D) for k in K]; sh=[k for k in K if k not in('code_edit','code_raw','summarise')]
        print(f'| {t} | {n} | {len(D)} | **{st.harmonic_mean(v):.1f}** | {min(v):.0f} / {max(v):.0f} | {st.median(st.mean(d["r"][k]["ttft"] for d in D) for k in sh):.0f} | {st.mean(d["r"]["summarise"]["ttft"] for d in D):.0f} | {D[0]["vram"]/1e9:.2f} | {D[0]["private"]/1e9:.2f} |')
