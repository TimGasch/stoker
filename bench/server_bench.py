"""Baseline benchmark for an already installed llama-server (llama.cpp HTTP API). Standard library only.

Starts the server itself, sends token-exact prompts, stores the server's own timings plus wall-clock TTFT, ends the server.
Prompt text comes from the llama.cpp docs in refs/ (real English/code text, not random ids). No prompt cache.
"""
import argparse,json,os,subprocess,sys,time,urllib.request,glob,statistics as st
ap=argparse.ArgumentParser(); A=ap.add_argument
A('--server',required=True); A('--backend-dll',default=''); A('--model',required=True); A('--name',required=True)
A('--ctx',type=int,default=8192); A('--prompts',default='512,2048'); A('--gen',type=int,default=128); A('--reps',type=int,default=3)
A('--threads',type=int,default=2); A('--port',type=int,default=18555); A('--extra',default=''); A('--out',required=True); A('--load-note',default='')
A('--text',default='')
a=ap.parse_args(); U=f'http://127.0.0.1:{a.port}'
def post(p,d,t=280):
    r=urllib.request.Request(U+p,json.dumps(d).encode(),{'Content-Type':'application/json'}); return json.load(urllib.request.urlopen(r,timeout=t))
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env=dict(os.environ); 
if a.backend_dll: env['GGML_BACKEND_PATH']=a.backend_dll; env['PATH']=os.path.dirname(a.backend_dll)+os.pathsep+env['PATH']
cmd=[a.server,'-m',a.model,'-ngl','99','-c',str(a.ctx),'-t',str(a.threads),'-np','1','--host','127.0.0.1','--port',str(a.port),'--no-webui']+a.extra.split()
log=os.path.splitext(a.out)[0]+'.server.log'
t0=time.time(); f=open(log,'w'); q=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
try:
    while True:
        if q.poll() is not None: print(open(log).read()[-3000:]); sys.exit('server ended')
        try: urllib.request.urlopen(U+'/health',timeout=2); break
        except Exception: time.sleep(.25)
        if time.time()-t0>200: sys.exit('load timeout')
    load=time.time()-t0; print(f'loaded in {load:.1f}s',flush=True)
    txt=open(a.text,encoding='utf8').read() if a.text else ''.join(open(x,encoding='utf8',errors='ignore').read() for x in sorted(glob.glob(root+'/refs/llama.cpp/docs/*.md')))
    toks=post('/tokenize',{'content':txt[:400000]})['tokens']
    post('/completion',{'prompt':toks[-64:],'n_predict':8,'cache_prompt':False})
    rows=[]
    for n in map(int,a.prompts.split(',')):
        post('/completion',{'prompt':toks[-n:],'n_predict':2,'cache_prompt':False,'temperature':0})  # discarded: pipelines compile on first use
        for r in range(a.reps):
            o=r*97; w=time.time(); x=post('/completion',{'prompt':toks[o:o+n],'n_predict':a.gen,'temperature':0,'ignore_eos':True,'cache_prompt':False,'seed':1}); w=time.time()-w; t=x['timings']
            rows.append(dict(n_prompt=n,rep=r,wall_s=w,content=x['content'][:200],**t))
            print(n,r,'pp %.1f t/s  tg %.2f t/s  ttft~%.0f ms'%(t['prompt_per_second'],t['predicted_per_second'],t['prompt_ms']+t.get('predicted_per_token_ms',0)),{k:v for k,v in t.items() if 'draft' in k},flush=True)
    med={n:{k:st.median(r[k] for r in rows if r['n_prompt']==n) for k in('prompt_per_second','predicted_per_second')} for n in {r['n_prompt'] for r in rows}}
    json.dump(dict(name=a.name,when=time.strftime('%F %T'),load_note=a.load_note,args=cmd[3:],server=os.path.basename(os.path.dirname(a.server)),backend=os.path.basename(a.backend_dll),model_bytes=os.path.getsize(a.model),load_s=load,median=med,rows=rows),open(a.out,'w'),indent=1)
finally:
    q.terminate(); 
    try: q.wait(10)
    except Exception: q.kill()
