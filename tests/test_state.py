"""Server with --state: a long prompt survives a restart. python tests/test_state.py STOKER_EXE MODEL TEXTFILE STATEFILE   (guarded job)"""
import json,os,subprocess,sys,time,urllib.request
sys.stdout.reconfigure(encoding='utf8'); exe,model,text,state=sys.argv[1:5]; U='http://127.0.0.1:18558'; T=open(text,encoding='utf8').read()
if os.path.exists(state): sys.exit('state file exists already')
def run(asks):
    q=subprocess.Popen([exe,'serve','-m',model,'-c','65536','--kv-bits','4','--port','18558','--drafts','1','--state',state],stderr=subprocess.PIPE,text=True,encoding='utf8'); R=[]
    try:
        while True:
            try: urllib.request.urlopen(U+'/health',timeout=2); break
            except Exception:
                if q.poll() is not None: sys.exit('server ended: '+q.stderr.read()[-400:])
                time.sleep(.3)
        for a in asks:
            t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',json.dumps(dict(messages=a,temperature=0,max_tokens=60,enable_thinking=False)).encode(),{'Content-Type':'application/json'}),timeout=300)); R.append((r['choices'][0]['message']['content'],r['usage']['prompt_tokens'],r['usage']['prompt_tokens_details']['cached_tokens'],r['timings']['ttft_ms']))
    finally: q.terminate(); print('  '+'\n  '.join(l for l in q.stderr.read().splitlines() if 'state' in l or 'prompt' in l))
    return R
M=[{'role':'user','content':T+'\n\nWhich access code belongs to Oslo? Only the number.'}]; a=run([M])[0]; M2=M+[{'role':'assistant','content':a[0]},{'role':'user','content':'And Quito? Only the number.'}]; b,c=run([M2,M])
for n,x in (('first',a),('after restart, next question',b),('after restart, same question',c)): print(f'{n}: {x[1]} tokens, {x[2]} from the state, first token after {x[3]:.0f} ms, answer {x[0]!r}')
ok=a[0]==c[0] and b[2]>20000 and c[2]>20000 and b[3]<a[3]/5; print('ok' if ok else 'FAIL'); os.remove(state)
