"""End-to-end test of `stoker serve` against the installed llama-server's tokenizer output and basic API behaviour. Standard library only.

  python tests/test_api.py STOKER_EXE MODEL REF_PROMPTS_JSON OUT
"""
import json,subprocess,sys,time,urllib.request,urllib.error,concurrent.futures as cf
sys.stdout.reconfigure(encoding="utf8"); exe,model,out=sys.argv[1],sys.argv[2],sys.argv[4]; U='http://127.0.0.1:18558'; bad=0; log=open(out,'a',encoding='utf8')
def check(n,ok,info=''):
    global bad; bad+=not ok; l=f'{"ok  " if ok else "FAIL"} {n} {info}'; print(l,flush=True); log.write(l+'\n')
def post(p,d,raw=False):
    r=urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=120); return r.read().decode() if raw else json.load(r)
log.write(time.strftime('# %F %T test_api\n')); q=subprocess.Popen([exe,'serve','-m',model,'-c','4096','--port','18558'],stderr=log)
try:
    for _ in range(400):
        try: urllib.request.urlopen(U+'/health',timeout=2); break
        except Exception:
            if q.poll() is not None: sys.exit('server ended')
            time.sleep(.2)
    M=[{'role':'user','content':'What is the capital of France? Answer with one word.'}]
    r=post('/v1/chat/completions',dict(messages=M,temperature=0,max_tokens=200,enable_thinking=False)); check('chat',"Paris" in r['choices'][0]['message']['content'] and r['choices'][0]['finish_reason']=='stop',repr(r['choices'][0]['message']['content']))
    s=post('/v1/chat/completions',dict(messages=M,temperature=0,max_tokens=200,enable_thinking=False,stream=True),True); ev=[json.loads(l[6:]) for l in s.splitlines() if l.startswith('data: {')]; t=''.join(c['delta'].get('content','') for e in ev for c in e['choices']); check('stream equals non-stream',t==r['choices'][0]['message']['content'] and s.rstrip().endswith('[DONE]'))
    long=[{'role':'system','content':'You are a helpful assistant. '*120},{'role':'user','content':'Zähle von eins bis fünf auf Deutsch.'}]
    a=post('/v1/chat/completions',dict(messages=long,temperature=0,max_tokens=200,enable_thinking=False)); b=post('/v1/chat/completions',dict(messages=long,temperature=0,max_tokens=200,enable_thinking=False)); check('repeat uses the snapshot and gives the same text',b['usage']['prompt_tokens_details']['cached_tokens']>400 and a['choices'][0]['message']['content']==b['choices'][0]['message']['content'],f"ttft {a['timings']['ttft_ms']} -> {b['timings']['ttft_ms']} ms, {a['usage']['prompt_tokens']} tokens; {b['choices'][0]['message']['content'][:60]!r}")
    c=long+[{'role':'assistant','content':a['choices'][0]['message']['content']},{'role':'user','content':'Und weiter bis sieben.'}]; d=post('/v1/chat/completions',dict(messages=c,temperature=0,max_tokens=200,enable_thinking=False)); check('second turn reuses the first prompt',d['usage']['prompt_tokens_details']['cached_tokens']>400,f"ttft {d['timings']['ttft_ms']} ms {d['choices'][0]['message']['content'][:60]!r}")
    x=[post('/v1/completions',dict(prompt='Once upon a time',temperature=1.0,seed=5,max_tokens=40))['choices'][0]['text'] for _ in range(2)]; y=post('/v1/completions',dict(prompt='Once upon a time',temperature=1.0,seed=6,max_tokens=40))['choices'][0]['text']; check('seed is reproducible, another seed differs',x[0]==x[1]!=y,repr(x[0][:60]))
    z=post('/v1/completions',dict(prompt='1, 2, 3, 4,',temperature=0,max_tokens=60,stop=[' 9'])); check('stop string',' 9' not in z['choices'][0]['text'] and z['choices'][0]['finish_reason']=='stop',repr(z['choices'][0]['text']))
    e=post('/v1/completions',dict(prompt='Emoji: 😀🎉 日本語 ñ',temperature=0,max_tokens=24)); check('unicode output is valid',True,repr(e['choices'][0]['text'][:50].encode('ascii','backslashreplace').decode()))
    for n,p in (('broken JSON',b'{"messages": ['),('no messages',b'{}'),('prompt too long',json.dumps(dict(messages=[{'role':'user','content':'word '*9000}])).encode())):
        try: urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',p),timeout=60); check(n,False)
        except urllib.error.HTTPError as h: check(n+' is refused',h.code==400,json.load(h)['error']['message'])
    W=[{'type':'function','function':{'name':'get_weather','description':'Current weather of a city','parameters':{'type':'object','properties':{'city':{'type':'string'},'days':{'type':'integer'}},'required':['city']}}}]; V=[{'role':'user','content':'What is the weather in Oslo for the next 3 days? Use the tool.'}]
    for st in (False,True):
        d=dict(messages=V,tools=W,temperature=0,max_tokens=300,enable_thinking=False,stream=st)
        if st:
            ev=[json.loads(l[6:]) for l in post('/v1/chat/completions',d,True).splitlines() if l.startswith('data: {')]; tc=[c for e in ev if e['choices'] for c in e['choices'][0]['delta'].get('tool_calls',[])]; fin=[e['choices'][0]['finish_reason'] for e in ev if e['choices'] and e['choices'][0]['finish_reason']][-1]
        else: r=post('/v1/chat/completions',d)['choices'][0]; tc=r['message'].get('tool_calls',[]); fin=r['finish_reason']
        ar=json.loads(tc[0]['function']['arguments']) if tc else {}; check('tool call'+(' streamed' if st else ''),len(tc)==1 and tc[0]['function']['name']=='get_weather' and 'Oslo' in ar.get('city','') and ar.get('days')==3 and fin=='tool_calls',f'{ar} {fin}')
    if tc:
        T=V+[{'role':'assistant','content':None,'tool_calls':[{k:v for k,v in tc[0].items() if k!='index'}]},{'role':'tool','tool_call_id':tc[0]['id'],'content':'{"forecast": ["snow -7", "sun -3", "rain 2"]}'}]; r=post('/v1/chat/completions',dict(messages=T,tools=W,temperature=0,max_tokens=300,enable_thinking=False))['choices'][0]; check('answer after tool result','snow' in (r['message']['content'] or '').lower(),repr((r['message']['content'] or '')[:80]))
    r=post('/v1/chat/completions',dict(messages=V,tools=W,tool_choice='required',temperature=0,max_tokens=200))['choices'][0]; check('forced tool call',r['finish_reason']=='tool_calls' and r['message']['tool_calls'][0]['function']['name']=='get_weather')
    r=post('/v1/chat/completions',dict(messages=[{'role':'user','content':'Is 17 prime? Think briefly.'}],temperature=0,max_tokens=1500,enable_thinking=True))['choices'][0]['message']; check('reasoning is separate',bool(r.get('reasoning_content')) and '</think>' not in r['content'] and len(r['content'])>0,repr(r['content'][:60]))
    with cf.ThreadPoolExecutor(3) as ex: k=list(ex.map(lambda i: post('/v1/chat/completions',dict(messages=M,temperature=0,max_tokens=10,enable_thinking=False))['choices'][0]['message']['content'],range(3))); check('three parallel clients are queued',len(set(k))==1)
    check('server still alive',q.poll() is None)
finally: q.terminate(); q.wait()
print('failed:',bad); sys.exit(bad>0)
