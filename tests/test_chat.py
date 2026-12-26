"""Chat rendering of `stoker render` against the original templates from the GGUF files, rendered with Jinja2.
  python tests/test_chat.py STOKER_EXE QWEN4_TEMPLATE QWEN35_TEMPLATE NEMO_TEMPLATE QWEN38_TEMPLATE GEMMA_TEMPLATE INKLING_TEMPLATE"""
import copy,json,re,subprocess,sys
import jinja2,jinja2.sandbox
exe=sys.argv[1]; bad=0
def env():
    e=jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True); e.filters['tojson']=lambda x,**k: json.dumps(x,ensure_ascii=False,sort_keys=k.get('sort_keys',False),separators=k.get('separators'))
    def rx(m): raise ValueError(m)
    e.globals['raise_exception']=rx; return e
T={k:env().from_string(re.sub(r'\{%-? *(end)?generation *-?%\}','',open(p,encoding='utf8').read())) for k,p in (('qwen4',sys.argv[2]),('qwen35',sys.argv[3]),('nemochonk',sys.argv[4]),('qwen38',sys.argv[5]),('gemma4',sys.argv[6]),('inkling2_loop',sys.argv[7]))}
tools=[{'type':'function','function':{'name':'read_file','description':'Reads a file, "quoted" – ä','parameters':{'type':'object','properties':{'path':{'type':'string'},'limit':{'type':'integer','default':10},'ratio':{'type':'number','default':0.50}},'required':['path']}}},{'type':'function','function':{'name':'list','description':'','parameters':{'type':'object','properties':{}}}}]
U=lambda t: {'role':'user','content':t}; S={'role':'system','content':'You are a careful helper.\n'}
call=lambda i,n,a: {'id':i,'type':'function','function':{'name':n,'arguments':json.dumps(a,ensure_ascii=False)}}
A1={'role':'assistant','content':'I will look.','reasoning_content':'Need the file.\n','tool_calls':[call('c1','read_file',{'path':'src/ä.txt','limit':5}),call('c2','list',{})]}
A2={'role':'assistant','content':None,'tool_calls':[call('c1','read_file',{'path':'a\nb','limit':5,'opts':{'x':[1,2.5,None,True]}})]}
R=lambda i,t: {'role':'tool','tool_call_id':i,'content':t}
cases={'one question':([U('Hi')],None),'system':([S,U('Hi ä 日本 "x"')],None),'several turns':([S,U('a'),{'role':'assistant','content':'  b  '},U('c')],None),'reasoning in history':([U('a'),{'role':'assistant','content':'b','reasoning_content':' r1 '},U('c')],None),
'tools':([U('Read it')],tools),'tools and system':([S,U('Read it')],tools),'tool results':([S,U('Read it'),A1,R('c1','text one'),R('c2','text two')],tools),'results in other order':([U('Read it'),A1,R('c2','two'),R('c1','one')],tools),
'nested arguments':([U('x'),A2,R('c1','r')],tools),'after tools':([U('x'),A1,R('c1','r'),R('c2','q'),{'role':'assistant','content':'Done.','reasoning_content':'ok'},U('Thanks')],tools),'text parts':([{'role':'user','content':[{'type':'text','text':'one '},{'type':'text','text':'two'}]}],None)}
def as_dict(ms):
    ms=copy.deepcopy(ms)
    for m in ms:
        for c in m.get('tool_calls') or []: c['function']['arguments']=json.loads(c['function']['arguments'])
    return ms
for fam,t in T.items():
    for n,(ms,tl) in cases.items():
        for think in (True,False):
            want=t.render(messages=ms if fam=='nemochonk' else as_dict(ms),tools=tl,add_generation_prompt=True,enable_thinking=think,bos_token='<bos>' if fam=='gemma4' else '<s>',eos_token='</s>',**(dict(reasoning_effort='high' if think else 'low') if fam=='nemochonk' else dict(reasoning_effort='high' if think else 'none') if fam=='inkling2_loop' else {})); d=dict(messages=ms,enable_thinking=think); d.update(tools=tl) if tl else None
            r=subprocess.run([exe,'render','-m',fam],input=json.dumps(d).encode(),capture_output=True); got=r.stdout.decode('utf8'); ok=got==want; bad+=not ok
            if not ok:
                i=next((i for i in range(min(len(got),len(want))) if got[i]!=want[i]),min(len(got),len(want))); print('FAIL',fam,n,think,'at',i,'\n  want',repr(want[max(0,i-40):i+80]),'\n  got ',repr(got[max(0,i-40):i+80]),r.stderr.decode('utf8','replace')[:200])
print(f'{6*2*len(cases)} renderings, failed: {bad}'); sys.exit(bad>0)
