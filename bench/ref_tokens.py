"""Reference token ids from an installed llama-server: tokenizes a prompt, generates greedily, stores ids and top logprobs as JSON."""
import json,os,subprocess,sys,time,urllib.request
srv,dll,model,out,ngen=sys.argv[1:6]; extra=sys.argv[6:]; P=['The history of the Roman Empire began','def quicksort(arr):\n    """Sort a list."""\n','Erkläre kurz, warum der Himmel blau ist.']; U='http://127.0.0.1:18556'
long_=open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'refs/llama.cpp/docs/build.md'),encoding='utf8').read(); P+=[long_[:6000],long_[:24000]]
env=dict(os.environ)
if dll!='-': env['GGML_BACKEND_PATH']=dll; env['PATH']=os.path.dirname(dll)+os.pathsep+env['PATH']
def post(p,d): return json.load(urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=200))
q=subprocess.Popen([srv,'-m',model,'-ngl','99','-c','16384','-t','2','-np','1','--port','18556','--no-webui']+extra,env=env,stdout=open(out+'.server.log','w'),stderr=subprocess.STDOUT)
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from trim import Trim; tr=Trim(q.pid)
try:
    for _ in range(400):
        try: urllib.request.urlopen(U+'/health',timeout=2); break
        except Exception: time.sleep(.3)
    tr.stop(); r=[]
    for s in P:
        ids=post('/tokenize',{'content':s})['tokens']; x=post('/completion',{'prompt':ids,'n_predict':int(ngen),'temperature':0,'ignore_eos':True,'cache_prompt':False,'return_tokens':True,'n_probs':5})
        r.append(dict(prompt=ids,out=x['tokens'],text=x['content'],top=[[(t['id'],t['logprob']) for t in c['top_logprobs']] for c in x['completion_probabilities']],timings=x['timings'])); print(len(ids),x['content'][:100].replace('\n','|'),x['timings']['predicted_per_second'])
    json.dump(r,open(out,'w'))
finally: q.terminate(); q.wait()
