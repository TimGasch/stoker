"""Small fixed question set with answers a program can check. Rough guard against models ruined by low bit widths, not a benchmark.
  python bench/quiz.py OUT.json -- SERVER COMMAND...      (server must listen on port 18562; run inside a guarded job)"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1].as_posix()
import json,re,subprocess,sys,time,urllib.request
from trim import Trim
Q=[('What is 17 * 23? Answer with the number only.',r'\b391\b'),('What is 1024 / 32 + 7? Answer with the number only.',r'\b39\b'),
('A train travels 180 km in 2.5 hours. What is its average speed in km/h? Answer with the number only.',r'\b72\b'),
('A shirt costs 40 euros after a 20 % discount. What was the original price in euros? Answer with the number only.',r'\b50\b'),
('What is the capital of Australia? One word.',r'Canberra'),('Which planet has the largest mass in our solar system? One word.',r'Jupiter'),
('What is the chemical symbol for tungsten? Answer with the symbol only.',r'\bW\b'),('In which year did the Berlin Wall fall? Answer with the year only.',r'1989'),
('Wer schrieb "Die Verwandlung"? Nur den Nachnamen.',r'Kafka'),('Was ist der Plural von "das Haus"? Nur das Wort.',r'Häuser'),
('Translate to French: "The cat sleeps." Answer with the sentence only.',r'[Ll]e chat dort|[Ll]a chatte dort'),
('What does this Python expression evaluate to: sum(x*x for x in range(5))? Answer with the number only.',r'\b30\b'),
('What does this Python expression evaluate to: "abcdef"[1:4]? Answer with the string only.',r'\bbcd\b'),
('Write a Python function is_prime(n). Reply with one code block only.','CODE'),
('Tom is older than Anna. Anna is older than Ben. Who is the youngest? One word.',r'Ben'),
('If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer yes or no.',r'\b[Yy]es\b'),
('How many letters "r" are in the word "strawberry"? Answer with the number only.',r'\b3\b|[Tt]hree'),
('Which number comes next: 2, 6, 12, 20, 30, ? Answer with the number only.',r'\b42\b'),
('Reply with exactly this JSON and nothing else: {"status": "ok", "count": 3}',r'^\s*(```(json)?\s*)?\{\s*"status":\s*"ok",\s*"count":\s*3\s*\}\s*(```)?\s*$'),
('What is the derivative of x^3 + 2x with respect to x? Answer with the expression only.',r'3\s*\*?\s*x\s*(\^|\*\*)?\s*\{?(2|²)\}?\s*\+\s*2|3x²\s*\+\s*2')]
def code_ok(t):
    m=re.search(r'```(?:python)?\s*(.*?)```',t,re.S); src=(m.group(1) if m else t)
    # model output is untrusted: only a plain function without imports, attribute tricks or I/O is executed, in a separate isolated process with a time limit
    if re.search(r'import (?!math\b)|__|open|exec|eval|input|os\.|sys\.',src): return False
    r=subprocess.run([sys.executable,'-I','-c',src+'\nprint([n for n in range(60) if is_prime(n)]==[2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59])'],capture_output=True,text=True,timeout=10); return r.stdout.strip().endswith('True')
if __name__=='__main__':
    U='http://127.0.0.1:18562'; out=sys.argv[1]; q=subprocess.Popen(sys.argv[3:]+['--port','18562'],stdout=open(out+'.server.log','w'),stderr=subprocess.STDOUT); t=Trim(q.pid); R=[]
    try:
        while True:
            try: urllib.request.urlopen(U+'/health',timeout=2); break
            except Exception:
                if q.poll() is not None: sys.exit('server ended')
                time.sleep(.3)
        t.stop()
        sys.path.insert(0,ROOT+'/coord'); import pc; sens=pc.Sensors()
        for p,a in Q:
            t0=time.time()
            while time.time()-t0<90 and (sens.read() or {}).get('memory',0)>76: time.sleep(1)   # answers are not timed, so the card may cool down
            d=dict(messages=[dict(role='user',content=p)],temperature=0,max_tokens=600,chat_template_kwargs=dict(enable_thinking=False)); r=json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=400))
            m=r['choices'][0]['message']; x=m.get('content') or ''; x=re.sub(r'<think>.*?</think>','',x,flags=re.S).strip(); ok=False
            try: ok=code_ok(x) if a=='CODE' else bool(re.search(a,x))
            except Exception as e: x+=f' [{e}]'
            R.append(dict(q=p,answer=x,thought=len(m.get('reasoning_content') or ''),ok=ok)); print('ok  ' if ok else 'MISS',p[:60],'->',x[:80].replace('\n',' '),flush=True)
        print(f"{sum(r['ok'] for r in R)} of {len(R)} right")
    finally: q.terminate(); q.wait()
    json.dump(R,open(out,'w'),indent=1)
