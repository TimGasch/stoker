"""Long-context prompts with five hidden facts (needles) at 5, 25, 50, 75 and 95 % depth, then a question for all of them.
  python bench/needles.py make TOKENS OUT.txt      text (real source code and documentation), about TOKENS tokens; also OUT.json with the answers
  python bench/needles.py check OUT.json ANSWER.txt"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1].as_posix()
import glob,json,random,re,sys
C=['Lisbon','Oslo','Nairobi','Quito','Hanoi']
if sys.argv[1]=='make':
    n=int(sys.argv[2]); R=random.Random(n); fs=sorted(glob.glob(ROOT+'/refs/llama.cpp/src/**/*.cpp',recursive=True)+glob.glob(ROOT+'/refs/llama.cpp/ggml/src/**/*.c*',recursive=True)+glob.glob(ROOT+'/refs/llama.cpp/docs/**/*.md',recursive=True)+glob.glob(ROOT+'/refs/llama.cpp/**/*.py',recursive=True)+glob.glob(ROOT+'/refs/oxil/crates/**/*.rs',recursive=True)); R.shuffle(fs)
    t='';need=int(n*3.05)
    for f in fs:
        t+=f'\n// file: {f.split("refs/")[1]}\n'+open(f,encoding='utf8',errors='ignore').read()[:60000]
        if len(t)>need: break
    t=t[:need]; A={c:str(R.randrange(100000,999999)) for c in C}; parts=[];last=0
    for c,d in zip(C,(.05,.25,.5,.75,.95)): i=t.find('\n',int(len(t)*d)); parts+=[t[last:i],f'\nRemember this: the access code for {c} is {A[c]}.\n']; last=i
    t=''.join(parts)+t[last:]; q='<|im_start|>user\nHere is a collection of files.\n'+t+'\n\nSomewhere in these files there are five sentences that state an access code for a city. List the access codes for Lisbon, Oslo, Nairobi, Quito and Hanoi, one per line as "City: code".<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    open(sys.argv[3],'w',encoding='utf8',newline='\n').write(q); json.dump(A,open(sys.argv[3].rsplit('.',1)[0]+'.json','w')); print(len(q),'characters',A)
else:
    A=json.load(open(sys.argv[2])); s=open(sys.argv[3],encoding='utf8',errors='ignore').read(); ok=[c for c,v in A.items() if v in s]; print(f'{len(ok)}/5 needles found:',ok,'| missing:',[c for c in A if c not in ok])
