"""Token ids of the last output line of an rxrun log -> text, using the GGUF vocabulary. detok.py MODEL LOG"""
import re,struct,sys
def vocab(p):
    f=open(p,'rb'); f.read(4); v,nt,nk=struct.unpack('<IQQ',f.read(20)); rs=lambda: f.read(struct.unpack('<Q',f.read(8))[0]).decode('utf8','replace'); S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    for _ in range(nk):
        k=rs(); t,=struct.unpack('<I',f.read(4))
        if t==8: rs()
        elif t==9:
            et,n=struct.unpack('<IQ',f.read(12)); a=[rs() for _ in range(n)] if et==8 else f.seek(n*S[et],1)
            if k=='tokenizer.ggml.tokens': return a
        else: f.seek(S[t],1)
bs=[b for b in range(256) if 33<=b<=126 or 161<=b<=172 or b>=174]; m={chr(b):b for b in bs}; x=256
for b in range(256):
    if b not in bs: m[chr(x)]=b; x+=1
V=vocab(sys.argv[1])
for l in open(sys.argv[2],encoding='utf8',errors='replace'):
    if re.match(r'^\d+ \d+ ',l): last=l
sys.stdout.reconfigure(encoding='utf8'); print(b''.join(bytes(m.get(c,63) for c in V[int(i)]) for i in last.split()).decode('utf8','replace'))
