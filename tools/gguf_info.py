"""Print GGUF header information (read-only, standard library only)."""
import struct,sys,collections
T={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0'}
F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rd(f,t):
    if t==8:
        n,=struct.unpack('<Q',f.read(8)); return f.read(n).decode('utf8','replace')
    if t==9:
        et,n=struct.unpack('<IQ',f.read(12))
        if et in F and n>64: f.seek(n*struct.calcsize('<'+F[et]),1); return f'[{n} x {F[et]}]'
        v=[rd(f,et) for _ in range(n)]; return v if n<=8 else f'[{n}] {v[:3]!r}'
    s='<'+F[t]; return struct.unpack(s,f.read(struct.calcsize(s)))[0]
def info(p):
    with open(p,'rb') as f:
        if f.read(4)!=b'GGUF': return None
        v,nt,nk=struct.unpack('<IQQ',f.read(20)); kv={}
        for _ in range(nk):
            k=rd(f,8); t,=struct.unpack('<I',f.read(4)); kv[k]=rd(f,t)
        ts=[]
        for _ in range(nt):
            n=rd(f,8); d,=struct.unpack('<I',f.read(4)); dim=struct.unpack(f'<{d}Q',f.read(8*d)); t,o=struct.unpack('<IQ',f.read(12)); ts.append((n,dim,T.get(t,t),o))
    return kv,ts
if __name__=='__main__':
    for p in sys.argv[1:]:
        r=info(p)
        if not r: continue
        kv,ts=r; print('==',p[-60:],kv.get('general.architecture'),kv.get('general.name'))
        for k,v in kv.items():
            if not k.startswith(('tokenizer','general.')) : print('  ',k,str(v)[:110])
        print('  types',dict(collections.Counter(t[2] for t in ts)),'tensors',len(ts))
