"""Tensor formats and bytes of a GGUF file by role (layer number removed). python tools/gguf_sum.py FILE"""
import collections,os,re,struct,sys
S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}; N={0:'F32',1:'F16',8:'Q8_0',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',29:'IQ1_M',30:'BF16',10:'Q2_K',11:'Q3_K'}
def read(p):
    f=open(p,'rb'); f.read(4); v,nt,nk=struct.unpack('<IQQ',f.read(20)); rs=lambda: f.read(struct.unpack('<Q',f.read(8))[0]).decode('utf8','replace'); al=32
    for _ in range(nk):
        k=rs(); t,=struct.unpack('<I',f.read(4))
        if t==8: rs()
        elif t==9:
            et,n=struct.unpack('<IQ',f.read(12)); [rs() for _ in range(n)] if et==8 else f.seek(n*S[et],1)
        else: b=f.read(S[t]); al=struct.unpack('<I',b)[0] if k=='general.alignment' else al
    T=[]
    for _ in range(nt): n=rs(); d,=struct.unpack('<I',f.read(4)); dims=struct.unpack('<%dQ'%d,f.read(8*d)); ty,off=struct.unpack('<IQ',f.read(12)); T.append([n,dims,ty,off])
    T.sort(key=lambda x:x[3]); end=os.path.getsize(p)-(f.tell()+al-1)//al*al
    return [(n,tuple(x for x in d if x!=1) or (1,),ty,(T[i+1][3] if i+1<len(T) else end)-o) for i,(n,d,ty,o) in enumerate(T)]
if __name__=='__main__':
    G=collections.OrderedDict()
    for n,d,ty,b in sorted(read(sys.argv[1]),key=lambda x:re.sub(r'\d+','#',x[0])): k=(re.sub(r'^blk\.\d+','blk.#',n),d); g=G.setdefault(k,[0,collections.Counter()]); g[0]+=b; g[1][N.get(ty,ty)]+=1
    for (n,d),(b,c) in G.items(): print(f'{n:42} {"x".join(map(str,d)):18} {b/1e6:9.1f} MB  {dict(c)}')
