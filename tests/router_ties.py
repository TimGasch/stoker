import numpy as np,struct,sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1].as_posix()
exec(open(ROOT+'/tmp/dd.py').read().split("K=['mix a'")[0])
p=ROOT+'/models/q4gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'; S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}; f=open(p,'rb'); f.read(4); v,nt,nk=struct.unpack('<IQQ',f.read(20)); rs=lambda: f.read(struct.unpack('<Q',f.read(8))[0]).decode('utf8','replace')
for _ in range(nk):
    rs(); t,=struct.unpack('<I',f.read(4))
    if t==8: rs()
    elif t==9:
        et,n=struct.unpack('<IQ',f.read(12)); [rs() for _ in range(n)] if et==8 else f.seek(n*S[et],1)
    else: f.seek(S[t],1)
T={}
for _ in range(nt): n=rs(); d,=struct.unpack('<I',f.read(4)); dims=struct.unpack('<%dQ'%d,f.read(8*d)); ty,off=struct.unpack('<IQ',f.read(12)); T[n]=(dims,ty,off)
base=(f.tell()+31)//32*32; ref=np.load(ROOT+'/tmp/gsq_ref.npz'); gaps=[]
for il in range(40):
    f.seek(base+T[f'blk.{il}.ffn_gate_inp.weight'][2]); W=np.frombuffer(f.read(256*2048*4),np.float32).reshape(256,2048); X=A[(il,2)][224:268]; L=np.sort(X@W.T,axis=1)[:,::-1]; g=L[:,7]-L[:,8]; gaps+=[(float(g[t]),il,t) for t in range(44)]
    if il==4: o=np.argsort(-(X[34]@W.T)); q=X[34]@W.T; y4=C[(4,2)][224+34]@W.T; print('layer 4 token 34: experts 7..10',o[6:10],'logits, passes of 1:',q[o[6:10]].round(5),'passes of 4:',y4[o[6:10]].round(5))
gaps.sort(); print('smallest gaps between the 8th and 9th expert (gap, layer, token):',[(round(a,5),b,c) for a,b,c in gaps[:8]],'median',round(gaps[len(gaps)//2][0],3))
