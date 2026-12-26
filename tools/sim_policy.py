"""Offline simulation of expert placement on a recorded trace (RX_TRACE). Cost model: a cold use reads one expert over PCIe, an exchange
moves two. Prints the average PCIe time per token for several policies; the engine uses the best simple one."""
import sys,struct,numpy as np
L,E=41,256; B=1.74e6; PC=28.0e9
def load(p):
    b=open(p,'rb').read(); o=0; out=[]
    while o+8<=len(b):
        t,n=struct.unpack_from('<II',b,o); o+=8; out.append((t,np.frombuffer(b,np.uint16,n,o))); o+=2*n
    return out
def run(tr,prior,slots,dec,wp,swaps,ratio,add,cross=False):
    P=prior.copy(); order=np.argsort(-P,kind='stable'); hot=np.zeros(L*E,bool); hot[order[:slots]]=True; sc=np.zeros(L*E,np.float32); cold=ex=n=0
    ss=P/(P.sum()/(L*8))/(1-dec)
    for t,ids in tr:
        if t>8: hot_=0; continue
        cold+=np.count_nonzero(~hot[ids]); n+=t; sc*=dec**t; sc[ids]+=1; v=sc+wp*ss
        if swaps:
            h=np.where(hot,-1e9,v).reshape(L,E); c=np.where(hot,v,1e9).reshape(L,E)
            if cross:
                hv=np.where(hot,-1e9,v); cv=np.where(hot,v,1e9); a=np.argpartition(-hv,swaps)[:swaps]; b=np.argpartition(cv,swaps)[:swaps]; a=a[np.argsort(-hv[a])]; b=b[np.argsort(cv[b])]; ok=hv[a]>cv[b]*ratio+add; a,b=a[ok],b[ok]
            else:
                hi=h.argmax(1); lo=c.argmin(1); g=h[np.arange(L),hi]-c[np.arange(L),lo]; ok=h[np.arange(L),hi]>c[np.arange(L),lo]*ratio+add; k=np.argsort(-np.where(ok,g,-1e9))[:swaps]; k=k[ok[k]]; a=k*E+hi[k]; b=k*E+lo[k]
            hot[a]=True; hot[b]=False; ex+=len(a)
    return cold/n,ex/n,(cold+1.3*ex)*B/PC/n*1e3
if __name__=='__main__':
    tr=load(sys.argv[1]); pr=np.loadtxt(sys.argv[2]).ravel().astype(np.float32); pr=np.pad(pr,(0,L*E-len(pr)),constant_values=2*pr.mean()); slots=int(sys.argv[3]) if len(sys.argv)>3 else 4691
    print('passes',len(tr),'tokens',sum(t for t,_ in tr if t<=8),'slots',slots); print('policy: decay prior swaps ratio add cross -> cold uses, exchanges, PCIe ms per token')
    print('static',['%.2f'%x for x in run(tr,pr,slots,.985,.3,0,1,1)]); R=[]
    for dec in (.97,.985,.993,.997):
        for wp in (.1,.3):
            for sw in (4,8,16):
                for ra,ad in ((1.25,1),(1.5,2),(2,1),(1.5,4)):
                    for cr in (False,True): R.append((run(tr,pr,slots,dec,wp,sw,ra,ad,cr),(dec,wp,sw,ra,ad,cr)))
    R.sort(key=lambda r:r[0][2]); 
    for r in R[:12]: print(r[1],['%.2f'%x for x in r[0]])
    print('current (0.985,0.3,8,1.25,1,False)',['%.2f'%x for x in run(tr,pr,slots,.985,.3,8,1.25,1,False)])
