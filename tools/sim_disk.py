"""Offline estimate for three levels of experts (VRAM, system RAM, SSD) from an expert trace of Qwen4 (RX_TRACE) and measured SSD read times.
Every use counts; experts are ranked by a decaying score, like in src/experts.cpp. An estimate for another model, not a measurement.
python tools/sim_disk.py TRACE USAGE SHARE_VRAM SHARE_RAM [USES_PER_LAYER LAYERS]"""
import sys,numpy as np
sys.path.insert(0,'tools'); from sim_policy import load,L,E
T=np.array([[0,0],[1,.503],[2,.766],[3,.993],[4,1.254],[6,1.657],[8,2.122],[10,2.550],[20,4.781],[40,9.351]])   # results/ssd/disk_cpu2.txt, 8 threads: ms for n experts of one layer
def main():
    tr=load(sys.argv[1]); pr=np.loadtxt(sys.argv[2]).ravel().astype(np.float32); pr=np.pad(pr,(0,max(0,L*E-len(pr))),constant_values=2*pr.mean())[:L*E]; sv,sr=float(sys.argv[3]),float(sys.argv[4]); k,nl=(int(x) for x in sys.argv[5:7]) if len(sys.argv)>6 else (10,48)
    M=40*E; nv,nr,ring=int(sv*M),int(sr*M),int(.0104*M); dec=.993
    for name,prior in (('counts of another text known',pr),('nothing known',np.ones_like(pr))):
        prior=prior[:M]; ss=prior/(prior.sum()/(40*8))/(1-dec); o=np.argsort(-prior,kind='stable'); lev=np.full(M,2,np.int8); lev[o[:nv]]=0; lev[o[nv:nv+nr]]=1; sc=np.zeros(M,np.float32); age=np.full(M,-10**9); n=0; hit=np.zeros(3); ms=0.; reads=0; step=0
        for t,ids in tr:
            if t>8: continue
            ids=ids[ids<M]; step+=1; u=np.unique(ids); dk=u[lev[u]==2]; lru=np.sort(age)[-ring]; miss=dk[(age[dk]<lru)|(age[dk]<0)]; age[dk]=step
            c=np.bincount(miss//E,minlength=40)*(k/8.); ms+=np.interp(c,T[:,0],T[:,1]).sum()*nl/40; reads+=len(miss); n+=t
            for j in range(3): hit[j]+=np.count_nonzero(lev[ids]==j)
            sc*=dec**t; np.add.at(sc,ids,1); v=sc+.1*ss
            for a,b in ((1,0),(2,1)):      # up to 8 exchanges per step between neighbouring levels; from the disk only what is in the slots
                ca=np.where(lev==a)[0]; ca=ca if a==1 else ca[age[ca]>=max(lru,0)]; cb=np.where(lev==b)[0]
                if not len(ca): continue
                x=ca[np.argsort(-v[ca])[:8]]; y=cb[np.argsort(v[cb])[:8]]; m=min(len(x),len(y)); ok=v[x[:m]]>v[y[:m]]*1.5+1; lev[x[:m][ok]]=b; lev[y[:m][ok]]=a
        h=hit/hit.sum(); ram=h[1]*k*nl*1.4e6/25e9*1e3; disk=ms/n; print(f'{name}: {n} tokens, uses in VRAM {h[0]:.1%}, RAM {h[1]:.1%}, SSD {h[2]:.1%} ({reads/hit.sum():.1%} really read)')
        for fixed in (12.,18.): print(f'   GPU and round trips {fixed:.0f} ms + RAM over PCIe {ram:.1f} ms + SSD {disk:.1f} ms = {1e3/(fixed+ram+disk):.1f} t/s (calculated)')
main()
