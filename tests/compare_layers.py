"""Compares RX_DUMP of this engine with tests/llama_layers.py: python tests/compare_layers.py DUMP REF.npz   (Qwen 4)"""
import sys
import numpy as np
b=open(sys.argv[1],'rb').read(); r=np.load(sys.argv[2]); o=0; N=2048
while o<len(b):
    il,kind,T=np.frombuffer(b,np.uint32,3,o); a=np.frombuffer(b,np.float32,int(T)*N,o+12); o+=12+4*int(T)*N
    for n in ([f'hc_mixed-{il}'],[f'linear_attn_out-{il}',f'attn_output-{il}'],[],[f'ffn_out-{il}'])[kind]:
        if n in r and r[n].size==a.size: x=r[n]; e=np.linalg.norm((a-x).reshape(int(T),N),axis=1)/np.linalg.norm(x.reshape(int(T),N),axis=1); print(f'{n:22} error {np.linalg.norm(a-x)/np.linalg.norm(x):.2e}  worst token {int(e.argmax())} {e.max():.2e}')
