"""Intermediate results of llama.cpp through its library: python tests/llama_layers.py MODEL IDS_FILE OUT.npz REGEX [n_gpu_layers]   (guarded job)
Keeps every tensor whose name matches REGEX, as float32, for one decode call with all tokens of the first line of IDS_FILE."""
import ctypes as c,os,re,sys
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from llama_vocab import B,P
os.add_dll_directory(B); L=c.CDLL(os.path.join(B,'llama.dll')); G=c.CDLL(os.path.join(B,'ggml-base.dll'))
CB=c.CFUNCTYPE(c.c_bool,c.c_void_p,c.c_bool,c.c_void_p)
class C(c.Structure): _fields_=[(n,c.c_uint32) for n in('n_ctx','n_batch','n_ubatch','n_seq_max','n_rs_seq','n_outputs_max','n_outputs_max_per_seq')]+[('nt',c.c_int32),('ntb',c.c_int32)]+[(n,c.c_int) for n in('ctx_type','rope','pool','attn','fa')]+[(n,c.c_float) for n in('rfb','rfs','yef','yaf','ybf','ybs')]+[('yoc',c.c_uint32),('cb',CB),('ud',c.c_void_p),('tk',c.c_int),('tv',c.c_int),('mcs',c.c_size_t),('mcp',c.c_float),('kod',c.c_char_p),('ac',c.c_void_p),('acd',c.c_void_p)]+[(n,c.c_bool) for n in('emb','offk','noperf','opoff','swa','kvu')]+[('smp',c.c_void_p),('nsmp',c.c_size_t),('other',c.c_void_p)]
class BT(c.Structure): _fields_=[('n',c.c_int32)]+[(k,c.c_void_p) for k in('tok','embd','pos','nseq','seq','logits')]
f=lambda l,n,r,*a: (setattr(getattr(l,n),'restype',r),setattr(getattr(l,n),'argtypes',list(a)),getattr(l,n))[2]
f(L,'llama_model_default_params',P); f(L,'llama_model_load_from_file',c.c_void_p,c.c_char_p,P); f(L,'llama_context_default_params',C); f(L,'llama_init_from_model',c.c_void_p,c.c_void_p,C); f(L,'llama_decode',c.c_int32,c.c_void_p,BT); f(L,'llama_batch_get_one',BT,c.c_void_p,c.c_int32); f(L,'llama_get_logits_ith',c.POINTER(c.c_float),c.c_void_p,c.c_int32)
f(G,'ggml_get_name',c.c_char_p,c.c_void_p); f(G,'ggml_nbytes',c.c_size_t,c.c_void_p); f(G,'ggml_nelements',c.c_int64,c.c_void_p); f(G,'ggml_backend_tensor_get',None,c.c_void_p,c.c_void_p,c.c_size_t,c.c_size_t)
model,ids,out,rx=sys.argv[1:5]; ngl=int(sys.argv[5]) if len(sys.argv)>5 else 0; R=re.compile(rx); K={}
def cb(t,ask,_):
    n=G.ggml_get_name(t).decode('utf8','replace')
    if not R.fullmatch(n): return not ask
    if ask: return True
    k,b=G.ggml_nelements(t),G.ggml_nbytes(t); a=np.empty(b//4,np.float32); G.ggml_backend_tensor_get(t,a.ctypes.data,0,b)
    if b==4*k: K[n]=a
    return True
cb=CB(cb); L.llama_backend_init(); p=L.llama_model_default_params(); p.ngl=ngl; m=L.llama_model_load_from_file(model.encode(),p); assert m; q=L.llama_context_default_params(); q.n_ctx=2048; q.n_batch=q.n_ubatch=512; q.nt=q.ntb=6; q.cb=cb; x=L.llama_init_from_model(m,q); assert x
t=np.array(open(ids).readline().split(),np.int32); b=L.llama_batch_get_one(t.ctypes.data,len(t)); r=L.llama_decode(x,b); lg=np.ctypeslib.as_array(L.llama_get_logits_ith(x,-1),(int(os.environ.get('N_VOCAB','248320')),)).copy(); o=np.argsort(-lg)[:5]; print('decode',r,'top',[(int(i),round(float(lg[i]),3)) for i in o],len(K),'tensors'); np.savez(out,**K)
