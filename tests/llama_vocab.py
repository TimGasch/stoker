"""Tokeniser of llama.cpp through its library with vocab_only, i.e. without loading weights. ids = Vocab(MODEL).encode(text)"""
import ctypes as c,os
B=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'third_party_build','llama-current','bin')
class P(c.Structure): _fields_=[('devices',c.c_void_p),('ot',c.c_void_p),('ngl',c.c_int32),('split',c.c_int),('load',c.c_int),('lazy',c.c_int),('main',c.c_int32),('ts',c.c_void_p),('cb',c.c_void_p),('cbu',c.c_void_p),('kv',c.c_void_p),('vocab_only',c.c_bool),('check',c.c_bool),('extra',c.c_bool),('no_host',c.c_bool),('no_alloc',c.c_bool),('mtp',c.c_bool)]
class Vocab:
    def __init__(s,path):
        os.add_dll_directory(B); s.l=l=c.CDLL(os.path.join(B,'llama.dll')); l.llama_model_default_params.restype=P; l.llama_model_load_from_file.argtypes=[c.c_char_p,P]; l.llama_model_load_from_file.restype=c.c_void_p; l.llama_model_get_vocab.argtypes=[c.c_void_p]; l.llama_model_get_vocab.restype=c.c_void_p
        l.llama_tokenize.argtypes=[c.c_void_p,c.c_char_p,c.c_int32,c.POINTER(c.c_int32),c.c_int32,c.c_bool,c.c_bool]; l.llama_backend_init(); p=l.llama_model_default_params(); assert not p.vocab_only and p.extra in(0,1); p.vocab_only=True; p.ngl=0; m=l.llama_model_load_from_file(path.encode(),p); assert m,'load failed'; s.v=l.llama_model_get_vocab(m)
    def encode(s,t,special=True,bos=False): b=t.encode(); n=len(b)+16; a=(c.c_int32*n)(); k=s.l.llama_tokenize(s.v,b,len(b),a,n,bos,special); return list(a[:k])
