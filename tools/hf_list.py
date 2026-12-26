"""Lists GGUF/safetensors files of Hugging Face repositories with size and hash (public API, no login): hf_list.py REPO [filter]"""
import json,sys,urllib.request
for r in sys.argv[1].split(','):
    try:
        i=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{r}',timeout=30)); t=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{r}/tree/main?recursive=true',timeout=30))
    except Exception as e: print('==',r,e); continue
    print('==',r,'licence',[x[8:] for x in i.get('tags',[]) if x.startswith('license:')],'gated',i.get('gated'))
    for f in t:
        if f['path'].endswith(('.gguf','.safetensors')) and (len(sys.argv)<3 or any(k in f['path'] for k in sys.argv[2].split(','))): print(f"  {f['size']/1e9:7.2f} GB {f['path']} sha256 {f.get('lfs',{}).get('oid','')[:16]}")
