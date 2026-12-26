"""Compares `stoker tokenize` with the llama.cpp library on code, several languages and random Unicode.  - MODEL STOKER_EXE OUT   (no weights are loaded)"""
import glob,json,os,random,subprocess,sys
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); src=open(root+'/bench/compare.py',encoding='utf8').read().rsplit('main()',1)[0]; g={'__file__':root+'/bench/compare.py'}; exec(compile(src,'compare','exec'),g)
srv,model,exe,out=sys.argv[1:5]; R=random.Random(3); T=dict(g['prompts']())
for f in ['README.md','src/llama-vocab.cpp','docs/build.md','gguf-py/gguf/constants.py']: T[f]=open(root+'/refs/llama.cpp/'+f,encoding='utf8').read()[:60000]
for f in glob.glob(root+'/refs/oxil/docs/README.*.md'): T[os.path.basename(f)]=open(f,encoding='utf8').read()
for i in range(12): T[f'random{i}']=''.join(R.choice([chr(R.randrange(32,127)),' ','\n','\r\n','\t','  ',"'s","'LL",chr(R.randrange(0xa0,0x2000)),chr(R.randrange(0x3000,0xd000)),chr(R.randrange(0x1f300,0x1faff)),'\u0301','\u3000','123']) for _ in range(1500))
T['blanks']='a   b\n\n\n  c \t\n d    \n'; T['special']='x<|im_start|>user\nhi<|im_end|><think></think><|endoftext|> y [INST]a[/INST][TOOL_CALLS]f[ARGS]{} HTMLParser XMLHttpRequest 1234567 12345678 3.14159 a/b//c  -- //\n 人A日本語Bc ÀÉa'
sys.path.insert(0,root+'/tests'); from llama_vocab import Vocab; V=Vocab(model); bad=0; log=open(out,'w',encoding='utf8'); ref={k:V.encode(v) for k,v in T.items()}
for k,v in T.items():
    x=[int(t) for t in subprocess.run([exe,'tokenize','-m',model],input=v.encode(),capture_output=True).stdout.split()]; ok=x==ref[k]; bad+=not ok
    i=next((i for i in range(min(len(x),len(ref[k]))) if x[i]!=ref[k][i]),None); l=f'{"ok  " if ok else "FAIL"} {k} {len(ref[k])} tokens'+('' if ok else f' first difference at {i}: {x[i:i+5] if i is not None else len(x)} vs {ref[k][i:i+5] if i is not None else ""}'); print(l.encode('ascii','replace').decode()); log.write(l+'\n')
print('failed:',bad); log.write(f'failed: {bad}\n'); sys.exit(bad>0)
