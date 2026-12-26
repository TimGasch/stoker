"""Leading tokens of rxrun ("top5" lines of the last run in LOG) against tests/first_token.py. python tests/compare_first.py REF.json LOG"""
import json,re,sys
R=json.load(open(sys.argv[1])); t=open(sys.argv[2],encoding='utf8',errors='replace').read(); t=t[max(0,t.rfind('\n# 20')):]; O=[[(int(a),float(b)) for a,b in re.findall(r'(\d+):(-?[\d.]+)',l)] for l in t.splitlines() if l.startswith('top5')]
same=0; D=[]
for (k,v),o in zip(R.items(),O):
    d={i:p-v['top'][0][1] for i,p in v['top']}; same+=o[0][0]==v['top'][0][0]; e=[(x-o[0][1])-d[i] for i,x in o[1:] if i in d]; D+=[abs(x) for x in e]; print(f"{k:10} {len(v['ids']):5} tokens  {'same' if o[0][0]==v['top'][0][0] else 'OTHER'}  own "+' '.join(f'{i}:{x-o[0][1]:.2f}' for i,x in o)+'  | ref '+' '.join(f'{i}:{p:.2f}' for i,p in list(d.items())[:5]))
print(f'same first token {same} of {len(O)}, mean difference of the gaps {sum(D)/max(1,len(D)):.3f}')
