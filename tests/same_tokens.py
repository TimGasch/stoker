"""Compares the token lines of marked runs in one log: runs with the same drafts must be identical. python tests/same_tokens.py LOG"""
import re,sys
R={};cur=None
for l in open(sys.argv[1],encoding='utf8',errors='replace'):
    if l.startswith('## '): cur=l.strip()[3:]; k=cur; n=1
    if l.startswith('## '):
        while k in R: n+=1; k=f'{cur} #{n}'
        cur=k; R[cur]=[]
    elif cur and re.match(r'^\d+ \d+ \d+ ',l): R[cur].append(l.split())
G={}
for k,v in R.items(): G.setdefault(re.search(r'drafts (\d)',k).group(1) if 'drafts' in k else '',[]).append((k,v))
for d,L in G.items():
    L=[x for x in L if x[1]]
    for k,v in L[1:]: print(f'drafts {d}: {k} against {L[0][0]}:',['same' if a==b else next(i for i in range(min(len(a),len(b))+1) if a[:i+1]!=b[:i+1]) for a,b in zip(L[0][1],v)])
