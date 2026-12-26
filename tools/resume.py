"""Shows why GPU work is halted; with --yes "WHO SAID SO" removes tmp/HALT and notes it in results/halts.txt."""
import os,sys,time
p=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'tmp','HALT')
if not os.path.exists(p): sys.exit('not halted')
t=open(p).read().strip(); print(t)
if len(sys.argv)>2 and sys.argv[1]=='--yes': open(os.path.join(os.path.dirname(os.path.dirname(p)),'results','halts.txt'),'a').write(f"{t} | released {time.strftime('%F %T')} by {sys.argv[2]}\n"); os.remove(p); print('released')
