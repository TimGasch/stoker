"""Waits until the card's hotspot is below 60 C (or the limit given as argument), at most 4 minutes. Read-only sensors of coord/pc.py. Before every run that keeps the card at full load."""
import os,sys,time
sys.path.insert(0,os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'coord')); import pc
lim=float(sys.argv[1]) if len(sys.argv)>1 else 60; s=pc.Sensors(); t=time.time()
while time.time()-t<240 and (s.read() or {}).get('hotspot',0)>=lim: time.sleep(2)
print(f'# cooled {time.time()-t:.0f} s, {s.read()}')
