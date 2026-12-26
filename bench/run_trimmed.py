"""Runs one of our own benchmark programs and returns its file-mapped pages to the system while the model loads (see trim.py)."""
import os,subprocess,sys,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from trim import Trim
q=subprocess.Popen(sys.argv[1:]); t=Trim(q.pid); t0=time.time()
while q.poll() is None and time.time()-t0<float(os.environ.get('TRIM_SECONDS','25')): time.sleep(.5)
t.stop(); sys.exit(q.wait())
