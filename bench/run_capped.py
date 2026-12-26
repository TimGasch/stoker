"""Runs a program that maps a large model file with a hard limit on its working set, so that the rest of the machine keeps its memory (Windows).
  python bench/run_capped.py GB_WORKING_SET GB_COMMIT SECONDS -- PROGRAM ARGS...
Pages of the mapped file beyond the limit go back to the system's file cache. The commit limit stops a program that copies the weights into memory of its own.
Prints the peak of both and the lowest free RAM; ends the program (and only that) if less than 3 GiB stay free or the time is over."""
import ctypes as c,subprocess,sys,time
from ctypes import wintypes as w
K=c.WinDLL('kernel32',use_last_error=True); N=c.WinDLL('ntdll'); P=c.WinDLL('psapi')
class Basic(c.Structure): _fields_=[('t1',c.c_int64),('t2',c.c_int64),('flags',w.DWORD),('lo',c.c_size_t),('hi',c.c_size_t),('n',w.DWORD),('aff',c.c_size_t),('prio',w.DWORD),('sched',w.DWORD)]
class Ext(c.Structure): _fields_=[('b',Basic),('io',c.c_uint64*6),('pmem',c.c_size_t),('jmem',c.c_size_t),('ppeak',c.c_size_t),('jpeak',c.c_size_t)]
class Mem(c.Structure): _fields_=[('cb',w.DWORD),('faults',w.DWORD)]+[(n,c.c_size_t) for n in('wspeak','ws','a','b','d','e','commit','cpeak','private')]
class St(c.Structure): _fields_=[('n',w.DWORD),('load',w.DWORD)]+[(n,c.c_uint64) for n in('tot','avail','tp','ap','tv','av','ae')]
K.CreateJobObjectW.restype=w.HANDLE; H=w.HANDLE; G=2**30
def ok(r,what):
    if not r: raise SystemExit(f'{what}: error {c.get_last_error()}')
def free(): s=St(); s.n=c.sizeof(s); K.GlobalMemoryStatusEx(c.byref(s)); return s.avail/G
def main():
    i=sys.argv.index('--'); ws,cm,sec=(float(x) for x in sys.argv[1:i]); q=subprocess.Popen(sys.argv[i+1:],creationflags=0x4|0x4000)      # suspended until the limits hold
    h=H(int(q._handle)); j=H(K.CreateJobObjectW(None,None)); e=Ext(); e.b.flags=0x100|0x2000; e.pmem=int(cm*G)   # commit per process; ends with this script. The working set limit in the job would need a privilege, the hard one of the process does not
    try:
        ok(K.SetInformationJobObject(j,9,c.byref(e),c.sizeof(e)),'job limits'); ok(K.AssignProcessToJobObject(j,h),'assign'); ok(K.SetProcessWorkingSetSizeEx(h,c.c_size_t(64<<20),c.c_size_t(int(ws*G)),w.DWORD(2|4)),'hard limit')
    except SystemExit: q.kill(); raise
    N.NtResumeProcess(h); t=time.time(); low=99; m=Mem(); m.cb=c.sizeof(m); top=[0,0]; why=''
    while q.poll() is None:
        P.GetProcessMemoryInfo(h,c.byref(m),m.cb); top=[max(top[0],m.ws/G),max(top[1],m.private/G)]; f=free(); low=min(low,f)
        if f<3 or time.time()-t>sec: why='less than 3 GiB free' if f<3 else 'time is over'; q.kill(); break
        time.sleep(.25)
    r=q.wait(); print(f'capped run: {time.time()-t:.0f} s, working set at most {top[0]:.2f} GiB (limit {ws:g}), private memory at most {top[1]:.2f} GiB (limit {cm:g}), lowest free RAM {low:.1f} GiB, exit {r}'+(f', STOPPED: {why}' if why else ''),flush=True); sys.exit(76 if why else r)
main()
