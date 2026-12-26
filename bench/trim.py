"""Returns file-mapped pages of one of our own child processes to the system while it loads a model (they stay in the file cache)."""
import ctypes as c,threading,time
from ctypes import wintypes as w
k=c.WinDLL('kernel32'); k.OpenProcess.restype=w.HANDLE; k.OpenProcess.argtypes=w.DWORD,w.BOOL,w.DWORD; k.K32EmptyWorkingSet.argtypes=w.HANDLE,; k.CloseHandle.argtypes=w.HANDLE,
class Trim:
    def __init__(self,pid,every=.7):
        self.h=k.OpenProcess(0x0100|0x0400,False,pid); self.on=True; self.t=threading.Thread(target=self.run,args=(every,),daemon=True); self.t.start()
    def run(self,every):
        while self.on: k.K32EmptyWorkingSet(self.h); time.sleep(every)
    def stop(self): self.on=False; self.t.join(); k.CloseHandle(self.h)
