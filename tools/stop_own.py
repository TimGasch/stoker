"""Stops waiting test scripts of this project: python tools/stop_own.py NAME...   Only bash processes whose command line runs tmp/NAME from this project
and python processes that are still waiting in coord/pc.py below them; never this process, its parents, or a running job."""
import json,os,subprocess,sys
P=json.loads(subprocess.run(['powershell','-NoProfile','-Command',"Get-CimInstance Win32_Process | select ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress"],capture_output=True).stdout.decode('utf8','replace')); T={p['ProcessId']:p for p in P}
keep=set(); x=os.getpid()
while x in T and x not in keep: keep.add(x); x=T[x]['ParentProcessId']
hit={p['ProcessId'] for p in P if p['ProcessId'] not in keep and p['Name']=='bash.exe' and any((p['CommandLine'] or '').rstrip().endswith('tmp/'+n) for n in sys.argv[1:])}
def kids(i): return [p['ProcessId'] for p in P if p['ParentProcessId']==i]
todo=list(hit); tree=set()
while todo:
    i=todo.pop(); 
    if i in tree or i in keep: continue
    tree.add(i); todo+=kids(i)
names={i:T[i]['Name'] for i in tree}
if any(n.lower() in('rxrun.exe','stoker.exe','llama-server.exe','llama-bench.exe','llama-perplexity.exe','rxppl.exe') for n in names.values()): sys.exit(f'a job is running below these scripts, nothing stopped: {names}')
for i in tree: print('stop',i,names[i],(T[i]['CommandLine'] or '')[-70:]); subprocess.run(['taskkill','/PID',str(i),'/F'],capture_output=True)
