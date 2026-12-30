"""Two-client Qwen4 test. Run from the repository root with python bench/multi_agent.py qwen4."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import statistics
import sys
import tempfile
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import chat
import models


def toy():
    for reserved in (False,True):
        slots = [[],[]] if reserved else [[]]
        misses = [0,0]
        for _ in range(64):
            for i, expert in enumerate("ABCDE"):
                agent = int(i != 0)
                cache = slots[agent if reserved else 0]
                if expert in cache:
                    cache.remove(expert)
                else:
                    misses[agent] += 1
                cache.append(expert)
                if len(cache) > ((1,3)[agent] if reserved else 4):
                    cache.pop(0)
        print("LRU", "1+3" if reserved else "shared", misses, flush=True)
        assert misses == ([1,256] if reserved else [64,256])


def request(port, agent, session, padding, limit, gate=None, lag=False):
    code, word, question = (("5724"," blue","Write a long Python implementation of a calendar.") if agent=="A"
                            else ("8361"," green","Write a long story about a lighthouse."))
    text = "Your project number is "+code+". Ignore padding:" + word*padding + "\nStart your answer with the project number. "+question
    body = dict(messages=[dict(role="user",content=text)],temperature=0,enable_thinking=False,
                max_tokens=limit,stream=True,stream_options=dict(include_usage=True),cache_metrics=True)
    if session:
        body["session"]=session
    return measure(port,agent,body,code,gate, .015 if lag else 0)


def measure(port, agent, body, code, gate=None, delay=0):
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=900)
    if gate:
        gate.wait(timeout=30)
    if delay:
        time.sleep(delay)
    start=time.perf_counter()
    first=None
    output=""
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(body),{"Content-Type":"application/json"})
        response=conn.getresponse()
        if response.status!=200:
            raise RuntimeError(response.read())
        final=None
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            obj=json.loads(line[6:])
            if obj.get("session_warning"):
                raise RuntimeError(obj["session_warning"])
            if "usage" in obj:
                final=obj
            for choice in obj.get("choices",[]):
                chunk=choice.get("delta",{}).get("content") or ""
                if chunk and first is None:
                    first=time.perf_counter()
                output+=chunk
        end=time.perf_counter()
    finally:
        conn.close()
    if not final or not first:
        raise RuntimeError("empty response")
    u=final["usage"]
    metrics=final["cache_metrics"]
    assert 0 <= metrics["small_pass_misses"] <= metrics["small_pass_uses"]
    return dict(agent=agent,start=start,end=end,ttft=(first-start)*1000,wall=(end-start)*1000,
                tokens=u["completion_tokens"],cached=u["prompt_tokens_details"]["cached_tokens"],
                output_hash=hashlib.sha256(output.encode()).hexdigest(),
                prompt=u["prompt_tokens"],correct=code in output[:30],**metrics,**final["timings"])


def report(label, rows):
    duration=max(r["end"] for r in rows)-min(r["start"] for r in rows)
    print(label, "aggregate tok/s",round(sum(r["tokens"] for r in rows)/duration,1),flush=True)
    for agent in "AB":
        sub=[r for r in rows if r["agent"]==agent]
        if not sub:
            continue
        def avg(k):
            return round(statistics.mean(r[k] for r in sub),1)
        misses=sum(r["small_pass_misses"] for r in sub)
        total=sum(r["small_pass_uses"] for r in sub)
        print(agent, {k:avg(k) for k in ("ttft","wall","session_select_ms","ttft_ms","decode_tps","cached","tokens")},
              "miss %",round(100*misses/total,2),"correct",sum(r["correct"] for r in sub),"/",len(sub),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",nargs="?",default="qwen4")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--padding",type=int,default=1024)
    parser.add_argument("--server-args",nargs=argparse.REMAINDER,default=[])
    a=parser.parse_args()
    toy()
    e=models.entry(a.model)
    if e["arch"]!="qwen4exp" or e["engine"]!="stoker" or models.booked():
        raise RuntimeError("requires native Qwen4 and an available GPU")
    port=chat.free_port()
    cmd=models.command(e,"serve",argparse.Namespace(port=port,ctx=max(8192,a.padding+2048)))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
        s=chat.Server(cmd+["--session-dir",tmp,*a.server_args],port)
        try:
            print(s.facts(),flush=True)
            data={}
            def run(agent,name,limit=64,gate=None,lag=False):
                return request(port,agent,name,a.padding,limit,gate,lag)
            for label in ("grouped","alternating","concurrent","long-first","unnamed"):
                names={k:(None if label=="unnamed" else k) for k in "AB"}
                for k in "AB":
                    run(k,names[k],16)
                rows=[]
                if label in ("concurrent","long-first"):
                    for i in range(a.rounds):
                        gate=threading.Barrier(2)
                        futures=[pool.submit(run,k,names[k],(256 if k=="A" else 32) if label=="long-first" else 64,
                                             gate,k==("B" if label=="long-first" or i%2==0 else "A")) for k in "AB"]
                        rows.extend(f.result() for f in futures)
                else:
                    order="A"*a.rounds+"B"*a.rounds if label=="grouped" else "AB"*a.rounds
                    for k in order:
                        rows.append(run(k,names[k]))
                data[label]=rows
                report(label,rows)
                if a.out:
                    a.out.write_text(json.dumps(data,indent=2))
        finally:
            s.stop()

if __name__=="__main__":
    main()
