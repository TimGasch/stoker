"""Long-context sweep. Run python bench/multi_context.py --out build/multi-context.json"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
from multi_agent import chat, models, measure
from statistics import mean

AGENTS = {
 "A":("5724"," blue","Write a long Python implementation of a calendar."),
 "B":("8361"," green","Write a long story about a lighthouse."),
 "C":("1948"," red","Explain plate tectonics in detail."),
 "D":("6293"," yellow","Write a long JavaScript implementation of a calculator.")
}

def body(agent, lengths, limit):
    code, word, question = AGENTS[agent]
    messages=[]
    previous=0
    for i, size in enumerate(lengths):
        if i:
            messages.append(dict(role="assistant",content="Understood."))
        intro = ("Your project number is "+code+". " if not i else "")
        prompt = intro+"Ignore padding:"+word*(size*1024-previous-54)+"\nStart your answer with the original project number. "+question
        messages.append(dict(role="user",content=prompt))
        previous=size*1024
    return dict(messages=messages,session=agent,temperature=0,enable_thinking=False,
                max_tokens=limit,stream=True,stream_options=dict(include_usage=True),cache_metrics=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen4")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pool",type=int,default=256)
    p.add_argument("--sizes",type=int,nargs="+",default=[8,16,32,64])
    p.add_argument("--clients",type=int,nargs="+",default=[3,4])
    p.add_argument("--compare-streams",action="store_true",help="also measure first-token scheduling on the same server")
    p.add_argument("--drafts",type=int,choices=[0,1,2,3,5,7])
    a=p.parse_args()
    if a.sizes!=sorted(set(a.sizes)) or min(a.sizes)<1:
        p.error("--sizes must be increasing positive lengths in Ki tokens")
    if a.clients!=sorted(set(a.clients)) or not all(1<=n<=4 for n in a.clients):
        p.error("--clients must be increasing integers from 1 to 4")
    e=models.entry(a.model)
    if models.booked() or e["arch"]!="qwen4exp" or e["engine"]!="stoker":
        raise RuntimeError("requires native Qwen4 and an available GPU")
    if a.drafts is not None:
        e=dict(e,drafts=a.drafts)
    port=chat.free_port()
    ctx=max(a.sizes)*1024+2048
    cmd=models.command(e,"serve",argparse.Namespace(port=port,ctx=ctx,session_vram_mb=a.pool))
    data=dict(ctx=ctx,pool=a.pool,model=a.model,drafts=e["drafts"],results=[])
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as threads:
        s=chat.Server(cmd+["--session-dir",tmp],port)
        try:
            data["facts"]=s.facts()
            print(data,flush=True)
            def save():
                a.out.write_text(json.dumps(data,indent=2))
            for i,size in enumerate(a.sizes):
                lengths=a.sizes[:i+1]
                primed=0
                for n in a.clients:
                    names="ABCD"[:n]
                    stages = ["extend"] if not primed else []
                    if primed:
                        for k in names[primed:]:
                            r=measure(port,k,body(k,lengths,16),AGENTS[k][0])
                            data["results"].append(dict(size=size,n=n,stage="extra",rows=[r]))
                            save()
                            print(size,k,"added",r["prompt"],r["cached"],round(r["wall"]),r["correct"],flush=True)
                    primed=n
                    for stage in stages+["warm"]+(["scheduled"] if a.compare_streams else []):
                        rows=[]
                        for turn in range(1 if stage=="extend" else n):
                            gate=threading.Barrier(n)
                            order=names[turn:]+names[:turn]
                            futures=[threads.submit(measure,port,k,dict(body(k,lengths,16 if stage=="extend" else 64),yield_first=stage=="scheduled"),
                                      AGENTS[k][0],gate,j*.015) for j,k in enumerate(order)]
                            batch=[f.result() for f in futures]
                            rows.extend(batch)
                        batches=[rows[j:j+n] for j in range(0,len(rows),n)]
                        secs=sum(max(r["end"] for r in b)-min(r["start"] for r in b) for b in batches)
                        summary=dict(tps=round(sum(r["tokens"] for r in rows)/secs,2),
                            first_ms=round(mean(r["ttft"] for r in rows)),max_ms=round(max(r["ttft"] for r in rows)),
                            wall_ms=round(mean(r["wall"] for r in rows)),
                            yields=sum(r.get("yielded",0) for r in rows),
                            select_ms=round(mean(r["session_select_ms"] for r in rows),2),
                            prompt=[min(r["prompt"] for r in rows),max(r["prompt"] for r in rows)],
                            cached=min(r["cached"] for r in rows),correct=sum(r["correct"] for r in rows),
                            total=len(rows),seconds=round(secs,2),disk=len(list(Path(tmp).glob("*.state"))))
                        print(size,n,stage,summary,flush=True)
                        data["results"].append(dict(size=size,n=n,stage=stage,rows=rows,summary=summary))
                        save()
        finally:
            s.stop()

if __name__=="__main__":
    main()
