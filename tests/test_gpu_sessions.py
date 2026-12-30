"""Regression for GPU-resident Qwen4 checkpoints. Run from repo root."""
import sys
import tempfile
from pathlib import Path
from test_sessions import server, post


def conversation(s, names, grow=0):
    logs = {"a":[], "b":[]}
    answers = {"a":[], "b":[]}
    for key in ("ababab" if names else "aaabbb"):
        index = len(answers[key])
        code,city = ("5724","Oslo") if key=="a" else ("8361","Quito")
        task = [f"The reference for {city} is {code}. Ignore the padding."+
                (" blue" if key=="a" else " green")*1024+"\nWhat is the reference? Just the number.",
                "Which city? Give only the city name.",
                "Repeat the reference number and city together."][index]
        if index and grow:
            task="Ignore the padding."+" blue"*grow+"\n"+task
        logs[key].append(dict(role="user",content=task))
        body=dict(messages=logs[key],temperature=0,enable_thinking=False,max_tokens=20,cache_metrics=True)
        if names:
            body["session"]=key
        r=post(s,body)
        assert not r.get("session_warning")
        cached=r["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert cached>=1024 if index else cached==0
        msg=r["choices"][0]["message"]
        answer=msg["content"]
        print(key,index,answer,cached,round(r["cache_metrics"]["session_select_ms"],1),flush=True)
        assert (index==1 or code in answer) and (index==0 or city in answer)
        answers[key].append(answer)
        logs[key].append(msg)
    return answers


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        s=server(*sys.argv[1:3],"--session-vram-mb","160","--session-mb","0","--session-dir",tmp)
        try:
            expected=conversation(s,False)
            assert conversation(s,True)==expected
            assert not list(Path(tmp).glob("cache-*.state"))
            # A and B fill the two slots when C starts. D forces C to disk.
            for k in ("c","d","c"):
                r=post(s,dict(messages=[dict(role="user",content="Say hi "+k)],session=k,
                              temperature=0,max_tokens=4,enable_thinking=False))
            assert (Path(tmp)/"cache-c.state").exists()
            assert r["usage"]["prompt_tokens_details"]["cached_tokens"]>0
            print("GPU slots, isolation and disk fallback passed")
        finally:
            s.stop()
    # Follow-ups that grow by some MiB: the hole a resumed state leaves is too small for the next one, so the pool has to move the other.
    with tempfile.TemporaryDirectory() as tmp:
        s=server(*sys.argv[1:3],"--session-vram-mb","160","--session-mb","0","--session-dir",tmp)
        try:
            expected=conversation(s,False,512)
            assert conversation(s,True,512)==expected
            assert not list(Path(tmp).glob("cache-*.state"))
            assert any("moved together" in line for line in s.log)
            print("growing conversations stayed on the GPU")
        finally:
            s.stop()
