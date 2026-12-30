"""Four agents whose conversations grow turn by turn. Run python bench/agent_turns.py --out build/agent-turns.json

Every agent starts with a long history of source text, then each round all agents send new text at once and read a
fixed number of output tokens. Reported: total output tokens per second and the time each client waits for its first
token. The history grows as in a real agent, so this is not the identical-prompt case of multi_context.py."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import statistics
import tempfile
import threading
import time
from multi_agent import chat, models

ROOT = Path(__file__).resolve().parents[1]
CORPUS = {"A": "src/*.cpp", "B": "tools/*.py", "C": "shaders/*.comp", "D": "tests/*.py"}
CHARS_PER_TOKEN = 2.5      # measured on this source text with Qwen4; the report shows the real prompt lengths


def corpus(pattern):
    text = "".join("\n### " + p.name + "\n" + p.read_text(encoding="utf-8", errors="replace")
                   for p in sorted(ROOT.glob(pattern)))
    if not text:
        raise RuntimeError("no files for " + pattern)
    return text


def take(source, at, tokens):
    n = int(tokens * CHARS_PER_TOKEN)
    out = ""
    while len(out) < n:
        i = (at + len(out)) % len(source)
        out += source[i:i + n - len(out)]
    return out, at + n


def send(port, body, gate, delay):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    gate.wait(timeout=120)
    time.sleep(delay)
    start = time.perf_counter()
    first, text, final = None, "", None
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read())
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            obj = json.loads(line[6:])
            if obj.get("session_warning"):
                raise RuntimeError(obj["session_warning"])
            if "usage" in obj:
                final = obj
            for choice in obj.get("choices", []):
                part = choice.get("delta", {}).get("content") or ""
                if part and first is None:
                    first = time.perf_counter()
                text += part
        end = time.perf_counter()
    finally:
        conn.close()
    if not final or first is None:
        raise RuntimeError("empty response")
    usage = final["usage"]
    return dict(start=start, end=end, wait_ms=(first - start) * 1000, tokens=usage["completion_tokens"],
                prompt=usage["prompt_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"],
                text=text, **final.get("cache_metrics", {}), **final["timings"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen4")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool", type=int, default=1536)
    p.add_argument("--agents", type=int, default=4, choices=[1, 2, 3, 4])
    p.add_argument("--history", type=int, default=28000, help="tokens of each conversation before the first round")
    p.add_argument("--new", type=int, default=250, help="new tokens per agent and round")
    p.add_argument("--output", type=int, default=256, help="output tokens per agent and round")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--ctx", type=int, default=34816)
    p.add_argument("--drafts", type=int, choices=[0, 1, 2, 3, 5, 7])
    p.add_argument("--yield-first", action="store_true")
    p.add_argument("--batch", type=int, choices=[1, 2, 3, 4], help="stoker serve --batch: conversations decode together")
    p.add_argument("--stagger", type=float, default=.015, help="seconds between the sends of the agents in a round")
    a = p.parse_args()
    e = models.entry(a.model)
    if models.booked() or e["engine"] != "stoker":
        raise RuntimeError("requires a model that runs in Stoker and an available GPU")
    if a.drafts is not None:
        e = dict(e, drafts=a.drafts)
    if a.batch:
        e = dict(e, drafts=0)      # joint decoding runs without drafts
    names = "ABCD"[:a.agents]
    source = {k: corpus(CORPUS[k]) for k in names}
    at = dict.fromkeys(names, 0)
    history = {}
    for k in names:
        chunk, at[k] = take(source[k], 0, a.history)
        history[k] = [dict(role="user", content="Read this code.\n" + chunk + "\nWhat does it do?")]
    port = chat.free_port()
    pool = 0 if a.batch else a.pool            # every joint conversation keeps its own state
    cmd = models.command(e, "serve", argparse.Namespace(port=port, ctx=a.ctx, session_vram_mb=pool))
    if a.batch:
        cmd += ["--batch", str(a.batch)]
    data = dict(vars(a), out=str(a.out), drafts=e["drafts"], results=[])

    def body(k, limit):
        return dict(messages=history[k], session=k, temperature=0, enable_thinking=False, max_tokens=limit,
                    ignore_eos=True, yield_first=a.yield_first, stream=True,
                    stream_options=dict(include_usage=True), cache_metrics=True)

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as threads:
        server = chat.Server(cmd + ["--session-dir", tmp], port)
        try:
            data["facts"] = server.facts()
            print(data["facts"], flush=True)
            for turn in range(a.rounds + 1):
                gate = threading.Barrier(len(names))
                order = names[turn % len(names):] + names[:turn % len(names)]
                limit = 16 if turn == 0 else a.output          # round 0 only reads the histories
                futures = {k: threads.submit(send, port, body(k, limit), gate, j * a.stagger)
                           for j, k in enumerate(order)}
                rows = {k: f.result() for k, f in futures.items()}
                seconds = max(r["end"] for r in rows.values()) - min(r["start"] for r in rows.values())
                summary = dict(
                    tps=round(sum(r["tokens"] for r in rows.values()) / seconds, 1),
                    wait_ms=round(statistics.mean(r["wait_ms"] for r in rows.values())),
                    max_wait_ms=round(max(r["wait_ms"] for r in rows.values())),
                    prompt=max(r["prompt"] for r in rows.values()),
                    reread=round(statistics.mean(r["prompt"] - r["cached"] for r in rows.values())),
                    switch_ms=round(statistics.mean(r.get("session_select_ms", 0) for r in rows.values()), 1),
                    decode_tps=round(statistics.mean(r["decode_tps"] for r in rows.values()), 1),
                    yields=sum(r.get("yielded", 0) for r in rows.values()), seconds=round(seconds, 2))
                print(turn, summary, flush=True)
                data["results"].append(dict(round=turn, rows=rows, summary=summary))
                a.out.write_text(json.dumps(data, indent=1))
                for k, r in rows.items():
                    history[k].append(dict(role="assistant", content=r["text"]))
                    chunk, at[k] = take(source[k], at[k], a.new)
                    history[k].append(dict(role="user", content="Now this part:\n" + chunk + "\nAnything wrong here?"))
            steady = data["results"][1:]
            total = dict(
                tps=round(sum(r["tokens"] for x in steady for r in x["rows"].values())
                          / sum(x["summary"]["seconds"] for x in steady), 1),
                wait_ms=round(statistics.mean(r["wait_ms"] for x in steady for r in x["rows"].values())),
                max_wait_ms=max(x["summary"]["max_wait_ms"] for x in steady))
            data["total"] = total
            print("total", total, flush=True)
            a.out.write_text(json.dumps(data, indent=1))
        finally:
            server.stop()


if __name__ == "__main__":
    main()
