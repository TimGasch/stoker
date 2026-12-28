"""Offline tests of the terminal chat (tools/chat.py) against a small stand-in for the server."""
import argparse, http.server, io, json, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"tools"))
import chat as C
import re

n = bad = 0
def ok(name, x):
    global n, bad
    n += 1; bad += not x; print("ok  " if x else "FAIL", name)

got, mode = [], "own"
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def handle_one_request(self):
        try: super().handle_one_request()
        except ConnectionError: self.close_connection = True   # Ctrl+C on the other side
    def do_GET(self): self.send_response(200); self.end_headers()
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); got.append(b)
        if mode == "bad":
            t = b'{"error":{"message":"prompt too long"}}'; self.send_response(400); self.send_header("Content-Length", str(len(t))); self.end_headers(); self.wfile.write(t); return
        self.send_response(200); self.end_headers()
        put = lambda j: self.wfile.write(b"data: "+json.dumps(j).encode()+b"\n\n")
        if b["enable_thinking"]: put({"choices": [{"delta": {"reasoning_content": "hm "}}]}); put({"choices": [{"delta": {"reasoning_content": "yes"}}]})
        put({"choices": [{"delta": {"content": "\n\nGrüße"}}]}); put({"choices": [{"delta": {"content": " €"}}]})
        put({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        t = {"ttft_ms": 200.0, "decode_tps": 100.0, "steps": 100} if mode == "own" else {"cache_n": 10, "prompt_n": 40, "prompt_ms": 200.0, "predicted_n": 151, "predicted_ms": 1500.0, "predicted_per_second": 100.0}
        put({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 151, "prompt_tokens_details": {"cached_tokens": 10}}, "timings": t}); self.wfile.write(b"data: [DONE]\n\n")
web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=web.serve_forever, daemon=True).start()

class Fake:
    port, load_s, log = web.server_port, 12.5, ["experts: 7 of 9 in VRAM"]
    class p: poll = staticmethod(lambda: None)
    facts = C.Server.facts
entry = dict(name="m", quant="Q4", engine="stoker", drafts=1, kv_bits=4, ctx=4096)
def new(**k): return C.Chat(Fake(), entry, argparse.Namespace(**(dict(verbose=False, nothink=False, hidethinking=False, temp=None, max=None, system=None) | k)), out=io.StringIO())

c = new(); c.ask("eins"); t = c.out.getvalue()
ok("no banner for single prompts", C.LOGO not in t)
ok("thoughts and answer", "Thinking...\nhm yes\n...done thinking.\n\nGrüße €\n" in t); ok("no technical data without --verbose", "eval rate" not in t)
c.ask("zwei"); ok("history with thoughts", [m["role"] for m in got[-1]["messages"]] == ["user", "assistant", "user"] and got[-1]["messages"][1] == {"role": "assistant", "content": "Grüße €", "reasoning_content": "hm yes"})
c = new(verbose=True, nothink=True, system="kurz", temp=0.0, max=77); c.ask("x"); t = c.out.getvalue(); b = got[-1]
ok("options reach the server", b["messages"][0] == {"role": "system", "content": "kurz"} and b["temperature"] == 0 and b["max_tokens"] == 77 and b["enable_thinking"] is False)
ok("numbers", all(x in t for x in ("50 token(s), 10 of them kept", "200.00 tokens/s", "151 token(s)", "1.50 s", "100.00 tokens/s", "1.50 (1 drafted, about 50 % accepted)", "201 of 4096", "7 of 9 in VRAM", "12.50 s")))
mode = "llama"; c = new(verbose=True, nothink=True); c.ask("x"); t = c.out.getvalue(); ok("numbers of llama.cpp", all(x in t for x in ("200.00 tokens/s", "100.00 tokens/s", "1.50 s")) and "per step" not in t); mode = "own"
c = new(hidethinking=True); c.ask("x"); ok("hidden thoughts", c.out.getvalue() == "Grüße €\n")
mode = "bad"; c = new(); ok("error is shown, history unchanged", c.ask("x") is False and "prompt too long" in c.out.getvalue() and c.log == []); mode = "own"

lines = iter(["/set verbose", "/set nothink", "/set temp 0,5", "/set temp 9", "/set system Sei nett", '"""a', 'b"""', "", "/show", "/clear", "/what", "/bye", "never"])
c = new(); before = len(got); c.loop(lambda p: next(lines)); t = c.out.getvalue()
ok("one ASCII banner before the chat greeting", C.LOGO.isascii() and t.startswith(C.LOGO+"\n\nAsk something") and t.count(C.LOGO) == 1)
colored = new(); colored.color = True; colored.loop(lambda _: "/bye")
intro = colored.out.getvalue().split("\n\n")[0]
ok("three flame colors, reset before the prompt", len(set(re.findall(r"\x1b\[38;2;[\d;]+m", intro))) == 3 and re.findall(r"\x1b\[[\d;]+m", intro)[-1] == "\x1b[0m" and re.sub(r"\x1b\[[\d;]+m", "", intro) == C.LOGO)
import logo
class Screen(io.StringIO):
    pass
seen = lambda line: re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", line)
lines_of = logo.frame(logo.wordmark(), ["x"*logo.WW]*9)
ok("start screen: fixed size, three flame colours", len(lines_of) == logo.ROWS and max(len(seen(l)) for l in lines_of) <= logo.WIDTH and {c for row in logo.flame() for c in row} == {None, logo.YELLOW, logo.ORANGE, logo.RED})
facts = ["experts: 7 of 9 in VRAM (1.00 GB)", "Some Card, loaded in 2.0 s, 11.60 GB on the GPU"]
for animate, end in ((True, "done"), (True, "fail"), (False, "done"), (False, "fail")):
    s = Screen(); splash = logo.Splash(s, "m", "Q4", 4096, animate=animate); splash.start(); time.sleep(.15)
    splash.done(facts) if end == "done" else splash.fail()
    shown = s.getvalue()
    ok(f"start screen {'animated' if animate else 'still'}, {end}: terminal left as before", shown.count("\x1b[?25l") == shown.count("\x1b[?25h") and shown.count("\x1b[?7l") == shown.count("\x1b[?7h") and (end == "fail" or all(x in seen(shown) for x in ("4,096 tokens", "7 of 9 in VRAM", "Some Card", "ready"))))
ok("version and stage on the start screen", f"{logo.STAGE} {logo.NUMBER}" in C.LOGO and f"{logo.STAGE.upper()} {logo.NUMBER}" in seen(logo.badge()))
import subprocess as sp
models_py = str(Path(C.__file__).parent/"models.py")
ok("--version and -v", all(sp.run([sys.executable, models_py, a], capture_output=True, text=True).stdout == f"stoker {logo.VERSION}\n" for a in ("--version", "-v", "--v", "version")))
ok("commands", c.verbose and not c.think and c.temp == 0.5 and c.system == "Sei nett" and c.log == [] and "not a sensible number" in t and "/set verbose" in t and next(lines) == "never")
ok("several lines, one question", len(got) == before+1 and got[-1]["messages"][-1]["content"] == "a\nb")
def stop(p, k=[0]):
    k[0] += 1
    if k[0] == 1: raise KeyboardInterrupt
    raise EOFError
c = new(); c.loop(stop); ok("Ctrl+C at the prompt, Ctrl+Z ends", "/bye to quit" in c.out.getvalue())
class Break(io.StringIO):
    def write(self, t):
        if t.startswith("Grüße"): raise KeyboardInterrupt
        return super().write(t)
c = new(nothink=True); c.out = Break(); ok("Ctrl+C keeps the words so far", c.ask("x") and "(stopped)" in c.out.getvalue() and c.log[-1]["content"] == "Grüße")
def fit(e, t):
    if t == "9m": raise ValueError("too large")
    return e | {"ctx": int(t)}
starts = []
def launch(e):
    starts.append(e["ctx"])
    if e["ctx"] == 666: raise RuntimeError("no memory")
    f = Fake(); f.stop = lambda: starts.append("stop"); return f
c = new(nothink=True); c.fit, c.launch, c.s = fit, launch, launch(entry); c.ask("x"); starts.clear()
c.command("/set ctx 8192"); ok("other context, conversation kept", c.ctx == 8192 and starts == ["stop", 8192] and len(c.log) == 2 and "8192" in c.out.getvalue())
c.command("/set parameter num_ctx 16384"); ok("written as in Ollama", c.ctx == 16384); c.ask("y"); ok("answers may use the new length", got[-1]["max_tokens"] == 16384 and len(got[-1]["messages"]) == 3)
starts.clear(); c.command("/set ctx 9m"); c.command("/set ctx 300"); c.command("/set ctx 16384"); ok("impossible, too small for the conversation, unchanged", c.ctx == 16384 and starts == [] and "too large" in c.out.getvalue() and "would not fit" in c.out.getvalue())
c.command("/set ctx 666"); ok("a failed start goes back", c.ctx == 16384 and starts == ["stop", 666, 16384] and "back to 16384" in c.out.getvalue())
s = C.Server([sys.executable, "-c", f"import sys,time; print('experts: 1 of 2', file=sys.stderr, flush=True); time.sleep(60)"], web.server_port); time.sleep(.5)
ok("server starts, its lines are kept", s.facts() == ["experts: 1 of 2"]); s.stop(); ok("and is stopped", s.p.poll() is not None)
try: C.Server([sys.executable, "-c", "import sys; sys.exit('no memory')"], C.free_port()); r = ""
except RuntimeError as x: r = str(x)
ok("a failed start is explained", "no memory" in r)
import subprocess
q = subprocess.run([sys.executable, "-c", f"import sys,os; sys.path.insert(0, {str(Path(C.__file__).parent)!r}); import chat; s = chat.Server([sys.executable, '-c', 'import time; time.sleep(60)'], {web.server_port}); print(s.p.pid, flush=True); os._exit(1)"], capture_output=True, text=True)
time.sleep(1); alive = subprocess.run(["tasklist", "/FI", f"PID eq {int(q.stdout)}", "/NH"], capture_output=True, text=True, errors="replace").stdout or ""
ok("the server ends when the chat is killed", q.stdout.strip() not in alive)
print(n-bad, "of", n, "passed"); sys.exit(bad > 0)
