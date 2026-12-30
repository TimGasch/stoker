"""Chat in the terminal, used like `ollama run`: starts the server for one model, talks to it, stops it at the end. Called by tools/models.py."""
from pathlib import Path
import logo
import re
import tempfile
import ctypes, http.client, json, os, socket, subprocess, sys, threading, time

LOGO = r"""       .
      /|           _          _
   . / |     ___  | |_  ___  | | __  ___  _ __
   |/   \   / __| | __|/ _ \ | |/ / / _ \| '__|
  /   .  \  \__ \ | |_| (_) ||   < |  __/| |
  \  /|  /  |___/  \__|\___/ |_|\_\ \___||_|
   '---'"""+f"{'':12}{logo.STAGE} {logo.NUMBER}"

def supports_color(out):
    if not out.isatty() or os.getenv("NO_COLOR") or os.getenv("TERM") == "dumb":
        return False
    if os.name != "nt":
        return True
    import msvcrt
    try:
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(out.fileno()))
    except (OSError, ValueError):
        return False
    kernel = ctypes.windll.kernel32
    mode = ctypes.c_ulong()
    if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    vt = 0x0004  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    return bool(mode.value & vt or kernel.SetConsoleMode(handle, mode.value | vt))


def banner(color):
    if not color:
        return LOGO
    # Match the flame in assets/stoker-logo-dark.svg. Keep the terminal's
    # foreground for the wordmark so it works on light and dark backgrounds.
    shades = ("255;194;75", "255;122;31", "201;54;27")
    rows = []
    for line, band in zip(LOGO.splitlines(), (0, 0, 0, 1, 1, 2, 2), strict=True):
        flame, name = line[:10], line[10:]
        rows.append(f"\x1b[38;2;{shades[band]}m{flame}\x1b[0m{name}")
    return "\n".join(rows)


HELP = """  /set verbose | quiet        show or hide the technical data after every answer
  /attach PATH                add a file, auto-load vision for images and video
  /paste                      attach the clipboard image (requires Pillow)
  /detach                     discard all pending files
  /set think | nothink        let the model think first or not
  /set showthink | hidethink  print the thoughts or not
  /set system TEXT            instruction for the model (starts a new conversation)
  /set temp X | max N         temperature, longest answer in tokens
  /set ctx 64k                context length; loads the model again, the conversation stays
  /show                       model, memory and settings
  /save NAME                  save conversation and prompt state
  /load NAME                  restore a saved conversation
  /sessions                   list saved conversations
  /clear                      forget the conversation
  /bye                        quit (also Ctrl+Z and Enter)
  \"\"\"                         start and end of a text with several lines
  Ctrl+C                      stop the answer"""


def tie(p):
    """Windows ends the server when this program ends, however that happens."""
    if os.name != "nt":
        return None
    k = ctypes.WinDLL("kernel32", use_last_error=True); H = ctypes.c_void_p
    k.CreateJobObjectW.restype = H
    k.SetInformationJobObject.argtypes = H, ctypes.c_int, H, ctypes.c_uint32
    k.AssignProcessToJobObject.argtypes = H, H
    j = k.CreateJobObjectW(None, None)
    info = (ctypes.c_ubyte*144)(); info[16:20] = (0x2000).to_bytes(4, "little")          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k.SetInformationJobObject(j, 9, ctypes.cast(info, H), 144)
    k.AssignProcessToJobObject(j, int(p._handle))
    return j


class Server:
    def __init__(self, cmd, port, wait=600):
        self.port, self.log, t = port, [], time.time()
        # a process group of its own: Ctrl+C stops the answer, not the server
        self.p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=0x200 if os.name == "nt" else 0)
        self.job = tie(self.p)
        threading.Thread(target=self.read, daemon=True).start()
        while True:
            if self.p.poll() is not None:
                time.sleep(.2)
                raise RuntimeError("the model did not start:\n  "+"\n  ".join(self.log[-6:]))
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5); c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            if time.time()-t > wait:
                self.stop(); raise RuntimeError("the model did not start in time")
            time.sleep(.1)
        self.load_s = time.time()-t

    def read(self):
        for l in self.p.stderr:
            self.log.append(l.decode("utf8", "replace").rstrip()); del self.log[200:-100]

    def facts(self):
        """The lines about memory from the start."""
        return [l for l in self.log if l.startswith("experts:") or "on the GPU" in l][:2]

    def stop(self):
        if self.p.poll() is None:
            self.p.kill(); self.p.wait()


def stream(port, body):
    """Yields ('think' | 'text', piece) and at the end ('end', last message with usage and timings)."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body | {"stream": True, "stream_options": {"include_usage": True}}), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            t = r.read().decode("utf8", "replace")
            try: t = json.loads(t)["error"]["message"]
            except (ValueError, KeyError, TypeError): pass
            raise RuntimeError(t)
        last = {}
        for l in r:
            if not l.startswith(b"data: ") or l.strip() == b"data: [DONE]":
                continue
            j = json.loads(l[6:])
            last |= {k: j[k] for k in ("usage", "timings") if j.get(k)}
            for x in j.get("choices", []):
                last["finish"] = x.get("finish_reason") or last.get("finish")
                d = x.get("delta") or {}
                for k, kind in (("reasoning_content", "think"), ("content", "text")):
                    if d.get(k):
                        yield kind, d[k]
        yield "end", last
    finally:
        c.close()                                 # the server notices the closed connection and stops writing


def numbers(last, wall):
    """The same names for the answers of this engine and of llama.cpp."""
    u, t = last.get("usage") or {}, last.get("timings") or {}
    n, g = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    if "decode_tps" in t:                         # this engine
        cached, first = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0), t["ttft_ms"]/1e3
        rate = t["decode_tps"]; dur = (g-1)/rate if rate else 0
    else:                                         # llama.cpp
        cached, first = t.get("cache_n", 0), t.get("prompt_ms", 0)/1e3
        rate, dur = t.get("predicted_per_second", 0), t.get("predicted_ms", 0)/1e3
    return dict(prompt=n, cached=cached, read_s=first, read_rate=(n-cached)/first if first else 0, n=g, write_s=dur, rate=rate, steps=t.get("steps", 0), total=wall, finish=last.get("finish"))


def dur(s):
    return f"{s*1e3:.0f} ms" if s < 1 else f"{s:.2f} s" if s < 60 else f"{int(s//60)} min {s%60:.0f} s"


def report(x, load_s, ctx, drafts, facts, heat=None):
    r = [("total duration", dur(x["total"])), ("load duration", dur(load_s)+" (once, at the start)"),
         ("prompt eval count", f"{x['prompt']} token(s)"+(f", {x['cached']} of them kept from before" if x["cached"] else "")),
         ("prompt eval duration", dur(x["read_s"])), ("prompt eval rate", f"{x['read_rate']:.2f} tokens/s"),
         ("eval count", f"{x['n']} token(s)"), ("eval duration", dur(x["write_s"])), ("eval rate", f"{x['rate']:.2f} tokens/s")]
    if x["steps"] and x["n"] > 1:
        per = (x["n"]-1)/x["steps"]
        r.append(("tokens per step", f"{per:.2f}"+(f" ({drafts} drafted, about {min(1, max(0, (per-1)/drafts))*100:.0f} % accepted)" if drafts else "")))
    used = x["prompt"]+x["n"]
    r += [("context", f"{used} of {ctx} tokens ({100*used/ctx:.1f} %)"), ("stopped because", {"stop": "answer finished", "length": "limit of tokens reached"}.get(x["finish"], str(x["finish"])))]
    r += [("memory", f) for f in facts]
    if heat:
        r.append(("GPU temperature", f"{heat.get('edge', '?')} C, hotspot {heat.get('hotspot', '?')} C, memory {heat.get('memory', '?')} C"))
    return "\n".join(f"{k+':':22}{v}" for k, v in r)


class Chat:
    def __init__(self, server, entry, a, heat=None, out=None, launch=None, resize=None, vision=None):
        self.s, self.e, self.heat, self.out, self.launch, self.fit, self.used = server, entry, heat, out or sys.stdout, launch, resize, 0
        self.verbose, self.think, self.show = a.verbose, not a.nothink, not a.hidethinking
        self.temp, self.max, self.system, self.log = a.temp, a.max, a.system, []
        self.color = supports_color(self.out)
        self.pending = []
        self.greeted = False                      # the start screen of logo.py was shown already
        self.vision = vision
        self.text_entry = None

    def switch(self, target):
        """Only one backend may occupy the GPU. Keep history and recover on startup failure."""
        self.put(f"loading {target['engine']} with {target['ctx']} tokens of context ...\n")
        self.s.stop()
        try:
            self.s = self.launch(target)
        except (RuntimeError, OSError, KeyboardInterrupt) as exc:
            self.put(f"switch failed: {exc}. Restoring {self.e['engine']} ...\n")
            self.s = self.launch(self.e)
            return False
        self.e = target
        return True

    @property
    def ctx(self):
        return self.e["ctx"]

    def resize(self, text):
        """Another context length: the server starts again, the conversation is read again with the next question."""
        try:
            e = self.fit(self.e, text)
        except ValueError as x:
            self.put(f"not possible: {x}\n"); return
        if e["ctx"] == self.ctx:
            self.put(f"context is {self.ctx} already\n"); return
        if self.log and self.used+256 > e["ctx"]:
            self.put(f"the conversation has {self.used} tokens and would not fit; /clear forgets it\n"); return
        self.s.stop()
        try:
            self.s, self.e = self.launch(e), e
        except (RuntimeError, KeyboardInterrupt) as x:
            self.put(f"{e['ctx']} tokens did not work, back to {self.ctx}: {x}\n"); self.s = self.launch(self.e); return
        self.put(f"context is now {self.ctx} tokens"+(", the conversation is kept" if self.log else "")+f". Only for this chat; for good: stoker ctx {self.e['name']} {self.ctx}\n")

    def put(self, t):
        self.out.write(t); self.out.flush()

    def ask(self, text):
        """One question. True if it was answered (or stopped by the user after the first words)."""
        if self.pending:
            import attachments
            text = attachments.content(text, self.pending)
        m = ([{"role": "system", "content": self.system}] if self.system else [])+self.log+[{"role": "user", "content": text}]
        body = {"messages": m, "max_tokens": self.max or self.ctx, "enable_thinking": self.think, "chat_template_kwargs": {"enable_thinking": self.think}}
        if self.temp is not None:
            body["temperature"] = self.temp
        got, mode, last, t = {"think": "", "text": ""}, None, None, time.time()
        dim, off = ("\x1b[2m", "\x1b[0m") if self.color else ("", "")
        try:
            for kind, d in stream(self.s.port, body):
                if kind == "end":
                    last = d; break
                got[kind] += d
                if kind == "think" and not self.show:
                    if mode is None and self.color: self.put(dim+"thinking ..."+off)
                    mode = "hidden"; continue
                if kind != mode:
                    if kind == "think": self.put(dim+"Thinking...\n")
                    elif mode == "think": self.put("\n...done thinking."+off+"\n\n")
                    elif mode == "hidden" and self.color: self.put("\r\x1b[K")
                    if kind == "text": d = d.lstrip("\n")
                    mode = kind
                self.put(d)
        except KeyboardInterrupt:
            self.put(off+"\n(stopped)\n")
        except (OSError, http.client.HTTPException, RuntimeError, ValueError) as x:
            self.put(off+f"\nerror: {x}"+("\n/set ctx makes room for more, /clear starts again" if "context is" in str(x) else "")+"\n")
            if self.s.p.poll() is not None:
                raise RuntimeError("the model has stopped:\n  "+"\n  ".join(self.s.log[-4:]))
            return False
        self.put((off if mode == "think" else "")+"\n")
        if got["text"] or got["think"]:
            self.pending.clear()
            self.log += [{"role": "user", "content": text}, {"role": "assistant", "content": got["text"].strip("\n")} | ({"reasoning_content": got["think"].strip("\n")} if got["think"].strip() else {})]
        if last:
            x = numbers(last, time.time()-t); self.used = x["prompt"]+x["n"]
        if self.verbose and last:
            h = None
            try: h = self.heat and self.heat()
            except Exception: pass
            self.put("\n"+report(x, self.s.load_s, self.ctx, self.e.get("drafts", 0), self.s.facts(), h)+"\n")
        return True

    def session(self, words):
        if self.e.get("arch") != "qwen4exp" or self.e["engine"] == "llama.cpp":
            raise ValueError("saved sessions require Stoker with qwen4exp")
        folder = Path(os.getenv("STOKER_SESSION_DIR") or Path(os.getenv("LOCALAPPDATA") or ".")/"Stoker"/"sessions")
        if words == ["/sessions"]:
            names = sorted(p.stem[5:] for p in folder.glob("chat-*.json") if p.is_file())
            self.put(("\n".join(names) or "no saved sessions")+"\n")
            return
        if len(words) != 2 or words[0] == "/sessions":
            raise ValueError("use /save NAME, /load NAME or /sessions")
        action, name = words[0][1:], words[1]
        if not re.fullmatch(r"[a-zA-Z0-9.-]{1,200}", name) or name in (".", ".."):
            raise ValueError("invalid session name (use ASCII letters, digits, dot and hyphen)")
        path = folder / f"chat-{name.lower()}.json"
        if action == "load":
            data = json.loads(path.read_text(encoding="utf8"))
            if not (isinstance(data, dict) and isinstance(data.get("messages"), list)
                    and isinstance(data.get("system"), (str, type(None)))
                    and isinstance(data.get("used"), int)
                    and all(isinstance(m, dict) and m.get("role") in ("user", "assistant")
                            and isinstance(m.get("content"), str) for m in data["messages"])):
                raise ValueError("invalid saved conversation")
        elif not self.log:
            raise ValueError("no conversation to save")
        c = http.client.HTTPConnection("127.0.0.1", self.s.port, timeout=600)
        try:
            c.request("POST", "/v1/sessions/"+action, json.dumps({"session": name.lower()}),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            result = json.loads(r.read())
            if r.status != 200:
                raise RuntimeError(result["error"]["message"])
        finally:
            c.close()
        if action == "save":
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=folder, delete=False, encoding="utf8") as f:
                json.dump(dict(messages=self.log, system=self.system, used=self.used), f, ensure_ascii=False)
            os.replace(f.name, path)
            self.put(f"saved {name}\n")
        else:
            self.log, self.system, self.used = data["messages"], data["system"], data["used"]
            if result.get("warning"):
                self.put(result["warning"]+"\n")
            self.put(f"loaded {name}\n")

    def command(self, l):
        """A line that starts with a slash. False ends the program."""
        w = l.split(None, 2)
        flags = {"verbose": ("verbose", True), "quiet": ("verbose", False), "think": ("think", True), "nothink": ("think", False), "showthink": ("show", True), "hidethink": ("show", False)}
        if w[0] in ("/bye", "/exit", "/quit"):
            return False
        if w[0] in ("/attach", "/paste"):
            import attachments
            try:
                path = l[len("/attach"):].strip().strip('"')
                part = attachments.clipboard_image() if w[0] == "/paste" else attachments.read_file(path)
                if part["type"] in ("image_url", "video") and not self.e.get("mmproj") and self.vision:
                    attachments.check(self.pending + [part], True)
                    target = self.vision(self.e)
                    if part["type"] == "video" and target["engine"] != "stoker":
                        raise ValueError("video requires a model that reads images inside Stoker")
                    if self.log and self.used + 256 >= target["ctx"]:
                        raise ValueError("history too long for vision. Use /clear or restart with --ctx")
                    previous = self.e
                    if not self.switch(target):
                        return True
                    self.text_entry = previous | dict(vision_projector=target["mmproj"])
                if part["type"] == "video" and self.e.get("engine") != "stoker":
                    raise ValueError("video requires a model that reads images inside Stoker")
                attachments.check(self.pending + [part], self.e.get("mmproj"))
                self.pending.append(part)
                self.put(f"{len(self.pending)} attached for the next question\n")
            except (OSError, ValueError) as x:
                self.put(f"error: {x}\n")
        elif w[0] == "/detach":
            self.pending.clear()
            self.put("pending files cleared\n")
        elif w[0] in ("/save", "/load", "/sessions"):
            try:
                self.session(w)
                if w[0] == "/load": self.pending.clear()
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as x:
                self.put(f"error: {x}\n")
        elif w[0] == "/clear":
            self.pending.clear()
            self.log, self.used = [], 0; self.put("conversation cleared\n")
            if self.text_entry and self.switch(self.text_entry):
                self.text_entry = None
        elif w[0] == "/show":
            self.put(f"{self.e['name']}   {self.e['quant']}   engine {self.e['engine']}   context {self.ctx}   drafts {self.e.get('drafts', 0)}   cache {self.e.get('kv_bits', 16)} bit\n"
                     +"".join(f"{f}\n" for f in self.s.facts())+f"verbose {self.verbose}   think {self.think}   show thoughts {self.show}   temperature {'default' if self.temp is None else self.temp}   longest answer {self.max or 'no limit'}   conversation {self.used} tokens\nsystem: {self.system or '-'}\n")
        elif w[0] == "/set" and len(w) == 2 and w[1] in flags:
            setattr(self, *flags[w[1]]); self.put(f"{w[1]} is on\n")
        elif w[0] == "/set" and len(w) == 3 and w[1] in ("ctx", "context", "num_ctx") or l.startswith("/set parameter num_ctx "):
            self.resize(l.split()[-1])
        elif w[0] == "/set" and len(w) == 3 and w[1] == "system":
            self.pending.clear()
            self.system, self.log = w[2].strip('"'), []; self.put("system text set, new conversation\n")
        elif w[0] == "/set" and len(w) == 3 and w[1] in ("temp", "max"):
            try:
                v = float(w[2].replace(",", ".")) if w[1] == "temp" else int(w[2])
                if not (0 <= v <= 5 if w[1] == "temp" else 1 <= v): raise ValueError
                setattr(self, w[1], v); self.put(f"{w[1]} {v}\n")
            except ValueError:
                self.put("not a sensible number\n")
        else:
            self.put(HELP+"\n")
        return True

    def loop(self, read=input):
        if not self.greeted:
            self.put(banner(self.color)+"\n\n")
        self.put("Ask something, /? for help, /bye to quit\n")
        while True:
            try:
                l = read(">>> ")
                if l.lstrip().startswith('"""'):
                    l = l.lstrip()[3:]
                    while not l.rstrip().endswith('"""'):
                        l += "\n"+read("... ")
                    l = l.rstrip()[:-3].strip("\n")
                elif l.startswith("/"):
                    if not self.command(l): return
                    continue
            except EOFError:
                self.put("\n"); return
            except KeyboardInterrupt:
                self.put("\n(/bye to quit)\n"); continue
            if l.strip():
                self.ask(l); self.put("\n")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
