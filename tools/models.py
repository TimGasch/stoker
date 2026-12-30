"""Adds models to the engine from a Hugging Face link and starts them by name. Standard library only.

  stoker check LINK                 can the engine run it, which file fits (reads only the file headers)
  stoker add LINK [--quant Q4_K_M]  check, ask, download with SHA-256, short test, remember the settings
  stoker list
  stoker add FILE.gguf --name N [--mmproj FILE]   register local weights and optional projector
  stoker run NAME [--verbose]       chat in the terminal; with "question": one answer
  stoker serve NAME [--port 8080]
  stoker run NAME --file PATH "question"     repeat --file for multiple attachments
  stoker run|serve NAME --mmproj FILE|auto   images: in Stoker for Qwen 4 and dense Qwen 3.5, else through llama.cpp
  stoker vision NAME [--mmproj FILE | --source OWNER/REPO]  set up image input
  stoker ctx NAME [64k]             which context lengths fit / remember another one for this model
  stoker ssd NAME | free NAME       copy to the SSD / remove that copy again (the original stays)
  stoker remove NAME                delete a downloaded model (asks first)

Chat:    --verbose (speed, tokens, memory after every answer)  --nothink  --hidethinking  --temp X  --system TEXT  --max N
Options: --name N  --ctx N (also 64k or 1m)  --yes (no questions)  --no-test  --force (although the GPU is booked)
         --best (largest file that fits; without it files above about 5 bits per weight are left out, they are slower and hardly better)
A model family the engine does not know is offered with llama.cpp instead (needs STOKER_LLAMA_SERVER or LM Studio).
What the engine supports is written down in tools/families.json.
"""
import argparse, collections, ctypes, functools, glob, hashlib, json, os, re, shutil, struct, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
import logo

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("STOKER_MODELS") or ROOT/"models")
REG = MODELS/"registry.json"
_c = ROOT/"coord.path"                            # optional: where the shared booking of GPU jobs lives
COORD = Path(_c.read_text(encoding="utf8").strip()) if _c.exists() else ROOT/"coord"
FAM = json.loads((ROOT/"tools"/"families.json").read_text(encoding="utf8"))
SSD, SSD_KEEP = Path(os.environ.get("STOKER_SSD", str(Path.home()/".stoker"/"cache"))), 30e9
DISK_KEEP, BITS, RAM_KEEP = 30e9, 5.3, 3.0
SHARD = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)")
EXTRA = re.compile(r"mmproj|(^|[-_/.])(mtp|dflash|dspark|imatrix|engram|assistant|eagle)([-_/.]|$)", re.I)
QUANT = re.compile(r"((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|MXFP4(?:_[A-Z0-9]+)*))$", re.I)
# type number -> name, weights per block, bytes per block
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
         10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66),
         17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
         23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
         30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
         40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18)}
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Stop(Exception):
    """A message for the user, no traceback."""


# ---------------------------------------------------------------- Hugging Face

def get(url, start=None, end=None):
    q = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"} if start is not None else {})
    for n in range(4):
        try:
            with urllib.request.urlopen(q, timeout=60) as r:
                if start is not None and r.status != 206:
                    raise Stop("the server does not send parts of files")
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise Stop("this repository needs a login or accepted terms; such models are not downloaded by this script")
            if e.code == 404:
                raise Stop("not found on Hugging Face: "+url.split("huggingface.co/")[-1])
            if e.code == 416:
                return b""
            if n == 3:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if n == 3:
                raise Stop("Hugging Face cannot be reached")
        time.sleep(2 << n)


def parse_link(s):
    """(repository, file inside it or None). Accepts links and owner/name."""
    s = s.strip().strip("<>\"'")
    if "://" in s or s.startswith(("huggingface.co/", "hf.co/")):
        u = urllib.parse.urlsplit(s if "://" in s else "https://"+s)
        if u.scheme != "https" or u.hostname not in ("huggingface.co", "www.huggingface.co", "hf.co"):
            raise Stop("only https links to huggingface.co are accepted")
        s = urllib.parse.unquote(u.path).strip("/")
    p = s.split("/")
    if len(p) < 2 or p[0] in ("datasets", "spaces", "collections") or not all(re.fullmatch(r"[\w.\-]+", x) and x.strip(".") for x in p[:2]):
        raise Stop("this is not a model link (expected https://huggingface.co/OWNER/NAME)")
    f = "/".join(p[4:]) if len(p) > 4 and p[2] in ("blob", "resolve") else None
    return "/".join(p[:2]), f


def repo_files(repo):
    i = json.loads(get(f"https://huggingface.co/api/models/{repo}"))
    if i.get("gated"):
        raise Stop("this repository is gated (login and accepted terms); such models are not downloaded by this script")
    t = json.loads(get(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"))
    f = {x["path"]: x for x in t if x["path"].endswith(".gguf") and re.fullmatch(r"[\w.\-/+ ]+", x["path"]) and ".." not in x["path"]}
    return i, f


def variants(files):
    """One entry per complete model file: {stem: [paths in order]}."""
    g = collections.defaultdict(list)
    for p in sorted(files):
        if not EXTRA.search(p):
            g[SHARD.sub("", p)[:-5]].append(p)
    return {k: v for k, v in g.items() if not (m := SHARD.search(v[0])) or int(m[2]) == len(v)}


def quant(stem):
    m = QUANT.search(stem.split("/")[-1])
    return m[1] if m else stem.split("/")[-1]


# ---------------------------------------------------------------- GGUF header

class Remote:
    """Sequential reader over HTTP ranges; long arrays of numbers are skipped without loading them."""
    def __init__(self, repo, path, size):
        self.u, self.size = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(path)}", size
        self.b, self.at, self.pos, self.step = b"", 0, 0, 1 << 19

    def read(self, n):
        if n > 1 << 26 or self.pos+n > self.size:
            raise Stop("damaged or unusual GGUF header")
        o = self.pos-self.at
        if o < 0 or o+n > len(self.b):
            keep = self.b[o:] if 0 <= o <= len(self.b) else b""
            a = self.pos+len(keep)
            self.b = keep+get(self.u, a, min(self.size, a+max(self.step, n-len(keep)))-1)
            self.at, o, self.step = self.pos, 0, min(self.step*2, 1 << 23)
        self.pos += n
        return self.b[o:o+n]

    def skip(self, n):
        self.pos += n


class Local(Remote):
    def __init__(self, path):
        self.f, self.size, self.pos = open(path, "rb"), os.path.getsize(path), 0

    def read(self, n):
        if n > 1 << 26 or self.pos+n > self.size:
            raise Stop("damaged or unusual GGUF header")
        self.f.seek(self.pos); self.pos += n
        return self.f.read(n)


LISTS = {}                                        # (key, entries) -> (first bytes, length): word lists seen in this run


def header(r, reuse=True):
    """(metadata without long lists, [(name, shape, type number)])."""
    start = r.pos
    try:
        return _header(r, reuse)
    except (Stop, UnicodeDecodeError, struct.error):
        if not reuse:
            raise
        r.pos = start
        return _header(r, False)


def _header(r, reuse):
    def num(f):
        return struct.unpack("<"+f, r.read(struct.calcsize("<"+f)))

    def text():
        n, = num("Q")
        return r.read(n).decode("utf8", "replace")

    def words(key, n):
        """Skips a long list of strings; its length is known if another file of this run had the same one."""
        a = r.pos; first = r.read(4096); r.pos = a
        old = LISTS.get((key, n))
        if reuse and old and old[0] == first:
            r.skip(old[1])
        else:
            for _ in range(n):
                l, = num("Q"); r.skip(l) if l < 1 << 16 else r.read(l)
            LISTS[key, n] = first, r.pos-a

    def value(t, depth=0, key=""):
        if t == 8:
            return text()
        if t == 9 and depth < 2:
            e, n = num("IQ")
            if n > 1 << 26:
                raise Stop("damaged or unusual GGUF header")
            if n > 4096 and e in SCALAR:
                r.skip(n*struct.calcsize(SCALAR[e])); return None
            if n > 4096 and e == 8:
                words(key, n); return None
            v = [value(e, depth+1) for _ in range(n)]
            return v if n <= 4096 else None
        if t not in SCALAR:
            raise Stop("damaged or unusual GGUF header")
        return num(SCALAR[t])[0]

    if r.read(4) != b"GGUF":
        raise Stop("this is not a GGUF file")
    _, nt, nk = num("IQQ")
    if nt > 1 << 20 or nk > 1 << 16:
        raise Stop("damaged or unusual GGUF header")
    kv, ts = {}, []
    for _ in range(nk):
        k = text(); t, = num("I")
        if not re.fullmatch(r"[\w.\-]{1,200}", k):
            raise Stop("damaged or unusual GGUF header")
        kv[k] = value(t, key=k)
    for _ in range(nt):
        n = text(); d, = num("I")
        if d > 8:
            raise Stop("damaged or unusual GGUF header")
        shape = num(f"{d}Q"); t, _ = num("IQ"); ts.append((n, shape, t))
    return kv, ts


def headers(sources):
    kv, ts = {}, []
    for s in sources:
        k, t = header(s)
        kv = {**k, **kv}; ts += t
    return kv, ts


# ---------------------------------------------------------------- can the engine run it

def size_of(shape, t):
    n = 1
    for x in shape:
        n *= x
    name, w, b = TYPES.get(t, (f"type {t}", 1, 1))
    return n*b/w


def family(arch, num):
    """The entry of families.json for a model; some families have variants with other dimensions, whose values replace those of the family."""
    fam = FAM["families"].get(arch)
    for v in (fam or {}).get("variants", ()):
        if all(num(k, 0) in allowed for k, allowed in v["rules"].items()):
            return fam | v
    return fam


@functools.lru_cache(maxsize=1)
def gpu_budgets():
    # One Vulkan snapshot per launcher invocation, shared by all quant/context candidates.
    probe = (ROOT / FAM["exe"]).with_name("rxprobe.exe")
    try:
        raw = subprocess.check_output([str(probe), "budget"], stderr=subprocess.DEVNULL, timeout=10)
        values = json.loads(raw)
        keys = ("default", "dense", "qwen4exp", "inkling2_loop")
        if isinstance(values, dict) and all(type(values.get(k)) is int and values[k] >= 0 for k in keys):
            return values
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    print("Vulkan budget unavailable. Using the 16 GiB reference estimate.", file=sys.stderr)
    return {}

def vram_bytes(model):
    budgets = gpu_budgets()
    key = model["arch"] if model["moe"] else "dense"
    return budgets.get(key, budgets.get("default", FAM["machine"]["vram_gb"] * 1e9))

def look(kv, ts, shards, ctx=None):
    """What the engine needs for this file and why it cannot run it (list of reasons, empty if it can)."""
    arch = kv.get("general.architecture", "?")
    why = []
    num = lambda k, d=0: kv.get(f"{arch}.{k}", d)
    fam = family(arch, num)
    part = collections.Counter()
    tied = not any(n == "output.weight" for n, _, _ in ts)
    for n, s, t in ts:
        b = size_of(s, t)
        if "_exps" in n:
            part["experts"] += b
        elif re.search(r"\bple\b|engram|per_layer_token_embd", n) and b > 1e9 or n == "token_embd.weight" and not tied:
            part["lookup"] += b
        else:
            part["fixed"] += b
    r = dict(arch=arch, part=part, moe=part["experts"] > 0, train_ctx=num("context_length"), layers=num("block_count"))
    if not fam:
        return r | dict(ok=False, why=[f"the model family '{arch}' is not built into the engine"], ctx=0, vram=0, ram=0)
    for k, allowed in fam.get("rules", {}).items():
        if num(k, 0) not in allowed:
            why.append(f"{k} is {num(k, 0)}, the engine supports {'/'.join(map(str, allowed))}")
    if shards > fam["shards"]:
        why.append(f"split into {shards} files, the engine reads at most {fam['shards']} for this family")
    name = lambda t: TYPES.get(t, (f"type {t}",))[0]
    # Ops.load widens Q5_0 shared down projections into padded Q8_0 tiles.
    bad = {name(t) for n, _, t in ts
           if not (arch == "qwen4exp" and t == 6 and n.endswith(".ffn_down_shexp.weight"))} - set(FAM["types"])
    ex = {name(t) for n, _, t in ts if "_exps" in n}
    bad |= ex & set(fam.get("not_experts", ())) | (ex-set(fam["only_experts"]) if "only_experts" in fam else set())
    if bad:
        why.append("number formats without support here: "+", ".join(sorted(bad)))
    # memory: attention caches, recurrent states, scratch; experts fill the rest of the VRAM, then pinned RAM
    every, rec, heads = num("full_attention_interval", 1) or 1, num("attention.recurrent_layers", None), num("attention.head_count_kv", 1)
    att = len([x for x in rec if not x]) if isinstance(rec, list) else r["layers"]//every+(every > 1)
    if isinstance(heads, list):
        heads = max(heads)
    vram, pin = vram_bytes(r), FAM["machine"]["pinned_gb"]*1e9
    full = ctx or min(fam["ctx"], r["train_ctx"] or fam["ctx"])
    first = fam.get("kv_bits", 16)
    plans = [(full, first)]+([(full, 4)] if fam.get("kv4") and first == 16 else [])
    if not ctx:
        plans += [(c, 4 if fam.get("kv4") else first) for c in (full//2, full//4) if c >= 8192]
    problem = None
    for c, bits in plans:
        cache = att*heads*num("attention.key_length", 128)*2*c*bits/8*(1.0625 if bits == 4 else 1)
        fixed = part["fixed"]+cache+r["layers"]*num("ssm.time_step_rank", 0)*65536+(1.3e9 if r["moe"] else 0.6e9)
        left = max(0, part["experts"]-max(0, vram-fixed))
        ssd = fam.get("min_ram_gb") and left > 0  # the rest of the experts stays on the SSD: RAM makes it faster, but only this much is a must
        if ssd:
            left = min(left, fam["min_ram_gb"]*1e9)
        if fixed <= vram and left <= pin:
            problem = None; break
        problem = problem or (f"needs {fixed/1e9:.1f} GB of VRAM with {c} tokens of context, {vram/1e9:.1f} GB can be used" if fixed > vram else
                              f"{left/1e9:.1f} GB of experts do not fit into VRAM, {pin/1e9:.1f} GB of RAM can be used for them")
    if problem:
        why.append(problem)
    return r | dict(ok=not why, why=why, ctx=c, vram=min(vram, fixed+part["experts"]), ram=left, kv_bits=bits, status=fam["status"], fam=fam, ssd=bool(ssd))


def choose(repo, files, want=None, path=None, ctx=None, best=False, say=print):
    """Picks the largest file the engine can run. Returns (stem, paths, look result, metadata)."""
    v = variants(files)
    if path:
        v = {k: p for k, p in v.items() if path in p}
    if want:
        full = {k: p for k, p in v.items() if quant(k).upper() == want.upper()}
        v = full or {k: p for k, p in v.items() if want.upper() in k.upper()}
    if not v:
        raise Stop("no matching GGUF model file. "+("Available: "+", ".join(quant(k) for k in variants(files)) if files else "This repository has no GGUF files; look for one with GGUF in its name."))
    size = {k: sum(files[p]["size"] for p in q) for k, q in v.items()}
    order = sorted(v, key=size.get)
    read = lambda k: headers([Remote(repo, p, files[p]["size"]) for p in v[k]])
    kv, ts = read(order[0])
    first = look(kv, ts, len(v[order[0]]), ctx)
    if len(order) == 1 or first["arch"] not in FAM["families"]:
        return order[0], v[order[0]], first, kv, size
    cap = vram_bytes(first)+FAM["machine"]["pinned_gb"]*first["moe"]*1e9+first["part"]["lookup"]*1.3
    last = (order[0], v[order[0]], first, kv, size)
    if not best and not want:
        weights = sum(size_of(x, 24) for n, x, t in ts if not (n == "token_embd.weight" and first["part"]["lookup"] or re.search(r"\bple\b|engram|per_layer_token_embd", n)))
        cap = min(cap, max(BITS*weights/8+first["part"]["lookup"]*1.02, size[order[0]], 1e9))
    tried = 0
    for k in [k for k in reversed(order) if size[k] <= cap and not re.fullmatch(r"(BF|F)16", quant(k), re.I)]:
        if tried == 6:
            break
        tried += 1
        kv, ts = read(k)
        x = look(kv, ts, len(v[k]), ctx)
        say(f"  {quant(k):14} {size[k]/1e9:6.1f} GB  "+("fits" if x["ok"] else "no: "+"; ".join(x["why"])))
        if x["ok"]:
            return k, v[k], x, kv, size
    return last


# ---------------------------------------------------------------- download

def fetch(repo, f, info, out):
    p = out/Path(f).name
    part = p.with_name(p.name+".part")
    size, want = info["size"], (info.get("lfs") or {}).get("oid")
    if p.exists() and p.stat().st_size == size:
        print("already there:", p.name); return p
    if p.exists():
        raise Stop(f"{p} exists with another size; move it away first")
    out.mkdir(parents=True, exist_ok=True)
    url, t0, shown = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(f)}", time.time(), 0
    begin = part.stat().st_size if part.exists() else 0
    fails = 0
    while (have := part.stat().st_size if part.exists() else 0) < size:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={have}-"}), timeout=60) as r, open(part, "ab") as w:
                if r.status != 206:
                    raise Stop("the server does not continue partial files")
                while b := r.read(1 << 20):
                    w.write(b); have += len(b); fails = 0
                    if time.time()-shown > 2:
                        shown = time.time(); speed = (have-begin)/max(1e-9, shown-t0)
                        print(f"\r  {p.name[-50:]}  {have/1e9:.2f} of {size/1e9:.2f} GB  {speed/1e6:.1f} MB/s  {(size-have)/max(speed, 1)/60:.0f} min left   ", end="", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            fails += 1
            if fails > 20:
                raise Stop(f"download keeps failing ({e}); run the same command again later, it continues where it stopped")
            time.sleep(min(60, 3*fails))
    print()
    if part.stat().st_size != size:
        raise Stop(f"{part.name} has the wrong size; delete it and try again")
    if want:
        print("  checking SHA-256 ...", flush=True)
        if sha(part) != want:
            raise Stop(f"{part.name} is damaged (wrong checksum); delete it and try again")
    part.rename(p)
    return p


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as r:
        while b := r.read(1 << 24):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- registry and start

def registry():
    entries = json.loads(REG.read_text(encoding="utf8")) if REG.exists() else {}
    for entry in entries.values():
        if entry.get("engine") == "rdna3":
            entry["engine"] = "stoker"
            if entry.get("exe"):
                entry["exe"] = entry["exe"].replace("rdna3.exe", "stoker.exe")
    return entries


def store(r):
    MODELS.mkdir(exist_ok=True)
    t = REG.with_suffix(".tmp")
    t.write_text(json.dumps(r, indent=1), encoding="utf8"); os.replace(t, REG)


def entry(name):
    r = registry()
    if name not in r:
        raise Stop(f"no model named '{name}'. Known: "+(", ".join(r) or "none yet"))
    return r[name]


def llama_server():
    e = os.environ.get("STOKER_LLAMA_SERVER")
    own = ROOT/"third_party_build/llama-current/bin/llama-server.exe"
    c = [e] if e else [str(own)] if own.exists() else sorted(glob.glob(str(Path.home()/".lmstudio/extensions/backends/llama.cpp-win-x86_64-vulkan*/llama-server.exe")), key=os.path.getmtime)
    return c[-1] if c and Path(c[-1]).exists() else None


def ask(q, a):
    if a.yes:
        return True
    try:
        return input(q+" [y/n] ").strip().lower() in ("y", "yes", "j", "ja")
    except EOFError:
        return False


def booked():
    """Another job of this project that uses the GPU (coord/pc.py), or None."""
    pc = COORD/"pc.py"
    if not pc.exists():
        return None
    if (COORD/"GPU_LOCKED").exists():
        return "locked after a stop for heat or missing sensors"
    sys.path.insert(0, str(pc.parent))
    import pc as P
    return next((f"{x['who']}: {x['what']}" for x in P.claims() if x["active"] and x["gpu"]), None)


def tokens(s):
    """64k -> 65536, 1m -> 1048576, 50000 -> 50000."""
    m = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*([km]?)", str(s).strip().lower())
    n = int(float(m[1].replace(",", "."))*{"": 1, "k": 1024, "m": 1 << 20}[m[2]]) if m else 0
    if n < 512:
        raise argparse.ArgumentTypeError(f"'{s}' is not a sensible context length; write for example 32768, 64k or 1m")
    return n


def fits(e, ctx):
    """The entry with another context length and the cache precision that goes with it; Stop if it does not fit."""
    if e["engine"] != "stoker":
        return e | {"ctx": ctx}
    try:
        kv, ts = headers([Local(f) for f in e["files"]])
    except OSError as x:
        raise Stop(f"the model file cannot be read: {x}")
    x = look(kv, ts, len(e["files"]), ctx)
    if x["train_ctx"] and ctx > x["train_ctx"]:
        raise Stop(f"the model was made for at most {x['train_ctx']} tokens")
    if not x["ok"]:
        raise Stop("; ".join(x["why"]))
    return e | {"ctx": ctx, "kv_bits": x["kv_bits"], "ram_gb": round(x["ram"]/1e9, 1), "vram_gb": round(x["vram"]/1e9, 1)}


def context(a):
    e = entry(a.what)
    want = a.ctx or (tokens(a.prompt[0]) if a.prompt else None)
    if want:
        x = fits(e, want)
        r = registry(); r[a.what] |= {k: x[k] for k in ("ctx", "kv_bits", "ram_gb") if k in x}; store(r)
        print(f"{a.what} now starts with {want} tokens of context"); return
    for n in [1 << i for i in range(13, 21)]+([] if e["ctx"] in [1 << i for i in range(13, 21)] else [e["ctx"]]):
        try:
            x = fits(e, n); t = f"{x['kv_bits']}-bit cache, about {x['vram_gb']} GB VRAM"+(f" and {'at least ' if e.get('ssd_level') else ''}{x['ram_gb']} GB RAM" if x["ram_gb"] else "") if "vram_gb" in x else "decided by llama.cpp at the start"
        except Stop as s:
            t = "no: "+str(s)
        print(f"{n:>9}  {t}{'   <- set' if n == e['ctx'] else ''}")
    print("calculated, not measured. More context leaves less VRAM for the rest of the model and can make it slower.")


def command(e, how, a, prompt=None):
    ctx = a.ctx or e["ctx"]
    src = e.get("ssd") or e["files"]
    if not all(Path(f).exists() for f in src):
        src = e["files"]
    if e["engine"] == "llama.cpp":
        x = llama_server()
        if not x:
            raise Stop("no llama-server found; set STOKER_LLAMA_SERVER to its path")
        cmd = [x, "-m", src[0], "-c", str(ctx), "--host", "127.0.0.1", "--port", str(a.port), "--jinja"]
        if e.get("mmproj"):
            cmd += ["--mmproj", e["mmproj"], "--parallel", "1"]
        if e.get("ple"):
            ple = Path(e["ple"])
            if not ple.is_file():
                raise Stop(f"missing Engram file: {ple}")
            cmd += ["--ple", str(ple), "--load-mode", "mmap", "--lazy-mode", "on",
                    "--no-warmup", "--parallel", "1", "--cpu-moe", "--moe-cache-fit"]
        return cmd
    c = [str(ROOT/(e.get("exe") or FAM["exe"])), how, "-m", src[0], "-c", str(ctx), "--drafts", str(e["drafts"])]
    if getattr(a, "lookup", False):
        c.append("--lookup")
    if e["arch"] == "qwen4exp" and ctx > 1 << 18:  # the larger automatic pass does not fit beside such a cache (E-064)
        c += ["--pass", "512"]
    if e.get("mtp"):
        c += ["--mtp", e["mtp"]]
    if e.get("kv_bits", 16) != 16:
        c += ["--kv-bits", str(e["kv_bits"])]
    if e.get("usage") and (ROOT/e["usage"]).exists():
        c += ["--expert-usage", str(ROOT/e["usage"])]
    if e.get("mmproj"):
        c += ["--mmproj", e["mmproj"]]
    if how == "serve" and getattr(a, "session_vram_mb", 0):
        c += ["--session-vram-mb", str(a.session_vram_mb)]
    return c+(["--port", str(a.port)] if how == "serve" else [prompt])


def test(e, a):
    """A short answer under the overload guard, if this PC has it."""
    a = argparse.Namespace(ctx=min(e["ctx"], 8192), port=a.port)
    c = command(e, "run", a, "What is the capital of France? Answer with one word.")
    c[-1:-1] = ["--no-think", "-n", "32"]
    pc = COORD/"pc.py"
    if pc.exists():
        c = [sys.executable, str(pc), "run", "--who", "models.py", "--what", "short test of "+e["name"], "--cpu", "4", "--ram", str(round(2+e["ram_gb"], 1)), "--gpu", "--minutes", "10", "--wait", "20", "--"]+c
    r = subprocess.run(c, capture_output=True, text=True, encoding="utf8", errors="replace")
    ok = r.returncode == 0 and "paris" in r.stdout.lower()
    print("short test:", "ok" if ok else "FAILED", "|", " ".join(r.stdout.split())[-80:], "|", " ".join((r.stderr.strip().splitlines() or [""])[-1].split())[-160:])
    return ok


# ---------------------------------------------------------------- commands

def check(a, quiet=False):
    repo, path = parse_link(a.what)
    info, files = repo_files(repo)
    lic = next((t[8:] for t in info.get("tags", []) if t.startswith("license:")), "not stated")
    print(f"{repo}   licence: {lic}")
    stem, paths, x, kv, size = choose(repo, files, a.quant, path, a.ctx, a.best)
    print(f"family: {x['arch']}   {kv.get('general.name') or ''}   {'mixture of experts' if x['moe'] else 'dense'}")
    if x["ok"]:
        print(f"-> {quant(stem)}, {size[stem]/1e9:.1f} GB on disk, about {x['vram']/1e9:.1f} GB VRAM"+(f" and {'at least ' if x.get('ssd') else ''}{x['ram']/1e9:.1f} GB RAM" if x["ram"] else "")+(", the rest is read from the SSD while it runs" if x.get("ssd") else "")+f" with {x['ctx']} tokens of context"+(" (4-bit cache)" if x["kv_bits"] == 4 else ""))
        if x["status"] != "ready":
            print("   note: support for this family is "+("still being tested" if x["status"] == "testing" else x["status"]))
        if FAM["families"][x["arch"]].get("sidecar") and not kv.get(f"{x['arch']}.nextn_predict_layers") and not sidecar(repo, files, x["arch"], kv):
            twin = re.sub(r"-GGUF$", "-MTP-GGUF", repo, flags=re.I)
            try:
                if twin != repo and variants(repo_files(twin)[1]):
                    print(f"   hint: https://huggingface.co/{twin} has the same model with a draft block (MTP), which writes much faster here")
            except Stop:
                pass
    else:
        print("-> this engine cannot run it:"); [print("   -", w) for w in x["why"]]
    return repo, files, stem, paths, x, kv, size


def sidecar(repo, files, arch, kv):
    """A separate draft block for faster writing, if the family can use one and the model file has none."""
    if not FAM["families"][arch].get("sidecar") or kv.get(f"{arch}.nextn_predict_layers"):
        return None
    c = [p for p in files if re.search(r"(^|[-_/])mtp[-_]", p, re.I) and not SHARD.search(p) and re.search(r"Q4_K|Q8_0", p)]
    return min(c, key=lambda p: files[p]["size"]) if c else None


def add_file(a):
    """A model file that is already on this PC: only remembered, never moved or deleted."""
    f = Path(a.what).resolve()
    m = SHARD.search(f.name)
    paths = [f.with_name(SHARD.sub(f"-{i:05}-of-{m[2]}", f.name)) for i in range(1, int(m[2])+1)] if m else [f]
    if gone := [p.name for p in paths if not p.exists()]:
        raise Stop("missing: "+", ".join(gone))
    kv, ts = headers([Local(p) for p in paths])
    x = look(kv, ts, len(paths), a.ctx)
    if not x["ok"]:
        print("this engine cannot run it: "+"; ".join(x["why"]))
        if not llama_server():
            raise Stop("no llama-server found as a replacement (set STOKER_LLAMA_SERVER)")
    stem = SHARD.sub("", f.name).removesuffix(".gguf")
    remember(a, stem, "local", x, kv, [str(p) for p in paths], None, "stoker" if x["ok"] else "llama.cpp")


def new_name(a, stem):
    name = a.name or re.sub(r"[^a-z0-9.]+", "-", stem.lower()).strip("-")
    if not re.fullmatch(r"[\w.\-]+", name):
        raise Stop("the name may only contain letters, digits, dot and dash")
    if name in registry():
        raise Stop(f"'{name}' exists already; choose another one with --name")
    return name


def remember(a, stem, repo, x, kv, files, mtp, engine):
    name, fam = new_name(a, stem), x.get("fam") or {}
    e = dict(name=name, repo=repo, quant=quant(stem), arch=x["arch"], engine=engine, files=files, mtp=mtp,
             ctx=x["ctx"] if engine == "stoker" else a.ctx or 8192, drafts=fam.get("drafts", 0) if mtp or kv.get(f"{x['arch']}.nextn_predict_layers") else 0,
             kv_bits=x.get("kv_bits", 16), usage=fam.get("usage"), ram_gb=round(x["ram"]/1e9, 1), added=time.strftime("%Y-%m-%d"), tested=False)
    if fam.get("exe"):
        e["exe"] = fam["exe"]                      # this variant needs another build than the rest
    e["embedding_length"] = kv.get(f"{x['arch']}.embedding_length")
    if getattr(a, "mmproj", None):
        e["vision_projector"] = str(projector_path(e, a.mmproj))
    if x.get("ssd"):
        e["ssd_level"] = True                     # reads experts from the SSD while it runs
    if engine == "stoker" and not a.no_test:
        e["tested"] = test(e, a)
    r = registry(); r[name] = e; store(r)
    print(f"added as '{name}'. Start it with:  stoker run {name}   or   stoker serve {name}")


def add(a):
    if a.what.lower().endswith(".gguf") and Path(a.what).exists():
        return add_file(a)
    repo, files, stem, paths, x, kv, size = check(a)
    engine, mtp = "stoker", None
    if not x["ok"]:
        if not llama_server():
            raise Stop("no llama-server found as a replacement (set STOKER_LLAMA_SERVER)")
        cap = vram_bytes(x)+FAM["machine"]["pinned_gb"]*x["moe"]*1e9
        if not a.quant and len(size) > 1:
            fit = [k for k in size if size[k] <= cap-1.5e9]
            if not fit:
                raise Stop(f"even the smallest file ({min(size.values())/1e9:.0f} GB) is too large for this PC")
            stem = max(fit, key=size.get); paths = variants(files)[stem]
        elif size[stem] > cap:
            raise Stop(f"{size[stem]/1e9:.0f} GB is too large for this PC")
        print(f"It can run with llama.cpp instead: {quant(stem)}, {size[stem]/1e9:.1f} GB (without the speed of this engine).")
        engine = "llama.cpp"
    else:
        mtp = sidecar(repo, files, x["arch"], kv)
    a.name = new_name(a, stem.split("/")[-1])
    todo = paths+([mtp] if mtp else [])
    if getattr(a, "mmproj", None) == "auto":
        from vision import choose_projector
        proj = choose_projector(files, paths[0])
        if not proj:
            raise Stop("no unambiguous projector in this repository. Supply --mmproj FILE")
        todo.append(proj)
    out = MODELS/repo.split("/")[1]
    need = sum(files[p]["size"] for p in todo if not (out/Path(p).name).exists())
    if shutil.disk_usage(ROOT).free-need < DISK_KEEP:
        raise Stop(f"not enough space for {need/1e9:.0f} GB on this drive")
    if need and not ask(f"Download {need/1e9:.1f} GB from {repo} to {out}?", a):
        raise Stop("nothing downloaded")
    got = [str(fetch(repo, p, files[p], out)) for p in todo]
    if getattr(a, "mmproj", None) == "auto":
        a.mmproj = got[-1]
    remember(a, stem, repo, x, kv, got[:len(paths)], got[len(paths)] if mtp else None, engine)


def show(a):
    r = registry()
    if not r:
        print("no models yet; add one with: stoker add LINK")
    for n, e in r.items():
        size = sum(Path(f).stat().st_size for f in e["files"] if Path(f).exists())/1e9
        vision = "images " if e.get("vision_projector") and Path(e["vision_projector"]).is_file() else ""
        print(f"{n:42} {e['quant']:12} {size:6.1f} GB  {e['engine']:9} ctx {e['ctx']:<7} {vision}{'on SSD ' if e.get('ssd') else ''}{'' if e['tested'] or e['engine'] != 'stoker' else 'not tested'}")


class ProjectorMissing(Stop):
    pass


def projector_path(e, projector):
    from vision import choose_projector, validate_projector
    if projector == "auto" and e.get("vision_projector"):
        projector = e["vision_projector"]
    if projector == "auto":
        folder = Path(e["files"][0]).parent
        selected = choose_projector([p.name for p in folder.glob("*.gguf")], e["files"][0])
        if not selected:
            raise ProjectorMissing(f"missing or ambiguous projector. Use stoker vision {e.get('name', 'NAME')} --mmproj FILE or --source OWNER/REPO")
        path = folder / selected
    else:
        path = Path(projector).expanduser()
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise Stop(f"missing GGUF projector: {path}")
    try:
        reader = Local(path)
        try:
            meta, _ = header(reader)
        finally:
            reader.f.close()
        validate_projector(meta, e.get("embedding_length"))
    except (ValueError, OSError) as exc:
        raise Stop(str(exc)) from exc
    return path.resolve()


def configure_vision(a):
    from vision import choose_projector, projector_source
    e = entry(a.what)
    source = a.source
    if not source and not a.mmproj:
        try:
            projector_path(e, "auto")
        except ProjectorMissing:
            source = projector_source(e)
    if source:
        repo, exact = parse_link(source)
        _, files = repo_files(repo)
        name = exact or choose_projector(files, e["files"][0])
        if name not in files or "mmproj" not in Path(name).name.lower():
            raise Stop("no unique projector. Supply a direct Hugging Face mmproj link or --mmproj FILE")
        out = MODELS / "projectors" / repo
        out.mkdir(parents=True, exist_ok=True)
        size = files[name]["size"]
        if not (out / Path(name).name).exists():
            if shutil.disk_usage(out).free < size + DISK_KEEP:
                raise Stop("insufficient free disk space for projector")
            if not ask(f"Download {repo}/{name} ({size/1e6:.1f} MB)?", a):
                raise Stop("nothing downloaded")
        projector = str(fetch(repo, name, files[name], out))
    else:
        projector = a.mmproj or "auto"
    path = projector_path(e, projector)
    entries = registry()
    if entries.get(a.what) != e:
        raise Stop("model entry changed during setup. Run again")
    entries[a.what]["vision_projector"] = str(path)
    store(entries)
    print(f"{a.what} vision projector: {path}")
    return path


def native_vision(e, projector):
    """Stoker reads images itself with Qwen 4 (35B and Flash Next) and the dense Qwen 3.5 family (not Qwen 3.5 MoE),
    given a qwen3vl_merger projector without deepstack whose output is as wide as the model."""
    if e.get("engine") != "stoker" or e.get("arch") not in ("qwen4exp", "qwen35"):
        return False
    width = (e.get("embedding_length") or 2048) if e["arch"] == "qwen4exp" else e.get("embedding_length")
    reader = Local(projector)
    try:
        meta, _ = header(reader)
    finally:
        reader.f.close()
    return (bool(width) and meta.get("clip.projector_type") == "qwen3vl_merger" and meta.get("clip.vision.projection_dim") == width
            and not any(meta.get("clip.vision.is_deepstack_layers") or ()))


def vision_entry(e, projector, args=None):
    try:
        path = projector_path(e, projector)
    except ProjectorMissing:
        from vision import projector_source
        if not args or not projector_source(e) or not (args.yes or sys.stdin.isatty()):
            raise
        path = configure_vision(argparse.Namespace(what=e["name"], source=projector_source(e),
                                                  mmproj=None, yes=args.yes))
    if native_vision(e, path):
        return e | dict(mmproj=str(path))
    if not llama_server():
        raise Stop("vision for this model requires STOKER_LLAMA_SERVER or LM Studio")
    return e | dict(engine="llama.cpp", mmproj=str(path), drafts=0,
                    ctx=min(4096, e["ctx"]), kv_bits=16)


def start(a):
    e = entry(a.what)
    if a.file and not a.mmproj:
        import attachments
        if any(Path(f).suffix.lower() in (attachments.IMAGES.keys() | attachments.VIDEOS) for f in a.file):
            a.mmproj = "auto"
    if a.mmproj:
        e = vision_entry(e, a.mmproj, a)
        print(f"Vision {'in Stoker' if e['engine'] == 'stoker' else 'via llama.cpp'}: {e['mmproj']}", file=sys.stderr)
    if getattr(a, "session_vram_mb", 0) and (e["engine"] != "stoker" or e["arch"] != "qwen4exp"):
        raise Stop("GPU sessions require native qwen4exp")
    if (b := booked()) and not a.force:
        raise Stop(f"the GPU is in use ({b}). Wait, or add --force")
    if a.ctx:
        e = fits(e, a.ctx)
    if a.do == "run":
        return talk(e, a)
    c = command(e, "serve", a)
    print(f"Stoker {logo.VERSION}: {e['name']} on http://127.0.0.1:{a.port}   (stop with Ctrl+C)", flush=True)
    try:
        sys.exit(subprocess.run(c).returncode)
    except KeyboardInterrupt:
        pass


def heat():
    """Temperatures of the card, if the guard of this PC is there."""
    sys.path.insert(0, str(COORD))
    try:
        import pc
        s = pc.Sensors()
        return s.read
    except (Exception, SystemExit):
        return None


def free_ram():
    m = (ctypes.c_uint64*8)(); m[0] = 64          # MEMORYSTATUSEX: length and load share the first 8 bytes
    return m[2]/1e9 if os.name == "nt" and ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else 1e3


def talk(e, a):
    import chat
    import attachments
    pending = []
    try:
        for path in a.file:
            pending.append(attachments.read_file(path))
            if pending[-1]["type"] == "video" and e["engine"] != "stoker":
                raise ValueError("video requires native Qwen4 vision in Stoker")
            attachments.check(pending, e.get("mmproj"))
    except (ValueError, OSError) as exc:
        raise Stop(str(exc)) from exc
    text = " ".join(a.prompt)
    if not sys.stdin.isatty():                    # type FILE | stoker run NAME "summarise this"
        sys.stdin.reconfigure(encoding="utf8", errors="replace"); text = (text+"\n\n"+sys.stdin.read()).strip()
        if not text:
            raise Stop("a question is missing")
    tty = sys.stdout.isatty()
    if tty:
        os.system("")                             # switches the colour codes of the console on

    splash = None                                  # the start screen with the logo, for an interactive chat on a wide enough terminal
    if not text and tty and chat.supports_color(sys.stdout):
        if logo.fits():
            splash = logo.Splash(sys.stdout, e["name"], e.get("quant", ""), e["ctx"])

    def launch(e, quiet=False):
        if (left := free_ram()-e.get("ram_gb", 0)) < RAM_KEEP and not a.force:
            raise RuntimeError(f"needs {'at least' if e.get('ssd_level') else 'about'} {e['ram_gb']} GB of RAM, only {free_ram():.1f} GB are free and {RAM_KEEP} GB should stay free. Close other programs or take less context")
        if tty and not quiet:
            print(f"loading {e['name']} with {e['ctx']} tokens of context ...", end="", flush=True)
        try:
            port = chat.free_port()
            s = chat.Server(command(e, "serve", argparse.Namespace(ctx=None, port=port, lookup=getattr(a, "lookup", False))), port)
        finally:
            if tty and not quiet:
                print("\r\x1b[K", end="", flush=True)
        if (COORD/"pc.py").exists():              # tells the measurements of this project that the GPU is in use
            subprocess.run([sys.executable, str(COORD/"pc.py"), "hold", "--who", "chat", "--what", e["name"], "--gpu", "--pid", str(s.p.pid)], capture_output=True)
        return s

    def resize(e, ctx):
        try:
            return fits(e, tokens(ctx))
        except (Stop, argparse.ArgumentTypeError) as x:
            raise ValueError(str(x))

    def vision(current):
        try:
            target = vision_entry(current, "auto", a)
            if a.ctx:
                target["ctx"] = current["ctx"]
            return target
        except Stop as exc:
            raise ValueError(str(exc)) from exc

    if splash:
        splash.start()
        try:
            server = launch(e, quiet=True)
        except BaseException:
            splash.fail()
            raise
        splash.done(server.facts(), images=bool(e.get("mmproj")), engine=e["engine"])
    else:
        server = launch(e)
    c = chat.Chat(server, e, a, heat() if a.verbose or not text else None, launch=launch, resize=resize, vision=vision)
    c.pending, c.greeted = pending, bool(splash)
    try:
        if text:
            ok = c.ask(text)
        else:
            ok = True; c.loop()
        if c.log and not e["tested"] and not c.e.get("mmproj"):
            r = registry(); r[e["name"]]["tested"] = True; store(r)
    except RuntimeError as x:
        raise Stop(str(x))
    finally:
        c.s.stop()
    if not ok:
        sys.exit(1)


def ssd(a):
    e = entry(a.what)
    if e.get("ssd"):
        raise Stop("is already on the SSD")
    size = sum(Path(f).stat().st_size for f in e["files"])
    if Path(e["files"][0]).drive.lower() == SSD.drive.lower():
        raise Stop("is on that drive already, a copy would not be faster")
    SSD.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(SSD).free-size < SSD_KEEP:
        raise Stop(f"{size/1e9:.0f} GB do not fit on the SSD with {SSD_KEEP/1e9:.0f} GB to spare. Free other copies first: "+(", ".join(n for n, x in registry().items() if x.get("ssd")) or "none made by this script"))
    out = []
    for f in e["files"]:
        t = SSD/Path(f).name
        if t.exists():
            raise Stop(f"{t} exists already and was not made by this script")
        print("copying", t.name, f"{Path(f).stat().st_size/1e9:.1f} GB ...", flush=True)
        p = t.with_name(t.name+".part"); shutil.copyfile(f, p); p.rename(t); out.append(str(t))
    r = registry(); r[a.what]["ssd"] = out; store(r)
    print("done; the original stays where it is")


def free(a):
    e = entry(a.what)
    for f in e.get("ssd") or []:
        p, o = Path(f), Path(e["files"][e["ssd"].index(f)])
        if p.parent != SSD or not o.exists() or p.exists() and o.stat().st_size != p.stat().st_size:
            raise Stop(f"the original of {p.name} is missing or different; nothing deleted")
        p.unlink(missing_ok=True)
    r = registry(); r[a.what].pop("ssd", None); store(r)
    print("SSD copy removed, the original stays")


def remove(a):
    e = entry(a.what)
    if e.get("ssd"):
        free(a)
    if e["repo"] == "local":                      # not downloaded by this script: only the entry goes
        r = registry(); del r[a.what]; store(r)
        print("entry removed; the file stays: "+e["files"][0]); return
    others = {f for n, x in registry().items() if n != a.what for f in x["files"]+[x.get("mtp")]}
    mine = [Path(f) for f in e["files"]+([e["mtp"]] if e.get("mtp") else []) if f not in others and Path(f).exists()]
    print("\n".join(f"  {p}  {p.stat().st_size/1e9:.1f} GB" for p in mine))
    if any(MODELS.resolve() not in p.resolve().parents for p in mine):
        raise Stop("a file lies outside the models folder; nothing deleted")
    if not ask("Delete these files for good?", a):
        raise Stop("nothing deleted")
    for p in mine:
        p.unlink()
    r = registry(); del r[a.what]; store(r)
    print("removed")


def main():
    p = argparse.ArgumentParser(prog="stoker", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("check", "add", "list", "run", "serve", "ctx", "ssd", "free", "remove", "vision"))
    p.add_argument("what", nargs="?"); p.add_argument("prompt", nargs="*")
    p.add_argument("--quant"); p.add_argument("--name"); p.add_argument("--ctx", type=tokens); p.add_argument("--port", type=int, default=8080)
    p.add_argument("--temp", type=float); p.add_argument("--max", type=int); p.add_argument("--system")
    p.add_argument("--file", action="append", default=[])
    p.add_argument("--lookup", action="store_true", help="verify draft text from matching token sequences (greedy dense Qwen3.5 or Flash Next without MTP, or Qwen4)")
    p.add_argument("--mmproj")
    p.add_argument("--session-vram-mb", type=int, default=0, help="Qwen4 server: total MiB for GPU session checkpoints")
    p.add_argument("--source")
    for x in ("--yes", "--no-test", "--force", "--best", "--verbose", "--nothink", "--hidethinking"):
        p.add_argument(x, action="store_true")
    p.add_argument("-v", "--v", "--version", action="version", version=f"stoker {logo.VERSION}")
    if sys.argv[1:] == ["version"]:
        print(f"stoker {logo.VERSION}")
        return
    a = p.parse_intermixed_args()                 # run NAME --verbose "question" works in any order
    if a.session_vram_mb and (a.do != "serve" or not 0 <= a.session_vram_mb <= 1536 or a.session_vram_mb % 2):
        p.error("--session-vram-mb requires serve and an even size from 0 to 1536 MiB")
    if a.file and a.do != "run":
        p.error("--file requires run")
    if a.mmproj and a.do not in ("add", "run", "serve", "vision"):
        p.error("--mmproj requires add, run, serve or vision")
    if a.source and (a.do != "vision" or a.mmproj):
        p.error("--source requires vision without --mmproj")
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf8", errors="replace")
    if a.do != "list" and not a.what:
        p.error("a link or a name is missing")
    try:
        dict(check=check, add=add, list=show, run=start, serve=start, ctx=context, ssd=ssd, free=free, remove=remove, vision=configure_vision)[a.do](a)
    except Stop as e:
        print("stopped:", e); sys.exit(1)
    except (RuntimeError, argparse.ArgumentTypeError) as e:
        print("stopped:", e); sys.exit(1)
    except KeyboardInterrupt:
        print("\nstopped by the user; an unfinished download continues with the same command"); sys.exit(1)


if __name__ == "__main__":
    main()
