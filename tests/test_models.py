"""Offline tests of tools/models.py: links, damaged headers, memory rules, SSD copies, deleting."""
import argparse, json, os, struct, sys, tempfile
from pathlib import Path
T = Path(tempfile.mkdtemp()); os.environ["STOKER_MODELS"] = str(T/"models"); os.environ["STOKER_SSD"] = str(T/"ssd")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"tools"))
import models as M

n = bad = 0
def ok(name, x):
    global n, bad
    n += 1; bad += not x; print("ok  " if x else "FAIL", name)
def stops(f, *a, **k):
    try: f(*a, **k); return False
    except M.Stop: return True

def M_bad(x):
    try: M.tokens(x); return False
    except argparse.ArgumentTypeError: return True

s = lambda x: struct.pack("<Q", len(x))+x.encode()
def gguf(kv, ts, words=0, tail=b"\0"*64):
    b = b"GGUF"+struct.pack("<IQQ", 3, len(ts), len(kv)+(words > 0))
    if words: b += s("tokenizer.ggml.tokens")+struct.pack("<IIQ", 9, 8, words)+b"".join(s(f"w{i}") for i in range(words))
    for k, v in kv.items():
        b += s(k)+(struct.pack("<I", 8)+s(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    for name, shape, t in ts: b += s(name)+struct.pack("<I", len(shape))+struct.pack(f"<{len(shape)}Q", *shape)+struct.pack("<IQ", t, 0)
    return b+tail
def put(name, b): p = T/name; p.write_bytes(b); return p

for a, w in (("https://huggingface.co/unsloth/A-GGUF", ("unsloth/A-GGUF", None)), ("hf.co/a/b", ("a/b", None)), ("a/b", ("a/b", None)), ("https://huggingface.co/a/b/tree/main", ("a/b", None)),
             ("https://huggingface.co/a/b/blob/main/x/y.gguf?download=true", ("a/b", "x/y.gguf"))): ok("link "+a, M.parse_link(a) == w)
for a in ("http://huggingface.co/a/b", "https://evil.com/a/b", "https://huggingface.co.evil.com/a/b", "https://huggingface.co@evil.com/a/b", "https://huggingface.co/datasets/a/b", "file:///C:/x/y", "../..", "a", "a/b c", "https://huggingface.co/../.."):
    ok("refused "+a, stops(M.parse_link, a))

Q = {"general.architecture": "qwen35", "qwen35.block_count": 32, "qwen35.attention.key_length": 256, "qwen35.ssm.state_size": 128, "qwen35.ssm.conv_kernel": 4, "qwen35.attention.head_count_kv": 4, "qwen35.ssm.time_step_rank": 32, "qwen35.full_attention_interval": 4, "qwen35.context_length": 262144}
W = [("token_embd.weight", (4096, 250000), 12), ("output.weight", (4096, 250000), 12), ("blk.0.x.weight", (4096, 1900000), 12)]
kv, ts = M.header(M.Local(put("a.gguf", gguf(Q, W, 6000))))
ok("header", kv["general.architecture"] == "qwen35" and ts == [(a, b, c) for a, b, c in W])
M.LISTS.clear(); M.header(M.Local(put("a.gguf", gguf(Q, W, 6000)))); ok("same word list skipped", M.header(M.Local(put("b.gguf", gguf(Q | {"qwen35.block_count": 33}, W, 6000))))[0]["qwen35.block_count"] == 33)
b = bytearray(gguf(Q, W, 6000)); i = b.index(s("w5000")); b[i:i+13] = s("a longer word 5000"); ok("other word list with the same start", M.header(M.Local(put("c.gguf", bytes(b))))[1] == ts)
for name, x in (("not GGUF", b"PK\3\4"+b"\0"*99), ("cut off", gguf(Q, W, 6000)[:3000]), ("huge string", b"GGUF"+struct.pack("<IQQQ", 3, 1, 1, 1 << 60)), ("huge count", b"GGUF"+struct.pack("<IQQ", 3, 1 << 50, 1)), ("empty", b"")):
    ok("damaged file: "+name, stops(M.header, M.Local(put("d.gguf", x))))
M.gpu_budgets = lambda: {"dense": 3e9, "default": 4e9, "qwen4exp": 5.8e9}
ok("small GPU rejects 9B", not M.look(kv, ts, 1)["ok"])
ok("Qwen4 uses Vulkan budget", M.vram_bytes(dict(arch="qwen4exp", moe=True)) == 5.8e9)
ok("other MoE uses default", M.vram_bytes(dict(arch="nemochonk", moe=True)) == 4e9)
M.gpu_budgets = lambda: {"dense": 0}
ok("exhausted GPU stays at zero", M.vram_bytes(dict(arch="qwen35", moe=False)) == 0)
M.gpu_budgets = lambda: {}
x = M.look(kv, ts, 1); ok("9B fits with 16 bit", x["ok"] and x["ctx"] == 32768 and x["kv_bits"] == 16)
big = M.look(kv, W[:2]+[("blk.0.x.weight", (4096, 4500000), 12)], 1); ok("larger model: 4-bit cache or less context", big["ok"] and big["kv_bits"] == 4)
ok("too large", not M.look(kv, W+[("blk.1.x.weight", (4096, 9000000), 12)], 1)["ok"])
ok("fixed context is not reduced", M.look(kv, W, 1, 4096)["ctx"] == 4096)
ok("unknown family", "not built" in M.look({"general.architecture": "xyz"}, W, 1)["why"][0])
ok("unknown format", not M.look(kv, W+[("y", (256, 1), 77)], 1)["ok"]); ok("too many parts", not M.look(kv, W, 3)["ok"])
v = M.variants(["a-Q4_K_M.gguf", "mmproj-F16.gguf", "MTP/mtp-a-Q8_0.gguf", "b-00001-of-00002.gguf", "b-00002-of-00002.gguf", "c-00001-of-00003.gguf"]); ok("complete files only", set(v) == {"a-Q4_K_M", "b"})

# registry, SSD copy, deleting
d = T/"models"/"r"; d.mkdir(parents=True); f = d/"m.gguf"; f.write_bytes(b"x"*1000); out = T/"private.txt"; out.write_text("keep")
e = dict(name="m", repo="a/r", quant="Q4", arch="qwen35", engine="stoker", files=[str(f)], mtp=None, ctx=4096, drafts=0, kv_bits=4, usage=None, ram_gb=0, tested=True)
M.store({"m": e, "bad": e | {"name": "bad", "files": [str(out)]}}); A = lambda what, **k: argparse.Namespace(**(dict(what=what, yes=True, ctx=None, port=8080) | k))
c = M.command(M.entry("m"), "serve", A("m")); ok("command", Path(c[0]).name == "stoker.exe" and c[1] == "serve" and c[c.index("--kv-bits")+1] == "4" and c[-1] == "8080")
ok("same drive: no copy", stops(M.ssd, A("m"))); ok("unknown name", stops(M.entry, "zzz"))
ok("nothing outside the models folder is deleted", stops(M.remove, A("bad")) and out.exists())
M.remove(A("m")); ok("remove", not f.exists() and "m" not in M.registry())

# a file that is already on this PC, in two parts
Q4 = put("own-Q4_K_M-00001-of-00002.gguf", gguf(Q, W[:2])); B = lambda **k: A(str(Q4), **(dict(name="own", no_test=True, quant=None, best=False) | k))
ok("a missing part is noticed", stops(M.add, B()))
second = put("own-Q4_K_M-00002-of-00002.gguf", gguf({}, W[2:])); M.FAM["families"]["qwen35"]["shards"] = 2; M.add(B()); e = M.entry("own")
ok("own file added", e["engine"] == "stoker" and e["quant"] == "Q4_K_M" and e["files"] == [str(Q4.resolve()), str(second.resolve())]); ok("name used twice", stops(M.add, B()))
ok("lengths", [M.tokens(x) for x in ("64k", "1M", "50000", "1,5k")] == [65536, 1048576, 50000, 1536]); ok("nonsense lengths", all(M_bad(x) for x in ("", "k", "-5", "12", "abc", "64kb")))
x = M.fits(e, 65536); ok("another context", x["ctx"] == 65536 and x["kv_bits"] in (4, 16) and e["ctx"] != 65536); ok("too long for memory or model", stops(M.fits, e, 1 << 20))
ok("free RAM is read", 0.1 < M.free_ram() < 2000); M.context(A("own", prompt=["16k"])); ok("context remembered", M.entry("own")["ctx"] == 16384); M.context(A("own", prompt=[]))
M.remove(A("own")); ok("own file is only forgotten", Q4.exists() and second.exists() and "own" not in M.registry())
print(n-bad, "of", n, "passed"); sys.exit(bad > 0)
