"""Download approved model files from Hugging Face with resume and SHA-256 check. fetch_models.py REPO FILE [FILE ...]
Standard library plus curl. Only .gguf/.gguf_file/.safetensors/.json/.txt/.jinja/.md. Target: RX_MODELS_DIR or models\\<repo name>"""
import hashlib, json, subprocess, sys, time, urllib.request
from pathlib import Path
repo, files = sys.argv[1], sys.argv[2:]
import os
out = Path(os.environ["RX_MODELS_DIR"]) if os.environ.get("RX_MODELS_DIR") else (Path(__file__).resolve().parents[1]/"models")/repo.split("/")[1]
out.mkdir(parents=True, exist_ok=True)
tree = {x["path"]: x for x in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true", timeout=30))}
bad = 0
for f in files:
    assert f.endswith((".gguf", ".gguf_file", ".safetensors", ".json", ".txt", ".jinja", ".md")), f
    size, want, p, t = tree[f]["size"], (tree[f].get("lfs") or {}).get("oid"), out/Path(f).name, time.time()
    part = p.with_name(p.name+".part")
    if not (p.exists() and p.stat().st_size == size):
        for _ in range(20):
            if part.exists() and part.stat().st_size >= size:
                break
            subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "-C", "-", "-o", str(part), f"https://huggingface.co/{repo}/resolve/main/{f}"])
            time.sleep(3)
        if not part.exists() or part.stat().st_size != size:
            print("INCOMPLETE", f, flush=True); bad += 1; continue
        if want:
            h = hashlib.sha256()
            with open(part, "rb") as r:
                while b := r.read(1 << 24):
                    h.update(b)
            if h.hexdigest() != want:
                print("WRONG HASH", f, h.hexdigest(), flush=True); bad += 1; continue
        part.rename(p)
    print(time.strftime("%H:%M"), "ok", repo, p.name, f"{size/1e9:.2f} GB", f"{time.time()-t:.0f} s", "sha256 checked" if want else "size checked", flush=True)
sys.exit(bad)
