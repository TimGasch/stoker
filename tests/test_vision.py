"""The GPU vision encoder against a numpy reference computed from the same mmproj GGUF.

  python tests/test_vision.py MMPROJ.gguf [--exe build/test_vision.exe] [--picture FILE]

Needs numpy and Pillow. The reference follows llama.cpp's qwen3vl graph in float32; the preprocessing is Pillow's bicubic filter.
Without --picture a test picture is drawn. Exit code 0 = passed.
"""
import argparse, math, struct, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def read_gguf(path):
    f = open(path, "rb")
    u32 = lambda: struct.unpack("<I", f.read(4))[0]
    u64 = lambda: struct.unpack("<Q", f.read(8))[0]
    string = lambda: f.read(u64()).decode()
    fixed = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            of, n = u32(), u64()
            return [value(of) for _ in range(n)]
        return struct.unpack("<" + fixed[t], f.read(struct.calcsize(fixed[t])))[0]

    assert f.read(4) == b"GGUF"
    u32()
    count, pairs = u64(), u64()
    kv = {}
    for _ in range(pairs):
        key = string()
        kv[key] = value(u32())
    infos = []
    for _ in range(count):
        name = string()
        shape = [u64() for _ in range(u32())][::-1]
        infos.append((name, shape, u32(), u64()))
    align = kv.get("general.alignment", 32)
    base = (f.tell() + align - 1) // align * align
    data = np.memmap(path, np.uint8, "r")
    dtype = {0: np.float32, 1: np.float16, 30: np.uint16}
    tensors = {}
    for name, shape, kind, offset in infos:
        n = math.prod(shape)
        a = np.frombuffer(data, dtype[kind], n, base + offset)
        if kind == 30:                                            # BF16
            a = (a.astype(np.uint32) << 16).view(np.float32)
        tensors[name] = a.astype(np.float32).reshape(shape)
    return kv, tensors


def smart_size(w, h, factor, lo, hi):
    wb, hb = np.rint(w / factor) * factor, np.rint(h / factor) * factor
    if wb * hb > hi:
        b = math.sqrt(w * h / hi)
        wb, hb = math.floor(w / b / factor) * factor, math.floor(h / b / factor) * factor
    elif wb * hb < lo:
        b = math.sqrt(lo / (w * h))
        wb, hb = math.ceil(w * b / factor) * factor, math.ceil(h * b / factor) * factor
    return int(max(factor, wb)), int(max(factor, hb))


def layer_norm(x, t, name, eps):
    y = x - x.mean(-1, keepdims=True)
    y /= np.sqrt((y * y).mean(-1, keepdims=True) + eps)
    return y * t[name + ".weight"] + t[name + ".bias"]


def linear(x, t, name):
    return x @ t[name + ".weight"].T + t[name + ".bias"]


def gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * x * (1 + 0.044715 * x * x)))


def reference(mmproj, picture, max_tokens, next_frame=None):
    kv, t = read_gguf(mmproj)
    key = lambda k: kv["clip." + k]
    E, H = key("vision.embedding_length"), key("vision.attention.head_count")
    patch, layers = key("vision.patch_size"), key("vision.block_count")
    eps = key("vision.attention.layer_norm_epsilon")
    mean, std = np.float32(key("vision.image_mean")), np.float32(key("vision.image_std"))
    cell = 2 * patch
    im = Image.open(picture).convert("RGBA").convert("RGB")
    size = smart_size(*im.size, cell, min(8, max_tokens) * cell * cell, max_tokens * cell * cell)
    if size != im.size:
        im = im.resize(size, Image.BICUBIC)
    a = (np.asarray(im, np.float32) / 255 - mean) / std
    gw, gh = size[0] // cell, size[1] // cell
    pw, ph = gw * 2, gh * 2
    order = [(ty * 2 + dy, tx * 2 + dx) for ty in range(gh) for tx in range(gw) for dy in range(2) for dx in range(2)]
    patches = np.stack([a[y * patch:(y + 1) * patch, x * patch:(x + 1) * patch].transpose(2, 0, 1).ravel() for y, x in order])
    second = patches
    if next_frame:
        im2 = Image.open(next_frame).convert("RGB").resize(size, Image.BICUBIC)
        b = (np.asarray(im2, np.float32) / 255 - mean) / std
        second = np.stack([b[y * patch:(y + 1) * patch, x * patch:(x + 1) * patch].transpose(2, 0, 1).ravel() for y, x in order])
    temporal = patches @ t["v.patch_embd.weight"].reshape(E, -1).T + second @ t["v.patch_embd.weight.1"].reshape(E, -1).T
    table = t["v.position_embd.weight"]
    side = math.isqrt(len(table))
    table = table.reshape(side, side, E)

    def sample(p, n):
        s = p * (side - 1) / (n - 1) if n > 1 else 0.0
        return int(s), min(int(s) + 1, side - 1), s - int(s)

    pos = np.empty((len(order), E), np.float32)
    for i, (y, x) in enumerate(order):
        y0, y1, fy = sample(y, ph)
        x0, x1, fx = sample(x, pw)
        pos[i] = (table[y0, x0] * (1 - fx) + table[y0, x1] * fx) * (1 - fy) + (table[y1, x0] * (1 - fx) + table[y1, x1] * fx) * fy
    x = temporal + t["v.patch_embd.bias"] + pos

    d = E // H                                                    # 72: pairs (i, i + 36), first 18 by row, the rest by column
    freq = 10000.0 ** (-np.arange(d // 4) / (d // 4))
    rows = np.array([y for y, _ in order])[:, None] * freq
    cols = np.array([c for _, c in order])[:, None] * freq
    angle = np.concatenate([rows, cols], 1)
    cos, sin = np.float32(np.cos(angle))[:, None], np.float32(np.sin(angle))[:, None]

    def rotate(v):
        u, w = v[..., :d // 2], v[..., d // 2:]
        return np.concatenate([u * cos - w * sin, u * sin + w * cos], -1)

    n = len(order)
    for i in range(layers):
        p = f"v.blk.{i}."
        q, k, v = (m.reshape(n, H, d) for m in np.split(linear(layer_norm(x, t, p + "ln1", eps), t, p + "attn_qkv"), 3, 1))
        q, k = rotate(q).transpose(1, 0, 2), rotate(k).transpose(1, 0, 2)
        s = q @ k.transpose(0, 2, 1) / math.sqrt(d)
        s -= s.max(-1, keepdims=True)
        s = np.exp(s)
        s /= s.sum(-1, keepdims=True)
        x = x + linear((s @ v.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(n, E), t, p + "attn_out")
        x = x + linear(gelu(linear(layer_norm(x, t, p + "ln2", eps), t, p + "ffn_up")), t, p + "ffn_down")
    x = layer_norm(x, t, "v.post_ln", eps).reshape(gw * gh, 4 * E)
    return gw, gh, linear(gelu(linear(x, t, "mm.0")), t, "mm.2")


def draw(path):
    im = Image.new("RGB", (517, 333), "white")                    # sizes that need resampling
    d = ImageDraw.Draw(im)
    d.ellipse((20, 30, 180, 190), fill=(220, 30, 30))
    d.rectangle((300, 40, 480, 120), fill=(30, 60, 220))
    d.polygon([(250, 170), (190, 300), (320, 300)], fill=(30, 160, 60))
    d.text((340, 250), "KRAKEN 4721", fill="black")
    im.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mmproj")
    ap.add_argument("--exe", default=str(ROOT / "build/test_vision.exe"))
    ap.add_argument("--picture")
    ap.add_argument("--next-frame")
    ap.add_argument("--max-tokens", type=int, default=1280)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        picture = a.picture or str(Path(tmp) / "test.png")
        if not a.picture:
            draw(picture)
        out = Path(tmp) / "out.bin"
        subprocess.run([str(Path(a.exe).resolve()), a.mmproj, picture, str(out), str(a.max_tokens)] + ([a.next_frame] if a.next_frame else []), check=True)
        raw = out.read_bytes()
        gw, gh, dim = struct.unpack("<3I", raw[:12])
        got = np.frombuffer(raw[12:], np.float32).reshape(gw * gh, dim)
        rw, rh, ref = reference(a.mmproj, picture, a.max_tokens, a.next_frame)
    if (rw, rh) != (gw, gh) or ref.shape != got.shape:
        print(f"FAIL size: engine {gw} x {gh}, reference {rw} x {rh}")
        return 1
    cos = (got * ref).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1))
    err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    print(f"{gw * gh} image tokens: cosine min {cos.min():.6f} mean {cos.mean():.6f}, relative error {err:.4f}")
    ok = cos.min() > 0.999 and err < 0.03
    print("ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
