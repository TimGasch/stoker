"""Turn a Qwen4 35B NVFP4 Basalt file (jesdga/Qwen4-35B-A3B-Basalt) into a GGUF that Stoker loads.

    python tools/basalt_to_gguf.py IN.basalt OUT.gguf

Needs numpy. What is taken over unchanged: the NVFP4 expert blocks (the same 36-byte block as GGUF
NVFP4), token embedding, n-gram table, router and other BF16/F32 weights. What changes its container:
- int8 rows with one FP32 scale per row (projections, output head) -> Q8_0, the scale repeated per block
  of 32 and rounded to FP16
- hyper-connection matrices (E4M3, one BF16 scale per row) -> Q8_0, output_hc_* -> F16
- the three FP32 scales of each expert -> blk.N.ffn_exps_scale.weight [4, 256]
- the MTP draft block (sections mtp/*) -> blk.40.* and blk.40.nextn.*: Q8_0 matrices unchanged, the
  Q2_0 experts put back into GGUF blocks (see draft_expert), hyper-connections as above
Left out: DFlash drafter, vision tower, the reduced draft vocabulary. Layout facts from github.com/jesdga95/basalt
(tools/convert) and from the file's own metadata; section checksums are verified.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_basalt import directory, matches  # noqa: E402

F32, F16, Q8_0, IQ4_NL, BF16, NVFP4, Q2_0 = 0, 1, 8, 20, 30, 40, 42
NVFP4_ROW = lambda n: n // 64 * 36
EXPERTS, LAYERS, HIDDEN, FF = 256, 40, 2048, 512


def q8(values):
    """float rows -> Q8_0 blocks (FP16 scale, 32 int8)."""
    rows, cols = values.shape
    v = values.reshape(rows, cols // 32, 32)
    amax = np.abs(v).max(axis=2)
    d = (amax / 127).astype(np.float16)
    safe = np.where(d == 0, 1, d).astype(np.float32)
    out = np.empty((rows, cols // 32), dtype=[("d", "<f2"), ("q", "i1", 32)])
    out["d"] = d
    out["q"] = np.clip(np.rint(v / safe[..., None]), -127, 127)
    return out.tobytes()


def q8_from_i8(codes, scales):
    """int8 rows with one scale per row -> Q8_0 blocks with that scale: the codes stay as they are."""
    rows, cols = codes.shape
    out = np.empty((rows, cols // 32), dtype=[("d", "<f2"), ("q", "i1", 32)])
    out["d"] = scales.astype(np.float16)[:, None]
    out["q"] = codes.reshape(rows, cols // 32, 32)
    return out.tobytes()


def e4m3_table():
    b = np.arange(256)
    sign = np.where(b >> 7, -1.0, 1.0)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))
    return (sign * v).astype(np.float32)


def bf16_to_f32(raw):
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)


class Basalt:
    def __init__(self, path):
        self.f = open(path, "rb")
        _, self.sections = directory(self.f)
        self.meta = json.loads(self.read("meta", 0, self.sections["meta"][1]))

    def read(self, section, at, length):
        start, size, _ = self.sections[section]
        if at + length > size:
            raise ValueError(f"read outside section {section}")
        self.f.seek(start + at)
        data = self.f.read(length)
        if len(data) != length:
            raise ValueError("short read")
        return data

    def verify(self, names):
        for name in names:
            if not matches(self.f, *self.sections[name]):
                raise ValueError(f"checksum mismatch in section {name}")
            print(f"verified {name}", flush=True)


def tensors(b):
    """[(name, ne, type, bytes, maker)] in the order of the output file."""
    out = []
    index = {}
    for line in b.read("dense.index", 0, b.sections["dense.index"][1]).decode().splitlines()[2:]:
        r = line.split()
        index[r[0]] = {"kind": r[2], "at": int(r[3]), "len": int(r[4]), "ne0": int(r[7]), "ne1": int(r[8])}
    i8 = b.meta["dense_i8"]["tensors"]
    hc = b.meta["hc_fp8"]["tensors"]
    kinds = {"2": (F32, 4), "4": (BF16, 2), "5": (F16, 2)}
    table = e4m3_table()

    def add(name, ne, kind, size, maker):
        out.append((name, ne, kind, size, maker))

    def dense_raw(name):
        r = index[name]
        return b.read("dense", r["at"], r["len"])

    def i8_parts(name):
        t = i8[name]
        codes = np.frombuffer(b.read("dense_i8", t["offset"], t["out"] * t["in"]), np.int8).reshape(t["out"], t["in"])
        scales = np.frombuffer(b.read("dense_i8", t["scales_offset"], t["out"] * 4), "<f4")
        return codes, scales

    def i8_tensor(name, parts):
        cols = i8[parts[0]]["in"]
        rows = sum(i8[p]["out"] for p in parts)
        add(name, [cols, rows], Q8_0, rows * cols // 32 * 34,
            lambda parts=parts: [q8_from_i8(*i8_parts(p)) for p in parts])

    def hc_values(name):
        t = hc[name]
        codes = np.frombuffer(b.read("hc_fp8", t["codes"], t["rows"] * t["cols"]), np.uint8).reshape(t["rows"], t["cols"])
        scales = bf16_to_f32(b.read("hc_fp8", t["scales"], t["rows"] * 2))
        return table[codes] * scales[:, None]

    done = set()
    # dense section and int8 rows
    for name, r in index.items():
        if r["kind"] not in kinds or name in ("token_embd.weight", "per_layer_token_embd.weight"):
            continue
        if name.endswith(("ssm_alpha.weight", "ssm_beta.weight", "hc_attn_inject.weight", "hc_ffn_inject.weight")):
            continue
        kind, width = kinds[r["kind"]]
        ne = [r["ne0"]] + ([r["ne1"]] if r["ne1"] else [])
        size = r["ne0"] * max(1, r["ne1"]) * width
        if size != r["len"]:
            raise ValueError(f"{name}: {r['len']} bytes in the dense section, {size} expected")
        add(name, ne, kind, size, lambda name=name: [dense_raw(name)])
        done.add(name)
    for name in i8:
        if name.startswith("mtp.") or name in done or name.endswith(("attn_qkv.weight", "attn_gate.weight")):
            continue
        i8_tensor(name, [name])
    for l in range(LAYERS):
        p = f"blk.{l}."
        if p + "attn_qkv.weight" in i8:    # gated delta net: qkv and gate as one matrix, beta before alpha
            i8_tensor(p + "attn_qkv_gate.weight", [p + "attn_qkv.weight", p + "attn_gate.weight"])
            names = [p + "ssm_beta.weight", p + "ssm_alpha.weight"]
            rows = sum(index[n]["ne1"] for n in names)
            add(p + "ssm_beta_alpha.weight", [HIDDEN, rows], BF16, HIDDEN * rows * 2,
                lambda names=names: [dense_raw(n) for n in names])
        for half in ("hc_attn_", "hc_ffn_"):
            down, inject, up = p + half + "down.weight", p + half + "inject.weight", p + half + "up.weight"
            rows = hc[down]["rows"] + index[inject]["ne1"]
            cols = hc[down]["cols"]
            add(p + half + "down_inject.weight", [cols, rows], Q8_0, rows * cols // 32 * 34,
                lambda down=down, inject=inject, cols=cols:
                    [q8(hc_values(down)), q8(bf16_to_f32(dense_raw(inject)).reshape(-1, cols))])
            rows, cols = hc[up]["rows"], hc[up]["cols"]
            add(p + half + "up.weight", [cols, rows], Q8_0, rows * cols // 32 * 34, lambda up=up: [q8(hc_values(up))])
    for name in ("output_hc_down.weight", "output_hc_up.weight"):
        rows, cols = hc[name]["rows"], hc[name]["cols"]
        add(name, [cols, rows], F16, rows * cols * 2, lambda name=name: [hc_values(name).astype(np.float16).tobytes()])
    head = b.meta["head_i8"]

    def head_blocks():
        scales = np.frombuffer(b.read("head_i8", head["scales_offset"], head["out"] * 4), "<f4")
        step = 8192
        for at in range(0, head["out"], step):
            n = min(step, head["out"] - at)
            codes = np.frombuffer(b.read("head_i8", at * head["in"], n * head["in"]), np.int8).reshape(n, head["in"])
            yield q8_from_i8(codes, scales[at:at + n])

    add("output.weight", [head["in"], head["out"]], Q8_0, head["out"] * head["in"] // 32 * 34, head_blocks)
    # experts: [gate | up | down | tail] per expert -> one tensor per matrix and layer
    layout = [list(map(int, x.split())) for x in
              b.read("experts.layout", 0, b.sections["experts.layout"][1]).decode().splitlines() if x[:1] != "#"]
    g = FF * NVFP4_ROW(HIDDEN)
    d = HIDDEN * NVFP4_ROW(FF)
    for layer, gu_type, d_type, offset, blob in layout:
        if (gu_type, d_type, blob) != (NVFP4, NVFP4, 2 * g + d + 16):
            raise ValueError(f"layer {layer}: unexpected expert format {gu_type}/{d_type}, {blob} bytes")
        p = f"blk.{layer}.ffn_"

        def piece(at, size, offset=offset, blob=blob):
            def make():
                for e in range(EXPERTS):
                    yield b.read("experts", offset + e * blob + at, size)
            return make

        add(p + "gate_exps.weight", [HIDDEN, FF, EXPERTS], NVFP4, g * EXPERTS, piece(0, g))
        add(p + "up_exps.weight", [HIDDEN, FF, EXPERTS], NVFP4, g * EXPERTS, piece(g, g))
        add(p + "down_exps.weight", [FF, HIDDEN, EXPERTS], NVFP4, d * EXPERTS, piece(2 * g, d))
        add(p + "exps_scale.weight", [4, EXPERTS], F32, 16 * EXPERTS, piece(2 * g + d, 16))
    # embedding and n-gram table, unchanged
    for name in ("token_embd.weight", "per_layer_token_embd.weight"):
        t = b.meta["tensors"][name]

        def copy(t=t):
            for at in range(0, t["bytes"], 64 << 20):
                yield b.read("gguf", t["offset"] + at, min(64 << 20, t["bytes"] - at))

        add(name, t["shape"], t["type_id"], t["bytes"], copy)
    draft_tensors(b, add)
    return out


def draft_expert(blob):
    """One Q2_0 expert of the draft block -> GGUF blocks of gate, up, down (FP16 scale + 16 bytes of codes).

    The file holds all codes first (gate and up together, then down; 16 bytes per 64 values), then the
    scales in the same order. Gate and up alternate by row: row r of gate, row r of up, row r+1 of gate.
    """
    a = np.frombuffer(blob, np.uint8)
    n = FF * HIDDEN // 64                                 # blocks per matrix
    codes, scales = a[:3 * n * 16].reshape(-1, 16), a[3 * n * 16:].reshape(-1, 2)
    blocks = np.concatenate([scales, codes], axis=1)      # [block][18]
    both = blocks[:2 * n].reshape(2 * FF, HIDDEN // 64, 18)
    return both[0::2].tobytes(), both[1::2].tobytes(), blocks[2 * n:].tobytes()


def draft_tensors(b, add):
    """The MTP block of the checkpoint as layer 40. Checked against blk.40 of the GSQ GGUF of the same model."""
    index = {}
    for line in b.read("mtp/dense.index", 0, b.sections["mtp/dense.index"][1]).decode().splitlines():
        r = line.split()
        if len(r) == 6:
            index[r[0]] = {"kind": r[1], "rows": int(r[2]), "cols": int(r[3]), "at": int(r[4]), "len": int(r[5])}
    hc, table = b.meta["hc_fp8"]["tensors"], e4m3_table()
    p = f"blk.{LAYERS}."

    def raw(name):
        return b.read("mtp/dense", index[name]["at"], index[name]["len"])

    def floats(name):
        r = index[name]
        if r["kind"] == "bf16":
            return bf16_to_f32(raw(name)).reshape(r["rows"], r["cols"])
        q = np.frombuffer(raw(name), dtype=[("d", "<f2"), ("q", "i1", 32)])
        return (q["q"] * q["d"].astype(np.float32)[:, None]).reshape(r["rows"], r["cols"])

    def copy(target, source):
        r = index[source]
        kind = {"q8_0": Q8_0, "bf16": BF16, "f32": F32}[r["kind"]]
        ne = [r["cols"]] + ([r["rows"]] if r["rows"] > 1 else [])
        add(target, ne, kind, r["len"], lambda: [raw(source)])

    for target, source in [("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"),
                           ("attn_output", "self_attn.o_proj"), ("attn_q_norm", "self_attn.q_norm"),
                           ("attn_k_norm", "self_attn.k_norm"), ("indexer.k_norm", "self_attn.indexer.k_layernorm"),
                           ("indexer.q_norm", "self_attn.indexer.q_layernorm"), ("ffn_gate_shexp", "mlp.shared_expert.gate_proj"),
                           ("ffn_up_shexp", "mlp.shared_expert.up_proj"), ("ffn_down_shexp", "mlp.shared_expert.down_proj"),
                           ("ffn_gate_inp", "mlp.gate"), ("ffn_gate_inp_shexp", "mlp.shared_expert_gate"),
                           ("hc_attn_norm", "attn_hyper_connection.hc_norm"), ("hc_ffn_norm", "mlp_hyper_connection.hc_norm"),
                           ("nextn.enorm", "pre_fc_norm_embedding"), ("nextn.hnorm", "pre_fc_norm_hidden"),
                           ("nextn.hc_head_norm", "hyper_connection_mixer.hc_norm")]:
        copy(p + target + ".weight", source + ".weight")

    # indexer: queries (512 rows) and keys (128 rows) are one matrix
    qk = "self_attn.indexer.index_qk_proj.weight"
    for target, first, rows in [("indexer.q_proj", 0, 512), ("indexer.k_proj", 512, 128)]:
        add(p + target + ".weight", [HIDDEN, rows], F16, HIDDEN * rows * 2,
            lambda first=first, rows=rows: [floats(qk)[first:first + rows].astype(np.float16).tobytes()])

    # eh_proj takes the embedding and the hidden state side by side
    def eh_proj():
        half = [np.frombuffer(raw(n), np.uint8).reshape(HIDDEN, -1) for n in ("fc_embedding.weight", "fc_hidden.weight")]
        return [np.concatenate(half, axis=1).tobytes()]

    add(p + "nextn.eh_proj.weight", [2 * HIDDEN, HIDDEN], Q8_0, HIDDEN * 2 * HIDDEN // 32 * 34, eh_proj)

    def mix(name, part):
        t = hc[f"mtp.{name}.input_mix_weight_{part}.weight"]
        codes = np.frombuffer(b.read("hc_fp8", t["codes"], t["rows"] * t["cols"]), np.uint8).reshape(t["rows"], t["cols"])
        return table[codes] * bf16_to_f32(b.read("hc_fp8", t["scales"], t["rows"] * 2))[:, None]

    wide = 4 * HIDDEN    # four streams
    for half, name in [("hc_attn_", "attn_hyper_connection"), ("hc_ffn_", "mlp_hyper_connection")]:
        inject = name + ".block_inject_weight.weight"
        add(p + half + "down_inject.weight", [wide, 260], Q8_0, 260 * wide // 32 * 34,
            lambda name=name, inject=inject: [q8(mix(name, "down")), q8(floats(inject))])
        add(p + half + "up.weight", [256, wide], Q8_0, wide * 256 // 32 * 34, lambda name=name: [q8(mix(name, "up"))])
    for part, ne in [("down", [wide, 256]), ("up", [256, wide])]:
        add(p + f"nextn.hc_head_{part}.weight", ne, F16, wide * 256 * 2,
            lambda part=part: [mix("hyper_connection_mixer", part).astype(np.float16).tobytes()])

    one = 3 * FF * HIDDEN // 64 * 18
    if b.meta["mtp"]["expert_format"] != "q2_0" or b.sections["mtp/experts"][1] != EXPERTS * one:
        raise ValueError("unexpected expert format of the draft block")

    def experts(k):
        def make():
            for e in range(EXPERTS):
                yield draft_expert(b.read("mtp/experts", e * one, one))[k]
        return make

    size = EXPERTS * FF * HIDDEN // 64 * 18
    add(p + "ffn_gate_exps.weight", [HIDDEN, FF, EXPERTS], Q2_0, size, experts(0))
    add(p + "ffn_up_exps.weight", [HIDDEN, FF, EXPERTS], Q2_0, size, experts(1))
    add(p + "ffn_down_exps.weight", [FF, HIDDEN, EXPERTS], Q2_0, size, experts(2))
    ones = np.tile(np.array([1, 1, 1, 0], "<f4"), EXPERTS).tobytes()    # Q2_0 blocks carry their own scales
    add(p + "ffn_exps_scale.weight", [4, EXPERTS], F32, len(ones), lambda: [ones])


def string(s):
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def value(v):
    """(GGUF type, bytes) of one metadata value."""
    if isinstance(v, bool):
        return 7, struct.pack("<?", v)
    if isinstance(v, int):
        if 0 <= v < 2 ** 32:
            return 4, struct.pack("<I", v)
        return 11, struct.pack("<q", v)
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    if isinstance(v, str):
        return 8, string(v)
    if isinstance(v, list):
        if not v:
            return 9, struct.pack("<IQ", 5, 0)
        if isinstance(v[0], str):
            kind, data = 8, b"".join(map(string, v))
        elif isinstance(v[0], bool):
            kind, data = 7, struct.pack(f"<{len(v)}?", *v)
        elif any(isinstance(x, float) for x in v):
            kind, data = 6, struct.pack(f"<{len(v)}f", *v)
        elif min(v) >= -2 ** 31 and max(v) < 2 ** 31:
            kind, data = 5, struct.pack(f"<{len(v)}i", *v)
        else:
            kind, data = 11, struct.pack(f"<{len(v)}q", *v)
        return 9, struct.pack("<IQ", kind, len(v)) + data
    raise ValueError(f"metadata value of type {type(v).__name__}")


def convert(source, target):
    b = Basalt(source)
    b.verify(["meta", "dense", "dense.index", "dense_i8", "head_i8", "hc_fp8", "experts", "experts.layout", "gguf",
              "mtp/dense", "mtp/dense.index", "mtp/experts"])
    ts = tensors(b)
    kv = dict(b.meta["gguf_kv"])    # the metadata of the main model; add the draft block as layer 40
    kv["qwen4exp.block_count"] = LAYERS + 1
    kv["qwen4exp.nextn_predict_layers"] = 1
    kv["qwen4exp.attention.compress_ratios"] = kv["qwen4exp.attention.compress_ratios"] + [0]
    kv["qwen4exp.attention.recurrent_layers"] = kv["qwen4exp.attention.recurrent_layers"] + [False]
    align = kv.get("general.alignment", 32)
    head = [b"GGUF", struct.pack("<IQQ", 3, len(ts), len(kv))]
    for k, v in kv.items():
        kind, data = value(v)
        head += [string(k), struct.pack("<I", kind), data]
    at = 0
    offsets = []
    for name, ne, kind, size, _ in ts:
        offsets.append(at)
        head += [string(name), struct.pack("<I", len(ne)), struct.pack(f"<{len(ne)}Q", *ne), struct.pack("<IQ", kind, at)]
        at += (size + align - 1) // align * align
    head = b"".join(head)
    base = (len(head) + align - 1) // align * align
    partial = Path(str(target) + ".part")
    with partial.open("wb") as out:
        out.write(head)
        out.write(b"\0" * (base - len(head)))
        for i, ((name, ne, kind, size, maker), offset) in enumerate(zip(ts, offsets)):
            if out.tell() != base + offset:
                raise ValueError(f"{name}: offset mismatch")
            for chunk in maker():
                out.write(chunk)
            written = out.tell() - base - offset
            if written != size:
                raise ValueError(f"{name}: wrote {written} bytes, expected {size}")
            out.write(b"\0" * (-size % align))
            if i % 100 == 0:
                print(f"tensor {i + 1} of {len(ts)}, {out.tell() / 1e9:.1f} GB", flush=True)
    partial.replace(target)
    print(f"{target}: {len(ts)} tensors, {Path(target).stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
