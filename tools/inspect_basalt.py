"""Read a Basalt v2 directory. Use --verify to hash sections, including sparse downloads."""
import argparse
import hashlib
from pathlib import Path
import struct


def directory(stream):
    header = stream.read(64)
    if len(header) != 64:
        raise ValueError("short header")
    magic, version, count, size = struct.unpack_from("<8sIIQ", header)
    if magic != b"BASALTMF" or version != 2 or not 1 <= count <= 16384:
        raise ValueError("expected Basalt v2")
    entries = {}
    for _ in range(count):
        raw = stream.read(128)
        if len(raw) != 128:
            raise ValueError("short directory")
        key, start, length, digest = struct.unpack_from("<64sQQ32s", raw)
        name = key.partition(b"\0")[0].decode("ascii")
        if not name or name in entries or not name.isprintable():
            raise ValueError("invalid or duplicate section name")
        if start < 64 + count * 128 or start + length > size:
            raise ValueError(f"{name} outside container")
        entries[name] = start, length, digest
    end = 0
    for start, length, _ in sorted(entries.values()):
        if start < end:
            raise ValueError("overlapping sections")
        end = start + length
    return size, entries


def matches(stream, start, length, digest):
    stream.seek(start)
    h = hashlib.sha256()
    while length:
        block = stream.read(min(length, 4 << 20))
        if not block:
            return False
        length -= len(block)
        h.update(block)
    return h.digest() == digest


def inspect(path, verify):
    with path.open("rb") as stream:
        size, entries = directory(stream)
        extent = stream.seek(0, 2)
        print(f"Basalt v2, {len(entries)} sections, expected {size:,} bytes")
        partial = path.suffix == ".incomplete"
        ok = extent == size and not partial
        for name, (start, length, digest) in entries.items():
            status = "unchecked"
            if start + length > extent:
                status = "pending" if partial else "truncated"
                ok = False
            elif verify:
                if matches(stream, start, length, digest):
                    status = "verified"
                else:
                    status = "pending or changed" if partial else "checksum mismatch"
                    ok = False
            print(f"{name:28} {length:14,}  {status}")
        return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    try:
        raise SystemExit(0 if inspect(args.file, args.verify) else 1)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
