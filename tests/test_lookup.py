"""GPU regression for --lookup. Pass a dense Qwen3.5 or Qwen4 GGUF without an active MTP head."""
import http.client
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import chat


def measure(exe, model, lookup):
    port = chat.free_port()
    cmd = [exe, "serve", "-m", model, "--port", str(port), "--drafts", "0", "-c", "8192"]
    server = chat.Server(cmd + (["--lookup"] if lookup else []), port)
    records = []
    try:
        for boundary in (1024, 4096, 1024):
            for temp, limit in [(0, 64), (0.8, 32), (0, 5)]:
                body = dict(prompt=" tree" * (boundary - 16), temperature=temp, seed=7,
                            max_tokens=limit, cache_prompt=True, ignore_eos=True)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
                try:
                    conn.request("POST", "/v1/completions", json.dumps(body),
                                 {"Content-Type": "application/json"})
                    d = json.load(conn.getresponse())
                finally:
                    conn.close()
                if "error" in d:
                    raise RuntimeError(d["error"])
                assert d["usage"]["completion_tokens"] == limit
                steps = d["timings"]["steps"]
                if temp or not lookup:
                    assert steps == limit - 1
                records.append((d["choices"][0]["text"], steps))
    finally:
        server.stop()
    return records


if __name__ == "__main__":
    exe, model = sys.argv[1:]
    plain = measure(exe, model, False)
    fast = measure(exe, model, True)
    assert any(a[1] > b[1] for a, b in zip(plain, fast)), "no accepted candidates"
    for i, (a, b) in enumerate(zip(plain, fast)):
        assert a[0] == b[0], f"output mismatch in case {i}"
    print(len(fast), "matching outputs across cache restores and attention boundaries")
