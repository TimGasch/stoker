"""Exercise both recurrent banks and changing attention slice counts on Qwen3.5."""
import http.client
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import chat


def run(exe, path):
    port = chat.free_port()
    server = chat.Server([exe, "serve", "-m", path, "--port", str(port),
                          "--drafts", "0", "-c", "8192"], port)
    results = []
    try:
        for boundary in (1024, 4096, 1024):
            for options in ({"top_k": 1}, {"top_p": 0.0}, {"top_k": 20}, {"top_k": 1, "presence_penalty": 1}):
                body = dict(prompt=" tree" * (boundary - 16), temperature=0.8, seed=7,
                            max_tokens=32, cache_prompt=False, ignore_eos=True, **options)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
                try:
                    conn.request("POST", "/v1/completions", json.dumps(body),
                                 {"Content-Type": "application/json"})
                    d = json.load(conn.getresponse())
                finally:
                    conn.close()
                if "error" in d:
                    raise RuntimeError(d["error"])
                count = d["usage"]["prompt_tokens"]
                assert count < boundary < count + d["usage"]["completion_tokens"], count
                results.append(d["choices"][0]["text"])
            assert results[-4] == results[-3]
            print(exe, boundary, "crossed", flush=True)
    finally:
        server.stop()
    return results


if __name__ == "__main__":
    before, after, model = sys.argv[1:]
    reference = run(before, model)
    candidate = run(after, model)
    if reference != candidate:
        sys.exit("decode mismatch at an attention boundary")
    print(len(reference), "identical outputs")
