"""Compare two native Stoker builds on identical fixed-length decode requests."""
import argparse
import http.client
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import chat


def measure(exe, model, args):
    port = chat.free_port()
    drafts = [] if "--drafts" in args.extra else ["--drafts", "0"]
    server = chat.Server([exe, "serve", "-m", model, "-c", "8192", *drafts,
                          "--port", str(port), *args.extra], port)
    outputs = []
    try:
        print(Path(model).name, exe, "server ready in", round(server.load_s, 2), "seconds", flush=True)
        for temp in getattr(args, "temperatures", (0, 0.8)):
            rates = []
            for i in range(args.runs + 1):
                body = dict(prompt="Write a detailed guide to Vulkan compute shaders, with examples.",
                            max_tokens=args.tokens, seed=13 + i, temperature=temp,
                            presence_penalty=getattr(args, "presence", 0.0),
                            ignore_eos=True, cache_prompt=False)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
                try:
                    conn.request("POST", "/v1/completions", json.dumps(body),
                                 {"Content-Type": "application/json"})
                    data = json.load(conn.getresponse())
                finally:
                    conn.close()
                if data.get("usage", {}).get("completion_tokens") != args.tokens:
                    raise RuntimeError(data.get("error", "incomplete generation"))
                outputs.append(data["choices"][0]["text"])
                if i:
                    rates.append(data["timings"]["decode_tps"])
            print(Path(model).name, exe, temp, rates, "median", statistics.median(rates), flush=True)
    finally:
        server.stop()
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("models", nargs="+")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--presence", type=float, default=0.0)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0, 0.8])
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    for model in args.models:
        baseline = measure(args.before, model, args)
        result = measure(args.after, model, args)
        if baseline != result:
            raise SystemExit(f"output mismatch in {model}")
        print(len(result), "identical outputs", flush=True)
