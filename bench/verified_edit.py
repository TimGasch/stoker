"""Verify full code edits and measure wall-clock streaming speed after the first token."""
import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import chat


def run(exe, model, lookup, repetitions):
    port = chat.free_port()
    server = chat.Server([exe, "serve", "-m", model, "--port", str(port),
                          "--drafts", "0", "-c", "4096"] + (["--lookup"] if lookup else []), port)
    source = (ROOT / "bench/compare_decode.py").read_text(encoding="utf8")
    source = source[source.index("def measure"):source.index("if __name__")].strip()
    prompt = ("Rename the variable outputs to replies in the following Python function. "
              "Return the entire function in a single Python code block, with no other changes or explanation.\n"
              + "```python\n" + source + "\n```")
    expected = source.replace("outputs", "replies")
    body = dict(messages=[dict(role="user", content=prompt)], temperature=0, max_tokens=1024,
                enable_thinking=False, chat_template_kwargs=dict(enable_thinking=False), cache_prompt=False)
    rates = []
    try:
        for index in range(repetitions + 1):
            start = time.perf_counter()
            first = last = None
            answer = ""
            count = steps = None
            for kind, piece in chat.stream(port, body):
                if kind == "think" and piece:
                    raise RuntimeError("unexpected reasoning tokens in timed response")
                if kind == "text" and piece:
                    last = time.perf_counter()
                    first = first or last
                    answer += piece
                elif kind == "end":
                    count = piece["usage"]["completion_tokens"]
                    steps = piece["timings"]["steps"]
                    if piece["finish"] != "stop":
                        raise RuntimeError("answer did not terminate normally")
            actual = answer.strip().removeprefix("```python").removesuffix("```").strip()
            if actual != expected:
                import difflib
                print("\n".join(difflib.unified_diff(expected.splitlines(), actual.splitlines()))[:600])
                raise RuntimeError("incorrect edit, excluding this run")
            if first is None or last <= first or not count or not steps:
                raise RuntimeError("missing timing or usage")
            rate = (count - 1) / (last - first)
            print("lookup" if lookup else "plain", index, count, round(rate, 2), "t/s",
                  round(last-start, 3), "s including prompt", steps, "decode steps", flush=True)
            if index:
                rates.append(rate)
    finally:
        server.stop()
    print("median", statistics.median(rates), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("model")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    for lookup in (False, True):
        run(args.exe, args.model, lookup, args.runs)
