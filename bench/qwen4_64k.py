"""Writing speed of Qwen4 with a 64k context, on copy-heavy and on free text.

    python bench/qwen4_64k.py MODEL.gguf LABEL [server options, e.g. --drafts 1 --lookup]

Three groups, temperature 0: "edit" returns whole source files of this repository with one name
changed (the answer is checked against the expected file), "long" does the same behind about 45 000
tokens of other source code, "free" asks ten mixed questions (bench/speed prompts, 256 tokens).
Results: results/q4speed/LABEL.json. Speeds are the server's decode rate (first token excluded).
"""
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import chat  # noqa: E402

EDITS = [("bench/compare_decode.py", "outputs", "replies"),
         ("tools/inspect_basalt.py", "entries", "table"),
         ("tools/vision.py", "candidates", "choices"),
         ("bench/verified_edit.py", "rates", "speeds")]
FREE = ["Explain in detail how a hash table handles collisions.",
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "What are the main differences between TCP and UDP? Give examples of when to use each.",
        "Erkläre ausführlich, wie ein Verbrennungsmotor funktioniert.",
        "Write a Python function that parses a duration string like '2h30m15s' into seconds, with tests.",
        "A train leaves at 14:20 and travels 315 km at 90 km/h. When does it arrive? Show your steps.",
        "Give me a packing list and plan for a three-day hiking trip in the mountains.",
        "Summarise the causes and consequences of the industrial revolution.",
        "How would you design the database schema for a small online bookshop?",
        "Write a shell script that backs up a folder and keeps only the last seven archives."]
FILL = ["src/qwen4.cpp", "src/vk.cpp", "src/gguf.cpp", "src/ops.cpp", "src/experts.cpp", "tools/models.py", "src/model.cpp"]


def source(path):
    return (ROOT / path).read_text(encoding="utf-8").replace("\r\n", "\n")


def edit_request(path, old, new, before=""):
    code = source(path)
    ask = (f"Rename `{old}` to `{new}` everywhere in the following file. Return the entire file in a single "
           f"Python code block, with no other changes and no explanation.\n\n```python\n{code}```")
    return before + ask, code.replace(old, new)


def code_of(answer):
    if "```" not in answer:
        return answer
    body = answer.split("```", 1)[1]
    body = body.split("\n", 1)[1] if "\n" in body else body
    return body.rsplit("```", 1)[0]


def filler(limit_chars):
    parts, size = [], 0
    for path in FILL:
        text = source(path)[:limit_chars - size]
        parts.append(f"--- {path}\n{text}")
        size += len(text)
        if size >= limit_chars:
            break
    return "Here is part of a code base for reference.\n\n" + "\n".join(parts) + "\n\n--- end of reference\n\n"


def main():
    model, label, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    port = chat.free_port()
    url = f"http://127.0.0.1:{port}"
    cmd = [str(ROOT / "build/stoker.exe"), "serve", "-m", model, "-c", "65536", "--port", str(port),
           "--expert-usage", str(ROOT / "results/qwen4/usage_calib.txt")] + extra

    def ask(text, limit, think):
        body = dict(messages=[{"role": "user", "content": text}], temperature=0, max_tokens=limit, cache_prompt=False,
                    chat_template_kwargs={"enable_thinking": think})
        request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        data = json.load(urllib.request.urlopen(request, timeout=900))
        usage, timings = data["usage"], data["timings"]
        return dict(prompt=usage["prompt_tokens"], n=usage["completion_tokens"], tps=timings["decode_tps"],
                    steps=timings["steps"], ttft=timings["ttft_ms"], text=data["choices"][0]["message"]["content"] or "")

    out = ROOT / "results/q4speed"
    out.mkdir(parents=True, exist_ok=True)
    server = chat.Server(cmd, port)
    result = {}
    try:
        ask("Hello.", 32, False)
        groups = {"edit": [edit_request(*e) for e in EDITS],
                  "long": [edit_request(*EDITS[i], before=filler(150_000)) for i in (0, 1)],
                  "free": [(q, None) for q in FREE]}
        for name, tasks in groups.items():
            rows = []
            for text, expected in tasks:
                time.sleep(2)
                r = ask(text, 256 if expected is None else 2500, expected is None)
                if expected is not None:
                    r["exact"] = code_of(r["text"]).strip() == expected.strip()
                rows.append(r)
                print(f"  {name:4} prompt {r['prompt']:6}  wrote {r['n']:5}  {r['tps']:6.1f} t/s  "
                      f"{(r['n'] - 1) / max(r['steps'], 1):.2f} tokens/step"
                      + ("" if expected is None else f"  exact {r['exact']}"), flush=True)
            result[name] = rows
            total = sum(r["n"] - 1 for r in rows) / sum((r["n"] - 1) / r["tps"] for r in rows)
            mean = statistics.harmonic_mean(r["tps"] for r in rows)
            print(f"{label} {name}: {total:.1f} t/s over all tokens, harmonic mean {mean:.1f}", flush=True)
    finally:
        server.stop()
        (out / f"{label}.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main()
