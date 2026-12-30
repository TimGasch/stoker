"""Joint decoding: a conversation without a "session" name is found again by its history.

Run from the repository root: python tests/test_batch_sessions.py [stoker.exe]
Four conversations with the same instructions take turns in another order than they started in, then all at once.
A follow-up turn must not read the earlier turns again, whichever place the server gave the conversation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import chat
import models

RULES = "You are one of several assistants working on this project. Answer briefly." + " Stay factual." * 400
TASKS = dict(a=("5724", "Oslo", " blue"), b=("8361", "Quito", " green"),
             c=("2947", "Lima", " red"), d=("6103", "Cairo", " gold"))
QUESTIONS = ["What is the reference number? Just the number.", "Which city? Only the city name.",
             "Repeat the reference number and the city together."]


def post(port, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        text = r.read()
        assert r.status == 200, text
        return json.loads(text)
    finally:
        c.close()


def main():
    e = dict(models.entry("qwen4"), drafts=0)
    port = chat.free_port()
    cmd = models.command(e, "serve", argparse.Namespace(port=port, ctx=16384)) + ["--batch", "4"]
    if len(sys.argv) > 1:
        cmd[0] = str(Path(sys.argv[1]).resolve())
    logs = {k: [dict(role="system", content=RULES)] for k in TASKS}
    previous, failures = {}, []

    def ask(k, turn):
        code, city, filler = TASKS[k]
        text = QUESTIONS[turn]
        if not turn:
            text = f"The reference for {city} is {code}. Ignore the padding." + filler * 6000 + "\n" + text
        logs[k].append(dict(role="user", content=text))
        start = time.perf_counter()
        r = post(server.port, dict(messages=logs[k], temperature=0, max_tokens=20, enable_thinking=False))
        seconds = time.perf_counter() - start
        usage, message = r["usage"], r["choices"][0]["message"]
        prompt, cached = usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]
        logs[k].append(message)
        print(f"turn {turn + 1} {k}: prompt {prompt}, read {prompt - cached}, {seconds:.2f} s, {message['content']!r}", flush=True)
        wanted = [code] if turn == 0 else [city] if turn == 1 else [code, city]
        if not all(w in message["content"] for w in wanted):
            failures.append(f"turn {turn + 1} {k}: wrong answer")
        if turn and cached < previous[k] - 16:
            failures.append(f"turn {turn + 1} {k}: read its history again")
        previous[k] = prompt

    server = chat.Server(cmd, port)
    try:
        for k in "abcd":
            ask(k, 0)
        for k in "dcba":
            ask(k, 1)
        with ThreadPoolExecutor(4) as threads:
            list(threads.map(lambda k: ask(k, 2), "bdac"))
    finally:
        server.stop()
    print("\n".join(failures) if failures else "conversations without a name were all found again")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
