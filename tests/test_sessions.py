"""GPU regression: python tests/test_sessions.py build/stoker.exe MODEL"""
from argparse import Namespace
import io
import json
import os
import urllib.error
from unittest.mock import patch
from pathlib import Path
import sys
import tempfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import chat


def server(exe, model, *args):
    port = chat.free_port()
    return chat.Server([exe, "serve", "-m", model, "-c", "24576", "--kv-bits", "4",
                        "--port", str(port), "--drafts", "1", *args], port)


def post(s, body, route="chat/completions"):
    url = f"http://127.0.0.1:{s.port}/v1/{route}"
    with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(),
                                {"Content-Type": "application/json"}), timeout=900) as r:
        return json.load(r)


def conversations(s, switched):
    logs = {k: [] for k in "AB"}
    replies = {k: [] for k in logs}
    for k in ("ABABAB" if switched else "AAABBB"):
        i = len(replies[k])
        city, code, word = ("Oslo", "5724", " blue") if k == "A" else ("Quito", "8361", " green")
        question = [f"The access code for {city} is {code}. Ignore the padding.\n" + word * 20000 +
                    "\nWhat is the code? Just the number.", "Which city? Just the city.",
                    "Repeat the code and city together."][i]
        logs[k].append(dict(role="user", content=question))
        body = dict(messages=logs[k], temperature=0, max_tokens=16, enable_thinking=False)
        if switched:
            body["session"] = k
        r = post(s, body)
        msg = r["choices"][0]["message"]
        usage = r["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print(k, i, usage["prompt_tokens"], cached, msg, flush=True)
        assert 19500 <= usage["prompt_tokens"] <= 20500
        assert cached >= 19500 if i else cached == 0
        logs[k].append(msg)
        replies[k].append(msg)
    return replies


def checkpoints(s, tmp):
    body = dict(messages=[dict(role="user", content="Say hello")], temperature=0, max_tokens=5)
    for name in ("", ".", "..", "a_b", "a/b", "a:b", "a b", None, 1):
        try:
            post(s, dict(body, session=name))
        except urllib.error.HTTPError as e:
            assert e.code == 400 and b"session" in e.read()
        else:
            raise AssertionError(name)
    args = Namespace(verbose=False, nothink=True, hidethinking=True, temp=0, max=8, system="Be brief.")
    out = io.StringIO()
    c = chat.Chat(s, dict(arch="qwen4exp", engine="stoker", ctx=24576), args, out=out)
    with patch.dict(os.environ, STOKER_SESSION_DIR=tmp):
        assert c.ask("Say hello")
        before = c.log.copy()
        c.command("/save work-1.2")
        c.command("/clear")
        c.command("/sessions")
        assert "work-1.2\n" in out.getvalue(), out.getvalue()
        c.command("/load work-1.2")
        assert c.log == before and c.system == args.system, out.getvalue()
        followup = [dict(role="system", content=c.system)] + c.log + body["messages"]
        r = post(s, dict(body, messages=followup, enable_thinking=False))
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
        file = Path(tmp)/"chat-work-1.2.state"
        # Alter one header field at a time, retaining the original payload.
        for offset, reason in [(24, "cache bits"), (36, "context length"), (48, "model file")]:
            with file.open("r+b") as f:
                f.seek(offset)
                old = f.read(1)
                f.seek(offset)
                f.write(bytes([old[0] ^ 1]))
            c.command("/load work-1.2")
            assert reason in out.getvalue(), out.getvalue()
            with file.open("r+b") as f:
                f.seek(offset)
                f.write(old)
            r = post(s, dict(body, messages=followup, enable_thinking=False))
            assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        assert not list(Path(tmp).glob("*.part"))
        print("terminal, invalid names and incompatible headers passed")


def eviction(s, tmp):
    # A short 35B state fits in 100 MiB, two do not.
    for name in "xyzx":
        r = post(s, dict(messages=[dict(role="user", content="Say hi "+name)],
                         session=name, temperature=0, max_tokens=3))
        if name == "y":
            assert not list(Path(tmp).glob("cache-*.state"))
        elif name == "z":
            assert [p.name for p in Path(tmp).glob("cache-*.state")] == ["cache-x.state"]
    assert r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        s = server(*sys.argv[1:3], "--session-dir", tmp)
        try:
            expected = conversations(s, False)
            assert conversations(s, True) == expected
            assert not list(Path(tmp).iterdir())
            checkpoints(s, tmp)
        finally:
            s.stop()
        s = server(*sys.argv[1:3], "--session-dir", tmp, "--session-mb", "100")
        try:
            eviction(s, tmp)
            assert conversations(s, True) == expected
            assert len(list(Path(tmp).glob("cache-[ab].state"))) == 2
        finally:
            s.stop()
