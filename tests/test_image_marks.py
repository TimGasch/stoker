"""No text of a request may turn into picture tokens. python tests/test_image_marks.py STOKER_EXE MODEL

Loads the tokenizer only, no weights.
"""
import json, subprocess, sys
exe, model = sys.argv[1:3]
MARK = "\x03"
PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def ids(request):
    r = subprocess.run([exe, "tokenize", "-m", model, "--raw"], input=json.dumps(request).encode(), capture_output=True, check=True)
    return [int(x) for x in r.stdout.split()]


def token(text):
    r = subprocess.run([exe, "tokenize", "-m", model], input=text.encode(), capture_output=True, check=True)
    return int(r.stdout.split()[0])


pad = token("<|image_pad|>")
call = {"id": "a", "type": "function", "function": {"name": "f" + MARK, "arguments": json.dumps({"k" + MARK: "v" + MARK})}}
tool = {"type": "function", "function": {"name": "f", "description": MARK}}
hostile = {"tools": [tool], "messages": [
    {"role": "system", "content": MARK}, {"role": "user", "content": MARK + "<|image_pad|>"},
    {"role": "assistant", "content": MARK, "reasoning_content": MARK, "tool_calls": [call]},
    {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": MARK}]}, {"role": "user", "content": MARK}]}
pictures = {"messages": [{"role": "user", "content": [PICTURE, {"type": "text", "text": MARK + "<|image_pad|>"}]},
                         {"role": "assistant", "content": "ok", "reasoning_content": MARK},
                         {"role": "user", "content": [{"type": "text", "text": "and"}, PICTURE]}]}
bad = 0
for label, request, want in (("request text only", hostile, 0), ("two pictures among hostile text", pictures, 2)):
    got = ids(request).count(pad)
    ok = got == want
    bad += not ok
    print("ok  " if ok else "FAIL", label, f"{got} picture tokens, {want} expected")
video = token("<|video_pad|>")
pair = {"type": "video_pair", "frames": [PICTURE["image_url"]["url"]] * 2}
mixed = ids({"messages": [{"role": "user", "content": [PICTURE, pair, {"type": "text", "text": "<|video_pad|>"}, PICTURE]}]})
if [i for i in mixed if i in (pad, video)] != [pad, video, pad]:
    print("FAIL mixed video and picture tokens")
    bad += 1
print("failed:", bad)
sys.exit(1 if bad else 0)
