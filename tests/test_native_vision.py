"""Native image input end to end: python tests/test_native_vision.py MODEL [--exe build/stoker.exe] [--drafts 3 0]

MODEL is a registered model that reads images inside Stoker and has a projector. The test draws its own pictures,
starts the server and checks the answers, that a second turn reuses the picture, that another picture of the same size
is not taken for the first one, and that the greedy answers do not depend on the number of drafts."""
import argparse
import base64
import http.client
import json
from pathlib import Path
import struct
import sys
import tempfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import chat
import models

SIDE = 448
FONT = ["0E11131519110E", "040C040404040E", "0E11010204081F", "1E01010E01011E", "02060A121F0202",
        "1F101E0101110E", "0608101E11110E", "1F010204080808", "0E11110E11110E", "0E11110F01020C"]
RED, GREEN, BLUE, YELLOW, BLACK, WHITE = (220, 30, 30), (20, 150, 40), (30, 60, 220), (245, 210, 0), (0, 0, 0), (255, 255, 255)


def png(pixel, width=SIDE, height=SIDE):
    rows = b"".join(b"\0" + bytes(c for x in range(width) for c in pixel(x, y)) for y in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def shapes(circle, square, triangle):
    def pixel(x, y):
        if (x - 112) ** 2 + (y - 120) ** 2 < 75 ** 2:
            return circle
        if 260 <= x < 400 and 50 <= y < 190:
            return square
        if 250 <= y < 410 and abs(x - 224) <= (y - 250) * .65:
            return triangle
        return WHITE
    return png(pixel)


def number(text):
    scale = 18
    left, top = (SIDE - len(text) * 6 * scale + scale) // 2, (SIDE - 7 * scale) // 2

    def pixel(x, y):
        col, row = (x - left) // scale, (y - top) // scale
        if 0 <= row < 7 and 0 <= col < 6 * len(text) and col % 6 < 5:
            if int(FONT[int(text[col // 6])][2 * row:2 * row + 2], 16) >> (4 - col % 6) & 1:
                return BLACK
        return WHITE
    return png(pixel)


def row_of_squares(colours, upright=False):     # a wide picture, or a tall one with the squares under each other
    def pixel(x, y):
        along, across = (y, x) if upright else (x, y)
        i, inside = along // 224, 40 <= along % 224 < 184 and 40 <= across < 184
        return colours[i] if inside else WHITE
    size = (224, 224 * len(colours)) if upright else (224 * len(colours), 224)
    return png(pixel, *size)


def two_dots(left, right):
    return png(lambda x, y: left if (x - 110) ** 2 + (y - 224) ** 2 < 70 ** 2
               else right if (x - 338) ** 2 + (y - 224) ** 2 < 70 ** 2 else WHITE)


def url(picture):
    return "data:image/png;base64," + base64.b64encode(picture).decode()


def user(text, *pictures):      # a pair of pictures stands for two frames of a clip
    parts = [dict(type="video_pair", frames=[url(f) for f in p]) if isinstance(p, tuple)
             else dict(type="image_url", image_url=dict(url=url(p))) for p in pictures]
    return dict(role="user", content=parts + [dict(type="text", text=text)])


def ask(port, messages):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        body = dict(messages=messages, temperature=0, enable_thinking=False, max_tokens=96)
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(data)
        return data
    finally:
        conn.close()


SHAPES = "Name each shape in the picture with its colour. Answer in one short line."
CASES = [  # name, question, pictures, words the answer must contain
    ("shapes", SHAPES, [shapes(RED, BLUE, GREEN)], ["red", "circle", "blue", "square", "green", "triangle"]),
    ("same again", SHAPES, [shapes(RED, BLUE, GREEN)], ["red", "circle", "blue", "square", "green", "triangle"]),
    ("other picture, same size", SHAPES, [shapes(GREEN, RED, BLUE)], ["green circle", "red square", "blue triangle"]),
    ("number", "What number is written in the picture? Answer with the number only.", [number("4827")], ["4827"]),
    ("left and right", "Which colour is the left circle and which is the right one? Answer as: left, right.",
     [two_dots(BLUE, YELLOW)], ["blue, yellow"]),
    ("wide picture", "List the colours of the squares from left to right, as three words separated by commas.",
     [row_of_squares([RED, YELLOW, BLUE])], ["red, yellow, blue"]),
    ("tall picture", "List the colours of the squares from top to bottom, as three words separated by commas.",
     [row_of_squares([GREEN, BLACK, RED], upright=True)], ["green, black, red"]),
    ("two pictures", "What is the colour of the circle on the left in the first picture, and which number is in the "
     "second picture?", [two_dots(RED, GREEN), number("3915")], ["red", "3915"]),
    ("moving dot (two frames)", "The red circle moves in this clip. Does it move to the left or to the right? One word.",
     [(two_dots(RED, WHITE), two_dots(WHITE, RED))], ["right"]),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--exe")
    p.add_argument("--drafts", type=int, nargs="+", default=[3, 0])
    p.add_argument("--ctx", type=int, default=8192)
    a = p.parse_args()
    entry = models.vision_entry(models.entry(a.model), "auto")
    assert entry["engine"] == "stoker", "this model does not read images inside Stoker"
    answers, failed = {}, 0
    for drafts in a.drafts:
        port = chat.free_port()
        cmd = models.command(dict(entry, drafts=drafts), "serve", argparse.Namespace(port=port, ctx=a.ctx))
        if a.exe:
            cmd[0] = str(Path(a.exe).resolve())
        server = chat.Server(cmd, port)
        try:
            print("drafts", drafts, server.facts(), [l for l in server.log if l.startswith("image projector")], flush=True)

            def run(name, messages, words):
                nonlocal failed
                seen = len(server.log)
                data = ask(port, messages)
                text = data["choices"][0]["message"]["content"]
                good = all(w in text.lower() for w in words)
                failed += not good
                usage, times = data["usage"], data["timings"]
                encoded = [l.split("image: ")[1] for l in server.log[seen:] if l.startswith("image: ")]
                print(("ok  " if good else "BAD ") + name, "|", text.strip().replace("\n", " / "), "|",
                      f"prompt {usage['prompt_tokens']} cached {usage['prompt_tokens_details']['cached_tokens']}",
                      f"first token {times['ttft_ms']:.0f} ms, {times['decode_tps']:.1f} t/s", encoded, flush=True)
                answers.setdefault(name, []).append(text)
                return text, usage

            for name, question, pictures, words in CASES:
                text, usage = run(name, [user(question, *pictures)], words)
            first = [user(SHAPES, shapes(RED, BLUE, GREEN))]
            text, _ = run("turn 1", first, ["triangle"])
            follow = first + [dict(role="assistant", content=text),
                              dict(role="user", content="Which shape is at the bottom? Answer with one word.")]
            _, usage = run("turn 2", follow, ["triangle"])
            if usage["prompt_tokens_details"]["cached_tokens"] < 196:
                failed += 1
                print("BAD turn 2 did not reuse the picture")
            run("text only", [dict(role="user", content="What is 17 * 23? Answer with the number only.")], ["391"])
        finally:
            server.stop()
    if len(a.drafts) > 1:
        for name, texts in answers.items():
            if len(set(texts)) > 1:
                print("DIFF between drafts:", name, texts)
                failed += 1
    print("failed:", failed)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
