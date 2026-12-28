"""The start screen of the terminal chat: the logo of assets/stoker-logo-dark.svg drawn with half blocks (two square pixels per
character), facts about the loaded model beside it, and a flame that moves while the model loads.

  python tools/logo.py      shows it without loading a model
"""
import math
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

VERSION = re.search(r'STOKER_VERSION "([^"]+)"', (Path(__file__).resolve().parent.parent/"src"/"version.hpp").read_text(encoding="utf8"))[1]
NUMBER, STAGE = VERSION.split()                    # "0.2 alpha"

# The geometry of the SVG, in its units.
FLAME = ("M268 60C274 146 380 196 380 316C380 398 324 452 256 452C188 452 132 398 132 318C132 262 164 224 192 184"
         "C200 220 214 240 236 248C230 180 234 112 268 60Z")
LETTERS = (  # relative to (466, 126), stroke width 28
    "M78 109C70 98 58 93 44 93C24 93 12 103 12 117C12 132 26 136 45 140C66 144 80 149 80 164C80 179 65 187 45 187C29 187 16 181 8 169",
    "M142 50V156Q142 187 172 187H184M110 93H184",
    "M307 140A47 47 0 1 1 213 140A47 47 0 1 1 307 140Z",
    "M352 30V201",
    "M468 140H562A47 47 0 1 0 549 173",
    "M612 79V201M612 146C612 112 632 93 666 93",
)
ARMS = "M436 64L352 146M376 122L438 220"           # of the k, cut off at CUT
CUT = (338, 79, 460, 201)
ORIGIN, STROKE = (466, 126), 28
YELLOW, ORANGE, RED = (255, 194, 75), (255, 122, 31), (201, 54, 27)
TEXT = -1                                          # a pixel in the terminal's own colour: works on dark and light

UNIT = 13.0                                        # SVG units per pixel
FLAME_BOX = (128, 52, 384, 454)                    # left, top, right, bottom
WORD_BOX = (454, 144, 1138, 342)                   # this left edge puts the upright strokes on the pixel grid
SUB = 4                                            # samples per pixel and direction
FW, FH = math.ceil((FLAME_BOX[2]-FLAME_BOX[0])/UNIT), math.ceil((FLAME_BOX[3]-FLAME_BOX[1])/UNIT/2)*2
WW, WH = math.ceil((WORD_BOX[2]-WORD_BOX[0])/UNIT), math.ceil((WORD_BOX[3]-WORD_BOX[1])/UNIT/2)*2
ROWS = FH//2
MARGIN, GAP = 2, 3
WIDTH = MARGIN+FW+GAP+WW
INFO_ROW = WH//2                                   # first row of the facts


def paths(d):
    """The polylines of an SVG path (the commands the logo uses)."""
    t = re.findall(r"[MLHVCQAZ]|-?\d+(?:\.\d+)?", d)
    out, at, i = [], (0.0, 0.0), 0

    def take(n):
        nonlocal i
        v = [float(x) for x in t[i:i+n]]
        i += n
        return v

    while i < len(t):
        c = t[i]
        i += 1
        if c == "M":
            at = tuple(take(2))
            out.append([at])
            continue
        if c == "Z":
            out[-1].append(out[-1][0])
            continue
        if c in "LHV":
            p = tuple(take(2)) if c == "L" else (take(1)[0], at[1]) if c == "H" else (at[0], take(1)[0])
            out[-1].append(p)
        elif c in "CQ":
            v = take(6 if c == "C" else 4)
            ctrl = [at]+[(v[k], v[k+1]) for k in range(0, len(v), 2)]
            for s in range(1, 17):
                u, q = s/16, ctrl
                while len(q) > 1:
                    q = [((1-u)*a[0]+u*b[0], (1-u)*a[1]+u*b[1]) for a, b in zip(q, q[1:])]
                out[-1].append(q[0])
            p = ctrl[-1]
        else:                                      # circular arc from its end points
            r, _, _, large, sweep, x, y = take(7)
            mx, my, dx, dy = (at[0]+x)/2, (at[1]+y)/2, (at[0]-x)/2, (at[1]-y)/2
            h = math.sqrt(max(0.0, r*r/(dx*dx+dy*dy)-1))*(1 if large != sweep else -1)
            cx, cy = mx+h*dy, my-h*dx
            a0, a1 = math.atan2(at[1]-cy, at[0]-cx), math.atan2(y-cy, x-cx)
            turn = (a1-a0) % (2*math.pi) if sweep else -((a0-a1) % (2*math.pi))
            out[-1] += [(cx+r*math.cos(a0+turn*s/48), cy+r*math.sin(a0+turn*s/48)) for s in range(1, 49)]
            p = (x, y)
        at = p
    return out


def band(x, y):
    """Colour of the flame at a point: three stripes with slanted gaps between them."""
    y += 36*x/512
    return YELLOW if y < 268 else ORANGE if 288 <= y < 368 else RED if y >= 388 else None


OUTLINE = paths(FLAME)[0]


def flame(phase=None, height=1.0):
    """FH rows of FW pixels. phase: the tip sways (None: the exact logo). height: grown from the bottom up to this share."""
    step = UNIT/SUB
    hits = [[{} for _ in range(FW)] for _ in range(FH)]
    edges = list(zip(OUTLINE, OUTLINE[1:]))
    for sy in range(FH*SUB):
        y = FLAME_BOX[1]+(sy+.5)*step
        cross = sorted(a[0]+(y-a[1])/(b[1]-a[1])*(b[0]-a[0]) for a, b in edges if (a[1] > y) != (b[1] > y))
        up = max(0.0, (452-y)/392)                 # 0 at the foot, 1 at the tip
        dx = 0.0 if phase is None else 30*up*up*(math.sin(phase+y/55)+.5*math.sin(1.7*phase+y/31))
        if up > height:
            continue
        for left, right in zip(cross[::2], cross[1::2]):
            a = max(0, math.ceil((left+dx-FLAME_BOX[0])/step-.5))
            b = min(FW*SUB, math.ceil((right+dx-FLAME_BOX[0])/step-.5))
            for sx in range(a, b):
                c = band(FLAME_BOX[0]+(sx+.5)*step, y)
                if c:
                    cell = hits[sy//SUB][sx//SUB]
                    cell[c] = cell.get(c, 0)+1
    return [[max(c, key=c.get) if sum(c.values()) >= SUB*SUB*.5 else None for c in row] for row in hits]


def wordmark():
    """WH rows of WW pixels, TEXT where a stroke covers at least half of the pixel."""
    step, r = UNIT/SUB, STROKE/2
    marked = set()

    def paint(x0, y0, x1, y1, inside, cut=None):
        for sy in range(max(0, int((y0-WORD_BOX[1])/step)), min(WH*SUB, int((y1-WORD_BOX[1])/step)+2)):
            y = WORD_BOX[1]+(sy+.5)*step
            for sx in range(max(0, int((x0-WORD_BOX[0])/step)), min(WW*SUB, int((x1-WORD_BOX[0])/step)+2)):
                x = WORD_BOX[0]+(sx+.5)*step
                if inside(x, y) and (cut is None or cut[0] <= x <= cut[2] and cut[1] <= y <= cut[3]):
                    marked.add((sx, sy))

    def segment(a, b, cut):
        vx, vy = b[0]-a[0], b[1]-a[1]
        n = vx*vx+vy*vy
        if not n:
            return
        paint(min(a[0], b[0])-r, min(a[1], b[1])-r, max(a[0], b[0])+r, max(a[1], b[1])+r,
              lambda x, y: 0 <= (x-a[0])*vx+(y-a[1])*vy <= n and ((x-a[0])*vy-(y-a[1])*vx)**2 <= r*r*n, cut)

    cut = (CUT[0]+ORIGIN[0], CUT[1]+ORIGIN[1], CUT[2]+ORIGIN[0], CUT[3]+ORIGIN[1])
    for d, limit in [(d, None) for d in LETTERS]+[(ARMS, cut)]:
        for line in paths(d):
            p = [(x+ORIGIN[0], y+ORIGIN[1]) for x, y in line]
            for a, b in zip(p, p[1:]):
                segment(a, b, limit)
            joints = p[1:-1]+(p[:1] if p[0] == p[-1] else [])
            for j in joints:                       # no notches between the pieces of a curve
                paint(j[0]-r, j[1]-r, j[0]+r, j[1]+r, lambda x, y, j=j: (x-j[0])**2+(y-j[1])**2 <= r*r, limit)
    count = [[0]*WW for _ in range(WH)]
    for sx, sy in marked:
        count[sy//SUB][sx//SUB] += 1
    return [[TEXT if n >= SUB*SUB*.5 else None for n in row] for row in count]


def colour(c, bg=False):
    return f"\x1b[{49 if bg else 39}m" if c is None or c == TEXT else f"\x1b[{48 if bg else 38};2;{c[0]};{c[1]};{c[2]}m"


def halves(top, bottom):
    """One row of text for two rows of pixels."""
    out, fg, bg = [], None, None
    for t, b in zip(top, bottom):
        if t is None and b is None:
            ch, f, g = " ", fg, None
        elif t == b:
            ch, f, g = "\u2588", t, None
        elif t is None:
            ch, f, g = "\u2584", b, None
        else:
            ch, f, g = "\u2580", t, b
        if f != fg:
            out.append(colour(f))
            fg = f
        if g != bg:
            out.append(colour(g, True))
            bg = g
        out.append(ch)
    return "".join(out)+("\x1b[0m" if fg is not None or bg is not None else "")


def frame(word, facts, phase=None, height=1.0, width=1.0, sparks=()):
    """The ROWS lines of the start screen. width: share of the word that is drawn already."""
    fire = flame(phase, height)
    for x, y, c in sparks:
        if 0 <= y < FH and 0 <= x < FW and fire[y][x] is None:
            fire[y][x] = c
    shown = int(WW*width+.5)
    lines = []
    for i in range(ROWS):
        right = ""
        if i < WH//2:
            right = halves(word[2*i][:shown], word[2*i+1][:shown])
        elif 0 <= i-INFO_ROW < len(facts):
            right = facts[i-INFO_ROW]
        lines.append(" "*MARGIN+halves(fire[2*i], fire[2*i+1])+" "*GAP+right)
    return lines


def clip(text, n=WW-12):
    return text if len(text) <= n else text[:n-1]+"\u2026"


def row(label, value):
    return f"{colour(ORANGE)}{label:<10}\x1b[0m{clip(value)}"


def heading(name, detail):
    name = clip(name, 24)
    detail = clip(detail, WW-len(name)-2)
    return f"\x1b[1m{colour(YELLOW)}{name}\x1b[0m  {detail}"


def badge():
    """The stage and version, set off as a label."""
    return (f"\x1b[1m{colour(ORANGE, True)}{colour((20, 20, 20))} {STAGE.upper()} {NUMBER} \x1b[0m"
            "  early version, expect rough edges")


def read(facts):
    """What the server said while starting: card, memory and experts."""
    out = {}
    for line in facts:
        if m := re.search(r"^(.*?), loaded in [0-9.]+ s, ([0-9.]+) GB on the GPU", line):
            out["GPU"] = f"{m[1].replace('AMD ', '')} \u00b7 {float(m[2]):.1f} GB in use"
        if m := re.search(r"experts: (\d+) of (\d+) in VRAM", line):
            out["experts"] = f"{int(m[1]):,} of {int(m[2]):,} in VRAM"
    return out


def fits(size=None):
    size = size or shutil.get_terminal_size((0, 0))
    return size.columns > WIDTH and size.lines > ROWS+2


class Splash:
    """start() before the model loads, done() or fail() afterwards. The animation costs no waiting time."""

    def __init__(self, out, name, detail, context, animate=True):
        self.out, self.name, self.detail, self.context = out, name, detail, context
        self.animate = animate and not os.getenv("STOKER_NO_ANIMATION")
        self.stop, self.thread, self.drawn, self.t = threading.Event(), None, False, time.time()

    def draw(self, lines):
        up = f"\x1b[{len(lines)}F" if self.drawn else "\n"
        self.out.write(up+"".join(f"\x1b[2K{line}\n" for line in lines))
        self.out.flush()
        self.drawn = True

    def facts(self, more):
        return [badge(), heading(self.name, self.detail), row("context", f"{self.context:,} tokens")]+more

    def start(self):
        self.t = time.time()
        if not self.animate:
            self.out.write(f"loading {self.name} with {self.context} tokens of context ...")
            self.out.flush()
            return
        self.word = wordmark()
        self.out.write("\x1b[?25l\x1b[?7l")        # no cursor, no wrapping while drawing over
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        sparks, seed = [], 7
        while True:
            t = time.time()-self.t
            seed = (seed*1103515245+12345) & 0x7fffffff
            if t > .5 and seed % 4 == 0 and len(sparks) < 4:
                sparks.append([FW//2+seed//16 % 6-1, FH//3+seed//256 % 4, YELLOW if seed & 512 else ORANGE])
            sparks = [[x+((seed >> (i+9)) % 3-1 if seed % 3 == 0 else 0), y-1, c] for i, (x, y, c) in enumerate(sparks) if y > 0]
            spin = "|/-\\"[int(t*8) % 4]
            grow = min(1.0, t/.45)
            self.draw(frame(self.word, self.facts([row("", f"{spin} loading the model  {t:4.1f} s")]), phase=t*7,
                            height=grow*(2-grow), width=min(1.0, max(0.0, (t-.15)/.6)), sparks=sparks))
            if self.stop.wait(.06):
                return

    def end(self):
        if self.thread:
            self.stop.set()
            self.thread.join()
            self.thread = None

    def done(self, server_lines, images=False, engine="stoker"):
        seconds = time.time()-self.t
        self.end()
        if not self.animate:
            self.out.write("\r\x1b[K")
            self.word = wordmark()
        known = read(server_lines)
        more = [row("engine", "Stoker \u00b7 Vulkan" if engine == "stoker" else engine)]
        more += [row(k, v) for k, v in known.items()]
        if images:
            more.append(row("images", "on"))
        more.append(row("ready", f"in {seconds:.1f} s"))
        self.draw(frame(self.word, self.facts(more)))
        self.out.write("\x1b[?7h\x1b[?25h\n" if self.animate else "\n")
        self.out.flush()

    def fail(self):
        running = bool(self.thread)
        self.end()
        if running:
            self.draw(frame(self.word, self.facts([])))
            self.out.write("\x1b[?7h\x1b[?25h")
        else:
            self.out.write("\r\x1b[K")
        self.out.flush()


def demo(seconds=4.0):
    splash = Splash(sys.stdout, "qwen4", "Qwen4-35B-A3B \u00b7 GSQ-RCO IQ3_XXS", 131072)
    splash.start()
    try:
        time.sleep(seconds)
    except BaseException:
        splash.fail()
        raise
    splash.done(["experts: 5116 of 10496 in VRAM (6.03 GB), 6.53 GB in system RAM",
                 "AMD Radeon RX 7800 XT, loaded in 11.9 s, 11.60 GB on the GPU"], images=True)
    print("(demo: no model was loaded)")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.system("")                                  # switches the colour codes of the console on
    sys.stdout.reconfigure(encoding="utf8")
    if not sys.stdout.isatty() or not fits():
        sys.exit(f"needs a terminal of at least {WIDTH+1} x {ROWS+3} characters")
    demo(float(sys.argv[1]) if len(sys.argv) > 1 else 4.0)
