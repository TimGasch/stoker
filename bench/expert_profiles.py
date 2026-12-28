"""Do different kinds of work use different experts?

    python bench/expert_profiles.py gen    qwen4|flash    # greedy answers for every task
    python bench/expert_profiles.py count  qwen4|flash    # expert use counts per category and half
    python bench/expert_profiles.py report qwen4|flash    # overlap and VRAM hit rates, no GPU needed

Run from the repository root after `python build.py`. Every category has two halves (A, B) with
different tasks. A profile is built from half A and tested on half B, so that the difference
between two halves of one category is the noise floor. Counts come from build/rxrun.exe
(RX_USAGE_OUT): prompt and prompt + answer are read in passes of 512 tokens; a one-token run is
subtracted, it holds what the warm-up of rxrun adds. Results: results/profiles/<model>/.
"""
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from gguf_info import info  # noqa: E402
from models import COORD, registry  # noqa: E402

EXE = ROOT / "build/stoker.exe"
RUN = ROOT / "build/rxrun.exe"
END = {248044, 248046}


def local(name, default):
    """The file registered under this name (stoker add), else the default below models/."""
    e = registry().get(name)
    return e["files"][0] if e else default


MODELS = {
    "qwen4": {"path": local("qwen4", "models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
              "family": "qwen4exp", "usage": "results/qwen4/usage_calib.txt", "kv": "16", "gen": 300},
    "flash": {"path": "models/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf",
              "family": "qwen38", "usage": "results/flash/usage_calib.txt", "kv": "4", "gen": 250},
}
CATS = ["coding", "chat", "research", "tools", "terminal"]
CTX = 8192


def source(name, first, lines):
    text = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return "\n".join(text[first:first + lines])


def user(text, system=None):
    m = [{"role": "system", "content": system}] if system else []
    return {"messages": m + [{"role": "user", "content": text}]}


def coding():
    ask = [("Explain what this code does and point out bugs.", "src/sampler.cpp", 0, 60),
           ("Refactor this so that it is easier to test. Return the code.", "tools/attachments.py", 0, 70),
           ("Write unit tests for these functions.", "tools/models.py", 40, 80),
           ("Which edge cases does this miss? Fix them.", "src/json.cpp", 0, 50),
           (None, "Write a Python class for an LRU cache with a time-to-live per entry, with type hints.", 0, 0),
           (None, "Schreibe eine C++-Funktion, die eine CSV-Zeile mit Anführungszeichen in Felder zerlegt.", 0, 0),
           ("Add docstrings and type hints. Return the whole code.", "tools/chat.py", 30, 70),
           ("Where could this leak memory or handles? Show a fix.", "src/diskread.cpp", 0, 60),
           ("Rewrite this loop-heavy part more clearly.", "bench/suite.py", 40, 60),
           ("Explain the data structures used here.", "src/tokenizer.cpp", 50, 50),
           (None, "Write a SQL query and schema for the top 3 customers per month by revenue, then explain the window function.", 0, 0),
           (None, "Implement Dijkstra's algorithm in Rust with a binary heap and a small test.", 0, 0)]
    return [user(f"{a}\n\n```\n{source(f, s, n)}\n```") if a else user(f) for a, f, s, n in ask]


def chat():
    texts = [
        "Hey, ich hatte heute einen ziemlich anstrengenden Tag. Erzähl mir irgendwas, das mich ablenkt.",
        "Was würdest du heute Abend kochen, wenn nur Eier, Reis, eine Paprika und Käse da sind?",
        "I can't decide whether to get a cat or a dog. I live in a small flat. What do you think?",
        "Mein bester Freund zieht weit weg. Wie bleibt man in Kontakt, ohne dass es gezwungen wirkt?",
        "Tell me a joke, and then explain why it is funny.",
        "Ich will am Wochenende mal raus, aber nicht weit fahren. Hast du Ideen?",
        "Guten Morgen! Ich bin noch total müde. Wie komme ich besser in den Tag?",
        "What's a good film for a rainy Sunday? I liked quiet, slightly funny ones lately.",
        "Meine Nachbarn sind abends ziemlich laut. Wie spreche ich das nett an?",
        "I started running last week and my legs hate me. Any encouragement?",
        "Hilf mir, eine Geburtstagsnachricht für meine Oma zu schreiben, die 80 wird.",
        "Do you have a favourite season? Make a case for autumn either way.",
    ]
    return [user(t) for t in texts]


def research():
    texts = [
        "Compare the causes of the fall of the Western Roman Empire as argued by different schools of historians.",
        "Fasse den Forschungsstand zu Schlaf und Gedächtniskonsolidierung zusammen und nenne offene Fragen.",
        "What are the main mechanisms of antibiotic resistance, and which strategies against it are being studied?",
        "Vergleiche Kernspaltung und Kernfusion nach Stand der Technik, Kosten und Risiken.",
        "Explain how central bank interest rates affect inflation and where economists disagree.",
        "Wie entstehen Monsunwinde, und wie verändert der Klimawandel sie voraussichtlich?",
        "Summarise the evidence on remote work and productivity, including limits of the studies.",
        "Erkläre den Unterschied zwischen den wichtigsten Theorien zum Ursprung des Lebens.",
        "How did the printing press change European politics and religion? Give concrete examples.",
        "Was weiß man über die Wirkung von Mikroplastik auf den Menschen und was nicht?",
        "Compare the health effects of different kinds of physical exercise according to current research.",
        "Stelle die Argumente für und gegen ein bedingungsloses Grundeinkommen mit Studienlage gegenüber.",
    ]
    return [user(t) for t in texts]


def fn(name, about, **args):
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in args.items()},
        "required": list(args)}}}


TOOLS = [fn("read_file", "Read a file from the project.", path="file path"),
         fn("search", "Search the project for a regular expression.", pattern="regex", glob="file filter"),
         fn("run_command", "Run a shell command.", command="command line"),
         fn("edit_file", "Replace text in a file.", path="file path", old="text to replace", new="new text"),
         fn("get_weather", "Current weather for a city.", city="city name"),
         fn("calendar_add", "Add a calendar entry.", title="title", start="ISO time", end="ISO time"),
         fn("send_message", "Send a message to a contact.", to="contact", text="message"),
         fn("query_db", "Run a read-only SQL query.", sql="query")]


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}


def result(data):
    return {"role": "tool", "content": data if isinstance(data, str) else json.dumps(data)}


def tools():
    def turn(task, *steps):
        return {"messages": [{"role": "system", "content": "You are an agent. Use the tools. Call one tool at a time."},
                             {"role": "user", "content": task}, *steps], "tools": TOOLS}
    return [
        turn("Find where the server port is configured and change it to 9000."),
        turn("Find where the server port is configured and change it to 9000.", call("search", pattern="port", glob="*.py"),
             result("tools/chat.py:41: def free_port():\ntools/models.py:511: c += ['--port', str(port)]\nsrc/server.py:12: PORT = 8080")),
        turn("Wie ist das Wetter in Hamburg und Berlin? Trag den wärmeren Ort für Samstag 10 Uhr als Ausflug ein."),
        turn("Wie ist das Wetter in Hamburg und Berlin? Trag den wärmeren Ort für Samstag 10 Uhr als Ausflug ein.",
             call("get_weather", city="Hamburg"), result({"temp_c": 4, "sky": "rain"}),
             call("get_weather", city="Berlin"), result({"temp_c": 7, "sky": "cloudy"})),
        turn("Which five products sold best last month?"),
        turn("Which five products sold best last month?", call("query_db", sql="SELECT name FROM sqlite_master WHERE type='table'"),
             result([{"name": "orders"}, {"name": "order_items"}, {"name": "products"}])),
        turn("The tests fail. Find out why."),
        turn("The tests fail. Find out why.", call("run_command", command="python -m pytest -q"),
             result("F..\nE   KeyError: 'kv_bits'\ntools/models.py:498: KeyError\n1 failed, 2 passed in 0.41s"),
             call("read_file", path="tools/models.py"), result(source("tools/models.py", 470, 50))),
        turn("Schick Anna eine kurze Nachricht, dass das Treffen auf 15 Uhr verschoben ist, und ändere den Kalender."),
        turn("Count the lines of all C++ files and tell me the three largest.", call("run_command", command="wc -l src/*.cpp"),
             result("  412 src/chat.cpp\n  258 src/experts.cpp\n  330 src/model.cpp\n  486 src/qwen4.cpp\n  180 src/vk.cpp")),
        turn("Rename the function `usage` to `use_counts` everywhere.", call("search", pattern="usage\\(", glob="src/*"),
             result("src/experts.cpp:161: std::string Experts::usage() const\nsrc/lm.hpp:56: virtual std::string usage() const\nsrc/qwen4.cpp:470: std::string Qwen4::usage() const")),
        turn("Check how much free disk space there is and list the biggest model files."),
        turn("Add a --version flag to the command line tool."),
        turn("Add a --version flag to the command line tool.", call("search", pattern="argv", glob="tools/*.py"),
             result("tools/chat.py:402: def main(argv):\ntools/models.py:540: def main(argv):")),
        turn("Lies die Datei notes.txt und trage alle Termine daraus in den Kalender ein."),
        turn("Lies die Datei notes.txt und trage alle Termine daraus in den Kalender ein.", call("read_file", path="notes.txt"),
             result("Zahnarzt 3.1. 9:00\nAuto TÜV 7.1. 14:30\nElternabend 12.1. 19:00 bis 21:00")),
        turn("Is it going to rain in London? If so, remind me to take an umbrella tomorrow at 8."),
        turn("Find all TODO comments and summarise them.", call("search", pattern="TODO", glob="**/*"), result("")),
        turn("How many users signed up per country this year?", call("query_db", sql="PRAGMA table_info(users)"),
             result([{"name": "id"}, {"name": "country"}, {"name": "created_at"}])),
        turn("Start the dev server and check that it answers."),
        turn("Start the dev server and check that it answers.", call("run_command", command="Start-Process python server.py"),
             result("started, pid 4411")),
        turn("Update the README title to 'Stoker Engine'.", call("read_file", path="README.md"), result(source("README.md", 0, 40))),
        turn("Sag mir, welche Dateien sich seit dem letzten Commit geändert haben."),
        turn("Delete nothing, but show me which build folders take the most space."),
    ]


def terminal():
    def log(name, first, lines):
        p = ROOT / name
        return "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[first:first + lines]) if p.exists() else ""
    system = "You are a terminal assistant on Windows. Answer with commands and short explanations."
    texts = [
        "PS C:\\proj> git status\nOn branch main\nYour branch is behind 'origin/main' by 3 commits.\nChanges not staged for commit:\n  modified: src/app.py\n\nHow do I update without losing my change?",
        "PS C:\\> python app.py\nTraceback (most recent call last):\n  File \"app.py\", line 3, in <module>\n    import numpy\nModuleNotFoundError: No module named 'numpy'\n\nFix this in a virtual environment.",
        "Zeig mir per PowerShell die zehn größten Dateien in einem Ordner inklusive Unterordner.",
        "PS C:\\> npm run build\nsh: 1: vite: not found\nnpm ERR! code 127\n\nWhat happened and what do I run?",
        f"Summarise this build log and tell me whether it succeeded:\n\n{log('build/fast3.log', 0, 60)}",
        "A process holds port 8080. Find it and stop it, safely.",
        "PS C:\\proj> git log --oneline -3\n9f1c2a1 wip\n77aa0de fix parser\n1b2c3d4 init\n\nSquash the top two commits.",
        "Write a one-liner that renames all .jpeg files to .jpg, with a dry run first.",
        "ssh: connect to host 192.168.0.20 port 22: Connection timed out\n\nWelche Schritte zur Fehlersuche?",
        "docker: Error response from daemon: driver failed programming external connectivity: Bind for 0.0.0.0:5432 failed: port is already allocated.",
        f"What do these lines measure?\n\n{log('build/repeat.log', 0, 20)}",
        "Erstelle eine geplante Aufgabe, die jede Nacht um 2 Uhr ein Backup-Skript ausführt.",
        "PS C:\\> ping example.com\nPing request could not find host example.com. Please check the name and try again.\n\nDiagnose DNS on Windows.",
        "How do I follow a growing log file in PowerShell and filter for 'ERROR'?",
        "error: failed to push some refs to 'origin'\nhint: Updates were rejected because the tip of your current branch is behind\n\nWas tun, ohne force?",
        "Set an environment variable permanently for my user and check it in a new shell.",
        f"Which step was slowest here?\n\n{log('build/cache_new.log', 0, 20)}",
        "Compress a folder to zip, excluding node_modules.",
        "Get-ChildItem : Access to the path 'C:\\Windows\\CSC' is denied.\n\nHow do I ignore such errors?",
        "Zeig mir die CPU- und RAM-Auslastung der fünf hungrigsten Prozesse.",
        "cl : Command line error D8021 : invalid numeric argument '/Wextra'\n\nWhat is wrong with my build script?",
        "How do I see which DLLs an exe loads?",
        "fatal: detected dubious ownership in repository at 'D:/proj'",
        "Vergleiche zwei Ordner und liste nur die Dateien auf, die sich unterscheiden.",
    ]
    return [user(t, system) for t in texts]


def tasks():
    """{category: (half A, half B)}; halves alternate, so both get the same kinds of task."""
    out = {}
    for cat, make in zip(CATS, [coding, chat, research, tools, terminal]):
        t = make()
        if cat in ("tools", "terminal"):
            out[cat] = (t[0::2], t[1::2])
        else:
            out[cat] = (t[:len(t) // 2], t[len(t) // 2:])
    return out


def folder(model):
    p = ROOT / "results/profiles" / model
    p.mkdir(parents=True, exist_ok=True)
    return p


def stoker(args, data):
    return subprocess.run([str(EXE), *args], input=data.encode("utf-8"), capture_output=True, check=True).stdout.decode("utf-8", "replace")


def prompt_ids(model, request):
    m = MODELS[model]
    text = stoker(["render", "-m", m["family"], "--no-think"], json.dumps(request))
    return [int(x) for x in stoker(["tokenize", "-m", m["path"]], text).split()]


def rxrun(model, prompts, gen, usage=None):
    m = MODELS[model]
    env = dict(os.environ, RX_EXPERT_USAGE=m["usage"], RX_KV=m["kv"])
    if usage:
        env["RX_USAGE_OUT"] = str(usage)
    data = "".join(" ".join(map(str, p)) + "\n" for p in prompts)
    r = subprocess.run([str(RUN), m["path"], str(CTX), str(gen), "512", "0"], input=data, capture_output=True, text=True, env=env)
    if r.returncode:
        sys.exit(f"rxrun failed ({r.returncode}):\n{r.stderr[-2000:]}")
    return [[int(x) for x in line.split()] for line in r.stdout.splitlines() if line.strip()]


def pause():
    time.sleep(float(os.environ.get("PAUSE", "20")))    # no temperature sensor here: let the card cool between runs


def gen(model):
    out = folder(model)
    for cat, halves in tasks().items():
        for half, reqs in zip("AB", halves):
            if (out / f"{cat}_{half}.json").exists():    # a stopped run continues where it was
                continue
            prompts = [prompt_ids(model, r) for r in reqs]
            t = time.time()
            answers = rxrun(model, prompts, MODELS[model]["gen"])
            assert len(answers) == len(prompts), "one answer per prompt expected"
            cut = [a[:next((i + 1 for i, x in enumerate(a) if x in END), len(a))] for a in answers]
            (out / f"{cat}_{half}.json").write_text(json.dumps({"prompts": prompts, "answers": cut}))
            print(f"{cat} {half}: {sum(map(len, prompts))} prompt, {sum(map(len, cut))} answer tokens, "
                  f"{sum(a[-1] in END for a in cut)} of {len(cut)} ended by themselves, {time.time() - t:.0f} s", flush=True)
            pause()


def count(model):
    out = folder(model)
    if not (out / "base.usage").exists():
        rxrun(model, [[248045]], 1, out / "base.usage")
    for cat in CATS:
        for half in "AB":
            d = json.loads((out / f"{cat}_{half}.json").read_text())
            for kind, seqs in (("read", d["prompts"]), ("all", [p + a for p, a in zip(d["prompts"], d["answers"])])):
                # rxrun warms up with the first token of the first prompt: all prompts start with the same one
                assert all(s[0] == 248045 for s in seqs)
                if (out / f"{cat}_{half}_{kind}.usage").exists():
                    continue
                rxrun(model, seqs, 1, out / f"{cat}_{half}_{kind}.usage")
                print(f"{cat} {half} {kind}: {sum(map(len, seqs))} tokens", flush=True)
                pause()


def expert_bytes(model):
    """Bytes of one expert in each layer, from the tensor headers."""
    # bytes and values per block, as in row_bytes() of src/gguf.cpp; gguf_info does not name type 42 (Q2_0)
    block = {"F16": (2, 1), "Q8_0": (34, 32), "Q5_0": (22, 32), "Q4_0": (18, 32), 42: (18, 64), "Q4_K": (144, 256),
             "IQ4_NL": (18, 32), "IQ3_S": (110, 256), "IQ3_XXS": (98, 256), "IQ2_S": (82, 256), "IQ2_XS": (74, 256),
             "IQ2_XXS": (66, 256), "IQ1_M": (56, 256), "IQ1_S": (50, 256)}
    path = Path(MODELS[model]["path"])
    path = path if path.is_absolute() else ROOT / path
    parts = sorted(path.parent.glob(path.name.split("-00001-of-")[0] + "-0*-of-*.gguf"))
    size = {}
    for p in parts:
        for name, dims, kind, _ in info(p)[1]:
            if "_exps." not in name or not name.startswith("blk."):
                continue
            n = 1
            for x in dims:
                n *= x
            b, per = block.get(kind, (0, 1))
            if not b:
                sys.exit(f"unknown tensor type {kind} of {name}")
            layer = int(name.split(".")[1])
            size[layer] = size.get(layer, 0) + n / per * b / dims[-1]
    return [size[k] for k in sorted(size)]


def load(path):
    return [[float(x) for x in line.split()] for line in path.read_text().splitlines() if line.strip()]


def report(model, vram_gb=None):
    out = folder(model)
    size = expert_bytes(model)[:{"qwen4": 40, "flash": 48}[model]]    # without the layer of the draft block
    nl, per = len(size), len(load(out / "base.usage")[0])
    base = load(out / "base.usage")

    def flat(rows):
        return [rows[l][e] for l in range(nl) for e in range(per)]

    b = flat(base)
    counts = {}
    for cat in CATS:
        for half in "AB":
            read = [max(0.0, x - y) for x, y in zip(flat(load(out / f"{cat}_{half}_read.usage")), b)]
            total = [max(0.0, x - y) for x, y in zip(flat(load(out / f"{cat}_{half}_all.usage")), b)]
            counts[cat, half] = {"all": total, "write": [max(0.0, x - y) for x, y in zip(total, read)]}
    bytes_of = [size[i // per] for i in range(nl * per)]
    all_bytes = sum(bytes_of)
    # what the engine holds in VRAM on the 16 GB card (logs: Qwen4 7456 of 10240 experts, Flash Next 5.59 GB)
    room = vram_gb * 1e9 if vram_gb else {"qwen4": all_bytes * 7456 / 10240, "flash": 5.59e9}[model]

    def vram(u):
        left, chosen = room, set()
        for i in sorted(range(nl * per), key=lambda i: (-u[i] / bytes_of[i], i % per)):
            if bytes_of[i] <= left:
                left -= bytes_of[i]
                chosen.add(i)
        return chosen

    def share(u):
        t = sum(u)
        return [x / t for x in u]

    print(f"\n=== {model}: {nl} layers x {per} experts, {all_bytes / 1e9:.1f} GB of experts, "
          f"{room / 1e9:.1f} GB ({100 * room / all_bytes:.0f} %) in VRAM ===")
    for kind in ("all", "write"):
        sel = {k: vram(v[kind]) for k, v in counts.items()}
        general = [sum(x) / len(CATS) for x in zip(*(share(counts[c, "A"][kind]) for c in CATS))]
        rest = {c: [sum(x) / (len(CATS) - 1) for x in zip(*(share(counts[o, "A"][kind]) for o in CATS if o != c))] for c in CATS}
        gsel, rsel = vram(general), {c: vram(v) for c, v in rest.items()}

        def hit(chosen, u):
            return 100 * sum(u[i] for i in chosen) / sum(u)

        label = "reading and writing" if kind == "all" else "writing only"
        print(f"\n--- {label} ---")
        print("uses counted (A / B): " + ", ".join(f"{c} {sum(counts[c, 'A'][kind]):.0f}/{sum(counts[c, 'B'][kind]):.0f}" for c in CATS))
        print("\nshare of the VRAM choice of half A (row) that half B (column) would also pick, %")
        print(f"{'':10}" + "".join(f"{c:>10}" for c in CATS))
        for r in CATS:
            print(f"{r:10}" + "".join(f"{100 * len(sel[r, 'A'] & sel[c, 'B']) / len(sel[r, 'A']):10.1f}" for c in CATS))
        print("\nuses of half B (column) found in VRAM, placement from half A (row), %")
        print(f"{'':10}" + "".join(f"{c:>10}" for c in CATS))
        for r in CATS:
            print(f"{r:10}" + "".join(f"{hit(sel[r, 'A'], counts[c, 'B'][kind]):10.1f}" for c in CATS))
        print(f"{'general':10}" + "".join(f"{hit(gsel, counts[c, 'B'][kind]):10.1f}" for c in CATS))
        print(f"{'others':10}" + "".join(f"{hit(rsel[c], counts[c, 'B'][kind]):10.1f}" for c in CATS))
        print(f"{'best':10}" + "".join(f"{hit(sel[c, 'B'], counts[c, 'B'][kind]):10.1f}" for c in CATS))
        own = sum(hit(sel[c, "A"], counts[c, "B"][kind]) for c in CATS) / len(CATS)
        gen_ = sum(hit(gsel, counts[c, "B"][kind]) for c in CATS) / len(CATS)
        oth = sum(hit(rsel[c], counts[c, "B"][kind]) for c in CATS) / len(CATS)
        print(f"\nmean hit rate: own profile {own:.1f} %, general profile {gen_:.1f} %, only other categories {oth:.1f} %")


def speed(model, gen_cap=200):
    """Writing speed on the held-out half B, one server per (kind, profile): own = counts of half A of the same
    kind, general = all five kinds mixed, current = the calibration file the engine ships with."""
    import urllib.request
    import chat
    try:
        sys.path.insert(0, str(COORD))
        import pc
        sensors = pc.Sensors()
    except ImportError:
        sensors = None
    out = folder(model)
    base = load(out / "base.usage")

    def half_a(cat):
        u = [[max(0.0, x - y) for x, y in zip(r, b)] for r, b in zip(load(out / f"{cat}_A_all.usage"), base)]
        total = sum(map(sum, u))
        return [[x / total for x in r] for r in u]

    def write(name, rows):
        (out / name).write_text("".join(" ".join(f"{x * 1e7:.1f}" for x in r) + "\n" for r in rows))
        return str(out / name)

    shares = {c: half_a(c) for c in CATS}
    general = write("general.profile", [[sum(x) / len(CATS) for x in zip(*r)] for r in zip(*shares.values())])
    m = MODELS[model]
    result = out / "speed.json"
    done = json.loads(result.read_text()) if result.exists() else {}
    kinds = ["own", "general", "current"]
    for i, cat in enumerate(CATS):
        for kind in kinds[i % 3:] + kinds[:i % 3]:    # turn the order, so that no profile always runs first
            if f"{cat}/{kind}" in done:
                continue
            usage = {"own": write(f"own_{cat}.profile", shares[cat]), "general": general, "current": m["usage"]}[kind]
            t = time.time()
            while sensors and time.time() - t < 120 and (sensors.read() or {}).get("memory", 0) > 76:
                time.sleep(2)
            port = chat.free_port()
            url = f"http://127.0.0.1:{port}"

            def ask(request, n):
                body = dict(request, temperature=0, max_tokens=n, chat_template_kwargs={"enable_thinking": False})
                q = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                r = json.load(urllib.request.urlopen(q, timeout=900))
                return r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"], r["timings"]["decode_tps"], r["timings"]["ttft_ms"]

            server = chat.Server([str(RUN.with_name("stoker.exe")), "serve", "-m", str(ROOT / m["path"]), "-c", str(CTX),
                                  "--kv-bits", m["kv"], "--drafts", "0", "--expert-usage", usage, "--port", str(port)], port)
            try:
                ask({"messages": [{"role": "user", "content": "Say OK."}]}, 16)
                done[f"{cat}/{kind}"] = [ask(r, gen_cap) for r in tasks()[cat][1]]
            finally:
                server.stop()
            result.write_text(json.dumps(done))
            r = done[f"{cat}/{kind}"]
            n = sum(x[1] - 1 for x in r if x[1] > 1)
            print(f"{cat:9} {kind:8} {n:5} tokens at {n / sum((x[1] - 1) / x[2] for x in r if x[1] > 1):.2f} t/s", flush=True)

    def tps(cat, kind):
        r = [x for x in done[f"{cat}/{kind}"] if x[1] > 1]
        return sum(x[1] - 1 for x in r) / sum((x[1] - 1) / x[2] for x in r)

    print(f"\n{'writing t/s':12}" + "".join(f"{k:>10}" for k in kinds))
    for cat in CATS:
        print(f"{cat:12}" + "".join(f"{tps(cat, k):10.2f}" for k in kinds))
    print(f"{'mean':12}" + "".join(f"{len(CATS) / sum(1 / tps(c, k) for c in CATS):10.2f}" for k in kinds))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("gen", "count", "report", "speed") or sys.argv[2] not in MODELS:
        sys.exit(__doc__)
    os.chdir(ROOT)
    if sys.argv[1] == "report":
        report(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        {"gen": gen, "count": count, "speed": speed}[sys.argv[1]](sys.argv[2])
