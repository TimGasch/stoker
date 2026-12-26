"""Build script: compiles shaders (glslc from the Vulkan SDK) and C++ (MSVC) incrementally. Standard library only.

  python build.py            build everything
  python build.py -j 3       limit parallel jobs (default 3)
"""
import argparse, concurrent.futures as cf, glob, json, os, re, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(ROOT, os.environ.get("RX_BUILD", "build"));   # RX_BUILD=build_dev keeps a running benchmark untouched
OBJ = os.path.join(B, "obj"); SPV = os.path.join(B, "shaders")
SDK = os.environ.get("VULKAN_SDK") or sys.exit("VULKAN_SDK is not set")
LIBSRC = sorted(glob.glob(os.path.join(ROOT, "src", "*.cpp")))
PROGRAMS = sorted(glob.glob(os.path.join(ROOT, "tools", "*.cpp"))+glob.glob(os.path.join(ROOT, "tests", "*.cpp")))
CFLAGS = "/nologo /c /std:c++20 /O2 /EHsc /MD /W4 /permissive- /arch:AVX2 /Zc:__cplusplus /utf-8".split()

def msvc_env():
    # Only what the compiler needs, outside the project folder: the full environment can contain private data and must never be shipped.
    keep = ("path", "include", "lib", "libpath")
    cache = os.path.join(tempfile.gettempdir(), "stoker_msvc_env.json")
    if os.path.exists(cache): return {k: v for k, v in os.environ.items() if k.lower() not in keep} | json.load(open(cache))
    vw = os.path.join(os.environ["ProgramFiles(x86)"], "Microsoft Visual Studio", "Installer", "vswhere.exe")
    vs = subprocess.run([vw, "-latest", "-products", "*", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
    out = subprocess.run(f'"{vs}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul && set', shell=True, capture_output=True, text=True).stdout
    env = dict(l.split("=", 1) for l in out.splitlines() if "=" in l); json.dump({k: v for k, v in env.items() if k.lower() in keep}, open(cache, "w")); return env

def newer(src, dst): return not os.path.exists(dst) or any(os.path.getmtime(s) > os.path.getmtime(dst) for s in src)

def variants(path):
    """A shader may list variants: '//! name -DFOO=1' gives one .spv per line; without such lines one .spv with the file name."""
    v = re.findall(r"^//! (\S+)(.*)$", open(path, encoding="utf8").read(), re.M)
    return [(n, a.split()) for n, a in v] or [(os.path.basename(path)[:-5], [])]

def run(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, errors="replace"); return r.returncode, (r.stdout+r.stderr).strip()

def main():
    a = argparse.ArgumentParser(); a.add_argument("-j", type=int, default=3); a = a.parse_args()
    for d in (OBJ, SPV): os.makedirs(d, exist_ok=True)
    env = msvc_env(); glslc = os.path.join(SDK, "Bin", "glslc.exe"); jobs = []
    incs = glob.glob(os.path.join(ROOT, "shaders", "*.glsl"))
    for s in sorted(glob.glob(os.path.join(ROOT, "shaders", "*.comp"))):
        for n, d in variants(s):
            o = os.path.join(SPV, n+".spv")
            if newer([s]+incs, o): jobs.append((n+".spv", [glslc, "--target-env=vulkan1.4", "-O", *d, s, "-o", o], None))
    hdr = glob.glob(os.path.join(ROOT, "src", "*.hpp")); objs = {}
    for c in LIBSRC+PROGRAMS:
        o = os.path.join(OBJ, os.path.basename(c)[:-4]+".obj"); objs[c] = o
        if newer([c]+hdr, o): jobs.append((os.path.basename(c), ["cl", *CFLAGS, "/I", os.path.join(SDK, "Include"), "/I", os.path.join(ROOT, "src"), c, "/Fo"+o], env))
    os.environ["PATH"] = env["PATH"] if "PATH" in env else env.get("Path", os.environ["PATH"])
    bad = 0
    with cf.ThreadPoolExecutor(a.j) as ex:
        for (n, *_), (rc, out) in zip(jobs, ex.map(lambda j: run(j[1], j[2]), jobs)):
            txt = "\n".join(l for l in out.splitlines() if l.strip() != n)
            print(("FAIL " if rc else "ok   ")+n+("\n"+txt if txt else "")); bad += rc != 0
    if bad: sys.exit(f"{bad} failed")
    lib = [objs[c] for c in LIBSRC]
    for p in PROGRAMS:
        e = os.path.join(B, os.path.basename(p)[:-4]+".exe")
        if newer(lib+[objs[p]], e):
            rc, out = run(["link", "/nologo", "/OUT:"+e, objs[p], *lib, "ws2_32.lib"], env); print(("FAIL " if rc else "link ")+os.path.basename(e)+("\n"+out if out else "")); bad += rc != 0
    sys.exit(1 if bad else 0)
main()
