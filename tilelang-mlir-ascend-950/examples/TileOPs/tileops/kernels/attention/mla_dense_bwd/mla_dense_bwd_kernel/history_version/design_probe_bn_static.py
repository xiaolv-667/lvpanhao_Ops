"""Probe (static): L0 buffer census of the production `_bwd_kernel` body.

Compiles the pinned baseline (`perf_opt/_bwd_kernel.py`, sha 83f4be75) for a
tiny geometry and censuses the generated device source: every L0A/L0B/L0C
declaration with its byte size, so the L0B table in the probe report is read
off the compiler output instead of being re-derived by hand.

Run: /workspace/venv-ascend950/bin/python design_probe_bn_static.py
"""
import hashlib
import importlib.util
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(os.path.dirname(HERE), "perf_opt", "_bwd_kernel.py")
BASE_SHA = "83f4be757e013b6fe9d36e82f027bb34020990a278aff45cb4e675720673480d"


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    got = sha256(BASE)
    print(f"[static] baseline {BASE}\n[static] sha256 {got}")
    assert got == BASE_SHA, f"baseline sha drifted: {got} != {BASE_SHA}"
    mod = load(BASE, "probe_static_base")
    print(f"[static] _BN={mod._BN} _BM={mod._BM} _HN={mod._HN}", flush=True)
    t0 = time.perf_counter()
    kern = mod._launch(1, 1, 192, 128, 128, 128, True, 192 ** -0.5, "bfloat16")
    print(f"[static] compile {time.perf_counter() - t0:.1f} s", flush=True)
    src = kern.get_kernel_source()
    print(f"[static] device source {len(src)} B / {len(src.splitlines())} lines", flush=True)
    out = os.path.join(HERE, "design_probe_bn_static_src.cce")
    with open(out, "w") as fh:
        fh.write(src)
    print(f"[static] written {out}")
    # census: every buffer declaration mentioning an L0 scope
    pats = [
        ("l0a", re.compile(r"^.*\b(l0a|L0A)\b.*$", re.M)),
        ("l0b", re.compile(r"^.*\b(l0b|L0B)\b.*$", re.M)),
        ("l0c", re.compile(r"^.*\b(l0c|L0C)\b.*$", re.M)),
        ("alloc", re.compile(r"^.*(asc_alloc|__ca__|__cb__|__cc__|__cc__|alloc_buffer).*$", re.M)),
    ]
    for name, pat in pats:
        hits = pat.findall(src)
        lines = [ln for ln in src.splitlines() if pat.match(ln)]
        print(f"[static] {name}: {len(lines)} line(s)")
        for ln in lines[:40]:
            print("    " + ln.strip()[:160])


if __name__ == "__main__":
    sys.exit(main())
