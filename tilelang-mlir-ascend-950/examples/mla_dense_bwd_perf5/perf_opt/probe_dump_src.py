"""Dump generated device source + sync-op histogram of one kernel factory."""
import importlib.util, sys, re, collections
from pathlib import Path

PKG = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("cand", PKG / "_bwd_kernel.py")
m = importlib.util.module_from_spec(spec); sys.modules["cand"] = m; spec.loader.exec_module(m)

batch, heads, dqk, dv, sq, skv = (int(x) for x in sys.argv[1:7])
scale = dqk ** -0.5
k = m._bwd_kernel(batch, heads, dqk, dv, sq, skv, True, scale, "bfloat16")
src = k.get_kernel_source()
out = PKG / "profiles" / (sys.argv[7] if len(sys.argv) > 7 else "dump") 
out.parent.mkdir(parents=True, exist_ok=True)
(out.with_suffix(".cpp")).write_text(src)
print("lines", len(src.splitlines()), "->", out.with_suffix(".cpp"))
for tok in ["asc_sync_wait", "asc_sync_set", "set_atomic", "set_atomic_none",
            "asc_copy_l12l0a_transpose", "dual_copy", "fixpipe", "pipe_barrier",
            "asc_sync_block_set", "asc_sync_block_wait", "dcci", "cmo"]:
    print(f"  {tok:32s} {len(re.findall(tok, src))}")
ops = collections.Counter(re.findall(r"\b(asc_[a-z0-9_]+)\b", src))
print("--- top asc_* ops ---")
for name, c in ops.most_common(30):
    print(f"  {name:36s} {c}")
