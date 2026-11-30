"""RoPE-shaped streaming-floor probe (Stage 4 round 6, deliverable (1)).

Answers one question only: for RoPE's own access form on this part -- two
contiguous 2-D tensors ``q[tokens, cols_q]`` / ``k[tokens, cols_k]`` read once
and written once, tiles of ``bt`` rows x ``chunk`` columns, the same block
geometry the kernel uses -- what read+write bandwidth is physically available?

No table gather, no arithmetic: a pure ``T.copy`` GM->UB->GM chain, i.e. the
best case the operator's data movement could ever reach.

    python perf_opt/experiments/probe_stream.py --chunk 1024 --bt 4 --nsub 8
    python perf_opt/experiments/probe_stream.py --chunk 4096 --bt 4 --nsub 8 --stages 2

It wraps itself in one production-protocol msopprof window (10 launches,
5 warm-ups, median) and prints effective TB/s over the moved bytes.
"""

import argparse
import functools
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msprof_util import run_capture  # noqa: E402

import tilelang  # noqa: E402
import tilelang.ascend.language as T  # noqa: E402

_TORCH = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}


@functools.lru_cache(maxsize=32)
def build(rows_q, cols_q, rows_k, cols_k, chunk, bt, nsub, stages, dtype, read_only):
    step = bt * nsub
    tokens = T.dynamic("num_rows")
    ck = min(chunk, cols_k) if cols_k else chunk
    nchq = cols_q // chunk
    nchk = cols_k // ck if cols_k else 0

    @T.prim_func
    def main(
        q: T.Tensor((tokens, cols_q), dtype),  # type: ignore
        k: T.Tensor((tokens, cols_k), dtype),  # type: ignore
        qo: T.Tensor((tokens, cols_q), dtype),  # type: ignore
        ko: T.Tensor((tokens, cols_k), dtype),  # type: ignore
    ) -> None:
        nrb = T.ceildiv(tokens, step)
        with T.Kernel(nrb * (nchq + nchk)) as bx:
            x_ub = T.alloc_shared((bt, chunk), dtype)
            if bx < nrb * nchq:
                rb = bx // nchq
                cb = bx % nchq
                for s in T.Pipelined(nsub, num_stages=stages):
                    row0 = rb * step + s * bt
                    nr = T.min(bt, tokens - row0)
                    T.copy(q[row0:row0 + nr, cb * chunk:(cb + 1) * chunk], x_ub[0:nr, :])
                    if read_only:
                        T.copy(x_ub[0:1, 0:64], qo[row0:row0 + 1, cb * chunk:cb * chunk + 64])
                    else:
                        T.copy(x_ub[0:nr, :], qo[row0:row0 + nr, cb * chunk:(cb + 1) * chunk])
            else:
                t = bx - nrb * nchq
                rb = t // nchk
                cb = t % nchk
                for s in T.Pipelined(nsub, num_stages=stages):
                    row0 = rb * step + s * bt
                    nr = T.min(bt, tokens - row0)
                    T.copy(k[row0:row0 + nr, cb * ck:(cb + 1) * ck], x_ub[0:nr, 0:ck])
                    if read_only:
                        T.copy(x_ub[0:1, 0:64], ko[row0:row0 + 1, cb * ck:cb * ck + 64])
                    else:
                        T.copy(x_ub[0:nr, 0:ck], ko[row0:row0 + nr, cb * ck:(cb + 1) * ck])

    return tilelang.compile(main, target="ascend", out_idx=[2, 3])


CHILD = r'''
import importlib.util, sys, torch, torch_npu
torch.npu.set_device(0)
spec = importlib.util.spec_from_file_location("probe_mod", {path!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["probe_mod"] = mod
spec.loader.exec_module(mod)
a = {args!r}
fn = mod.build(*a["shape"])
q = torch.randn((a["rows_q"], a["cols_q"]), dtype=getattr(torch, a["dtype"])).npu()
k = torch.randn((a["rows_k"], a["cols_k"]), dtype=getattr(torch, a["dtype"])).npu()
torch.npu.synchronize()
for _ in range(a["nlaunch"]):
    fn(q, k)
torch.npu.synchronize()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-q", type=int, default=4096)
    ap.add_argument("--cols-q", type=int, default=4096)
    ap.add_argument("--rows-k", type=int, default=4096)
    ap.add_argument("--cols-k", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--bt", type=int, default=4)
    ap.add_argument("--nsub", type=int, default=8)
    ap.add_argument("--stages", type=int, default=3)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--read-only", action="store_true")
    ap.add_argument("--launch-count", type=int, default=10)
    ap.add_argument("--warm-up", type=int, default=5)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.cols_q % a.chunk or (a.cols_k and a.cols_k % min(a.chunk, a.cols_k)):
        raise SystemExit("cols must be a multiple of chunk")
    shape = (a.rows_q, a.cols_q, a.rows_k, a.cols_k, a.chunk, a.bt, a.nsub,
             a.stages, _TORCH[a.dtype], a.read_only)
    # compile once here so the capture window only launches
    build(*shape)

    nlaunch = a.warm_up + a.launch_count
    tmp = tempfile.mkdtemp(prefix="rope_probe_", dir=os.environ.get("TMPDIR", "/tmp"))
    script = os.path.join(tmp, "run.py")
    with open(script, "w") as f:
        f.write(CHILD.format(path=os.path.abspath(__file__), args=dict(
            shape=list(shape), rows_q=a.rows_q, cols_q=a.cols_q, rows_k=a.rows_k,
            cols_k=a.cols_k, dtype=a.dtype, nlaunch=nlaunch)))
    tag = a.tag or (f"stream_{a.dtype}_c{a.chunk}_bt{a.bt}_n{a.nsub}_s{a.stages}"
                    + ("_rd" if a.read_only else ""))
    perf_opt = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(perf_opt, "profiles", "probe", tag)
    res = run_capture(script, out_dir, metrics="BasicInfo",
                      launch_count=a.launch_count, warm_up=a.warm_up)

    itemsize = 4 if a.dtype == "float32" else 2
    if a.read_only:
        byts = (a.rows_q * a.cols_q + a.rows_k * a.cols_k) * itemsize
    else:
        byts = 2 * (a.rows_q * a.cols_q + a.rows_k * a.cols_k) * itemsize
    med = res["median_us"]
    eff = byts / (med * 1e-6) / 1e12
    out = {
        "probe": "rope-shaped stream (copy, no gather/arith)",
        "tag": tag, "shape": {
            "q": [a.rows_q, a.cols_q], "k": [a.rows_k, a.cols_k],
            "chunk": a.chunk, "bt": a.bt, "nsub": a.nsub, "stages": a.stages,
            "dtype": a.dtype, "read_only": a.read_only,
            "gm_run_bytes": a.chunk * itemsize,
            "blocks": ((a.rows_q + a.bt * a.nsub - 1) // (a.bt * a.nsub))
                      * (a.cols_q // a.chunk
                         + (a.cols_k // min(a.chunk, a.cols_k) if a.cols_k else 0)),
        },
        "bytes_mb": round(byts / 1e6, 2), "median_us": med,
        "samples": res["samples"], "eff_TBs": round(eff, 4),
    }
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
