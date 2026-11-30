"""repro: PL-950-rope-whole-row-chunk -- RoPE 列 chunk = 整行 ⇒ 连续 GM 段 + 表 gather 减份

Entries backed by this file: PL-950-rope-whole-row-chunk, CONST-950-rope-stream-floor,
CONST-950-rope-table-gather-share-r6.
First verified: TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579 (dav-3510),
2026-11-27; origin_task rope-RoPEFwdOp-20261127T032454Z (Stage 4 round 6).

慢（before）：列 chunk 只覆盖部分 head（b2-2k fp32：8 head = 1024 元素 = 4 KB GM run），
于是同一张 cos/sin 表被**每个列 chunk 各 gather 一遍**（q 4 份 + k 1 份 = 5 份/行），
且每行 DMA 只发一条 4 KB burst（行跨度 16 KB）。

快（after）：列 chunk 取该张量的**整个行宽**（4096 元素 = 16 KB），
tile 的行跨度 == chunk 宽度 ⇒ tile 在 GM 上连续（4 行 = 一个 64 KB 区域、单 burst），
且表 gather 从 5 份降到 2 份（q 1 + k 1）。

本脚本把 b2-2k 的形态（q[4096,4096] fp32 + k[4096,1024] fp32、NeoX 旋转、随机 positions、
表 [8192,64] fp32）缩成两个只差 `chunk` 参数的 kernel，用任务平台的 msopprof
`Task Duration(us)`（launch-count 5 / warm-up 2，中位）对比，并断言整行形态更快 ≥2%。

    python PL-950-rope-whole-row-chunk.py          # 在任务目录下运行（需要 NPU + CANN 环境）

结论（950PR，2026-11-27，toolchain 7a52f2f1…）：chunk 1024 → 121.3 µs，整行 → 114.2 µs（−5.9%）。
纯拷贝（无表）地板两者都在 112.4 µs 附近 ⇒ 收益来自「表 gather 随 chunk 数线性」这一项，
单条 burst 长度只是并列条件（见 CONST-950-rope-table-gather-share-r6）。
"""

import csv
import glob
import functools
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

import tilelang
import tilelang.ascend.language as T

TOKENS, Q_HEADS, K_HEADS, DIM, ROT = 4096, 32, 8, 128, 128
MAXPOS, TAB_VEC, THREADS = 8192, 4, 256


@functools.lru_cache(maxsize=4)
def build(chunk_elems, bt=4, nsub=8, stages=3):
    half = ROT // 2
    hpc_q = chunk_elems // DIM
    hpc_k = min(hpc_q, K_HEADS)
    cols_q, cols_k = hpc_q * DIM, hpc_k * DIM
    nch_q, nch_k = Q_HEADS // hpc_q, K_HEADS // hpc_k
    step = bt * nsub
    tokens = T.dynamic("num_tokens")

    @T.macro
    def _side(X, Y, POS, COS, SIN, row_ub, cs_ub, sn_ub, x_ub, hpc, cols, rb, cb):
        c0 = cb * cols
        base = rb * step
        with T.SimtVF(threads=THREADS):
            for i in T.Parallel(step):
                r = T.min(base + i, tokens - 1)
                row_ub[i] = T.cast(T.max(0, T.min(T.cast(POS[r], "int64"), MAXPOS - 1)), "int32")
            for i, kk in T.Parallel(step, (ROT // 2) // TAB_VEC):
                for v in T.vectorized(TAB_VEC):
                    cs_ub[i, kk * TAB_VEC + v] = COS[row_ub[i], kk * TAB_VEC + v]
            for i, kk in T.Parallel(step, (ROT // 2) // TAB_VEC):
                for v in T.vectorized(TAB_VEC):
                    sn_ub[i, kk * TAB_VEC + v] = SIN[row_ub[i], kk * TAB_VEC + v]
        for s in T.Pipelined(nsub, num_stages=stages):
            row0 = base + s * bt
            nr = T.min(bt, tokens - row0)
            T.copy(X[row0:row0 + nr, c0:c0 + cols], x_ub[0:nr, 0:cols])
            with T.SimdVF():
                full = T.simd.pset(32)
                for i in T.serial(bt):
                    for ch in T.serial((ROT // 2) // 64):
                        cs = T.simd.vld(cs_ub[s * bt + i, ch * 64])
                        sn = T.simd.vld(sn_ub[s * bt + i, ch * 64])
                        for h in T.serial(hpc):
                            lo = h * DIM + ch * 64
                            hi = lo + ROT // 2
                            x_lo = T.simd.vld(x_ub[i, lo])
                            x_hi = T.simd.vld(x_ub[i, hi])
                            r_lo = T.simd.vsub(T.simd.vmul(x_lo, cs), T.simd.vmul(x_hi, sn))
                            r_hi = T.simd.vadd(T.simd.vmul(x_hi, cs), T.simd.vmul(x_lo, sn))
                            T.simd.vsts(x_ub[i, lo], r_lo)
                            T.simd.vsts(x_ub[i, hi], r_hi)
            T.copy(x_ub[0:nr, 0:cols], Y[row0:row0 + nr, c0:c0 + cols])

    @T.prim_func
    def main(
        positions: T.Tensor((tokens,), "int64"),
        query: T.Tensor((tokens, Q_HEADS * DIM), "float32"),
        key: T.Tensor((tokens, K_HEADS * DIM), "float32"),
        cos_table: T.Tensor((MAXPOS, ROT // 2), "float32"),
        sin_table: T.Tensor((MAXPOS, ROT // 2), "float32"),
        query_out: T.Tensor((tokens, Q_HEADS * DIM), "float32"),
        key_out: T.Tensor((tokens, K_HEADS * DIM), "float32"),
    ) -> None:
        nrb = T.ceildiv(tokens, step)
        with T.Kernel(nrb * (nch_q + nch_k)) as bx:
            x_ub = T.alloc_shared((bt, max(cols_q, cols_k)), "float32")
            cs_ub = T.alloc_shared((step, ROT // 2), "float32")
            sn_ub = T.alloc_shared((step, ROT // 2), "float32")
            row_ub = T.alloc_shared((step,), "int32")
            if bx < nrb * nch_q:
                _side(query, query_out, positions, cos_table, sin_table,
                      row_ub, cs_ub, sn_ub, x_ub, hpc_q, cols_q, bx // nch_q, bx % nch_q)
            else:
                t = bx - nrb * nch_q
                _side(key, key_out, positions, cos_table, sin_table,
                      row_ub, cs_ub, sn_ub, x_ub, hpc_k, cols_k, t // nch_k, t % nch_k)

    return tilelang.compile(main, target="ascend", out_idx=[5, 6])


CHILD = r'''
import sys, importlib.util, torch, torch_npu
spec = importlib.util.spec_from_file_location("rope_repro_mod", {path!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["rope_repro_mod"] = mod
spec.loader.exec_module(mod)
torch.npu.set_device(0)
fn = mod.build({chunk})
g = torch.Generator().manual_seed(0)
pos = torch.randint(0, mod.MAXPOS, (mod.TOKENS,), generator=g, dtype=torch.int64).npu()
q = torch.randn((mod.TOKENS, mod.Q_HEADS * mod.DIM), generator=g).npu()
k = torch.randn((mod.TOKENS, mod.K_HEADS * mod.DIM), generator=g).npu()
ang = torch.rand((mod.MAXPOS, mod.ROT // 2), generator=g) * 6.283185307179586
cos, sin = ang.cos().npu(), ang.sin().npu()
torch.npu.synchronize()
for _ in range({launches}):
    fn(pos, q, k, cos, sin)
torch.npu.synchronize()
'''


def measure(chunk, workdir, launch_count=5, warm_up=2):
    script = os.path.join(workdir, f"run_{chunk}.py")
    with open(script, "w") as f:
        f.write(CHILD.format(path=os.path.abspath(__file__),
                             chunk=chunk, launches=warm_up + launch_count))
    out = os.path.join(workdir, f"prof_{chunk}")
    os.makedirs(out, exist_ok=True)
    cmd = ["msopprof", f"--output={out}", f"--launch-count={launch_count}",
           f"--warm-up={warm_up}", "--aic-metrics=BasicInfo", "--kernel-name=main",
           sys.executable, script]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if res.returncode != 0:
        raise SystemExit(f"msopprof failed: {res.stdout[-1500:]}{res.stderr[-1500:]}")
    vals = []
    for path in glob.glob(os.path.join(out, "**", "OpBasicInfo*.csv"), recursive=True):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                raw = (r.get("Task Duration(us)") or "").strip()
                if raw:
                    vals.append(float(raw))
    if not vals:
        raise SystemExit("no OpBasicInfo rows")
    return statistics.median(vals)


if __name__ == "__main__":
    bytes_ = 2 * (TOKENS * Q_HEADS * DIM + TOKENS * K_HEADS * DIM) * 4
    work = tempfile.mkdtemp(prefix="rope_repro_", dir=os.environ.get("TMPDIR", "/tmp"))
    try:
        slow = measure(1024, work)     # 8 heads/chunk = 4 KB GM run, 5 table gathers / row
        fast = measure(4096, work)     # whole row = 16 KB contiguous tile, 2 table gathers / row
        print(f"chunk=1024 (4 KB run): {slow:.3f} us -> {bytes_ / slow / 1e6:.3f} TB/s")
        print(f"chunk=whole row  : {fast:.3f} us -> {bytes_ / fast / 1e6:.3f} TB/s")
        gain = (slow - fast) / slow
        print(f"gain = {gain * 100:+.1f}%")
        assert gain > 0.02, f"whole-row chunk did not win >=2% (got {gain * 100:.1f}%)"
        print("ASSERT ok: whole-row column chunk is >=2% faster on the b2-2k form")
    finally:
        shutil.rmtree(work, ignore_errors=True)
