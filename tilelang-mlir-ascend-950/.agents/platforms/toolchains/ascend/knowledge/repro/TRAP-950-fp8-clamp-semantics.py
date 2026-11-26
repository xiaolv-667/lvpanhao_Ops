"""TRAP-950-fp8-clamp-semantics -- repro.

First verified: TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579 (dav-3510), 2026-11-26;
origin_task paged_cache_write-PagedKVCacheWriteFwdOp-20261126T122450Z (Stage 4 round 3).
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa

Claim: the backend's f32->e4m3 conversion (``__asc_cvt_float2_to_fp8x2(..., __ASC_SATFINITE,
__ASC_E4M3)``) maps finite overflow **and** +-inf to NaN (0x7F), and a ``min``/``max`` chain maps
NaN to +-448 because ``vmin``/``vmax`` return the non-NaN operand.  Neither reproduces torch's
``clamp(-448, 448) -> e4m3`` byte for the operator contract; only the torch-semantics ``T.clamp``
does (``T.isnan`` + select is exact too but 1.9x slower on a real conversion pass).

One tiny kernel (1 row x 16 columns, f32 -> e4m3) converts a vector of adversarial values with four
different pre-cast forms and asserts the e4m3 byte of each:

    none      x                              -> +-1000/+-inf -> 0x7F (NaN!)  WRONG
    minmax    max(min(x, 448), -448)          -> NaN -> 0x7E (+448)           WRONG
    minmax2   min(max(x, -448), 448)          -> NaN -> 0xFE (-448)           WRONG
    clamp     T.clamp(x, -448, 448)           -> both cases exact              right

    python repro/TRAP-950-fp8-clamp-semantics.py

Run it with the task platform's execution context (device python, task directory as cwd).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tilelang  # noqa: E402
import tilelang.ascend.language as T  # noqa: E402
import torch  # noqa: E402
import torch_npu  # noqa: F401,E402

FP8 = "float8_e4m3fn"
MAX = 448.0
VALUES = [1000.0, -1000.0, 448.0, -448.0, 1.2, -1.2, float("nan"),
          float("inf"), float("-inf"), 0.0, -0.0, 1.0, -1.0, 0.5, 7.0, -7.0]
N = len(VALUES)


def build(mode):
    @T.macro
    def convert(x, n):
        for c in T.Parallel(n):
            if mode == "none":
                x[c] = x[c]
            elif mode == "minmax":
                x[c] = T.max(T.min(x[c], MAX), -MAX)
            elif mode == "minmax2":
                x[c] = T.min(T.max(x[c], -MAX), MAX)
            else:
                x[c] = T.clamp(x[c], -MAX, MAX)

    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), FP8)) -> None:
        with T.Kernel(1) as bx:
            x_ub = T.alloc_shared((N,), "float32")
            y_ub = T.alloc_shared((N,), FP8)
            T.copy(X[0:N], x_ub[0:N])
            with T.SimtVF(threads=32):
                convert(x_ub, N)
                for c in T.Parallel(N):
                    y_ub[c] = T.cast(x_ub[c], FP8)
            T.copy(y_ub[0:N], Y[0:N])

    return tilelang.compile(kernel, target="ascend", out_idx=[])


def main():
    x = torch.tensor(VALUES, dtype=torch.float32).npu()
    ref = torch.tensor(VALUES, dtype=torch.float32).clamp(-MAX, MAX).to(torch.float8_e4m3fn)
    ref_bytes = ref.view(torch.uint8).tolist()
    print(f"{'input':>9s} {'torch clamp':>11s} " + " ".join(f"{m:>8s}" for m in
                                                            ("none", "minmax", "minmax2", "clamp")))
    out = {}
    for mode in ("none", "minmax", "minmax2", "clamp"):
        y = torch.zeros(N, dtype=torch.float8_e4m3fn).npu()
        build(mode)(x, y)
        torch.npu.synchronize()
        out[mode] = y.cpu().view(torch.uint8).tolist()
    for i, val in enumerate(VALUES):
        cells = " ".join(f"{out[m][i]:8d}" for m in ("none", "minmax", "minmax2", "clamp"))
        mark = "" if all(out[m][i] == ref_bytes[i] for m in out) else "   <-- differs"
        print(f"{val:9.1f} {ref_bytes[i]:11d} {cells}{mark}")
    ok_clamp = out["clamp"] == ref_bytes
    bad_minmax = [m for m in ("minmax", "minmax2") if out[m] != ref_bytes]
    print(f"RESULT clamp={'exact' if ok_clamp else 'MISMATCH'} "
          f"minmax_wrong={bad_minmax} none={'exact' if out['none'] == ref_bytes else 'MISMATCH'}")
    print("NOTE  no clamp at all is wrong too: __ASC_SATFINITE maps finite overflow AND +-inf to "
          "NaN (127), so the cast itself is the reason the clamp has to stay in front of it.")
    return 0 if ok_clamp and bad_minmax else 1


if __name__ == "__main__":
    sys.exit(main())
