"""TRAP-950-dualcopy-no-cast -- L0C->UB staging cannot narrow dtype.

First verified: TileLang ascend 0.1.15 / CANN 9.2.1, Ascend950PR_9579, 2026-11-30.
Origin: shared_expert_mlp-SharedExpertMLPFwdOp-20261130T060342Z (Stage 4 round 4;
the attempt to stage the down pass's L0C accumulator through UB so the GM write
overlaps the next tile's K loop).

Fact: a narrowing ``L0C -> UB -> GM`` chain does not exist on dav-950; both
routes are rejected at build time (bf16stage = stash in the destination dtype,
fp32stage = stash in fp32 and let the write-back narrow):

  bf16stage  "Type conversion during cc->ub dual-destination copy is NOT supported"
  fp32stage  "DMA copies cannot perform type casting"

Surviving: the direct ``T.copy(L0C fp32 -> GM bf16)`` fixpipe store (what every
production GEMM here uses), or a UB->UB ``T.SimdVF`` ``vcvt`` before the
``dual_copy`` out.  A fp32 staging tile does not fit UB (256 KiB > 248 KiB).
Boundary: same-dtype ``dual_copy`` (fp32 L0C -> fp32 UB) is unaffected.

Run from a directory that is NOT the repository root:

    bash -c 'source .agents/platforms/toolchains/ascend/env-950pr.sh && \
             export TILELANG_CACHE_DIR=/tmp/tl-repro && \
             $TILEOPS_950PR_VENV/bin/python \
             .agents/platforms/toolchains/ascend/knowledge/repro/TRAP-950-dualcopy-no-cast.py'
"""

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

M, N, K, BM, BN, BK, NS = 256, 256, 512, 256, 256, 128, 2
DTYPE, VL = "bfloat16", 64


def build(mode):
    @T.prim_func
    def main(A: T.Tensor((M, K), DTYPE), B: T.Tensor((N, K), DTYPE),
             C: T.Tensor((M, N), DTYPE)):
        with T.Kernel((M // BM) * (N // BN)) as bid:
            bx, by = bid // (M // BM), bid % (M // BM)
            m0, n0 = by * BM, bx * BN
            a1 = T.alloc_l1((BM, BK), DTYPE)
            b1 = T.alloc_l1((BN, BK), DTYPE)
            acc = T.alloc_l0c((BM, BN), "float32")
            T.annotate_buffer_versions({a1: NS, b1: NS})
            if mode == "bf16stage":
                cb = T.alloc_shared((BM // 2, BN), DTYPE)
            elif mode in ("fp32stage", "vfcast"):
                cf = T.alloc_shared((BM // 2, BN), "float32")
            if mode == "vfcast":
                co = T.alloc_shared((BM // 2, BN), DTYPE)
            for step in T.Pipelined(K // BK, num_stages=NS):
                k0 = step * BK
                T.copy(A[m0 : m0 + BM, k0 : k0 + BK], a1)
                T.copy(B[n0 : n0 + BN, k0 : k0 + BK], b1)
                T.gemm(a1, b1, acc, transpose_B=True, clear_accum=(step == 0))
            if mode == "direct":  # the fixpipe form: narrowing on L0C -> GM
                T.copy(acc, C[m0 : m0 + BM, n0 : n0 + BN])
            elif mode == "bf16stage":  # blocker 1
                T.dual_copy(acc, cb)
                T.dual_copy(cb, C[m0 : m0 + BM, n0 : n0 + BN])
            elif mode == "fp32stage":  # blocker 2
                T.dual_copy(acc, cf)
                T.dual_copy(cf, C[m0 : m0 + BM, n0 : n0 + BN])
            else:  # vfcast: the surviving staged form, pays the vector pass
                T.dual_copy(acc, cf)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    for r in T.serial(BM // 2):
                        for c in T.serial(BN // VL):
                            T.simd.vsts(
                                co[r, c * VL],
                                T.simd.vcvt(T.simd.vld(cf[r, c * VL]), DTYPE,
                                            round="ROUND_R", sat=False, part=0),
                                full, dist="PK_B32",
                            )
                T.dual_copy(co, C[m0 : m0 + BM, n0 : n0 + BN])

    return tilelang.compile(main, target="ascend", out_idx=-1)


def main():
    torch.manual_seed(0)
    a = torch.randn(M, K, dtype=torch.bfloat16).npu() * 0.1
    b = torch.randn(N, K, dtype=torch.bfloat16).npu() * 0.1
    want = (a.float() @ b.float().t()).to(torch.bfloat16)
    for mode, needle in (
        ("bf16stage", "Type conversion during cc->ub dual-destination copy is NOT supported"),
        ("fp32stage", "DMA copies cannot perform type casting"),
    ):
        msg = None
        try:
            build(mode)
        except Exception as exc:  # noqa: BLE001 - the rejection is the fact
            msg = str(exc)
        print(f"{mode:10s}: {'REJECTED: ' + msg.splitlines()[0][:100] if msg else 'built?!'}")
        assert msg is not None and needle in msg, (mode, (msg or "")[:200])
    for mode in ("direct", "vfcast"):
        out = build(mode)(a, b)
        torch.npu.synchronize()
        diff = (out.float() - want.float()).abs().max().item()
        print(f"{mode:10s}: built, max|d| vs fp32-ref = {diff:.3e}")
        assert diff <= 4e-2, (mode, diff)
    print("[OK] narrowing L0C->UB staging rejected twice; direct / VF-cast forms work")

if __name__ == "__main__":
    main()
