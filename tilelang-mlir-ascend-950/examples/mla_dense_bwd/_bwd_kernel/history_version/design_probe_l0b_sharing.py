#!/usr/bin/env python3
"""Stage-1 probe (revision v5 = "L0B 容量墙"): layout sharing + chunked resident operands.

问三个只有设备能回答的问题（小 shape，编译 + 数值）：

  S1  **同一个 L0B 缓冲能否被两个转置标志不同的 GEMM 共用一份拷贝？**
      源算子（`bwd.py:226/245/248/251`）把同一个 L1 tile `q_s` 同时喂给
      `gemm(k_s, q_s, st, transpose_B=True)` 与 `gemm(ds16, q_s, dk_f)`（后者
      B 是 (K,N) 形态）。迁移版为了走显式 L0 路径额外造了 `qT_s/doT_s`：
      每迭代多 40 960 B 的 L0 拷贝（占 MTE1 的 18.9%）+ 40 960 B 的转置 DMA
      （占 MTE2 的 50%）。若"一份拷贝 + 两种读法"成立，这两笔直接消失。
      - `S1 shared` : 一份拷贝 `b_q(64,192)` 分别作 (N=64,K=192)[trans_B=True]
                      与 (K=64,N=192)[trans_B=False] 的 B 操作数，结果都要对。
      - `S1 control`: 两个独立缓冲各拷一份（已知可行形态），确认参考/容差本身没问题。

  S2  **dQ 的 B 操作数按 K(=BLOCK_N) 切两半、每半一个独立 L0B 分配**
      （`b_k0/b_k1`，region 原点仍为 0），配合 A 的两块 `a_t0/a_t1`，累加进
      同一个 `dq_c`（只有第一块 clear_accum）。这是"k 常驻但整块装不下"的
      合法表达方式（gemm 操作数 region 的 trailing 维必须从 0 开始且紧凑，
      `tilelang/ascend/language/gemm_op.py:187`）。

  S3  上面两条拼成候选结构的最小工作例：k 常驻 L0B（(K,N) 形态，循环外
      拷一次），每迭代只拷 q/do 各一份，5 个 GEMM 结果与 fp32 参考一致。

运行（设备，单卡，cwd = 算子目录）：

    source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh
    TMPDIR=/workspace /workspace/venv-ascend950/bin/python \
        history_version/design_probe_l0b_sharing.py
"""

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

DT = "bfloat16"
BN, BM, DQK, DV = 96, 64, 192, 128
NIT = 3


def _rel(got, want):
    err = (got.float() - want.float()).abs().max().item()
    scale = want.float().abs().max().item() + 1e-9
    return err, err / scale


def _check(tag, got, want, tol=5e-2):
    err, rel = _rel(got, want)
    good = rel < tol
    print(f"[{tag}] {'PASS' if good else 'FAIL'} max_abs_err={err:.3e} rel={rel:.2e} "
          f"|ref|max={want.float().abs().max().item():.3f}", flush=True)
    return good


# ---------------------------------------------------------------------------
# S1: one fill, two transpose readings
# ---------------------------------------------------------------------------
def build_s1(shared: bool):
    """`shared=True`: 一份 q 拷贝服侍 (F,T) 与 (F,F)；`False`: 两份独立拷贝。"""

    @T.prim_func
    def main(
        kk: T.Tensor((BN, DQK), DT),      # type: ignore
        qq: T.Tensor((BM, DQK), DT),      # type: ignore
        ss: T.Tensor((BN, BM), DT),       # type: ignore
        s_out: T.Tensor((BN, BM), "float32"),    # type: ignore
        dk_out: T.Tensor((BN, DQK), "float32"),  # type: ignore
    ):
        with T.Kernel(1) as _:
            k1 = T.alloc_l1((BN, DQK), DT)
            q1 = T.alloc_l1((BM, DQK), DT)
            s1 = T.alloc_l1((BN, BM), DT)
            a_k = T.alloc_l0a((BN, DQK), DT)
            a_s = T.alloc_l0a((BN, BM), DT)
            b_q = T.alloc_l0b((BM, DQK), DT)
            b_q2 = T.alloc_l0b((BM, DQK), DT)
            st_c = T.alloc_l0c((BN, BM), "float32")
            dk_c = T.alloc_l0c((BN, DQK), "float32")
            T.copy(kk, k1)
            T.copy(qq, q1)
            T.copy(ss, s1)
            T.copy(k1, a_k)
            T.copy(s1, a_s)
            T.copy(q1, b_q)                      # ONE fill
            T.gemm(a_k, b_q, st_c, transpose_B=True, clear_accum=True)
            if shared:
                T.gemm(a_s, b_q, dk_c, transpose_B=False, clear_accum=True)
            else:
                T.copy(q1, b_q2)                 # control: independent second fill
                T.gemm(a_s, b_q2, dk_c, transpose_B=False, clear_accum=True)
            T.copy(st_c, s_out)
            T.copy(dk_c, dk_out)

    return main


# ---------------------------------------------------------------------------
# S2: dQ with the B operand K-split into two independent resident allocations
# ---------------------------------------------------------------------------
def build_s2():

    @T.prim_func
    def main(
        kk: T.Tensor((BN, DQK), DT),      # type: ignore
        ss: T.Tensor((BN, BM), DT),       # type: ignore
        dq_out: T.Tensor((BM, DQK), "float32"),  # type: ignore
    ):
        with T.Kernel(1) as _:
            k1 = T.alloc_l1((BN, DQK), DT)
            s1 = T.alloc_l1((BN, BM), DT)
            b_k0 = T.alloc_l0b((BN // 2, DQK), DT)
            b_k1 = T.alloc_l0b((BN // 2, DQK), DT)
            a_t0 = T.alloc_l0a((BN // 2, BM), DT)
            a_t1 = T.alloc_l0a((BN // 2, BM), DT)
            dq_c = T.alloc_l0c((BM, DQK), "float32")
            T.copy(kk, k1)
            T.copy(ss, s1)
            T.copy(k1[0:BN // 2, 0:DQK], b_k0)
            T.copy(k1[BN // 2:BN, 0:DQK], b_k1)
            T.copy(s1[0:BN // 2, 0:BM], a_t0)
            T.copy(s1[BN // 2:BN, 0:BM], a_t1)
            T.gemm(a_t0, b_k0, dq_c, transpose_A=True, transpose_B=False, clear_accum=True)
            T.gemm(a_t1, b_k1, dq_c, transpose_A=True, transpose_B=False, clear_accum=False)
            T.copy(dq_c, dq_out)

    return main


# ---------------------------------------------------------------------------
# S3: 5-GEMM skeleton of the candidate structure
# ---------------------------------------------------------------------------
def build_s3():

    @T.prim_func
    def main(
        kk: T.Tensor((BN, DQK), DT),       # type: ignore
        vv: T.Tensor((BN, DV), DT),        # type: ignore
        qq: T.Tensor((NIT, BM, DQK), DT),  # type: ignore
        dd: T.Tensor((NIT, BM, DV), DT),   # type: ignore
        pp: T.Tensor((NIT, BN, BM), DT),   # type: ignore  # what EP would produce
        s_all: T.Tensor((NIT, BN, BM), "float32"),    # type: ignore
        dp_all: T.Tensor((NIT, BN, BM), "float32"),   # type: ignore
        dk_all: T.Tensor((NIT, BN, DQK), "float32"),  # type: ignore
        dv_all: T.Tensor((NIT, BN, DV), "float32"),   # type: ignore
        dq_all: T.Tensor((NIT, BM, DQK), "float32"),  # type: ignore
    ):
        with T.Kernel(1) as _:
            k1 = T.alloc_l1((BN, DQK), DT)
            v1 = T.alloc_l1((BN, DV), DT)
            q1 = T.alloc_l1((BM, DQK), DT)
            d1 = T.alloc_l1((BM, DV), DT)
            p1 = T.alloc_l1((BN, BM), DT)
            a_k = T.alloc_l0a((BN, DQK), DT)
            a_v = T.alloc_l0a((BN, DV), DT)
            a_p = T.alloc_l0a((BN, BM), DT)
            a_t0 = T.alloc_l0a((BN // 2, BM), DT)
            a_t1 = T.alloc_l0a((BN // 2, BM), DT)
            b_q = T.alloc_l0b((BM, DQK), DT)
            b_d = T.alloc_l0b((BM, DV), DT)
            b_k0 = T.alloc_l0b((BN // 2, DQK), DT)
            b_k1 = T.alloc_l0b((BN // 2, DQK), DT)
            st_c = T.alloc_l0c((BN, BM), "float32")
            dpt_c = T.alloc_l0c((BN, BM), "float32")
            dk_c = T.alloc_l0c((BN, DQK), "float32")
            dv_c = T.alloc_l0c((BN, DV), "float32")
            dq_c = T.alloc_l0c((BM, DQK), "float32")
            T.copy(kk, k1)
            T.copy(vv, v1)
            T.copy(k1, a_k)
            T.copy(v1, a_v)
            # ---- resident across the iteration loop: k as the dQ B operand ----
            T.copy(k1[0:BN // 2, 0:DQK], b_k0)
            T.copy(k1[BN // 2:BN, 0:DQK], b_k1)
            for i in T.serial(NIT):
                T.copy(qq[i, :, :], q1)
                T.copy(dd[i, :, :], d1)
                T.copy(pp[i, :, :], p1)
                T.copy(q1, b_q)      # one fill: (N,K) for s, (K,N) for dK
                T.copy(d1, b_d)      # one fill: (N,K) for dP, (K,N) for dV
                T.gemm(a_k, b_q, st_c, transpose_B=True, clear_accum=True)
                T.gemm(a_v, b_d, dpt_c, transpose_B=True, clear_accum=True)
                T.copy(st_c, s_all[i, :, :])
                T.copy(dpt_c, dp_all[i, :, :])
                T.copy(p1, a_p)
                T.gemm(a_p, b_d, dv_c, transpose_B=False, clear_accum=True)
                T.gemm(a_p, b_q, dk_c, transpose_B=False, clear_accum=True)
                T.copy(p1[0:BN // 2, 0:BM], a_t0)
                T.copy(p1[BN // 2:BN, 0:BM], a_t1)
                T.gemm(a_t0, b_k0, dq_c, transpose_A=True, transpose_B=False, clear_accum=True)
                T.gemm(a_t1, b_k1, dq_c, transpose_A=True, transpose_B=False, clear_accum=False)
                T.copy(dq_c, dq_all[i, :, :])
            T.copy(dk_c, dk_all[0, :, :])
            T.copy(dv_c, dv_all[0, :, :])

    return main


def run_prim(name, prim, args, outs):
    try:
        fn = tilelang.compile(prim, target="ascend")
    except Exception as exc:  # noqa: BLE001
        print(f"[{name}] COMPILE_FAIL {type(exc).__name__}: {str(exc)[:500]}", flush=True)
        return None, None
    try:
        dev = [a.to("npu") for a in args] + [o.to("npu") for o in outs]
        fn(*dev)
        torch.npu.synchronize()
    except Exception as exc:  # noqa: BLE001
        print(f"[{name}] RUN_FAIL {type(exc).__name__}: {str(exc)[:500]}", flush=True)
        return None, None
    return dev[len(args):], None


if __name__ == "__main__":
    torch.manual_seed(7)
    kk = torch.randn(BN, DQK).to(torch.bfloat16)
    qq = torch.randn(BM, DQK).to(torch.bfloat16)
    ss = torch.randn(BN, BM).to(torch.bfloat16)
    vv = torch.randn(BN, DV).to(torch.bfloat16)
    dd = torch.randn(BM, DV).to(torch.bfloat16)

    s_ref = kk.float() @ qq.float().T
    dk_ref = ss.float() @ qq.float()
    dq_ref = ss.float().T @ kk.float()
    dpt_ref = vv.float() @ dd.float().T

    print("== S1: one L0B fill read by two different transpose flags ==", flush=True)
    got, _ = run_prim("S1 shared", build_s1(True), (kk, qq, ss),
                      (torch.zeros(BN, BM), torch.zeros(BN, DQK)))
    ok_sh = got is not None and _check("S1 shared s", got[0].cpu(), s_ref) & _check(
        "S1 shared dk", got[1].cpu(), dk_ref)
    got, _ = run_prim("S1 control", build_s1(False), (kk, qq, ss),
                      (torch.zeros(BN, BM), torch.zeros(BN, DQK)))
    ok_ctl = got is not None and _check("S1 ctl s", got[0].cpu(), s_ref) & _check(
        "S1 ctl dk", got[1].cpu(), dk_ref)

    print("\n== S2: dQ K-split, two independent L0B halves, (T,F) ==", flush=True)
    got, _ = run_prim("S2", build_s2(), (kk, ss), (torch.zeros(BM, DQK),))
    ok_s2 = got is not None and _check("S2 dq", got[0].cpu(), dq_ref)

    print("\n== S3: 5-GEMM candidate skeleton (k resident, q/do single fill) ==", flush=True)
    qs = torch.stack([qq] * NIT)
    ds = torch.stack([dd] * NIT)
    ps = torch.randn(NIT, BN, BM).to(torch.bfloat16)
    outs = (torch.zeros(NIT, BN, BM), torch.zeros(NIT, BN, BM),
            torch.zeros(NIT, BN, DQK), torch.zeros(NIT, BN, DV), torch.zeros(NIT, BM, DQK))
    got, _ = run_prim("S3", build_s3(), (kk, vv, qs, ds, ps), outs)
    if got is not None:
        s_g, dp_g, dk_g, dv_g, dq_g = [t.cpu() for t in got]
        p0 = ps[0].float()
        checks = [
            ("S3 s", s_g[0], kk.float() @ qq.float().T),
            ("S3 dP", dp_g[0], dpt_ref),
            ("S3 dK(shared q)", dk_g[0], p0 @ qq.float()),
            ("S3 dV(shared do)", dv_g[0], p0 @ dd.float()),
            ("S3 dQ(k resident)", dq_g[0], p0.T @ kk.float()),
        ]
        for tag, g, w in checks:
            _check(tag, g, w)
        # 迭代复用：k 的常驻拷贝在第 2/3 次迭代仍然正确
        if NIT > 1:
            _check("S3 dQ iter2", dq_g[NIT - 1], ps[NIT - 1].float().T @ kk.float())
        print(f"[S3] dk reserved for iter0 only: {dk_g[0].abs().max().item():.3f}", flush=True)

    print("\n== SUMMARY ==", flush=True)
    print(f"  S1 shared (one fill, two readings): {'USABLE' if ok_sh else 'NOT USABLE'}", flush=True)
    print(f"  S1 control (two fills)           : {'PASS' if ok_ctl else 'FAIL'}", flush=True)
    print(f"  S2 dQ K-split resident halves    : {'USABLE' if ok_s2 else 'NOT USABLE'}", flush=True)
