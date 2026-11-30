#!/usr/bin/env python3
"""Stage-1 probe (revision v5): the L0B chunk pool vs the production body.

背景（Stage 4 实测，`perf_opt/opt_log.md` §3.5）：`_bwd_main` 的 AIC 每迭代
= `cube 0.784 + B 操作数 118 784 B/284 GB/s (0.418) + 不可隐藏 A 36 864 B (0.130)`
= **1.317 µs 地板**（实测 1.393），其中 B 操作数 5 条全部**单版本**：L0B 只剩
4 096 B，任何双缓冲都放不下（`kT` 36 864 + 其余 81 920 = 118 784 > 65 536）。

本探针回答两个问题（设备，编译 + 数值 + 时序）：

  Q1（结构合法性） 把 B 操作数全部切成统一的 `(64,64)` chunk，通过 **3 个
     8 192 B 的轮转 slot** 流入，并把 `kT` 换成 `k` 以 `(K=BN,N=192)` 形态
     **常驻 L0B**（块内只拷一次）——这是否
       (a) 数值仍等于 fp32 参考（`chunk` vs `rot` 逐元素 ulp 差 ≤1）；
       (b) 容量落回预算内：L0A 61 440 / L0B 61 440（都是 93.75%）。
  Q2（结构收益） 同一 geometry、同一二进制下 `chunk` 相对 `rot` 的
     **per-iteration 时间**（`rot` = 生产在跑的 A5 旋转体，逐字节同源）。

为什么"共享一份 L0B 拷贝"不在候选里：`design_probe_l0b_sharing.py` 的 S1 已
实测否定——同一 L0B 缓冲被 `transpose_B=True` 与 `transpose_B=False` 两个
GEMM 读取时，layout 推断给出两个不同的 fractal
（`(_i,_j)->(_i//16,_j//16,...)` vs `(_j//16,_i//16,...)`），编译器直接
`InternalError: Get different layout for b_q`。故 `qT/doT` 两份数据无法合并。

运行（设备，单卡，cwd = 算子目录）：

    source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh
    TMPDIR=/workspace /workspace/venv-ascend950/bin/python \
        history_version/design_probe_l0b_chunk.py --numeric
    TMPDIR=/workspace /workspace/venv-ascend950/bin/python \
        history_version/design_probe_l0b_chunk.py --parity
    TMPDIR=/workspace /workspace/venv-ascend950/bin/python \
        history_version/design_probe_l0b_chunk.py --time
"""

import argparse
import sys

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

DQK, DV = 192, 128
BN, BM = 96, 64
HN = BN // 2
SCALE = DQK**-0.5
CH = 64          # uniform chunk width (K for the score GEMMs, N for dK/dV)
MODES = ("rot", "chunk", "kchunk", "vkres")


# ---------------------------------------------------------------------------
# fp32 per-request reference (identical to the frozen DESIGN 8.1 golden)
# ---------------------------------------------------------------------------
def reference(q, k, v, dout, s_q, s_kv, heads, dtype, is_causal=True):
    dt = dtype
    b, h = q.shape[0], q.shape[2]
    dev = q.device
    lse = torch.empty(b, h, s_q, dtype=torch.float32, device=dev)
    delta = torch.empty(b, h, s_q, dtype=torch.float32, device=dev)
    key_pos = torch.arange(s_kv, device=dev)
    shift = s_kv - s_q
    for bb in range(b):
        for hh in range(h):
            kk, vv = k[bb, :, hh, :], v[bb, :, hh, :]
            for m0 in range(0, s_q, 256):
                m1 = min(m0 + 256, s_q)
                s = torch.matmul(q[bb, m0:m1, hh, :], kk.t()).float() * SCALE
                if is_causal:
                    qp = torch.arange(m0, m1, device=dev) + shift
                    s = s.masked_fill(key_pos[None, :] > qp[:, None], float("-inf"))
                row = torch.logsumexp(s, dim=-1)
                p = torch.exp(s - row[:, None]).nan_to_num(0.0)
                lse[bb, hh, m0:m1] = row
                o = torch.matmul(p.to(vv.dtype), vv).float()
                delta[bb, hh, m0:m1] = (o * dout[bb, m0:m1, hh, :].float()).sum(-1)
    dk = torch.zeros(b, s_kv, h, DQK, dtype=torch.float32, device=dev)
    dv = torch.zeros(b, s_kv, h, DV, dtype=torch.float32, device=dev)
    dq = torch.zeros(b, s_q, h, DQK, dtype=torch.float32, device=dev)
    for bb in range(b):
        for hh in range(h):
            kk, vv = k[bb, :, hh, :], v[bb, :, hh, :]
            for m0 in range(0, s_q, 128):
                m1 = min(m0 + 128, s_q)
                s = torch.matmul(q[bb, m0:m1, hh, :], kk.t()).float() * SCALE
                if is_causal:
                    qp = torch.arange(m0, m1, device=dev) + shift
                    s = s.masked_fill(key_pos[None, :] > qp[:, None], float("-inf"))
                p = torch.exp(s - lse[bb, hh, m0:m1][:, None])
                p = torch.nan_to_num(p, nan=0.0)
                p16 = p.to(dt).float()
                dp = torch.matmul(dout[bb, m0:m1, hh, :].float(), vv.float().t())
                ds16 = (p * (dp - delta[bb, hh, m0:m1][:, None])).to(dt).float()
                dv[bb, :, hh, :] += p16.t() @ dout[bb, m0:m1, hh, :].float()
                # the kernel writes dk = scale * accumulator (DESIGN 3.1 / 8.1)
                dk[bb, :, hh, :] += SCALE * (ds16.t() @ q[bb, m0:m1, hh, :].float())
                dq[bb, m0:m1, hh, :] += ds16 @ kk.float()
    return dk, dv, dq, lse, delta


# ---------------------------------------------------------------------------
# kernel builder: mode = "rot" (production body) | "chunk" (candidate)
# ---------------------------------------------------------------------------
def build(batch, s_q, s_kv, heads, dim_qk, dim_v, dt, mode="rot", is_causal=True):
    nt = -(-s_kv // BN)
    shift = s_kv - s_q
    grid = heads * batch * nt

    @T.macro
    def fills(q, dout, lse, delta, q_s, do_s, qT_s, doT_s, lse_u, dlt_u, b, h, m0):
        T.copy(q[b, m0:m0 + BM, h, :], q_s)
        T.copy(dout[b, m0:m0 + BM, h, :], do_s)
        T.copy(q[b, m0:m0 + BM, h, :], qT_s, transpose=True)
        T.copy(dout[b, m0:m0 + BM, h, :], doT_s, transpose=True)
        T.copy(lse[b, h, m0:m0 + BM], lse_u)
        T.copy(delta[b, h, m0:m0 + BM], dlt_u)

    # ---- production body -------------------------------------------------
    @T.macro
    def ga_rot(k_s, v_s, q_s, do_s, a_k, b_lo, st_c, dpt_c, st_u, dp_u):
        T.copy(k_s, a_k)
        T.copy(q_s, b_lo)
        T.gemm(a_k, b_lo, st_c, transpose_B=True, clear_accum=True)
        T.copy(v_s, a_k[0:BN, 0:dim_v])
        T.copy(do_s, b_lo[0:BM, 0:dim_v])
        T.gemm(a_k[0:BN, 0:dim_v], b_lo[0:BM, 0:dim_v], dpt_c,
               transpose_B=True, clear_accum=True)
        T.dual_copy(st_c, st_u)
        T.dual_copy(dpt_c, dp_u)

    @T.macro
    def gb_rot(pT_p, dsT_p, doT_p, qT_p, kT_s, a_k, a_t, b_hi,
               dq_c, dk_c, dv_c, dq_acc, b, m0, h, clear_prev):
        T.copy(pT_p, a_k[0:BN, 0:BM])
        T.copy(doT_p, b_hi[0:dim_v, 0:BM])
        T.gemm(a_k[0:BN, 0:BM], b_hi[0:dim_v, 0:BM], dv_c,
               transpose_B=True, clear_accum=clear_prev)
        T.copy(dsT_p, a_k[0:BN, 0:BM])
        T.copy(qT_p, b_hi[0:dim_qk, 0:BM])
        T.gemm(a_k[0:BN, 0:BM], b_hi[0:dim_qk, 0:BM], dk_c,
               transpose_B=True, clear_accum=clear_prev)
        T.copy(dsT_p, a_t)
        T.copy(kT_s, b_hi)
        T.gemm(a_t, b_hi, dq_c, transpose_A=True, transpose_B=True, clear_accum=True)
        T.set_atomic("add", "float32")
        T.copy(dq_c, dq_acc[b, m0:m0 + BM, h, :])
        T.set_atomic_none()

    # ---- candidate body: uniform (BM,CH) B chunks, k resident in L0B -----
    @T.macro
    def ga_chunk(k_s, v_s, q_s, do_s, a0, a1, a2, bs0, bs1, bs2, st_c, dpt_c,
                 st_u, dp_u):
        # G1 s = k q^T, K = dim_qk -> 3 chunks of CH
        T.copy(k_s[0:BN, 0:CH], a0)
        T.copy(q_s[0:BM, 0:CH], bs0)
        T.copy(k_s[0:BN, CH:2 * CH], a1)
        T.copy(q_s[0:BM, CH:2 * CH], bs1)
        T.copy(k_s[0:BN, 2 * CH:3 * CH], a2)
        T.copy(q_s[0:BM, 2 * CH:3 * CH], bs2)
        T.gemm(a0, bs0, st_c, transpose_B=True, clear_accum=True)
        T.gemm(a1, bs1, st_c, transpose_B=True, clear_accum=False)
        T.gemm(a2, bs2, st_c, transpose_B=True, clear_accum=False)
        # G2 dP = v do^T, K = dim_v -> 2 chunks of CH (reuse slots 0/1)
        T.copy(v_s[0:BN, 0:CH], a0)
        T.copy(do_s[0:BM, 0:CH], bs0)
        T.copy(v_s[0:BN, CH:2 * CH], a1)
        T.copy(do_s[0:BM, CH:2 * CH], bs1)
        T.gemm(a0, bs0, dpt_c, transpose_B=True, clear_accum=True)
        T.gemm(a1, bs1, dpt_c, transpose_B=True, clear_accum=False)
        T.dual_copy(st_c, st_u)
        T.dual_copy(dpt_c, dp_u)

    @T.macro
    def gb_chunk(pT_p, dsT_p, doT_p, qT_p, a0, a1, a_t, bs0, bs1, bs2, b_k,
                 dq_c, dk_c0, dk_c1, dk_c2, dv_c0, dv_c1, dq_acc, b, m0, h,
                 clear_prev):
        # G3 dV = pT doT^T, N = dim_v -> 2 N-chunks, each its own L0C
        T.copy(pT_p, a0)
        T.copy(doT_p[0:CH, 0:BM], bs0)
        T.copy(doT_p[CH:2 * CH, 0:BM], bs1)
        T.gemm(a0, bs0, dv_c0, transpose_B=True, clear_accum=clear_prev)
        T.gemm(a0, bs1, dv_c1, transpose_B=True, clear_accum=clear_prev)
        # G4 dK = dsT qT^T, N = dim_qk -> 3 N-chunks
        T.copy(dsT_p, a1)
        T.copy(qT_p[0:CH, 0:BM], bs0)
        T.copy(qT_p[CH:2 * CH, 0:BM], bs1)
        T.copy(qT_p[2 * CH:3 * CH, 0:BM], bs2)
        T.gemm(a1, bs0, dk_c0, transpose_B=True, clear_accum=clear_prev)
        T.gemm(a1, bs1, dk_c1, transpose_B=True, clear_accum=clear_prev)
        T.gemm(a1, bs2, dk_c2, transpose_B=True, clear_accum=clear_prev)
        # G5 dQ = dsT^T k, B = k resident as (K=BN, N=dim_qk)
        T.copy(dsT_p, a_t)
        T.gemm(a_t, b_k, dq_c, transpose_A=True, transpose_B=False, clear_accum=True)
        T.set_atomic("add", "float32")
        T.copy(dq_c, dq_acc[b, m0:m0 + BM, h, :])
        T.set_atomic_none()

    # ---- variant "kchunk": k resident on BOTH sides (A of s, B of dQ) ----
    @T.macro
    def ga_kres(v_s, q_s, do_s, kc0, kc1, kc2, a_s, bs0, bs1, bs2, st_c, dpt_c,
                st_u, dp_u):
        # G1 s = k q^T: A = the three resident k chunks, only B is streamed
        T.copy(q_s[0:BM, 0:CH], bs0)
        T.copy(q_s[0:BM, CH:2 * CH], bs1)
        T.copy(q_s[0:BM, 2 * CH:3 * CH], bs2)
        T.gemm(kc0, bs0, st_c, transpose_B=True, clear_accum=True)
        T.gemm(kc1, bs1, st_c, transpose_B=True, clear_accum=False)
        T.gemm(kc2, bs2, st_c, transpose_B=True, clear_accum=False)
        # G2 dP = v do^T: only one A slot -> the two v chunks alternate on it
        T.copy(v_s[0:BN, 0:CH], a_s)
        T.copy(do_s[0:BM, 0:CH], bs0)
        T.gemm(a_s, bs0, dpt_c, transpose_B=True, clear_accum=True)
        T.copy(v_s[0:BN, CH:2 * CH], a_s)
        T.copy(do_s[0:BM, CH:2 * CH], bs1)
        T.gemm(a_s, bs1, dpt_c, transpose_B=True, clear_accum=False)
        T.dual_copy(st_c, st_u)
        T.dual_copy(dpt_c, dp_u)

    @T.macro
    def gb_kres(pT_p, dsT_p, doT_p, qT_p, a_s, a_t, bs0, bs1, bs2, b_k,
                dq_c, dk_c0, dk_c1, dk_c2, dv_c0, dv_c1, dq_acc, b, m0, h,
                clear_prev):
        T.copy(pT_p, a_s)
        T.copy(doT_p[0:CH, 0:BM], bs0)
        T.copy(doT_p[CH:2 * CH, 0:BM], bs1)
        T.gemm(a_s, bs0, dv_c0, transpose_B=True, clear_accum=clear_prev)
        T.gemm(a_s, bs1, dv_c1, transpose_B=True, clear_accum=clear_prev)
        T.copy(dsT_p, a_s)
        T.copy(qT_p[0:CH, 0:BM], bs0)
        T.copy(qT_p[CH:2 * CH, 0:BM], bs1)
        T.copy(qT_p[2 * CH:3 * CH, 0:BM], bs2)
        T.gemm(a_s, bs0, dk_c0, transpose_B=True, clear_accum=clear_prev)
        T.gemm(a_s, bs1, dk_c1, transpose_B=True, clear_accum=clear_prev)
        T.gemm(a_s, bs2, dk_c2, transpose_B=True, clear_accum=clear_prev)
        T.copy(dsT_p, a_t)
        T.gemm(a_t, b_k, dq_c, transpose_A=True, transpose_B=False, clear_accum=True)
        T.set_atomic("add", "float32")
        T.copy(dq_c, dq_acc[b, m0:m0 + BM, h, :])
        T.set_atomic_none()

    # ---- variant "vkres": v resident on the A side (k streamed through
    #      two A slots); kT -> k resident on the B side ----
    @T.macro
    def ga_vres(k_s, q_s, do_s, vc0, vc1, a0, a1, bs0, bs1, bs2, st_c, dpt_c,
                st_u, dp_u):
        # G1 s = k q^T: A streamed in three CH chunks through two slots
        T.copy(q_s[0:BM, 0:CH], bs0)
        T.copy(q_s[0:BM, CH:2 * CH], bs1)
        T.copy(q_s[0:BM, 2 * CH:3 * CH], bs2)
        T.copy(k_s[0:BN, 0:CH], a0)
        T.gemm(a0, bs0, st_c, transpose_B=True, clear_accum=True)
        T.copy(k_s[0:BN, CH:2 * CH], a1)
        T.gemm(a1, bs1, st_c, transpose_B=True, clear_accum=False)
        T.copy(k_s[0:BN, 2 * CH:3 * CH], a0)
        T.gemm(a0, bs2, st_c, transpose_B=True, clear_accum=False)
        # G2 dP = v do^T: A = the two resident v chunks
        T.copy(do_s[0:BM, 0:CH], bs0)
        T.copy(do_s[0:BM, CH:2 * CH], bs1)
        T.gemm(vc0, bs0, dpt_c, transpose_B=True, clear_accum=True)
        T.gemm(vc1, bs1, dpt_c, transpose_B=True, clear_accum=False)
        T.dual_copy(st_c, st_u)
        T.dual_copy(dpt_c, dp_u)

    @T.macro
    def gb_vres(pT_p, dsT_p, doT_p, qT_p, a0, a1, a_t, bs0, bs1, bs2, b_k,
                dq_c, dk_c0, dk_c1, dk_c2, dv_c0, dv_c1, dq_acc, b, m0, h,
                clear_prev):
        T.copy(pT_p, a0)
        T.copy(doT_p[0:CH, 0:BM], bs0)
        T.copy(doT_p[CH:2 * CH, 0:BM], bs1)
        T.gemm(a0, bs0, dv_c0, transpose_B=True, clear_accum=clear_prev)
        T.gemm(a0, bs1, dv_c1, transpose_B=True, clear_accum=clear_prev)
        T.copy(dsT_p, a1)
        T.copy(qT_p[0:CH, 0:BM], bs0)
        T.copy(qT_p[CH:2 * CH, 0:BM], bs1)
        T.copy(qT_p[2 * CH:3 * CH, 0:BM], bs2)
        T.gemm(a1, bs0, dk_c0, transpose_B=True, clear_accum=clear_prev)
        T.gemm(a1, bs1, dk_c1, transpose_B=True, clear_accum=clear_prev)
        T.gemm(a1, bs2, dk_c2, transpose_B=True, clear_accum=clear_prev)
        T.copy(dsT_p, a_t)
        T.gemm(a_t, b_k, dq_c, transpose_A=True, transpose_B=False, clear_accum=True)
        T.set_atomic("add", "float32")
        T.copy(dq_c, dq_acc[b, m0:m0 + BM, h, :])
        T.set_atomic_none()

    @T.macro
    def epilogue(sid, st_u, dp_u, p16_u, dsT_u, lse_u, dlt_u, pT_dst, dsT_dst,
                 n0, m0):
        fast = (n0 + BN <= s_kv) & (m0 + BM <= s_q)
        if is_causal:
            fast = fast & (n0 + BN - 1 <= m0 + shift)
        if fast:
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(HN, BM):
                    p = T.exp(st_u[i, j] * SCALE - lse_u[j])
                    p16_u[i, j] = T.cast(p, dt)
                    dsT_u[i, j] = T.cast(p * (dp_u[i, j] - dlt_u[j]), dt)
        else:
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(HN, BM):
                    gi = n0 + T.cast(sid, "int32") * HN + i
                    gj = m0 + j
                    vis = (gi < s_kv) & (gj < s_q)
                    if is_causal:
                        vis = vis & (gi <= gj + shift)
                    p = T.exp(st_u[i, j] * SCALE - lse_u[j])
                    pv = T.if_then_else(vis, p, T.cast(0, "float32"))
                    p16_u[i, j] = T.cast(pv, dt)
                    dsT_u[i, j] = T.cast(pv * (dp_u[i, j] - dlt_u[j]), dt)
        T.dual_copy(p16_u, pT_dst)
        T.dual_copy(dsT_u, dsT_dst)

    @T.prim_func
    def main(
        q: T.Tensor((batch, s_q, heads, dim_qk), dt),
        k: T.Tensor((batch, s_kv, heads, dim_qk), dt),
        v: T.Tensor((batch, s_kv, heads, dim_v), dt),
        dout: T.Tensor((batch, s_q, heads, dim_v), dt),
        lse: T.Tensor((batch, heads, s_q), "float32"),
        delta: T.Tensor((batch, heads, s_q), "float32"),
        dq_acc: T.Tensor((batch, s_q, heads, dim_qk), "float32"),
        dk: T.Tensor((batch, s_kv, heads, dim_qk), dt),
        dv: T.Tensor((batch, s_kv, heads, dim_v), dt),
    ):
        with T.Kernel(grid) as bid:
            h = bid // (batch * nt)
            tile = bid % (batch * nt)
            b = tile // nt
            n0 = (tile % nt) * BN
            sid = T.call_extern("int64", "asc_get_sub_block_id")
            # ---- persistent L1 ----
            k_s = T.alloc_l1((BN, dim_qk), dt)
            v_s = T.alloc_l1((BN, dim_v), dt)
            # ---- L0 ----
            if mode == "rot":
                a_k = T.alloc_l0a((BN, dim_qk), dt)
                a_t = T.alloc_l0a((BN, BM), dt)
                b_lo = T.alloc_l0b((BM, dim_qk), dt)
                b_hi = T.alloc_l0b((dim_qk, BN), dt)
                kT_s = T.alloc_l1((dim_qk, BN), dt)
            elif mode == "vkres":
                vc0 = T.alloc_l0a((BN, CH), dt)   # resident: the two v chunks
                vc1 = T.alloc_l0a((BN, CH), dt)
                a0 = T.alloc_l0a((BN, CH), dt)    # two streamed A slots
                a1 = T.alloc_l0a((BN, CH), dt)
                a_t = T.alloc_l0a((BN, BM), dt)
                bs0 = T.alloc_l0b((BM, CH), dt)
                bs1 = T.alloc_l0b((BM, CH), dt)
                bs2 = T.alloc_l0b((BM, CH), dt)
                b_k = T.alloc_l0b((BN, dim_qk), dt)
                dk_c0 = T.alloc_l0c((BN, CH), "float32")
                dk_c1 = T.alloc_l0c((BN, CH), "float32")
                dk_c2 = T.alloc_l0c((BN, CH), "float32")
                dv_c0 = T.alloc_l0c((BN, CH), "float32")
                dv_c1 = T.alloc_l0c((BN, CH), "float32")
            elif mode == "vkres":
                vc0 = T.alloc_l0a((BN, CH), dt)   # resident: the two v chunks
                vc1 = T.alloc_l0a((BN, CH), dt)
                a0 = T.alloc_l0a((BN, CH), dt)    # two streamed A slots
                a1 = T.alloc_l0a((BN, CH), dt)
                a_t = T.alloc_l0a((BN, BM), dt)
                bs0 = T.alloc_l0b((BM, CH), dt)
                bs1 = T.alloc_l0b((BM, CH), dt)
                bs2 = T.alloc_l0b((BM, CH), dt)
                b_k = T.alloc_l0b((BN, dim_qk), dt)
                dk_c0 = T.alloc_l0c((BN, CH), "float32")
                dk_c1 = T.alloc_l0c((BN, CH), "float32")
                dk_c2 = T.alloc_l0c((BN, CH), "float32")
                dv_c0 = T.alloc_l0c((BN, CH), "float32")
                dv_c1 = T.alloc_l0c((BN, CH), "float32")
            elif mode == "kchunk":
                kc0 = T.alloc_l0a((BN, CH), dt)   # resident: k chunk 0/1/2
                kc1 = T.alloc_l0a((BN, CH), dt)
                kc2 = T.alloc_l0a((BN, CH), dt)
                a_s = T.alloc_l0a((BN, CH), dt)   # the single streamed A slot
                a_t = T.alloc_l0a((BN, BM), dt)
                bs0 = T.alloc_l0b((BM, CH), dt)
                bs1 = T.alloc_l0b((BM, CH), dt)
                bs2 = T.alloc_l0b((BM, CH), dt)
                b_k = T.alloc_l0b((BN, dim_qk), dt)
                dk_c0 = T.alloc_l0c((BN, CH), "float32")
                dk_c1 = T.alloc_l0c((BN, CH), "float32")
                dk_c2 = T.alloc_l0c((BN, CH), "float32")
                dv_c0 = T.alloc_l0c((BN, CH), "float32")
                dv_c1 = T.alloc_l0c((BN, CH), "float32")
            else:
                a0 = T.alloc_l0a((BN, CH), dt)
                a1 = T.alloc_l0a((BN, CH), dt)
                a2 = T.alloc_l0a((BN, CH), dt)
                a_t = T.alloc_l0a((BN, BM), dt)
                bs0 = T.alloc_l0b((BM, CH), dt)
                bs1 = T.alloc_l0b((BM, CH), dt)
                bs2 = T.alloc_l0b((BM, CH), dt)
                b_k = T.alloc_l0b((BN, dim_qk), dt)   # resident, dQ's B operand
                dk_c0 = T.alloc_l0c((BN, CH), "float32")
                dk_c1 = T.alloc_l0c((BN, CH), "float32")
                dk_c2 = T.alloc_l0c((BN, CH), "float32")
                dv_c0 = T.alloc_l0c((BN, CH), "float32")
                dv_c1 = T.alloc_l0c((BN, CH), "float32")
            # ---- L0C (identical in both modes) ----
            st_c = T.alloc_l0c((BN, BM), "float32")
            dpt_c = T.alloc_l0c((BN, BM), "float32")
            dq_c = T.alloc_l0c((BM, dim_qk), "float32")
            if mode == "rot":
                dk_c = T.alloc_l0c((BN, dim_qk), "float32")
                dv_c = T.alloc_l0c((BN, dim_v), "float32")
            # ---- UB half tiles ----
            st_u = T.alloc_shared((HN, BM), "float32")
            dp_u = T.alloc_shared((HN, BM), "float32")
            p16_u = T.alloc_shared((HN, BM), dt)
            dsT_u = T.alloc_shared((HN, BM), dt)
            tail_u = T.alloc_shared((HN, dim_qk), "float32")
            tailv_u = T.alloc_shared((HN, dim_v), "float32")
            out_k = T.alloc_shared((HN, dim_qk), dt)
            out_v = T.alloc_shared((HN, dim_v), dt)
            # ---- per-iteration L1 + lse/delta: version A / B ----
            q_s0 = T.alloc_l1((BM, dim_qk), dt)
            qT_s0 = T.alloc_l1((dim_qk, BM), dt)
            do_s0 = T.alloc_l1((BM, dim_v), dt)
            doT_s0 = T.alloc_l1((dim_v, BM), dt)
            lse_u0 = T.alloc_shared((BM,), "float32")
            dlt_u0 = T.alloc_shared((BM,), "float32")
            pT_s0 = T.alloc_l1((BN, BM), dt)
            dsT_s0 = T.alloc_l1((BN, BM), dt)
            q_s1 = T.alloc_l1((BM, dim_qk), dt)
            qT_s1 = T.alloc_l1((dim_qk, BM), dt)
            do_s1 = T.alloc_l1((BM, dim_v), dt)
            doT_s1 = T.alloc_l1((dim_v, BM), dt)
            lse_u1 = T.alloc_shared((BM,), "float32")
            dlt_u1 = T.alloc_shared((BM,), "float32")
            pT_s1 = T.alloc_l1((BN, BM), dt)
            dsT_s1 = T.alloc_l1((BN, BM), dt)

            T.copy(k[b, n0:n0 + BN, h, :], k_s)
            T.copy(v[b, n0:n0 + BN, h, :], v_s)
            if mode == "rot":
                T.copy(k[b, n0:n0 + BN, h, :], kT_s, transpose=True)
            else:
                T.copy(k_s, b_k)          # ONCE per block: dQ's B operand
            if mode == "kchunk":
                T.copy(k_s[0:BN, 0:CH], kc0)          # ONCE per block: s's A
                T.copy(k_s[0:BN, CH:2 * CH], kc1)
                T.copy(k_s[0:BN, 2 * CH:3 * CH], kc2)
            if mode == "vkres":
                T.copy(v_s[0:BN, 0:CH], vc0)          # ONCE per block: dP's A
                T.copy(v_s[0:BN, CH:2 * CH], vc1)

            loop_st = T.max(0, T.floordiv(n0 - shift, BM)) if is_causal else 0
            loop_ed = -(-s_q // BM)
            n_it = loop_ed - loop_st
            n_half = (n_it + 1) // 2

            def ga_any(q_s, do_s):
                if mode == "rot":
                    ga_rot(k_s, v_s, q_s, do_s, a_k, b_lo, st_c, dpt_c, st_u, dp_u)
                elif mode == "chunk":
                    ga_chunk(k_s, v_s, q_s, do_s, a0, a1, a2, bs0, bs1, bs2,
                             st_c, dpt_c, st_u, dp_u)
                elif mode == "kchunk":
                    ga_kres(v_s, q_s, do_s, kc0, kc1, kc2, a_s, bs0, bs1, bs2,
                            st_c, dpt_c, st_u, dp_u)
                else:
                    ga_vres(k_s, q_s, do_s, vc0, vc1, a0, a1, bs0, bs1, bs2,
                            st_c, dpt_c, st_u, dp_u)

            def gb_any(pT, dsT, doT, qT, m0, clear):
                if mode == "rot":
                    gb_rot(pT, dsT, doT, qT, kT_s, a_k, a_t, b_hi,
                           dq_c, dk_c, dv_c, dq_acc, b, m0, h, clear)
                elif mode == "chunk":
                    gb_chunk(pT, dsT, doT, qT, a0, a1, a_t,
                             bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                             dv_c0, dv_c1, dq_acc, b, m0, h, clear)
                elif mode == "kchunk":
                    gb_kres(pT, dsT, doT, qT, a_s, a_t,
                            bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                            dv_c0, dv_c1, dq_acc, b, m0, h, clear)
                else:
                    gb_vres(pT, dsT, doT, qT, a0, a1, a_t,
                            bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                            dv_c0, dv_c1, dq_acc, b, m0, h, clear)

            for i in T.serial(n_half):
                kqA = loop_st + i * 2
                fills(q, dout, lse, delta, q_s0, do_s0, qT_s0, doT_s0,
                      lse_u0, dlt_u0, b, h, kqA * BM)
                if mode == "rot":
                    ga_rot(k_s, v_s, q_s0, do_s0, a_k, b_lo, st_c, dpt_c, st_u, dp_u)
                elif mode == "chunk":
                    ga_chunk(k_s, v_s, q_s0, do_s0, a0, a1, a2, bs0, bs1, bs2,
                             st_c, dpt_c, st_u, dp_u)
                elif mode == "kchunk":
                    ga_kres(v_s, q_s0, do_s0, kc0, kc1, kc2, a_s, bs0, bs1, bs2,
                            st_c, dpt_c, st_u, dp_u)
                else:
                    ga_vres(k_s, q_s0, do_s0, vc0, vc1, a0, a1, bs0, bs1, bs2,
                            st_c, dpt_c, st_u, dp_u)
                epilogue(sid, st_u, dp_u, p16_u, dsT_u, lse_u0, dlt_u0,
                         pT_s0, dsT_s0, n0, kqA * BM)
                if kqA > loop_st:
                    if mode == "rot":
                        gb_rot(pT_s1, dsT_s1, doT_s1, qT_s1, kT_s, a_k, a_t, b_hi,
                               dq_c, dk_c, dv_c, dq_acc, b, (kqA - 1) * BM, h, kqA - 1 == loop_st)
                    elif mode == "chunk":
                        gb_chunk(pT_s1, dsT_s1, doT_s1, qT_s1, a0, a1, a_t,
                                 bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                                 dv_c0, dv_c1, dq_acc, b, (kqA - 1) * BM, h, kqA - 1 == loop_st)
                    elif mode == "kchunk":
                        gb_kres(pT_s1, dsT_s1, doT_s1, qT_s1, a_s, a_t,
                                bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                                dv_c0, dv_c1, dq_acc, b, (kqA - 1) * BM, h, kqA - 1 == loop_st)
                    else:
                        gb_vres(pT_s1, dsT_s1, doT_s1, qT_s1, a0, a1, a_t,
                                bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                                dv_c0, dv_c1, dq_acc, b, (kqA - 1) * BM, h, kqA - 1 == loop_st)
                kqB = kqA + 1
                if kqB < loop_ed:
                    fills(q, dout, lse, delta, q_s1, do_s1, qT_s1, doT_s1,
                          lse_u1, dlt_u1, b, h, kqB * BM)
                    if mode == "rot":
                        ga_rot(k_s, v_s, q_s1, do_s1, a_k, b_lo, st_c, dpt_c, st_u, dp_u)
                    elif mode == "chunk":
                        ga_chunk(k_s, v_s, q_s1, do_s1, a0, a1, a2, bs0, bs1, bs2,
                                 st_c, dpt_c, st_u, dp_u)
                    elif mode == "kchunk":
                        ga_kres(v_s, q_s1, do_s1, kc0, kc1, kc2, a_s, bs0, bs1, bs2,
                                st_c, dpt_c, st_u, dp_u)
                    else:
                        ga_vres(k_s, q_s1, do_s1, vc0, vc1, a0, a1, bs0, bs1, bs2,
                                st_c, dpt_c, st_u, dp_u)
                    epilogue(sid, st_u, dp_u, p16_u, dsT_u, lse_u1, dlt_u1,
                             pT_s1, dsT_s1, n0, kqB * BM)
                    if mode == "rot":
                        gb_rot(pT_s0, dsT_s0, doT_s0, qT_s0, kT_s, a_k, a_t, b_hi,
                               dq_c, dk_c, dv_c, dq_acc, b, (kqB - 1) * BM, h, kqB - 1 == loop_st)
                    elif mode == "chunk":
                        gb_chunk(pT_s0, dsT_s0, doT_s0, qT_s0, a0, a1, a_t,
                                 bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                                 dv_c0, dv_c1, dq_acc, b, (kqB - 1) * BM, h, kqB - 1 == loop_st)
                    elif mode == "kchunk":
                        gb_kres(pT_s0, dsT_s0, doT_s0, qT_s0, a_s, a_t,
                                bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                                dv_c0, dv_c1, dq_acc, b, (kqB - 1) * BM, h, kqB - 1 == loop_st)
                    else:
                        gb_vres(pT_s0, dsT_s0, doT_s0, qT_s0, a0, a1, a_t,
                                bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                                dv_c0, dv_c1, dq_acc, b, (kqB - 1) * BM, h, kqB - 1 == loop_st)

            last = loop_ed - 1
            if (n_it % 2) == 1:
                if mode == "rot":
                    gb_rot(pT_s0, dsT_s0, doT_s0, qT_s0, kT_s, a_k, a_t, b_hi,
                           dq_c, dk_c, dv_c, dq_acc, b, last * BM, h, last == loop_st)
                elif mode == "chunk":
                    gb_chunk(pT_s0, dsT_s0, doT_s0, qT_s0, a0, a1, a_t,
                             bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                             dv_c0, dv_c1, dq_acc, b, last * BM, h, last == loop_st)
                elif mode == "kchunk":
                    gb_kres(pT_s0, dsT_s0, doT_s0, qT_s0, a_s, a_t,
                            bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                            dv_c0, dv_c1, dq_acc, b, last * BM, h, last == loop_st)
                else:
                    gb_vres(pT_s0, dsT_s0, doT_s0, qT_s0, a0, a1, a_t,
                            bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                            dv_c0, dv_c1, dq_acc, b, last * BM, h, last == loop_st)
            else:
                if mode == "rot":
                    gb_rot(pT_s1, dsT_s1, doT_s1, qT_s1, kT_s, a_k, a_t, b_hi,
                           dq_c, dk_c, dv_c, dq_acc, b, last * BM, h, last == loop_st)
                elif mode == "chunk":
                    gb_chunk(pT_s1, dsT_s1, doT_s1, qT_s1, a0, a1, a_t,
                             bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                             dv_c0, dv_c1, dq_acc, b, last * BM, h, last == loop_st)
                elif mode == "kchunk":
                    gb_kres(pT_s1, dsT_s1, doT_s1, qT_s1, a_s, a_t,
                            bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                            dv_c0, dv_c1, dq_acc, b, last * BM, h, last == loop_st)
                else:
                    gb_vres(pT_s1, dsT_s1, doT_s1, qT_s1, a0, a1, a_t,
                            bs0, bs1, bs2, b_k, dq_c, dk_c0, dk_c1, dk_c2,
                            dv_c0, dv_c1, dq_acc, b, last * BM, h, last == loop_st)

            kown = n0 + T.cast(sid, "int32") * HN
            if mode == "rot":
                T.dual_copy(dk_c, tail_u)
                T.dual_copy(dv_c, tailv_u)
                with T.SimtVF(threads=128):
                    for i, d in T.Parallel(HN, dim_qk):
                        out_k[i, d] = T.cast(tail_u[i, d] * SCALE, dt)
                    for i, d in T.Parallel(HN, dim_v):
                        out_v[i, d] = T.cast(tailv_u[i, d], dt)
                T.copy(out_k, dk[b, kown:kown + HN, h, :])
                T.copy(out_v, dv[b, kown:kown + HN, h, :])
            else:
                tk = T.alloc_shared((HN, CH), "float32")
                tv = T.alloc_shared((HN, CH), "float32")
                ok_c = T.alloc_shared((HN, CH), dt)
                ov_c = T.alloc_shared((HN, CH), dt)
                T.dual_copy(dk_c0, tk)
                with T.SimtVF(threads=128):
                    for i, d in T.Parallel(HN, CH):
                        ok_c[i, d] = T.cast(tk[i, d] * SCALE, dt)
                T.copy(ok_c, dk[b, kown:kown + HN, h, 0:CH])
                T.dual_copy(dk_c1, tk)
                with T.SimtVF(threads=128):
                    for i, d in T.Parallel(HN, CH):
                        ok_c[i, d] = T.cast(tk[i, d] * SCALE, dt)
                T.copy(ok_c, dk[b, kown:kown + HN, h, CH:2 * CH])
                T.dual_copy(dk_c2, tk)
                with T.SimtVF(threads=128):
                    for i, d in T.Parallel(HN, CH):
                        ok_c[i, d] = T.cast(tk[i, d] * SCALE, dt)
                T.copy(ok_c, dk[b, kown:kown + HN, h, 2 * CH:3 * CH])
                T.dual_copy(dv_c0, tv)
                with T.SimtVF(threads=128):
                    for i, d in T.Parallel(HN, CH):
                        ov_c[i, d] = T.cast(tv[i, d], dt)
                T.copy(ov_c, dv[b, kown:kown + HN, h, 0:CH])
                T.dual_copy(dv_c1, tv)
                with T.SimtVF(threads=128):
                    for i, d in T.Parallel(HN, CH):
                        ov_c[i, d] = T.cast(tv[i, d], dt)
                T.copy(ov_c, dv[b, kown:kown + HN, h, CH:2 * CH])

    return tilelang.compile(main, target="ascend")


# ---------------------------------------------------------------------------
def make_inputs(batch, s_q, s_kv, heads, dtype_name, seed=0, is_causal=True):
    dt = getattr(torch, dtype_name)
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(batch, s_q, heads, DQK, generator=g) * 0.5).to(dt)
    k = (torch.randn(batch, s_kv, heads, DQK, generator=g) * 0.5).to(dt)
    v = (torch.randn(batch, s_kv, heads, DV, generator=g) * 0.5).to(dt)
    dout = (torch.randn(batch, s_q, heads, DV, generator=g) * 0.5).to(dt)
    ref_dk, ref_dv, ref_dq, lse, delta = reference(q, k, v, dout, s_q, s_kv, heads,
                                                   dt, is_causal=is_causal)
    return dict(dt=dt, batch=batch, s_q=s_q, s_kv=s_kv, heads=heads, q=q, k=k, v=v,
                dout=dout, lse=lse, delta=delta, ref_dk=ref_dk, ref_dv=ref_dv,
                ref_dq=ref_dq)


def run_kernel(inp, mode):
    dev = "npu:0"
    batch, s_q, s_kv, heads = inp["batch"], inp["s_q"], inp["s_kv"], inp["heads"]
    dt = inp["dt"]
    dq_acc = torch.zeros(batch, s_q, heads, DQK, dtype=torch.float32, device=dev)
    dk = torch.zeros(batch, s_kv, heads, DQK, dtype=dt, device=dev)
    dv = torch.zeros(batch, s_kv, heads, DV, dtype=dt, device=dev)
    fn = build(batch, s_q, s_kv, heads, DQK, DV, inp["dt_name"], mode=mode,
               is_causal=inp["is_causal"])
    args = (inp["q"].to(dev), inp["k"].to(dev), inp["v"].to(dev), inp["dout"].to(dev),
            inp["lse"].to(dev), inp["delta"].to(dev), dq_acc, dk, dv)
    fn(*args)
    torch.npu.synchronize()
    return fn, args, {"dk": dk, "dv": dv, "dq": dq_acc}


def numeric_case(name, batch, s_q, s_kv, heads, dtype_name="bfloat16", is_causal=True):
    inp = make_inputs(batch, s_q, s_kv, heads, dtype_name, is_causal=is_causal)
    inp["dt_name"] = dtype_name
    inp["is_causal"] = is_causal
    ok = True
    for mode in MODES:
        _, _, got = run_kernel(inp, mode)
        line = [f"[{'MODE':4s}] {mode:5s} {name:26s}"]
        for tag in ("dk", "dv", "dq"):
            ref = inp["ref_" + tag].float()
            g = got[tag].cpu().float()
            rel = (g - ref).abs().max().item() / (ref.abs().max().item() or 1.0)
            line.append(f"{tag}={rel:.3e}")
            ok &= rel < 3e-2
        print(" ".join(line), flush=True)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} (both modes vs fp32 reference)", flush=True)
    return ok


def _ulp_stats(got, ref, dtype):
    """逐元素 ulp 差（相对该元素 dtype 的 ulp）。"""
    g = got.float()
    r = ref.float()
    info = torch.finfo(dtype)
    # ulp of r at its own magnitude: eps = 2**-(mantissa bits)
    mbits = 10 if dtype == torch.float16 else 7      # fp16 / bf16 stored mantissa
    mag = r.abs().clamp_min(info.tiny)
    exp = torch.floor(torch.log2(mag))
    ulp = torch.pow(2.0, exp - mbits)
    return ((g - r).abs() / ulp).max().item(), ((g - r).abs() > ulp).float().mean().item()


def parity_case(name, batch, s_q, s_kv, heads, dtype_name="bfloat16", is_causal=True):
    """`chunk` vs `rot` 在同输入上的逐元素 ulp 差（k_ulp ≤ 1 判据的预演）。"""
    inp = make_inputs(batch, s_q, s_kv, heads, dtype_name, is_causal=is_causal)
    inp["dt_name"] = dtype_name
    inp["is_causal"] = is_causal
    _, _, a = run_kernel(inp, "rot")
    _, _, c = run_kernel(inp, "chunk")
    dt = inp["dt"]
    ok = True
    for tag in ("dk", "dv"):
        g, r = c[tag].cpu(), a[tag].cpu()
        mx, frac = _ulp_stats(g, r, dt)
        exact = int((g == r).sum())
        tot = g.numel()
        print(f"[{'PASS' if mx <= 1.0 else 'FAIL'}] parity {name:24s} {tag}: "
              f"max_ulp={mx:.2f} frac_gt_1ulp={frac:.2e} bitwise={exact}/{tot}", flush=True)
        ok &= mx <= 1.0
    # dq 是跨 key 块的 store-atomic fp32 归约（到达序不定），只比相对误差
    g, r = c["dq"].cpu().float(), a["dq"].cpu().float()
    rel = (g - r).abs().max().item() / (r.abs().max().item() or 1.0)
    print(f"[INFO ] parity {name:24s} dq: rel={rel:.3e} (fp32 atomic, order-free)", flush=True)
    return ok


def iterations(inp, bn=BN, bm=BM):
    s_q, s_kv, shift = inp["s_q"], inp["s_kv"], inp["s_kv"] - inp["s_q"]
    n_q = -(-s_q // bm)
    tot = 0
    for kn in range(-(-s_kv // bn)):
        n0 = kn * bn
        st = max(0, (n0 - shift) // bm) if inp["is_causal"] else 0
        tot += max(0, max(n_q, st + 1) - st)
    return tot * inp["heads"] * inp["batch"]


def time_case(name, batch, s_q, s_kv, heads, dtype_name="bfloat16", reps=5,
              is_causal=True, need_ref=True, modes=None):
    if need_ref:
        inp = make_inputs(batch, s_q, s_kv, heads, dtype_name, is_causal=is_causal)
    else:
        dt = getattr(torch, dtype_name)
        g = torch.Generator().manual_seed(0)
        inp = dict(dt=dt, batch=batch, s_q=s_q, s_kv=s_kv, heads=heads,
                   q=(torch.randn(batch, s_q, heads, DQK, generator=g) * 0.5).to(dt),
                   k=(torch.randn(batch, s_kv, heads, DQK, generator=g) * 0.5).to(dt),
                   v=(torch.randn(batch, s_kv, heads, DV, generator=g) * 0.5).to(dt),
                   dout=(torch.randn(batch, s_q, heads, DV, generator=g) * 0.5).to(dt),
                   lse=torch.zeros(batch, heads, s_q),
                   delta=torch.zeros(batch, heads, s_q))
    inp["dt_name"] = dtype_name
    inp["is_causal"] = is_causal
    it = iterations(inp)
    out = {}
    for mode in (modes or MODES):
        fn, args, _ = run_kernel(inp, mode)
        best = float("inf")
        for _ in range(reps):
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            e0.record()
            fn(*args)
            e1.record()
            torch.npu.synchronize()
            best = min(best, e0.elapsed_time(e1))
        out[mode] = best
        print(f"[TIME] {mode:5s} {name:22s} B={batch} S={s_q}/{s_kv} H={heads} "
              f"iters={it} T={best:.3f} ms per-iter={best * 1e3 / it * 28:.3f} us",
              flush=True)
    for k in out:
        if k != "rot":
            print(f"[TIME] {k}/rot = {out[k] / out['rot']:.4f}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--numeric", action="store_true")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--timebig", action="store_true")
    a = ap.parse_args()
    if not (a.numeric or a.parity or a.time):
        a.numeric = a.parity = a.time = True

    if a.numeric:
        print("== numeric (chunk vs rot, both against the fp32 reference) ==", flush=True)
        numeric_case("1 key block / 1 iter", 1, 96, 96, 1)
        numeric_case("2 key blocks", 1, 128, 128, 1)
        numeric_case("tail blocks", 1, 320, 320, 2)
        numeric_case("4-D B=2 + tail", 2, 512, 512, 4)
        numeric_case("4-D B=2 non-causal", 2, 512, 512, 4, is_causal=False)
        numeric_case("S_kv > S_q (shift)", 1, 256, 384, 2)
    if a.parity:
        print("\n== parity (chunk vs rot, element-wise ulp) ==", flush=True)
        parity_case("2 key blocks", 1, 128, 128, 1)
        parity_case("tail blocks", 1, 320, 320, 2)
        parity_case("4-D B=2 + tail", 2, 512, 512, 4)
    if a.time:
        print("\n== time (same binary, same geometry) ==", flush=True)
        time_case("dense 8k-like", 2, 8192, 8192, 8)
        time_case("dense 4k-like", 2, 4096, 4096, 16)
    if a.timebig:
        print("\n== time at the production geometry (no reference) ==", flush=True)
        time_case("PROD ds-v3-b2-8k", 2, 8192, 8192, 128, reps=3, need_ref=False,
                  modes=("rot", "chunk"))
        time_case("PROD ds-v3-4k", 1, 4096, 4096, 128, reps=3, need_ref=False,
                  modes=("rot", "chunk"))
