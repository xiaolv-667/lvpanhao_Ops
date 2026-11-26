"""PL-950-simd-rope-pair-rotate: register-form RoPE for GPT-J pairs and small-half NeoX.
First verified: TileLang ascend 0.1.15 / CANN 9.2.1 runtime, Ascend950PR_9579.

Rotary position embedding rotates, per head, either adjacent element pairs
(GPT-J: ``(2k, 2k+1)``) or two halves ``half`` lanes apart (NeoX).  The
per-lane (SIMT) form costs two scalar UB loads per cosine, two per data pair,
two scalar stores and a read/write barrier per iteration; on 950PR that made
RoPE's 16-bit regions vector-pipe bound (vec ratio 0.83 for GPT-J, 0.75 for
phi-2's ``half=16``), and both fell back to SIMT because the existing path
required ``half % 64 == 0``.

One 64-lane fp32 register holds a whole head-rotary block (``2*half <= 64``
columns), and ``vselr`` supplies the partner lane, so both conventions become
the same three-instruction rotate with a per-row pattern:

    xv = vcvt(vld(x_ub[i, h*dim], dist="UNPK_B16"), "float32", part=0)
    xs = vselr(xv, idx)                     # idx[j] = j^1  (GPT-J)
                                            # idx[j] = j+half / j-half (NeoX)
    y  = vmula(vmul(xv, cs2), xs, sn2)      # cs2 = [c0,c0,c1,c1,...]
                                            # sn2 = [-s0,+s0,-s1,+s1,...]
    vsts(x_ub[i, h*dim], vcvt(y, dt, part=0, sat=False),
         update_mask(2*half, 32), "PK_B32")

``x[c]*cos + x_partner*sign*sin`` covers both rows of the rotation, so the two
extra multiplies and the subtraction of the textbook form disappear.
``vcvt(part=0)`` leaves one narrowed value per 32-bit word and
``vsts(dist="PK_B32")`` packs those words dense -- hence the **32-bit** lane
mask (see CONST-950-vcvt-narrow-store-pack-b32).  The mask is limited to
``2*half`` so unrotated columns keep their loaded value.

Measured (950PR, task rope_perf5): GPT-J 6b prefill 78.6 -> 60.4 us end to end,
phi-2 query-only 12.6 -> 10.5 us (production report numbers; the rotate pass
itself is ~8.1 ns per 64-column head row, i.e. ~2 cycles per instruction).

Preconditions (silent device error 507035 otherwise):
  * ``2*half <= 64`` and a 64-column load window that stays inside the chunk
    (``dim >= 64``);
  * the head base must be 32 B aligned: ``(dim * itemsize) % 32 == 0``.

Run: python PL-950-simd-rope-pair-rotate.py   (prints PASS per case)
"""

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

_DT = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def kernel(tokens, half, dim, mode, dtype):
    lanes = 64
    two = 2 * half

    @T.prim_func
    def main(
        x: T.Tensor((tokens, 2 * dim), dtype),
        cos: T.Tensor((tokens, half), dtype),
        sin: T.Tensor((tokens, half), dtype),
        out: T.Tensor((tokens, 2 * dim), dtype),
    ) -> None:
        with T.Kernel(1):
            x_ub = T.alloc_shared((tokens, 2 * dim), dtype)
            cs2 = T.alloc_shared((tokens, lanes), dtype)
            sn2 = T.alloc_shared((tokens, lanes), dtype)
            idx_ub = T.alloc_shared((lanes,), "int32")
            T.copy(x, x_ub)
            with T.SimtVF(threads=128):
                for j in T.Parallel(lanes):
                    if mode == "gptj":
                        idx_ub[j] = j ^ 1
                    else:
                        idx_ub[j] = ((j + half) if j < half
                                     else ((j - half) if j < 2 * half else j))
                for i, j in T.Parallel(tokens, lanes):
                    if mode == "gptj":
                        kk = j % two
                        cs2[i, j] = cos[i, kk // 2]
                        sn2[i, j] = (-sin[i, kk // 2]) if kk % 2 == 0 else sin[i, kk // 2]
                    else:
                        if j < half:
                            cs2[i, j] = cos[i, j]
                            sn2[i, j] = -sin[i, j]
                        elif j < 2 * half:
                            cs2[i, j] = cos[i, j - half]
                            sn2[i, j] = sin[i, j - half]
                        else:
                            cs2[i, j] = T.cast(1.0, dtype)
                            sn2[i, j] = T.cast(0.0, dtype)
            with T.SimdVF():
                m32 = T.simd.update_mask(2 * half, 32)
                idx = T.simd.vld(idx_ub[0])
                acc = T.simd.alloc_local((1,), "float32")
                for i in T.serial(tokens):
                    c2 = T.simd.vcvt(T.simd.vld(cs2[i, 0], dist="UNPK_B16"),
                                     "float32", part=0)
                    s2 = T.simd.vcvt(T.simd.vld(sn2[i, 0], dist="UNPK_B16"),
                                     "float32", part=0)
                    for h in T.serial(2):
                        xv = T.simd.vcvt(T.simd.vld(x_ub[i, h * dim], dist="UNPK_B16"),
                                         "float32", part=0)
                        xs = T.simd.vselr(xv, idx)
                        acc[0] = T.simd.vmul(xv, c2)
                        T.simd.vmula(acc[0], xs, s2)
                        T.simd.vsts(x_ub[i, h * dim],
                                    T.simd.vcvt(acc[0], dtype, part=0, sat=False),
                                    m32, "PK_B32")
            T.copy(x_ub, out)

    return tilelang.compile(main, target="ascend", out_idx=[3])


def ref(x, cos, sin, half, mode):
    x = x.float()
    h = x.reshape(x.shape[0], 2, -1)
    rot, rest = h[:, :, : 2 * half], h[:, :, 2 * half:]
    if mode == "gptj":
        e, o = rot[..., 0::2], rot[..., 1::2]
        c, s = cos.float().unsqueeze(1), sin.float().unsqueeze(1)
        y = torch.stack((e * c - o * s, o * c + e * s), dim=-1).flatten(-2)
    else:
        lo, hi = rot[..., :half], rot[..., half:]
        c, s = cos.float().unsqueeze(1), sin.float().unsqueeze(1)
        y = torch.cat((lo * c - hi * s, hi * c + lo * s), dim=-1)
    return torch.cat((y, rest), dim=-1).reshape(x.shape).to(x.dtype)


def main():
    ok = True
    for mode, tokens, half, dim, dtype in [
        ("gptj", 8, 32, 256, "float16"),   # GPT-J 6b shape (head_size 256, rotary 64)
        ("gptj", 8, 12, 64, "float16"),    # partial rotary
        ("neox", 8, 16, 80, "bfloat16"),   # phi-2 shape (head_size 80, rotary 32)
        ("neox", 8, 16, 64, "float16"),
    ]:
        torch.manual_seed(0)
        x = torch.randn(tokens, 2 * dim, dtype=torch.float32).to(_DT[dtype])
        ang = torch.rand(tokens, half) * 6.28
        cos = ang.cos().to(_DT[dtype])
        sin = ang.sin().to(_DT[dtype])
        got = kernel(tokens, half, dim, mode, dtype)(
            x.npu(), cos.npu(), sin.npu()).cpu()
        torch.npu.synchronize()
        want = ref(x, cos, sin, half, mode)
        atol = 1e-3 if dtype == "float16" else 1.6e-2
        d = (got.float() - want.float()).abs().max().item()
        good = d <= atol
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {mode} half={half} dim={dim} "
              f"{dtype} max_abs_diff={d:.3g}")
    print("[PROBE_PASS]" if ok else "[PROBE_FAIL]")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
