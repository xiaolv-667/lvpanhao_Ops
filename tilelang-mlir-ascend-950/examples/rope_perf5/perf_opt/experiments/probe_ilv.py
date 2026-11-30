"""Probe: adjacent-pair (GPT-J) and 16-lane-shift (small-half NeoX) SIMD rotation.

Validates, in one device build, the two register forms the round-5 kernel would
use, against a torch fp32 reference:

  GPT-J   y[2k] = x[2k]*c[k] - x[2k+1]*s[k]
          y[2k+1] = x[2k+1]*c[k] + x[2k]*s[k]

  NeoX     (half = 16, the phi-2 shape)
          y[k]    = x[k]*c[k] - x[k+16]*s[k]
          y[k+16] = x[k+16]*c[k] + x[k]*s[k]

Both are one 64-lane fp32 register per head-rotary block:

  xv = vcvt(vld(x_ub[i, h*dim], dist="UNPK_B16"), "float32", part=0)   # 64 columns
  xs = vselr(xv, idx)          # swap adjacent lanes / shift by half lanes
  y  = vmula(vmul(xv, cs2), xs, sn2)
  vsts(x_ub[i, h*dim], vcvt(y, dt, part=0, sat=False), m32, "PK_B32")

with the doubled / signed pattern built once per row in a SIMT pass.

    python probe_ilv.py            # prints PASS/FAIL per case and the device source
"""

import argparse
import sys

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401

_DT = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def kernel(tokens, half, dim, modes, dtype):
    """One kernel per (mode) so a failure names its form."""
    lanes = 64
    two = 2 * half
    dt = dtype

    def build(mode):
        @T.prim_func
        def main(
            x: T.Tensor((tokens, 2 * dim), dt),
            cos: T.Tensor((tokens, half), dt),
            sin: T.Tensor((tokens, half), dt),
            out: T.Tensor((tokens, 2 * dim), dt),
        ) -> None:
            with T.Kernel(1) as bx:
                x_ub = T.alloc_shared((tokens, 2 * dim), dt)
                cs2 = T.alloc_shared((tokens, lanes), dt)
                sn2 = T.alloc_shared((tokens, lanes), dt)
                idx_ub = T.alloc_shared((lanes,), "int32")
                T.copy(x, x_ub)
                with T.SimtVF(threads=128):
                    for j in T.Parallel(lanes):
                        if mode == "gptj":
                            idx_ub[j] = j ^ 1
                        else:
                            idx_ub[j] = (j + half) if j < half else ((j - half) if j < 2 * half else j)
                    for i, j in T.Parallel(tokens, lanes):
                        if mode == "gptj":
                            kk = j % two
                            cs2[i, j] = cos[i, kk // 2]
                            sn2[i, j] = (-sin[i, kk // 2]) if (kk % 2 == 0) else sin[i, kk // 2]
                        else:
                            if j < half:
                                cs2[i, j] = cos[i, j]
                                sn2[i, j] = -sin[i, j]
                            elif j < 2 * half:
                                cs2[i, j] = cos[i, j - half]
                                sn2[i, j] = sin[i, j - half]
                            else:
                                cs2[i, j] = T.cast(1.0, dt)
                                sn2[i, j] = T.cast(0.0, dt)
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
                            T.simd.vsts(
                                x_ub[i, h * dim],
                                T.simd.vcvt(acc[0], dt, part=0, sat=False),
                                m32, "PK_B32",
                            )
                T.copy(x_ub, out)

        return tilelang.compile(main, target="ascend", out_idx=[3])

    return build(modes)


def ref(x, cos, sin, half, mode):
    x = x.float()
    h = x.reshape(x.shape[0], 2, -1)
    rot = h[:, :, : 2 * half]
    rest = h[:, :, 2 * half:]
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-src", action="store_true")
    args = ap.parse_args()
    ok = True
    cases = [
        # mode, tokens, half, dim, dtype
        ("gptj", 8, 32, 256, "float16"),
        ("gptj", 8, 12, 64, "float16"),   # partial rotary, lanes >= 2*half
        ("neox", 8, 16, 80, "bfloat16"),  # phi-2 shape
        ("neox", 8, 16, 64, "float16"),
    ]
    for mode, tokens, half, dim, dtype in cases:
        torch.manual_seed(0)
        x = torch.randn(tokens, 2 * dim, dtype=torch.float32).to(_DT[dtype])
        ang = torch.rand(tokens, half) * 6.28
        cos = ang.cos().to(_DT[dtype])
        sin = ang.sin().to(_DT[dtype])
        try:
            fn = kernel(tokens, half, dim, mode, dtype)
            if args.dump_src:
                src = fn.get_kernel_source()
                print(src)
            got = fn(x.to("npu"), cos.to("npu"), sin.to("npu")).cpu()
            torch.npu.synchronize()
            want = ref(x, cos, sin, half, mode)
            atol = 1e-3 if dtype == "float16" else 1.6e-2
            d = (got.float() - want.float()).abs().max().item()
            good = d <= atol
            ok &= good
            print(f"[{'PASS' if good else 'FAIL'}] {mode} tokens={tokens} half={half} "
                  f"dim={dim} {dtype} max_abs_diff={d:.3g}")
        except Exception as exc:  # noqa: BLE001 - probe
            ok = False
            print(f"[FAIL] {mode} half={half} dim={dim} {dtype}: "
                  f"{type(exc).__name__}: {str(exc)[:400]}")
    print("[PROBE_PASS]" if ok else "[PROBE_FAIL]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
