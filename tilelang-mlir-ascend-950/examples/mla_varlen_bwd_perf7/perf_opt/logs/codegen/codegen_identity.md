# Codegen identity: rank-2 cross-stride region atomic vs the 4-D form

**Question (task perf7).** The team-experience lever says: replace the 4-D/3-D
`dq_acc[b, m0:m0+BM, h, :]` store-atomic target (two fixed indices) with a
**rank-2** strided-region target `dq2d[b*S_q+m0, h*D:(h+1)*D]` on the
`(B·S, H·D)` view, and the atomic unit price drops ~224 → ~32 ns/row (2.9× in
the dq atomic).

**Method.** Build the *production* factory and the *final candidate* factory for
the same geometry and compare `kernel.get_kernel_source()` byte-for-byte.  This
is the generated device code (the C/C++ handed to `bishengir-compile`), so an
identical source ⇒ identical binary ⇒ identical runtime, and an identical
`asc_copy_l0c2gm` descriptor ⇒ the atomic is lowered the same way.

Probes (kept in `logs/codegen/`):

* `probe_final_codegen.py` — dense `(B=1,S=128,H=4,D=192/128)`, varlen
  `(B=2,total_kv=4096,H=4,D=192/128)` → `identity_h4.log`.
* `probe_final_big.py` — dense `(B=2,S=8192,H=128)`, varlen `(B=8,total_kv=32768,H=128)`
  → `identity_h128.log`.

**Result.**

| operator | geometry | generated source byte-identical |
|---|---|---|
| dense  | H=4   | **yes** (`identity_h4.log`) |
| dense  | H=128, B=2, S=8192 (production ds-v3-b2-8k) | **yes** (`identity_h128.log`) |
| varlen | H=4   | **yes** (`identity_h4.log`) |
| varlen | H=128, total_kv=32768 (production slab) | **yes** (`identity_h128.log`) |

The atomic emission is one `asc_copy_l0c2gm` per `GB`, e.g. for dense H=4:

```
asc_set_atomic_add_float();
asc_set_l0c_copy_nz_para(1, 0, 0);
asc_copy_l0c2gm(&dq_acc[...], l0c, 192, 64, 768, 64, ...);   // lenBurst=192=D,
asc_set_atomic_none();                                        // nBurst=64=BM,
                                                              // dstStride=768=H*D
```

i.e. the **existing 4-D form already lowers to 64 bursts of 192 contiguous
floats each** — one *per-row region* atomic with the head's `D` contiguous, which
is exactly the "rank-2 cross-stride region" shape the lever asks for.  The rank-2
view changes nothing in the instruction, descriptor, burst count or address
arithmetic.

**Conclusion.** On this toolchain (tilelang 0.1.15 / CANN 9.2.1 / compiler
12.3.0) the dQ atomic is **already correctly lowered**; the rank-2 rewrite is a
codegen no-op.  A 224 ns/row → 32 ns/row win is therefore not available from this
change here (the team result is a different toolchain/version's lowering).  The
dQ store-atomic remains the measured bottleneck (`~81.5 ms` of the varlen mixed
call, 33.6% of AIC idle) but it is not addressable by the rank-2 target.

**Note on an earlier variant.** Expressing the rank-2 target via an *in-kernel*
`T.view(dq_acc, (B*S, H*D))` also reproduces the identical instruction at H=4,
but at the H=128 production geometry it trips a compile-time
`Literal value 12884901888 exceeds maximum of int32` in the view's index
arithmetic.  The delivered candidate therefore uses the **host-side** rank-2
signature (a zero-copy `reshape` adapter in the factory keeps the public
contract), which compiles and is byte-identical at H=128.
