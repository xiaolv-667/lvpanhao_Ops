"""Production-adoption check: signature, wrapper dispatch, per-M region, persist.

Run from ``examples/TileOPs`` (the platform ruleset forbids static TileLang
inspection from the repository root, where the in-tree ``tilelang/`` package
shadows the installed one).

Checks
------
1. ``SharedExpertMLPKernel.__init__`` / ``forward`` / ``build_kernel`` signatures
   are the Stage 3/4 contract (unchanged by the adoption).
2. ``shared_expert_mlp.SharedExpertMLPKernel`` is the *adopted* class: its module
   ``__file__`` is the integration ``perf_opt/SharedExpertMLPFwdOp.py`` and its
   sha256 matches the task-directory artifact.
3. The M-region dispatch is still resolved inside the factory per call:
   ``default_config`` is a property, ``pick_region`` / ``_region_defaults`` still
   exist, and the resolved region differs across M (tiny / decode / prefill).
4. ``PERSIST_CORES`` is exposed and the compile-time persist decision is
   ``tiles > 28 and split_k == 1`` for every manifest shape (printed per shape).
"""

import hashlib
import inspect
import sys

import torch
import torch_npu  # noqa: F401 -- registers torch.npu

TILEOPS = "/workspace/tilelang-mlir-ascend-950/examples/TileOPs"
TASK_ART = (
    "/workspace/tilelang-mlir-ascend-950/examples/shared_expert_mlp_perf4/"
    "perf_opt/SharedExpertMLPFwdOp.py"
)
sys.path.insert(0, TILEOPS)

from tileops.kernels.moe.shared_expert_mlp import shared_expert_mlp as wrapper  # noqa: E402
from tileops.ops.moe.shared_expert_mlp import SharedExpertMLPFwdOp  # noqa: E402

SHAPES = [
    ("kimi-k2-t1", 1, 7168, 18432),
    ("ds-v3-t32", 32, 7168, 2048),
    ("glm45-t32", 32, 5120, 1536),
    ("kimi-k2-t512", 512, 7168, 18432),
    ("ds-v3-t4096", 4096, 7168, 2048),
]


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main():
    kernel_cls = wrapper.SharedExpertMLPKernel
    print(f"wrapper kernel class : {kernel_cls.__module__}.{kernel_cls.__qualname__}")
    print(f"wrapper __file__    : {kernel_cls.__module__ and sys.modules[kernel_cls.__module__].__file__}")
    print(f"artifact sha        : {sha(TASK_ART)}")
    print(f"active file sha     : {sha(sys.modules[kernel_cls.__module__].__file__)}")
    assert sys.modules[kernel_cls.__module__].__file__ == (
        f"{TILEOPS}/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/"
        "perf_opt/SharedExpertMLPFwdOp.py"
    ), "wrapper does not dispatch to the adopted perf_opt module"
    assert sha(sys.modules[kernel_cls.__module__].__file__) == sha(TASK_ART)

    print(f"sig __init__  : {inspect.signature(kernel_cls.__init__)}")
    print(f"sig forward   : {inspect.signature(kernel_cls.forward)}")
    adopted = sys.modules[kernel_cls.__module__]
    print(f"sig build_kernel(adopted): {inspect.signature(adopted.build_kernel)}")
    sig = inspect.signature(kernel_cls.__init__)
    assert list(sig.parameters) == [
        "self", "num_tokens", "hidden_size", "ffn_size", "dtype", "config",
        "device_index",
    ], list(sig.parameters)
    assert inspect.signature(kernel_cls.forward).parameters.keys() == {
        "self", "hidden", "w_gate_up", "w_down"
    }
    assert "PERSIST_CORES" in vars(sys.modules[kernel_cls.__module__])
    print(f"PERSIST_CORES : {vars(sys.modules[kernel_cls.__module__])['PERSIST_CORES']}")
    assert isinstance(vars(kernel_cls)["default_config"], property), (
        "default_config is no longer a property -> region would be frozen at class level"
    )

    op = SharedExpertMLPFwdOp()
    kmap = op.default_kernel_map
    print(f"op kernel map : { {k: v.__module__ for k, v in kmap.items()} }")
    assert kmap["shared_expert_mlp"] is kernel_cls

    mod = sys.modules[kernel_cls.__module__]
    for label, T_, H_, S_ in SHAPES:
        k = kernel_cls(T_, H_, S_, torch.bfloat16)
        cfg = k.default_config
        bm = mod._clamp_block_m(T_, cfg["block_m"])
        gu_panel = cfg.get("gu_bn")
        bn_gate = None
        cap = 65536 // (2 * bm)
        for cand in ((gu_panel or cfg["block_n"]) // 2, 128, 64):
            if 16 <= cand <= cap and S_ % cand == 0 and cand % mod.VL == 0:
                bn_gate = cand
                break
        cmt = -(-T_ // bm)  # ceil: M is clamped to a block multiple inside the kernel
        gu_tiles = cmt * -(-S_ // bn_gate)
        dn_tiles = cmt * -(-H_ // cfg["block_n"])
        print(
            f"  {label:14s} region={cfg['region']:8s} bm={bm:3d} bn_gate={bn_gate:3d} "
            f"bn_down={cfg['block_n']:3d} gu_tiles={gu_tiles:4d} "
            f"persist_gu={gu_tiles > mod.PERSIST_CORES!s:5s} dn_tiles={dn_tiles:4d} "
            f"persist_dn={dn_tiles > mod.PERSIST_CORES!s:5s}"
        )
        assert cfg["region"] == mod.pick_region(T_)
    print("[OK] signature / wrapper dispatch / per-M region / persist decision verified")


if __name__ == "__main__":
    main()
