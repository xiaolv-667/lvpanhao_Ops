"""Bench one dq-grouping configuration (main / zero / reduce phases, events).

Companion to ``design_probe_dqgroup_make.py`` / ``_run_ab.py``.

Why a custom runner (not ``mla_bwd_case.py``)
---------------------------------------------
The grouped scheme sizes the dq accumulator ``(dq_groups * total_q, heads, dim_qk)``
and needs a G-way reduction after the main pass; the stock harness hard-codes a
``(total_q, heads, dim_qk)`` accumulator and the production land kernel.  This
runner reproduces the same call sequence but parameterises ``dq_groups``:

    prep(o, do)
    zero (dq_groups * total_q, H, D)            (one ZerosLike, scales with G)
    N x _bwd_main
    reduce over the G bands  ->  dq = (sum * scale).to(dtype)

Timing is ``time.perf_counter`` around the launches + ``torch.npu.synchronize()``
(events): the platform's msprof DBI aborts (exit -11) on ``ds-v3-mixed``, so the
task's events口径 is used.  Main and reduce are timed separately; the zeroing
is timed once and reported so ``total = zero + main + reduce`` is explicit.

Usage (single config, JSON to stdout):
    python design_probe_dqgroup_case.py --impl <path|baseline> \
        --case ds-v3-mixed-bfloat16 --inputs /workspace/mla_bwd_opt/inputs/...pt \
        --dq-groups 4 --repeat 3
"""

import argparse
import importlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

# HERE = .../tilelang-mlir-ascend-950/examples/mla_varlen_bwd/_bwd_kernel/history_version
TILEOPS_ROOT = Path(__file__).resolve().parents[3] / "examples" / "TileOPs"
if not TILEOPS_ROOT.is_dir():
    TILEOPS_ROOT = Path("/workspace/tilelang-mlir-ascend-950/examples/TileOPs")
for p in (str(TILEOPS_ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

BASELINE_PACKAGE = (
    "tileops.kernels.attention.mla_varlen_bwd.mla_varlen_bwd_kernel.perf_opt"
)
BASELINE_MODULE = BASELINE_PACKAGE + "._bwd_kernel"
INPUT_KEYS = ("do", "q", "k", "v", "o", "lse", "cu_q", "cu_kv")


def _torch_dtype(name):
    return getattr(torch, str(name).split(".")[-1])


def load_impl(spec):
    if spec == "baseline":
        module = importlib.import_module(BASELINE_MODULE)
        return module, "baseline", str(Path(module.__file__).resolve())
    path = Path(spec).resolve()
    if not path.is_file():
        raise SystemExit(f"--impl: {path} is not a file")
    spec_obj = importlib.util.spec_from_file_location("dqgroup_candidate", path)
    module = importlib.util.module_from_spec(spec_obj)
    sys.modules["dqgroup_candidate"] = module
    spec_obj.loader.exec_module(module)
    return module, path.name, str(path)


def build(module, kwargs, total_kv, dq_groups):
    """``build_kernel`` of one impl; pass ``dq_groups`` only where accepted."""
    fn = getattr(module, "build_kernel")
    import inspect
    if "dq_groups" in inspect.signature(fn).parameters:
        return fn(
            len(kwargs["q_lens"]), kwargs["heads"], kwargs["dim_qk"], kwargs["dim_v"],
            kwargs["is_causal"], kwargs["scale"], kwargs["dtype_name"], total_kv,
            dq_groups=dq_groups,
        )
    if dq_groups != 1:
        raise SystemExit(
            f"{module.__name__}.build_kernel has no dq_groups and G={dq_groups}")
    return fn(
        len(kwargs["q_lens"]), kwargs["heads"], kwargs["dim_qk"], kwargs["dim_v"],
        kwargs["is_causal"], kwargs["scale"], kwargs["dtype_name"], total_kv,
    )


def _sync():
    torch.npu.synchronize()


def bench(module, label, kwargs, tensors, dq_groups, repeat=3, keep=False):
    """Run one impl ``repeat`` times; return per-phase medians + optional tensors."""
    batch = len(kwargs["q_lens"])
    heads, dim_qk, dim_v = kwargs["heads"], kwargs["dim_qk"], kwargs["dim_v"]
    dtype_name = kwargs["dtype_name"]
    scale = kwargs["scale"]
    tdt = _torch_dtype(dtype_name)
    q, k, v, o, do = (tensors[n] for n in ("q", "k", "v", "o", "do"))
    lse, cu_q, cu_kv = tensors["lse"], tensors["cu_q"], tensors["cu_kv"]
    total_q = int(q.shape[0])
    total_kv = int(k.shape[0])

    pkg = importlib.import_module(BASELINE_PACKAGE)
    delta_factory = getattr(module, "_delta_kernel", pkg._delta_kernel)
    prep = delta_factory(batch, heads, dim_v, 0, dtype_name)
    fn, plan, _cfg = build(module, kwargs, total_kv, dq_groups)
    h_off = torch.tensor([l.head_off for l in plan.launches],
                         dtype=torch.int32, device=q.device)

    delta = prep(o, do)
    _sync()
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    def launch_main(buf):
        for index in range(len(plan.launches)):
            fn(q, k, v, do, lse, delta, cu_q, cu_kv, buf, dk, dv,
               h_off[index:index + 1])

    # ---- warm-up: first launch loads the compiled module to the device ----
    scratch = torch.zeros((dq_groups * total_q, heads, dim_qk),
                          dtype=torch.float32, device=q.device)
    launch_main(scratch)
    _sync()
    _ = (scratch.view(dq_groups, total_q, heads, dim_qk).sum(dim=0) * scale).to(tdt)
    _sync()

    # ---- zero (scales with G): steady-state zero_ of the cached buffer ----
    zero_us = []
    for _ in range(repeat):
        _sync(); t0 = time.perf_counter()
        scratch.zero_()
        _sync(); zero_us.append((time.perf_counter() - t0) * 1e6)

    # ---- main (exclude the zeroing) -------------------------------------
    main_us = []
    for r in range(repeat):
        scratch.zero_()
        _sync(); t0 = time.perf_counter()
        launch_main(scratch)
        _sync(); main_us.append((time.perf_counter() - t0) * 1e6)

    # ---- reduce over the G bands ----------------------------------------
    def reduce_():
        bands = scratch.view(dq_groups, total_q, heads, dim_qk)
        acc = bands.sum(dim=0) if dq_groups > 1 else bands[0]
        return (acc * scale).to(tdt)

    red_us = []
    dq = None
    for _ in range(repeat):
        _sync(); t0 = time.perf_counter()
        dq = reduce_()
        _sync(); red_us.append((time.perf_counter() - t0) * 1e6)

    if keep:  # a clean, correctness-usable dq from a fresh zeroed accumulator
        scratch.zero_(); launch_main(scratch); _sync()
        dq = reduce_(); _sync()

    out = {
        "label": label,
        "dq_groups": dq_groups,
        "zero_us": round(statistics.median(zero_us), 1),
        "main_us": round(statistics.median(main_us), 1),
        "reduce_us": round(statistics.median(red_us), 1),
        "main_runs_us": [round(x, 1) for x in main_us],
        "total_us": round(statistics.median(zero_us) + statistics.median(main_us)
                          + statistics.median(red_us), 1),
        "scratch_bytes": dq_groups * total_q * heads * dim_qk * 4,
        "total_q": total_q,
        "total_kv": total_kv,
        "heads": heads,
        "dim_qk": dim_qk,
        "dim_v": dim_v,
        "launches": len(plan.launches),
    }
    if keep:
        out["_dq"] = dq
        out["_dk"] = dk
        out["_dv"] = dv
    del scratch, delta, dk, dv
    torch.npu.empty_cache()
    return out


def load_tensors(inputs_path):
    payload = torch.load(inputs_path, weights_only=False)
    meta = payload["_meta"]
    kwargs = dict(meta["kwargs"])
    kwargs["dtype"] = _torch_dtype(kwargs["dtype"])
    kwargs["dtype_name"] = str(kwargs["dtype"]).split(".")[-1]
    kwargs["scale"] = kwargs["dim_qk"] ** -0.5 if kwargs.get("sm_scale") is None \
        else kwargs["sm_scale"]
    tensors = {key: payload[key].to("npu") for key in INPUT_KEYS}
    return kwargs, tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", default="baseline")
    parser.add_argument("--case", default="ds-v3-mixed-bfloat16")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--dq-groups", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    module, label, path = load_impl(args.impl)
    kwargs, tensors = load_tensors(args.inputs)
    # stride used by the iteration/atomic-byte model
    res = bench(module, label, kwargs, tensors, args.dq_groups, repeat=args.repeat)
    res["impl_path"] = path
    res["case"] = args.case
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
