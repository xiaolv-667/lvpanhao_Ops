"""Correctness tests for MoEGroupedGemmFwdOp (NPU).

Ported from the GPU TileOPs ``tests/ops/test_moe_staged.py`` -- the
``MoEGroupedGemmFwdOp`` cases only.  That GPU file is shared by the whole staged
MoE boundary (``MoEPrePermuteFwdOp``, ``MoEPostPermuteFwdOp``,
``MoEExpertMLPFwdOp``, the kernel-registry / candidate-protocol tests and the
``out``-aliasing workspace suite), which are not migrated yet, so their cases are
not ported.

NPU adaptations (T1-T4):

- T1: every tensor comes from ``MoEGroupedGemmWorkload.gen_inputs`` (device from
  the device backend) or is created with ``_device()``; no ``run_device()``.
- T2: the GPU file marks the grouped-GEMM cases with CUDA SM architecture marks
  (``sm80``/``sm86``/``sm89``/``sm90``, plus ``cuda_only`` on the DLPack overlap
  case) to pick the WGMMA template or the MMA tiles.  The NPU has one kernel
  class, so the architecture parametrization collapses to a single run.
- T3/T4: the GPU file has no ``tune`` parametrization and no autotune try/except
  -- nothing to remove.
- The GPU ``op.key_for(...)`` candidate screening is ``MoEGroupedGemmKernel.refusal``
  on the NPU (the op calls the same screening before it builds a kernel).
- ``out`` is keyword-only on the NPU and the GPU case that passed it positionally
  is dropped; ``bias`` takes the GPU's keyword-only slot as the fourth positional
  argument (see the op docstring).

Tolerances are the GPU ``MoEGroupedGemmWorkload.verification`` bounds, applied to
the rows the layout defines (``valid_rows``): ``rtol = 1e-3`` / ``atol = 1e-2``
for an fp32 output and ``rtol = 2e-2`` / ``atol = 1e-1`` for the operand dtype,
with the reference accumulating in fp32.
"""

import pytest
import torch

from tileops.device import get_device_backend
from tileops.kernels.moe.moe_grouped_gemm import MGroupedGemmCall, MoEGroupedGemmKernel
from tileops.ops.moe.moe_grouped_gemm import (
    ContiguousLayoutSpec,
    MoEGroupedGemmFwdOp,
    layout_spec_from_manifest,
)
from tileops.testing.moe_reference import ref_moe_grouped_gemm, valid_rows
from tileops.testing.test_base import TestBase
from tileops.workloads.moe import MoEGroupedGemmFwdFixture, MoEGroupedGemmWorkload

# The GPU ``MoEGroupedGemmWorkload.verification`` elementwise bounds.
_ATOL = 1e-1
_RTOL = 2e-2
_ATOL_FP32 = 1e-2
_RTOL_FP32 = 1e-3

_TIGHT_MOE_GROUPED_GEMM = {
    "contiguous": {"packing": "tight", "metadata_kind": "physical_psum", "alignment": 1}
}


def _device():
    """The device name every manually created tensor goes on (T1)."""
    return get_device_backend().name


def _aligned(metadata_kind: str) -> dict:
    return {"contiguous": {"packing": "aligned", "metadata_kind": metadata_kind, "alignment": 128}}


class MoEGroupedGemmFwdTest(MoEGroupedGemmWorkload, TestBase):
    """``TestBase`` view of the workload, comparing only the rows the layout defines.

    The GPU compared through ``MoEGroupedGemmWorkload.verification``: the rows an
    aligned layout pads with and a masked slab's rows past its valid count hold
    unspecified values, so the comparison masks them out.  That mask is
    ``tileops.testing.moe_reference.valid_rows``, and the tolerance is the GPU's
    per-dtype bound.
    """

    def ref_program(self, a, b, layout_metadata, bias=None):
        """The GPU ``MoEGroupedGemmWorkload.ref_program`` of this call's shape facts."""
        return ref_moe_grouped_gemm(
            a,
            b,
            layout_metadata,
            self.layout,
            self.out_dtype,
            activation=self.activation,
            bias=bias,
        )

    def check(self, op, *inputs, compare=None, atol=None, rtol=None) -> None:
        """Run ``op`` and the workload's reference, then compare the defined rows."""
        a, b, layout_metadata, bias = inputs
        expected = self.ref_program(a, b, layout_metadata, bias)
        with torch.no_grad():
            got = op(*inputs)
        assert got.dtype is expected.dtype
        assert got.shape == expected.shape
        mask = valid_rows(self.layout, layout_metadata, self.rows, self.E)
        fp32_out = expected.dtype is torch.float32
        atol = (_ATOL_FP32 if fp32_out else _ATOL) if atol is None else atol
        rtol = (_RTOL_FP32 if fp32_out else _RTOL) if rtol is None else rtol
        torch.testing.assert_close(
            got.reshape(-1, got.shape[-1])[mask].float(),
            expected.reshape(-1, expected.shape[-1])[mask].float(),
            rtol=rtol,
            atol=atol,
        )


def _workload(
    dtype: torch.dtype,
    layout: dict,
    *,
    K: int,
    E: int,
    N: int,
    P: int | None = None,
    activation: str | None = None,
    out_dtype: torch.dtype | None = None,
    with_bias: bool = False,
) -> MoEGroupedGemmWorkload:
    """The workload of one GPU ``_gemm_call(...)``."""
    return MoEGroupedGemmWorkload(
        P,
        K,
        E,
        N,
        layout_spec_from_manifest(layout),
        dtype,
        activation=activation,
        out_dtype=out_dtype,
        with_bias=with_bias,
    )


def _test_and_op(workload: MoEGroupedGemmWorkload) -> tuple:
    """The correctness test and the op of one workload's case."""
    test = MoEGroupedGemmFwdTest(
        workload.P,
        workload.K,
        workload.E,
        workload.N,
        workload.layout,
        workload.dtype,
        workload.activation,
        workload.out_dtype,
        workload.with_bias,
    )
    return test, MoEGroupedGemmFwdOp(workload.layout, **workload.op_kwargs)


def _run(workload: MoEGroupedGemmWorkload) -> tuple:
    """The op built from the workload, its output, and the masked comparison."""
    test, op = _test_and_op(workload)
    inputs = test.gen_inputs()
    out = op(*inputs)
    test.check(op, *inputs)
    return op, out


@MoEGroupedGemmFwdFixture
def test_grouped_gemm_matches_reference(P, K, E, N, layout, dtype):
    """The manifest-shaped calls: the GEMM, and the fused activation / masked slab cases."""
    workload = _workload(dtype, layout, P=P, K=K, E=E, N=N)
    test, op = _test_and_op(workload)
    test.check(op, *test.gen_inputs())


@pytest.mark.parametrize(
    "layout,P,dtype",
    [
        pytest.param(_TIGHT_MOE_GROUPED_GEMM, 600, torch.bfloat16, marks=pytest.mark.smoke, id="tight-psum"),
        pytest.param(_aligned("per_row"), 128 * 9, torch.float16, marks=pytest.mark.smoke, id="aligned-per-row"),
        pytest.param(_aligned("physical_psum"), 128 * 9, torch.bfloat16, marks=pytest.mark.full, id="aligned-psum"),
        pytest.param({"masked": {"max_m": 128}}, None, torch.bfloat16, marks=pytest.mark.full, id="masked"),
    ],
)
def test_grouped_gemm_runs_each_layout_through_the_op(layout, P, dtype):
    """Each claimed layout: the op builds the device's kernel once and matches the reference."""
    num_experts = 6
    _, out = _run(_workload(dtype, layout, K=512, E=num_experts, N=256, P=P))
    assert out.dtype is dtype and out.shape[-1] == 256


def _uneven_rows(layout: dict, sizes: list) -> tuple:
    """Row count and metadata placing ``sizes[e]`` rows on expert ``e``, empty experts included.

    Tight rows pack; an aligned expert starts on a multiple of the alignment; per-row ids
    pad each expert to the alignment and close with one tile of unassigned rows; a masked
    slab records each expert's count.
    """
    if "masked" in layout:
        return len(sizes) * layout["masked"]["max_m"], list(sizes)
    spec = layout["contiguous"]
    align = spec["alignment"]
    if spec["metadata_kind"] == "per_row":
        ids = [g for g, size in enumerate(sizes) for _ in range(-(-size // align) * align)]
        ids += [len(sizes)] * align
        return len(ids), ids
    row, ends = 0, []
    for size in sizes:
        row = (row if spec["packing"] == "tight" else -(-row // align) * align) + size
        ends.append(row)
    return (row if spec["packing"] == "tight" else -(-row // align) * align), ends


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("layout", "sizes", "activation", "some"),
    [
        pytest.param(_TIGHT_MOE_GROUPED_GEMM, [100, 0, 300, 128, 7, 64], None, (), id="tight-psum"),
        pytest.param(
            _aligned("per_row"), [100, 0, 300, 128, 7, 64], None, (), id="aligned-per-row"
        ),
        pytest.param(
            _aligned("physical_psum"), [100, 0, 300, 128, 7, 64], None, (), id="aligned-psum"
        ),
        pytest.param(_aligned("physical_psum"), [300] * 32, None, (), id="aligned-psum-32-experts"),
        pytest.param({"masked": {"max_m": 256}}, [100, 0, 256, 33], None, (), id="masked"),
        pytest.param(
            {"masked": {"max_m": 256}}, [100, 0, 256, 33], "silu_and_mul", (), id="masked-gated"
        ),
        # A bias under each layout; the gate/up bias stacked and interleaved.
        pytest.param(
            _aligned("per_row"),
            [100, 0, 300, 128, 7, 64],
            None,
            ("bias",),
            id="aligned-per-row-bias",
        ),
        pytest.param(
            {"masked": {"max_m": 256}},
            [100, 0, 256, 33],
            "swigluoai",
            ("bias",),
            id="masked-swigluoai-bias",
        ),
        pytest.param(
            {"contiguous": {"packing": "tight", "metadata_kind": "per_row", "alignment": 1}},
            [100, 0, 300, 128, 7, 64],
            None,
            ("bias",),
            id="tight-per-row-bias",
        ),
        pytest.param(
            _aligned("physical_psum"),
            [100, 0, 300, 128, 7, 64],
            "silu_and_mul",
            ("bias",),
            id="aligned-psum-silu-bias",
        ),
    ],
)
def test_grouped_gemm_writes_every_defined_row_of_uneven_experts(layout, sizes, activation, some):
    """Uneven experts, an empty one included, into a poisoned ``out``: every defined row is
    written and matches the reference."""
    rows, metadata = _uneven_rows(layout, sizes)
    with_bias = "bias" in some
    workload = _workload(
        torch.bfloat16,
        layout,
        K=512,
        E=len(sizes),
        N=256,
        P=None if "masked" in layout else rows,
        activation=activation,
        with_bias=with_bias,
    )
    test, op = _test_and_op(workload)
    a, b, _, bias = test.gen_inputs()
    layout_metadata = torch.tensor(metadata, dtype=torch.int32, device=a.device)
    out = torch.full((*a.shape[:-1], 256), 1e4, dtype=torch.bfloat16, device=a.device)
    assert op(a, b, layout_metadata, bias, out=out) is out
    expected = test.ref_program(a, b, layout_metadata, bias)
    mask = valid_rows(test.layout, layout_metadata, test.rows, test.E)
    torch.testing.assert_close(
        out.reshape(-1, out.shape[-1])[mask].float(),
        expected.reshape(-1, expected.shape[-1])[mask].float(),
        rtol=_RTOL,
        atol=_ATOL,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_grouped_gemm_tight_per_row_matches_the_psum_layout(dtype):
    """Per-row ids on tight rows, an empty group included: the psum layout's exact output.

    The GPU ran this on every architecture mark (WGMMA on SM90, MMA tiles below it);
    the NPU has one kernel class, so each dtype runs once.
    """
    sizes = [100, 0, 300, 128, 7, 64]
    tight_per_row = {"contiguous": {"packing": "tight", "metadata_kind": "per_row", "alignment": 1}}
    workload = _workload(
        dtype,
        tight_per_row,
        K=1024,
        E=len(sizes),
        N=2048,
        P=sum(sizes),
    )
    test, _ = _test_and_op(workload)
    a, b, _, _ = test.gen_inputs()
    # Unit-scale operands distinguish wrong expert selection under the shared policy.
    a, b = torch.randn_like(a), torch.randn_like(b)
    counts = torch.tensor(sizes, device=a.device)
    ids = torch.repeat_interleave(torch.arange(len(sizes), device=a.device), counts).int()
    op = MoEGroupedGemmFwdOp(ContiguousLayoutSpec.tight_per_row())
    out = op(a, b, ids)
    test.check(op, a, b, ids, None)
    psum = MoEGroupedGemmFwdOp(ContiguousLayoutSpec.tight_physical_psum())
    assert torch.equal(out, psum(a, b, counts.cumsum(0).int()))


@pytest.mark.smoke
@pytest.mark.parametrize("activation", ["silu_and_mul", "gelu_and_mul", "swigluoai"])
def test_grouped_gemm_fuses_the_gated_activation(activation):
    """With ``activation`` the op hands the kernel a gate||up ``b`` and gets ffn columns back."""
    num_experts = 6
    _, out = _run(
        _workload(
            torch.bfloat16,
            _TIGHT_MOE_GROUPED_GEMM,
            K=512,
            E=num_experts,
            N=192,
            P=600,
            activation=activation,
        )
    )
    assert out.shape == (600, 192)


@pytest.mark.smoke
def test_grouped_gemm_adds_the_bias_on_tight_rows_off_the_tile_grid():
    """A gate/up ``bias`` in ``b``'s interleaved row order, on tight rows whose output width is
    off the tile grid, is added before swigluoai."""
    _, out = _run(
        _workload(
            torch.bfloat16,
            _TIGHT_MOE_GROUPED_GEMM,
            K=512,
            E=6,
            N=192,
            P=600,
            activation="swigluoai",
            with_bias=True,
        )
    )
    assert out.shape == (600, 192)


@pytest.mark.smoke
def test_grouped_gemm_clamps_swigluoai_at_its_limit():
    """Gate and up products at 7, at its bfloat16 neighbours and past it on both sides meet the
    clamped swigluoai."""
    limit_pairs = [
        (gate, up)
        for gate in (6.96875, 7.0, 7.03125, 9.0)
        for up in (-9.0, -7.03125, -7.0, -6.96875, 6.96875, 7.0, 7.03125, 9.0)
    ]
    rows, k = len(limit_pairs), 64
    # The GPU case ran this at ``N = 8``; the NPU kernel's tiling needs an output
    # width of at least one ``block_n`` tile (``c_cols >= 64``), so the port widens
    # the output.  The clamp facts are per row, so the width does not change them.
    cols = 64
    workload = _workload(
        torch.bfloat16,
        _TIGHT_MOE_GROUPED_GEMM,
        K=k,
        E=1,
        N=cols,
        P=rows,
        activation="swigluoai",
    )
    test, _ = _test_and_op(workload)
    # Row i of a is the i-th unit vector, so row i of the product is column i of b.
    a = torch.eye(rows, k, dtype=torch.bfloat16, device=_device())
    b = torch.zeros(1, 2 * cols, k, dtype=torch.bfloat16, device=_device())
    for i, (gate, up) in enumerate(limit_pairs):
        b[0, 0::2, i], b[0, 1::2, i] = gate, up
    layout_metadata = torch.tensor([rows], dtype=torch.int32, device=_device())
    # ``layout`` is the op's only positional constructor argument; ``op_kwargs``
    # carries just ``activation`` / ``out_dtype`` (the GPU ``call.arguments``
    # included the layout).
    op = MoEGroupedGemmFwdOp(workload.layout, **workload.op_kwargs)
    out = op(a, b, layout_metadata)
    assert out.shape == (rows, cols)
    test.check(op, a, b, layout_metadata, None)


@pytest.mark.smoke
def test_grouped_gemm_dims_off_the_tile_grid():
    """Cover non-tile-aligned K and N."""
    num_experts = 6
    _run(
        _workload(
            torch.bfloat16,
            _TIGHT_MOE_GROUPED_GEMM,
            K=96,
            E=num_experts,
            N=192,
            P=200,
        )
    )


@pytest.mark.smoke
def test_grouped_gemm_fp32_output_and_preallocated_out():
    """``out_dtype=torch.float32`` keeps the accumulator, and a preallocated ``out`` is written."""
    num_experts = 6
    workload = _workload(
        torch.bfloat16,
        _TIGHT_MOE_GROUPED_GEMM,
        K=512,
        E=num_experts,
        N=256,
        P=600,
        out_dtype=torch.float32,
    )
    test, op = _test_and_op(workload)
    a, b, layout_metadata, _ = test.gen_inputs()
    out = torch.empty(600, 256, dtype=torch.float32, device=_device())
    assert op(a, b, layout_metadata, out=out) is out
    test.check(op, a, b, layout_metadata, None)


@pytest.mark.smoke
def test_grouped_gemm_refuses_a_strided_out():
    """The output buffer is declared contiguous; a strided one is refused before the kernel."""
    workload = _workload(torch.bfloat16, _TIGHT_MOE_GROUPED_GEMM, K=64, E=2, N=64, P=64)
    test, op = _test_and_op(workload)
    a, b, layout_metadata, _ = test.gen_inputs()
    out = torch.empty(64, 128, dtype=torch.bfloat16, device=_device())[:, ::2]
    with pytest.raises(ValueError, match="out must be contiguous"):
        op(a, b, layout_metadata, out=out)


def _grouped_call(**facts) -> MGroupedGemmCall:
    """A two-expert tight call the kernel's screening can be exercised on."""
    return MGroupedGemmCall(
        **{
            "kind": "contiguous",
            "packing": "tight",
            "metadata_kind": "physical_psum",
            "ab_dtype": torch.bfloat16,
            "cd_dtype": torch.bfloat16,
            "num_groups": 2,
            "m": 8,
            "n": 16,
            "k": 64,
            **facts,
        }
    )


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("layout", "activation", "facts", "reason"),
    [
        pytest.param("tight", None, {"k": 60}, "steps K by 8", id="k-off-8"),
        pytest.param("tight", None, {"n": 12}, "N a multiple of 8", id="n-off-8"),
        pytest.param(
            "tight",
            "silu_and_mul",
            {"n": 24},
            "N a multiple of 16",
            id="fused-n-off-16",
        ),
        pytest.param(
            "aligned8",
            None,
            {"packing": "aligned", "metadata_kind": "per_row", "alignment": 8},
            "tile height",
            id="alignment-off-a-tile",
        ),
    ],
)
def test_grouped_gemm_refuses_what_the_kernel_cannot_run(layout, activation, facts, reason):
    """The GPU template screened these calls; the NPU kernel class keeps the same ``refusal``."""
    call = _grouped_call(**({"activation": activation} if activation else {}), **facts)
    assert reason in MoEGroupedGemmKernel.refusal(call)
    with pytest.raises(ValueError, match=reason):
        MoEGroupedGemmKernel(call)


@pytest.mark.smoke
def test_grouped_gemm_refuses_out_overlapping_a_tensor_it_reads():
    """An ``out`` whose bytes lie on one input is refused before anything is written: tiles
    store while other tiles still load, so only disjoint slices of one buffer are accepted."""
    rows, cols = 128, 64
    workload = _workload(
        torch.bfloat16, _TIGHT_MOE_GROUPED_GEMM, K=64, E=2, N=cols, P=rows, with_bias=True
    )
    test, op = _test_and_op(workload)
    a, b, layout_metadata, bias = test.gen_inputs()
    # The GPU helper ``_grouped_gemm_in_workspace`` puts every input and ``out`` on
    # one ``uint8`` workspace, each input after a gap as wide as ``out``, and slices
    # ``out`` from that gap so its last element lands on the input's first bytes.
    # Reproduce that for ``a``: ``a`` itself must be a view of the workspace, or
    # ``out`` and ``a`` never share a byte (which is what the original port did,
    # leaving the overlap refusal unreachable).
    out_like = torch.empty(rows, cols, dtype=torch.bfloat16)
    start_a = out_like.nbytes
    workspace = torch.zeros(start_a + a.nbytes, dtype=torch.uint8, device=_device())

    def view(start: int, like: torch.Tensor) -> torch.Tensor:
        return workspace[start : start + like.nbytes].view(like.dtype).view(like.shape)

    a_in_workspace = view(start_a, a).copy_(a)
    out = view(start_a - (out_like.numel() - 1) * out_like.element_size(), out_like)
    # ``out``'s last element is ``a``'s first element; nothing else overlaps.
    out_start, out_end = out.data_ptr(), out.data_ptr() + out.nbytes
    a_start = a_in_workspace.data_ptr()
    assert out_start < a_start < out_end and a_start + a.nbytes > out_end
    before = workspace.clone()
    with pytest.raises(ValueError, match="out must not overlap a in memory"):
        op(a_in_workspace, b, layout_metadata, bias, out=out)
    # The refusal happens before any tile stores: the workspace is untouched.
    assert torch.equal(workspace, before)


@pytest.mark.smoke
def test_grouped_gemm_prices_only_the_valid_rows():
    """A masked slab's roofline charges the rows its metadata marks, not the whole slab."""
    max_m, experts, n, k = 128, 4, 64, 64
    workload = _workload(
        torch.bfloat16,
        {"masked": {"max_m": max_m}},
        K=k,
        E=experts,
        N=n,
    )
    test, op = _test_and_op(workload)
    a, b, layout_metadata, _ = test.gen_inputs()
    valid = int(layout_metadata.sum())
    op(a, b, layout_metadata)
    flops, nbytes = op.eval_roofline()
    assert flops == 2 * valid * n * k
    # a and output move their valid rows only; b moves once per active expert.
    active = int((layout_metadata > 0).sum())
    expected = (
        valid * k * a.element_size()
        + active * (n * k) * b.element_size()
        + experts * 4
        + valid * n * a.element_size()
    )
    assert nbytes == expected


@pytest.mark.smoke
def test_grouped_gemm_roofline_needs_a_call():
    """The valid rows are data-dependent, so the roofline needs an actual call."""
    op = MoEGroupedGemmFwdOp(ContiguousLayoutSpec.tight_physical_psum())
    with pytest.raises(RuntimeError, match="needs a call"):
        op.eval_roofline()


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
