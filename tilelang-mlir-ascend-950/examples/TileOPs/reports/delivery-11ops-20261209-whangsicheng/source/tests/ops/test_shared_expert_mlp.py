"""Correctness tests for SharedExpertMLPFwdOp (NPU).

Ported from the GPU TileOPs ``tests/ops/test_fused_moe_shared_expert.py`` -- the
``SharedExpertMLPFwdOp`` cases only.  That GPU file is shared with
``FusedMoESharedExpertFwdOp`` (the routed MoE plus its shared expert: the fused
routing, the TP sharding and the ``swigluoai`` refusal cases), which is not
migrated yet, so its cases are not ported.

Ported cases:

  - ``test_the_shared_expert_matches_its_reference`` -- the small call
    (T=32, H=256, S=128) in float16 and bfloat16: both projections, the gated
    activation and the output dtype;
  - ``test_the_shared_expert_splits_k_at_32_tokens`` -- the shapes
    (H=2048, S=1408) and (H=1024, S=6144) at 32 tokens.  On the GPU these pick
    the split-K / small-M calibrated path; that dispatch is CUDA-only, so on the
    NPU the two shapes stay as correctness coverage (a long contraction and a
    wide ffn) and no split-K behaviour is asserted.

Not ported: ``test_the_shared_expert_runs_the_dense_template_past_its_threshold``
asserts that the SM90 dense template serves tokens past ``template_min_m`` -- a
CUDA-only selection the NPU wrapper has no counterpart for (see the kernel
docstring's K6 note).

NPU adaptations (T1-T4):

- T1: manual tensor creation goes through ``SharedExpertMLPWorkload.gen_inputs``,
  whose device is resolved by the device backend (the GPU helper used
  ``run_device()``).
- T2: the GPU file's ``@pytest.mark.cuda_only`` / ``in_tree_kernels`` markers are
  CUDA-registry markers; the ported cases carry none.
- T3/T4: the GPU file has no ``tune`` parametrization and no autotune try/except.

Tolerances: the GPU file checks through the workload's ``moe_verification(1)``
(``atol = rtol = 1e-2`` on the storage-dtype output, the reference accumulating
in fp32).  Its normalized-energy control has no NPU counterpart in
``tileops.testing``, so only the elementwise bound is applied.
"""

import pytest
import torch

from tileops.device import get_device_backend
from tileops.ops.moe.shared_expert_mlp import SharedExpertMLPFwdOp
from tileops.testing.moe_reference import ref_shared_expert
from tileops.testing.test_base import TestBase
from tileops.workloads.moe import SharedExpertMLPFwdFixture, SharedExpertMLPWorkload

_ATOL = 1e-2
_RTOL = 1e-2


class SharedExpertMLPFwdTest(SharedExpertMLPWorkload, TestBase):
    """``TestBase`` view of the workload: the reference is the ported fp32 math."""

    def ref_program(self, hidden_states, w_gate_up, w_down):
        """``down(silu(hidden @ gate.T) * (hidden @ up.T))`` in fp32, cast once."""
        return ref_shared_expert(hidden_states, w_gate_up, w_down)


@SharedExpertMLPFwdFixture
def test_shared_expert_mlp_matches_reference(T, H, S, dtype):
    """The manifest-shaped calls: both projections and the fused gated activation."""
    test = SharedExpertMLPFwdTest(T, H, S, dtype)
    op = SharedExpertMLPFwdOp()
    inputs = test.gen_inputs()
    test.check(op, *inputs, atol=_ATOL, rtol=_RTOL)


@pytest.mark.smoke
def test_a_call_prices_the_call_it_ran():
    """The roofline is the GPU ``flops`` expression plus the NPU traffic model."""
    T, H, S, dtype = 32, 256, 128, torch.bfloat16
    test = SharedExpertMLPFwdTest(T, H, S, dtype)
    inputs = test.gen_inputs()
    op = SharedExpertMLPFwdOp()
    op(*inputs)

    elem = inputs[0].element_size()
    assert op.eval_roofline() == (
        6 * T * S * H + 6 * T * S,
        (2 * T * H + 3 * S * H) * elem,
    )
    assert op._last_call == {
        "num_tokens": T,
        "hidden_size": H,
        "ffn_size": S,
        "dtype": dtype,
    }


@pytest.mark.smoke
def test_the_roofline_needs_a_call():
    """The shapes are read from the call, so a fresh op cannot price one."""
    with pytest.raises(RuntimeError, match="needs a call"):
        SharedExpertMLPFwdOp().eval_roofline()


@pytest.mark.smoke
def test_the_weights_must_describe_one_shared_expert():
    """``w_gate_up`` is ``[2 * S, H]`` and ``w_down`` ``[H, S]``: a mismatch is refused."""
    device = get_device_backend().name
    T, H, S = 4, 64, 32
    hidden = torch.randn(T, H, dtype=torch.bfloat16, device=device)
    w_down = torch.randn(H, S, dtype=torch.bfloat16, device=device)
    op = SharedExpertMLPFwdOp()

    # An odd row count cannot split into gate and up rows.
    odd_gate_up = torch.randn(2 * S + 1, H, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match=r"2 \* S rows"):
        op(hidden, odd_gate_up, w_down)

    # A gate/up wider than twice ``w_down``'s ffn width.
    wide_gate_up = torch.randn(4 * S, H, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="2:1"):
        op(hidden, wide_gate_up, w_down)

    # The gate/up weights must match the hidden width.
    with pytest.raises(ValueError, match=r"w_gate_up must be \[2 \* S, H\]"):
        op(hidden, torch.randn(2 * S, H + 8, dtype=torch.bfloat16, device=device), w_down)

    # float32 is outside the op's dtype set (float16 | bfloat16).
    with pytest.raises(TypeError, match="dtype must be one of"):
        op(
            hidden.float(),
            torch.randn(2 * S, H, device=device),
            torch.randn(H, S, device=device),
        )
