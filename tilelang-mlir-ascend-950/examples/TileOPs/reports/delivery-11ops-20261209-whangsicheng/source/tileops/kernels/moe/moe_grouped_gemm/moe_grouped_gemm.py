"""MoEGroupedGemmFwdOp NPU kernel wrapper (Kernel class; Stage 3 replaces the kernel source).

M-grouped GEMM over expert-materialized rows: per expert ``g``,

    out[rows of g] = a[rows of g] @ b[g].T + bias[g]

with fp32 accumulation.  ``layout`` fixes how the rows of ``a`` are organised by
expert and what ``layout_metadata`` means; a gated activation fused into the
epilogue halves the output width (``b`` holds gate and up along ``N``).

Ported from the GPU kernel file
``{gpu_repo_root}/tileops/kernels/moe/moe_grouped_gemm.py``
(``MoEGroupedGemmKernel`` / ``MoEGroupedGemmMMAKernel``) and its call record
``{gpu_repo_root}/tileops/kernels/moe/call_spec.py`` (``MGroupedGemmCall``).

Adaptation summary (GPU -> NPU):

  **Part A -- TileLang kernel function** (extracted + imported):
    The GPU factory ``_moe_grouped_gemm_mma_kernel`` is extracted by
    ``extract_tl_kernel.py`` and imported as-is from
    ``_moe_grouped_gemm_fwd_kernels.py`` -- the single output file shared by the
    op's per-kernel migration prompt.  It is the GPU (CUDA-target)
    implementation: the reference the NPU kernel component rewrites for the
    ascend target.  K1-K4 and K11 adaptations (decorator target, ``T.Kernel``
    grid/sync semantics, ``threads`` removal, padding strategy, block size) belong
    to that component.  The two helpers the extractor cannot resolve through the
    GPU package layout, the ``GemmType`` enum and the ``erf``/``keep_nan`` pair
    the ``gelu_and_mul`` branch calls, are appended verbatim next to the factory,
    so the extracted file is self-contained.

  **Part B -- Kernel class** (ported in full):
    K5: ``supported_archs = None`` (was ``[90]`` / ``[80, 86, 89]``, CUDA SM ints).
    K6: the GPU class had no device-budget query (the shared template owned the
        tile selection); the NPU class keeps the GPU candidate values in
        ``default_config`` and leaves the ascend L1/L0A/L0B/L0C/UB budget check to
        the NPU kernel component that rewrites the factory.
    K7: the GPU ``@torch.library.custom_op("top::...")`` wrapper lived in the
        shared GEMM template, not in this per-op file; the NPU wrapper follows
        the project convention (a plain Kernel class, no ``custom_op``).
    K8: ``autotune_configs``, ``autotune_supply_prog``, ``_supply_prog_for`` and
        the tune flow are removed -- heuristic config selection only;
        ``init_config(config)`` takes no ``tune`` argument.
    K9: ``threads`` is removed from ``default_config`` and from the factory call;
        the ascend block/vector domain is the NPU kernel component's to choose.
    K10/K11: the GPU MACRO epilogue helpers live inside the extracted factory and
        are preserved as-is; this op is a GEMM (no ``npt``), so K11 does not apply.
    O6: validation (``refusal``), the per-call build identity (``MGroupedGemmCall``)
        and the dispatch order are the GPU class's.

  Two GPU Kernel classes served one op: ``MoEGroupedGemmKernel`` (the SM90
  template, whose TileLang builder lives in the shared
  ``tileops/kernels/gemm/persistent/template.py``) and ``MoEGroupedGemmMMAKernel``
  (the per-op MMA factory in this file, the fallback on SM80/SM86/SM89).  The NPU
  wrapper keeps **one** class -- the Stage 5 integrator requires exactly one
  Kernel class per wrapper file -- carrying the op-level contract of both and
  dispatching the extracted per-op MMA factory.

  Pre-Stage-3 note: the imported factory is still the GPU implementation whose
  callable takes ``(block_m, block_n, block_k, num_stages, threads)`` and whose
  prim_func opens a CUDA thread domain.  ``forward`` dispatches the same way the
  GPU class did, so it becomes callable once the NPU kernel component rewrites
  the factory for the ascend target.  Running ``forward`` before that rewrite
  fails -- this is the expected scaffold state.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch

from tileops.kernels.kernel_base import Kernel

# Part A: the GPU TileLang kernel factory extracted by extract_tl_kernel.py
# (single output file ``_moe_grouped_gemm_fwd_kernels.py``).  It is the GPU
# (CUDA-target) implementation imported as-is -- the reference the NPU kernel
# component rewrites for the ascend target.  A later Stage 5 integration replaces
# this import with its baseline/perf_opt source-selection block.
# ---------------------------------------------------------------------------
# Kernel source selection: baseline vs perf_opt (Stage 4 tuned)
#
# Exactly one source block below is active; toggle by swapping the comment.
# Default policy: the perf_opt source becomes active once tuned drop-in
# kernels (same factory signatures) land at
# .moe_grouped_gemm_kernel/perf_opt/{func}.py and pass their L0/L1 regression;
# the baseline (Stage 3) source is active otherwise.  ``pytest tests/ops/``
# and ``pytest benchmarks/ops/`` dispatch through whichever source is
# active here.
# ---------------------------------------------------------------------------
# --- baseline (Stage 3) ------------------------------------------------------
# from .moe_grouped_gemm_kernel import _moe_grouped_gemm_mma_kernel
# The Stage 3 product also owns the tiling heuristic the factory is specialized with
# and the factory's own GemmType strings (the GPU names differ from the ascend ones).
# from .moe_grouped_gemm_kernel._moe_grouped_gemm_mma_kernel import GEMM_TYPES, default_config
# --- perf_opt (Stage 4 tuned) ------------------------------------------------
from .moe_grouped_gemm_kernel.perf_opt._moe_grouped_gemm_mma_kernel import _moe_grouped_gemm_mma_kernel
from .moe_grouped_gemm_kernel.perf_opt._moe_grouped_gemm_mma_kernel import GEMM_TYPES, default_config

__all__ = ["MGroupedGemmCall", "MoEGroupedGemmKernel"]


def tensors_overlap(t1: torch.Tensor, t2: torch.Tensor) -> bool:
    """Return whether nonempty tensors on one device have overlapping byte spans.

    Ported verbatim from the GPU ``tileops/kernels/buffer_utils.py`` (the NPU
    project has no buffer-utils module): kernels that read inputs and write a
    caller-provided output concurrently must reject an ``out`` that overlaps an
    input while still allowing the workspace-slicing pattern (disjoint slices of
    one pre-allocated buffer).  Dense tensors, including transposes, are compared
    exactly; strided tensors with holes compare by their bounding byte span,
    conservatively.

    Args:
        t1: First tensor with nonnegative strides.
        t2: Second tensor with nonnegative strides.

    Returns:
        Whether the tensors' bounding byte spans intersect on the same device.
    """
    # Pointers live in per-device address spaces, so two tensors on different
    # devices can share a numeric data_ptr by coincidence -- guard before any
    # interval math.
    if t1.device != t2.device or t1.numel() == 0 or t2.numel() == 0:
        return False

    def _byte_span(t: torch.Tensor) -> int:
        max_off = sum((s - 1) * st for s, st in zip(t.shape, t.stride(), strict=True))
        return (max_off + 1) * t.element_size()

    t1_start, t1_end = t1.data_ptr(), t1.data_ptr() + _byte_span(t1)
    t2_start, t2_end = t2.data_ptr(), t2.data_ptr() + _byte_span(t2)
    return t1_start < t2_end and t2_start < t1_end


@dataclasses.dataclass(frozen=True)
class MGroupedGemmCall:
    """Complete selection facts for one M-grouped GEMM invocation (ported).

    Trimmed from the GPU ``tileops/kernels/moe/call_spec.py`` record to the fields
    the per-op factory and ``refusal`` read; the GPU base class's ``arch`` /
    ``sm_count`` fields are CUDA-only and dropped.  The layout arrives structured
    -- ``kind`` first, then the contiguous sub-axes -- so the kernel class can
    claim a region such as "every contiguous layout with psum metadata" without
    enumerating keys.  ``m`` is the materialized row count (``num_groups * max_m``
    for masked layouts) and, as on the GPU, is a fact of the call rather than of
    the built kernel, so it is excluded from this record's equality.

    Attributes:
        kind: ``"contiguous"`` or ``"masked"``.
        packing: ``"tight"`` or ``"aligned"``; None for a masked layout.
        metadata_kind: ``"physical_psum"`` or ``"per_row"``; None for masked.
        alignment: 1 unless ``packing == "aligned"``.
        max_m: The masked layout's per-expert capacity; None otherwise.
        activation: The gated activation fused into the epilogue, or None.
        has_bias: Whether a per-expert bias in ``b``'s row order is passed.
        ab_dtype: Operand dtype (float16 / bfloat16).
        cd_dtype: Output dtype (the operand dtype, or float32).
        num_groups: Number of experts E.
        m: Materialized rows of ``a``.
        n: Output width N (``b``'s width is ``2 * n`` when an activation is fused).
        k: Contraction width K.
        device: Device the call runs on; ``None`` when unresolved.
    """

    kind: str = ""  # "contiguous" | "masked"
    packing: Optional[str] = None  # "tight" | "aligned"; None for masked
    metadata_kind: Optional[str] = None  # "physical_psum" | "per_row"; None for masked
    alignment: int = 1  # 1 unless packing == "aligned"
    max_m: Optional[int] = None  # masked only
    # Gated activation fused into the epilogue ("silu_and_mul", ...); None for a
    # plain GEMM. With one, ``n`` is b's gate and up width together and C has n / 2.
    activation: Optional[str] = None
    # Whether a per-expert bias in b's row order is passed; it changes the kernel built.
    has_bias: bool = False
    ab_dtype: Optional[torch.dtype] = None
    cd_dtype: Optional[torch.dtype] = None
    num_groups: int = 0
    m: int = dataclasses.field(default=0, compare=False)
    n: int = 0
    k: int = 0
    device: Optional[torch.device] = None


class MoEGroupedGemmKernel(Kernel):
    """Adapt staged MoE grouped-GEMM calls to the per-op TileLang MMA factory.

    The GPU had two classes for one op: the SM90 template adapter
    (``MoEGroupedGemmKernel``) and the MMA factory (``MoEGroupedGemmMMAKernel``).
    The NPU keeps one class (Stage 5 requires exactly one Kernel class per wrapper
    file) carrying the shared contract -- ``refusal``, the ``_TYPES`` layout map
    and the forward dispatch -- over the extracted per-op MMA factory, which is the
    only ``@tilelang.jit`` implementation that lives in the op's own GPU file.

    Args:
        call: The selection facts of the call this kernel is built for.
        config: Optional tiling config (``block_m`` / ``block_n`` / ``block_k`` /
            ``num_stages``); ``None`` takes ``default_config``.
        device_index: Device the kernel is built for.
    """

    # K5: [90] / [80, 86, 89] (CUDA SM ints) -> None (all architectures).
    supported_archs: Optional[list] = None

    # ascend: no NPUIR Developer/Expert mode declaration (platform rules).
    ascend_mode = "Developer"

    _TYPES: dict[tuple[str, Optional[str], Optional[str]], str] = {
        ("contiguous", "tight", "physical_psum"): "m_grouped_tight_psum",
        ("contiguous", "tight", "per_row"): "m_grouped_tight_per_row",
        ("contiguous", "aligned", "physical_psum"): "m_grouped_aligned_psum",
        ("contiguous", "aligned", "per_row"): "m_grouped_aligned_per_row",
        ("masked", None, None): "m_grouped_masked",
    }
    _ALIGNED_TILE_HEIGHTS = (64, 128, 256)
    _ACTIVATIONS = ("none", "silu_and_mul", "gelu_and_mul", "swigluoai")
    _INTERLEAVED_ACTIVATIONS = ("swigluoai",)

    @classmethod
    def refusal(cls, call: MGroupedGemmCall) -> Optional[str]:
        """The layouts, dtypes and extents the template instantiates (ported verbatim).

        Returns:
            ``None`` when the call is servable, else the reason it is not.
        """
        if (call.kind, call.packing, call.metadata_kind) not in cls._TYPES:
            return f"does not serve the {call.kind} {call.packing} {call.metadata_kind} layout"
        if call.ab_dtype not in (torch.bfloat16, torch.float16):
            return f"serves bfloat16 and float16 operands, got {call.ab_dtype}"
        if call.cd_dtype not in (call.ab_dtype, torch.float32):
            return f"writes the operand dtype or float32, got {call.cd_dtype}"
        if call.packing == "aligned" and call.alignment not in cls._ALIGNED_TILE_HEIGHTS:
            return f"aligns groups to a tile height in {cls._ALIGNED_TILE_HEIGHTS}, got {call.alignment}"
        if call.activation is not None and call.activation not in cls._ACTIVATIONS:
            return f"fuses only {sorted(cls._ACTIVATIONS)}, got {call.activation}"
        if call.k % 8:
            return f"steps K by 8, got K = {call.k}"
        n_step = 8 if call.activation is None else 16
        if call.n % n_step:
            return f"needs N a multiple of {n_step} here, got N = {call.n}"
        return None

    def __init__(
        self,
        call: MGroupedGemmCall,
        config: Optional[dict] = None,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(f"{type(self).__name__} {reason}")
        self.call = call
        self.device_index = device_index
        self.dtype = call.ab_dtype
        self.cd_dtype = call.cd_dtype
        self.gemm_type = GEMM_TYPES[(call.kind, call.packing, call.metadata_kind)]
        self.activation = "none" if call.activation is None else call.activation
        self.max_m = call.max_m or 0
        # The factory speaks ``b``'s width (``2 * N`` with a fused activation) and the
        # materialized row count ``P`` of a contiguous layout (``0`` for ``masked``,
        # whose rows are ``E * max_m``); ``call.n`` is the output width ``N``.
        self.width = call.n if call.activation is None else 2 * call.n
        self.rows = 0 if call.kind == "masked" else call.m
        self._kernel_fn = _moe_grouped_gemm_mma_kernel(
            self.gemm_type,
            call.num_groups,
            self.width,
            call.k,
            call.alignment,
            self.max_m,
            self.activation,
            self.dtype_to_str(call.ab_dtype),
            self.dtype_to_str(call.cd_dtype),
            call.has_bias,
            self.rows,
        )
        self.init_config(config)

    @property
    def default_config(self) -> dict:
        """The Stage 3 kernel's tiling heuristic for this call's specialization.

        The GPU returned ``{"block_m": 64, "block_n": 128, "block_k": 64,
        "num_stages": 2, "threads": 128}`` for the CUDA MMA class; the ascend
        factory owns its own ``default_config`` (``block_m`` from the mean rows per
        group and the alignment, ``block_n`` from the output width, ``block_k`` and
        ``num_stages`` from the K step count and the L1/L0A/L0B/L0C/UB budgets), so
        the wrapper delegates to it instead of pinning CUDA tile sizes (K9).
        """
        return default_config(
            self.gemm_type,
            self.call.num_groups,
            self.rows,
            self.width,
            self.call.k,
            self.dtype_to_str(self.call.ab_dtype),
            self.activation,
            self.call.alignment,
            self.max_m,
            self.call.has_bias,
            self.dtype_to_str(self.call.cd_dtype),
        )

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        layout_metadata: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        *,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run each expert's grouped product, with its bias and fused activation when requested.

        Ported from the GPU ``MoEGroupedGemmMMAKernel.forward``: the output is
        allocated when not preallocated, an ``out`` overlapping a tensor the
        kernel reads is refused, and an interleaved ``b`` (and its bias) is
        reshaped to the ``[.., n / 2, 2, ..]`` view the kernel takes.

        Args:
            a: Expert-materialized activations, ``[M, K]`` or ``[E, max_m, K]``.
            b: Per-expert weights, ``[E, N, K]`` (``[E, 2 * N, K]`` gated).
            layout_metadata: int32 metadata whose shape and meaning the layout fixes.
            out: Optional preallocated output in the resolved output dtype.
            bias: Optional per-expert bias in ``b``'s dtype and row order; keyword-only.

        Returns:
            The ``[M, N]`` / ``[E, max_m, N]`` output (``out`` when preallocated).
        """
        call = self.call
        if (bias is not None) != call.has_bias:
            raise ValueError(f"this kernel was built with has_bias={call.has_bias}")
        cols = call.n
        if out is None:
            rows = (call.num_groups, call.max_m) if call.kind == "masked" else (a.shape[0],)
            out = torch.empty((*rows, cols), dtype=call.cd_dtype, device=a.device)
        else:
            # Tiles store while other tiles still load, so out shares no byte with a tensor the
            # kernel reads; disjoint slices of one workspace buffer are accepted.
            reads = (("a", a), ("b", b), ("layout_metadata", layout_metadata), ("bias", bias))
            for name, t in reads:
                if t is not None and tensors_overlap(out, t):
                    raise ValueError(f"out must not overlap {name} in memory")
        if out.numel() == 0:
            return out
        if call.activation in self._INTERLEAVED_ACTIVATIONS:
            # The kernel takes an interleaved b and its bias as [.., n / 2, 2, ..],
            # i.e. [E, N, 2, K] for the [E, 2N, K] b of a fused call.
            b = b.unflatten(1, (cols, 2))
            bias = None if bias is None else bias.reshape(call.num_groups, self.width)
        kernel = self._kernel_fn(**self.config)
        if bias is None:
            kernel(a, b, layout_metadata, out)
        else:
            kernel(a, b, layout_metadata, out, bias)
        return out
