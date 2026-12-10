"""GLAFwdOp -- NPU kernel wrapper (Stage 3 replaces the kernels).

Gated Linear Attention (GLA) inference forward on ``[B, T, H, K]`` / ``[B, T, H, V]``
layout, with a caller-owned FP32 recurrent state.  One call is equal-length prefill;
the ported region is the GPU op's partitioned dense prefill.

Ported from the GPU kernel module
``{gpu_repo_root}/src/tileops/kernels/linear_attention/gla/dense_prefill_partitioned.py``
-- the manifest's declared ``source.kernel`` for ``GLAFwdOp`` and its single
``source.kernel_map`` entry ``gla_dense_prefill_partitioned`` -- together with the two
``@tilelang.jit`` builders it drives from sibling modules
(``gla/chunk_fwd.py``: ``gla_precompute_g_kernel``;
``gla/dense_prefill_subchunk.py``: ``gla_fwd_a_kernel``), and the call facts
(``gla/call_spec.py``: ``GLACall``, ``dense_refusal``, ``extents_refusal``) plus
``linear_attention/call_spec.py``: ``head_count_refusal``.

Region roster: the GPU op's ``kernel_types`` declares five maintained regions
(``gla_dense_decode``, ``gla_dense_prefill_partitioned``,
``gla_dense_prefill_subchunk``, ``gla_varlen_prefill``,
``gla_varlen_prefill_partitioned``).  The manifest declares only the partitioned
dense-prefill one for this op, and that is the only kernel class the extraction script
reaches (``source.kernel`` is a single file), so this module carries one Kernel class.
The other four regions are **not migrated**: calls they would have served -- a
single-token decode, a row that is not a whole number of 1024-token partitions, a
packed (``cu_seqlens``) call, a 16-bit state -- are refused with the reason
:func:`partitioned_refusal` gives, rather than served by a program that cannot run them.

The recurrence the region evaluates, per 1024-token partition of a row::

    gate_t   = cumsum(g) inside each 64-token chunk
    summary  = (k * exp(g_last - gate))^T v          # partition state from a zero start
    decay    = sum(g_last)                          # the partition's total log decay
    start_p  = exp(decay_{p-1}) * start_{p-1} + summary_{p-1}      # affine scan
    a_ij     = scale * sum_k q_i k_j exp(gate_i - gate_j)          # causal, 16-token blocks
    o_i      = scale * q_i exp(gate_i) start_p + sum_j a_ij v_j
    final    = exp(decay_last) * start_last + summary_last

Pipeline (five launches, ported verbatim from the GPU ``_build_kernels`` / ``forward``):

=========================  ===========================================================  =====================
launch                     program                                                      writes
=========================  ===========================================================  =====================
``g``                      ``gla_precompute_g_kernel`` -- the in-chunk cumulative sum   ``gate``
                           of the log gate, one block per (batch, head, chunk)
``summary``                ``_gla_fwd_h_summary_kernel`` -- each partition's state      ``summaries``
                           from a zero start, and its total log decay                   ``log_decays``
``scan``                   ``_gla_fwd_h0_scan_kernel`` -- the affine scan turning the   ``partition_states``
                           summaries into each partition's start state
``a``                      ``gla_fwd_a_kernel`` -- the gate-scaled causal intra-chunk   ``a``
                           product, 16-token blocks on tensor cores
``replay``                 ``_gla_fwd_partitioned_replay_kernel`` -- replays each       ``o``
                           partition from its start state and emits the last            ``final_state``
                           partition's state
=========================  ===========================================================  =====================

Adaptation summary (GPU -> NPU):

  **Part A -- TileLang kernel functions** (extracted + imported):
    The five ``@tilelang.jit`` builders these launches run are extracted from the GPU
    repo by ``extract_tl_kernel.py`` into ``_gpu_kernels.py`` (one output file, shared by
    all per-kernel migration prompts for this op), together with the module constants
    their bodies read (``LOG2E``, ``BF16_SPLIT_EXP2_SPAN``).  They are the GPU
    (CUDA-target) implementations and the reference the NPU kernel component rewrites for
    the ascend target: K1 (decorator/target), K2 (grid and sync semantics), K3-K4
    (``threads`` removal, gate-range split and masked loads) and K11 belong to that
    component.

  **Part B -- the Kernel class** (ported):

    - K5: ``supported_archs = None`` (was ``[90]``, a CUDA SM int).
    - K6: device allocation goes through :func:`tileops.device.get_device_backend`
      (``_device_of``), not ``torch.device("cuda", device_index)``.  The GPU class also
      gated the region on ``_PARTITION_FITS`` -- a per-board table recording that an H200
      needs 16 KiB-token partitions before the extra CTAs pay off (head dim 64, at least
      16384 tokens, at least 128 partition CTAs).  That is a CUDA launch-shape
      calibration with no ascend counterpart (no SM count, no calibrated board key), so
      it is not consulted here: the region's limits are the structural ones its programs
      build, spelled out in :func:`partitioned_refusal`.
    - K7: no ``torch.library.custom_op`` wrapper -- the ascend port calls the TileLang
      factory directly, as the other linear-attention ports do; ``ascend_mode`` is
      ``None`` (the kernel component sets it once the rewritten kernels declare a mode).
    - K8: ``autotune_configs`` / ``autotune`` / ``tune`` are gone; heuristic
      ``default_config`` only, ``init_config(config)`` takes no ``tune``.  The GPU
      ``refusal`` / ``entry_for`` classmethods are kept as module-level predicates
      (:func:`partitioned_refusal`, :class:`GLACall`) because the NPU ``Kernel`` base has
      no roster resolution, so the op still picks the region from the call.
    - K9: ``threads`` (128 on the gate/summary/scan/``a`` launches, 512 on the replay) is
      removed from every factory call -- it is a CUDA block shape, and the ascend rewrite
      fixes its own.  The stage counts (``g_num_stages``, ``h_num_stages``) stay.

Until the NPU kernel component rewrites the extracted factories for the ascend target,
the imported functions are still the CUDA-target ones: building them here stops at the
target's semantic check (a CUDA-shaped body's ``T.Parallel`` outside a VF block, for
one), which is the pending rewrite rather than a port defect.  The structure (region
selection, config selection, pipeline order, dispatch) is ported so it is ready once
they are rewritten.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Optional, Tuple

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel

# Part A: the GPU TileLang kernel factories extracted by extract_tl_kernel.py (single
# output file ``_gpu_kernels.py``).  They are the GPU (CUDA-target) implementations
# imported as-is -- the reference the NPU kernel component rewrites for the ascend target.
# A later Stage 5 integration replaces this import with its baseline/perf_opt
# source-selection block.
# ---------------------------------------------------------------------------
# Kernel source selection: baseline vs perf_opt (Stage 4 tuned)
#
# Exactly one source block below is active; toggle by swapping the comment.
# Default policy: the perf_opt source becomes active once tuned drop-in
# kernels (same factory signatures) land at
# .gla_fwd_kernel/perf_opt/{func}.py and pass their L0/L1 regression;
# the baseline (Stage 3) source is active otherwise.  ``pytest tests/ops/``
# and ``pytest benchmarks/ops/`` dispatch through whichever source is
# active here.
# ---------------------------------------------------------------------------
# --- baseline (Stage 3) ------------------------------------------------------
from .gla_fwd_kernel import (
    _gla_fwd_h0_scan_kernel,
    _gla_fwd_h_summary_kernel,
    _gla_fwd_partitioned_replay_kernel,
    gla_fwd_a_kernel,
    gla_precompute_g_kernel,
)
# --- perf_opt (Stage 4 tuned) ------------------------------------------------
# from .gla_fwd_kernel.perf_opt._gla_fwd_h0_scan_kernel import _gla_fwd_h0_scan_kernel
# from .gla_fwd_kernel.perf_opt._gla_fwd_h_summary_kernel import _gla_fwd_h_summary_kernel
# from .gla_fwd_kernel.perf_opt._gla_fwd_partitioned_replay_kernel import _gla_fwd_partitioned_replay_kernel
# from .gla_fwd_kernel.perf_opt.gla_fwd_a_kernel import gla_fwd_a_kernel
# from .gla_fwd_kernel.perf_opt.gla_precompute_g_kernel import gla_precompute_g_kernel

__all__ = [
    "CHUNK_SIZE",
    "PARTITION_CHUNKS",
    "GLACall",
    "GLADensePrefillPartitionedKernel",
    "dense_refusal",
    "extents_refusal",
    "partitioned_refusal",
]

# Tokens per chunk (GPU ``GLAChunkedFwdKernel.__init__`` default).
CHUNK_SIZE = 64

# Chunks one partition holds (GPU ``GLADensePrefillPartitionedKernel.default_config``).
# It is also the granularity the class's own limit is stated in: a call must be a whole
# number of 1024-token partitions.
PARTITION_CHUNKS = 16


# ---------------------------------------------------------------------------
# Device helpers (K6: every device query goes through the device backend)
# ---------------------------------------------------------------------------


def _device() -> str:
    """The device backend's tensor-placement name."""
    return get_device_backend().name


def _device_of(device_index: Optional[int]) -> torch.device:
    """The backend's device, pinned to *device_index* when the build names one."""
    return (
        torch.device(_device(), device_index)
        if device_index is not None
        else torch.device(_device())
    )


def _require_device_tensors(owner: str, **named: torch.Tensor) -> None:
    """Raise unless every named tensor already lives on the device backend (O1)."""
    backend = get_device_backend()
    for name, tensor in named.items():
        if not backend.is_device_tensor(tensor):
            raise ValueError(f"{owner} runs on {backend.name}; got {name} on {tensor.device}")


# ---------------------------------------------------------------------------
# Call record (the GPU ``GLACall`` fields this region reads; NPU-local)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GLACall:
    """One GLA inference call, with the recurrence facts the op fixed."""

    batch: int = 0
    seq_len: int = 0
    heads: int = 0
    dim_k: int = 0
    dim_v: int = 0
    dtype: Optional[torch.dtype] = None
    scale: float = 0.0
    varlen: bool = False
    # Whether the call supplies initial_state, rather than starting from zero.
    has_initial_state: bool = False
    num_sequences: int = 0
    device_index: Optional[int] = None


# ---------------------------------------------------------------------------
# Region predicates (the GPU ``refusal`` classmethods, kept as functions)
# ---------------------------------------------------------------------------


def head_count_refusal(*counts: int) -> Optional[str]:
    """Why no in-tree linear-attention kernel serves these head counts, or ``None``.

    Every model that runs a gated delta rule, a delta rule or GLA splits its state into an
    even number of heads, or into a single one, so an odd count above one is declined
    rather than tuned for.
    """
    for count in counts:
        if count != 1 and count % 2:
            return f"requires an even head count or a single head, got {count}"
    return None


def extents_refusal(call: GLACall) -> Optional[str]:
    """Why the in-tree GLA kernels do not compile *call*'s head count, widths and dtype."""
    reason = head_count_refusal(call.heads)
    if reason is not None:
        return reason
    if call.dim_k != call.dim_v or call.dim_k not in (64, 128):
        return f"requires K = V in (64, 128), got {call.dim_k} and {call.dim_v}"
    if call.dtype not in (torch.float16, torch.bfloat16):
        return f"requires float16 or bfloat16, got {call.dtype}"
    return None


def dense_refusal(call: GLACall) -> Optional[str]:
    """Why *call* is not a dense (not packed) call with K = V in {64, 128} in fp16 or bf16."""
    if call.varlen:
        return "serves a dense call, not a packed one"
    return extents_refusal(call)


def partitioned_refusal(call: GLACall) -> Optional[str]:
    """Why the partitioned dense-prefill region does not serve *call*, or ``None``.

    The region shares the dense extents (K = V in {64, 128}, an even head count, 16-bit
    activations) and adds its own build limits: every row is a whole number of
    1024-token partitions, because the summary and replay programs walk chunks in
    :data:`PARTITION_CHUNKS` groups, and the chunk tiling itself must form whole GEMM
    tiles (:meth:`GLADensePrefillPartitionedKernel.region_refusal`).
    """
    reason = dense_refusal(call)
    if reason is not None:
        return reason
    if call.seq_len % (CHUNK_SIZE * PARTITION_CHUNKS):
        return (
            "requires a whole number of "
            f"{CHUNK_SIZE * PARTITION_CHUNKS}-token partitions, got {call.seq_len}"
        )
    return GLADensePrefillPartitionedKernel.region_refusal(call.dim_k, call.dim_v, CHUNK_SIZE)


# ---------------------------------------------------------------------------
# Kernel: partitioned dense prefill (the GPU SM90 form)
# ---------------------------------------------------------------------------


class GLADensePrefillPartitionedKernel(Kernel):
    """GLA prefill with parallel partition summaries and fused output replay.

    NPU adaptations:

    - K5: ``supported_archs = None`` (was ``[90]``).
    - K6: every device allocation names the backend, and the GPU's per-board
      ``_PARTITION_FITS`` calibration is not consulted (see the module docstring).
    - K8: no autotune; the GPU ``refusal`` / ``entry_for`` hooks live in
      :func:`partitioned_refusal` and :class:`GLACall`.
    - K9: no ``threads`` in the factory calls.

    Args:
        batch: Rows in the call (``B``).
        seq_len: Tokens per row (``S``), a multiple of
            ``CHUNK_SIZE * PARTITION_CHUNKS`` (1024).
        heads: Recurrent heads (``H``), even or one.
        dim_k: Key width (``K``), 64 or 128.
        dim_v: Value width (``V``), equal to ``dim_k``.
        scale: Query scale (positive; the op resolves ``None`` to ``K**-0.5``).
        dtype: Activation dtype (float16 or bfloat16).
        has_initial_state: The scan reads a starting state rather than zeros.
        config: Optional dict of tiling knobs (see :attr:`default_config`).
        device_index: Device the programs are built for.
    """

    # K5: [90] (CUDA SM) -> None (all architectures).
    supported_archs: Optional[list] = None

    # The ascend backend does not use the NPUIR Developer/Expert declaration.
    ascend_mode = "Developer"

    def __init__(
        self,
        batch: int,
        seq_len: int,
        heads: int,
        dim_k: int,
        dim_v: int,
        scale: float,
        dtype: torch.dtype,
        has_initial_state: bool = False,
        config: Optional[Dict[str, Any]] = None,
        *,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.has_initial_state = has_initial_state
        if seq_len % (CHUNK_SIZE * PARTITION_CHUNKS):
            raise ValueError("partitioned GLA requires T divisible by 1024")
        if dim_k not in (64, 128) or dim_v not in (64, 128):
            raise ValueError("partitioned GLA requires K,V in {64,128}")
        self.batch = batch
        self.seq_len = seq_len
        self.heads = heads
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.chunk_size = CHUNK_SIZE
        self.scale = scale if scale > 0 else dim_k**-0.5
        # The op always returns the state the last token leaves (the GPU class did too).
        self.output_final_state = True
        self.dtype = dtype
        self.device_index = device_index
        self.init_config(config)
        # The build that starts from zero never reads it; one element keeps the dynamic
        # extent bound (K6: the GPU placed it on "cuda").
        self._unread_state = torch.empty(1, dtype=torch.float32, device=_device_of(device_index))
        self._build_kernels(self.config)

    @staticmethod
    def region_refusal(dim_k: int, dim_v: int, chunk_size: int) -> Optional[str]:
        """Why the default tiling cannot build these extents, or ``None`` when it can.

        Its GEMMs take whole 16 x 8 tiles: the chunk either fills both warps' rows (a
        multiple of 32) or one warp's (16, the warps then splitting the columns), and the
        state update needs ``dim_k / 2`` a multiple of 32 or exactly 16 (GPU
        ``GLAChunkedFwdKernel.region_refusal``).
        """
        if not (chunk_size == 16 or chunk_size % 32 == 0):
            return f"chunk_size={chunk_size} must be 16 or a multiple of 32"
        if not (dim_k % 64 == 0 and dim_v % 32 == 0 or dim_k == 32 and dim_v % 64 == 0):
            return (
                f"dim_k={dim_k}, dim_v={dim_v}: dim_k must be a multiple of 64 with dim_v a "
                "multiple of 32, or 32 with dim_v a multiple of 64"
            )
        return None

    @property
    def default_config(self) -> Dict[str, Any]:
        """The GPU partition schedule, less the CUDA launch shapes (K9).

        ``partition_chunks`` is the chunks one partition holds; the key/value split gives
        the summary program its GEMM shapes; the two stage counts are the pipelining
        depths of the gate pass and the summary pass.
        """
        return {
            "partition_chunks": PARTITION_CHUNKS,
            "num_v_partitions": 1,
            "num_k_partitions": 2,
            "g_num_stages": 2,
            "h_num_stages": 2,
        }

    def _build_kernels(self, config: Dict[str, Any]) -> None:
        """Build the five launches (K9: no ``threads``, which were CUDA block shapes)."""
        partition_chunks = config["partition_chunks"]
        gate_dtype = "float16"
        self._g_fn = gla_precompute_g_kernel(
            self.batch,
            self.seq_len,
            self.heads,
            self.dim_k,
            CHUNK_SIZE,
            self.dtype_str,
            gate_dtype,
        )(config["g_num_stages"])
        self._summary_fn = _gla_fwd_h_summary_kernel(
            self.batch,
            self.seq_len,
            self.heads,
            self.dim_k,
            self.dim_v,
            CHUNK_SIZE,
            partition_chunks,
            self.dtype_str,
            gate_dtype,
            num_v_partitions=config["num_v_partitions"],
            num_k_partitions=config["num_k_partitions"],
        )(config["h_num_stages"])
        self._scan_fn = _gla_fwd_h0_scan_kernel(
            self.batch,
            self.heads,
            self.seq_len // (CHUNK_SIZE * partition_chunks),
            self.dim_k,
            self.dim_v,
            has_initial_state=self.has_initial_state,
        )()
        self._a_fn = gla_fwd_a_kernel(
            self.batch,
            self.seq_len,
            self.heads,
            self.dim_k,
            CHUNK_SIZE,
            self.scale,
            self.dtype_str,
            gate_dtype,
        )()
        self._replay_fn = _gla_fwd_partitioned_replay_kernel(
            self.batch,
            self.seq_len,
            self.heads,
            self.dim_k,
            self.dim_v,
            CHUNK_SIZE,
            partition_chunks,
            self.scale,
            self.dtype_str,
            gate_dtype,
        )()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the five launches and return ``(o, final_state)``.

        Args:
            q: Queries, ``(B, S, H, K)`` in the build dtype.
            k: Keys, shaped like *q*.
            v: Values, ``(B, S, H, V)``.
            g: Log-space per-key gate, shaped like *q*.
            initial_state: FP32 ``(B, H, K, V)`` state to continue from, or ``None``.
            cu_seqlens: Refused -- the dense region serves equal-length rows only.
            cu_seqlens_cpu: Refused with *cu_seqlens*.

        Returns:
            ``o`` shaped like *v* in the activation dtype, and the FP32
            ``(B, H, K, V)`` state the last token leaves.
        """
        if cu_seqlens is not None or cu_seqlens_cpu is not None:
            raise ValueError("the in-tree GLA dense-prefill kernel does not support packed varlen")
        _require_device_tensors(type(self).__name__, q=q, k=k, v=v, g=g)
        if self.has_initial_state and initial_state is None:
            raise ValueError("the build reads initial_state, but the call passed none")
        state = initial_state if self.has_initial_state else self._unread_state
        gate = self._g_fn(g)
        summaries, log_decays = self._summary_fn(k, v, gate)
        partition_states = self._scan_fn(summaries, log_decays, state)
        a = self._a_fn(q, k, gate)
        return self._replay_fn(q, k, v, gate, partition_states, a)
