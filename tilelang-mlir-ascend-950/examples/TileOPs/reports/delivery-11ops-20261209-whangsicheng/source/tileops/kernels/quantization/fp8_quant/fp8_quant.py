"""FP8 per-row quantization kernel using TileLang (NPU-adapted).

Quantizes each row of a ``[batch, seq_len_kv, kv_group, index_dim]`` index tensor to
``float8_e4m3fn`` against its own absolute maximum: the row's amax floored at ``1e-4``
divided by 448 is the scale, and each element is the row times the reciprocal of that
scale, clamped to ``[-448, 448]``.  A row is the trailing ``index_dim`` axis, so the
call quantizes ``batch * seq_len_kv * kv_group`` rows.

Ported from the GPU TileOPs ``tileops/kernels/quantization/fp8_quant.py``
(``FP8QuantKernel``).

Adaptation summary (GPU -> NPU):

  **Part A -- TileLang kernel function** (extracted + imported):
    The GPU factory ``_fp8_quant_kernel`` and the constant it reads
    (``FP8_E4M3_MAX``) are extracted by ``extract_tl_kernel.py`` and imported
    as-is from ``_fp8_quant_kernels.py`` -- the single output file shared by the
    op's per-kernel migration prompt.  It is the GPU (CUDA-target)
    implementation: the reference the NPU kernel component rewrites for the
    ascend target.  K1-K4 adaptations (decorator target, ``T.Kernel`` grid/sync
    semantics, ``threads`` removal, padding strategy) belong to that component.
    The extraction ran against a shadow root mirroring the GPU repository's
    ``src/tileops/`` + ``src/tileops/manifest/spec/`` tree in the
    ``tileops/manifest/*.yaml`` layout the extractor expects; the source of
    truth is ``{gpu_repo_root}`` (see ``.migration_meta.json``).

  **Part B -- Kernel class** (ported in full):
    K5: ``supported_archs = None`` (was ``[89, 90]``, CUDA SM ints).
    K6: the GPU launch heuristic sizes a block against a CUDA vector-access
        width; the three CUDA thread-count constants it plans with
        (``_LANE_THREADS``, ``_ROW_THREADS``, ``VECTOR_ACCESS_BYTES = 16``) are
        kept as pure arithmetic here -- the ascend resource budgets are the NPU
        kernel component's to check when it rewrites the factory.
    K8: ``autotune_configs`` removed (the GPU class had no ``autotune()`` /
        ``tune`` parameter either); ``init_config(config)`` takes no ``tune``.
    K9: ``threads`` is not a config knob -- ``default_config`` returns
        ``{"block_m"}`` only and ``forward`` dispatches ``block_m``.  The
        extracted GPU factory still takes ``threads`` as a build argument (K3:
        preserved in extraction), so the class keeps computing it and passes it
        to the factory; the NPU component drops it when it rewrites the factory.

  Pre-Stage-3 note: the imported factory is still the GPU implementation whose
  prim_func opens a CUDA thread domain.  ``forward`` dispatches the same way the
  GPU class did, so it becomes callable once the NPU kernel component rewrites
  the factory for the ascend target.  Running ``forward`` before that rewrite
  fails -- this is the expected scaffold state.

Args:
    batch: Batch size.
    seq_len_kv: Key/value sequence length.
    kv_group: Number of key/value groups.
    index_dim: Index (head) dimension.
    dtype: Torch dtype of the tensor being quantized.  The output element type is
        fixed at ``torch.float8_e4m3fn`` and the scale at ``torch.float32``, so
        this is the kernel's only free dtype.
    config: Optional dict with ``"block_m"``.
    device_index: Device the kernel is built for.
"""

from __future__ import annotations

from typing import ClassVar, Optional, Tuple

import torch

from tileops.kernels.kernel_base import Kernel

# Part A: the GPU TileLang kernel factory extracted by extract_tl_kernel.py
# (single output file ``_fp8_quant_kernels.py``).  It is the GPU (CUDA-target)
# implementation imported as-is -- the reference the NPU kernel component rewrites
# for the ascend target.  A later Stage 5 integration replaces this import with its
# baseline/perf_opt source-selection block.  ``FP8_E4M3_MAX`` is emitted next to the
# factory by the extractor itself, so the extracted file is self-contained.
# ---------------------------------------------------------------------------
# Kernel source selection: baseline vs perf_opt (Stage 4 tuned)
#
# Exactly one source block below is active; toggle by swapping the comment.
# Default policy: the perf_opt source becomes active once tuned drop-in
# kernels (same factory signatures) land at
# .fp8_quant_kernel/perf_opt/{func}.py and pass their L0/L1 regression;
# the baseline (Stage 3) source is active otherwise.  ``pytest tests/ops/``
# and ``pytest benchmarks/ops/`` dispatch through whichever source is
# active here.
# ---------------------------------------------------------------------------
# --- baseline (Stage 3) ------------------------------------------------------
# from .fp8_quant_kernel import _fp8_quant_kernel
# --- perf_opt (Stage 4 tuned) ------------------------------------------------
from .fp8_quant_kernel.perf_opt._fp8_quant_kernel import _fp8_quant_kernel

__all__ = ["FP8QuantKernel"]

# Widest vectorized global access the GPU kernels plan for: 128 bits (GPU
# ``tileops.kernels.constants.VECTOR_ACCESS_BYTES``).
_VECTOR_ACCESS_BYTES: int = 16


class FP8QuantKernel(Kernel):
    """Per-row fp8 quantization of a ``[B, S_kv, G, D]`` index tensor.

    A block owns whole rows, taken along the flattened ``[B x S_kv x G]`` row axis
    so that its rows are adjacent in memory, and reduces each of them across the
    threads holding it, or inside one thread where the row width leaves the
    reduction no power-of-two group of threads.  Any positive ``block_m`` serves
    any row count.  The NPU kernel component re-designs that thread mapping for
    the ascend block / vector domain; the constructor arguments, config selection
    and dispatch below are the GPU class's.

    NPU adaptations:

    - K5: ``supported_archs = None`` (all architectures).
    - K8: autotune removed; heuristic config selection only,
      ``init_config(config)`` takes no ``tune`` argument.
    - K9: ``threads`` removed from ``default_config``; it stays a build argument
      of the extracted GPU factory (K3).

    Args:
        batch: Batch size.
        seq_len_kv: Key/value sequence length.
        kv_group: Number of key/value groups.
        index_dim: Index (head) dimension.
        dtype: Torch dtype of the tensor being quantized.
        config: Optional dict with ``"block_m"``.
        device_index: Device the kernel is built for.
    """

    # K5: [89, 90] (CUDA SM) -> None (all architectures).
    supported_archs: Optional[list] = None

    # ascend: no NPUIR Developer/Expert mode declaration (platform rules).
    ascend_mode = "Developer"

    # This kernel's GPU launch, not the device's.  A block reducing a row across its
    # threads runs _LANE_THREADS of them; a block reducing a row inside one thread
    # runs _ROW_THREADS.
    _LANE_THREADS: ClassVar[int] = 128
    _ROW_THREADS: ClassVar[int] = 64

    def __init__(
        self,
        batch: int,
        seq_len_kv: int,
        kv_group: int,
        index_dim: int,
        dtype: torch.dtype,
        config: Optional[dict] = None,
        device_index: Optional[int] = None,
    ):
        super().__init__()
        self.batch = batch
        self.seq_len_kv = seq_len_kv
        self.kv_group = kv_group
        self.index_dim = index_dim
        self.dtype = dtype
        self.device_index = device_index
        self._threads, self._block_m = self._launch()
        self.kernel = _fp8_quant_kernel(
            self.batch * self.seq_len_kv * self.kv_group,
            self.index_dim,
            self.dtype_str,
            self._threads,
        )
        self.init_config(config)

    @staticmethod
    def _pow2_floor(n: int) -> int:
        """The largest power of two at most *n*, and at least one."""
        p = 1
        while p * 2 <= n:
            p *= 2
        return p

    def _launch(self) -> tuple[int, int]:
        """Threads a block runs, and rows it owns.

        A row width that is a power of two times an odd number above one cannot both
        give each thread a whole number of vector accesses and leave a power-of-two
        group of threads on each row, which is what the cross-lane reduction takes.
        Such a row goes to one thread whole, so the reduction stays in registers and
        no group exists: ``index_dim=96`` float16 measures 2.783 us that way against
        7.264 with the row split across threads.  Every other width keeps the split,
        faster where the two demands agree: 2.016 us against 2.369 at
        ``index_dim=64``.
        """
        rows = self.batch * self.seq_len_kv * self.kv_group
        odd = self.index_dim
        while odd % 2 == 0:
            odd //= 2
        if odd > 1:
            return self._ROW_THREADS, min(self._ROW_THREADS, self._pow2_floor(rows))
        row_bytes = self.index_dim * self.dtype.itemsize
        widest = self._LANE_THREADS * _VECTOR_ACCESS_BYTES // row_bytes
        return self._LANE_THREADS, self._pow2_floor(min(widest, rows))

    @property
    def default_config(self) -> dict:
        """Default config (K9: ``threads`` is not a config knob)."""
        return {"block_m": self._block_m}

    def forward(self, input_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``input_tensor`` row by row.

        Args:
            input_tensor: ``(batch, seq_len_kv, kv_group, index_dim)``, float16,
                bfloat16 or float32, contiguous.

        Returns:
            New contiguous ``(scale_tensor, output_tensor)``: ``float32``
            ``(batch, seq_len_kv, kv_group)`` scales, and the rows scaled by their
            reciprocal in ``float8_e4m3fn``, shaped as the input.
        """
        rows = self.batch * self.seq_len_kv * self.kv_group
        # K9: only block_m is dispatched; ``threads`` is baked into the factory.
        scale, quant = self.kernel(self.config["block_m"])(input_tensor.view(rows, self.index_dim))
        return scale.view(self.batch, self.seq_len_kv, self.kv_group), quant.view(
            self.batch, self.seq_len_kv, self.kv_group, self.index_dim
        )
