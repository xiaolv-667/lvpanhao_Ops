"""TopKTopPMaskFwdOp NPU kernel wrapper (Kernel class; Stage 3 replaces the kernels).

Mask each row of ``[B, V]`` logits to its ``k[b]`` largest values, then to the
nucleus ``p[b]`` of those, every other value replaced by ``-inf``::

    masked_logits[b, v] = logits[b, v]      if it is in row b's top k and its
                                             more probable survivors hold less
                                             than p[b] of the surviving mass
                        = -inf             otherwise

``TopPMaskFwdOp(TopKMaskFwdOp(logits, k), p)``: the top-k filter runs first and
top-p's probabilities are the softmax over the tokens it kept.  ``0 <= p <= 1``
is the caller's obligation; a NaN ranks above every number and is masked
wherever ``k`` filters the row, while a row whose largest surviving logit is
NaN or ``+inf`` has no finite probability for top-p to compare and top-p
removes nothing from it.

Ported from the GPU kernel file
``{gpu_repo_root}/src/tileops/kernels/sampling/top_k_top_p_mask.py``
(``TopKTopPMaskFwdKernel``, the only class the GPU op's ``kernel_types`` map
installs).  The GPU holds a row in a cluster of CTAs' registers, selects the
row's k-th largest value by an 8-bit most-significant-digit radix select, then
narrows the key range above that threshold, weighted by the softmax of the
surviving values, until the smallest key the nucleus keeps is settled; both
bounds are keys, so the mask is one comparison per element.

Adaptation summary (GPU -> NPU):

  **Part A -- TileLang kernel functions** (extracted + imported):
    The GPU TileLang factory ``_top_k_top_p_mask_kernel`` (which builds the
    ``@tilelang.jit`` ``_top_k_top_p_mask_func(threads, cluster, slots)``
    around the ``@T.prim_func`` body) is extracted by
    ``extract_tl_kernel.py`` (resolution pattern A: the ``self.kernel`` member
    of the kernel class) and imported as-is from
    ``_top_k_top_p_mask_fwd_kernels.py``, the single output file shared by every
    per-kernel migration prompt for this op.  Its helpers ``merge_counts`` /
    ``rank_in_bins`` and the GPU ``csrc_include`` flags are appended to that
    file, so the package is self-contained.  K1-K4 adaptations (decorator
    target, grid/sync semantics, ``threads`` removal, padding strategy) belong
    to the NPU kernel component.

  **Part B -- Kernel class** (ported in full):
    Config selection, the row-width limit and the ``forward`` dispatch are the
    GPU kernel's, with the NPU adaptations below.  The GPU ``SamplingCall``
    (shape / dtype / device facts plus ``arch`` and ``sm_count``, used by
    ``cluster_plan``) is replaced by explicit constructor arguments, because the
    NPU project has no CallSpec machinery.

    K5: ``supported_archs = None`` (was ``[80, 86, 89, 90]``, CUDA SM ints).
    K8: no autotune -- ``default_config`` is the GPU heuristic only and
        ``init_config(config)`` takes no ``tune`` argument.
    K9: ``threads`` removed.  The GPU's per-CTA CUDA thread count times the
        vector width, ``threads * vec`` (the elements one CTA walks per slot),
        becomes the kernel's per-block work unit ``block_size``;
        ``default_config`` returns ``{"block_size", "slots"}`` and ``forward``
        passes no ``threads``.
    K10: no T.macro factories of this op's own; the two shared radix-select
        macros are in the extracted file (Part A).
    K11: not applicable -- this op is a per-row radix select plus a weighted
        walk, not an elementwise map.
    O5: the GPU's ``refusal`` (a classmethod on the call) is folded into
        ``__init__``: the int32 index range and the widest row the launch
        policy holds are checked before anything is built, with the GPU's
        messages.
    GPU ``cluster`` is dropped: thread-block clusters do not exist on Ascend,
        so one block owns a row -- exactly the GPU's ``cluster == 1`` branch
        (its SM89 shape) and its ``_MAX_SLOTS_ONE_CTA`` slot budget.  ``slots``
        keeps its meaning: the number of block-sized slices that span a row,
        i.e. the GPU ``cluster_plan`` arithmetic with ``cluster = 1``.

  Pre-Stage-3 note: the imported factory is still the GPU (CUDA target)
  implementation whose inner callable takes ``(threads, cluster, slots)``.
  ``forward`` already passes the NPU-shaped ``{"block_size", "slots"}``, so it
  becomes callable once the NPU kernel component rewrites the factory for the
  Ascend target and drops ``threads`` / ``cluster`` from its callable (K3/K9).
  Running ``forward`` before that rewrite fails -- this is the expected
  scaffold state.
"""

from __future__ import annotations

from typing import ClassVar, Optional

import torch

from tileops.kernels.kernel_base import Kernel

# Part A: the GPU TileLang kernel factory extracted by extract_tl_kernel.py
# (single output file ``_top_k_top_p_mask_fwd_kernels.py``).  It is the GPU
# (CUDA-target) implementation imported as-is -- the reference the NPU kernel
# component rewrites for the Ascend target.  A later Stage 5 integration may
# replace this import with a baseline/perf_opt source-selection block.
# ---------------------------------------------------------------------------
# Kernel source selection: baseline vs perf_opt (Stage 4 tuned)
#
# Exactly one source block below is active; toggle by swapping the comment.
# Default policy: the perf_opt source becomes active once tuned drop-in
# kernels (same factory signatures) land at
# .top_k_top_p_mask_kernel/perf_opt/{func}.py and pass their L0/L1 regression;
# the baseline (Stage 3) source is active otherwise.  ``pytest tests/ops/``
# and ``pytest benchmarks/ops/`` dispatch through whichever source is
# active here.
# ---------------------------------------------------------------------------
# --- baseline (Stage 3) ------------------------------------------------------
# from .top_k_top_p_mask_kernel import _top_k_top_p_mask_kernel
# --- perf_opt (Stage 4 tuned) ------------------------------------------------
from .top_k_top_p_mask_kernel.perf_opt._top_k_top_p_mask_kernel import _top_k_top_p_mask_kernel

__all__ = ["TopKTopPMaskFwdKernel"]

# Widest vectorized global access the GPU kernel plans for (K6: alignment facts
# come from the selected platform; the GPU value is
# ``tileops.kernels.constants.VECTOR_ACCESS_BYTES`` = 16, and the NPU kernel
# component re-derives the Ascend access granularity).
VECTOR_ACCESS_BYTES: int = 16


def vector_aligned(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """*t*, or a copy of it when its storage does not start on a 16-byte vector boundary.

    The GPU ``Kernel`` base module's helper (``tileops/kernels/kernel_base.py``);
    the NPU base has no such utility, so it is carried here for the one caller:
    an input the kernel reads in 16-byte vectors.
    """
    return t.clone() if t is not None and t.data_ptr() % VECTOR_ACCESS_BYTES else t


class TopKTopPMaskFwdKernel(Kernel):
    """Mask each row of logits to its top ``k``, then to the nucleus ``p`` of those,
    reading and writing each row once.

    A row holds the k-th largest value found by an exact radix select (one 8-bit
    digit settled per pass over the order-preserving key of each value, with a
    sample per lane bracketing the digit values that can hold the k-th key),
    then the nucleus bound is walked down the weighted key range above it until
    the smallest key the nucleus keeps is settled.  Both bounds are keys, so the
    mask is one comparison per element, and the select is exact for every input,
    ties and NaN included.

    NPU adaptations:

    - K5: ``supported_archs = None`` (all architectures).
    - K8: autotune removed; heuristic config selection only.
    - K9: ``threads`` removed; the per-block work unit is ``block_size``.
    - The GPU ``SamplingCall`` / ``refusal`` fact bundle is replaced by the
      ``(batch, vocab, dtype)`` constructor arguments plus the checks below.

    Args:
        batch: rows of ``logits`` (``B``).
        vocab: vocabulary width (``V``).
        dtype: storage dtype of ``logits`` (float16, bfloat16 or float32).
        config: Optional kernel configuration dict (``{"block_size", "slots"}``).
        device_index: device the kernel is built for (``None`` = current).
    """

    ascend_mode = None

    # K5: [80, 86, 89, 90] (CUDA SM) -> None (all architectures).
    supported_archs: Optional[list] = None

    # Launch policy, fitted on the manifest rows with the GPU benchmark
    # (preserved: it fixes the per-block work unit and the row-width limit).
    _THREADS: ClassVar[int] = 1024
    # Slots a block holds before it must spread a row.  The GPU value is
    # ``_MAX_SLOTS_ONE_CTA`` -- the no-cluster case, which is the Ascend shape
    # (one block owns a row): the fewest slots that hold llama 3's float32
    # vocabulary, 128256 values.
    _MAX_SLOTS: ClassVar[int] = 32

    def __init__(
        self,
        batch: int,
        vocab: int,
        dtype: torch.dtype,
        config: Optional[dict] = None,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__(device_index=device_index)
        # GPU ``TopKTopPMaskFwdKernel.refusal``, folded into construction (O5).
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(
                f"logits must be float16, bfloat16 or float32, got {dtype}"
            )
        if int(batch) <= 0 or int(vocab) <= 0:
            raise ValueError("batch and vocab must both be > 0")
        if int(batch) * int(vocab) > 2**31 - 1:
            raise ValueError(
                f"indexes elements with int32, and B * V = {int(batch) * int(vocab)}"
            )
        self.batch = int(batch)
        self.vocab = int(vocab)
        self.dtype = dtype
        if self.vocab > self.widest_row:
            raise ValueError(
                f"supports rows of at most {self.widest_row} values, and V = {self.vocab}"
            )
        self.kernel = _top_k_top_p_mask_kernel(self.batch, self.vocab, self.dtype_str)
        self.init_config(config)

    @property
    def block_size(self) -> int:
        """Elements one block walks per slot (K9: the GPU ``threads * vec``)."""
        return self._THREADS * (VECTOR_ACCESS_BYTES // self.dtype.itemsize)

    @property
    def widest_row(self) -> int:
        """Longest row the launch policy holds at ``_MAX_SLOTS`` slots."""
        return self.block_size * self._MAX_SLOTS

    @property
    def default_config(self) -> dict:
        """Per-specialization heuristic config (K8: heuristic only, no autotune).

        K9: the GPU ``{"threads", "cluster", "slots"}`` becomes
        ``{"block_size", "slots"}`` -- ``threads * vec`` collapsed into
        ``block_size``, and ``cluster`` dropped (one block owns a row).  The
        slot count is the GPU ``cluster_plan`` arithmetic at ``cluster = 1``:
        ``ceil(vocab / (threads * vec))``.
        """
        return {
            "block_size": self.block_size,
            "slots": -(-self.vocab // self.block_size),
        }

    def forward(
        self, logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        """Return the masked copy of ``logits``; nothing is written in place.

        Args:
            logits: ``[batch, vocab]`` contiguous logits in the kernel dtype.
            k: ``[batch]`` int32, each at least 1.
            p: ``[batch]`` float32 in ``[0, 1]``.

        Returns:
            A new ``[batch, vocab]`` tensor, ``-inf`` where masked.
        """
        out = torch.empty_like(logits)
        if logits.numel() == 0:
            return out
        # A row that is a whole number of vectors is read as vectors, from the
        # start of the storage; any other row is read element by element.
        vec = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        if self.vocab % vec == 0:
            logits = vector_aligned(logits)
        key = tuple(sorted(self.config.items()))
        if getattr(self, "_compiled_key", None) != key:
            # ``self.kernel(**self.config)`` runs the whole tilelang.compile path
            # (IR build + kernel-cache lookup, ~100-200 ms/call); the compiled
            # call itself is ~60 us.  Compile once per config and reuse.
            self._compiled = self.kernel(**self.config)
            self._compiled_key = key
        self._compiled(logits.view(-1), k, p, out.view(-1))
        return out
