"""Stage 4 (perf_opt) kernel source for ``top_k_mask``.

Drop-in replacement for the Stage 3 module of the same factory name; the wrapper's
baseline/perf_opt switch block imports ``_top_k_mask_kernel`` from here once the
perf_opt regression has passed.  ``_top_k_mask_kernel.py`` is byte-identical to
``examples/top_k_mask_opt/perf_opt/TopKMaskFwdOp.py`` (sha256
``314af523446510883f1be23ece9e42853b042233ea534b2db311d06545e1c407``), the file every
``phase=final`` record in that task's ``perf_records.jsonl`` was measured on.

The tuned default config is unchanged from the baseline (``block_size`` 8192 for 16-bit /
4096 for float32, ``slots = ceil(vocab / block_size)``): the Stage 4 change is inside the
kernel (both tile loops run a 3-deep DMA pipeline, ``T.Pipelined(slots, num_stages=3)``),
not a configuration change, so the wrapper's ``default_config`` needs no paired constant.
"""

from ._top_k_mask_kernel import _top_k_mask_kernel

__all__ = ["_top_k_mask_kernel"]
