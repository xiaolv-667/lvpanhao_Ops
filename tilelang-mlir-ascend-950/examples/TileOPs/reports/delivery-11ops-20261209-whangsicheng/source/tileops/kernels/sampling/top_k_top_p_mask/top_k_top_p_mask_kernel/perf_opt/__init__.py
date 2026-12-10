"""Stage 4 (perf_opt) kernel source for ``top_k_top_p_mask``.

Drop-in replacement for the Stage 3 module of the same factory name; the wrapper's
baseline/perf_opt switch block imports ``_top_k_top_p_mask_kernel`` from here once the
perf_opt regression has passed.  ``_top_k_top_p_mask_kernel.py`` is byte-identical to
``examples/top_k_top_p_mask_opt2/perf_opt/TopKTopPMaskFwdOp.py`` (the file every
``phase=final`` record in that task's ``perf_records.jsonl`` was measured on).

The tuned defaults are unchanged from the baseline (``block_size`` 8192 for 16-bit /
4096 for float32, ``slots = ceil(vocab / block_size)``): the Stage 4 change is inside the
kernel (the top-p tie clamp no longer reads the row twice), not a configuration change, so
the wrapper's ``default_config`` needs no paired constant.
"""

from ._top_k_top_p_mask_kernel import _top_k_top_p_mask_kernel

__all__ = ["_top_k_top_p_mask_kernel"]
