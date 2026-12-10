"""Stage 4 tuned drop-in for the SSD recurrent decode kernel (``SSDRecurrentFwdOp``).

``_ssd_decode_kernel.py`` here is a byte-identical copy of the measured module
``examples/ssd_recurrent_opt_r2/perf_opt/SSDRecurrentFwdOp.py`` (Stage 4 round 2,
sha256 ``6dbf9364...``), so the wrapper's baseline/perf_opt switch block can
import it directly:

    from .ssd_recurrent_kernel.perf_opt._ssd_decode_kernel import _ssd_decode_kernel
    from .ssd_recurrent_kernel.perf_opt._ssd_decode_kernel import pick_rows

Tuned default constants exposed for the switch block:

* ``TUNED_ROWS`` — ``None`` (shape-adaptive: largest divisor of ``d_head`` that is
  ``<= 64``), otherwise a forced ROWS.
* ``TUNED_NUM_STAGES`` — explicit version count of the pipelined task loop (2).
* ``TUNED_GRID_CAP`` — persistent block cap (224 = 4 x 56 vector cores).
* ``TUNED_GRID_BALANCE`` — cap a one-step grid at the core count so it gets a
  2-step pipelined loop (round-2 optimisation; see the module docstring).
* ``TUNED_STORE_L2`` — UB->GM state-store L2 policy; ``"auto"`` resolves through
  ``_store_policy`` to ``"WBH_FV"`` while the state working set is <= 32 MB, else
  the compiler default.
"""

from ._ssd_decode_kernel import (  # noqa: F401
    L2_RESIDENT_STATE_BYTES,
    TUNED_BATCH_GROUP,
    TUNED_BATCH_INNER,
    TUNED_GRID_BALANCE,
    TUNED_GRID_CAP,
    TUNED_NUM_STAGES,
    TUNED_ROWS,
    TUNED_STORE_L2,
    golden_ssd_decode,
    pick_rows,
)

__all__ = [
    "pick_rows",
    "golden_ssd_decode",
    "TUNED_ROWS",
    "TUNED_NUM_STAGES",
    "TUNED_GRID_CAP",
    "TUNED_GRID_BALANCE",
    "TUNED_BATCH_INNER",
    "TUNED_BATCH_GROUP",
    "TUNED_STORE_L2",
    "L2_RESIDENT_STATE_BYTES",
]
