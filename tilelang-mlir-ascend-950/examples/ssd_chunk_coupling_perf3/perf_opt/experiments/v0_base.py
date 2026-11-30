"""v0: the perf2 (round-2) kernel, unchanged -- region baseline."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness
base = _harness.load_base()
_launch = base._launch
_ssd_chunk_coupling_kernel = base._ssd_chunk_coupling_kernel
golden_ssd_chunk_coupling = base.golden_ssd_chunk_coupling
if __name__ == "__main__":
    _harness.main(base)
