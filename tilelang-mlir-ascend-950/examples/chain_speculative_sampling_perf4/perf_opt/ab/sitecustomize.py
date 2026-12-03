"""Auto-import hook (sitecustomize): run the production path on a candidate kernel.

``tileops-report`` profiles through msprof, which re-runs the operator in a fresh
subprocess from a generated script; that process imports the op wrapper itself,
so an in-process re-binding cannot reach it.  This ``sitecustomize`` (picked up by
every interpreter that has this directory on ``PYTHONPATH``) arms a one-shot
post-import hook: as soon as the op module has been imported -- before any op
instance exists -- the wrapper's kernel factory is re-bound to the candidate
named by ``CHAIN_CAND``.  The integration package is never touched.  Without
``CHAIN_CAND`` nothing is installed.
"""

import os

_CAND = os.environ.get("CHAIN_CAND")

if _CAND:
    import builtins
    import sys

    _TARGET = "tileops.ops.sampling.chain_speculative_sampling"
    _orig_import = builtins.__import__

    def _patch(mod):
        sys._chain_cand_patched = True   # set first: the work below imports
        import importlib.util

        spec = importlib.util.spec_from_file_location("chain_spec_candidate", _CAND)
        cand = importlib.util.module_from_spec(spec)
        sys.modules["chain_spec_candidate"] = cand
        spec.loader.exec_module(cand)
        kcls = mod.ChainSpeculativeSamplingFwdKernel
        kmod = sys.modules[kcls.__module__]
        kmod._chain_speculative_sampling_kernel = cand._chain_speculative_sampling_kernel
        print(f"[chain-cand] injected {_CAND} into {kmod.__name__}", flush=True)

    def _hooked_import(name, *args, **kwargs):
        mod = _orig_import(name, *args, **kwargs)
        if not getattr(sys, "_chain_cand_patched", False):
            target = sys.modules.get(_TARGET)
            if target is not None and hasattr(target, "ChainSpeculativeSamplingFwdKernel"):
                try:
                    _patch(target)
                except Exception as exc:  # never break an unrelated interpreter
                    sys._chain_cand_patched = True
                    print(f"[chain-cand] injection failed: {exc}", flush=True)
        return mod

    builtins.__import__ = _hooked_import
