# Engram fwd s96 ablation raw summary (direct msopprof, PipeUtilization max)

| branch | module | Task Duration(us) | vec | scalar | mte2 | mte3 |
|---|---|---:|---:|---:|---:|---:|
| base | deployed _engram_gate_conv_fwd_kernel.py | 8.549 | 4.5364 | 2.2273 | 1.3976 | 1.6891 |
| nostat | fwd_ablate_nostat.py | 8.715 | 4.3455 | 2.4509 | 1.5515 | 1.3079 |
| nog | fwd_ablate_nog.py | 6.911 | 2.7733 | 2.5030 | 1.5200 | 1.4255 |
| readback | fwd_readback.py (median of 8.471/8.970) | 8.721 | 4.6539 | 2.7885 | 1.4388 | 1.7897 |
| minbody | fwd_ablate_minbody.py | 4.705 | 0.2739 | 2.7436 | 1.3558 | 2.3073 |
| loadearly | fwd_loadearly.py (median of 8.092/9.092) | 8.592 | 4.4061 | 2.5745 | 1.3158 | 1.4982 |

Reading: removing stores (nostat) or all arithmetic (minbody) does NOT lower `scalar` -> the scalar is pipe
serialisation/wait, not a scalarised builtin. The `nog` branch removes the only large vector lever (-1.64 us)
but is incorrect; the correct `vh_ub` read-back (readback) needs a VST_VLD barrier that cancels the saving.
