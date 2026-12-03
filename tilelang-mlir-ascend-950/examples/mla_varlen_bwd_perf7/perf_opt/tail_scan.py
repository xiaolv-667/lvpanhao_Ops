"""perf7 varlen tail-geometry scan: S_kv in {1000,1008,1032,1056,2016,2048}
x B in {1,2} x H in {1,4}.  For each cell run the candidate twice on identical
inputs and assert (1) dk/dv bitwise identical across the two launches, (2) no
non-finite cell in dq/dk/dv.  Data-independent failure class, so synthetic
statistics at the right magnitudes are fine.
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
SEQ = (1000, 1008, 1032, 1056, 2016, 2048)
BATCHES = (1, 2)
HEADS = (1, 4)
D_QK, D_V = 192, 128
DT = "bfloat16"
SEED = 7


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    cand = load(str(HERE / "MLAVarlenBwdOp.py"), "vcand_tail")
    rows = []
    g = torch.Generator().manual_seed(SEED)
    for S in SEQ:
        for B in BATCHES:
            for H in HEADS:
                q_lens = [S] * B
                kv_lens = [S] * B
                T = S * B
                q = torch.randn((T, H, D_QK), generator=g, dtype=torch.float32).to(torch.bfloat16)
                k = torch.randn((T, H, D_QK), generator=g, dtype=torch.float32).to(torch.bfloat16)
                v = torch.randn((T, H, D_V), generator=g, dtype=torch.float32).to(torch.bfloat16)
                do = torch.randn((T, H, D_V), generator=g, dtype=torch.float32).to(torch.bfloat16)
                lse = torch.randn((H, T), generator=g, dtype=torch.float32)
                delta = torch.randn((H, T), generator=g, dtype=torch.float32)
                cu = torch.tensor([0] + [S * (i + 1) for i in range(B)], dtype=torch.int32)
                scale = D_QK ** -0.5
                r1 = cand._run_dev(q, k, v, do, lse, delta, cu, cu, True, scale, DT)
                r2 = cand._run_dev(q, k, v, do, lse, delta, cu, cu, True, scale, DT)
                dq1, dk1, dv1 = r1["dq_acc"], r1["dk"], r1["dv"]
                dq2, dk2, dv2 = r2["dq_acc"], r2["dk"], r2["dv"]
                bit = bool(torch.equal(dk1, dk2) and torch.equal(dv1, dv2))
                nf = int(sum(int((~torch.isfinite(t)).sum()) for t in (dq1, dk1, dv1)))
                oob = r1["oob"]
                ok = bit and nf == 0 and oob == 0
                rows.append({"S_kv": S, "B": B, "H": H, "bitwise": bit,
                             "nonfinite": nf, "oob": oob, "ok": ok})
                print(f"S={S:5d} B={B} H={H} bitwise={bit} nonfinite={nf} oob={oob} "
                      f"[{'PASS' if ok else 'FAIL'}]", flush=True)
    bad = [r for r in rows if not r["ok"]]
    out = HERE / "logs" / "tailscan"
    out.mkdir(parents=True, exist_ok=True)
    (out / "varlen_scan.json").write_text(json.dumps({"rows": rows, "bad": len(bad)}, indent=1))
    print(f"[TAIL] {len(rows) - len(bad)}/{len(rows)} cells pass", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
