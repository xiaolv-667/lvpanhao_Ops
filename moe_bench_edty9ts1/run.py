
import importlib, sys, torch, torch_npu
sys.path.insert(0, '/workspace/tilelang-mlir-ascend-950/examples/TileOPs')
torch.npu.set_device(0)
import importlib.util
spec = importlib.util.spec_from_file_location("variant_mod", '/workspace/tilelang-mlir-ascend-950/examples/moe_permute_align_perf6/perf_opt/moe_r1_winner_t1024.py')
mod = importlib.util.module_from_spec(spec)
sys.modules["variant_mod"] = mod
spec.loader.exec_module(mod)
w = importlib.import_module('tileops.kernels.moe.moe_permute_align.moe_permute_align')
for name in ("_make_align_kernel", "_make_scatter_kernel", "_make_small_batch_kernel"):
    setattr(w, name, getattr(mod, name))
    w.MoEPermuteAlignKernel.__init__.__globals__[name] = getattr(mod, name)
from tileops.ops.moe.permute_align import MoEPermuteAlignFwdOp
flat = torch.load('/workspace/moe_bench_edty9ts1/args.pt').to("npu")
op = MoEPermuteAlignFwdOp(num_experts=128, block_size=64)
torch.npu.synchronize()
out = op(flat)
torch.npu.synchronize()
