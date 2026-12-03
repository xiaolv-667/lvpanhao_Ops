# RETROSPECTIVE — mla_varlen_bwd (migration-harness)

> 本文件为算子级复盘（Stage 5 集成），逐函数复盘见 `{func}/RETROSPECTIVE.md`。
> 规范：`.agents/skills/tilelang-skill-evolution/references/retrospective-schema.md`

## Stage 5 (integrate) Retrospective — harness, 3 functions — 2026-11-23

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | `integrate_kernel.py` 只做 copy + import 冒烟，**不核对 wrapper 的工厂调用层数**。scaffold 沿用 GPU 的两级工厂形态（`factory(...)(block_n, block_m, num_stages)`），而 Stage 3 产物是一级工厂（直接返回编译后程序）；这类不匹配脚本照常报 `smoke` pass（import 期不触发），首个 report 才以 `Kernel expected 11 inputs, but 3 are provided` 爆出。本任务靠开发前静态核对签名提前修正，dense 任务则是 report 失败后修（`mla_dense_bwd_kernel/integration_log.md#调试历史`）。两次同源 -> 建议脚本增加 AST 核对：比对 wrapper `_compile` 里每个工厂的调用实参数与产物函数签名的参数个数，且当产物函数体尾为 `tilelang.compile(...)`（一级工厂）而 wrapper 做了二次调用时直接 `[error]`。 | `tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd.py#_compile`；`examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/integration_log.md#调试历史`（attempt 1 同症状）；`_bwd_kernel.py#_bwd_kernel`（尾 `return tilelang.compile(_bwd_main, target="ascend")`） | 在 `examples/TileOPs/.agents/skills/add-npu-op/scripts/integrate_kernel.py` 增加「工厂层数/实参数」核对步骤（AST），不匹配即报 `[error]` | R |
| Integrate-flow | `rewrite_wrapper_import` 只替换 import 语句，**不清洗 scaffold 留下的自相矛盾注释**：模块 docstring 仍写 “Pre-Stage-3 note: the imported factories are still the GPU (CUDA target) implementations ... Running `forward` before that rewrite fails -- this is the expected scaffold state”，import 块上方仍是 “Part A: the GPU TileLang kernel factories extracted by extract_tl_kernel.py”。集成后这两段与「baseline (Stage 3) active」直接冲突，dense 与本任务都需手工改写。 | `mla_varlen_bwd.py` docstring 末段与 import 块注释（集成脚本输出 `wrapper_rewritten: true` 之后仍是原文）；`mla_dense_bwd_kernel/integration_log.md#attempt 1`（同一处 cleanup） | 在 `add-npu-op/SKILL.md` 的 Stage 5 步骤加一条「改写后删除/替换 scaffold 的 Pre-Stage-3 与 Part A 注释」，或让 `rewrite_wrapper_import` 顺带处理这两个固定锚点 | R |
| Info-source | 三 kernel op 的 benchmark 无 kernel-scope 归因路径：`msprof` 请求被 4/4 回退 events（`msprof_case_count=0`, `profiler_fallback_count=4`），报告 `benchmark_passed=false` 但 `benchmark_failed=0`、`invalid_profile_count=0`，即「数值有效但不是请求的口径」。现有流程只规定「记录不修复」，没有规定多 kernel op 的采集协议，Stage 4 接手时口径不明。 | `examples/TileOPs/reports/tileops/20261123_180329_503237_MLAVarlenBwdOp/run.json#summary`（`benchmark_passed=false`, `profiler_fallback_count=4`）与 `#warnings`（4 条 “requested msprof but recorded events”） | 在 benchmark/reporting 文档补「多 kernel op：按各 `*_main_kernel` 分别采集求和，或声明 `msprof_kernel_name` 指向主导 kernel；events 口径数值标注为 op-wall」 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| MLA varlen bwd 三段工厂在 Stage 3 均为**一级工厂**：`_delta_kernel(batch,heads,dim_v,dense_seqlen,dtype)` 带 `out_idx=[2]`（2 入 1 出）、`_bwd_kernel(batch,heads,dim_qk,dim_v,dq_kv=0,0,is_causal,scale,dtype,a2_fast=True)` **无** `out_idx`（11 入 0 出）、`_dq_land_kernel(heads,dim_qk,scale,dtype)` 带 `out_idx=[1]`（1 入 1 出）；wrapper 的 `_compile` 必须 `return prep, self.kernel, land`，`default_config` 必须为 `{}`（tiling 编译期冻结），缓存键用 `tuple(sorted(cfg.items()))` | P | `mla_varlen_bwd_kernel/_bwd_kernel.py#_bwd_kernel`（尾 `tilelang.compile(_bwd_main, target="ascend")`）、`#_delta_kernel`（`out_idx=[2]`）、`#_dq_land_kernel`/`#_build`（`out_idx=[1]`）；`mla_varlen_bwd.py#_compile` | `cd examples/TileOPs && /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLAVarlenBwdOp --prof-mode msprof`（未修正前的形态报 `Kernel expected 11 inputs, but 3 are provided`） | tilelang 0.1.15 / Ascend950PR_9579 (dav-3510) / CANN 9.2.1 | pattern-library（NPU wrapper 工厂层数核对） |
| mla_varlen_bwd 集成基准实测（events 口径，op-wall 含 3 次 launch + `dq_acc` 预清零）：ds-v3-8x4k bf16 20774.78 us / fp16 20776.93 us（0.5177 TB/s）、ds-v3-mixed bf16 1727128.59 us（22.13 TOPS）、kimi-k2-4x8k bf16 472266.79 us（30.36 TOPS）；正确性 12/12，avg max abs err 1.77e-02 | D | `examples/TileOPs/reports/tileops/20261123_180329_503237_MLAVarlenBwdOp/run.json#performance.cases` 与 `#summary`（`correctness_passed=true`, `msprof_case_count=0`, `profiler_fallback_count=4`） | `cd examples/TileOPs && TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLAVarlenBwdOp --prof-mode msprof` | tilelang 0.1.15 / Ascend950PR_9579 (dav-3510) / CANN 9.2.1, driver 25.7.rc1.10 | pattern-library 或 bottleneck-patterns（MLA bwd NPU 基线） |
| **负面发现（待 Stage 4 复核，本 Stage 只记录）**：roofline FLOPs 几乎相同的两例延迟差 22.7x —— ds-v3-8x4k 1.434e13 FLOPs / 20.77 ms vs kimi-k2-4x8k 1.434e13 FLOPs / 472.27 ms；ds-v3-mixed 3.822e13 FLOPs 却 1727.13 ms（比 8x4k 慢 83x）。`bench_kernel` 协议为 5 次 untimed warmup + 3 trials x 10 repeats 取 median trial mean，编译已在 warmup 内吸收，故排除「编译耗时残留」。候选方向（未验证假设）：per-request key-tile 负载均衡（grid 上界 `(total_kv // 64 + batch) * heads` 对长 request 的切片）、`dq_acc` fp32 原子累加带宽、events 模式高延迟下的计时可靠性 | C | `run.json#performance.cases`：`MLAVarlenBwdOp-42781b32a36f`（20.77 ms, 690.32 TOPS）vs `MLAVarlenBwdOp-40ce6d108415`（472.27 ms, 30.36 TOPS），二者 `roofline` FLOPs 均 1.434e13；`tileops/benchmark/benchmark_base.py#bench_kernel`（warmup/trials 协议） | 同上 report 命令；对比 `ds-v3-8x4k` 与 `kimi-k2-4x8k` 两 case 的 `latency_us` 与 `performance_tops` | tilelang 0.1.15 / Ascend950PR_9579 / CANN 9.2.1 | bottleneck-patterns（MLA varlen bwd 负载均衡待查） |

### Transferable Lessons（可迁移教训）

- 集成 harness 算子前，先读 Stage 3 产物每个工厂的签名与函数尾：若函数体尾是 `tilelang.compile(...)`（一级工厂，返回已编译程序），wrapper 里对它的二次 `factory(block_n, block_m, num_stages)` 调用必然把 tiling 实参当成输入张量喂进去，报 `Kernel expected N inputs, but M are provided`；此时修 `_compile` 与 `default_config`（置 `{}`），不要动 kernel。
- 带 `out_idx` 的工厂按「入参个数 = 签名实参数，出参个数 = `len(out_idx)`」调用（如 `out_idx=[2]` 的两入一出一律 `out = prep(a, b)`）；无 `out_idx` 的工厂必须把全部形参（含 in-out 累加器）都显式传满，且 in-out 累加器需 host 侧预清零。
- 一次调用启动多个 kernel 的 op，`report` 的 benchmark 会因 `msprof --kernel-name` 无法覆盖整调用而 4/4 回退 events（`benchmark_passed=false` 但 `benchmark_failed=0`、`invalid_profile_count=0`）：这是**口径**问题而非精度/功能失败，`status=partial` + 正确性通过即可判完成，但数值只能当 op-wall 用时，不可用于单 kernel 归因。
- 同一 roofline FLOPs 的两个 workload 若实测延迟差一个数量级，优先怀疑数据搬运/负载均衡或计时口径，而不是算力；把它作为负面发现带数字交给性能阶段，不要在集成阶段改 kernel。

## Stage 5 (integrate) Retrospective — harness, re-run after head-slab fix, 3 functions — 2026-11-24

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | 多 kernel / 多 launch op 的 report 表首列 `Latency (us)` 取的是**整次 capture 各 op 样本的下中位数**，等于某一次 launch（或某个小 kernel）的耗时，而非整调用墙钟：ds-v3-8x4k 显示 120958.6 us（`_bwd_main_kernel` 单次 launch 量级）而 `t_op_us=490616.4`；`benchmark.json#result.tflops` 因此写成 118.56 TFLOP/s（真实 29.23）。`acceptance` 层已改用 `t_op_us` 并带 note `report-underreports: use t_op_us`，但首个数字列与 `result.tflops` 仍是误导源，人工读表极易把修好的 case 判成回退。 | `examples/TileOPs/reports/tileops/20261124_070330_693136_MLAVarlenBwdOp/run.json#performance.cases[0].latency_us`(120958.55) 与 `#...msprof.t_op_us`(490616.36)、`#...acceptance.notes`；`#...msprof.sample_count=7`（4 次 bwd launch + delta + dq_land + ZerosLike） | reporting 文档/实现：captured op 数 > 1 时把 headline `latency_us` 直接取 `t_op_us`（或并列显示 `t_op_us`），并禁止用中位数样本推 `result.tflops` | R |
| Integrate-flow | 「`profiler_valid=false` -> `benchmark_passed=false` -> `status=partial` + CLI 非零」在**多 op capture 但已拿到完整 breakdown** 的情形下过严：本次 4/4 case 的 `msprof.t_op_breakdown` 覆盖了全部 4 个 op（`ZerosLike` + 3 个 `*_main_kernel`），`invalid_acceptance_count=0`、`acceptance.status=measured`，数值可用；唯一原因是 `unfiltered capture contains 4 distinct ops`。现有流程没有「多 op capture 按 breakdown 求和即视为有效」的口径，每次都只能靠人工判 partial 是否等于失败。 | 同上 `run.json#summary`（`benchmark_passed=false`, `msprof_case_count=4`, `invalid_profile_count=4`, `invalid_acceptance_count=0`）与 `#warnings`（4 条 "unfiltered capture contains 4 distinct ops"） | 在 benchmark/reporting 的口径文档中补：多 kernel op 若 breakdown 覆盖全部 captured op，则以 `t_op_us` 为有效口径并置 `profiler_valid=true`；`msprof_kernel_name` 仅适用单 kernel op | R |
| Integrate-flow | `integrate_kernel.py#rewrite_wrapper_import` 的「已集成」判据是正则 `from \.{op_slug}_kernel(?:\.\w+)?\s+import`，只要 wrapper 出现**任意**指向集成包（含子模块，如 `from .{op_slug}_kernel._bwd_kernel import build_kernel, plan_launch`）的 import 就整体跳过改写。本次因此正确地保留了多 launch 版本，但同一机制在「先有辅助 import、后缺 baseline/perf_opt 选择块」的 wrapper 上会静默跳过、导致 baseline 从未被启用（脚本仍报 `smoke` pass，因 import 期两形态都能解析）。 | `examples/TileOPs/.agents/skills/add-npu-op/scripts/integrate_kernel.py#rewrite_wrapper_import`（L279-280 正则前置 return False）；本包 `mla_varlen_bwd.py#L108-123`（选择块 + 子模块辅助 import 并存） | 把判据收窄到「选择块标记」（如 `--- baseline (Stage 3)` 注释或 `__all__`/三个函数名的 import 语句），子模块 import 不计入 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 修复后 msprof 实测（含 breakdown，op 墙钟口径）：ds-v3-8x4k bf16 `t_op_us`=490616.4（`_bwd_main_kernel` 483978.3 / delta 1405.3 / dq_land 3278.2 / ZerosLike 1954.5），fp16 `t_op_us`=490694.1；ds-v3-mixed bf16 1728907.1；kimi-k2-4x8k bf16 470528.4；achieve 29.23 / 29.23 / 22.11 / 30.47 TFLOP/s，MFU(vector) 62.19 / 62.18 / 47.04 / 64.84%（peak 47 TFLOPS，`aic 8.3% / aiv 73.5%` -> 向量瓶颈）。旧报告的 20.77 ms / 690.32 TFLOP/s 系静默 head 伪值。 | D | `examples/TileOPs/reports/tileops/20261124_070330_693136_MLAVarlenBwdOp/run.json#performance.cases`(4 例 `t_op_breakdown`/`acceptance.value`) | `cd examples/TileOPs && TMPDIR=/workspace TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLAVarlenBwdOp --prof-mode msprof` | tilelang 0.1.15 / Ascend950PR_9579 (dav-3510) / CANN 9.2.1 / driver 25.7.rc1.10 | pattern-library / bottleneck-patterns（MLA bwd NPU 基线，供 Stage 4 对照） |
| **「grid 上限 / head-slab 静默」类 bug 的低成本验收手法**：不走大参考，直接用 op 侧 `MLAVarlenBwdWorkload.gen_inputs()` 造 packed 输入跑一次 op，再按 `cu_seqlens` 逐 request、按 head 逐 h 统计 `count_nonzero`，30 s 内即可判定「部分 head/request 全零」；同时读 wrapper 打印的 plan 行（`tiles/slab/launches/max_grid/blocks/useful/idle`）核对 `launches * max_grid <= 65535` 且 `blocks == useful`。本次 H=128/8x4k：`slab=32 launches=4 grid=16640 blocks=66560`，`zero-heads=[]`，heads 126/127 非零。 | P | `examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/integration_log.md#Extra check`；plan 行来自 `mla_varlen_bwd.py#_main_for`；实现见 `/tmp/opencode/mla_s5_head128_check.py` | `/workspace/venv-ascend950/bin/python /tmp/opencode/mla_s5_head128_check.py`（需 `TMPDIR=/workspace TILEOPS_TASK_DIR=.../examples/mla_varlen_bwd`） | tilelang 0.1.15 / Ascend950PR_9579 / CANN 9.2.1 | pattern-library（Stage 5 验收手法） |
| 编译期常量必须进程序缓存键：`head_slab` 由运行期 `total_kv` 经 `plan_launch` 决定（grid 上限 65535 逼出的 slab），wrapper 缓存键为 `(geometry, block_n, plan.slab)`、`build_kernel` 再用 `assert_launch_consistency` 现场重算比对；缺这一维度时「短序列编译的程序」会被长序列复用，launch 出去的 grid 与实际 slab 不符 -> 静默丢 head。 | P | `mla_varlen_bwd.py#_main_for`（键含 `plan.slab`）；`_bwd_kernel.py#build_kernel`/`assert_launch_consistency` | 同一 op 先跑 4x4k 再跑 8x4k（slab 32 -> 仍需 4 launch，但键不同）；去掉 `plan.slab` 后 `assert_launch_consistency` 报 grid 不一致 | tilelang 0.1.15 / Ascend950PR_9579 / CANN 9.2.1 | pattern-library（NPU 多 launch op 缓存键） |
| ds-v3-mixed 的 per-FLOP 差距归因（供 Stage 4，不是本次修复的遗留）：relative to 8x4k，FLOPs 2.67x 而 `t_op_us` 3.52x（1728.9 / 490.6）-> 单 FLOP 效率 0.76x。其 grid 仅 510 个 (request,n0) tile，而单 request 行数从 512 到 16384（key-tile 数 8..256），block 间工作量相差 32x；8x4k 是 8 个等长 request（520 tile，各 64 key-tile）。`total_kv=32256` -> `510*128=65280 <= 65535`，该 case 在修复前后都是合法单/多 launch，时间基本不变（1727.1 -> 1728.9 ms）。 | C | `run.json#performance.cases[2]`（ds-v3-mixed `t_op_us`=1728907.1，`_bwd_main_kernel`=1722340.6）与 `cases[0]`（8x4k 490616.4）；manifest `tileops/manifest/attention.yaml#workloads` 的 q_lens/kv_lens | 同上 report 命令，对比 `ds-v3-mixed` 与 `ds-v3-8x4k` 的 `t_op_us`/`roofline_flops` | tilelang 0.1.15 / Ascend950PR_9579 / CANN 9.2.1 | bottleneck-patterns（varlen 负载均衡） |

### Transferable Lessons（可迁移教训）

- 「grid 触顶 / head-slab 静默」这类修复**不能靠既有 pytest 全绿验收**：本包的 12 个用例没有 H=128 的 8x4k 形状，修复前后都 12/12。重新集成时必须补一次「目标形状的真实 op 调用 + 逐 request/逐 head 非零」与 plan 行核对（`launches*max_grid <= 65535`、`blocks == useful`、`idle == 0`）。
- 判定多 kernel/多 launch op 的性能修复是否生效，只看 `t_op_us`（或 `msprof.t_op_breakdown` 之和）；`latency_us` 与 `result.tflops` 是「各 op 样本中位数」口径，会显示为单次 launch 的量级，不能用它判回退或达标。
- 编译期由运行期形状推导出的常量（如 head slab、tile 数）必须进入程序缓存键，并在 build 后用「重算 plan == 编译产物」断言兜底，否则跨形状复用会静默改变 launch 语义。
- 重新集成一个「已手工修好 wrapper」的算子，验收前提是脚本输出 `wrapper_rewritten: false`（改写会覆盖多 launch 逻辑）；随后直接读 wrapper 的 `_run` 区段确认 `dq_acc` 只清一次、`land` 在所有 slab 之后、`h_off` 为 int32 且按 launch 切片。

## Stage 5 (integrate) Retrospective — harness, re-run after Cube redesign, 3 functions — 2026-11-25

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | `integrate_kernel.py` 的冒烟只做 `import`，**不校验 wrapper 与产物之间的工厂签名/配置契约**。本次 `_bwd_kernel` 经 Cube 重设计后，`factory_config()` 的返回键集（新增 `block_m` / `head_slab`）与 `build_kernel(...)` 的形参（新增 `total_kv` / `head_slab`）都变了，脚本仍报 `smoke-ok` + `wrapper_rewritten: false`；wrapper 之所以恰好兼容（上一 session 已按 `factory_config()` 取值并调用 `build_kernel(..., total_kv)`）只能靠人工读代码确认。同一风险在第 1 章已提过（工厂层数），这里是它的**另一形态**：产物 API 漂移，而非层数不匹配。 | `mla_varlen_bwd_kernel/_bwd_kernel.py#factory_config`（返回 `block_n/block_m/num_stages/head_slab`）、`#build_kernel` 签名；`mla_varlen_bwd.py#_main_for`（L246-258 调用点）；本次 `integrate_kernel.py` 输出 `smoke-ok` / `wrapper_rewritten: false` | 在脚本里对 wrapper 实际调用的每一个产物符号做 `inspect.signature` 绑定检查（`factory_config()` 键覆盖、`build_kernel`/`plan_launch` 必填参数），绑定失败即 `[error]` | R |
| Integrate-flow | 集成脚本不做「集成包 vs 任务目录」的字节级比对；本次靠人工 `cmp` 6 个产物（含 `{func}_DESIGN.md`）确认一致。脚本已整文件覆盖，本可顺手输出 md5，减少一次人工核对。 | 本次手工 `cmp -s` 6/6 identical；`_bwd_kernel.py` md5 `4262fe4b72cbf7c4106dbc40c1e91ee3`（1943 行）；脚本输出仅 `[copy]` 行无 md5 | `integrate_kernel.py` 在 `[json]` 摘要里加 `md5`/`bytes` 字段（source 与 target 各一份） | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| Cube 重设计后的集成基线（msprof，op 墙钟 `t_op_us`）：ds-v3-8x4k bf16 203548.7 us / fp16 203564.0 us（70.46 TFLOP/s，MFU(cube,378) 18.64%，实测峰 19.02%）；ds-v3-mixed bf16 689090.0 us（55.51 TFLOP/s，14.68%）；kimi-k2-4x8k bf16 194260.4 us（73.83 TFLOP/s，19.53%）；breakdown(8x4k) `_bwd_main_kernel` 196908.5 / `_dq_land` 3280.1 / ZerosLike 1955.1 / `_delta` 1405.0；正确性 12/12，`invalid_*`=0，`status=passed` | D | `examples/TileOPs/reports/tileops/20261125_061941_018389_MLAVarlenBwdOp/run.json#performance.cases` 与 `#acceptance_summary`（MFU best 19.53 / worst 14.68，0 invalid） | `cd examples/TileOPs && TMPDIR=/workspace TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLAVarlenBwdOp --prof-mode msprof` | tilelang 0.1.15 / Ascend950PR_9579 (dav-3510) / CANN 9.2.1 / driver 25.7.rc1.10 | pattern-library（MLA bwd Cube 基线，取代第 2 章的 vector 基线） |
| **口径区分：msprof `aic_cube_ratio` ≠ harness MFU。** 同一 8x4k 测量同时读作 20.1%（msprof pipe 占用，artifact `PipeUtilization` 的 `aic_cube_ratio` 均值）与 18.64%（MFU = roofline FLOPs / 378 TFLOP/s cube 峰）。设计证据里的 20.8% 是前者，报告表里的 18.6% 是后者；两者一致，不是回退。混用会把「同一数字」误判成性能下降 2 个百分点。 | P | `.../20261125_061941_018389_MLAVarlenBwdOp/run.json#performance.cases[0].acceptance`（`value` 18.639, `peak_used.compute_tflops` 378）；`.../artifacts/msprof/*/*_bwd_main_kernel/*/PipeUtilization_*.csv`（`aic_cube_ratio` 均值：8x4k 0.2011、mixed 0.2059、kimi 0.2058；`aiv_vec_ratio` 0.3807/0.3772/0.3721） | 对 `run.json` 读 `acceptance.value`；对 `PipeUtilization_*.csv` 按 `aic_cube_ratio`/`aiv_vec_ratio` 求均值（逐核行，Cube 11168 行、Vector 22336 行） | tilelang 0.1.15 / Ascend950PR_9579 / CANN 9.2.1 | bottleneck-patterns（Cube/Vector 占用 vs MFU 口径） |
| 重集成验收配方（0 attempt 一次过）：①脚本 `[ok]` + `wrapper_rewritten: false`；②6 个产物 `cmp` 与任务目录全等；③读 `_run` 确认多 launch（`dq_acc` 清一次、`h_off` 切片、`land` 末尾）；④`pytest tests/ops/test_mla_varlen_bwd.py -q` 12/12；⑤8x4k 非静默（逐 request/逐 head `count_nonzero` + plan 行 `blocks == useful`、`idle == 0`）；⑥最后才跑 report，并以 `summary.invalid_*` 全 0 + `status` 判定 | P | `mla_varlen_bwd_kernel/integration_log.md#验证结果`（本次）；plan 行 `tiles=349 slab=32 launches=4 max_grid=11168 blocks=44672 idle=0`（`block_n=96` 下，`tiles*slab` 与旧 `block_n=64` 的 66560 已不可比） | `/workspace/venv-ascend950/bin/python /tmp/opencode/mla_s5_head128_check.py`（`TMPDIR=/workspace TILEOPS_TASK_DIR=.../examples/mla_varlen_bwd`） | tilelang 0.1.15 / Ascend950PR_9579 / CANN 9.2.1 | pattern-library（Stage 5 重集成清单） |
| tile 尺寸改变会**同时**改变 launch 拓扑：`block_n` 64→96 后 8x4k 的 `tiles` 520→349、`slab` 仍 32、`launches` 4、`max_grid` 16640→11168，`blocks == useful`（无 idle）。所以「重集成后 grid 数字变了」是预期，验收应比 `blocks == useful` 与 `launches*max_grid <= 65535`，而不是比旧绝对值。 | P | `_bwd_kernel.py#BLOCK_N`(96)、`#plan_launch`；`integration_log.md` 的 plan 表（8x4k/mixed/kimi/smoke 四行）；本次 plan 实测输出 | 同上 head128 脚本首行 plan 打印；或 `python -c "from ..._bwd_kernel import plan_launch, describe; print(describe(plan_launch(8,32768,128)))"` | tilelang 0.1.15 / Ascend950PR_9579 / CANN 9.2.1 | pattern-library（NPU 多 launch grid 验收） |

### Transferable Lessons（可迁移教训）

- 重跑集成时，「脚本 `smoke-ok` + `wrapper_rewritten: false`」不等于 wrapper 与产物契约一致：产物重设计后先读 `factory_config()` 的键集与 `build_kernel` 签名，再对照 wrapper 调用点；冒烟只验证 import。
- 设计文档/开发日志里的百分比要区分口径：msprof `aic_cube_ratio`（pipe 占用）与 harness `MFU`（roofline FLOPs / cube 峰）是同一测量的两种分母，把前者当后者会误判「重集成后性能掉了 2 个点」。
- 改了 tile 尺寸就要重算 launch 拓扑；验收看 `blocks == useful`、`idle == 0`、`launches * max_grid <= 65535` 三个不变量，不要与旧 `block_n` 下的 grid 绝对值比较。
- 多 launch op 的非静默检查是可复用的低成本门禁：`gen_inputs()` + 逐 request/逐 head `count_nonzero`，能在 1 分钟内否掉「grid 截断/head 丢失」这类 pytest 覆盖不到的静默错误。

## Stage 5 (integrate) Retrospective — re-integration after v5 / A5 multi-buffer epilogue — 2026-11-26

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | `integrate_kernel.py` 的 `[json]` 只报 `wrapper_rewritten: false` + `smoke-ok`，**不报「哪个 baseline/perf_opt import 块是生效的」**。本次 wrapper 确实未被改写，但其生效块仍是上一代 `perf_opt`（v4 Cube，`_STAGES=3`）；若照脚本输出直接跑 report，会测到**已被取代的 v4 产物**（168.5 / 563.7 ms），把 A5 的 −18% / −22% 记成 0 收益。脚本的幂等语义（"already integrated"）恰好掩盖了「产物已换代、选择块未换代」。 | 编辑前 `mla_varlen_bwd.py` 生效行 `from .mla_varlen_bwd_kernel.perf_opt._bwd_kernel import _bwd_kernel`（现备份 `history_version/mla_varlen_bwd_s5_preA5.py`）；`perf_opt/_bwd_kernel.py` md5 `6e2e693565b2…`、mtime 2026-11-25 08:21 < `_bwd_kernel/DESIGN.md` 2026-11-26 01:11；`.task_timeline.jsonl` 末行 `migration-func _bwd_kernel … DEV_LOOP done @ 2026-11-26T02:52:46Z` | `integrate_kernel.py` 解析 wrapper 的**非注释** import，打印生效源模块 + md5；当生效源不是本次集成的 baseline 时输出 `[warn] active-source=perf_opt (stale)` 并把它写进 `[json]` 摘要（新增字段 `active_source`） | R |
| logging | 上一轮 `integration_log.md` 明确写 "baseline active"，而代码实际是 `perf_opt` active —— 日志与代码漂移，后续阶段照日志判断会走错分支。 | `mla_varlen_bwd_kernel/history_version/integration_log_s5_prev3.md` L31-35（"baseline active"）vs `history_version/mla_varlen_bwd_s5_preA5.py` L124-126（perf_opt 生效） | integration_log 的「active source」一行改由脚本 `[json].active_source` 抄写、禁止手填；Stage 5 skill 增加「log 中每个断言必须有本次命令输出对应」一条 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| A5（v5 多缓冲 epilogue）集成基线（msprof，op 墙钟 `t_op_us`）：ds-v3-8x4k bf16 138,353.98 us（103.66 TFLOP/s，MFU(cube,378) 27.42%）/ fp16 138,298.76 us（27.43%）；ds-v3-mixed bf16 441,697.67 us（86.54 TFLOP/s，22.90%）；kimi-k2-4x8k bf16 140,302.38 us（102.20 TFLOP/s，27.04%）；breakdown(8x4k) `_bwd_main_kernel` 131,692.75 / `_dq_land` 3,280.24 / ZerosLike 1,972.64 / `_delta` 1,408.36；`unit=cube`、`invalid_*=0`、`status=passed`、正确性 12/12；相对上一份集成报告（v4 baseline 203.55/689.09/194.26）为 −32.0% / −35.9% / −27.8%，相对 v4 生产采纳版（perf_opt `_STAGES=3` 168.5/563.7/158.3）为 −17.9% / −21.6% / −11.4% | D | `examples/TileOPs/reports/tileops/20261126_025737_402618_MLAVarlenBwdOp/run.json#performance.cases`（4 例 `msprof.t_op_us` / `acceptance.value`）与 `#acceptance_summary`（best 27.433 / worst 22.895，0 invalid） | `cd examples/TileOPs && TMPDIR=/workspace TILEOPS_TASK_DIR=.../examples/mla_varlen_bwd /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLAVarlenBwdOp --prof-mode msprof` | tilelang 0.1.15 / Ascend950PR_9579 (dav-3510) / CANN 9.2.1 | pattern-library（MLA bwd A5 基线，取代 Cube 基线 203.5/689.1/194.3） |
| **「重新集成一个换代产物」的生效源判定三件套**（不改代码即可判，1 分钟内）：①`.task_timeline.jsonl` 末尾该 func 的事件是 `DEV_LOOP`（= Stage 3 换代）还是无新事件（= 仅 perf_opt 换代）；②比对 `perf_opt/{func}.py` 的 mtime 与 `{func}/DESIGN.md`（或 kernel mtime）——perf_opt 早于设计重写即为上一代；③读 wrapper 的非注释 import 行确认 active 源。三者一致才跑 report，否则先切选择块。本次 ①②③ 都指向「perf_opt 已过期」，切换后 report 一次过。 | P | `mla_varlen_bwd.py`（本 session 编辑后 baseline 生效）；`perf_opt/__init__.py` 自述 "Stage 4 winner: `_STAGES = 2 -> 3`"（v4 generation）；`mla_varlen_bwd_kernel/_bwd_kernel.py` 的 v5 guard `cfg["num_stages"] != 2 -> ValueError` 证明 v5 的 `num_stages` 已是**契约**而非调度提示，v4 drop-in 不再是 drop-in | `grep -n '^from .mla_varlen_bwd_kernel' examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd.py`；`tail -1 examples/mla_varlen_bwd/.task_timeline.jsonl` | tilelang 0.1.15 / Ascend950PR_9579 / CANN 9.2.1 | pattern-library（Stage 5 重新集成前置判定） |
| 换代后 `num_stages` 语义升级会使旧 drop-in 目录成为**危险残留**：本包 `perf_opt/_bwd_kernel.py` 仍可正常构建（自带 `_STAGES=3` 自洽），不会报错，只会静默慢 18–22%；`perf_opt/__init__.py` 却仍自称「Stage 4 winner」。集成期应在 log 里写明「perf_opt 内容保留但已 superseded」，并在 wrapper 注释里绑定 supersede 条件（等 v5 的 Stage 4 winner），而不是删除目录（删除会丢失 A/B 基线）。 | P | 本 session 编辑的 `mla_varlen_bwd.py` 选择块注释；`perf_opt/__init__.py` docstring；`history_version/_bwd_kernel_s5_preA5.py` | 切回 `perf_opt` 跑一次 report 即复现 168.5 ms（v4）——本次未跑，结论来自 dev/round-2 记录 `examples/mla_varlen_bwd_perf2/perf_opt/perf_log` 的 168,539.3 | tilelang 0.1.15 / Ascend950PR_9579 / CANN 9.2.1 | pattern-library（baseline/perf_opt 生命周期） |

### Transferable Lessons（可迁移教训）

- **「wrapper 未被覆盖」≠「wrapper 指对产物」**：`wrapper_rewritten: false` 只说明脚本没动它，不说明它指向本次集成的 kernel。Stage 3 换代后必须先读 wrapper 的**非注释** import 行；本次若漏掉这一步，A5 的 −32% 会被报成 0，且所有验收项（12/12、invalid=0、MFU 数字"合理"）都仍然会通过——这是**无声**的测量错误，比编译失败危险。
- **判「该激活哪个源」看时间线，不看名字**：`.task_timeline.jsonl` 里该 func 最后事件是 `DEV_LOOP done` ⇒ 新产物是 Stage 3 baseline；`perf_opt/{func}.py` 的 mtime 早于 `DESIGN.md` 重写 ⇒ 它是上一代。两个信号 + wrapper 生效行三者一致再跑 report。
- **设计换代会让旧 Stage 4 drop-in 语义失效，且失效是静默的**：v4 的 `_STAGES=3` 是调度提示，v5 的 `num_stages==2` 是「两个静态半体」的契约（`build_kernel` 里显式 `ValueError` 兜底）。旧 drop-in 仍能构建、仍能跑、只是慢 —— 所以「能跑」不能当作「可采纳」。
- **换代集成的一次过序列**（本次 0 attempt，全程约 55 min，其中 report 约 45 min）：`integrate_kernel.py` → 6 产物 `cmp` → 读 active 源（必要时切块）→ `inspect.signature` 绑定 + `factory_config()` 断言（`num_stages==2`）→ `plan_launch` 三不变量（`blocks==useful`、`idle==0`、`launches*max_grid<=65535`）→ `pytest`（2.3 min，最便宜的端到端门禁）→ 8x4k 非静默 → report。把 report 放最后，可避免用 45 min 的算力去发现一个 2 min 就能暴露的问题。
- **集成复测与 dev 实测的偏差判据**：本次 8x4k 138.35 vs 139.5（−0.8%）、mixed 441.70 vs 440.2（+0.3%）、kimi 140.30 vs 140.4（−0.1%），均在 ±1% 内 ⇒ 集成本身无额外开销；超过 1% 才值得怀疑 wrapper 走了别的源或 slab 变了。
- 报告表 `Latency` 列对多 launch op 仍是单次样本口径（本次 8x4k 32.9 ms / mixed 108.6 ms，而 `t_op_us` 是 138.4 / 441.7 ms），继续只认 `t_op_us` / `msprof.t_op_breakdown` 之和。

## Stage 5 (integrate) Retrospective — `dk` NaN 修复后的验收（varlen）— 2026-12-01

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | 生产报告在 `msopprof` 侧失败会同时产生两种结果：`ds-v3-mixed` 的 `subprocess.TimeoutExpired`（600 s 硬编码）**不被** `_bench_with_mode` 的 `except (TypeError, RuntimeError, FileNotFoundError)` 捕获 → 整个 case FAILED；`kimi` 的 msprof 无样本 → events 回退仍算「有效」。同一采集问题两种命运，报告读者容易把前者当 kernel 失败 | `reports/tileops/20261201_041026_200296_MLAVarlenBwdOp/pytest/benchmark.log`（TimeoutExpired 栈）；`tileops/benchmark/msprof.py:569`；`tileops/benchmark/benchmark_base.py:236-242`；`run.json#warnings` | reporting skill 说明：`TimeoutExpired` 应视为「采集无效」而非 case 失败（或与 events 回退同口径标注），并在 report 里把 `events` 回退的数值标为不可与 msprof 基线比较 | R |
| Info-source | `examples/batch2/verify_edges/sweep.py --op mla_varlen --fast` 的 H128 几何参数构造错误（`[97]` 应为 `[[97]]`），fast 路径直接 `TypeError`；该文件未被 git 跟踪，无法靠 diff 发现回归 | `examples/batch2/verify_edges/sweep.py:511`（`for ql in ([97] if fast else [[97], …])`）；`/tmp/opencode/s5_dkfix/sweep_varlen_fast.json` 第 4 条 `status=error` | 修 `sweep.py` 的 fast 分支为 `[[97]]`，并把 `--fast` 纳入一次自检 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 385 ms 级 varlen 反向 case 的 `msopprof --aic-metrics=Roofline` 采集数据量可达 **6.8 GB / 600 s 超时**；`ds-v3-mixed` 与 `kimi-k2-4x8k` 在本机首次出现「采不到」 | D | `integration_log.md`#§4；`/workspace/tileops_msprof_m5tsg1xe` 6.8 GB、`/workspace/tileops_msprof_sqr4tvqk` 3.6 GB | `TILEOPS_TASK_DIR=…/mla_varlen_bwd TMPDIR=/workspace python -m tileops.reporting.cli run --op MLAVarlenBwdOp --prof-mode msprof` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | bottleneck-patterns |
| NaN 修复在 varlen 侧的原失败几何双双清零：`[1]`(192 格) / `[96,97]`(18624 格) → 非有限 0 且 `dq/dk/dv` 逐位一致 | D | `reports/tileops/20261201_041026_200296_MLAVarlenBwdOp/run.json`（correctness 12/12）；`integration_log.md`#§3 | `sweep.py --op mla_varlen --case "H128 q_lens=[1]"`、`--case "H128 q_lens=[96, 97]"` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library |
| `partial` 判定口径：当 `correctness_passed=true` 且 `invalid_*=0`、只有 benchmark 采集失败时，结论应写成「性能无效/不可比」而不是「集成失败」 | P | `run.json#summary`（`benchmark_passed=false`, `invalid_profile_count=0`）；`integration_log.md`#§4 | 读 `run.json#summary` 而非 CLI 退出码 | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | 待定 |

### Transferable Lessons（可迁移教训）

- `--fast` 的边界扫描对 varlen 目前只覆盖 3/4 几何（H128 那条被 `sweep.py` 自身 `TypeError` 打断），复核 H128 路径必须用 `--case "H128 q_lens=[1]"` / `--case "H128 q_lens=[96, 97]"`；不要把「`--fast` 全绿」当成 H128 覆盖。
- `msprof` 采集失败有两种表现：`TimeoutExpired`（→ case FAILED）和「无样本」（→ events 回退，仍标记 valid）。两者都不是 kernel 失败；报告里必须写清口径，`events` 的 `latency_us` 不能与 `msprof` 的 `t_op_us` 直接比。
- `partial` 不等于集成失败：判据是 `summary.correctness_passed` 与 `invalid_*`；性能数字缺失时如实写「未测到」，不要用 events 数值冒充 msprof。

## Stage 5 (integrate) Retrospective — round 2：报告复测 / baseline 同步 / sweep 修复 — 2026-12-01

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | `msopprof` 的两种失败在框架里命运不同：`TimeoutExpired` 直接让 case FAILED，而「无样本」只回退 events 且仍记 valid；且 600 s 是硬编码，运维上无旋钮。验收流程需要把「profiler 崩溃」与「kernel 慢」明确分开 | `reports/tileops/20261201_043044_720420_MLAVarlenBwdOp/pytest/benchmark.log`；`tileops/benchmark/msprof.py:569`；`benchmark_base.py:236-242` | reporting skill 增加「profiler 失败形态」对照表（exit -11 / 无样本 / 超时）与各自的判定与上报方式 | R |
| Info-source | `sweep.py --fast` 的 varlen H128 几何参数构造错误，导致「--fast 全绿」实际上只覆盖 3/4；这类验证工具的覆盖率缺口目前无人校验 | `examples/batch2/verify_edges/sweep.py:511`（`[97]` 应为 `[[97]]`），修后 `e727db10…`，`--fast` 4/4 | 让 sweep 在 `--fast` 下断言「每个算子跑到的几何数 == 生成器声明的数量」 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 大 packed 反向 case 上 `msopprof` 会在写完 ~6.7 GB 后**卡死**（>580 s），或 DBI 插桩阶段 **exit -11**；同机 dense 与小 varlen case 正常 | D | `integration_log.md`#Stage 5 round 2 §1；`/workspace/tileops_msprof_*` dump 尺寸；probe 日志 `probe_8x4k_r{1,2,3}.log` | `pytest benchmarks/ops/bench_mla_varlen_bwd.py -k 8x4k-bfloat16 -m "not smoke" -s --log-cli-level=WARNING`（3/3 exit -11）；`-m smoke` 成功作对照 | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | bottleneck-patterns |
| 判定「profiler 坏了」要带两个对照：同机**别的算子**（dense kimi）成功 + **同算子小规模**（smoke）成功 | P | `integration_log.md`#Stage 5 round 2 §1 根因定位 3 | 同上两条命令 | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library |

### Transferable Lessons（可迁移教训）

- `msopprof` 失败有三种形态，先看退出码再下结论：`exit -11` = 工具自身 SIGSEGV（DBI 插桩），无样本 = 回退 events，`TimeoutExpired` = 600 s 硬上限；三者都不是 kernel 慢，报告里必须写清口径。
- 下「profiler 挂了」的结论前，跑一个同机其它算子的 msprof 用例和一个本算子的小规模用例作对照，否则分不清是工具、算子还是几何的问题。
- 验证工具的覆盖率要用「生成器声明数 vs 实跑数」对账：`--fast` 少跑一条几何不会报错，只会让结论虚高。

## Stage 5 (integrate) Retrospective — round 3：msprof 恢复尝试的判别结论 — 2026-12-01

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | 「性能验收」没有定义 profiler 不可用时的官方替代口径（本案只能自拟：msprof 有效的子集 + events 全量 + 顺序对照噪声界）。建议在 reporting skill 里固化三件套：①判别实验（修复前后是否同样失败）②可比子集的声明 ③events/msprof 口径不可比的书面说明 | `integration_log.md`#Stage 5 round 3 §0/§6/§7 | reporting skill 增加「profiler 不可用时的验收口径」小节 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| `msopprof` 的 `--launch-count` 是**全局 launch 计数**：降到 2 时只采到 `ZerosLike`/`_delta` 两个 kernel，`t_op_us` 从 ~132 000 掉到 3 365 µs（看起来"成功"实为残采）；降到 4（正好一整次调用）就重新 `exit -11` | D | `integration_log.md`#Stage 5 round 3 §1-4a/4b；`probe_lc2_full.log` `captured=2 ... t_op_us=3365.13`；`probe_lc4.log` `exit -11` | `TILEOPS_MSPROF_LAUNCH_COUNT=2 TILEOPS_MSPROF_WARM_UP=1 python /tmp/opencode/s5_dkfix/discriminate_msprof.py post`（对照 4/5） | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | bottleneck-patterns |
| events 口径做 pre/post A/B 必须做顺序对照：一阶顺序给 +1.0…+3.0%，反序同一 case 给 −0.58%，同内核两次差 1.1% ⇒ 该口径分辨率约 ±1–1.5%，判不了 sub-1% 的改动 | D | `integration_log.md`#Stage 5 round 3 §6；`events_ab.log` / `events_ab_rev.py` 输出 | `python /tmp/opencode/s5_dkfix/events_ab.py` 与 `events_ab_rev.py` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library |

### Transferable Lessons（可迁移教训）

- 修复后性能采集变坏时，**先做判别实验**：把修复前文件在内存里换回去跑同一条采集命令；两版都失败 ⇒ 与修复无关，不要浪费时间来回滚内核。
- profiler 的 `--launch-count` 类参数往往是「全局 launch 数」而不是「每 kernel 次数」：调小它能"跑通"，但可能只采到调用序列的前几个 kernel，看 `captured_op_names`/`t_op_us` 量级才能判断是否残采。
- 低精度性能口径（events）判改动要 ≥2 次且正反序各一次，否则 ±1% 的噪声会被误读成回退/收益。
