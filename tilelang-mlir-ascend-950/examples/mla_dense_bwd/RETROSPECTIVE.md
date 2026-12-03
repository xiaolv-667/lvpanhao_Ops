# RETROSPECTIVE -- mla_dense_bwd (migration-harness)

## Stage 5 (integrate) Retrospective — harness / attempt 1 — 2026-11-23

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | `integrate_kernel.py::rewrite_wrapper_import` 只替换 `from .{extracted_module} import ...` 这一行，不清理 scaffold 在 import 前写的 “Part A: the GPU TileLang kernel factories …” 注释块，也不处理模块 docstring 里 “Pre-Stage-3 note: the imported factories are still the GPU (CUDA target) implementations … Running forward before that rewrite fails”。集成后 wrapper 顶部的两处文字与新切换块、与真实 import 目标自相矛盾，后续 Stage 4/6 读 wrapper 会被误导。 | `examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd.py#45-70`（原文见 `history_version/mla_dense_bwd_s5_attempt0.py`）；integrate_kernel.py 本次输出 `[wrapper] ... rewritten`，`[warn]` 无任何提示 | 让 `rewrite_wrapper_import` 在替换 import 时一并定位 scaffold 的 “Part A / Pre-Stage-3 note” 段落，标记为「已集成」或删除；至少在 `[warn]` 中提示残留注释需人工清理 | R |
| Integrate-flow | 已知修复目录（agent 内嵌表）缺一条高频项：「Kernel expected N inputs, but M are provided」= wrapper 仍按 GPU 二级 tiling 调用（`self.kernel(block_n, block_m, num_stages)`），而 Stage 3 冻结工厂已返回编译好的程序。该症状首次 report 即出现，8/10 用例同一条报错，但从报错文本无法直接看出是 wrapper 而非 kernel。 | `reports/tileops/20261123_113734_679663_MLADenseBwdOp/report.md#Failed Cases`；修复见 `mla_dense_bwd_kernel/integration_log.md#调试历史 attempt 1` | 在 integrator agent 的「已知修复目录」增加一行：`Kernel expected N inputs, but M are provided` → 检查 wrapper `_compile` 是否多套了一层 config 调用 / `default_config` 是否残留 GPU tiling 键 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 迁移 op 的 wrapper 必须按“集成后工厂返回形态”校准调用层级：Stage 3 冻结工厂返回 `tilelang.compile(...)` 编译好的程序（`_bwd_kernel` 11 输入、`_delta_kernel` `out_idx=[2]`、`_dq_land_kernel` `out_idx=[1]`），GPU wrapper 的 `self.kernel(block_n, block_m, num_stages)` 二级调用会把 3 个 int 当输入实参，报 `Kernel expected 11 inputs, but 3 are provided`；修法是 `default_config={}` + `_compile` 直接返回 `self.kernel` | P | `mla_dense_bwd_kernel/integration_log.md#调试历史 attempt 1`；`history_version/mla_dense_bwd_s5_attempt1.py` vs `mla_dense_bwd.py#_compile` | `pytest tests/ops/test_mla_dense_bwd.py -k smoke-bwd-bf16`（修前 8/10 fail，修后 10/10 pass） | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579 | pattern-library（migration-integration） |
| 多 launch（一次调用启动 3 个 kernel）算子的 TileOPs msprof 采集失效模式：`msprof op --kernel-name` 无法用单一名字过滤整个调用，未声明 `msprof_kernel_name` 时 capture 含 5 个 op（`Range_*`、`ZerosLike_*`、`_bwd_main_kernel`、`_delta_main_kernel`、`_dq_land_main_kernel`），报告把 `Range_` 的 208 us 记成算子延迟（真实 `events` 口径 ds-v3-b2-8k 为 455066 us），并标 `invalid tileops profile: unfiltered capture contains 5 distinct ops` | D | `examples/TileOPs/reports/tileops/20261123_114002_550215_MLADenseBwdOp/run.json#performance.cases[0..1]` 与 `#warnings` | `cd examples/TileOPs && TILEOPS_TASK_DIR=<task_dir> python -m tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof`（5 case 中 2 条 msprof 无效、3 条回落 events） | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579, msprof 25.7.rc1.10 | pattern-library / bottleneck-patterns |
| 反例（C）：把 benchmark 的 “partial + CLI 非零退出码” 当集成失败会误判——本次 `status=partial` 纯由 profiling 口径造成（correctness 10/10、benchmark pytest 5/5 passed、0 failed），必须读 `run.json` 的 `summary.correctness_passed` 与 `invalid_profile_count` 区分 | C | `reports/tileops/20261123_114002_550215_MLADenseBwdOp/run.json#summary`（`correctness_passed=true`、`benchmark_passed=false`、`invalid_profile_count=2`） | 同上 report 命令，看 CLI `status=partial` 与 run.json summary 的对比 | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579 | 待定（integrator agent 判定规则已含此条，可提升为案例索引） |

### Transferable Lessons（可迁移教训）

- 迁移算子的 wrapper 里，凡是 GPU 侧存在 `self.kernel(block_n, block_m, num_stages)` 这类“二级 tiling 调用”的，集成后必须核对 Stage 3 工厂是否已把 tiling 冻结进 `tilelang.compile(...)`；残留二级调用会把 int 当 tensor 实参，报 `Kernel expected N inputs, but M are provided`，且 `default_config` 的 GPU tiling 键应清空。
- 三段式（delta → main → land）这一类多 launch 算子的 msprof 采集天然无效：要么按每个 `*_main_kernel` 分别采集后求和，要么在 kernel 侧合并；不要相信 report 里 msprof 行的延迟数字，先看 `run.json` 的 `profiler_valid`。
- 集成脚本改写 wrapper import 后，scaffold 留下的“仍是 GPU 实现 / forward 尚不可用”等历史注释会与新状态冲突，集成时顺手清理（只改注释，不动行为），否则后续 Stage 会误判当前实现状态。

## Stage 5 (integrate) Retrospective — harness / Cube 化重设计后的重新集成 — 2026-11-25

重组上下文：`_bwd_kernel` 已按 Cube 化重设计（5 个 GEMM 全显式 L0、`trans_A` 复用 `dsT`、`Nk=96`、
2-tile 合并写、`num_stages=2`、4-D batch 视图 per-request 写回），本轮只做重新集成 + 验证。
集成脚本幂等（`wrapper_rewritten=false`），首次 report 即 correctness 10/10 且全部 msprof 有效，
未消耗任何调试 attempt。

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | 算子的计算单元从 Vector 改到 Cube 后，`tileops/reporting/compute_units.json` 仍是重设计前的实测证据（`MLADenseBwdOp: unit=vector, aic_cube_ratio 8.3%/aiv_vec_ratio 73.5%`），导致 MFU 被除以 Vector 峰值 47 TFLOPS：93.0 TFLOP/s → 197.8%，触发 `physically-impossible: achieved compute exceeds the peak` 熔断，`invalid_acceptance_count=5`、`benchmark_passed=false`、report `status=partial`。该文件又被 `tests/test_reporting_acceptance.py::test_compute_unit_map_covers_every_migrated_operator` 钉死为 `"vector"`，Stage 5 的写权限（kernel + wrapper）无法同时修 map 与测试期望，因此 Cube 化算子在本 harness 下永远拿不到 `status=passed`。 | `reports/tileops/20261125_043620_849427_MLADenseBwdOp/run.json#summary`（`invalid_profile_count=0` 但 `invalid_acceptance_count=5`）与 `#warnings`；`tileops/reporting/compute_units.json#MLADenseBwdOp`；`tests/test_reporting_acceptance.py:67-80`；本轮 capture `artifacts/msprof/.../ArithmeticUtilization_*.csv`（`aic_cube_ratio 0.2553`、`aiv_vec_ratio 0.4426`） | 两条路：(a) 落地 `compute_units.json` 注释里已承诺的「Per-case msprof metadata overrides this map when present」——由 msprof 采集的 `aic_cube_ratio`/`aiv_vec_ratio` 推出 per-case `compute_unit`（`tileops/benchmark/msprof.py` 写入 metadata，`tileops/reporting/analyzer.py::_analyze_performance` 透传到 `case["compute_unit"]`），map 只作缺省；(b) 若维持静态 map，则把 «算子计算单元变更» 纳入 Stage 5 允许修改清单（map + 钉死测试同步改），并在 integrator agent 的「输出格式要求」里补一行 `acceptance_unit_updated` | R |
| Integrate-flow | integrator agent 的输入契约写下「确认提取/同步后的 `_mla_dense_bwd_kernels.py` 与任务目录 `_bwd_kernel.py` 一致」，但 `integrate_kernel.py` 从不重写该 GPU 抽取文件（它只 copy `{func}.py` 到 `{op_slug}_kernel/` 并生成聚合 `__init__.py`），wrapper 在 Round 1 后也已改为从 `.{op_slug}_kernel` 导入，因此该文件只是迁移记录、本就应当停留在 GPU 版本。按字面执行会误判「集成不一致」。 | `.agents/skills/add-npu-op/scripts/integrate_kernel.py:405-470`（无 extracted 文件写入）；`grep -rn _mla_dense_bwd_kernels`（仅 wrapper 注释与 `history_version/` 旧备份命中）；`mla_dense_bwd_kernel/integration_log.md#一致性核对` | 把该条改为「核对 `{op_slug}_kernel/{func}.py` 与 `examples/{op_slug}/{func}/{func}.py` 一致（md5）+ wrapper import 指向 `.{op_slug}_kernel`」，并注明 `{op_slug}_kernels.py` 是迁移记录、不参与一致性判定 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 多 launch 算子改用 `t_op_us`（一次调用所有 kernel 求和）后，msprof 采集从「无效」转为「有效」：`MLADenseBwdOp` 5 个 case 的 `invalid_profile_count` 由 2 → 0、`profiler_fallback_count` 由 3 → 0；`ds-v3-b2-8k` `T_op = 154251.2 us`（`_bwd_main_kernel` 150938.5 + `_delta_main_kernel` 715.9 + `_dq_land_main_kernel` 1639.0 = 153293.4，框架 helper `ZerosLike` 953.7 + `Range` 4.0），达 93.0 TFLOP/s；重设计前同口径 455066.6 us → **2.95x**（dev 自测 150.7 ms/3.02x 复现）；其余 workload 同比例：`kimi-k2-8k` 113774.4→38420.6（2.96x）、`ds-v2-lite-3k` 16621.7→6294.2（2.64x） | D | `reports/tileops/20261125_043620_849427_MLADenseBwdOp/{run.json,benchmark.json}`（`msprof.t_op_breakdown`）；旧值 `reports/tileops/20261123_114002_550215_MLADenseBwdOp/run.json` | `cd examples/TileOPs && TILEOPS_TASK_DIR=<task_dir> TMPDIR=/workspace python -m tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof` | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579, msprof 25.7.rc1.10 | pattern-library / bottleneck-patterns（多 launch 采集口径） |
| 生产 shape 的 per-request 写回窗口要**从集成后的 op 路径**验证（op → wrapper → kernel），不是从 kernel 直接 launch 验证：复用开发阶段 `--level big` 的 chunked float32 前向（`_stats_npu` 同型循环，额外返回 `o`，因为 op 侧 `delta = rowsum(o*do)` 自行重算）+ `golden_head` 切片 fp64 参考，在 B=2/S=8192/H=128 上检查两路 request 的 dq/dk/dv 非零、request 1 的 key 0..63 全被填充（`dk` zeros 0/1572864、`dv` 0/1048576），并按 `(request, head)` 4 个切片比对 ~16.8M 元素 0 超差，最差 gap dq 4.9e-3 / dk 1.0e-2 / dv 1.8e-2；op 级实测 154.07 ms 与 msprof 154.25 ms 吻合 | P | `examples/mla_dense_bwd/_bwd_kernel/evidence/s5/{check_b2s8k_op.py,check_b2s8k_op.log}`；`mla_dense_bwd_kernel/integration_log.md#B=2 / S=8192 / H=128 non-silent check` | `/workspace/venv-ascend950/bin/python examples/mla_dense_bwd/_bwd_kernel/evidence/s5/check_b2s8k_op.py --heads 0,127 --reps 2` | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579 | pattern-library（migration-integration 验证手法） |
| 带有「前向统计量入参」（`lse`/`delta`）的 kernel，若探针直接拿「重算统计量」的 fp64 golden 比对，会把前向统计精度混进 kernel 误差：同一份输出 vs 重算 `lse` 的 golden 有 dq 5 / dk 17 / dv 9（共 16.8M）元素超 dev 底线（atol 5e-3），改为固定 kernel 实际消费的 `lse`/`delta` 再算参考后三者全部归 0。重设计前的 `run_big` 是靠「用 fp64 统计量覆盖 `lse`/`delta`」规避同一问题 | P | `check_b2s8k_op.py::golden_head_given_stats` + `check_b2s8k_op.log`（两行 `elements over ...` 对比） | 同上探针命令；`grep "elements over" evidence/s5/check_b2s8k_op.log` | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579 | pattern-library（精度诊断判据） |
| 反例（C）：`invalid_*` 里的 `invalid_profile` 与 `invalid_acceptance` 语义完全不同——Cube 化重设计后 `invalid_profile_count=0`（采集有效）却被 `invalid_acceptance_count=5`（算力超过记录峰值）判 `partial`。看到 "exceeds the physical peak" 先去读当次 capture 的 `aic_cube_ratio`/`aiv_vec_ratio`（本轮 25.5% / 44.3%，且 `aic_cube_fp_ratio == aic_cube_ratio`、int 0），确认是计算单元记录过期，而不是 grid 截断或 kernel 回归；不要因此改 kernel | C | `run.json#summary`、`#warnings`；`artifacts/msprof/.../_bwd_main_kernel/0/ArithmeticUtilization_*.csv` | 同上 report 命令后 `grep -i "exceed the physical peak" run.json` 与读取 capture CSV | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579 | 待定（建议并入 Migrate-flow 的 report 判定规则） |

### Transferable Lessons（可迁移教训）

- 多 launch 算子一律引用 `t_op_us`（一次调用所有 kernel 求和），不要引用 report 的 `latency_us`：后者是「过滤后单个 op」的中位数，本任务里它落在框架 helper `Range_*` 上（206-954 us），与 154 ms 的真实算子时间差 2-3 个数量级。
- 看到 acceptance `invalid` + "exceeds the physical peak" 而刚做过「Vector → Cube」重设计时，先读当次 msprof capture 的 `aic_cube_ratio`/`aiv_vec_ratio`：`tileops/reporting/compute_units.json` 的计算单元是**遗留实测值**（且被 `tests/test_reporting_acceptance.py` 钉死），这是报告元数据过期，不是 kernel 回归，也不是 grid 截断；Stage 5 无权同时改 map 与测试期望，应作为 R 提案交 conductor。
- 验证「per-request 写回窗口」（4-D batch 视图、避免 request b 的尾块覆盖 request b+1 的首行）必须在**集成后的 op 路径**上做：直接 launch kernel 会绕开 wrapper 的 `reshape(B, S, H, D)`；判据是 request 1 的 key 0..63 全非零 + 按 `(request, head)` 切片比对，而不是全局 max diff。
- kernel 若把前向统计量（`lse`/`delta`）当入参，精度探针要比对两次：一次用「重算统计量」的 golden（混合了统计精度），一次固定 kernel 实际消费的统计量（隔离 kernel 误差）；只有后者能判定 kernel 是否有问题。
- 集成包里的 `_mla_dense_bwd_kernels.py` 是 GPU 抽取记录，`integrate_kernel.py` 不会更新它、运行期也没有任何模块 import 它；一致性核对只针对 `{op_slug}_kernel/{func}.py` 与任务目录产物。

## Stage 5 (integrate) Retrospective — harness / A5 多缓冲轮换后的重新集成 — 2026-11-26

重组上下文：`_bwd_kernel` 已按 A5/v4 轮换重写（`GB(k-1)` 滞后、`T.serial` 两份静态半体、
`q/qT/do/doT/lse/delta/pT/dsT` 各持 `*_s0`/`*_s1` 两个静态版本、drain 按 `n_it` 奇偶、
`clear_accum=(kq-1==loop_st)`、`dq` 写 `(kq-1)*64`，`T.Pipelined`/`_STAGES` 删除）。本轮只做重新集成
+ 验证：集成脚本幂等（`wrapper_rewritten=false`、wrapper md5 前后一致），首次 report 即
correctness 10/10、5/5 msprof capture 有效、`invalid_*` 全 0，未消耗任何调试 attempt。

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | `integrate_kernel.py` 的 import smoke 只 `import_module` 聚合包并检查名字可调用，**不调用工厂**，也不比对「wrapper 的调用签名」与「集成后工厂参数表」；本轮 v4 删掉 `T.Pipelined`/`_STAGES` 并把工厂尾参改为 `n_versions=2`，兼容性全靠人工用 `ast` 读参数表确认（前 9 个位置参数与源顺序一致才安全）。若某轮出现「参数位移」（如把 `n_versions` 插在中段），smoke 仍会 pass，错误要到 pytest 才暴露，被误计入 Stage 5 调试 attempt。 | `examples/TileOPs/.agents/skills/add-npu-op/scripts/integrate_kernel.py#smoke_test`（仅 import 与 `hasattr`）；本轮核对记录 `mla_dense_bwd_kernel/integration_log.md#一致性核对`；工厂参数表 `_bwd_kernel.py:299-302` | 在 smoke 阶段加一条「wrapper 调用点 vs 工厂签名」的静态比对：对 `_run`/`_compile` 里每个 `func(...)` 取位置/关键字实参个数与前缀名，与 `inspect.signature(集成后工厂)` 的必填前缀匹配，不匹配即 `[error]`（比 import 强一个量级，成本仍是一次导入） | R |
| Integrate-flow | integrator agent 输出契约要求「record `{func}_DESIGN.md`」，但 `integrate_kernel.py` 每轮整文件覆盖它；当 DESIGN.md 在 Stage 3/4 被改写（本轮 v4 重写 242KB→新版本）后，**集成包内的 `*_DESIGN.md` 与报告/日志里引用的行号会一起漂移**，复盘与 evolver 用行号溯源时会指错。 | `mla_dense_bwd_kernel/_bwd_kernel_DESIGN.md` 本轮被覆盖（v4）；`integration_log.md#一致性核对` 只记 md5 不记版本号 | 集成日志侧记录「DESIGN.md md5 + 对应的 Stage 3 版本标记（如 DESIGN.md 6.3 B / 13.3 章节号）」而不是行号；规范文件里把「行号溯源」改为「章节号 + md5 溯源」 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| A5 轮换（`GB(k-1)` 滞后 + `T.serial` 双静态半体）在集成路径上完整复现收益：`ds-v3-b2-8k` `T_op` 由 154419.2 → **99091.7 us**（`_bwd_main_kernel` 95762.4 + `_delta_main_kernel` 715.4 + `_dq_land_main_kernel` 1640.5 = 98118.3，另 `ZerosLike` 968.9 + `Range` 4.4），cube 39.1%、MFU 38.3%、144.7 TFLOP/s，**-35.8%**；同口径 `kimi-k2-8k` 38421.1 → 24860.5（-35.3%，MFU 38.1%）、`ds-v3-4k` bf16 20571.7 → 13613.7（-33.8%，MFU 34.8%）、`ds-v2-lite-3k` 6296.7 → 3747.2（-40.5%，MFU 35.6%）；5/5 capture 有效、`invalid_profile_count=0`、`invalid_acceptance_count=0`、report `status=passed` | D | `examples/TileOPs/reports/tileops/20261126_040450_369928_MLADenseBwdOp/{run.json,benchmark.json}`（`performance.cases[*].msprof.t_op_breakdown` / `t_op_us`）；对照 `reports/tileops/20261125_044632_077346_MLADenseBwdOp/run.json`；`mla_dense_bwd_kernel/integration_log.md#验证结果（A5/v4，最终）` | `cd examples/TileOPs && TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd TMPDIR=/workspace /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof` | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579, msprof 25.7.rc1.10 | pattern-library / bottleneck-patterns（A5 轮换收益，含 per-workload 绝对数） |
| 工厂签名演化时先做「参数表前缀比对」再决定要不要动 wrapper：v4 把 `_bwd_kernel(...)` 尾参从 `num_stages` 改成 `n_versions=2`、删除 `T.Pipelined`/`_STAGES`，但前 9 个位置参数仍是源算子顺序（`batch, heads, dim_qk, dim_v, dense_seqlen_q, dense_seqlen_kv, is_causal, scale, dtype`），且 wrapper 的 `default_config={}` 从不传尾参，因此 `_run`/`_compile` 完全无需适配（wrapper md5 `367eeb05...` 前后不变）。判据用 `ast` 取 `FunctionDef.args` 与 wrapper 调用点的实参个数/名前缀，而不是试跑撞报错 | P | `mla_dense_bwd_kernel/_bwd_kernel.py:299-302`（参数表）、`mla_dense_bwd_kernel/mla_dense_bwd.py#_compile`（`_bwd_kernel(...)` 9 实参）、`mla_dense_bwd_kernel/integration_log.md#一致性核对`（md5 前后一致） | `python -c "import ast;t=ast.parse(open('mla_dense_bwd_kernel/_bwd_kernel.py').read());print([a.arg for n in ast.walk(t) if isinstance(n,ast.FunctionDef) and n.name=='_bwd_kernel' for a in n.args.args])"` | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579 | pattern-library（migration-integration：工厂演化时的 wrapper 核对法） |
| 旋转调度（`T.serial` + 静态双版本 + 滞后消费）会让 Z3 调度器报 `solver returned unsat, falling back to topological sort`，这是**设计预期**而非缺陷：本轮 `benchmark.log` 中该警告与 5/5 有效 msprof capture、正确性 10/10 共存，`invalid_*` 全 0。看到该行不必进入调试闭环 | D | `reports/tileops/20261126_040450_369928_MLADenseBwdOp/pytest/benchmark.log`（`Warning: Python Z3 scheduler failed ... falling back to topological sort`）；同一 run 的 `run.json#summary`（`invalid_profile_count=0`）；机制说明 `_bwd_kernel.py:47-52` | 同 report 命令后 `grep -c "Z3 scheduling failed" reports/tileops/<run>/pytest/benchmark.log` 并核对 `run.json#summary` | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579 | bottleneck-patterns（编译期警告判据） |
| 反例（C）：**不能拿上一轮 report 的绝对延迟当本轮验收期望值**——Cube 轮记录 `ds-v3-b2-8k` 154.4 ms，A5 轮真实值 99.1 ms；若照旧值卡阈值会把 -35.8% 的收益当噪声，反之若 A5 回归到 154 ms 而仍按旧值判定则会漏掉回归。验收必须引用**当次** `run.json`（`integration_report.json` 只指向本轮 run-id），跨轮比较只作信息项 | C | `integration_report.json`（本轮 run-id）；两轮 `run.json#performance.cases[*].msprof.t_op_us` 对比 | `diff <(python -c "…20261125_044632…") <(python -c "…20261126_040450…")`（见 integration_log 表格） | tilelang 0.1.15, CANN9.2.1, Ascend950PR_9579 | 待定（integrator 判定规则可并入） |

### Transferable Lessons（可迁移教训）

- 工厂签名演化（删 `T.Pipelined`/`_STAGES`、尾参换 `n_versions`）不等于 wrapper 必须改：先把集成后工厂的 `ast` 参数表与 wrapper 调用点的实参个数/名前缀比一遍，前 9 个位置参数一致且尾参有默认值时，wrapper 保持不动最省事也最不容易出错；改 wrapper 前一定先 `cp` 到 `history_version/`。
- 验收数字只认本轮 `run.json`：`integration_report.json` 必须指向本轮 run-id，跨轮绝对延迟只作信息项；旧轮数字（如 154.4 ms）既不能当期望值，也不能当回归基线之外的判据。
- 多个 kernel 的 op 依然引用 `t_op_us`（一次调用所有 kernel 求和），本任务的 `latency_us` 落在 helper `ZerosLike/Range` 上（子毫秒级），与真实算子时间差 1-2 个数量级。
- 旋转/静态多版本调度在编译日志里的 `Z3 ... unsat, falling back to topological sort` 是设计取舍的可见痕迹（版本化 buffer 的访问重写无法表达滞后消费），只要 capture 有效、`invalid_*` 为 0 就不属于编译失败，不要据此进调试闭环。
- per-request 写回窗口的验证要跑在集成后的 op 路径上（op → wrapper → kernel），判据是「request 1 的 key 0..63 全非零 + 按 (request, head) 切片比参考」，并且参考要固定 kernel 实际消费的 `lse`/`delta`（本轮 4 切片 ~16.8M 元素 0 超差，最差 gap dq 9.8e-3 / dk 1.2e-2 / dv 1.2e-2）。

## Stage 5 (integrate) Retrospective — v5（L0B 常驻 `k` + `(64,64)` 三槽 chunk）采纳判决 — 2026-11-29

本轮不是"再集成一次"，而是**用生产报告口径给 v5 判生死**。结论：**v5 拒收并回滚**。集成本身零失败
（correctness 10/10、5/5 msprof 有效、`invalid_*` 全 0、0 attempt），失败的是"采纳"这一判定，而判定失败
的根因是**Stage 3 的 A/B 参照选错了**。

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Verify-flow（严重） | **Stage 3 的 A/B oracle 不是"当前生效的源"**：`_bwd_kernel_v4_rot_frozen.py`（md5 `e0d6e9a7`，2026-11-26 的 v4）是 11-27 已被 `perf_opt`（md5 `81818fc0` = v4 + perf4 SIMD epilogue + aic-1 order）取代的旧构建，后者在 11-27 的生产报告里已是 73.9 ms。v5 相对 v4（99.1 ms）确实 −4.0%，但相对部署基线是 +28.7% ⇒ 整轮设计收益判断反号 | `history_version/_bwd_kernel_v4_rot_frozen.py`（mtime 11-29 13:42，内容 = 11-26 v4）；`reports/tileops/20261126_040450_369928` 8k 99.1 ms vs `20261127_103123_687414` 8k 73.9 ms；本轮 `_bwd_kernel_v4_rot_frozen.py` 明写"作 J1/J3 oracle" | Stage 3/4 的验收段强制一条机检：**A/B 基线必须是「wrapper 实际 import 的文件」的 sha**（`inspect` 取 `__module__`/`co_filename` 后 sha256），并把该 sha 写进四出口与 perf_records；history_version 里的冻结件只能当"数值等价 oracle"，不能当"性能基线" | R |
| Integrate-flow（严重） | **`integrate_kernel.py` 只写 baseline 路径，而 wrapper 的生效 import 是 `perf_opt`**：照脚本输出 `[ok] integration complete` + `wrapper_rewritten=false` 直接跑报告，测到的是旧内核，本轮若不手工把 v5 覆盖到 `perf_opt/_bwd_kernel.py`，会把 v5 的 0 收益记成"完成" | 脚本输出 `wrapper_rewritten=false`；`perf_opt/_bwd_kernel.py` 报告前 sha `51dc0e81`（=旧），覆盖后 `839dc89c`（=v5）；`mla_dense_bwd_kernel/integration_log.md#生效路由` | 脚本在结束时解析 wrapper 的 `from .{op_slug}_kernel[.perf_opt].{func} import` 的实际目标：若目标不是刚写入的 baseline，输出 `[warn] active source is {path} (sha X); baseline path written but inactive`，或直接提供 `--write-active`（同时备份） | R |
| Integrate-flow | `rewrite_wrapper_import` 的早退正则会被**注释行**命中：wrapper 第 87 行 `# from .mla_dense_bwd_kernel import _bwd_kernel, ...` 满足 `from \.{op_slug}_kernel(?:\.\w+)?\s+import`，于是脚本报 "already integrated"，而真正的生效 import 是 `.{op_slug}_kernel.perf_opt._bwd_kernel`（正则的 `(?:\.\w+)?` 只允许一个点段，匹配不到，也无法识别为"已集成"） | `integrate_kernel.py:270-282`；wrapper `mla_dense_bwd.py:87` vs `:91-93` | 早退前先剥离注释（或在 `re` 里加 `(?m)^(?!\s*#)`），并要求匹配到的模块名与 `find_conductor_file` 的写入目标一致才算"已集成" | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| **v5（L0B 常驻 `k` + 三槽 chunk 池）在部署基线上是 23–29% 的回归，不可采纳**：生产报告口径两次运行 8k 95 164 / 95 146 µs、kimi 23 473 / 23 477、4k 12 950 / 12 940（fp16 12 950 / 12 946）、3k 3 875 / 3 878；同 session A/B 部署基线 8k 73 978、kimi 18 218、4k 10 410 / 10 412、3k 3 134。MFU 39.9%/36.6%/40.4%/34.4% vs 51.3%/45.6%/52.1%/42.6%，cube 0.425 vs 0.563。逐 launch 只有主 pass 变化（8k main 91 879/91 864 vs 70 696），`_delta`/`_dq_land`/`ZerosLike` 四次运行逐项同值 | D | `reports/tileops/20261129_150519_586338_MLADenseBwdOp/run.json`、`…_151029_929592…`、`…_151337_595658…`（A/B）、`…_152156_604330…`（回滚后）；`mla_dense_bwd_kernel/integration_log.md#Stage 5 v5 round` | `cd examples/TileOPs && TILEOPS_TASK_DIR=<task_dir> TMPDIR=/workspace /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof`（每次先 `rm -rf /tmp/tileops_msprof_*`） | tilelang 0.1.15 / CANN 9.2.1 / ascend-950pr-9579 | 平台 knowledge `bottlenecks.md`（"在 aic-1 order 之上再做 L0B 常驻"是负向结论）+ `gemm-tiles.md` |
| **"harness ↔ 生产报告差 26%"是伪命题：同一二进制下两种口径差 ≤2.6%**。部署基线：op 路径 Event 实测 75.899 ms vs 生产 msprof 73 978 µs（−2.5%）；v5：95.132 ms vs 95 146 µs（+0.01%）。所谓 26% 来自把 **v5 的 host 数**（95.1）与 **aic-order 的生产数**（73.9）相减——那是两个不同内核 | D | `evidence/s5/check_b2s8k_op.py` 的 `op T_op`（v5 95.132 / aic-order 75.899）；四份 `run.json` 的 `t_op_us` | `PYTHONPATH=examples/TileOPs TILEOPS_TASK_DIR=<task_dir> … check_b2s8k_op.py --heads 0 --reps 3`（基线）/`--heads 0,127 --reps 2`（v5） | 同上 | `tilelang-op-optimize`（口径判定）+ integrator 判定规则 |
| **"窗口/小 launch 是否同值"是口径漂移的判别器**：同一次报告里 `_delta_main_kernel`（714-718 µs）、`_dq_land_main_kernel`（1601-1605 µs）、`ZerosLike`（958-967 µs）在 4 次运行、跨 2 天逐项同值，而主 pass 差 30% ⇒ 采集口径/机器未变，差异是内核本身，可直接判回归，不需要再纠结 caliber | P | 上表逐 launch 段（`msprof.t_op_breakdown`） | 任一 run.json：`python -c "…performance.cases[i].msprof.t_op_breakdown…"` | 同上 | integrator 判定规则（报告可信度自检） |
| C：**"相对上一版 −4%"可以是真话、同时是错误决策**——v5 确实比 11-26 的 v4 快 4%，但 11-27 的 aic-1 order 已经把 v4 提速 25%，于是 v5 相对部署面是 +28.7%。凡"改进量"，必须同时写清"相对谁（sha）"，以及在部署链上的位置 | C | 11-26 报告 8k 99 091.7 µs（v4）→ 11-27 报告 73 928.0（perf_opt aic-1）→ 本轮 v5 95 146 | 三份 `run.json` 的 8k `t_op_us` 按时间排序 | 同上 | 待定（并入 Stage 3/4 验收模板） |

### Transferable Lessons（可迁移教训）

- **性能基线只能取"wrapper 实际 import 的文件"**：用 `inspect` 拿到 `_bwd_kernel.__module__` / `co_filename` 再算 sha，写进结论。history_version 里的冻结件是"数值等价 oracle"，拿它当性能基线会让整轮设计判断反号（本轮 −4% vs +28.7%）。
- **同一二进制下，host Event 与生产 msprof 是一致的**（75.9 vs 74.0；95.13 vs 95.15）；当有人报"harness 与报告差 26%"时，先确认两边测的是不是同一个 sha——本轮那 26% 完全是两个内核之差。
- **多 launch 算子用"小 launch 是否同值"判口径**：`_delta`/`_dq_land`/`ZerosLike` 三次运行逐项同值 ⇒ 机器与采集没变，剩下的差异归内核；这比反复重跑整报告快得多。
- **v5 这类"L0B 常驻 + 细粒度 chunk"在 auto-schedule 上不划算**：主 pass 上 +30%，而容量逐字节不变、`dk/dv` 逐位不变 ⇒ 收益方向本身错了（本轮把它变成了设备上的负面实测），不要在 aic-1 order 之上重试同一思路；若仍要动 L0B，先按 aic-order 体做同 session A/B 再进设计。
- **回滚也要有证据链**：回滚后必须再跑一次生产报告确认回到基线（本轮 8k 73 971.9 / MFU 51.28% / cube 0.563），并把 `perf_opt` 与 baseline 两条路径的 sha 都写进 integration_log；`{func}_DESIGN.md` 因是 Stage 1 交付件、须与任务目录同源而**不回滚**，这一分歧必须在日志里显式说明。

## Stage 3 (develop) Retrospective — `dk` 单 head 整块 NaN 缺陷修复（dense + varlen）— 2026-12-01

**缺陷**：`MLADenseBwdOp` / `MLAVarlenBwdOp` 的 `dk` 在尾几何（`S_kv % 96 != 0` 或 `len_q % 64 != 0`）上出现**单个 head 的整块 NaN**（dense `S=97,H=127` → `dk[0,:,126,:]` 18 624 格；varlen `[96,97],H=128` → `dk[96:193,117,:]` 18 624 格）。边界扫描报告（`examples/batch2/verify_edges/RESULT.md` §3.2/§3.3）当初判为「该 slab 从未被写入、读到未初始化 GM」。

### 根因（实测，与报告推断不同）

**不是 GM 未写，而是写进去了 NaN。** 哨兵法（把 `dk` 预填 `1024.0` 再跑）显示该区域被**覆盖**（无 1 024 残留），把 L0C→UB 的原始 tile 落到额外 GM 张量后同样是 NaN ⇒ NaN 来自 `dk_c` 累加器。

定位链（每一步都是一个独立编译的对照实验）：
1. `q[...,126,:] = 0`（并把 `lse/delta` 保持原样）**仍 NaN** ⇒ 与 GEMM 输入数据无关，是「0 × 未定义」型污染。
2. `dk_c` 强制每次 GEMM 都 `clear_accum=True` **仍 NaN** ⇒ 不是累加器未清零。
3. 把 epilogue 的 `pv * (dp_u[i,j] - dlt_u[j])` 在**非可见 lane** 上选择 0（`if_then_else(vis, …, 0)`）⇒ **NaN 消失**。
4. 只把 `dp_u` 换成 0 → 仍 NaN；只 mask `dlt_u` → 消失 ⇒ 载体是 **`delta` 统计 tile**。

机制：masked epilogue arm 里 `pv = if_then_else(vis, p, 0)` 在**补齐的 query lane**（`gj >= S_q`）上是 0，但 `dsT` 仍按 `pv * (dp - delta)` 计算；`lse/delta` 是**一维 GM→UB 拷贝**（`burst_len = min(64, S_q-m0)*4`），补齐 lane 不由该拷贝写入，其内容不是算子可控制的（残留/越界读出）。于是 `0 × <未定义> = NaN` 进入 `dsT` 的补齐列。

为什么只有 **`dk`** 中招：
- `dK` GEMM 沿 **query 轴**收缩 ⇒ 一列 NaN 污染整块 `dk`（整 head 全灭）；
- `dV` 用 `p16 = cast(pv)`（补齐 lane 恰为 0，不与 `delta` 相乘）⇒ 免疫；
- `dQ` 的 NaN 只落在**永不落盘**的补齐行（store 行数按 `len_q` 截断）⇒ 免疫。

### 修复

两个 kernel 的 masked epilogue arm（`a2_fast` 分支 + always-masked 分支），各 1 处，共 4 行语义改动：

```python
dsv = T.if_then_else(vis, pv * (dp_u[i, j] - dlt_u[j]), T.cast(0, "float32"))
dsT_u[i, j] = T.cast(dsv, dt)
```

可见 lane 的计算式**逐位不变**（同一 fma、同一 cast），只有「本应为 0」的 lane 从 `0 × x` 变成精确 0。**未**采用「先清零 `dk`」的掩盖式方案。

### Transferable Lessons（可迁移教训）

- **「输出是 NaN」≠「输出没被写」**：判断未写/写坏只需一次预填**有限哨兵**（不要用 NaN 哨兵——NaN 预填无法区分「没写」与「写进了 NaN」）。本缺陷被 NaN 哨兵误判了一轮。
- **`0 × x` 不是 0**：masked lane 必须在**算术结果**上做 `if_then_else` 选择，不能只把概率置 0 再乘；任何「补齐 lane 参与乘法」的 epilogue 都有此风险。判据是「污染张量是否沿该轴收缩」——沿补齐轴收缩的那一路才会炸。
- **一维 GM→UB 的部分长度拷贝没有 OOB 零填充**（2-D/L1 拷贝有 `asc_fill_l1`）：这类 buffer 的尾 lane 必须视为未定义，不能假设为 0；靠「先 `T.fill` 再 copy」不可靠（本任务实测 fill 未能消除症状），应在**消费侧**做选择。
- **缺陷与几何/seed/分配器状态耦合时，先建可复现的最小 harness**：本例必须走 `op` 的完整 launch 序列（`_delta` → main → `_dq_land`）才复现，单独调 main kernel 干净 ⇒ 残留内容依赖前一个 launch，任何「只跑主 kernel」的 probe 会漏判。

## Stage 5 (integrate) Retrospective — `dk` NaN 修复后的验收（dense）— 2026-12-01

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | Stage 5 的验收对象是「已落地到 `perf_opt` 的部署件」，但 `integrate_kernel.py` 只写 baseline 路径；本轮 baseline `_bwd_kernel.py`(`9824d01…`) 与生效路由 `perf_opt/_bwd_kernel.py`(`604a54de…`) 已分叉，日志里必须显式声明「谁是生效路由」，否则后续读者会把 baseline 当成当前部署 | `tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/integration_log.md`#§1；`mla_dense_bwd.py:91-93`；runtime `__module__` 实测 | integration skill 的验证清单加一条：报告 run 前用 `__module__`/sha 证明**生效路由**，并说明 baseline 与 perf_opt 是否同源 | R |
| Integrate-flow | 「只验证轮」与「集成轮」的边界没有工具支持：本轮不跑 `integrate_kernel.py`（避免把 dev 源 `978bd941…` 覆盖到 baseline），但 runner 无法表达「只验收部署件」 | 本 round 未运行脚本；`examples/mla_dense_bwd/_bwd_kernel/_bwd_kernel.py` sha `978bd941…` ≠ baseline `9824d01…` | integration skill 增加 `--verify-only`（不写包、只做 sha/路由/报告）语义说明 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 用 `importlib` 内存换入历史版本的 kernel 工厂做 A/B，无需改部署包即可证明「修复前后」差异 | P | `examples/mla_dense_bwd/RETROSPECTIVE.md`#Stage 5 2026-12-01；`integration_log.md`#§3 A/B 表：prefix `dbcbe8b9` `dk` 37056 非有限 → postfix `604a54de` 0 | 在 `examples/TileOPs` 下：`importlib.util.spec_from_file_location` 载入 `history_version/_bwd_kernel_pre_dkfix.py`，赋给 `mla_dense_bwd._bwd_kernel`（模块全局，`__init__` 调用时解析）后构造 Op | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library |
| 部署件验收的实测：dense 5 case `t_op_us` 74 441 / 9 999 / 18 214 / 3 168 相对修复前 +0.29%…+0.66%，NaN 全消，`dk/dv` 逐位不变 | D | `reports/tileops/20261201_035414_450141_MLADenseBwdOp/run.json`；`integration_log.md`#§4 表 | `sweep.py --op mla_dense --fast` + `sweep.py --op mla_dense --case "S_q=S_kv=193 H127"` + `tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | bottleneck-patterns |
| 边界扫描的 `status=fail` 不能直接当功能失败：`S=193,H=127` 的 fail 来自 `dq` **1 个元素** 1 ulp（`0x3bc2` vs `0x3bc1`），是 `dq_acc` 的 `T.atomic_add` 顺序（F3），而验收真正关心的是「非有限=0、dk/dv 逐位」 | C | `integration_log.md`#§3；`examples/batch2/verify_edges/RESULT.md` §3.4（F3 既有记录） | `sweep.py --op mla_dense --case "S_q=S_kv=193 H127"`（5/5 进程复现 1 元素差） | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library |

### Transferable Lessons（可迁移教训）

- 验收「已落到 perf_opt 的修复」时，先证明**生效路由**：`wrapper._bwd_kernel.__module__` 指向 `perf_opt`，并核对 sha；baseline 路径可能是更旧的快照（本任务 baseline 停在 v4 `9824d01`），它不参与运行但会被误读。
- 想证明修复真消掉了 NaN，最便宜的办法是**内存 A/B**：用 `importlib` 载入 `history_version/` 的旧文件并替换 wrapper 模块全局的工厂（`__init__` 内 `self.kernel = _bwd_kernel(...)` 在调用时解析），不动任何部署文件即可拿到 prefix/postfix 对照。
- 扫描器报 `fail` 时先把 `deterministic_diff_elements` 读出来：1 个元素 1 ulp 的 `dq` 差是 `atomic_add` 顺序（既有 F3），不是本次回归；只有「非有限 cell」与 `dk/dv` 逐位才是本轮判据。

## Stage 5 (integrate) Retrospective — round 2：baseline 路径同步 dk 修复 — 2026-12-01

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | 「live route 已修」不等于「包已修」：baseline 路径（Stage-3 快照）不含修复，一旦有人按 wrapper 注释把 baseline 切回 active 就会带回 NaN。Stage 5 应有一步「检查包内所有导入路径的修复一致性」 | `integration_log.md`#Stage 5 round 2；baseline 备份 `history_version/_bwd_kernel_baseline_pre_dkfix.py`（`9824d01…`）→ 移植后 `19a68ee4…` | integration skill 的验收清单增加：`for p in {baseline, perf_opt}: grep 修复模式` 一致性检查 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| baseline/perf_opt 非同源时用「等价语义手工移植 + 双路径 NaN smoke」同步修复，而不是整文件覆盖 | P | `integration_log.md`#Stage 5 round 2 表；diff = 2 hunk / +14 行（仅 masked arm） | 内存换入 baseline 工厂（`W._bwd_kernel = pkg_baseline._bwd_kernel`）后跑 `B=1,S=193,H=127` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library |
| 该缺陷的复现几何要挑**确定性**的那一个：`S=193,H=127` 移植前稳定 37 056 格 NaN，而 `S=97,H=127` 移植前是 0（状态依赖） | D | `integration_log.md`#Stage 5 round 2「移植必要性证据」 | `sweep.py --op mla_dense --case "S_q=S_kv=193 H127"` 与 `--case "S_q=S_kv=97 H127"` 对比 | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | bottleneck-patterns |

### Transferable Lessons（可迁移教训）

- 同步修复到「非 live」路径时，先 `diff` 两份文件：同源才整文件覆盖，不同源只移植那一处语义改动，并在日志里贴 diff 与备份 sha。
- 证明移植确实生效，不能只看「没有 NaN」——要用**移植前**文件在**确定性复现**的几何上跑出 NaN，再对比移植后为 0（本任务 `S=193,H=127` 有效，`S=97,H=127` 无效）。
- smoke 要两条路径都过：默认 wrapper 路由（perf_opt）+ 内存换入 baseline；wrapper 的 import 行保持不动，证明切换块没被顺手改掉。
