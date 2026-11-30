# 性能反馈（[DESIGN_LIMIT]）

## 触发判定

- 设计层归因: DESIGN.md 的 **key-stationary 单遍重算 + `_BN=96`** 选型（`examples/mla_varlen_bwd/_bwd_kernel/DESIGN.md` §1.6.0、§5.2、§6.3 B、§1.6.5 I.4）。`dq` 每 key block 做一次 fp32 store-atomic 是 key-stationary 的必然结果；`_BN=96` 由 L0C 221 184 B（84.4%）与 L0B 61 440 B（93.75%，剩 4 KiB）锁死，不能靠 tiling 参数增大 key 块来减少原子次数。DESIGN §1.6.5 I.4 把剩余差距归因到 **AIC↔AIV 串行链** `GA→fixpipe→EP→UB→L1→GB`；本轮实测直接矛盾：AIC gap 由 AIV 结束的只占 1.0%，删 EP 只快 0.8–1.3%，而删 `dq` 原子快 21.2–39.4%。
- 结构性加速估计: **2.58×**（p6 实测：mixed 只保留 5 个 GEMM + 操作数搬运时 main 288 661 µs，其中 cube busy 146 621 µs；若 L1→L0 操作数能与 cube 完全重叠，wall 上界 = 146.6 ms，377.7/146.6 = 2.58×）。仅去掉 `dq` 原子的实测上界是 1.27×（mixed）/ 1.39×（8x4k）/ 1.65×（kimi）；两项合计给出 2.58× 的结构性上界，且实测与 §1.6.5 I.4 的 AIC↔AIV 归因**直接矛盾**。

## 参照锚定

- 参照实现: 同族 dense 生产体 `examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`，以及 GPU 源算子 `/workspace/TileOPs/src/tileops/_kernels/attention/mla/bwd.py`（`_bwd_kernel` 的 packed 与 dense 共用工厂）。
- 不可移植论证: dense 与 GPU 源**同样**使用 key-stationary 5-GEMM + `atomic_add(dq_acc)`，没有可借鉴的"无 dq 原子"同族实现；GPU 的 `atomicAdd` 是 L2 原生原子且并发写同一行的 key block 较少，Ascend 的 store-atomic 走 GM read-modify-write，packed 长请求（4k/8k/16k）下每个 dq 行被 43–171 个 key block 累加，流量是 dq 输出的 ~58×（mixed 约 370 GB），成本结构不可直接照搬。**未找到能在保持 dk/dv/dq 契约的同时避免该原子的同族实现，天花板结论的参照置信度降级。**
- 备选结构（query-stationary、两遍 dq、split-DQ + reduction）均为**未实证假设**：query-stationary 的 dk/dv 原子字节是 dq 的 1.67–2.5×；两遍 dq 的 scratch 流量为 iterations × 49 152 B（mixed 185 GB），没有实测证据表明更优，故未在本轮采纳。

## 假设

DESIGN.md 的原假设/选型：
- §6.3 B：`F(k)→GA(k)→EP(k)→GB(k−1)` 的 A5 旋转使 `GB` 与下一轮 `EP` 并列，剩余墙钟由 AIV 的 EP 界定；
- §1.6.5 I.4：剩余差距的落点是 AIC↔AIV 串行链 `GA(k)→fixpipe(L0C→UB)→EP(k)→UB→L1→GB(k)`；
- §5.2 / §1.6.0：`_BN=96`、`_BM=64` 由 L0C/L0B/L1 容量锁定，5 个显式 L0 GEMM + `dq` store-atomic 是冻结设计；
- 隐含假设：`dq` 原子与 L1→L0 操作数是可被 A5/三版本覆盖的次要尾部成本。

## 实测

平台口径：任务平台 **msopprof** kernel `Task Duration(us)`，`_bwd_main` 的 main 时延；单卡串行，同一 session，基线 sha `53967036…`。原始采集：`examples/mla_varlen_bwd_perf6/perf_opt/profiles/`，逐项日志 `examples/mla_varlen_bwd_perf6/perf_opt/logs/`，完整归因表 `examples/mla_varlen_bwd_perf6/perf_opt/diagnosis.md`。

| 探针（mixed bf16，`_bwd_main` main） | main (µs) | Δ | cube | mte1 | mte2 | fixpipe | aiv_vec |
|---|---:|---:|---:|---:|---:|---:|---:|
| 部署体基线 | 377 727.2 | — | 0.3578 | 0.3033 | 0.9422 | 0.4610 | 0.1695 |
| p1 删 EP | 374 651.7 | −0.81% | 0.3615 | 0.3023 | 0.9488 | 0.4770 | 0.0117 |
| p2 删 fixpipe | 377 402.3 | −0.09% | 0.3597 | 0.3144 | 0.9452 | 0.4155 | 0.1740 |
| **p3 删 dq 原子** | **296 185.5** | **−21.58%** | **0.4982** | 0.4392 | 0.6008 | 0.1178 | 0.2286 |
| p4 删 dV GEMM | 369 747.4 | −2.11% | 0.3069 | 0.3109 | 0.9633 | 0.4795 | 0.1719 |
| p5 V=1（无展开） | 439 316.3 | +16.31% | 0.3208 | 0.2865 | 0.7669 | 0.2614 | 0.1465 |
| **p6 只留 GEMM** | **288 660.5** | **−23.57%** | **0.5079** | 0.4239 | 0.6237 | 0.0000 | — |

8x4k bf16 同向：p3 `126 218→90 376 µs`（−28.40%，cube 0.3286→0.4684）；p6 `126 218→81 774 µs`（cube 0.4945）。kimi-k2：p3 `133 972→81 196 µs`（−39.40%，cube 0.3056→0.4917）。

`PipeTimeline`（8x4k 一个 launch，`examples/mla_varlen_bwd_perf6/perf_opt/profiles/timeline/base_8x4k/OPPROF_20261130012557_NOTCFDTVHRFBMQUG/trace.json`）对 core4：AIC span 18 402 µs，CUBE busy 8 230 µs（44.8%），gap 10 153 µs；gap 终结者 **MTE1 76.4%、AIV 1.0%、FIXP 7.0%、MTE2 0.1%**。FIXP 中 4 287 个 >0.5 µs 的长事件合计 4 663 µs = span 的 **25.4%**，对应 `dq` 原子；短 FIXP 仅 ~0.09 µs，是 `st_c/dpt_c→UB`。

完整候选 c1（L0C→UB→AIV MTE3 原子，`examples/mla_varlen_bwd_perf6/perf_opt/probes/c1_ub_atomic.py`）保精度（`dk/dv`、`dq` 逐位），但 mixed 只 −0.93%、8x4k 只 −1.45%，cube 0.365/0.291；证明原子成本在 GM RMW 流量而非 AIC fixpipe，安全搬移不能回收。

## 影响面

- 影响算子：`MLAVarlenBwdOp` / `MLADenseBwdOp`（同一 `_bwd_kernel` 工厂）；所有 key block 数多的 shape（packed 4k/8k/16k）。4k 每 dq 行 43 次累加，8k 约 86 次，16k 约 171 次，成本随请求长度上升。
- 设计修订影响：Stage 1（算法/分块/缓冲预算，特别是 dq 累加策略与 L0A/L0B 双缓冲）、Stage 3（kernel 重写）、Stage 4（重测）；L0C/L0B 容量表与 `_BN=96` 选型需重新核算。若只做附录补记，不影响任何代码与预算。

## 反馈结论

剩余 AIC 空闲的主因是 **`dq` store-atomic（mixed 33.6% / 8x4k 42.3% / kimi 56.7% 的非 cube 空闲）** 与 **L0A/L0B 单版本导致的 L1→L0 operand floor（p6 实测 288.7 ms vs cube busy 146.6 ms，2.0×）**，不是 DESIGN §1.6.5 I.4 所述的 AIC↔AIV 串行链；A5 旋转与 V=3 展开是有效的（V=1 反而慢 8–16%），不应回退。建议路由: 附录补记（先把归因修正写入 DESIGN.md，不重开 Stage 1）；若后续目标要求 >2×，再走设计修订，优先重审 dq 累加策略（减少每 key block 原子次数）与 L0A/L0B 双缓冲（或更小 tile），二者需一起核算 L0C/L0B 预算。
