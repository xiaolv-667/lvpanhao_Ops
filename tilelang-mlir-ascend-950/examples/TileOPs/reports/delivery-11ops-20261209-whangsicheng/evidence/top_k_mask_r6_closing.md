# TopKMaskFwdOp r6 — 收尾记录（no_gain，生效 r5）

> 任务目录：`examples/top_k_mask_opt_r6`
> 主工程：`examples/TileOPs`
> 状态：`phase=DONE`；本轮结论 **no_gain**，主工程生效版本仍为 **r5**
> 记录时间：2026-12-08（本地）

## 1. 三者一致性对账

| 项 | 路径 | SHA-256 |
|---|---|---|
| 主工程实际导入的 drop-in | `examples/TileOPs/tileops/kernels/sampling/top_k_mask/top_k_mask_kernel/perf_opt/_top_k_mask_kernel.py` | `dfb7978b76df342c067d45d076c481879055f81a9b8899904c5d5bb6cb77a34e` |
| r5 最终产物 | `examples/top_k_mask_opt_r5/perf_opt/TopKMaskFwdOp.py` | `dfb7978b…`（同上） |
| r6 `final_artifact` | `examples/top_k_mask_opt_r6/perf_opt/TopKMaskFwdOp.py` | `dfb7978b…`（r5 的字节副本） |
| r6 起点 | `examples/top_k_mask_opt_r6/perf_opt/TopKMaskFwdOp_round0_start.py` | `dfb7978b…`（同上） |

**结论：r6 DONE / no_gain / 生效 r5。** 主工程 wrapper 未切换；`perf_opt/TopKMaskFwdOp.py`
是 r5 字节副本，因此无需回退，回退哈希即 `dfb7978b…`。

## 2. 可复跑环境

| 位置 | cwd | 解释器 | 说明 |
|---|---|---|---|
| 框架启动 | 个人仓库根目录 | `env/tileops-l1-align/bin/python` 3.12.15 | 仓库根目录会优先命中本地未构建的 `tilelang/`，不要在此直接跑 kernel |
| 独立调优/测量 | `examples/top_k_mask_opt_r6` | 同上 | 解析 venv 的 `tilelang 0.1.15`；`tileops` 需 `PYTHONPATH=examples/TileOPs` |
| 主工程验收 | `examples/TileOPs` | 同上 | `tileops` 解析到 `examples/TileOPs/tileops/__init__.py` |

工具链：共享 `gcc 12.3.0`、CANN 编译 SDK `9.2.0`、runtime/OPP `9.1.0`。
设备：r6 复现/精度/A-B 使用**物理卡 0**（Health OK，但有其他容器常驻进程，util 0%，
非独占）；主工程验收此前使用卡 1。窗口前探针 `event_tflops = 367.7`（bar 350）。

## 3. 正确性（与采纳分开记录）

### 3.1 L0-13 启动失败复现

- 原候选 `TopKMaskFwdOp_round1_resident.py` 的**源码在个人副本中缺失**，只剩
  `__pycache__/TopKMaskFwdOp_round1_resident.cpython-312.pyc`。
- 从 pyc 反汇编确认其相对 r5 的唯一功能差异是 `staging_tiles = 2`
  （r5 为 `2 * _NUM_STAGES = 6`），重建为
  `perf_opt/TopKMaskFwdOp_round1_resident_recon.py`
  （SHA `3a9d5b226aac574720c3d7dc03e6d3a92179e68ee6ac68f802f4a68e05f69d16`）。
- 复现日志：`perf_opt/logs/l0_r1_resident_recon.log`
  - `L0-13 FAIL bfloat16 B=2 V=201088 k=[64,1]`
  - `ACL error 107000, grid=2, dyn_ubuf_bytes=312640`
  - `[L0] 69 cases, 68 passed, 1 failed`

### 3.2 UB 账本（编译证据 + 平台上限）

shape `B=2, V=201088, bfloat16`；`block_size=8192`、`slots=25`；
`batch<28` 且 16-bit → resident 程序；`_NUM_STAGES=3`。
平台 `Ascend950PR_9579.ini [AICoreSpec] ub_size = 253952 B`。

| 项 | recon（staging=2） | ns2（staging=4） |
|---|---:|---:|
| `row_ub` | 13 × 16,384 = 212,992 B | 11 × 16,384 = 180,224 B |
| staging ring | 6 × 16,384 = 98,304 B | 4 × 16,384 = 65,536 B |
| `hist/st/kmax/bst` | 1,316 B | 1,316 B |
| **emitted high-water** | **312,608 B**（运行时 312,640） | **247,072 B** |
| 对 253,952 上限 | **+58,688 B → 启动失败** | **−6,880 B → 通过** |

根因：实验把 emitted pipeline ring 记成 2 tiles，实际是 `2*_NUM_STAGES=6` tiles，
`room` 高估、resident 行数过多。

### 3.3 修复候选 ns2 的精度

`perf_opt/TopKMaskFwdOp_round1_ns2.py`（SHA
`30be744c98b1d7689bcf8ffd6237f38076306d9a20376fc87da80e64f39da581`），
`_NUM_STAGES` 3→2，staging 6→4 tiles。

| 级别 | 结果 |
|---|---:|
| L0（含 L0-13） | **69/69** |
| L1 | **12/12** |
| L2 | **4/4** |
| boundary | **12/12** |
| **合计** | **97/97 PASS** |

日志：`perf_opt/logs/l0_ns2_all.log`。**ns2 通过了原失败点及后续精度检查。**

## 4. 性能与采纳

窗口：`perf_opt/profiles/burst/r6_ns2_personal_436e3190/summary.json`；
日志：`perf_opt/logs/burst_ns2_personal.log`。

| workload | r5 µs | ns2 µs | Δ |
|---|---:|---:|---:|
| gpt-oss-120b-b64-bf16 | 30.508 | 30.485 | +0.077% |
| llama-8b-b1-f32 | 25.933 | 25.899 | +0.129% |
| llama-8b-b256-f16 | 19.530 | 19.509 | +0.106% |
| llama-8b-b64-bf16 | 19.525 | 19.521 | +0.023% |
| llama-8b-b256-bf16 | 19.518 | 19.515 | +0.012% |
| qwen3-235b-b128-bf16 | 19.692 | 20.011 | **−1.618%** |
| llama-8b-b1-bf16 | 12.880 | 12.879 | +0.012% |
| deepseek-v3-b17-bf16 | 16.791 | 17.054 | **−1.562%** |
| gpt2-b17-mixed-f16 | 8.092 | 8.069 | +0.289% |
| **Σ (9 tune)** | **172.470** | **172.941** | **−0.273%** |

Smoke：`perf_opt/profiles/burst/r6_ns2_smoke_dbca3e07/summary.json` →
f16 −0.175%、bf16 −0.686%、f32 −0.471%。

**结论：不采纳 ns2，保留 r5。** 9 tune 汇总时延退化约 0.273%；
Qwen、DeepSeek 两档各退化约 1.6%；未达到本轮 +2.5% / 三档 +5% 的硬线。
ns2 只是正确性修复，不是稳定提速。

### 证据缺口（明确）

- 原候选 `round1_resident.py` 源码缺失，失败复现来自 pyc 重建版
  `round1_resident_recon.py`；功能差异已由反汇编和复现结果确认。
- r6 的 A/B 窗口**没有窗口内哨兵字段**（r6 `burst_ab.py` 不像 r3 那样把哨兵写入
  summary）；只有窗口前的卡 0 探针 `event_tflops=367.7`。若验收要求每窗口哨兵，
  需补跑一次。
- 低占用档（qwen/deepseek/gpt2）的提速目标在本快照中未达成；若仍是交付要求，
  应新开 retile 任务，以 r5 为基线，使用真实的 `2*_NUM_STAGES` staging 账本。

## 5. 最终决定与回退

- **保留 r5**；主工程 drop-in 未改动（`dfb7978b…`）。
- 回退：无需回退；若需恢复 r5 字节，`perf_opt/TopKMaskFwdOp.py` 与
  `examples/TileOPs/.../perf_opt/_top_k_mask_kernel.py` 均已是 `dfb7978b…`。
- 保留的拒绝候选：`TopKMaskFwdOp_round1_resident_recon.py`（UB 溢出）、
  `TopKMaskFwdOp_round1_ns2.py`（正确但更慢）。

## 6. 框架执行记录

- 执行方式：直接按 optimize 场景 Stage 4 执行，并用 `statectl` 门禁/推进状态；
  未另起 conductor 子进程。
- `statectl verify`：`ok: true`，无 drift / schema failure。
- `statectl gate 4`：`pass: true`，0 failures / 0 warnings。
- `statectl complete 4`：`phase=DONE`，`final_artifact=examples/top_k_mask_opt_r6/perf_opt/TopKMaskFwdOp.py`。
- 结构化记录：`perf_records.jsonl` = 9 baseline + 9 candidate + 9 final
  （final 全部 `r5_current`，`dfb7978b…`）；inventory 9 tune 为 `no_gain`，
  3 smoke `precision_pass=true`；`opt_log.md` 含 UB 账本/精度/A-B/Final 表。
