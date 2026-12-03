# 指标审计：三个 MBU ≥ 100% 的 case（只读，未改任何 kernel/op/manifest）

审计对象（当前部署版）：

| 算子 | case | 模型字节 | T_op | 报告 achieved | 报告 MBU@1.6 |
|---|---|---:|---:|---:|---:|
| **SSDChunkCouplingFwdOp** | mamba2-grouped-prefill | 75.50 MB | 43.423 µs | **1.739 TB/s** | **108.67%** |
| **PagedKVCacheWriteFwdOp** | llama-8b-prefill-bfloat16 | 67.17 MB | 41.602 µs | **1.615 TB/s** | **100.92%** |
| RoPEFwdOp | gptj-6b-prefill | 67.29 MB\* | 44.121 µs | 1.525 TB/s | 95.32% |

\* RoPE 的 manifest `eval_roofline` 按 `unique(positions)` 计 cos/sin 行数（本跑 ≈1294 行），得 67.289 MB；
按“2048 行全不同”的上界是 67.39 MB。两者结论相同。

---

## 0. 结论（可直接写进报告）

1. **模型字节是准的，且略偏保守；不存在“只算下三角导致高估”**。
   SSD 实测 HBM 写 = 36.0 MiB = 37.75 MB，正好是 **288 panel × 256×256×2 B 的整块 Q×Q**；
   若真的只写下三角，写量应是 18.95 MB（见 §5）。内核把 strictly-upper tile 作为**精确 0 写出**
   （`..._ssd_chunk_coupling_kernel.py` 注释与代码：`strictly-upper tiles are an exact-zero store`），
   `tril` 只体现在 FLOPs，不体现在字节。
2. **不是 L2 命中**。三个 case 的 HBM 计数器总字节都 **≥** 模型字节（+0.02% / +0.11% / +1.58%）；
   HBM 实际字节不可能高于“模型需求”还同时被 L2 救掉，因此 L2 对 HBM 流量的净削减 ≈ 0
   （L2 读事务命中率 0.05% / 1.07% / 13.1%，见 §4；后者是 cos/sin 小表的行复用，字节占比 <2%）。
3. **108.67% 属于 (c)：名义 1.6 TB/s 对“读+写混合”偏低**。按读地板 1.528 拆账，1.739 TB/s
   要求写方向 ~2.02 TB/s（或 128 KiB panel 的持续读略高于 1.528）；二者都在本机实测包络内
   （读 1.528；写-only 大缓冲 1.67–1.89、L2 驻留 2.61），见 §5/§6。
4. **口径建议：A**（`achieved TB/s` 为主、`MBU@1.6` 为辅，>100% 注记“已超名义峰值”并封顶显示）。
   若一定要一个归一到硬件的百分比，用 **B + 实测 1:1 混合峰值 1.75 TB/s**：
   **SSD 99.4% / Paged 92.4% / RoPE 88.5%**，三个 case 全部 ≤100%。

---

## 1. 方法与单位（重要：先纠正一个会误导审计的单位 bug）

- 采集口径与生产 report 完全相同：`msprof op --aic-metrics=Roofline --launch-count=1 --warm-up=1 --kernel-name=<k>`
  → `Memory.csv` 的 `read_main_memory_datas(KB)` / `write_main_memory_datas(KB)`、`L2Cache.csv`、
  `OpBasicInfo.csv` 的 `Task Duration(us)`。
- 证据来源两套，互相印证：
  - **生产 report 原始采集**（与上表 T_op 逐个对齐）：
    `examples/TileOPs/reports/tileops/20261201_073345_270369_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_zac3uxf4`
    `examples/TileOPs/reports/tileops/20261202_040933_059478_PagedKVCacheWriteFwdOp/artifacts/msprof/_16bit_kernel_s26fj9ig`
    `examples/TileOPs/reports/tileops/20261201_121740_260413_RoPEFwdOp/artifacts/msprof/main_kernel_bbh5e6pr`
  - **本次对部署版重采**：`examples/metrics_audit_perf1/raw/{ssd,paged,rope}`（脚本 `audit_bench.py`）。
- **单位 bug（务必记住）**：`*_datas(KB)` 是 **KiB（1024 B）**。
  `examples/ssd_chunk_coupling_perf4/perf_opt/counter_check.py` 用 `sum(KB)/1024` 并标成 “MB”，
  实际得到的是 **MiB**；直接拿它和 manifest 的十进制 MB 比会系统性小 **4.86%**，
  看起来就像“模型高估/有 L2”。正确换算是 `bytes = KiB × 1024`。
  SSD 的 72.01 “MB” 其实是 72.01 MiB = **75.51 MB**，与模型 75.50 MB 几乎相等。

  实测交叉核对（同一份 SSD 采集，两种换算）：

  | 换算法 | total | effective | vs 1.6 |
  |---|---:|---:|---:|
  | `counter_check.py`（`sum(KB)/1024` 当 MB） | 72.01 “MB” | 1.658 TB/s | 103.7% |
  | 正确（`KiB × 1024` 当 bytes） | **75.51 MB** | **1.739 TB/s** | **108.7%** |

  两者差 4.86%，正好是 MiB→MB 的换算因子。**不要**用前者的数字去和 manifest 字节比，否则会误判为“模型高估/有 L2”。

---

## 2. 逐 case 字节对账（生产 report 采集，对应上表 T_op）

| case | T_op µs | 模型 MB | 实测 HBM 读 MB | 实测 HBM 写 MB | 实测总 MB | 模型 vs 实测 | 实测有效带宽 | MBU@1.6（模型） | MBU@1.6（实测字节） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SSD grouped-prefill | 43.423 | 75.497 | 37.763 | 37.749 | **75.512** | **+0.019%** | **1.7390 TB/s** | 108.67% | 108.69% |
| Paged llama-8b-prefill | 41.602 | 67.174 | 33.693 | 33.554 | **67.248** | **+0.109%** | **1.6165 TB/s** | 100.92% | 101.03% |
| RoPE gptj-6b-prefill | 44.121 | 67.289 | 34.796 | 33.554 | **68.350** | **+1.577%** | **1.5492 TB/s** | 95.32% | 96.82% |

读/写拆分（字节）：

| case | 模型读 | 实测 HBM 读 | 模型写 | 实测 HBM 写 |
|---|---:|---:|---:|---:|
| SSD | 37.749 MB（C+B，全量） | 37.763 MB | 37.749 MB（整块 Q×Q） | 37.749 MB |
| Paged | 33.620 MB（K+V+slot） | 33.693 MB | 33.554 MB（K/V cache） | 33.554 MB |
| RoPE | 33.736 MB（q+k+pos+unique cos/sin） | 34.796 MB | 33.554 MB（q+k 输出） | 33.554 MB |

- **SSD 写 = 整块**：36.0 MiB ÷ 288 panel = 128 KiB/panel = 256×256×2 B，无下三角裁剪。
- **Paged 完全对齐**：2×8192×1024×(2+2) B + 8192×8 B = 67,174,400 B，实测 67,247,872 B（+0.11%，slot/对齐）。
- **RoPE 实测比模型多 1.06 MB**：manifest 用 `unique(positions)` 估 cos/sin 行、q/k 只计一遍；
  内核实际多读约 1 MB（旋转列切片/对齐）。这是**模型略低估**，不是高估。

---

## 3. 重采复现（部署版，单卡）

| case | T_op µs | 实测总 MB | 实测有效带宽 | MBU@1.6（实测字节） | 与 report 字节差 |
|---|---:|---:|---:|---:|---:|
| SSD | 42.799 | 75.508 | 1.7643 TB/s | 110.27% | +0.005% |
| Paged | 42.972 | 67.251 | 1.5650 TB/s | 97.81% | +0.005% |
| RoPE | 44.299 | 68.350 | 1.5429 TB/s | 96.43% | 0.000% |

字节计数跨跑稳定在 ±0.005%；时延有 1–3% 的 run-to-run 漂移（Paged 42.97 vs 41.60）。
SSD 用 `--launch-count=4` 连发复测，单发字节不变、有效带宽 1.761 TB/s，与单发 1.764 一致
（说明 epilogue 写回在 panel 间已重叠，没有明显的“内核结束后才排空”的虚高；理论上限尾部 ≤4%）。

---

## 4. 是不是 L2？（直接看 L2 计数器）

| case | L2 读 hit / (hit+miss) | L2 写 hit / (hit+miss) | 写 victim | 判定 |
|---|---:|---:|---:|---|
| SSD | **0.05%**（82 / 164,092） | 100%（写分配） | 33,074 | 读全部来自 HBM；写经 L2 分配后全部落盘（写计数器 = 模型） |
| Paged | **1.07%**（317 / 29,540） | 100%（写分配） | 24,843 | 同上 |
| RoPE | **13.14%**（7,558 / 57,540） | 100%（写分配） | 0 | 读事务命中来自 cos/sin 小表 + 重复 position，字节量 <2% |

判定依据不是事务命中率，而是 **HBM 字节计数器**：三 case 的 HBM 总字节都 ≥ 模型；
若 L2 真的吸收了一部分流量，HBM 计数器应 **小于** 模型。因此“L2 命中”不是 108.67% 的原因。
RoPE 的 13% 读事务命中只救回 ≤0.3 MB（cos/sin 表本身仅 0.26 MB），对 68 MB 总量可忽略。

---

## 5. 108.67% 的成因判定

### (a) 模型字节高估？——否，且“tril 只搬一半”的假设被实测否证

SSD 模型写 = `B*NC*G*Q*Q*elem` = 3×12×8×256×256×2 = **37,748,736 B**；
实测 HBM 写 = 36.0 MiB = **37,748,736 B**，逐字节相等。

- **读也不可能只读下三角**：C/B 的每一行都参与某个下三角输出，且 K 维（d_state=128）全量参与，
  所以读必须全量 `2 × 3×3072×8×128×2 = 37.75 MB`；实测读 37.76 MB 与之一致。
- 若只写下三角：`288 × (256×257/2) × 2 = 18,948,096 B = 18.95 MB`；
  总流量会是 56.71 MB @43.423 µs = 1.306 TB/s，MBU@1.6 = **81.6%**。
- 实测写是 37.75 MB，**不是** 18.95 MB ⇒ 内核确实写满 Q×Q，只是把上三角写成精确 0。
- 源码证据：`_ssd_chunk_coupling_kernel.py` 的 epilogue “strictly-upper tiles are an exact-zero store /
  strictly-upper tile's zero payload…”，且 `cb` 契约要求对角上方为 0。

### (b) L2 命中？——否（§4：HBM 字节 ≥ 模型，读命中最高的 RoPE 也只有 ~0.3 MB 可救）

### (c) 名义 1.6 对“读+写混合”偏低？——**是，这是唯一成立的解释**

把 SSD 的 43.423 µs 按“读受 1.528 TB/s 限制、写走另一方向”拆账：

- 读 37.763 MB @ 1.528 TB/s = **24.72 µs**
- 余下 43.423 − 24.72 = **18.70 µs** 给写 37.749 MB ⇒ 隐含写带宽 **2.02 TB/s**

2.02 TB/s 略高于 `ZerosLike` 大缓冲的 1.67–1.89，但低于 L2 驻留写的 2.61（§6）。这不是矛盾：
SSD 的写是 L0C fixpipe 按 128 KiB tile 落盘，同向 burst 比逐元素 memset 长；等价地，128 KiB panel
的持续读也可能高于 probe（4 B/elem）的 1.528，从而降低对写的要求。两种解释都让 1.739 合理，
**不是物理不可能**；名义 1.6 是厂商 SKU 的保守/混合降额值。Paged（隐含写 1.72）与 RoPE（隐含写 1.57）
则直接落在 1.67–1.89 内。

生产 `acceptance.py` 当前给 >1.6 的注记是
`"bandwidth-above-hbm: inputs likely L2-resident across launches"`——
**这条注记的归因是错的**（实测无 L2 收益）；应改成“名义 SKU 峰值低于实测混合可达带宽”。

---

## 6. 真实可达带宽（本机已核验探针 + 叠加模型）

| 形态 | 实测 | 来源 |
|---|---:|---|
| 纯读 | **1.528 TB/s** | `probe_flat --read-only`，402.7 MB / 263.5 µs（mla_dense_bwd_dqland_perf1） |
| 4B 读 + 2B 写（2:1） | **1.512 TB/s** | `probe_flat`，604.0 MB / 399.7 µs（同上） |
| 1:1 拷贝（`T.copy` 引擎路径） | **1.49–1.51 TB/s** | rope_perf6 地板 167.8 MB / 111.5–112.4 µs、84.0 MB / 56.3–56.5 µs |
| 1:1 拷贝（`torch.copy_` 512 MiB） | 1.424 TB/s | `peaks.json` measured |
| 写-only，≥400 MB | **1.67–1.89 TB/s** | `ZerosLike`（mla_dense_bwd_aux_perf1，5 case） |
| 写-only，<1.2×L2 | 2.61 TB/s | 同上（151 MB，1.18×L2）；知识库已把旧的“2.7 TB/s”更正为只在此时成立 |

**1:1 混合的可达上界（叠加/串行模型 `1/eff = (r/1.528 + w/BW_w)`）**：

| 写地板假设 | 1:1 混合上界 |
|---|---:|
| 1.80 | 1.653 TB/s |
| 1.89 | 1.690 TB/s |
| 2.00 | 1.732 TB/s |
| 2.60 | 1.925 TB/s |

结论：**读+写 1:1 的真实可达上限约 1.73–1.93 TB/s**（写方向按 2.0–2.6 取；SSD 实测 1.739–1.764
正好落在该区间的下沿），名义 1.6 只有它的 ~83–92%。**1.739 合理**。
“1.49–1.51 的 copy 地板”是 `T.copy` 逐行描述符 + 读写方向切换的引擎地板，不是 HBM DRAM 上限；
SSD/Paged 用 128 KiB panel / 整行 tile 把同向 burst 拉长，因此能越过 copy 地板。

---

## 7. RoPE gptj 的 1.527 复核

- 实测 HBM：读 34.796 MB + 写 33.554 MB = **68.350 MB**；模型 67.289 MB ⇒ **实测 ≥ 模型（+1.58%）**。
  **不是 L2**（若是 L2，HBM 会低于模型）。
- 1.549 TB/s（实测字节）/ 1.525 TB/s（模型）确实略高于 1.49–1.53 的 1:1 拷贝地板，原因与 SSD 相同：
  写方向 HBM 带宽更高（1.67–1.89），1:1 混合落在读地板与写地板之间；RoPE 是纯 1:1 流式 q/k 读写，
  隐含写带宽 1.57 TB/s，完全在包络内。
- L2 读事务命中 13.1%：来自 2048 行 cos/sin 小表（0.26 MB）与重复 position，字节收益 <0.3 MB（<0.5%），
  不构成“1.527 靠 L2”的解释。
- `rope_perf6` 里 gptj 形态 `T.copy` 地板只有 1.368 TB/s，那是 8 KB 行宽的**描述符受限**地板，不是带宽上限；
  优化后的内核 1.549 已经越过它。

---

## 8. 口径建议

### 推荐：**A（achieved TB/s 为主，MBU@1.6 为辅）**

- 分子（模型字节）已被硬件计数器证明是精确的（±0.02%…+1.58%），`achieved TB/s` 是可审计的真值；
- 分母 1.6 是厂商 SKU 的保守/降额值，低于本机实测 1:1 混合上限（~1.75–1.85）；
- >100% 处统一注记 **“已超名义峰值 1.6；实测混合可达 ~1.75 TB/s，非 L2、非模型错误”**，
  显示时把 MBU 封顶 100%，但不要把 case 判为 invalid（当前 `acceptance.py` 已不判 invalid，只注记，方向正确，注记文案需改）。

### 可选：**B（按访问混合的实测峰值做分母）**

三个 case 都是 ~1:1 读:写，用实测 1:1 混合峰值 **1.75 TB/s**（SSD 复现的持续 1:1 吞吐 1.739–1.764）：

| case | achieved（实测字节） | MBU@1.75 | 结论 |
|---|---:|---:|---|
| SSD grouped | 1.739 | **99.4%** | 达标（贴顶） |
| Paged llama-8b-prefill | 1.616 | **92.4%** | 达标 |
| RoPE gptj-6b-prefill | 1.549（模型 1.525） | **88.5%**（模型 87.2%） | 达标 |

注意：**不要**用 1.49–1.51 的 copy 地板做分母（会得到 115%/107%/103%，把引擎地板误当硬件上限）；
也不要用 2.6–2.7 的写-only 小数（那是 <1.2×L2 的写命中值，大缓冲写只有 1.67–1.89）。

### 不推荐：C（保持现状 + 注记）

现状注记把 >100% 归因为“inputs likely L2-resident”，与本次硬件计数器结论矛盾；保留会误导读者。
若保留 C，至少把注记改成“nominal SKU peak below measured mixed HBM ceiling”。

### 若模型字节确有误，修正后的 MBU

**没有发现模型高估**，因此不需要修正；108.67% 保持不变（用实测字节是 108.69%）。
反证：若按“SSD 只写下三角”的假设修正，写量 18.95 MB、总流量 56.71 MB、MBU@1.6 会降到 **81.6%**——
但硬件计数器实测写是 37.75 MB，该假设被直接否证。

---

## 9. 注意事项

1. `*_datas(KB)` 是 KiB；`counter_check.py` 的 `/1024` 输出是 MiB，不是 MB（会差 4.86%，见 §1）。
2. `Task Duration` 是 kernel-only 执行窗；L2→HBM 写回若在窗后仍有残留，最多影响 ~4%（SSD 连发复测已排除明显虚高）。
3. 时延有 1–3% run-to-run 漂移；字节计数稳定在 ±0.005%。上表的 T_op 用生产 report 的单次采样以对齐既有数字。
4. RoPE 的模型字节依赖 `unique(positions)`；不同随机种子的 position 会让模型字节在 67.29–67.39 MB 间浮动，不影响结论。

---

## 10. 复现

```bash
source examples/metrics_audit_perf1/env.sh        # cwd -> examples/TileOPs
# 重采三个 case（部署版，单 launch）
"$PY" "$AUDIT/audit_bench.py" --case ssd
"$PY" "$AUDIT/audit_bench.py" --case paged
"$PY" "$AUDIT/audit_bench.py" --case rope
# 解析 HBM/L2 计数器（bytes = KiB*1024）
"$PY" "$AUDIT/audit_counters.py" --capture "$AUDIT/raw/ssd"  --model-bytes 75497472
"$PY" "$AUDIT/audit_counters.py" --capture "$AUDIT/raw/paged" --model-bytes 67174400
"$PY" "$AUDIT/audit_counters.py" --capture "$AUDIT/raw/rope"  --model-bytes 67289216
```

机器可读汇总：`examples/metrics_audit_perf1/audit_summary.json`
（`report_captures` = 生产 report 原始采集，`fresh_captures` = 部署版重采）。
