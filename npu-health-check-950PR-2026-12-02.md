# Ascend 950PR 只读 NPU 健康检查报告

- 检查时间（UTC）：2026-12-02 07:11:37
- 检查范围：只读。未运行任何算子 / benchmark / profiler，未重启、未停止任何进程。
- 额外动作：仅对持有设备 FD 的 PID 做过一次 `ps` 身份确认与一次 `find npu_guard*`。

---

## 一、原始输出

### 1. 基础信息

```
$ date -u
Wed Dec  2 07:11:37 UTC 2026

$ cat /proc/sys/kernel/hostname
bf9599ead56e

$ head -1 /proc/1/cgroup
13:pids:/docker/bf9599ead56e607b6352028037117dde03c41cf0234163a3c3c2d89d68b1ef8f
```

说明：运行在容器内，hostname 为容器 ID。

### 2. `npu-smi info`

```
+-------------------------------------------------------------------------------------------------+
| npu-smi 25.7.rc1.10                              Version: 25.7.rc1.10                           |
+--------+------------------+---------------+-----------------------------------------------------+
| NPU ID | Name             | Health        | Power(W)    Temp(C)           Hugepages-Usage(page) |
|        |                  | Bus-Id        | NPU Util(%) Memory-Usage(MB)  HBM-Usage(MB)         |
+========+==================+===============+=====================================================+
| 0      | Ascend950PR      | OK            | 271.4       64                0     / 0             |
|        |                  | 0000:D4:00.0  | 0           0    / 0          6033  / 131072        |
+========+==================+===============+=====================================================+
+---------------------------+---------------+-----------------------------------------------------+
| NPU ID                    | Process id    | Process name             | Process memory(MB)       |
+===========================+===============+=====================================================+
| 0                         | 547854        | python                   | 345                     |
| 0                         | 551972        | python                   | 477                     |
+===========================+===============+=====================================================+
```

### 3. `npu-smi info -t health -i 0`

```
	NPU ID                         : 0
	Health Status                  : OK
	Error Code                     : NA
	Error Information              : NA
```

### 4. `npu-smi info -t board -i 0`

```
	NPU ID                         : 0
	Product Name                   : A310-50-C00MM304A1
	NPU Name                       : 9579
	Chip Name                      : Ascend950PR
	Chip Version                   : V100
	Model                          : A310-50-C00MM304A1
	Manufacturer                   : Huawei
	Serial Number                  : 10264K032973
	Software Version               : 25.7.rc1.10
	Firmware Version               : 9.0.0.110.220
	Compatibility                  : OK
	Board ID                       : 0x1a
	Main Board ID                  : 0x6c(4P)
	PCB ID                         : A
	BOM ID                         : 1
	PCIe Bus Info                  : 0000:D4:00.0
	Slot ID                        : 82
	Class ID                       : NA
	PCI Vendor ID                  : 0x19E5
	PCI Device ID                  : 0xD806
	Subsystem Vendor ID            : 0x19E5
	Subsystem Device ID            : 0x4003
	Chip Count                     : 1
	DDie ID                        : 170410DB 2100E810 B80350E7 1CB40A0A 7A100003
	Chip Position ID               : 82
```

### 5. `npu-smi info -t usages -i 0`

```
	NPU ID                         : 0
	DDR Capacity(MB)               : 0
	DDR Usage Rate(%)              : 0
	DDR Hugepages Total(page)      : 0
	DDR Hugepages Usage Rate(%)    : 0
	HBM Capacity(MB)               : 131072
	HBM Usage Rate(%)              : 4
	Aicore Usage Rate(%)           : 0
	Aivector Usage Rate(%)         : 0
	Aicpu Usage Rate(%)            : 0
	Ctrlcpu Usage Rate(%)          : 37
	DDR Bandwidth Usage Rate(%)    : 0
	HBM Bandwidth Usage Rate(%)    : 0
	NPU Utilization(%)             : 0
	Aicube Usage Rate(%)           : 0
```

### 6. 多卡确认（`-i 1`）

```
Invalid card id.
Error parameter of -i
```

确定是单卡，无需再查 `-i 2` 及以后。

### 7. 相关进程

```
$ ps -eo pid,ppid,stat,args | grep -E 'npu-exporter|npu-smi|main/agent.py' | grep -v grep
    339     332 Sl   python3 main/agent.py -c /opt/clabagent/config/clabagent.yml
    540     339 Sl   /opt/clabagent/plugins/npu-exporter/bin/npu-exporter --ip 127.0.0.1 --port 9501
```

### 8. 设备节点

```
crw-rw----. 1 1000 1000 236, 5 Dec  2 00:46 /dev/davinci5
crw-rw----. 1 1000 1000 237, 0 Dec  2 00:46 /dev/davinci_manager
crw-rw----. 1 1000 1000 511, 0 Dec  2 00:46 /dev/hisi_hdc
```

### 9. 设备 FD 持有者

```
540: /dev/davinci_manager
540: /dev/hisi_hdc
546390: /dev/davinci_manager
546390: /dev/hisi_hdc
547854: /dev/davinci_manager
547854: /dev/hisi_hdc
551968: /dev/davinci_manager
551968: /dev/hisi_hdc
```

注意：没有任何进程直接持有 `/dev/davinci5` 字符设备，只持有 `davinci_manager` + `hisi_hdc`，即走 manager 转发路径。

### 10. 持卡进程身份

```
    PID    PPID STAT     ELAPSED COMMAND
    540     339 Sl      06:25:37 /opt/clabagent/plugins/npu-exporter/bin/npu-exporter --ip 127.0.0.1 --port 9501
 546390  546388 Sl         02:11 /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MoEPermuteAlignFwdOp --prof-mode msprof
 547854  546390 Sl         01:27 /workspace/venv-ascend950/bin/python -m pytest benchmarks/ops/bench_moe_permute_align.py -sv --junitxml=.../MoEPermuteAlignFwdOp/pytest/benchmark.xml -m not smoke
```

### 11. Guard

```
$ find / -xdev -name 'npu_guard*'
(find done — 无结果)
```

---

## 二、结论

| # | 项目 | 结果 |
|---|---|---|
| 1 | Health | **OK**（`-t health` 与 `npu-smi info` 一致） |
| 2 | Error Code / Information | `NA` / `NA`（无告警、无错误） |
| 3 | Serial / PCIe / 设备节点 | SN `10264K032973`，PCIe `0000:D4:00.0`，节点 `/dev/davinci5`（另有 `davinci_manager`、`hisi_hdc`；容器内无 `davinci0`，卡号在 /dev 命名上偏移为 5） |
| 4 | 利用率 / 运行进程 | NPU Util **0%**，Aicore/Aivector/Aicpu 全 0，Ctrlcpu 37%，HBM 6033/131072 MB（4%）；**有运行进程**：`547854` python（`-m pytest bench_moe_permute_align.py`）及其父 `546390`（`tileops.reporting.cli run --op MoEPermuteAlignFwdOp --prof-mode msprof`），另 `551972` 在两次采样间已退出 |
| 5 | exporter/smi 持卡 | `npu-exporter`（PID 540）持有 `/dev/davinci_manager` + `/dev/hisi_hdc`；`npu-smi` 本身只在采样瞬间短暂打开，未常驻持有；无进程直接持有 `/dev/davinci5` |
| 6 | Guard | **不存在** `npu_guard`，跳过 |

---

## 三、两点注意事项

1. **卡上正有别人的 benchmark 在跑**。PID `546390` / `547854` 是 `/workspace/venv-ascend950` 下 TileOPs 的 `MoEPermuteAlignFwdOp` 评测，且带 `--prof-mode msprof`（msprof 采集器在跑）。这看起来是本工作区里另一个 agent/会话正在做 perf_opt 验证（对应 git status 里 `moe_permute_align` 那批改动）。当前 NPU Util 读数为 0 是采样瞬间恰好处于 host 侧阶段，不代表空载。本次检查没有启动也没有停止它。
2. 硬件健康本身干净：OK/NA、温度 64℃、功耗 271.4W、固件 `9.0.0.110.220`、Compatibility OK，SN 已记录可用于后续对比。
