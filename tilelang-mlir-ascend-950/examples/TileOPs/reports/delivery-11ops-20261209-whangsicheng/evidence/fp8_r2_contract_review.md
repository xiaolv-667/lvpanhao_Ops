# FP8QuantFwdOp 契约核对（对 FP8QuantPerTokenGroupFwdOp / vLLM per_token_group_quant_fp8）

> 记录时间 2026-12-09。分支 `ascend950-agent-adaptation`，
> HEAD `14f2b15b0e8db6b2074fbef1831e98cb5b466173`。
> 运行位置：主工程 `examples/TileOPs`；解释器 venv 3.12.15；卡 1（Health OK、无进程）。

## 1. 原始参考

| 项 | 值 |
|---|---|
| GPU 仓 | `<container-path>/TileOPs-gpu-compat` |
| commit | `2362d1e9d7f48407867bd2463b0bbfee3ab2c023`（2026-11-09） |
| 参考 Op | `src/tileops/ops/quantization/fp8_quant.py::FP8QuantFwdOp` |
| 参考契约 | `src/tileops/kernels/quantization/fp8_quant.py::FP8QuantCall / FP8QuantFwdInterface` |
| Ascend 绑定 | `src/tileops/kernels/ascend/quantization/fp8_quant.py::AscendFP8QuantPerTokenGroupKernel`；`register_kernel_type("FP8QuantFwdOp", "ascend", …)` |
| 参考程序 | `workloads/quantization/fp8_quant.py::FP8QuantWorkload.ref_program` |
| ref_api | `vllm.model_executor.layers.quantization.utils.fp8_utils.per_token_group_quant_fp8` |

**命名映射（待确认项）**：GPU 仓里没有字面量类名
`FP8QuantPerTokenGroupFwdOp`；实际是 `FP8QuantFwdOp` + Ascend kernel 类
`AscendFP8QuantPerTokenGroupKernel`。任务表里的 `FP8QuantPerTokenGroupFwdOp`
应按这条注册关系理解。若项目另有同名/带 `group_size` 参数的版本，该文件不在本
GPU commit 中（已查 `src/`、`workloads/`、`tests/`、`manifest/spec/quantization.yaml`）。

## 2. 主工程当前生效实现

| 项 | 路径 / SHA-256 |
|---|---|
| Op | `examples/TileOPs/tileops/ops/quantization/fp8_quant.py` = `b26e64f0d75179d74c61ed349a1ad22e6ea76aa3880600c2ec2dd8971f944723` |
| wrapper | `.../kernels/quantization/fp8_quant/fp8_quant.py` = `9ffdd53d598456fbbd49ed984f141dc1715faec9db74ed8953db837d280f1d89` |
| 当前活跃导入 | `.fp8_quant_kernel.perf_opt._fp8_quant_kernel`（wrapper 第 88 行，perf_opt 分支） |
| 生效 kernel | `.../perf_opt/_fp8_quant_kernel.py` = `c63f42b7fbb0c7007c6d756b6339db91ddbdafc7f2a8bc8d4a24d5cffe9c30e3` |
| `examples/fp8_opt_r2` 最终产物 | `perf_opt/FP8QuantFwdOp.py` = `c63f42b7…`（**与生效 kernel 一致**） |
| baseline kernel（回退参照） | `.../fp8_quant_kernel/_fp8_quant_kernel.py` = `2ded30752ae0c46fcbcdacdd9ebbca5648ff32bcd5b66806e9a6f01b53c3cca3` |

## 3. 契约对照表

### 3.0 完整公式（4D 预切组）

记 `D = index_dim`；对每个 `(b, s, g)` 行，`j = 0 … D-1`：

```
amax[b,s,g] = max_{j=0..D-1} | float32(x[b,s,g,j]) |
scale[b,s,g] = max(amax[b,s,g], 1e-4) / 448
y[b,s,g,j]   = fp8_e4m3fn( clamp( float32(x[b,s,g,j]) / scale[b,s,g], -448, 448 ) )

反量化：x_hat[b,s,g,j] = float32(y[b,s,g,j]) * scale[b,s,g]
```

当前交付 kernel 用 `scale = amax * fl(1/448)`（与 `amax/448` 差 ≤1 ulp）和
`x * (448/amax)`（与 `x/scale` 差 ≤1 code），这是 op 契约显式允许的有界差异。

### 3.1 实际调用方核对

本仓库中 `FP8QuantFwdOp` 的调用点（`grep -rn FP8QuantFwdOp --include='*.py' examples/TileOPs`）：

| 调用点 | 传入形式 |
|---|---|
| `tests/ops/test_fp8_quant.py:106` | 直接构造 4D `[B,S,G,D]` |
| `benchmarks/ops/bench_fp8_quant.py:48` | 直接构造 4D `[B,S,G,D]` |
| `tileops/workloads/quantization.py::FP8QuantWorkload.gen_inputs` | 直接构造 4D `[B,S,G,D]` |

**没有** flat `[tokens, hidden]` + `group_size` 的调用方，也没有预切组 reshape 的
代码；vLLM `ref_api` 只是外部参考，不在本地调用链。因此“预切组”目前是契约级
假设，不是本仓库某个调用点的实际动作。

| 核对项 | 原始行为 | 当前行为 | 证据 | 差异 |
|---|---|---|---|---|
| **输入及布局** | 4D `[batch, seq_len_kv, kv_group, index_dim]`；dtype fp16/bf16/fp32；调用前 `contiguous` | 同左；Op `_validate` 要求 4D、浮点、三种 dtype、`index_dim>0` | `ops/quantization/fp8_quant.py` `_validate/forward`；GPU `FP8QuantCall/FwdInterface` | 无 |
| **分组轴** | 行 = `(b, s, kv_group)`，共 `B*S*G` 行；归约轴 = 末尾 `index_dim`；每个 `(b,s,g)` 一个 scale | 同左；`rows=batch*seq_len_kv*kv_group`，`view(rows, index_dim)`，reduce dim=-1 | `kernels/.../fp8_quant.py::forward/_launch`；`workloads/quantization.py::ref_program` | 无 |
| **谁切组** | vLLM ref_api 在 flat `[tokens, hidden]` 上按 `group_size` 切最后一维；TileOPs 用显式 `kv_group` 轴表达同一件事 | 不内部切组；`kv_group` 由调用方给出，`index_dim` 是组宽 | manifest `signature` 4D + `shape_rules: index_dim>0`；GPU workload 4D | **等价，但需调用方预切组/reshape**（见 §5） |
| **尾组** | vLLM flat 形式可能允许 `hidden % group_size != 0`；TileOPs 4D 是矩形组 | 不支持组内尾块：所有 `(b,s,g)` 都是完整 `index_dim` 行；只有 block 尾行（`rows` 不整除 `block_m`）有读 clamp + 写守卫 | `_fp8_quant_kernel` 的 `T.min(pid_m*block_m+i, rows-1)` + 写守卫 | **无 group tail**；非整除 hidden 需调用方 pad/切分 |
| **输出契约** | `(scale_tensor, output_tensor)`；scale `[B,S,G]` fp32；output `[B,S,G,D]` fp8_e4m3fn；不原地、不别名 | 同左；wrapper `return scale.view(B,S,G), quant.view(B,S,G,D)` | `ops/.../fp8_quant.py` docstring/forward；GPU `FP8QuantFwdInterface` | 无 |
| **scale 广播/反量化** | `output.float() * scale[..., None]` | 同左；scale 每个 `(b,s,g)` 一个标量，广播到 `D` | `workloads/quantization.py::ref_program`；测试 `_assert_quantized` | 无 |
| **数值语义** | `amax = max_j |f32(x_j)|`，floor `1e-4`；`scale = amax/448`；`y = fp8_rne(clamp(f32(x)* (1/scale), ±448))` | 同左；`SCALE_MODE="vmuls"` 用 `amax * fl(1/448)`（与 `amax/448` 差 ≤1 ulp）；倒数 `448/amax`；`CLAMP=1`；fp8 e4m3fn | `perf_opt/_fp8_quant_kernel.py` 头部与 §常量；`FP8_MAX=448.0`、`AMAX_FLOOR=1e-4`、`INV_FP8_MAX` | 合同允许：scale ≤1 ulp、code ≤1 |
| **零/极小/饱和** | 全零或 amax<1e-4 → floor 1e-4 → code 0；大值 clamp ±448 | 同左 | 测试 10 例覆盖 tiny/zeros/边界；kernel floor/clamp | 无 |
| **特殊值** | 含 inf/NaN 的行“结果无定义”；只保证不 fault/不越界 | 同左；未对非有限行做等价断言 | GPU/Op docstring；测试不含 inf/NaN 等价断言 | 无（合同本身未定义） |
| **精度标准** | scale `rtol=1e-6, atol=0`；FP8 code ≤1 个相邻 code | 同左；`_assert_quantized` | `tests/ops/test_fp8_quant.py` | 无 |
| **不支持输入** | 非 4D、非浮点、非三种 dtype、`index_dim<=0` 拒绝 | 同左；Op `_validate` 拒绝 | `ops/.../fp8_quant.py` | 无 |

## 4. 最小实测证据（卡 1，真实 Op 路径）

脚本：`examples/fp8_opt_r2/perf_opt/contract_check.py`
日志：`examples/fp8_opt_r2/perf_opt/logs/contract_card1.log`
导入：Op `examples/TileOPs/tileops/ops/quantization/fp8_quant.py`，
生效 kernel `.../perf_opt/_fp8_quant_kernel.py`（`c63f42b7…`）。

用例 1（同 token、两个 kv_group，amax 明显不同）：

```
input: [[[[1,-1,0,0], [8,-8,0,0]]]]   # B=1,S=1,G=2,D=4
scale actual: [0.0022321429569274187, 0.01785714365541935]
scale ref   : [0.0022321429569274187, 0.01785714365541935]
codes actual: [126,254,0,0, 126,254,0,0]
max |code diff|: 0
```

即 `1/448` 与 `8/448`，**每个 group 一个 scale**；若实现错误地“整 token 一个
scale”，两组都会是 `8/448`。fp32 / fp16 / bfloat16 三份输入均 0 差异。

用例 2（两个 token × 两个 group）：

```
input: [ [[1,-1,0,0],[2,-2,0,0]], [[4,-4,0,0],[16,-16,0,0]] ]
scale actual: [1/448, 2/448, 4/448, 16/448]
max |scale diff|: 0
max |code diff|: 0
```

证明 scale 是按 `(b,s,g)` 而不是按 token 或整张量。

正式回归：`pytest tests/ops/test_fp8_quant.py -q` → **10 passed**（4.12s，卡 1）；
日志 `examples/fp8_opt_r2/perf_opt/logs/personal_fp8_pytest.log`。
覆盖 fp16/bf16/fp32、`index_dim` 32/64/128、`kv_group=4`、tiny `seq_len_kv`
（3/129）等。

## 5. 结论与后续动作

**判定：通过现有调用层适配后等价（contract-equivalent via the documented pre-split）。**

- 对文档中的 4D `[B,S,G,D]` 输入，当前实现与 GPU `FP8QuantFwdOp` /
  `AscendFP8QuantPerTokenGroupKernel` 的分组、scale、输出和数值语义一致；
  最小用例 scale/code 0 差异，正式 10 例全过。
- 对 vLLM 的 flat `[tokens, hidden]` 输入，调用方必须按 `group_size` reshape 成
  `[B,S,G,D]`（`D=group_size`）。当前 Op **没有** `group_size` 参数，也**不处理**
  `hidden % group_size != 0` 的尾组；这是调用层约束，不是数值差异。
- 待确认项：
  1. GPU 仓没有字面量类名 `FP8QuantPerTokenGroupFwdOp`；已按
     `FP8QuantFwdOp` + `AscendFP8QuantPerTokenGroupKernel` 映射。若项目要求的是
     另一个带 `group_size`/尾组语义的参考版本，需要提供该版本或文件。
  2. **当前证据只支持 4D 预切组契约**；扁平 `[tokens, hidden]` 输入的原生
     `group_size` 接口、以及 `hidden % group_size != 0` 的非整除尾组，是否属于
     项目要求仍待确认——缺对应的参考版本/字段定义，现有证据不能确认到那一步。

保留当前实现（`c63f42b7…`）；本轮未修改任何 FP8 代码、测试或性能记录。

## 6. 可直接写入交付表的 FP8 摘要

> FP8QuantFwdOp 与 GPU `FP8QuantFwdOp`/`AscendFP8QuantPerTokenGroupKernel`
> （commit `2362d1e9…`）在 4D `[B,S,G,D]` 预切组契约下语义等价：scale 为每个
> `(b,s,g)` 行在 `index_dim` 上的 `max(|x|)`（floor `1e-4`）除以 448，输出为
> `clamp(x/scale, ±448)` 的 `float8_e4m3fn`。个人主工程生效 kernel
> `c63f42b7…`（= `examples/fp8_opt_r2` 最终产物）。最小反例（同 token 两组
> amax=1/8）得到 `1/448` 与 `8/448` 两个不同 scale、code 0 差异；正式
> `tests/ops/test_fp8_quant.py` 10 passed。唯一调用层约束：flat hidden 需先按
> `group_size` reshape 成 `[B,S,G,D]`，Op 不处理非整除尾组；任务表中的
> `FP8QuantPerTokenGroupFwdOp` 类名与 GPU 仓实际类名不同，已按注册关系映射。
