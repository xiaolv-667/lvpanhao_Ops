# BRIEF_2026-12-01 — 能力缺口族 Tier 2 审批简报

> **范围**：仅下列 **4 条**（VP-2026-0180 / 0187 / 0190 / 0191）。其余 **173 条 pending 不在本次范围**，本简报不对其作任何建议或状态变更。
> **写入方式**：`queue.md` 仅读取，**未改任何条目状态**（全部仍为 `pending`）；未打 git 快照。
> **快照**：queue 读取于 2026-12-01，git HEAD `3b2ae9c`；条目正文以 queue 当时内容为准（ID 未变更）。

## 0. 队列快照

| 指标 | 值 |
|---|---|
| pending 总数 | **177**（R 98 / P 41 / D 38 / C 0） |
| 其中 Tier 2（R 类） | **98**（queue 头部声明 99，重算差 1，见待决事项 A） |
| 2026-12-06 到期老化条目 | **33 条**（创建 09-07 ×26 / 09-08 ×3 / 09-09 ×4；最早 **5 天后**过期），构成：R 22 / P 10 / D 1 |
| 本轮 CG 新增 | 3 条（已在知识库，不走审批 → 见附录） |

> D 类 38 条仍在 queue 中，属 ED-A「三件套缺 repro 降级入队」形态，不属本简报范围。

## 1. 审批表（可逐条勾选）

每条一行；`[ ]` 勾选即视为批准该条 apply。diff 预览列给出「改哪个文件 / 加或改什么」，≤3 行。

| 勾选 | ID | 一句话 | diff 预览（文件 · 加/改什么） | conflict 预检 | 预期收益 / 风险 |
|---|---|---|---|---|---|
| [ ] | **VP-2026-0180** | 能力缺口在**发现当轮**写入 `knowledge.capability_gaps`，不推迟到终态蒸馏——只写进任务 `opt_log` 的缺口在知识库里不可见 | `AGENTS.md` · **update** §Compiler capability gaps 第 2 条：追加 “at discovery time, in the discovering stage …” + 按**能力（非任务）**去重 + recurrence 计数衔接第 4 条<br>锚：L32 原句 | **OK** — 锚文本仍在 `AGENTS.md:32`；原文未含 “at discovery time”，无重复条目 | 收益＝下一条同族任务在设计期就能读到缺口，省一轮重新发现探针（本轮 3 条缺口均靠终态补登）。<br>风险＝`AGENTS.md` 是**全 stage / 全 agent 共读**的公共契约，blast radius 最大；给 Stage 1/3/4 增加一次写库动作 |
| [ ] | **VP-2026-0187** | 能力级负面结论须写成「已枚举路线 X/Y/Z 各失败点 + 失败层」，并在**同仓已采纳实现**里按语义检索等价用法——一条 API 失败 ≠ 能力不可表达 | `.agents/skills/_shared/standards/negative-claim-evidence.md` · **update** §2 第 5 条后 **add 第 6/7 条**<br>6＝已枚举路线集（API/失败形态/失败层）；7＝pattern-library + `examples/**/perf_opt` + 邻近 kernel 三处检索 | **OK** — 锚文本在 L15；§2 **止于第 5 条**，无 6/7，编号接续安全。<br>附带：repro **存在** `knowledge/repro/CONST-950-vcvt-narrow-store-pack-b32.py`（3769 B） | 收益＝避免「`vpack` 无 bf16 重载 → 判能力不可表达 → 一整轮 −16% 方向推迟」（11-26 实测：perf4 证伪后得 −15.9/−18.0/−18.1%）。<br>风险＝三处检索增加数分钟成本；与既有第 2 条「API 先枚举后检索」主题邻接，apply 时保留第 2 条不动即无重叠 |
| [ ] | **VP-2026-0190** | 性能 A/B 的基线必须绑定「wrapper **实际 import 的文件**」的 sha256；`history_version` 冻结件只能当数值等价 oracle | `.agents/skills/tilelang-op-optimize/SKILL.md` · **update** Phase 1「要求：」列表 `- 无效 profile 不能进入诊断。` 之后 add 一条（`inspect.getsourcefile` → sha256 → 两 sha 不同源时结论写「相对 `<sha 前 8 位>`」并注明部署链位置） | **OK** — 锚文本在 L75；全文无 `sha256` / 「生效文件」类条目，无重复。插入点下方紧跟 perf_records 条目，需保持同级缩进 | 收益＝根除反号结论：11-29 以冻结件为基线判 v5「−4.0%」，相对部署面实为 **+28.7%**，整轮误判可采纳并回滚；成本仅一次 `inspect`+hash。<br>风险＝每次 A/B 多一次哈希与结论句格式化；与 VP-2026-0186（wrapper 注入点）同族但目标文件不同，不冲突 |
| [ ] | **VP-2026-0191** | profiler 不可用时按**三种失败形态**判定（`-11` / `TimeoutExpired` / `captured_op_count` 不足）+ 判别实验 + events 口径声明；不得用 events 数值冒充 msprof 基线 | `.opencode/agents/tilelang-op-integrator.md` · **update** 「运行单算子 report」列表 `- benchmark 失败或数值异常…` 之后 add 一条（形态判定表 + 同机他算子 msprof 成功/本算子 smoke 成功两条对照 + 判别实验；events 高 2–7%、噪声 ±1–1.5%、禁 sub-1% 判定；「性能无效/不可比」与「集成失败」分开写） | **OK** — 锚文本在 L75；该文件当前 **0 处** `events`/`msprof` 提及，无重复、无矛盾。与已合入 CG 配套不冲突（CG 记能力，本条记流程口径） | 收益＝同一采集问题不再产生两种命运（一个判 FAILED、一个仍标 valid）；替代口径统一后跨任务可比。<br>风险＝Stage 5 增两条对照 + 一次判别实验（数分钟）；报告须新增「不可比」措辞，集成报告模板口头约定需同步 |

## 2. 附录 — 本轮新增 capability-gap（**已合入知识库，不走审批**，仅供对照）

位置：`.agents/platforms/toolchains/ascend/knowledge/capability-gaps.md`；合入 commit `3b2ae9c`。

| ID | 层 | 关键事实（一句话） | occurrences / 处置 |
|---|---|---|---|
| `CG-950-msopprof-dbi-sigsegv` | msopprof（DBI 插桩） | 插桩落到 `_bwd_main_kernel` / `_dq_land_main_kernel` 即 `exit -11`（3/3）；`LAUNCH_COUNT=2` 残采看着成功（`t_op_us` 3 365 vs ≈132 000）；`ds-v3-mixed` 写 6.7 GB 后卡 600 s 超时；判别实验证明两版内核同崩 ⇒ 与 kernel 无关 | 1（同任务 workload 不计重复）；影响面覆盖大 packed 多 launch 反向算子 → 建议内部再复现一次后对外 |
| `CG-950-plan-update-pass-absent` | TileLang 前端 `PassConfigKey` + npuir pipeline | 0.1.15 wheel **59** 个成员**无** `TL_ENABLE_PLAN_AND_UPDATE_BUFFER_ALLOCATION`（运行期 `AttributeError`），`ascend/pipeline.py` 亦无该 pass；dev root 默认开启 ⇒ 同一份 kernel 两条链路语义不同；仓库内 5 处 `…: False` 写点的前提只在 dev root 成立 | 1（但影响 3 个算子已发表结论的适用域，按高优先级） |
| `CG-950-ub-alloc-shift-tail-residue` | BishengIR（UB 分配计划） | 无关改动使 UB 计划整体平移 +24 576 B，末 key block 读到 `0x7fffffff` 残留（9 216 cell 单一 bit pattern、与 seed 无关、两次运行逐位相同）；源码守卫无效（把末块整块回落 SIMT 仍同 crc）；无源码级绕法，只能整轮回滚（`51dc0e81`） | 形态 1，但合并 legacy `CG-2026-0008` 后按 **recurring**（2 任务判据） |

对照要点：**0191 的流程口径与 `CG-950-msopprof-dbi-sigsegv` 是同一问题的两半**（能力侧已登记＝工具确实坏；流程侧待批＝坏了以后怎么判），二者一起才闭环。

## 3. 推荐打包建议

**主推荐：一次 apply 走 3 条 = `0187 + 0190 + 0191`，`0180` 单独 apply。**

- `0187 / 0190 / 0191` 同主题（「能力缺口配套的否定纪律与测量口径」），分别落在 `_shared/standards/`、`tilelang-op-optimize/SKILL.md`、`tilelang-op-integrator.md`，**三文件零交叉** ⇒ 单次 apply、单次 git 快照、单次回滚点即可，回滚粒度仍可精确到条（三处互不依赖）。
- `0180` 改的是仓库根 `AGENTS.md`（所有 stage、所有 agent、含子 agent 共读的公共契约）⇒ **单独 apply**，合入后立即可抽查一次「设计期是否读到」，出现措辞歧义时不必回滚另三条。
- 若用户希望更小批次：`0190 + 0191` 可合并（一条管 Stage 4 采前基线、一条管 Stage 5 采不到时怎么办，构成端到端测量链）；`0187` 单独 apply，因为它改的是 Stage 1/2 **检视门禁标准**，需要单独观察一轮 gate 反馈再叠加其他规则。

**不建议 4 条全并一次**：唯一理由就是 `0180` 的 blast radius（AGENTS.md）与其他三条不同量级。

## 4. 需要用户额外决定的事项

- **A. 计数修正**：queue 头部写「pending 177 / 其中 R 类 99」，重算为 **R 98**（177 = R 98 + P 41 + D 38；全文件 `- type: R` 共 103 行 = 98 pending + 1 rejected〔VP-2026-0137〕 + 4 merged）。请确认是否授权我在下次 distill 时修正头部数字（本简报按「只读 queue」未改）。
- **B. `0180` 的批处理方式**：是否接受上述「单独 apply」，或仍希望与另三条同批（需接受 AGENTS.md 与规则文件共享同一快照）。
- **C. 33 条 12-06 过期**（R 22 / P 10 / D 1，含仍被复用的 VP-2026-0019/0020/0032）：过期即自动 `expired` 出队。请决定 ① 整批延长 30 天，或 ② 指定其中一族批量勾选/批量拒绝，或 ③ 任其过期。**若在本简报之外另行处理，请告知是否需要我出第二份分组（gate/tooling 误报族 · 检视纪律族 · 集成工具族）简报。**
- **D. 3 条 CG 的对外 issue**：`msopprof`（recurring 判据）、`UB 分配计划`（合并后 recurring）已达对外提条件；`pass-key` 为单次但影响面大。按 AGENTS.md 外部 issue 发布须用户批准——是否现在批准出草稿？（本简报未提交任何 issue。）
