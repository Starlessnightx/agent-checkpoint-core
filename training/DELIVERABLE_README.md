# RSI Meta-Verifier — Agent Checkpoint 轨迹修复 + 在线 GRPO 奖励训练

## 技术文档

本文件描述项目的问题定义、系统架构、各模块实现细节、数据流与奖励设计，以及如何复现一次实验。

---

## 目录

1. [问题定义与研究动机](#1-问题定义与研究动机)
2. [系统全景](#2-系统全景)
3. [基础 Agent（mini-swe-agent v2）](#3-基础-agentmini-swe-agent-v2)
4. [Checkpoint 子系统：记录 / 存储 / 重放](#4-checkpoint-子系统记录--存储--重放)
5. [轨迹分析器：Step 级异常定位](#5-轨迹分析器step-级异常定位)
6. [Evolver：LLM 驱动的最优化策略生成](#6-evolverllm-驱动的最优化策略生成)
7. [在线 GRPO 训练框架与奖励函数](#7-在线-grpo-训练框架与奖励函数)
8. [端到端数据流（单条实例）](#8-端到端数据流单条实例)
9. [实验编排](#9-实验编排)
10. [实例数据格式](#10-实例数据格式)
11. [验证与结果](#11-验证与结果)
12. [复现步骤](#12-复现步骤)
13. [设计取舍与已知限制](#13-设计取舍与已知限制)

---

## 1. 问题定义与研究动机

**研究对象：编码 Agent 的失败修复。** 一个编码 Agent 在某条软件工程任务（SWE-bench）上失败了。我们不去重新训练它、也不去堆叠复杂工具，而是问三个问题：

1. **它是在哪一步、因为什么决策走偏的？** —— 需要从线性轨迹中定位可疑节点（异常分析）。
2. **如果从出错之前分叉，换一种做法，能不能成功？** —— 需要能"从 checkpoint 重放"并施加不同改动（checkpoint + evolver）。
3. **哪种改动更有效？如何量化？** —— 需要可复现、不可被噪声信号污染的奖励（reward 设计 + 在线 GRPO）。

这构成本项目的三层结构：**诊断 → 优化 → 评分训练**。

### 关键设计约束

- **信号可信度分级**：SWE-bench 官方测试（`resolved`）是 ground truth；轨迹内的节点级探针（是否复现原错误、是否跑了测试）是更廉价但更噪的启发式。二者冲突时，**必须服从 ground truth**。
- **"未评估" ≠ "失败"**：基础设施未完成的样本不能被打成 0，否则会把噪声当负样本喂进训练。
- **归因是假设，不是因果**：轨迹分析给出的是可核查的证据链，不宣称反事实证明。

---

## 2. 系统全景

```
┌─────────────────────────────────────────────────────────────────────┐
│ code/agent-checkpoint-core-main （基础框架）                          │
│   agents/default.py      线性 Agent 主循环                            │
│   environments/          local / docker / singularity 执行            │
│   models/                litellm / openrouter / portkey 适配          │
│   mini_checkpoint/       轨迹 checkpoint：记录 / 存储 / 重放 / 版本树   │
│   evolver/               LLM 演化：propose / reflect / patch           │
└─────────────────────────────────────────────────────────────────────┘
              │ 被重放 / 被 patch
              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ code/training                                                         │
│   agent_trajectory_analyzer/   轨迹 → 结构化的 Step/Graph/Anchor 报告   │
│   agent_repair_grpo/           训练器 + 奖励 + advantage + oracle       │
│   experiments/                 编排脚本（propose/rollout/eval/score）   │
└─────────────────────────────────────────────────────────────────────┘
              │ 产出的产物
              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ instances/<task_id>/   每任务的完整流程数据                            │
└─────────────────────────────────────────────────────────────────────┘
```

三个层次的分工是**单向依赖**：`agent_repair_grpo` 只依赖抽象接口（policy/environment/reward），不知道底层是 checkpoint 重放还是别的；`agent_trajectory_analyzer` 只依赖轨迹 JSON，可独立使用。

---

## 3. 基础 Agent（mini-swe-agent v2）

### 3.1 设计哲学

mini-swe-agent 是 Princeton/Stanford 团队对 SWE-agent 的激进简化：

- **只用 bash 一个工具**，不依赖模型的原生 tool-calling 接口——任何模型都能驱动。
- **每个动作 `subprocess.run` 独立执行**，不维护有状态 shell 会话——沙箱化只需替换执行后端。
- **完全线性历史**：每一步只是把消息 append 进去。**轨迹 == 传给 LM 的消息列表**。这正是它适合调试、微调和本项目的 checkpoint 重放的根本原因。

### 3.2 主循环（`agents/default.py`）

```
run(task)
  ├─ 构造 system / user 消息（渲染 system_template / instance_template）
  ├─ _checkpoint("initial")              ← 记录初始状态
  └─ continue_run()
       └─ while True:
            step()                        ← 一次模型查询 + 执行动作
            if FormatError / InterruptAgentFlow / Exception: 处理
            if exit: 结束
```

关键方法：
- `get_template_vars` / `_render_template`：把 config、环境、模型、成本、步数注入 Jinja 模板。
- `execute_actions`：对模型产出的每个 action 调用 `self.env.execute(action)`，把 observation 拼回消息。
- `add_messages`：追加消息；若挂了 checkpoint coordinator，同时 `record_messages`。

**提交语义**：任务被"提交"当且仅当某条 shell 命令的输出以精确行 `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` 开头且 `returncode==0`。所有优化策略都以这一事实为准绳。

### 3.3 执行环境（`environments/`）

`local` / `docker` / `singularity` 三种后端。本项目评测用 Docker：每个动作 `docker exec` 进隔离容器。checkpoint 重放时容器镜像由 checkpoint 的 `base_contract.image_id` 决定，保证环境一致。

### 3.4 模型适配（`models/`）

`litellm_model`、`openrouter_model`、`portkey_model` 等，统一为"给定消息列表 → 返回下一动作"的接口。支持 `/completion` 与 `/response` 两种协议。本项目用 OpenAI 兼容端点（`GLM-5.2` via paratera）。

---

## 4. Checkpoint 子系统：记录 / 存储 / 重放

位于 `mini_checkpoint/`。这不是简单的"存档文件"，而是一个带**版本树、干预记录、并发控制**的轨迹数据库。

### 4.1 数据模型（`repository.py` 的 SQLite 表）

```
task         ← SWE-bench 实例（instance_key + dataset_revision + verifier_digest）
revision     ← 一个 Agent 源码/配置的指纹（manifest）
base         ← 一个容器镜像契约（filesystem + image_id）
batch        ← 一批同源样本（spec 含 source/baseline_revision/candidate_revision）
branch       ← 从某 checkpoint 分叉出的分支（fork 自父 checkpoint）
run          ← 一次实际执行（start_run → 事件 → 应用结束）
checkpoint   ← 决策边界处的完整状态快照（messages/environment/cost/cursor）
intervention ← 从 source_revision 到 target_revision 的"改动说明"
artifact     ← 大对象（messages 页、environment delta）分层存储
```

### 4.2 状态机：一次 run 的生命周期

```
source_checkpoint = repo.find_step(branch, before_step=N)   # 找可疑步之前最近的 checkpoint
plan   = repo.resolve_restore_plan(source_checkpoint, verify=True)  # 校验可重放
state  = repo.load_agent(source_checkpoint)                  # 载入 messages/config/env
model  = get_model(state.config.model.config)
effective = configured(model, agent_config, environment_config)
target_revision = repo.create_revision(revision_manifest(effective))
intervention = repo.create_intervention(src_rev, tgt_rev, changes, reason)
batch  = repo.create_batch(name, spec)
branch = repo.fork(source_checkpoint, name, batch, task)
run    = repo.start_run(branch, target_revision, config_digest, tail_policy=...)
agent  = TreeCoordinator(repo, run).restore_agent(model)      # 恢复 Agent 到该边界
agent.continue_run()                                          # 用优化后的框架继续跑
```

**并发与一致性**：run 有 `owner + fence` 租约；`heartbeat` 续租；`commit_checkpoint` 在 operation 上做原子发布（先校验 layer 再 publish）。`quota` 限制存储，`tail_policy` 决定分叉尾部如何处理（本项目用 `discard-in-isolated-clone`，即在隔离副本里丢弃）。

**存储分层**：`publish_snapshot` 把 state 拆成分层 artifact（messages 页 + environment delta + base 引用），checkpoint 只存引用，实现增量去重。

### 4.3 保护机制

`PROTECTED_CHECKPOINT_PATHS = ("src/minisweagent/mini_checkpoint", "src/minisweagent/checkpoint.py")`。`directory_digest` 对保护路径做 sha256，`verify_checkpoint_framework` 在每个 strategy 的 `agent-framework/` 副本上校验。**优化策略永远不能改 checkpoint 实现**，否则重放语义不再可信。

---

## 5. 轨迹分析器：Step 级异常定位

位于 `agent_trajectory_analyzer/`。输入是 mini-swe-agent 的 JSON 轨迹，输出是结构化的诊断证据。

### 5.1 流水线（`cli.py`）

```
parse_trajectory(raw, warnings)          # → List[Step]
  ├─ MiniSweAgentAdapter                 # 屏蔽轨迹格式差异
  ├─ 解析 tool_calls / observations
  ├─ 提取 read_paths / write_paths / exec_paths
  └─ ERROR_PATTERNS 打 error_tags（traceback / missing_module / missing_file ...）

segment_steps(task, steps, llm)          # → List[Segment]
  ├─ LLM 批量分段（每批 ≤2 段）
  └─ 无 LLM 时退化：固定 15 步窗口

build_dependency_graph(steps)            # → Graph(nodes, edges)
  ├─ 文件读写依赖（B 读 A 写过的路径 → 边）
  ├─ _targeted_recovery（错误步 + 后续有针对性的恢复 → ERROR_RECOVERY 边）
  └─ _decision_feedback（比较输出后紧跟决策 → 决策反馈边）

screen_trajectory(task, steps, segs, graph, llm)
  ├─ screen_deterministic：规则锚点
  │    command_error / missing_artifact / validation_discrepancy
  │    questionable_assumption / decision_inconsistency
  ├─ _semantic_screen：LLM 阶段级筛查（识别 core_decision + 异常）
  └─ _merge_anchors：合并、去重、按严重度排序、标记 recovered

diagnose_anchors(task, steps, segs, graph, anchors, llm)
  ├─ _candidate_map：对每个锚点沿依赖图反向 BFS 收集上游候选（≤6 跳）
  ├─ _fallback：按证据强度打分排序（有依赖路径 +3，支持证据 +4 ...）
  └─ _llm_diagnose：LLM 在候选集内挑选源，校验不得晚于锚点、不得越界
```

### 5.2 关键契约

- **归因是 hypothesis**：`diagnose` 输出 `status="hypothesis"`，reason 里明确写"显示下游信息使用，不是反事实证明"。
- **降级不失败**：无 LLM 或远端失败时，确定性解析 + 建图 + 筛查仍运行，报告标 `not_llm_verified`。
- **证据不丢**：Observation 原文保留在 `steps.json`，摘要截断不代表丢弃。

### 5.3 输出

`steps.json` / `segments.json` / `graph.json` / `anchors.json` / `analysis_report.json` / `usage.json` / `task.txt`。

---

## 6. Evolver：LLM 驱动的最优化策略生成

位于 `evolver/`。目标不是"让模型写代码"，而是"让模型在**通用框架层面**做最小可验证的改进"。

### 6.1 角色与状态机（`workflow.py`, `prompts.py`）

```
Proposer Type A (PROPOSE_A)  ← 依据失败证据 + 可疑步，诊断通用框架缺陷，产出最小 diff
Proposer Type B (PROPOSE_B)  ← 在已有候选上执行 Reflector 的具体修订指令
Reflector (REFLECT)          ← 对比改动意图与实测证据，决定 KEEP / REVISE
```

一次 propose 的流程（`propose_lite10_repairs.py`）：

```
context = {task, analysis_report, suspicious_step_evidence, parent.source, output_contract}
for focus in FOCUSES:
    proposal = call("proposer_a", PROPOSE_A + focus + constraint, payload, validator)
        ├─ validator: validate→source_patch 校验；保护路径检查；
        │             normalize_patch_hunks（重建 hunk 使其干净可 apply）；
        │             git apply --check；编译检查
        └─ 失败 → ValueError → evolver 重试（带 inspect_files 预算，最多 4 轮）
    落地：create_repair → 写 proposal.diff → git apply 到 agent-framework 副本
```

### 6.2 源码补丁机制（`source_patch.py`）

- `read_sources` / `source_context`：允许 Proposer 请求 1–6 个 `src/minisweagent/**` 下的文件（.py/.yaml），构建上下文。
- `normalize_patch_hunks`：把 LLM 产出（常带错误行号/上下文）重建为标准 unified diff，逐 hunk 校验 `git apply --check`。
- 候选编译校验：把 diff 应用到临时树，`compile()` 检查语法。

### 6.3 五类优化方向（focus）

| focus | 优化面 | 改动位置 | 目标 |
|---|---|---|---|
| `verification_gate` | agent loop | execute_actions | 提交前要求具体验证证据 |
| `evidence_driven_recovery` | agent loop | execute_actions | 检测未验证改动并触发补救验证 |
| `submission_integrity` | agent loop | execute_actions | 防止无证据的完成声明 |
| `prompt_refinement` | **prompt** | 模板 / 渲染 | 提示词层面要求诚实、验证 |
| `loop_history_aware` | **agent loop** | run/step | 检测重复失败签名并注入纠正 |

每个 focus 有独立的 patch 约束（`FOCUS_CONSTRAINTS`），避免 prompt/loop 方向被强制回退到 execute_actions。`--start-index` 支持只生成指定方向（如 `--start-index 4 --count 2` 生成 004/005 两个新方向）。

---

## 7. 在线 GRPO 训练框架与奖励函数

位于 `agent_repair_grpo/`。

### 7.1 三接口架构（`interfaces.py`）

训练器只依赖三个抽象基类，可独立替换：

```python
class RepairPolicy:      # 模型适配
    sample(task, count) -> List[RepairStrategy]
    update(samples) -> dict

class RepairEnvironment:  # 执行/重放
    rollout(task, strategy) -> RolloutResult

class RewardFunction:     # 评分
    score(task, rollout) -> RewardResult
```

### 7.2 在线训练循环（`trainer.py`）

```
for epoch, task:
    strategies = policy.sample(task, group_size=G)     # 同任务采 G 个
    for strategy:
        rollout = environment.rollout(task, strategy)
        reward  = reward.score(task, rollout)
    advantages = group_relative_advantages(rewards)     # 组内标准化（跳过 None）
    policy.update(samples with advantage)
    → 写 online_samples.jsonl + history.json
```

`group_relative_advantages`：`(r − mean) / (std + ε)`，**None（未评估）样本排除出统计，对应位置 advantage=None**，训练器跳过。全组 None 时全部 None。`torch_grpo.clipped_grpo_loss` 提供可复用的 clipped GRPO 目标（含 KL 项、mask），但编排核心不依赖 torch。

### 7.3 奖励函数（`reward.py` 的 `BinaryRepairReward`）

这是本项目最核心的设计决策。

**信号来源**

| 信号 | 来源 | 可信度 |
|---|---|---|
| `task_completed` (resolved) | SWE-bench 官方 `report.json`（Docker 内跑 FAIL_TO_PASS + PASS_TO_PASS） | ground truth |
| `node_fixed` | 节点级 Oracle（注册表检查，不执行生成代码） | 启发式 |

**公式**

```
step_cost = max_step_penalty × min(steps / max_steps, 1)      # max_step_penalty=0.1，恒 < 0.5

resolved = None
    → reward = None, eligible = False      # 未评估，排除出 GRPO
resolved = False
    node_fixed = False → reward = 0
    node_fixed = True  → reward = 0.5 − step_cost
resolved = True                            # 官方通过，reward 绝不为 0
    node_fixed = True  → reward = 1.0 − step_cost
    node_fixed = False → reward = 0.5 − step_cost，标 node_disagreement=True
```

**设计要点**

- `step_cost < 0.5`：保证步数惩罚**永远不颠倒语义等级**。等级边界：0 / [0.4,0.5] / [0.9,1.0]。
- **ground truth 优先**：节点 Oracle 只在 resolved=True 时决定 0.5 vs 1.0，永远不能把已解决的修复零封。分歧时打 `node_disagreement` 标记供审计。
- **三态**：`_task_outcome` 读 metric/state 的 key，缺失即 None（未评估）——区分"没跑"和"跑失败"。
- **Oracle 安全**：`CheckRegistryOracle` 只执行注册过的 `metric_truthy` / `state_truthy` / `file_exists` / `trajectory_event` 等，**从不执行模型生成的 Python**；注入异常时 fail-closed（记 passed=False）。

### 7.4 为什么奖励里会有 0.4484 这种小数？

"0.5/1.0 粒度"指 **base 的语义等级**；最终 reward 再减 `step_cost` 做同等级内的步数 tie-breaker。django-001：base=0.5，step_cost≈0.0516，reward≈0.4484。这是让 GRPO advantage 在同等级内也能区分的连续信号，而语义等级本身保持离散三档。

---

## 8. 端到端数据流（单条实例）

```
① 原始任务轨迹
   baseline/trajectory.json  +  run-summary.json  +  patch.diff
   （agent 跑 SWE-bench 任务，失败或提交）

② 轨迹分析
   analysis/baseline/{steps,segments,graph,anchors,analysis_report}.json
   → suspicious_steps（top-k 可疑源）+ 证据链

③ 优化方案
   repairs/strategy-NNN/strategy.json   （focus / proposal / hypothesis / diff）
   repairs/strategy-NNN/proposal.diff   （对 agent 框架的改动）

④ 优化任务轨迹（重放）
   repairs/strategy-NNN/run/trajectory.json
   （从 ② 找到的可疑步之前的 checkpoint 分叉，加载优化后的 agent-framework，
     继续跑到底；checkpoint 子系统记录新的分支/run/checkpoint）

⑤ 优化评测
   repairs/strategy-NNN/run/patch.diff               （对被测仓库的修复）
   repairs/strategy-NNN/run/official-evaluation/report.json   （SWE-bench resolved）

⑥ 该优化的 reward
   repairs/strategy-NNN/reward.json
   {reward, node_fixed, task_completed, step_cost, details{reach/success/forbidden/task}}
```

`version-tree.json` 记录本任务的版本树（baseline → strategy-001/002/...，挂 reward）。

---

## 9. 实验编排

`experiments/` 下的脚本组成一条可重跑的流水线：

| 阶段 | 脚本 | 作用 |
|---|---|---|
| 生成 | `propose_lite10_repairs.py` | 按 focus 生成策略（先跑分析器产 `analysis/baseline`） |
| 重放 | `run_repair_from_checkpoint.py` | 从 checkpoint 分叉、载入优化框架、continue_run、导出 patch |
| 评测 | `postprocess_finished.py` | swebench 官方评测（Docker）+ 优化轨迹分析 |
| 打分 | `evaluate_repair_reward.py` | 规范打分器；`--broad-test-marker` 缺省时从官方 FAIL_TO_PASS 自动推导 |
| 批量 | `score_all_evaluated.py` | 对所有已评估策略统一打分 |
| 汇总 | `regenerate_summaries.py` | 从单一落盘来源重建 reward 汇总（消除多份矛盾） |
| 分析 | `analyze_rewards.py` | 按策略/方向/任务多维 reward 分析 |
| 校验 | `verify_reward_invariant.py` | 校验 `resolved=True ⇒ reward>0` 不变式 |
| 编排 | `expand_experiment.py` | 端到端串起 propose→rollout→eval→score→summarize→analyze |

**运行环境**：项目 `.venv`（分析/打分/训练）；SWE-bench 评测用 conda `swe` 环境（`python -m swebench.harness.run_evaluation`）。

**凭据**：`BINGXING_*`（evolver/rollout，OpenAI 兼容端点）与 `ANTHROPIC_*`（分析器，映射到同一端点）。

---

## 10. 实例数据格式

`instances/<task_id>/`：

```
task.json                     SWE-bench 实例元数据
baseline/                     原始轨迹（trajectory.json / run-summary.json / patch.diff）
analysis/baseline/            原始轨迹分析（steps/segments/graph/anchors/analysis_report/usage/task）
repairs/strategy-NNN/         每个优化策略
  strategy.json               {name, focus, proposal{hypothesis,mechanism,diff,...}, source_step_id}
  proposal.diff               对 agent 框架的 diff
  run/                        trajectory.json / patch.diff / run-summary.json / official-evaluation/report.json
  analysis/                   优化轨迹的再分析
  reward.json                 {reward, node_fixed, task_completed, step_cost, details, official_task_completed, eligible}
version-tree.json             版本树结构
```

顶层：`reward_summary.json`（单一来源汇总）、`reward_analysis.json`（多维分析）、`score_all_results.json`（打分明细）、`CURRENT_RESULTS.json`（总进度）、`MANIFEST.json`（文件清单）。

**不包含** `checkpoints/` 与 `agent-framework/`：前者是重放用的二进制快照（每任务数百 MB），后者是源码副本（可由 `proposal.diff` 重建）。

---

## 11. 验证与结果

本交付包含 10 个 SWE-bench Lite 任务、36 条优化策略（其中 12 条 resolved）。

### 11.1 不变式

- **`resolved=True ⇒ reward>0`**：`verify_reward_invariant.py` 校验，**0 violation**。12 条 resolved 样本 reward 区间 0.448–0.484（base 0.5，减去步数 cost）。
- **未评估隔离**：无官方报告的样本 reward=None，不进入 advantage。
- **策略代码崩溃**（NameError/AttributeError 等）判为 `candidate_crashed`、reward=0——是"失败尝试"而非"未评估"。

### 11.2 按优化方向的成效（这是本实验的核心发现）

| 优化方向 | n | resolved | 平均 reward | 说明 |
|---|---|---|---|---|
| `submission_integrity` | 10 | **5** | 0.282 | 提交完整性门是最有效的循环层面优化 |
| `verification_gate` | 10 | **5** | 0.233 | 提交前验证门同样有效 |
| `evidence_driven_recovery` | 10 | 1 | 0.048 | 效果最弱 |
| `prompt_refinement` | 3 | 1 | 0.150 | 在 seaborn 上**救活了一个原本失败的任务** |
| `loop_history_aware` | 3 | 0 | 0.0 | 新方向，样本少，未命中 |

**关键案例**：`mwaskom__seaborn-2848` 的三个循环层方向（verification_gate / submission_integrity）都未解决，但 `prompt_refinement`（改提示词要求诚实验证）把它救成 resolved=True（reward 0.451）。这说明**优化面（prompt vs loop）和目标任务的失败模式需要匹配**。

### 11.3 每任务最佳策略

| 任务 | resolved | 最佳策略（方向） |
|---|---|---|
| pylint-5859 | ✓（3/3 全解决） | strategy-001 verification_gate |
| pytest-11143 | ✓ | strategy-003 submission_integrity |
| scikit-learn-10297 | ✓ | strategy-001 verification_gate |
| django-10914 | ✓ | strategy-003 submission_integrity |
| matplotlib-18869 | ✓ | strategy-001 verification_gate |
| xarray-3364 | ✓ | strategy-003 submission_integrity |
| seaborn-2848 | ✓ | strategy-004 prompt_refinement |
| requests-1963 | ✗ | strategy-003 submission_integrity（节点修了但任务没过，reward 0.467） |
| astropy-12907 | ✗ | 全部未解决 |
| flask-4045 | ✗ | 全部未解决 |

具体明细见 `reward_summary.json`、`reward_analysis.json`、`score_all_results.json`。


---

## 12. 复现步骤

```bash
# 0. 环境
cd code/training
python -m venv .venv && .venv/bin/pip install -e .[test]
# SWE-bench 评测另需 conda env: conda create -n swe ... && pip install swebench

# 1. 原轨迹分析（为 propose 提供 suspicious_steps）
PYTHONPATH=. python -m agent_trajectory_analyzer.cli \
  --input ../instances/<task>/baseline/trajectory.json \
  --output-dir ../instances/<task>/analysis/baseline --max-llm-calls 6

# 2. 生成优化策略（--start-index 选方向）
PYTHONPATH=. python experiments/propose_lite10_repairs.py \
  --root .. --dataset ../data/lite-10.jsonl --instance <task> \
  --count 2 --start-index 4 --framework-source ../agent-checkpoint-core-main

# 3. 重放
PYTHONPATH=. python experiments/run_repair_from_checkpoint.py \
  --root .. --dataset ../data/lite-10.jsonl --instance <task> --version strategy-004 ...

# 4. 官方评测 + 打分
python experiments/postprocess_finished.py          # conda swe 环境
python experiments/evaluate_repair_reward.py --root .. --instance <task> --version strategy-004 --source-step <N>
python experiments/score_all_evaluated.py
python experiments/regenerate_summaries.py
python experiments/analyze_rewards.py

# 5. 校验不变式
python experiments/verify_reward_invariant.py
```

测试：`PYTHONPATH=. .venv/bin/python -m pytest -q`。

---

## 13. 设计取舍与已知限制

| 取舍 | 理由 | 代价 |
|---|---|---|
| 节点 Oracle 只做二级信号 | 官方测试是 ground truth，节点探针更噪 | 4 条 resolved 样本出现 `node_disagreement`，需人工复核节点判据 |
| `broad_test` 是轨迹内 pytest 扫描 | 低成本、不动 Docker | 与官方套件不同；只影响 0.5/1.0 档，不零封 resolved |
| 轨迹分析用保守正则解析 Bash | 无需执行、可离线 | 动态路径/通配/不可见文件变化会漏边 |
| 语义归因只给 hypothesis | 反事实因果不可从单轨迹证明 | 不能当确定因果使用 |
| Evolver diff 归一化 + 编译校验 | LLM 产出常不干净 | 生成偶发失败（如 NameError 策略），记为失败样本 |
| 交付不含 checkpoint/源码快照 | 体积大且可重建 | 重放需在原工作目录进行 |

---

*本文档对应一次完整实验：10 个 SWE-bench Lite 任务、多种优化方向、在线 GRPO 奖励。*
