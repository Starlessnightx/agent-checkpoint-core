# RSI Meta-Verifier

**Agent Checkpoint 轨迹修复 + 在线 GRPO 奖励训练**

一个可复现的研究框架：用极简编码 Agent（mini-swe-agent）跑 SWE-bench 任务，从失败轨迹的异常节点出发，重放 checkpoint 并施加多种优化策略，再用 SWE-bench 官方评测 + 节点级 Oracle 计算奖励，用于在线 GRPO 修复训练。

---

## 目录

- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [完整使用流程](#完整使用流程)
- [核心模块详解](#核心模块详解)
- [奖励函数](#奖励函数)
- [实验脚本参考](#实验脚本参考)
- [测试](#测试)
- [常见问题](#常见问题)

---

## 快速开始

### 环境要求

- Python ≥ 3.10（推荐 3.12）
- Docker（SWE-bench 官方评测需要）
- 一个 OpenAI 兼容的 LLM API 端点

### 安装

```bash
git clone https://github.com/Starlessnightx/agent-checkpoint-core.git
cd agent-checkpoint-core

# 安装训练框架（分析器 + GRPO + 实验脚本）
cd training
pip install -e ".[test]"

# SWE-bench 评测另需独立环境（避免依赖冲突）
conda create -n swe python=3.10 -y
conda activate swe
pip install swebench
```

### 配置 LLM 凭据

项目通过环境变量读取 LLM 配置。在运行前导出：

```bash
export BINGXING_TOKEN="<your-api-key>"        # evolver/rollout 用
export BINGXING_URL="https://<endpoint>/v1/chat/completions"
export BINGXING_MODEL="<model-name>"
# 轨迹分析器用 ANTHROPIC_* 变量名，指向同一端点：
export ANTHROPIC_AUTH_TOKEN="$BINGXING_TOKEN"
export ANTHROPIC_BASE_URL="$BINGXING_URL"
export ANTHROPIC_MODEL="$BINGXING_MODEL"
```

或写入 mini-swe-agent 全局配置 `~/.config/mini-swe-agent/.env`：

```ini
OPENAI_API_KEY=<your-api-key>
OPENAI_API_BASE=https://<endpoint>/v1
MSWEA_MODEL_NAME=<model-name>
```

`training/experiments/run_expand.sh` 会自动 source 该配置并映射到 `BINGXING_*`。

---

## 项目结构

```
agent-checkpoint-core-main/          基础 Agent 框架（mini-swe-agent v2 派生）
  src/minisweagent/
    agents/default.py                线性 Agent 主循环（run / continue_run / step / execute_actions）
    environments/                    local / docker / singularity 执行后端
    models/                          litellm / openrouter / portkey 模型适配
    evolver/                         LLM 演化框架（propose / reflect / source_patch）
    mini_checkpoint/                 轨迹 checkpoint：记录 / 存储 / 重放 / 版本树
    config/*.yaml                    system / instance / observation 提示词模板

training/
  agent_trajectory_analyzer/         Step 级轨迹异常分析器
  agent_repair_grpo/                 在线 GRPO 训练框架 + 奖励
  experiments/                       实验编排脚本
  tests/                             单元测试（pytest）
  pyproject.toml                     包定义与入口
```

---

## 完整使用流程

整个流程分 5 步：**分析 → 选方向 → 生成策略 → 重放评测 → 打分**。每步可独立运行，也可用编排脚本一键跑完。

### 第 0 步：准备数据

需要一个 SWE-bench 格式的 JSONL 数据集（每行一个 instance，含 `instance_id`、`problem_statement`、`FAIL_TO_PASS`、`PASS_TO_PASS`）：

```bash
# 示例：取 SWE-bench Lite 的子集
python -c "
import datasets
ds = datasets.load_dataset('princeton-nlp/SWE-bench_Lite', split='test')
with open('data/lite-10.jsonl', 'w') as f:
    for row in ds.select(range(10)):
        f.write(row.to_json() + '\n')
"
```

### 第 1 步：运行原始 Agent，产生基线轨迹

用 mini-swe-agent 在某任务上跑一次，产生 `baseline/trajectory.json`：

```bash
cd agent-checkpoint-core-main
PYTHONPATH=src python -m minisweagent.run.mini \
  --data-path ../data/lite-10.jsonl \
  --instance-id <task_id>
```

产物（落至 `tasks/<task_id>/baseline/`）：
- `trajectory.json` — 完整 Agent 轨迹（messages + actions + observations）
- `run-summary.json` — 运行状态（exit_status、steps、checkpoint_head）
- `patch.diff` — Agent 对被测仓库的代码改动

### 第 2 步：轨迹分析（定位可疑节点）

分析器解析轨迹，构建依赖图，发现异常锚点，回溯可疑上游 Step：

```bash
cd training
PYTHONPATH=. python -m agent_trajectory_analyzer.cli \
  --input ../tasks/<task_id>/baseline/trajectory.json \
  --output-dir ../tasks/<task_id>/analysis/baseline \
  --max-llm-calls 6
```

**参数：**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--input` | 必填 | 轨迹 JSON 路径 |
| `--output-dir` | 必填 | 输出目录 |
| `--env-file` | 空 | `.env` 文件路径（加载 LLM 凭据） |
| `--max-llm-calls` | 6 | 单条轨迹最多调用 LLM 的次数 |
| `--top-k` | 5 | 返回的可疑源数量 |
| `--llm-timeout` | 120 | LLM 调用超时（秒） |

**产物：** `steps.json`、`segments.json`、`graph.json`、`anchors.json`、`analysis_report.json`（含 `suspicious_steps`）。

> 无 LLM 时自动退化为确定性规则分析，结果标 `not_llm_verified`。

### 第 3 步：选择优化方向并生成策略

Proposer 根据分析报告的证据，在选定的**可修改类别**内生成具体的 agent 框架改动（unified diff）：

```bash
cd training
PYTHONPATH=. python experiments/propose_lite10_repairs.py \
  --root .. \
  --dataset ../data/lite-10.jsonl \
  --instance <task_id> \
  --count 3 \
  --selector llm \
  --framework-source ../agent-checkpoint-core-main
```

**方向选择有三种模式（`--selector`）：**

| 模式 | 说明 | 何时用 |
|---|---|---|
| `deterministic`（默认） | 读 anchors 信号频率 + baseline 状态，按类别声明的信号映射打分，取 top-N。零额外 LLM 调用，完全可复现 | 快速对照组 |
| `llm` | LLM `category_planner` 读分析报告 + 信号 + 历史，从 6 类里选该轮要攻的类别（不指定方案，方案由 Proposer 设计）。失败自动回退 deterministic | 多轮迭代，防路线收窄 |
| `--directions <name...>` | 手动强制指定类别 | 定向实验 |
| `--legacy-order` | 旧固定顺序（`--start-index` 选起始位置） | 复现历史 strategy-001..005 |

**6 个可修改类别：**

| 类别 | 可改文件 | 含义 |
|---|---|---|
| `agent_loop` | `agents/default.py` | 控制流：run/continue_run/step/execute_actions，终止/限额/重试 |
| `prompts` | `config/*.yaml` + 渲染 | system/instance/error/observation 模板 |
| `tools` | `models/utils/actions_*.py`、`environments/*.py` | 动作解析与执行接口 |
| `observation` | `models/utils/actions_*.py`、`config/*.yaml` | 工具输出回传格式（截断/returncode/stderr） |
| `skills` | `agents/utils/*`、`agents/default.py` | 可复用 agent 技能 |
| `model_calls` | `models/*.py` | 模型适配：重试/缓存/响应 |

**关键设计：** 选哪个类别是启发式或 LLM；具体 diff 怎么改始终由 Proposer LLM 依据该任务证据现场生成，并经受 `git apply` + 编译校验 + 保护路径禁改。每次选择写审计 `evolver/direction-selection/selection.json`。

**产物：** `tasks/<task_id>/repairs/strategy-NNN/strategy.json`（含 name/focus/proposal/diff）+ `proposal.diff`。

### 第 4 步：从 checkpoint 重放，产生优化轨迹

从失败前的 checkpoint 分叉，加载优化后的 agent 框架，继续跑到结束/失败/步数上限：

```bash
cd training
PYTHONPATH=. python experiments/run_repair_from_checkpoint.py \
  --root .. \
  --dataset ../data/lite-10.jsonl \
  --instance <task_id> \
  --version strategy-001 \
  --framework-source ../agent-checkpoint-core-main \
  --source-step 6
```

**参数：**

| 参数 | 说明 |
|---|---|
| `--source-step` | 从哪个决策步之前的 checkpoint 分叉（通常取分析报告的 `suspicious_steps[0].source_step_id`） |

**产物（`tasks/<task_id>/repairs/strategy-NNN/run/`）：**
- `trajectory.json` — 优化后的 Agent 轨迹
- `patch.diff` — 对被测仓库的代码修复
- `run-summary.json` — 运行状态、步数、checkpoint 校验

### 第 5 步：SWE-bench 官方评测

在 Docker 内应用 patch、跑测试，判定 `resolved`：

```bash
# 用 swebench 环境（非项目 venv）
conda activate swe
cd /path/to/agent_checkpoint
python -m swebench.harness.run_evaluation \
  --dataset_name tasks/<task_id>/repairs/strategy-NNN/run/evaluation-task.json \
  --predictions_path tasks/<task_id>/repairs/strategy-NNN/run/predictions.jsonl \
  --instance_ids <task_id> \
  --max_workers 1 \
  --run_id strategy-NNN \
  --cache_level instance \
  --report_dir tasks/<task_id>/repairs/strategy-NNN/run
```

或用项目自带的 `postprocess_finished.py`（自动扫描所有 Submitted 状态的策略、批量评测）：

```bash
cd training
PYTHONPATH=. python experiments/postprocess_finished.py
```

**`resolved=True` 判定标准（SWE-bench 原生）：**
1. patch 能干净打上
2. FAIL_TO_PASS 测试全部通过
3. PASS_TO_PASS 测试无回归

**产物：** `run/official-evaluation/report.json`（含 `resolved`、`tests_status`）。

### 第 6 步：计算 Reward

用修复后的 `BinaryRepairReward` 打分：

```bash
cd training
PYTHONPATH=. python experiments/evaluate_repair_reward.py \
  --root .. \
  --instance <task_id> \
  --version strategy-001 \
  --source-step 6 \
  --framework-source ../agent-checkpoint-core-main
```

或批量打分所有已评估策略：

```bash
PYTHONPATH=. python experiments/score_all_evaluated.py
```

**产物：** `repairs/strategy-NNN/reward.json`（含 `reward`、`node_fixed`、`task_completed`、`step_cost`、`details`）。

### 第 7 步：分析与验证

```bash
# 按类别/任务/策略多维 reward 分析
PYTHONPATH=. python experiments/analyze_rewards.py

# 校验不变式：resolved=True ⇒ reward>0
PYTHONPATH=. python experiments/verify_reward_invariant.py

# 从单一来源重建汇总（消除多份矛盾）
PYTHONPATH=. python experiments/regenerate_summaries.py
```

### 一键端到端（编排脚本）

```bash
cd training
# 设置凭据后：
PYTHONPATH=. python experiments/expand_experiment.py
# 或用 shell 包装（自动 source 全局配置）：
bash experiments/run_expand.sh
```

`expand_experiment.py` 自动执行：propose → rollout → postprocess(eval) → score_all → regenerate，串行处理所有目标任务。

---

## 核心模块详解

### Checkpoint 子系统（`mini_checkpoint/`）

不是简单的存档文件，而是带**版本树、干预记录、并发控制**的轨迹数据库。

**数据模型：** task → revision → base → batch → branch → run → checkpoint → intervention → artifact。

**核心能力：**
- **记录**：Agent 每次跨"决策边界"时序列化完整状态（messages、环境、成本、步数）
- **存储**：按任务落成版本树（`version-tree.json`），支持分叉；增量去重
- **重放**：从某 checkpoint 恢复 Agent，换用优化后的框架继续运行
- **保护**：`PROTECTED_CHECKPOINT_PATHS` 禁止策略修改 checkpoint 实现

### 轨迹分析器（`agent_trajectory_analyzer/`）

```
parse_trajectory → segment_steps → build_dependency_graph → screen_trajectory → diagnose_anchors
```

- **解析**：工具调用、Observation、读写路径、错误标签
- **建图**：基于文件读写/决策反馈的稀疏依赖图
- **筛查**：规则锚点（command_error / missing_artifact / validation_discrepancy）+ LLM 语义阶段筛查
- **归因**：沿依赖图反向 BFS 收集上游候选（≤6 跳），输出 top-k

> 归因始终标为 `hypothesis`，不是反事实因果证明。无 LLM 时退化为确定性规则，标 `not_llm_verified`。

### Evolver（`evolver/`）

LLM 驱动的自动改进，角色分工：
- **Proposer A**：依据失败证据诊断框架缺陷，产出最小 diff
- **Proposer B**：在已有候选上执行 Reflector 的修订指令
- **Reflector**：对比改动意图与实测证据，决定 KEEP / REVISE

**源码补丁机制：** `normalize_patch_hunks` 把 LLM 产出重建为标准 unified diff，逐 hunk 校验 `git apply --check`；编译检查；保护路径禁改。

### 在线 GRPO 训练（`agent_repair_grpo/`）

三个抽象接口（训练器只依赖它们，可独立替换）：

```python
class RepairPolicy:       # 模型适配
    def sample(self, task, count) -> List[RepairStrategy]
    def update(self, samples) -> dict

class RepairEnvironment:  # 执行/重放
    def rollout(self, task, strategy) -> RolloutResult

class RewardFunction:     # 评分
    def score(self, task, rollout) -> RewardResult
```

**训练循环：** 同任务采 G 个策略 → 各自 rollout → 各自打分 → 组内标准化 advantage → 更新策略。

CLI 使用（动态加载实现类）：

```bash
agent-repair-grpo \
  --task tasks/case-001.json \
  --policy-class my_module:MyPolicy \
  --environment-class my_module:MyEnvironment \
  --reward-class my_module:MyReward \
  --group-size 8 --epochs 3 \
  --output-dir training_runs/exp-001
```

---

## 奖励函数

### 公式

```
step_cost = max_step_penalty(0.1) × min(steps / max_steps, 1)   # 恒 < 0.5

resolved = None（未评测）        → reward = None, 排除出 advantage
resolved = False
    node_fixed = False           → reward = 0
    node_fixed = True            → reward = 0.5 − step_cost
resolved = True                  → reward ≥ 0.5（绝不为 0）
    node_fixed = True            → reward = 1.0 − step_cost
    node_fixed = False           → reward = 0.5 − step_cost（标 node_disagreement）
```

### 信号来源

| 信号 | 来源 | 可信度 |
|---|---|---|
| `resolved`（task_completed） | SWE-bench 官方 `report.json`（Docker 内跑测试） | ground truth |
| `node_fixed` | 节点级 Oracle（注册表检查，不执行生成代码） | 启发式 |

### 设计要点

- **ground truth 优先**：`resolved=True` 时 reward ≥ 0.5，节点 Oracle 永不能零封
- **三态**：`resolved=None`（未评测）→ reward=None，排除出 GRPO advantage
- **`step_cost < 0.5`**：保证步数惩罚不颠倒语义等级（0 / [0.4,0.5] / [0.9,1.0]）
- **策略代码崩溃**（NameError 等）→ `candidate_crashed`，reward=0（是失败尝试，非未评测）
- **Oracle 安全**：只执行注册过的检查，从不执行模型生成的 Python

### 为什么 reward 有小数（如 0.4484）？

"0.5/1.0 粒度"指 base 的语义等级；最终 reward 再减 `step_cost` 做同等级内步数 tie-breaker。`0.5 − 0.0516 = 0.4484`。这是 GRPO advantage 在同等级内区分的连续信号。

---

## 实验脚本参考

| 脚本 | 作用 | 关键参数 |
|---|---|---|
| `propose_lite10_repairs.py` | 选方向 + 生成策略 diff | `--selector llm/deterministic`、`--count N`、`--directions` |
| `run_repair_from_checkpoint.py` | 从 checkpoint 重放 | `--source-step`（分叉点） |
| `postprocess_finished.py` | 批量 SWE-bench 评测 + 轨迹分析 | 自动扫描 Submitted 策略 |
| `evaluate_repair_reward.py` | 单条策略打分 | `--broad-test-marker`（缺省自动推导） |
| `score_all_evaluated.py` | 批量打分所有策略 | 无参数 |
| `regenerate_summaries.py` | 从单一来源重建汇总 | 无参数 |
| `analyze_rewards.py` | 按类别/任务/策略多维分析 | 无参数 |
| `verify_reward_invariant.py` | 校验 `resolved=True ⇒ reward>0` | 无参数 |
| `expand_experiment.py` | 端到端编排（propose→rollout→eval→score） | 自动处理所有目标任务 |
| `run_expand.sh` | shell 包装（source 凭据 + 启动编排） | 无参数 |

---

## 测试

```bash
cd training
PYTHONPATH=. python -m pytest -q
```

测试覆盖：
- 奖励三档（0 / 0.5−cost / 1−cost）命中
- `resolved=True` 但 node 未过仍 reward>0
- 未评测 → reward=None
- 策略崩溃 → reward=0
- advantage 组内标准化 + None 透传
- 确定性类别选择的可复现性

---

## 常见问题

### Q: 没有 Docker 怎么办？

SWE-bench 官方评测需要 Docker。如果没有 Docker：
- 可以跑前 4 步（分析 → 选方向 → 生成策略 → 重放），产出轨迹和 patch
- 评测部分用模拟 Oracle 代替（参考 `gen_test_data.py` 的模拟判定逻辑）
- reward 会因 `resolved=None` 而为 None，被排除出 advantage

### Q: LLM API 不稳定怎么办？

- 轨迹分析器无 LLM 时自动退化为确定性规则（标 `not_llm_verified`）
- Proposer 有 3 次重试 + `inspect_files` 预算（最多 4 轮）
- LLM 类别规划器失败时自动回退确定性选择
- `evolver/role-interactions/` 下有完整审计日志，可离线分析失败原因

### Q: 如何添加新的可修改类别？

在 `propose_lite10_repairs.py` 的 `CATEGORIES` 字典里加一项：

```python
"new_category": {
    "description": "描述这个类别改什么...",
    "allowed_files": ["src/minisweagent/..."],
    "constraint": "约束文本...",
    "signals": {"some_signal"},
    "failure_modes": {"some_status"},
},
```

`--selector deterministic` 会自动纳入打分；`--selector llm` 会自动加入候选菜单。

### Q: 如何只跑某个任务的某条策略？

```bash
# 只生成
python experiments/propose_lite10_repairs.py ... --instance <task> --count 1 --directions agent_loop

# 只重放已有策略
python experiments/run_repair_from_checkpoint.py ... --version strategy-001

# 只打分
python experiments/evaluate_repair_reward.py ... --version strategy-001
```

### Q: version 编号规则？

- `strategy-001`、`strategy-002`… 按选择顺序编号
- `--version-prefix cat-` 可换前缀避免与已有冲突（如 `cat-001`）
- 同一 version 已有 `strategy.json` 时自动跳过（幂等）

---

*本项目基于 mini-swe-agent v2（Princeton/Stanford SWE-bench 团队）扩展。*
