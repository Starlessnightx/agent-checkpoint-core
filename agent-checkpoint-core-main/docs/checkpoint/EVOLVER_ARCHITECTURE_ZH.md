# Harness Evolver 技术架构、轮次与数据协议（中文总说明）

> 审查基线：main / d60d31b75193929650b3f508d3e8972a4843bf21（2026-11-26）。**本文描述的是这份源码已具备的行为**；尚未实现的部分单列于第 12 节，不把设计建议写成已完成能力。
>
> 阅读路径：本文（全局总览）→ [EVOLVER_SEARCH.md](EVOLVER_SEARCH.md)（配置与命令）→ [EVOLVER_RESEARCH.md](EVOLVER_RESEARCH.md)（反事实比较）→ [HARBOR.md](HARBOR.md)、[TREE_USAGE.md](TREE_USAGE.md)（底层执行/存储）→ [EVOLVER_CLOUD.md](EVOLVER_CLOUD.md)（旧数据导出和模型训练）。

## 1. 要解决的研究问题

系统希望让 **固定的 Evolver LLM 自动发现和修改 Harness**，并利用 Harbor 真实执行、Checkpoint 局部重跑和独立验证证明改动的效果。被优化对象是 Harness（Agent loop、模型/工具/环境配置、可允许的源码），而不是任务的标准答案。

三个不同对象不能混淆：

- **Evolver**：提出机会和源码/配置修改的 LLM；当前三个角色复用同一固定模型端点，使用不同 System Prompt。
- **Executor**：被评估 Harness 实际用来完成任务的 Agent 模型，来自初始 Harness 配置；需要在父/候选比较时保持可比。
- **Harness**：源码与配置的不可变组合；每个改变产生内容寻址版本，可产生 DAG 分支。

**当前版本没有在 search 内更新 Evolver 权重**。模型训练的 outer loop、Harness 搜索、单案例的旧 run 流程是不同的系统层次。

## 2. 总体流程图

~~~text
任务清单（Exploration / Validation / Holdout）
               │
      SearchController 初始化
               │
      Full Epoch 0：H0 完整执行探索任务
               │
       轨迹、Verifier、Checkpoint Pool
               │
    ┌──────────┴──────────────┐
    │                         │
 Anchor-first              Candidate-first
 LLM 发现 Anchor           阅读源码及任务 Reward
 跨任务机制 Grouping       提出假设并匹配 Anchor
    └──────────┬──────────────┘
          ProposalJob + CheckpointGroup
               │
       Type A Proposer → Patch P1
               │
     创建内容寻址 Harness H1
               │
  Parent/H1 Paired Group Evaluation
  ├─ Exact Checkpoint（可比较则使用）
  └─ Fresh pair（按规则回退）
               │
     Local Effect + Cost + Regression
               │
            Reflector
          /          \
        KEEP        REVISE
         │             │
    PENDING_FULL   Type B 对 H1 修订为 H2
         │             └─ 再次成对评估
         └─────────┬─────────
               Harness DAG
          分叉 / Merge / Prune
                   │
        周期性或特殊事件触发 Full Epoch
                   │
     Validation Fresh pair → Gate → Best
                   │
       Exploration Pool 用 Best 刷新
                   │
              下一轮搜索
                   │
        Final pending + Holdout
                   │
             search-report.json
~~~

## 3. 五种不同的“轮次”

| 术语 | 实际含义 | 默认约束 |
| --- | --- | --- |
| Evolver model call | 一次模型 API 请求，例如 Anchor、Grouping、Type A、Reflector、Type B，含额外文件探查和 JSON 修复 | max_model_calls=300 |
| ProposalJob | 一条改进假设 + 一组 Anchor/Checkpoint Case + 一个父 Harness 的独立提案任务 | max_proposals_per_epoch=6 |
| Revision chain / index | 第 0 轮 Type A，随后 REVISE 调用 Type B 改当前候选；并非从 H0 重新开始 | max_revisions_per_chain=3，故最多 1+3 次提案 |
| Evolution round | commit_round 收据中 GroupEvaluation=VALID 且 candidate_version_id 不重复的候选版本数；Merge 也可能计入 | max_evolution_rounds=30 |
| Full Epoch | 固定 Validation 集完整配对评估待验收 Harness，再按条件以 Best 重跑 Exploration 形成新 Pool | every_evolution_rounds=5 |

**“每 5 轮跑完整版本”**是每累计 5 个有有效 GroupEvaluation 的不重复候选轮次触发 Full Epoch，并非每 5 次模型请求，也非每 5 个 Checkpoint。无效候选不按模型调用数进入演化计数；一个 Job 可能贡献多个有效 Revision 候选。

这里的 Full Epoch 与将来 Qwen SFT/GRPO 的 training epoch 毫无对应关系。

## 4. 初始化与搜索的完整时间线

### 4.1 初始化（Epoch 0）

1. 读取 search.yaml、初始 Harness 源码和配置，以及 task manifest。
2. task manifest 必须给 exploration、validation、holdout 各提供至少一个任务；ID 唯一、任务定义 digest 不跨 split 重复。
3. 源码、配置分别计算摘要，注册 H0，置为 ACCEPTED/Best。
4. search-protocol.json 固定 Evolver Endpoint、代码/运行时标识、任务/verifier digest、实验配置。恢复时重新验证，禁止在同一实验中静默更换。
5. Full Epoch 0 对 H0 在 Exploration 上完整执行，保留每任务的 trajectory、score、metrics、checkpoint_id 和实际 Checkpoint Store，生成 checkpoint-pool.json。

### 4.2 Anchor-first

- trajectory.py 解析工具调用、工具观察、路径和错误。
- anchor_discovery.py 默认每 15 个 Step 向 LLM 发送窗口摘要；每任务最多 6 个 Anchor，包括成功任务中的效率问题。
- Anchor 记录观察 Step、干预 Step、假设机制、目标 Harness 组件、预期收益、证据引用、置信度。模型只能建议真实 Step，不能编造 Checkpoint ID。
- anchor_grouping.py 让 LLM 按潜在共同 Harness 机制把跨任务 Anchor 分组，默认每 Epoch 最多 8 组。

### 4.3 Candidate-first

- source_context() 提供 src/minisweagent 内的源码文件清单，和 agents/default.py、environments/docker.py、models/litellm_model.py、mini_checkpoint/harbor_worker.py、mini_checkpoint/agent_adapter.py 的前 8,500 字符摘录。
- Source Discovery 还收到各 Exploration 任务 Reward；默认最多提出 4 个优化机会，再用 Anchor Matching 关联已发现的 Anchor。
- 无匹配 Anchor 或少于 min_distinct_tasks 的组可以变成 fresh_required 的 ProposalJob。
- 两种发现路径的 Job 交错选择，默认最多 6 个/epoch。**目前没有充分的跨 Epoch DAG 经验检索或自主父节点 Bandit 策略**。

### 4.4 ProposalJob / CheckpointGroup

- Job 固定 source_harness_id、hypothesis、target_component、expected_effect、objective_metrics 和 evaluation_plan。
- Group 固定机制假设与 Case 集合；Case 含真实 task/verifier digest、轨迹 hash、来源 Harness、source_checkpoint_id、干预 step、候选祖先 Checkpoint、恢复模式。
- target 是原问题任务；transfer 是其他任务；control 用于正常行为的回归检查。
- 默认每组最多 5 个 Case，至少 2 个有效不同任务、有效 Case 比例至少 0.6；无 grouping 消融时允许单目标。
- **限制**：LLM 输出的 controls 字段仅存入 provenance，请勿声称程序已经照模型建议选择所有 Control。当前代码主要寻找其他成功 Exploration 任务做 Control。

### 4.5 Type A / Type B 修订

Type A 的上下文包括 Job、Group、父 Harness 源码摘要/配置及 Case 在干预前后的事件窗口。可先向模型请求 inspect_files，最多 6 个文件、每个前 20,000 字符。支持 observation_template、timeout_recovery 和 source_patch（三种 hook 的约束不相同）。源码 Patch 是 src/minisweagent 内的 Git unified diff，必须在隔离环境中验证和运行。

生成的提案先校验结构、应用补丁、准备可执行源码/配置快照；若失败，可调用 Type B 做有界的技术性 Repair，但不得把无效补丁等价于成功修订。

通过预检后进行 Group Paired Evaluation；仅当 GroupEvaluation.validity=VALID 才调用 Reflector：

- KEEP：停止该修订链，把候选放进 PENDING_FULL 等待 Full Epoch；**KEEP 不是完整验收**。
- REVISE：输出证据引用和具体 revision_instruction；Type B 以上一候选为父版本再产生下一候选 H2，继续配对比较。
- INCONCLUSIVE 或 Reflector 异常：留下证据，不伪造 KEEP/REVISE。
- 每条链最多 1 次 Type A + 3 次 Type B 修订，且可能被整体演化预算、Full Epoch 触发或模型额度提前打断。

## 5. Checkpoint 匹配、回退和因果证据

checkpoint_pool.match() 首先校验 Anchor 确实属于当前任务、轨迹 hash 和来源 Harness，且读取的轨迹确属当前源 Run。来源 Checkpoint 必须是原运行的真实祖先，满足 can_continue_recorded_dependencies、resume_phase=next_query，模型调用计数必须严格早于干预 Step。默认最多选 3 个候选祖先节点。

Paired Evaluation 要求父 Harness 和候选 Harness 对同任务、同 verifier、同 Executor/预算，在可比较的相同恢复起点独立执行。Checkpoint 不兼容时按策略尝试其他合法节点或 Fresh Pair；前缀不兼容的 workspace-context handoff **不能标成 Exact Paired Evidence**。Fresh Pair 证明全任务对照结果，但与“复用同一因果干预状态”的局部证据不同。

区分如下信号：

1. **Patch applied**：源码/配置修改成功。
2. **Candidate runtime loaded**：候选代码被真实加载。
3. **Target hook activated**：目标行为被触发，有事件证据。
4. **Local mechanism**：target_retest、超时重试等指示局部改善/恶化/未知。
5. **Task reward**：由独立 Harbor Verifier 判定任务是否成功。
6. **Regression**：原本正常的行为是否被破坏，以及该判断是否有足够证据。

GroupEvaluation 的 VALID 是**有效可比性门槛**，不等于该 Patch 真正有收益；activated_case_ids 与 valid_case_ids 应分别统计。

## 6. Full Epoch：触发机制和验收规则

默认每 5 个有效 Evolution Round 进入一次周期性 Full Epoch。其他触发：

- 满足高价值合并条件并 KEEP，可把计数提高到周期阈值提前触发。
- Checkpoint Pool 过期：Best 来源变化、可用完整 Exploration 轨迹不足、实际 Checkpoint 不兼容率超过阈值（默认 0.5）；连续无进展刷新默认限制为 1 次，避免无限循环。
- 结束后 final_pending 分批处理尚未完整验证的候选。
- 主搜索结束会将最初 H0 与最终 Best 在 Holdout 任务上做单次 Fresh 对照。

**一次 Full Epoch**：

1. 持久化本次 schedule：Baseline（当前 Best）、starting_round 和最多 3 个 pending 候选。
2. 每个候选独立与 Baseline 在所有 Validation 任务做 Fresh Pair，默认每任务重复 3 次。
3. full_validator.summarize 先按任务平均重复 Reward 差，再跨任务均值；记录 cost_delta、gains、regressions 和 VALID/INCONCLUSIVE。
4. release_gate 的默认成功条件是存在任务收益且无任务退步；若配置 cost_metric，还可接受所有任务 Reward 持平但该成本降低、且无回归的版本。
5. 在通过 gate 的候选中按 reward_delta、指定成本目标等选 Best；没有通过者保留原 Best。
6. 按触发条件重跑 Best 的 Exploration，刷新 Pool 和任务轨迹，进入下一 Epoch；final_pending 通常不刷新。

若 Validation 有 T 个任务、一次考虑 C 个候选、每任务重复 K 次，Fresh paired trial 约需 **2×T×C×K** 次，还未计 Exploration 刷新及 Holdout。目前没有通用跨候选的 Baseline 缓存保证。

## 7. Harness DAG：版本、分叉、合并、剪枝

**内容寻址**：H 的 ID 来自完整 source_hash 与 config_hash 的规范摘要；保存不可变源码/配置快照，source_parent_id、merged_from_ids、patch_ids，以及 local/full_evaluation_refs。相同代码/配置的重复候选复用同一版本 ID。Harness DAG 与任务执行的 Checkpoint Tree 是两种不同图。

版本状态：CANDIDATE（新产生）、PENDING_FULL（Reflector KEEP、待验收）、GLOBALLY_VERIFIED（有完整有效评估）、ACCEPTED（当前或过去曾被接受）、ARCHIVED（逻辑退役）；Schema 也允许 LOCALLY_VERIFIED/REJECTED，但不能根据名称推断每种状态都已经具有完整转换路径。

**默认搜索父节点**：当前 Best；沿 REVISE 形成 H0→H1→H2。dag.extra_frontier_parents 默认 0，设置正数才额外扩展其他活跃且有局部证据的父版本；当前实现会重新完整执行额外分支的 Exploration。

**Merge**：只对非祖先—后代、存在共同祖先且有局部评估的活跃分支尝试；文件使用 Git 三方合并，配置递归三方合并。默认每 Epoch 最多尝试 2 次，冲突默认跳过（merge_repair_attempts=0，可另行启用 Type B 修复）。合并后将两分支 target/control Case 联合验证，要求既往有效的局部改善/成本目标不丢失、不出现已知回归，并重新经 Reflector 判断。**源码可合并不等于行为有效**。

**逻辑剪枝**：默认 Best + 其他活跃节点共最多 6 个。优先考虑全局验证/接受状态、在完全相同 Cohort 内的可比局部成绩、不同 hook+mechanism 改进方向和叶节点。非保留节点 active=false；源码、DAG 边和证据仍保存。此处无物理删除，不能把归档误称为 Checkpoint 数据 GC。

## 8. Evolver 角色、真实 Prompt 上下文及限制

当前一个模型端点承担不同角色，workflow.messages() 每次构造两条消息：System Role Prompt 和 User JSON Context；temperature=0，response_format=json_object。调用完成后 SearchModel 记录 messages、raw_response、parsed_response、usage、prompt_version、context_hash 和可恢复收据。**这不是三个角色共享一段不断增长的聊天历史**。

| 角色/阶段 | 当次实际看到的内容 | 主要限制 |
| --- | --- | --- |
| Anchor Discovery | 每 15 个 Step 的工具命令、观察、读写文件、错误、任务 outcome 与 metrics | 无完整任务指令及跨窗口全局摘要 |
| Consolidation | 本任务 Anchor 列表 | 主要去重、选优 |
| Grouping | 全部 Anchor 的结构化记录 | 无原始轨迹反例 |
| Source Discovery | 源码目录/关键文件摘录、任务 Reward | 无历史 DAG 改进记忆 |
| Anchor Matching | 一个源码改进机会 + Anchor 列表 | 只可引用输入 ID |
| Type A | Job、Group、父源码/配置、每 Case 干预附近约 5 个事件 | 不自动提供完整轨迹与任务说明 |
| Reflector | Patch descriptor、每 Case 机制/回归/Reward、task/cost delta、受限 evidence_index | 不完整包含 Patch Diff 与全部轨迹 |
| Type B | 当前候选源码与配置、上一版 Patch、上轮 Reflection、局部聚合指标、被引用证据 | 不完整重放整个历史 DAG |
| Merge Repair | 冲突文本、两分支源码/配置、Patch 描述 | 配置启用时才进行 |

Prompts 来源：prompts.py、anchor_discovery.py、anchor_grouping.py 和 search_controller.py。Type A 提出最小可实现的通用改动；Reflector 只能 KEEP 或 REVISE 且必须引用给定证据 ID；Type B 只能实施具体修订，不重新自主探索。

## 9. 评价指标和 Reward 的边界

Harbor 的 reward 是**原始任务 verifier 的分数**，不由 Evolver 决定。GroupEvaluation 对每一有效 Case 计算 candidate.reward−parent.reward，并记录机制激活、局部重测、成本差（continuation_calls、tokens、cost、task_seconds）和回归；task_deltas 在每任务内聚合。FullEvaluation 汇总各任务重复执行的平均收益，产生 release_gate。

**目前没有 GRPO 的标量 RewardBuilder，也没有 GRPOTrainer**。不能把之前讨论的“task_gain + 0.4×local_gain + 0.1×cost − 0.5×regression”写作既有代码：它只是待实证检验的候选奖励设计。基础设施故障或 INCONCLUSIVE 不等价于 Reward=0，未知局部激活不能写作已触发。

研究时分别报告 task success、activation rate、valid paired rate、local-to-full agreement、cost metrics 和无效样本率；不要用单一的 task reward 掩盖局部修复。

## 10. 旧单案例流程、新 search 和训练接口

**旧 run / experiment**：mini-evolver run、experiment 主要围绕一个来源轨迹、单案例或固定案例清单，生成 round-result.json、role-interactions.json、paired-result.json、effect-profile.json、完整验证等。cloud export/export-feedback 主要扫描上述旧记录，只**导出交互与验证证据**，并不自动把任意历史转成合法 SFT/DPO 标签。

**新 search**：主控制器使用 role-interactions/、jobs/、merges/、epochs/ 和 harness-dag.json，支持多任务 Discovery 与持续 DAG 搜索；当前 dataset.py 未将这些新格式自动转成训练集。

**当前 cloud.train**：读取已经准备好的 train.jsonl、dev.jsonl、dataset.json（SFT prompt/completion）或 preferences-train.jsonl、preferences-dev.jsonl、feedback-dataset.json（DPO prompt/chosen/rejected），采用 TRL/PEFT；不是 search 自动训练。默认模型标识 Qwen/Qwen3.5-27B 是配置值，并不说明本地 27B 权重已经连接。

**未来 GRPO 接口建议（未实现）**：独立建立 Decision Index，链接「当次真实 Prompt → 实际输出 → parent/candidate Harness → Checkpoint Group Evaluation → Full Epoch」。分别记录奖励分量、可信度/无效原因、Prompt hash、任务 split、模型版本与证据引用。允许先存每组单候选作为资料，但标记 not_train_ready；真正的 GRPO 权重更新必须从本地当前策略对**相同 Prompt**采样多个完成项并完成相同协议下的验证，不能拿不同轮次 H1/H2/H3 的输出直接冒充同 Prompt 组。当前没有本地模型时只开发数据索引/Reward 接口，别修改现有搜索与训练权重。

## 11. 运行、配置与证据路径

示例任务清单（路径相对清单文件）：

~~~yaml
exploration:
  - {task_id: exp-a, task: tasks/exp-a}
  - {task_id: exp-b, task: tasks/exp-b}
validation:
  - {task_id: val-a, task: tasks/val-a}
holdout:
  - {task_id: test-a, task: tasks/test-a}
~~~

示例搜索配置（路径相对 search.yaml；默认值来自 search_controller.py）：

~~~yaml
initial_harness:
  source: /absolute/path/to/mini-swe-agent
  config: initial-harness.yaml
task_manifest: tasks.yaml
evolver: {max_model_calls: 300, max_model_retries: 3}
discovery:
  llm_anchors: true
  source_driven: true
  grouping: true
  stage_max_steps: 15
  max_anchors_per_task: 6
  max_groups_per_epoch: 8
  min_distinct_tasks: 2
  max_tasks_per_group: 5
checkpoint:
  max_cases_per_group: 5
  min_valid_cases: 2
  min_valid_fraction: 0.6
  max_restore_attempts: 3
  prefer_exact: true
  allow_fresh_fallback: true
  include_controls: true
evolution:
  max_evolution_rounds: 30
  max_revisions_per_chain: 3
  max_proposals_per_epoch: 6
  max_active_versions: 6
full_epoch:
  every_evolution_rounds: 5
  max_candidates_to_validate: 3
  validation_repeats: 3
  refresh_checkpoint_pool: true
  trigger_on_checkpoint_pool_staleness: true
  max_checkpoint_incompatibility_rate: 0.5
  max_stalled_refreshes: 1
dag:
  branching: true
  extra_frontier_parents: 0
  merge: true
  max_merge_attempts_per_epoch: 2
  merge_repair_attempts: 0
  logical_pruning: true
~~~

环境变量：MINI_EVOLVER_MODEL、MINI_EVOLVER_BASE_URL、MINI_EVOLVER_API_KEY（如有认证）；若 MINI_EVOLVER_RELEASE 已设置，模型端点会优先采用 release 中的 endpoint；可配置 MINI_EVOLVER_MODEL_REVISION 记录部署修订。Executor 密钥从 Harness 配置支持的环境变量引用而非直接写入 YAML。自动源码 Patch 需满足独立的隔离 Launcher 契约。

~~~bash
pip install -e '.[harbor]'
mini-evolver search search.yaml runs/search-001
mini-evolver search-resume runs/search-001
mini-evolver dag-inspect runs/search-001
mini-evolver search-study search.yaml runs/study-001
~~~

搜索目录主要内容：

~~~text
runs/search-001/
  search-protocol.json       # 固定搜索协议
  search-state.json          # epoch/round/best/pending/budget
  search-events.jsonl        # 过程事件/故障
  harness-dag.json           # Harness 版本与边
  versions/<id>/             # 源码与配置快照
  role-interactions/*.json   # 真正发送的消息和模型响应
  epochs/<n>/               # schedule、checkpoint-pool、anchors、full-evaluation
  jobs/<job_id>/            # proposal-job、checkpoint-group
    round-<index>/          # outcome、patch-evidence、group-evaluation
  merges/<id>/              # 合并和联合评估
  completed-rounds/         # 幂等收据
  trials/                   # 任务执行评估/恢复记录
  stores/                   # 每任务 Checkpoint Repository
  holdout/                  # 初始 H0 与最终 Best 对照
  search-report.json        # 搜索结束汇总
~~~

仅在实际执行相应动作后才有全部文件。search-study 包含 full_only、checkpoint_guided、no_grouping、no_merge、rule_anchor 五种条件，使用固定协议比较最终 Holdout、模型与 Executor Token、wall time 和完整重跑次数。不同条件可能在不同位置触达相同预算上限，解释时必须报告实际用量。

## 12. 已实现、尚需验证和尚未实现

| 项目 | 状态 | 注意 |
| --- | --- | --- |
| 固定端点调用与审计 | 已实现 | 端点可配置，但当前版本不更新 Evolver 权重 |
| Anchor-first + Source-driven | 已实现 | 无完整全轨迹全局推理 |
| 多任务 Checkpoint Group | 已实现 | Control 选择尚不充分 |
| 父/候选独立 Paired Evaluation | 已实现 | Exact、Fresh、Inconclusive 分开统计 |
| Reflector KEEP/REVISE、Type B 连续修订 | 已实现 | 评估有效不等于 Patch 有效 |
| Full Epoch、独立 Holdout | 已实现 | 真实 E2E 结果仍需更多实验 |
| 内容寻址 DAG + Merge + 逻辑剪枝 | 已实现 | 默认接近 Best-first |
| 旧单案例 export/export-feedback | 已实现 | 不是新 search 的直接训练数据管线 |
| 新 search 到 GRPO 的决策索引、标量 Reward | **未实现** | 建议优先补 |
| GRPOTrainer、在线多候选、模型权重更新 | **未实现** | 当前没有本地模型，不应伪称可训练 |
| 完整 DAG 的智能父节点调度 | **未实现** | 配置可探索额外父节点，非 learned policy |

验证情况：main 上对应 commit 的 GitHub Actions 全量 Pytest **614 passed、20 failed、9 errors、27 skipped**；若干失败与既有 CLI、Singularity 和测试文件环境相关，不能归咎于全部新功能；但真实 Harbor Search 集成测试在该 CI 环境中被跳过，因此不能声称真正完成全端到端研究验证。文档构建通过。详情需查看对应工作流和实际 E2E 运行记录。

## 13. 常见问题与排错

| 现象 | 先检查 |
| --- | --- |
| Full Epoch 0 后没有候选 | epochs/0/checkpoint-pool.json、anchors.json、role-interactions/ |
| Group 总是 INCONCLUSIVE | min_valid_cases、Checkpoint 来源/兼容性、Group target、valid_fraction |
| KEEP 后 Best 没变 | pending_full_ids、epochs/<n>/*/full-evaluation.json release_gate |
| 一直 Fresh、很少 Exact | source_checkpoint_id、restore_mode、改变前缀和源码兼容条件 |
| DAG Merge 很少发生 | 活跃非祖先分支是否足够、局部收益、merge_attempts 上限 |
| Prune 后版本“消失” | harness-dag.json 的 active/status；不会删除历史源码 |
| Resume 不工作 | search-protocol 的模型端点/运行时/任务/verifier digest 是否一致 |
| 有 Reward 但无法训练 GRPO | 尚未实现同 Prompt 多候选、Reward 索引和 Trainer |
| 局部改善未反映到 Task Score | 原任务 verifier 仍可能失败；分别报告机制改善与完整成功 |

## 14. 建议的下一步开发（不是当前实现）

1. **跨文件 Decision ID**：给模型请求、Patch、candidate_version、Group Evaluation、Full Evaluation 建立不靠文本猜测的稳定关联。
2. **训练证据管线**：Evidence Indexer + 分量 RewardBuilder + 分割/泄漏检查 + 可容纳单候选的 GRPO Evidence schema；当前不接 GRPOTrainer。
3. **上下文质量**：给 Anchor 与 Type A 提供任务目标/全局轨迹摘要；Reflector 加重要 Diff、真实 H0/H1 行为变化；相关 Control 真正进入评估。
4. **DAG 研究策略**：让父节点选择考虑改进方向与历史证据，限制额外父节点的完整 Exploration 成本。
5. **科学评估**：任务级拆分、独立真实 Harbor E2E、cost-matched 消融、局部—全局收益一致性、GRPO Reward 的区分度与变异性。

**一句话总结**：当前是“固定 Evolver 端点驱动的、可恢复且有证据审计的 Harness 版本搜索”，还不是“Evolver 权重与 Harness 共同训练的 GRPO 闭环”。
