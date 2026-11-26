# mini-SWE-agent Evolver 项目说明

本项目研究一个具体问题：从 Agent 的实际执行中发现 Harness 的缺陷以后，怎样修改 Harness，并给出足以复查的执行证据？项目把 mini-SWE-agent、树状检查点、Harbor 评分和自动搜索接在一起。一个搜索的主要产物是可重新定位的 Harness 版本、它的祖先、修改理由和验证结果。训练 Evolver 权重是独立的下游流程，默认关闭。

本文对应代码提交 `b54dbd6`。第一次使用可以直接阅读第 5 节，查看别人留下的搜索结果可以从第 6 节开始。

## 1. 谁负责什么

| 对象 | 输入 | 工作与输出 |
| --- | --- | --- |
| Executor | 任务指令、执行历史、当前 Harness 配置 | 由 mini-SWE-agent 调用任务模型，执行模型选择的终端动作，将观察加入历史，最终提交任务产物 |
| Harness | Agent 源码和配置 | 决定任务指令如何呈现、工具如何调用、执行如何继续或结束。一次候选修改形成一个独立版本 |
| Evolver | 轨迹证据、Harness 源码或配置、以前的修订反馈 | 通过模型 API 发现问题、提出补丁、解释结果并修订。模型给出建议，程序负责检查和执行 |
| Checkpoint Store | Agent 状态、环境变化、分支与运行事件 | 持久化可恢复的执行起点，记录从哪个版本、哪个状态开始了哪次运行 |
| Harbor 与任务 Verifier | 任务定义、运行环境和任务产物 | 执行试验并按任务自己的规则产生 Reward。Reflector 可以解释结果，但没有权限重写任务评分 |
| Search Controller | 初始 Harness、任务划分、搜索策略和预算 | 编排探索、局部评估、修订、合并、完整验证和最终留出评估；写入恢复搜索所需的状态 |

Executor 的主循环可以理解为 ReAct 风格的“模型选择动作 → 环境执行 → 观察回到模型”。这个描述指动作和观察的循环；轨迹只记录接口实际交付的消息、动作和结果，不能据此推断模型未返回的内部推理。Evolver 位于执行循环外。两者可以使用不同提供商、模型和凭据。

## 2. 两棵树分别回答什么问题

**检查点树回答“一次执行是怎么走到这里的”。** 一个检查点有一个父检查点。从旧节点分叉时会产生新分支和新 run，原来的运行历史仍可追溯。一个 batch 表示一批实验设计，一个 branch 表示一条执行分支，一个 run 表示一次启动或续跑。它们与模型调用次数有不同的含义。显示名称可以重复，跨文件关联使用持久化 ID。

**Harness DAG 回答“一版代码是怎么改出来的”。** 节点保存源码和配置快照及其摘要，边记录父版本或合并来源。同一版本可以在许多任务上产生许多检查点。一条轨迹上的第十次模型调用，不能用来唯一确定某个 Harness 或某个恢复点。

| Store 中的位置 | 内容 | 使用场景 |
| --- | --- | --- |
| `catalog.sqlite` | 小型关系索引、分支 head 及提交协调信息 | 查询节点、关联 run、避免并发覆盖分支 |
| `checkpoints/<id>/manifest.json`、`agent.json` | 节点元数据和 Agent 恢复状态 | 查父节点、安全边界和恢复上下文 |
| `bases/`、`artifacts/` | 环境基线、内容包及描述 | 重建文件系统；多个节点可以共享底层内容 |
| `runs/<id>/events.jsonl`、`lifecycle.jsonl`、`trajectory.json` | 新增事件、生命周期和轨迹 | 看动作、观察、调用与执行顺序 |

因此备份或搬迁时应保留完整 store。仅导出一份轨迹 JSON 足以阅读过程，无法单独恢复容器文件或保证再次执行。检查点在受支持的稳定边界落盘；工具动作只完成一半、模型仍在请求中、已经终止等状态都有各自的限制。恢复前可运行 `restore-plan --verify`。具体目录、CLI 参数和分页读取方法见[树状存储与恢复手册](TREE_USAGE.md)。

## 3. 一轮完整搜索如何工作

1. **固定实验起点。** 读取初始 Harness、Executor 配置和任务清单。探索集用于找机会，验证集用于选择候选，留出集用于最后评估。协议记录模型端点、任务划分和验证器等信息，供恢复时核对。
2. **生成原始轨迹。** 在探索任务上执行当前选定的 Harness，保存任务结果与检查点。最终失败的轨迹中可能有成功步骤，最终成功的轨迹中也可能有可改进的重复操作。
3. **发现和组织证据。** Anchor 指轨迹中能用实际事件定位的现象，例如反复执行无效操作。程序核验模型所引用的轨迹和证据位置，再将可能共享机制的案例分组。另一入口允许从源码提出假设，再到轨迹中找匹配状态。具体实现见 [anchor_discovery.py](../../src/minisweagent/evolver/anchor_discovery.py)、[anchor_grouping.py](../../src/minisweagent/evolver/anchor_grouping.py) 和 [checkpoint_pool.py](../../src/minisweagent/evolver/checkpoint_pool.py)。
4. **产生候选。** Type A Proposer 根据当前父版本和证据提出配置或源码修改。候选按版本保存。执行生成的源码需要符合仓库隔离契约的启动器；可编辑源码与允许把该源码放在哪个进程执行是两个独立问题。
5. **做局部对照。** 同一案例中，父版本与候选使用可比的 Executor 和预算。若干预之前存在双方都能恢复的状态，则两支从同一个 checkpoint 独立续跑。改动若应当影响更早的公共前缀，该节点便不能作为严格对照起点。系统记录不兼容，按策略换节点或从头运行。上下文交接能帮助 Agent 了解进度，但不具备精确回放的证据强度。
6. **解释和修订。** Reflector 查看组内的有效性、目标机制是否被触发、任务分数、局部复测与正常案例。模型决策只有 KEEP 和 REVISE。KEEP 将有有效证据的候选纳入保留图，等待完整验证；REVISE 把反馈交给 Type B，后者基于上次候选继续修改。达到修订上限时，可以结束这条链。
7. **更新搜索状态。** 每个有效 KEEP 都保留，初始 Harness 也保留。REVISE 的快照和证据仍可用于还原过程。当前策略没有按活跃节点容量淘汰已 KEEP 版本。不同组的局部 Reward 来自不同状态，不能直接用它们排全局名次。
8. **合并与完整验证。** 启用 Merge 时，从符合条件的分支寻找共同祖先，三方合并代码和配置，检查双方目标行为及控制案例。合并产物也要经过评估。Full Epoch 在验证集从任务起点评估待验证候选，并独立刷新探索。周期外刷新需要观察到池过期，连续无进展的刷新有上限。搜索结束用留出任务评估选出的版本。

例如某候选修复“工具超时后永远重试”。局部检查先看同一个超时状态下它是否退出重试、正常工具调用是否退步；完整验证再看从任务最开始使用这版 Harness 时，最终有多少任务通过。局部机制修好、Reflector 给 KEEP、成为全局 best，是三件需要分别查看证据的事。

## 4. 模型配置、预算与可复现性

| 配置 | 用途 |
| --- | --- |
| `MINI_EVOLVER_MODEL`、`MINI_EVOLVER_BASE_URL` | 共同指定 Evolver 的 OpenAI-compatible 服务。显式配置优先于旧发布记录 |
| `MINI_EVOLVER_API_KEY` | Evolver 请求凭据，通过环境注入 |
| `MINI_EVOLVER_MODEL_REVISION` | 记录可获得的部署版本；供应商维护的模型别名仍可能改变实际权重 |
| `initial_harness.config` | 单独配置 Executor。示例从 `EXECUTOR_API_KEY` 读取任务模型凭据 |
| `evolver.max_model_calls`、`max_model_retries`、`request_timeout_seconds` | 控制 Evolver 调用总量、重试和超时 |
| `evolution.max_evolution_rounds`、`max_revisions_per_chain` | 控制搜索和单条修订链长度 |
| `MINI_EVOLVER_ENABLE_TRAINING` | 默认 0；设为 1 才允许权重训练、打包和发布 |

Type A、Reflector、Type B、Anchor 发现和分组共用本次搜索记录的服务。各角色仍有各自的提示、结构化字段与验证。API 需支持项目使用的 JSON 对象输出和温度参数。恢复搜索时沿用记录的模型配置；若要更换模型或端点，开启新搜索。固定端点和温度可以减少配置差异，但无法保证第三方模型逐次输出完全相同。

## 5. 从干净环境运行最小搜索

准备 Python 3.12 或更高版本、Docker、可访问的 Evolver 服务及支持工具调用的 Executor 服务。以下在仓库根目录运行。先由密钥管理器注入 `MINI_EVOLVER_API_KEY` 和 `EXECUTOR_API_KEY`，并设置自己的 `EXECUTOR_API_BASE`、`EXECUTOR_MODEL`。示例默认 Evolver 使用 DashScope；使用其他兼容服务时，在加载示例后覆盖 Evolver 的模型名和地址。

```bash
python -m pip install -e '.[harbor]'
source .env.example
python examples/evolver-api/setup.py benchmark_runs/guide-inputs \
  --executor-url "$EXECUTOR_API_BASE" --executor-model "$EXECUTOR_MODEL"
mini-evolver search benchmark_runs/guide-inputs/search.yaml benchmark_runs/guide-run
mini-evolver dag-inspect benchmark_runs/guide-run
```

生成器要求输入目录尚不存在。它生成两道探索任务、一道验证任务和一道留出任务，每道都要 Agent 写入指定文件，由独立 verifier 打分。适合确认模型、Docker、验证器和结果保存能否协同工作。初版也可能一次通过，因此跑完示例并不保证产生修订或合并。要评估实际收益，应替换任务清单并预先固定划分、预算和重复次数。

```bash
# 中断后使用原输出目录
mini-evolver search-resume benchmark_runs/guide-run
# 展开含 REVISE 等中间过程的完整版本历史
mini-evolver dag-inspect benchmark_runs/guide-run --include-history
# 浏览某个实际 checkpoint store（路径换为包含 catalog.sqlite 的目录）
mini-checkpoint tree serve --store /path/to/store --port 8765
```

## 6. 如何读一次运行

| 想回答的问题 | 从搜索输出目录的哪里开始 |
| --- | --- |
| 完成了吗？最终选了谁？留出表现如何？ | `search-report.json`，看状态、best 和 holdout |
| 用了哪个端点、任务划分和实验协议？ | `search-protocol.json` |
| 运行停在哪一轮？消耗多少？ | `search-state.json`、`search-events.jsonl`，分别看累计状态和事件顺序 |
| 具体代码、配置和父子关系呢？ | `harness-dag.json`、`versions/<id>/`，通过版本 ID 定位实际快照 |
| 某个 KEEP 或 REVISE 有什么依据？ | `jobs/<id>/round-*/` 的 `outcome.json`、`group-evaluation.json` 和相应补丁证据，再查 `role-interactions/` |
| 局部结论能否从头复现？ | `epochs/` 下的完整验证和 `holdout/` 下的最终评估；核对任务 ID、配对有效性与 verifier |
| Agent 实际执行了什么？ | `trials/`、`stores/` 及对应 run 的轨迹；合并实验另查 `merges/` |

排查顺序建议从试验有效性开始。API 超时或非法 JSON 要先查角色调用记录；恢复失败要查 checkpoint、环境基线和补丁影响范围；任务失败要查动作、观察和 verifier 结果。基础设施失败、无有效局部对照和有效执行后得到零分，应分别统计。成本也应分开看 Evolver tokens、Executor tokens、任务执行耗时及完整 rollout 数。

一次已有的 ModelFlare 小任务运行在历史报告中记录了 3 个进化轮、25 次 Evolver 调用、261238 个 Evolver tokens、134342 个 Executor tokens 和 7 次完整 rollout。该次运行经历两次 REVISE 后出现 KEEP，最终 best 状态为 ACCEPTED。这是流程可运行的案例。它使用构造任务，过程中也做过恢复处理和轮数扩展，不能单独证明对通用任务的成功率提升或检查点估计误差下降。历史报告保留当时版本的状态语义。

## 7. 从运行证据到云端训练

当前可以使用远程推理持续改进 Harness，同时让 Evolver 权重一直冻结。单轮工作流会写 `round-result.json` 及角色交互。多任务自动搜索另用 `jobs/` 和 `role-interactions/` 组织数据。现有云导出器按前一种格式查找轮次。

| 层次 | 文件或内容 | 目前可直接做什么 |
| --- | --- | --- |
| 原始交互与执行结果 | `interactions.jsonl`、`outcomes.jsonl`、`interaction-dataset.json` | 核对实际输入、输出、执行结果和数据摘要 |
| 反馈数据 | `d1.jsonl` 保存案例、补丁与配对；`d2.jsonl` 保存诊断；`d3.jsonl` 关联修订指令、实际补丁和测得的增益 | 分析哪种反馈被执行、后续是否改善。增益有正有负 |
| SFT 输入 | 带清单和划分的 train/dev JSONL，每条有 prompt、completion | 在云 GPU 上训练 LoRA |
| DPO 输入 | 按训练器契约组织的偏好文件和清单，每条有 prompt、chosen、rejected | 对同一输入下有依据的回答偏好做训练 |

这里还有一段明确的人工或后续开发工作：将新搜索的证据整理成带标签的训练器输入。一次 KEEP 不会自动生成高质量 SFT 标签，两次不同提示下产生的候选也不能直接拼成同一 prompt 的 DPO 对。构造数据时要按任务分组划分，保留证据引用，隔离 holdout，并核对配对有效性。

云端训练入口已有 SFT、DPO、LoRA、打包、评估和发布支持。使用 Qwen 27B 时应记录确切的基座标识、权重提交、数据清单和训练产物。训练结束后，部署支持结构化响应的推理服务，以新的模型 ID 启动下一次搜索。仓库默认基座及训练、打包、服务示例见[云端训练与发布](EVOLVER_CLOUD.md)。真实 GPU 训练、云部署和模型质量验收需要相应资源单独执行。

## 8. 维护入口和进一步阅读

| 修改目标 | 优先阅读 |
| --- | --- |
| Agent 决策循环、执行环境、模型适配 | `src/minisweagent/agents/`、`environments/`、`models/` |
| 树状检查点、恢复协议、Harbor 自动验证 | `src/minisweagent/mini_checkpoint/`、[存储契约](CONTRACT.md)、[Harbor 使用手册](HARBOR.md) |
| 搜索调度、候选、组内对照 | `search_controller.py`、`candidate_repair.py`、`group_evaluator.py`、`paired_runner.py` |
| 版本、合并、全任务评估 | `harness_dag.py`、`dag_merger.py`、`full_epoch.py`、`full_validator.py` |
| 模型调用与审计 | `workflow.py`、`search_model.py`、`prompts.py` |
| 导出、冻结、训练和发布 | `dataset.py`、`training_guard.py`、`cloud.py`、`training_round.py`、`cloud_cli.py` |

后五行模块位于相应的检查点或 [Evolver 源码目录](../../src/minisweagent/evolver/)。[搜索参考手册](EVOLVER_SEARCH.md)列出完整配置示例、搜索消融条件和集成测试命令。确定性 HTTP 模型测试用于检查协议，真实 Docker/Harbor 测试用于检查环境与评分，真实模型试验用于观察任务效果；引用结果时应说明运行的是哪一层。
