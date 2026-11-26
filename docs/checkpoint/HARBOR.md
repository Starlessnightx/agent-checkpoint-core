# Harbor 自动评估与树状检查点

新增入口：`mini-checkpoint tree harbor`，或
`python -m minisweagent.mini_checkpoint.cli tree harbor`。
它调用真实 Harbor `Trial.create()` / `Trial.run()`，不自行解释评分，也不替换任务测试。
Harbor 负责环境生命周期、产物收集、verifier 超时/隔离、reward 解析与 result.json。
本地适配器负责执行期间保存检查点、完整轨迹和最终 evaluation 关联。

## 安装与使用

Harbor 为可选依赖。当前接入针对已测试的 Harbor 0.20.x、Python 3.12+、本机 Linux
Docker 容器。`pip install -e '.[harbor]'`；未安装 Harbor 时，原有 mini/检查点功能可独立使用。

从头执行：

```bash
PYTHONPATH=src python -m minisweagent.mini_checkpoint.cli tree harbor \
  --task /absolute/path/dna-storage-codec \
  --config /absolute/path/config.yaml \
  --store .checkpoints/rsi \
  --output benchmark_runs/harbor/new-trial --prompt-key
```

`--task` 是包含 instruction.md、task.toml、environment/、tests/ 的 Harbor 任务目录，
不是 instruction.md 文件本身。`--config` 使用原 model/agent/environment 三段配置。
模型密钥只通过宿主进程环境或 `--prompt-key` 输入，不写入配置或传给任务/评分容器。
配置应明确声明 `--cpus=...` 和 `--memory=...`，上限不得超过任务约定。
任务禁止网络时，配置还必须包含 `--network=none`；不支持的网络策略会拒绝执行。

从检查点续跑，再自动评分：

```bash
PYTHONPATH=src python -m minisweagent.mini_checkpoint.cli tree harbor \
  --task /absolute/path/dna-storage-codec \
  --store .checkpoints/rsi --checkpoint CHECKPOINT_ID \
  --output benchmark_runs/harbor/continued-trial --prompt-key
```

续跑创建新 batch/branch/run，不回退旧 head。任务说明必须与检查点一致。运行代码、
模板、模型或参数存在差异时，沿用现有 revision + 精确 intervention 检查，使用
`--intervention ID` 显式提供记录；不会自动放行代码版本漂移。
异常尾部默认拒绝，需要明确采用 `--tail-policy discard-in-isolated-clone` 才在新容器中丢弃尾部。

已有终点只补评分，不调用模型：

```bash
PYTHONPATH=src python -m minisweagent.mini_checkpoint.cli tree harbor \
  --task /absolute/path/dna-storage-codec \
  --store .checkpoints/rsi --checkpoint TERMINAL_CHECKPOINT_ID \
  --verify-only --output benchmark_runs/harbor/regrade-trial
```

`--verify-only` 可恢复文件系统进行评估，不把 terminal 节点改成可继续查询的 Agent 状态。
重复评分产生不同 evaluation，不覆盖旧评分，也不修改节点或 branch head。
每次 output 必须是新目录，防止复用旧 reward。

## 自动流程

1. Harbor 按原 task.toml 建立任务环境。
2. 自定义 `CheckpointHarborAgent` 启动独立宿主子进程。新运行采用 Harbor 实际任务镜像，
   并接收初始 /app 文件；续跑使用检查点固定镜像和已校验文件层。
   给基础镜像增加 `mini-checkpoint-base:<sha256>` 保留标签，避免 Harbor 结束时删除临时
   构建镜像导致后续检查点无法恢复；身份记录在 agent/retained-base.json。该标签不自动删除。
3. mini 在独立、无挂载 Docker 中执行，按安全边界保存检查点与原始完整轨迹。
   这样无需放宽原先对 PID 1、挂载、进程静止状态的恢复限制。
4. Agent 提交后，将 task.toml 声明的目录或文件交还 Harbor。任务本身决定共享或独立 verifier 环境；
   Science 任务使用独立、无网络 verifier 容器。隐藏 tests 不加入模型上下文。
5. Harbor 完成 verifier，保存 reward、stdout 和 result.json，清理自己的环境。
6. 适配器从 Harbor 的真实结果登记 evaluation，关联 run、checkpoint、verifier digest
   和结果证据。任务/测试文件摘要前后核对，发现变化则标记失败。

只恢复评估不需要加载模型或 API key。执行失败、评分器异常和 reward 0 分别保留，
不把它们混成同一种“未通过”。`status=completed` 表示评估流程完成；任务是否通过看
`score.rewards`。CLI 非零退出表示流程错误；reward 0 是有效评分，CLI 仍正常退出。

## 产物

```
trial/
  config.json / lock.json / result.json
  agent/trajectory.json                  # 执行模式的完整 mini 轨迹
  agent/checkpoint-result.json           # 新 run / branch / checkpoint 与产物交接记录
  agent/checkpoint-worker.log
  artifacts/app/                         # Harbor 收集的真实工作区
  verifier/test-stdout.txt
  verifier/reward.txt                    # 或 reward.json，遵循原任务
  verifier/ctrf.json                     # 原任务提供时保留
  checkpoint-evaluation.json             # evaluation ID、评分、摘要、版本与来源
```

SQLite 的 evaluations 表保留独立记录，result.json 作为不可变 evidence artifact 保存。
本地产物目录仍保留 verifier 全部日志。恢复校验、产物导出、任务说明不一致等错误会使
Harbor 记录异常，不会生成伪造的通过分数。

## 当前范围与测试

支持本机 Docker、单步 Linux 任务，以及原 task.toml 声明的 `/app/`、`/root/results/`
下的文件或目录产物。路径经过校验，按原绝对路径交给 Harbor；不修改任务声明。
检查点扫描配额至少 4 GiB，任务明确声明更大的 storage_mb 时按其存储预算设置。
多服务 compose、GPU、多步骤、MCP/注入 skills、自定义任务环境变量、
allowlist 等未实现策略明确拒绝。其他产物根目录或服务状态的交接
尚未支持。Harbor 0.20 的实际容器识别使用其 compose 方法，升级 Harbor 应重新验证兼容性。
此入口与 Harbor 内置的未修改版 mini-swe-agent 不同；直接选内置 mini 不会自动拥有本项目的检查点。
执行自动登记 evaluation 应使用上述入口，而不是单独实例化 Agent 后省略外层 Trial 结果处理。

真实 Harbor/Docker 集成测试位于 tests/agents/test_harbor_checkpoint.py：脚本模型完成任务、
执行期间保存检查点、Harbor 自动得到 reward 1；从终点无模型调用重新评分仍为 1；
独立改变测试任务评分器后得到 reward 0，新 evaluation 保留原历史。
该测试任务专用于接入验证，不修改 Science 测试。
从其第 1 次调用检查点在另一 Harbor trial 中续跑也已验证：新增 1 次调用后自动得到
reward 1，保存新的终点。完整回归 66 项通过；加入该续跑断言后的 Harbor 专项 2 项通过，
旧 joined 接口另有 4 项通过、6 项 Docker 专项跳过。真实证据副本及日志保存于
`benchmark_runs/harbor-checkpoint-validation/integration-evidence/` 和 integration-report.json。

Science 三条轨迹也已通过 Harbor 实际补评，均无新模型调用。结果见
`benchmark_runs/harbor-checkpoint-validation/summary.json`，三份 trial 原始文件分别在
original/、first/、second/。现有 Science 原测试和 task.toml 在评分期间保持不变。

旧流程是在独立验证脚本中启动原 Docker verifier；部分脚本在 Agent 后自动串联它，
但没有纳入 Harbor Trial。后两次续跑验证未触发 verifier。现在改用这个统一入口后，
正常执行/续跑结束会自动进入 Harbor 评估，无需再手动运行测试命令。

参考：[Harbor 自定义 Agent 接口](https://github.com/harbor-framework/harbor/blob/main/src/harbor/agents/base.py)、
[Harbor Trial 生命周期](https://github.com/harbor-framework/harbor/blob/main/src/harbor/trial/single_step.py)。
