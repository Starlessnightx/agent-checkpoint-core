# 在线 GRPO Agent 修复训练

## 模块边界

```text
RepairPolicy.sample              在线生成同任务的 G 个修复策略
        ↓
RepairEnvironment.rollout       复制代码、实施修复、从 checkpoint 重放
        ↓
RewardFunction.score            独立 Oracle 和奖励计算
        ↓
group_relative_advantages       同一任务组内标准化
        ↓
RepairPolicy.update             使用 advantage 更新策略模型
```

训练器只依赖三个抽象接口：`RepairPolicy`、`RepairEnvironment` 和
`RewardFunction`。替换奖励不需要修改采样或训练代码；替换模型或执行环境也不需要修改奖励。

## 奖励

```text
节点未完全修复：0
节点修复、任务未完成：0.5 - step_cost
节点修复、任务完成：1.0 - step_cost

step_cost = max_step_penalty * min(steps / max_steps, 1)
```

默认 `max_step_penalty=0.1`。它不是“节点占多少权重”的经验猜测，而是一个严格小于
0.5 的同级排序项，因此不会颠倒三个语义等级。可通过注入另一个 `RewardFunction`
完全替换。

节点完全修复要求：到达原语义阶段、所有成功后置条件成立、所有原错误条件均未出现。
检查通过注册表执行，不运行模型生成的任意代码。

## 对接真实模型

1. 实现 `RepairPolicy.sample`，用当前模型为同一任务生成 G 个不同修复策略。
2. 实现 `RepairEnvironment.rollout`，在独立代码副本中让编码 Agent 实施策略，并从
   `checkpoint_path` 重放到完成、失败或 `max_steps`。
3. 将轨迹事件、最终状态和测试结果写入 `RolloutResult`。
4. 实现 `RepairPolicy.update`，把每个 sample 的 token log-prob 与 advantage 送入更新。
   `torch_grpo.clipped_grpo_loss` 提供了可复用的 clipped GRPO 目标。

在线样本会写入 `training_runs/online_samples.jsonl`，包含策略、完整 rollout、奖励分项和
组内 advantage，便于复现与审计。

## 面向对象扩展接口

这里的“接口”指 Python 抽象基类，作用等同于 Java interface，不要求 HTTP 服务。

自定义实现只需要继承并重写：

```python
class LocalPolicy(RepairPolicy):
    def sample(self, task, count): ...
    def update(self, samples): ...

class CheckpointEnvironment(RepairEnvironment):
    def rollout(self, task, strategy): ...

class RepairReward(RewardFunction):
    def score(self, task, rollout): ...
```

训练器完全不知道这些实现的内部逻辑。CLI 使用 `package.module:ClassName` 动态加载实现类，
并验证它们是否继承正确的抽象基类。参考骨架见 `example_extensions.py`。

```powershell
agent-repair-grpo `
  --task tasks\case-001.json `
  --policy-class my_training:LocalPolicy `
  --policy-kwargs '{"model_path":"D:\models\repair-policy"}' `
  --environment-class my_training:CheckpointEnvironment `
  --environment-kwargs '{"workspace_root":"D:\repair-runs"}' `
  --reward-class my_training:RepairReward `
  --reward-kwargs '{"max_step_penalty":0.1}' `
  --group-size 8 --epochs 3 `
  --output-dir training_runs\experiment-001
```

`adapters.py` 中的 HTTP/子进程实现只是可选适配器，不是主框架所需依赖。
