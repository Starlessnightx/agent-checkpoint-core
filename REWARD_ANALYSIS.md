# Reward 分析(2026-12-05 更新)

## 当前状态

奖励公式不变(base 0 / 0.5 / 1.0,`step_cost = max_step_penalty(0.1) × min(steps/max_steps,1)`,且 `< 0.5` 不颠倒语义等级),但**评估优先级已修正**:官方 SWE-bench `resolved` 为主信号,节点级 Oracle 降为二级粒度,永不在 `resolved=True` 时给出 0。

```
resolved=None → reward=None, eligible=False(排除出 GRPO advantage)
resolved=False, node=False → 0
resolved=False, node=True  → 0.5 − step_cost   # 节点修了但任务没过
resolved=True              → ≥ 0.5(不可为 0)
   node=True  → 1.0 − step_cost
   node=False → 0.5 − step_cost(标 node_disagreement 供审计)
```

## 17 条样本(16 条官方评估 + 1 条 django-002 未评估)

- `resolved=True`:**4 条**(django-001/003、matplotlib-001、xarray-003),reward 全 > 0(0.448–0.467)。**不再出现 resolved=true 却 reward=0**。
- `resolved=False, node=True`:1 条(psf__requests-003),reward=0.467(中段)。
- `resolved=False, node=False`:11 条,reward=0(真失败)。
- `not_evaluated`:1 条(django-002,NameError 预运行失败,无官方报告),reward=None,排除出 advantage。

不变式 `resolved=True ⇒ reward>0` 已由 `verify_reward_invariant.py` 在全部 16 条官方评估上验证通过(0 violation)。

## 已修复的评估链路问题

- 节点硬零门覆盖 ground truth → 改为 ground truth 主、节点二级。
- `RewardResult.reward/task_completed` 三态(None=未评估)。
- `group_relative_advantages` 透传 None(未评估样本排除出归一化)。
- 打分器统一:`evaluate_repair_reward.py` 为唯一规范 reward 写入器,`--broad-test-marker` 缺省时从官方报告 FAIL_TO_PASS 测试路径自动推导;`audit_django_node.py` 的语义节点证据保留在 `node_reward_audit.json`,不再决定 reward。
- 三份汇总(`reward_summary.json` / `strict_reward_diagnostic.json` / `CURRENT_RESULTS.json`)由 `regenerate_summaries.py` / `refresh_results.py` 从同一落盘 reward 重建,不再互相矛盾。

## 仍需注意

- `broad_test` 启发式仍是轨迹内 pytest 扫描,与官方在 Docker 内跑测试套件不同;在新公式下它只影响 0.5/1.0 档,不再能零封 resolved 任务。`node_disagreement=True` 的 4 条建议人工复核节点判据是否需要细化。
- `step_cost` 口径在 `evaluate_repair_reward`(max_steps=step_limit−6)与历史 `audit`(max_steps=100−cursor)间略有差异;已统一到前者。
