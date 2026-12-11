# SWE-bench Lite 10 产物说明

- `tasks/<instance_id>/baseline/`：原始 Agent 轨迹、运行摘要与 checkpoint。
- `tasks/<instance_id>/analysis/baseline/`：`agent_trajectory_analyzer` 基线分析。
- `tasks/<instance_id>/repairs/repair-001..003/`：修复策略、候选框架、运行结果、reward 与分析。
- `FINAL_MANIFEST.json`：按任务汇总文件是否存在及执行状态。
- `grpo_samples.jsonl`：按任务分组的策略样本、reward 与 group advantage。
- `PROGRESS.md`：持续进度记录。

Reward 采用二元节点修复/任务完成信号与 step cost；当前基础设施 export 超时的分支明确记为 reward=0，不表示成功修复。
