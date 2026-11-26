# 本地树状检查点验证记录

日期：2026-11-17。使用本机 SQLite、本地文件和真实 Docker，测试不使用 mock/patch。
使用方法见 [TREE_USAGE.md](TREE_USAGE.md)。日志和数据在项目的
`benchmark_runs/tree-rsi-validation/`；该目录为本地产物，不默认纳入版本管理。

后续更新：已新增 [Harbor 自动评估](HARBOR.md)，并对原始轨迹及两次真实续跑的终点统一补评。
同一 verifier 下，分别为 4/6、0/6、4/6，reward 均为 0；评估过程新增模型调用为 0。
结果与不可变 evaluation 关联见 `benchmark_runs/harbor-checkpoint-validation/summary.json`。
下文“未重新评估”等描述保留原验证时点的范围，不代表此次补评后的最新状态。

## 自动化验证

最终结果：新树存储及 DefaultAgent/原状态检查点回归 **64 passed**（169.59 秒，含真实 Docker）；
旧 joined checkpoint 回归 **4 passed, 6 skipped**。日志分别为 pytest.log 和 legacy-regression.log。

`tests/agents/test_tree_repository.py` 覆盖：发布与恢复、跨 batch 分叉、身份与冻结、
稳定分页、完整原始消息复原、五个文件/事务阶段的故障注入、幂等提交、取消与失效 writer、
租约过期协调、真实双连接争写、损坏不回退、pin/GC/归档、在线备份、schema 升级和
真实 localhost 只读 HTTP 请求。故障注入为显式异常，不冒充真实断电测试。

同文件的 Docker 测试使用现有 Science 镜像和脚本模型，在真实容器里完成写入、追加、提交。
关闭源容器后从非空节点恢复 A/A 两个控制分支，检查历史/计数、实际下一请求摘要相同，
修改 A 文件不影响 B，恢复后均继续得到 `onetwo`。B 候选改变明确登记的预算条件，验证
预算限制生效且没有新模型调用。测试还验证独立 evaluation/pair、原分支 head 不变、逻辑
事件无重复，以及导出库中新容器恢复。脚本模型用于验证协议，不构成模型性能提升证据。

可复现命令（Python 环境需安装项目及 pytest）：

```bash
MSWEA_GLOBAL_CONFIG_DIR=/tmp/mini-config PYTHONPATH=src \
MINI_CHECKPOINT_DOCKER_IMAGE=harness-task-dna-storage-codec-1794815540402157000:latest \
python -m pytest tests/agents/test_tree_repository.py tests/agents/test_default.py tests/agents/test_checkpoint.py -q -x
PYTHONPATH=src python -m pytest tests/agents/test_joined_checkpoint.py -q -x
```

第二组未提供 legacy Docker 专用变量时，6 项旧 Docker 测试跳过。保留两条原 pytest
asyncio 配置警告；当前环境未安装对应插件，不影响本次同步测试。

## 真实 Science 数据

来源是先前已完成的 `science-0.1/dna-storage-codec` 模型运行，其原报告与完整轨迹位于
`benchmark_runs/science-full-trajectory-20261117/`。本次没有重新调用付费模型。

* 新库成功导入 17 个检查点、34 条原始消息，原文件哈希未变。
* 新最终节点：`0fd556eba6184c1791dc421ca78a591a`。分页拼接结果逐条匹配原轨迹。
* 重复导入仍为 17 个节点，未产生重复；外键检查和数据库 integrity_check 通过。
* 从调用数 6 的中间节点 `fb9c2eac83e54e3bb09a0f36bb9ddc4a` 新建实验/分支/运行，
  显式登记代码版本迁移干预后，在新 Docker 容器实际恢复。完整文件状态、14 条消息、
  6 次调用计数一致；恢复约 16.60 秒，新增模型查询 0，容器已删除。
* 该节点完整依赖闭包导出到新库，复原状态与源库完全相同，源数据未删除。
* 导入约 17.89 秒，导入进程峰值 RSS 1,044,381,696 bytes。此数字包含旧存储验证与
  数据迁移，不代表每次新格式保存的内存。
* 实测新库文件约 10,716,815 bytes（含测试运行元数据）；其中共享 base manifest
  7,370,115、agent 状态合计 1,132,434、pack 1,567,783、audit 154,298、环境层 16,695 bytes。
  文件总量会随之后的测试和日志增长，详见 storage-report.json 的测量时点。

原任务 verifier 为 **4/6 通过、reward 0**；其容量指标未达要求。本次迁移/恢复成功没有
改变该评分，也没有改 evaluator。真实付费模型的 A/A、A/B RSI 实验尚未重新执行，
不能用脚本模型的预算实验宣称模型质量提高。

## 产物及边界

`pytest.log`、`legacy-regression.log` 为自动化日志；`import-report.json`、
`restore-report.json`、`maintenance-report.json`、`storage-report.json` 为实际数据验证证据；
`restore_probe.py` 为可审查的恢复探针。原完整付费模型轨迹 `full.traj.json` 保留在原运行目录，
新库通过 logical_events 提供相同原始消息。当前恢复探针只恢复并验证，不继续查询模型。
一次探针在结束指标汇总时发现缺少引用，已修复并全量重测；该次遗留运行由 reconcile
标记 lost，并按已登记身份清理资源，检查结果 damaged 为空，见 reconcile-report.log。

本版是单机本地实现：没有远端上传/remote-only、多机共享 WAL、自动恢复锚点、通用服务
进程内存恢复或供应商请求 exactly-once。新格式没有真实断电或跨机器杀进程故障测试；
已覆盖文件/事务异常点与真实容器隔离恢复。只读 HTTP 无网页 UI，也未作为常驻服务部署。
