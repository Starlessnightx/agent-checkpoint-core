# RSI 树状检查点：本地版

需要执行后自动运行 benchmark verifier，使用新增的
[Harbor 自动评估入口](HARBOR.md)：`mini-checkpoint tree harbor`。
原来的 `tree run/continue/resume` 仍只负责执行与保存，不自行猜测或启动评分器。

## 接入与数据模型

入口为 `minisweagent.mini_checkpoint.repository.Repository`，执行适配器为
`TreeCoordinator`。命令统一挂在原检查点 CLI 的 `tree` 子命令下；旧 JSON
Store 和未启用检查点的 DefaultAgent 仍可使用。

SQLite 保存小型索引，启用 WAL、外键与 FULL 同步；不可变数据保存在独立文件。
task、revision、batch、branch、run、checkpoint、evaluation 使用不同 UUID。
显示名称允许重复。batch 首次执行后冻结，branch 来源不变，head 只能通过带
generation、owner、fencing token 的条件提交向前更新。恢复旧节点通过创建新分支
实现，不回退原 head。每次继续执行都创建新 run，继承任务预算计数，而非回退进程全局计费。

```
store/
  catalog.sqlite
  revisions/<id>/manifest.json
  bases/<id>/manifest.json
  batches/<id>/spec.json
  checkpoints/<id>/{manifest,agent}.json
  artifacts/<id>/{descriptor.json,payload}
  runs/<id>/{run.json,events.jsonl,lifecycle.jsonl,trajectory.json}
  interventions/<id>/manifest.json
  staging/<operation-id>/
```

检查点单父，物理 artifact 可共享。保存时对容器文件系统流式扫描和哈希，新文件内容
写入本次操作的私有 pack，提交后封存为不可变 artifact。不是每步复制整个环境。
agent.json 保留完整恢复上下文；原始模型 response 保存在审计段中，读取时复原并校验
完整状态摘要。events.jsonl 仅追加该 run 的新消息；祖先逻辑轨迹按段拼接，不重复复制。
段内事件有持久化偏移与摘要，分页无需从首条消息开始重扫。

DefaultAgent 的消息追加、模型请求前、initial/after_step/terminal 边界接入协调器。
只有模型动作组执行完成、观察已提交且容器静止时才保存。查询中途和部分动作不保存。
记录 decision_cursor、model_call_count、audit_cursor、resume_phase 和动作组身份。
没有保存的任意 step 不承诺恢复；terminal 节点仅供查看和评估。

## 运行与恢复

以下命令在项目根目录执行，先配置项目 Python 环境并设置 `PYTHONPATH=src`。
`--config` 使用现有 joined checkpoint YAML 的 model、agent、environment 三段。
environment 必须是满足严格检查点契约的 Docker 配置；密钥只从环境变量或交互输入读取。
不要把密钥放入 YAML、命令行或实验说明。检查会拒绝敏感配置和已知密钥出现在持久化数据中，
这不等同于通用数据脱敏器。

```bash
python -m minisweagent.mini_checkpoint.cli tree --help
python -m minisweagent.mini_checkpoint.cli tree init --store .checkpoints/rsi
python -m minisweagent.mini_checkpoint.cli tree run \
  --store .checkpoints/rsi --task task.txt --config config.yaml --stop-after 5
python -m minisweagent.mini_checkpoint.cli tree runs --store .checkpoints/rsi
python -m minisweagent.mini_checkpoint.cli tree continue \
  --store .checkpoints/rsi --branch BRANCH_ID
python -m minisweagent.mini_checkpoint.cli tree inspect \
  --store .checkpoints/rsi --checkpoint CHECKPOINT_ID
python -m minisweagent.mini_checkpoint.cli tree restore-plan \
  --store .checkpoints/rsi --checkpoint CHECKPOINT_ID --verify
python -m minisweagent.mini_checkpoint.cli tree events \
  --store .checkpoints/rsi --checkpoint CHECKPOINT_ID --after-seq -1 --limit 100
```

`continue` 从该分支最新安全节点启动新 run。`locate-step --branch ID --after-step N`
或 `--before-step N` 明确步数语义，只返回已有安全节点。

从旧节点做实验：先用 `batch-create --spec design.json` 创建新设计，再用
`resume --checkpoint ID --batch BATCH_ID` 创建新分支并执行；或先 `fork` 再 `continue`。
设计必须包含 task_ids、source_checkpoint_ids、baseline_revision_id、candidate_revision_id、
intervention_ids、model、budget_policy、repetitions、random_settings、verifier_digest、metrics。
来源可以属于其他 batch，但 task、base 和实验设计必须一致。

修改代码/模板/模型参数/预算需要 `revision-create` 登记版本，并通过 `intervention`
登记**精确叶子路径的 before/after 值**、来源版本、目标版本和原因。恢复时计算实际差异，
必须与声明完全一致。不能通过 intervention 放宽容器权限、挂载、密钥或 API 地址边界。
不是通用任意 Python 类反序列化；只支持注册过的模型和 DefaultAgent 恢复。

Repository 提供同名 API：create_task/create_revision/create_batch/fork/start_run、
get_checkpoint/children/ancestors/resolve_restore_plan、load_agent/logical_events/list_events、
evaluate/comparison_pair/compare_runs、pin/reconcile/backup。
start_run 返回一次性的 owner_token，调用者应私有保存；读取接口不返回该 token。
分页 cursor 绑定筛选条件，使用 `(created_at,id)` 键集排序，不使用深 OFFSET。

## 轨迹、指标和实验解释

每个 run 的 trajectory.json 为原生完整轨迹；events.jsonl 是该 run 私有原始消息后缀，
lifecycle.jsonl 记录模型请求输入摘要、保存/恢复/清理等宿主事件。
`events --checkpoint` 返回继承前缀加本次后缀；`events --run` 只返回本次消息。
保存动作不向模型上下文插入额外说明。记录的是 Agent 模型调用次数；供应商内部重试次数
没有可靠证据时为未知。失败或取消后尚未封存的消息可审计，但不是可恢复检查点。

运行指标区分 inherited 与 continuation 调用、费用、时间、token、文件字节及检查点开销。
缺少价格/usage 时 financial cost 为 null，不捏造零费用。任务预算原生计数仍保留。
evaluate 保存独立 verifier 摘要和可选证据，不修改检查点；pair/compare 关联同一来源的
control/candidate，并分别展示评价。单任务配对结果不是总体改进证明。

## 故障、回收与备份

保存顺序为临时写入、fsync、原子发布不可变目录、短 SQLite 事务登记并 CAS head。
文件已发布但事务未提交会留下可识别孤儿，不能成为新 head。
operation ID 可查询；已提交操作重试返回原节点，未完成操作需核对状态并协调清理，
不承诺模型 API exactly-once。

心跳过期或 cancel 会失效旧 writer。`reconcile` 标记 lost run、废弃未完成操作、检查
payload；缺失/损坏会显式标记不可恢复，不静默回退祖先。恢复前还检查本机是否存在
精确基础镜像。清理容器只处理登记身份完全匹配、同机且宿主进程已消失的资源。
异常尾部默认拒绝继续；明确指定 `--tail-policy discard-in-isolated-clone` 才从最后安全
节点在新容器丢弃环境尾部。审计原记录仍保留。

```bash
python -m minisweagent.mini_checkpoint.cli tree reconcile --store .checkpoints/rsi
python -m minisweagent.mini_checkpoint.cli tree gc --store .checkpoints/rsi
python -m minisweagent.mini_checkpoint.cli tree backup --store .checkpoints/rsi --output /tmp/rsi-backup
python -m minisweagent.mini_checkpoint.cli tree export \
  --store .checkpoints/rsi --checkpoint CHECKPOINT_ID --output /tmp/rsi-export
```

gc 默认仅预览，`--apply` 才删除超过宽限期的未注册孤儿；存在 active operation 时拒绝。
已登记历史不自动删除。pin、保留分支、实验来源、评价和对照关系保护其依赖。
显式 archive-payload 也必须先满足无保留依赖，归档后审计仍可读、恢复状态显式不可用。
首版采用保守保留策略，没有自动生成恢复锚点。

backup 使用 SQLite 在线 backup API，并复制不可变文件和审计的已索引固定前缀，不能
直接复制正在写的 sqlite/WAL。导出指定节点仅携带该节点祖先恢复所需 payload；保留的
其他元数据中缺少 payload 的节点标记不可用，不重写原分支 head。导出库中的 active run
失效、资源脱离，不会抢占原运行。基础 Docker 镜像仍须单独保留/传输；导出不是镜像备份。
导出不会删除源数据，也不会上传到远端。

## 旧数据与只读服务

```bash
python -m minisweagent.mini_checkpoint.cli tree import-legacy \
  --store .checkpoints/rsi --source OLD_JSON_STORE --checkpoint OLD_HEAD
python -m minisweagent.mini_checkpoint.cli tree serve --store .checkpoints/rsi --port 8765
```

迁移显式执行，先验证旧链，登记 legacy→新 UUID 映射，重复导入复用映射，保持旧目录
不变。旧来源版本不完整时标记 legacy-unversioned/unknown，不虚构 provenance。
旧 task instruction digest 为规范化 JSON 字符串摘要。导入分支只读，继续实验必须新建
设计/分支，并对当前代码版本差异登记 intervention。

HTTP 仅绑定 127.0.0.1，提供 batches、runs、branches、checkpoints、children、events、
restore-plan 和按 artifact ID 下载；修改方法返回 405。没有网页 UI、认证或远程部署接口。
SQLite WAL 只支持单机本地磁盘，多进程通过独立连接协调；不要放在网络共享盘跨机写。
本版不实现远程对象存储、PostgreSQL、多机调度或服务进程内存快照。

## 训练观测台

`mini-checkpoint tree serve --store /path/to/checkpoint-store --port 8765` 在本机提供只读页面。
打开 `http://127.0.0.1:8765/monitor` 查看同一 store 的任务、运行状态、心跳、续跑来源和检查点树。
页面每五秒读取一次，显示最新已提交的检查点，调用数以该检查点记录为准。
选择「查看示例」可使用内置演示数据，离线直接打开 monitor.html 也会进入示例模式。
历史 Harbor 任务若没有记录名称，会显示 `Harbor task` 加任务 ID 前缀。

Evolver 暂未接入。以后可先由 Evolver 原子替换一个 JSON 文件，再通过
`--evolution /path/to/evolution.json` 让观测台读取。文件上限 512 KiB。
只写入可在本机页面展示的数据，凭证无需进入这份观测记录。

```json
{
  "version": 1,
  "rounds": [
    {
      "id": "round-01",
      "number": 1,
      "status": "running",
      "components": [
        {
          "id": "evaluator",
          "name": "配对评估",
          "status": "running",
          "input": {"source_checkpoint": "checkpoint-id"},
          "output": {"candidate_reward": null}
        }
      ]
    }
  ]
}
```

早期 ForkEvo 实验脚本集中于 `scripts/experiments/`。实验产物仍在 `benchmark_runs/`。
