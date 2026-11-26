# Evolver 云端训练与发布

Harbor 运行机保存轨迹、检查点和每轮的 `round-result.json`。云 GPU 训练机读取导出的 JSONL。推理机通过 vLLM 服务固定版本的 Qwen；它可与训练机共用硬件，分时运行。运行机仍使用检查点记录的 Executor。

训练、打包和发布默认冻结。仅在执行这些操作的机器和终端上显式设置 `MINI_EVOLVER_ENABLE_TRAINING=1`。推理、数据导出和评估可继续运行。

## 1. 采集并导出

用当前 Agent 版本采集兼容的源检查点。运行 `mini-evolver run ... --full-config ORIGINAL.yaml` 得到局部验证及更新后 Harness 的完整任务验收。需要修订时，传入 `--previous 上轮目录/round-result.json`。两轮须来自同一原轨迹和源分支。只有相同起点上实际改变补丁并最终通过验证的修订，才可能导出为 Reflector 的 `REVISE` 训练样本。

`splits.json` 在采集前约定任务目录名对应的数据划分，例如：

```json
{"repair-a":"train","repair-b":"dev","repair-c":"holdout"}
```

```bash
mini-evolver cloud export collected-rounds splits.json evolver-data
```

本阶段导出 `interactions.jsonl`、`outcomes.jsonl` 和带校验和的 `interaction-dataset.json`。角色记录保存实际模型输入、原始输出和解析结果，执行结果单独保存。训练标签由后续数据工作显式构建。下文的训练命令仍使用已经准备好的 SFT 数据目录，其中包含 `train.jsonl`、`dev.jsonl` 和 `dataset.json`。

## 2. 云 GPU 上训练和打包

在云端安装与 CUDA 匹配的 PyTorch、能加载所选 Qwen 版本的 Transformers，以及支持 prompt/completion SFT 的 TRL、PEFT、Accelerate。将项目和 `evolver-data` 上传后，执行：

```bash
pip install -e .
pip install transformers trl peft accelerate
export MINI_EVOLVER_ENABLE_TRAINING=1
mini-evolver cloud train evolver-data training-v1 QWEN_HUB_COMMIT_SHA
mini-evolver cloud package training-v1 models/evolver-v1
```

默认使用 `Qwen/Qwen3.5-27B` 和 BF16 LoRA，训练只计算回答部分的损失。训练记录固定模型权重的 Hub 提交、数据清单和开发集指标。遇到超长训练样本会在开训前报错。打包在 CPU 上重新加载基座并合并 LoRA，需要足够的主机内存和磁盘。实际显存预算取决于上下文长度和训练配置，部署前按可用 GPU 验证。

## 3. 分别部署并评估两版

用支持 Qwen3.5 的 vLLM 分别提供基座和合并权重，使用不同且固定的模型 ID。以下为候选服务示例，GPU 并行数与上下文长度需按服务器配置。

```bash
vllm serve models/evolver-v1 --served-model-name evolver-v1 \
  --host 127.0.0.1 --port 8000 --reasoning-parser qwen3
```

跨机器使用时，通过 SSH 转发或认证后的 HTTPS 入口访问，凭据通过 `MINI_EVOLVER_API_KEY` 注入。服务返回的 JSON 需位于 Chat Completions 的 `message.content`。候选服务的模型 ID 必须对应本次打包的权重。

在 Harbor 运行机准备固定的 `holdout.json`。路径相对于该文件，且每个声明为 holdout 的任务至少有一条案例：

```json
[
  {
    "analysis": "cases/repair-c/analysis",
    "trajectory": "cases/repair-c/trajectory.json",
    "store": "cases/store",
    "source_checkpoint": "SOURCE_TIP_ID",
    "task": "tasks/repair-c",
    "full_config": "cases/original.yaml"
  }
]
```

使用同一份数据清单与评估套件。将打包生成的 `evolver-model.json` 复制到评估机。

```bash
unset MINI_EVOLVER_RELEASE
MINI_EVOLVER_BASE_URL=https://baseline.example/v1 MINI_EVOLVER_MODEL=evolver-v0 \
  mini-evolver cloud evaluate holdout.json evolver-data baseline-report
MINI_EVOLVER_BASE_URL=https://candidate.example/v1 MINI_EVOLVER_MODEL=evolver-v1 \
  mini-evolver cloud evaluate holdout.json evolver-data candidate-report \
  --model-artifact evolver-model.json
```

两版 Evolver 各自提案，每次只执行其更新后的 Harness。评估比较补丁激活、局部验证和完整任务验收共同支持的通过数。主动返回空提案计为未通过。出现基础设施错误需查清后重跑该评估。

## 4. 发布并进入下一轮

```bash
export MINI_EVOLVER_ENABLE_TRAINING=1
mini-evolver cloud promote training-v1 baseline-report/evaluation.json \
  candidate-report/evaluation.json evolver-v1-release.json
unset MINI_EVOLVER_MODEL MINI_EVOLVER_BASE_URL MINI_EVOLVER_MODEL_REVISION
export MINI_EVOLVER_RELEASE="$PWD/evolver-v1-release.json"
```

发布规则要求两版在完全相同的留出案例上具有有效结果、候选至少新增一个通过且没有已通过案例退步。这是发布规则，单次执行不能证明模型总体提升。保留旧版发布文件可切回旧端点。发布文件由运行机读取，服务部署与权重版本由云端管理。

参考 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.5-27B) 和 [TRL SFT](https://huggingface.co/docs/trl/sft_trainer)。
