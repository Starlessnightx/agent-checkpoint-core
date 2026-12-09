"""Train, validate and promote an Evolver deployment."""

import hashlib
import json
from pathlib import Path

from minisweagent.evolver.analysis import read, save
from minisweagent.evolver.dataset import accepted, sha
from minisweagent.evolver.workflow import model_endpoint, run_round
from minisweagent.evolver.training_guard import require_training


def train(dataset: Path, output: Path, model: str, revision: str, max_length: int, epochs: float,
          accumulation: int, method: str = "sft", feedback: Path | None = None) -> dict:
    require_training()
    import re

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoProcessor
    from trl import SFTConfig, SFTTrainer

    if method not in {"sft", "dpo"}:
        raise ValueError("Choose sft or dpo")
    names = ("prompt", "completion") if method == "sft" else ("prompt", "chosen", "rejected")

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Pin the base model to its 40-character Hub commit SHA")
    if min(max_length, epochs, accumulation) <= 0:
        raise ValueError("Training length, epochs and accumulation must be positive")
    manifest = read(dataset / "dataset.json")
    prefix = "" if method == "sft" else "preferences-"
    preference_dir = feedback or dataset
    data_manifest = manifest if method == "sft" else read(preference_dir / "feedback-dataset.json")
    data_dir = dataset if method == "sft" else preference_dir
    if method == "dpo" and data_manifest["groups"] != manifest["groups"]:
        raise ValueError("Preference and SFT task splits differ")
    files = {name: data_dir / f"{prefix}{name}.jsonl" for name in ("train", "dev")}
    if any(sha(path) != data_manifest["files"][prefix + name]["sha256"] or
           not data_manifest["files"][prefix + name]["rows"] for name, path in files.items()):
        raise ValueError("Training files differ from dataset manifest")
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Cloud training requires a BF16-capable CUDA GPU")
    processor = AutoProcessor.from_pretrained(model, revision=revision)
    tokenizer = getattr(processor, "tokenizer", processor)
    data = load_dataset("json", data_files={name: str(path) for name, path in files.items()})
    data = data.select_columns(list(names))
    for split, examples in data.items():
        for index, row in enumerate(examples):
            for answer in names[1:]:
                tokens = tokenizer.apply_chat_template(row["prompt"] + row[answer], tokenize=True,
                                                       add_generation_prompt=False)
                if len(tokens["input_ids"] if hasattr(tokens, "keys") else tokens) > max_length:
                    raise ValueError(f"{split} example {index} exceeds max_length")
    settings = dict(output_dir=str(output / "checkpoints"), model_init_kwargs={"revision": revision, "dtype": "bfloat16"},
                    max_length=max_length, bf16=True, gradient_checkpointing=True,
                    per_device_train_batch_size=1, gradient_accumulation_steps=accumulation,
                    num_train_epochs=epochs, eval_strategy="epoch", report_to="none")
    if method == "sft":
        trainer_class = SFTTrainer
        arguments = SFTConfig(**settings, completion_only_loss=True, learning_rate=1e-4)
    else:
        from trl import DPOConfig, DPOTrainer

        trainer_class = DPOTrainer
        arguments = DPOConfig(**settings, learning_rate=1e-5)
    trainer = trainer_class(
        model=model, processing_class=tokenizer, args=arguments,
        train_dataset=data["train"],
        eval_dataset=data["dev"],
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj"],
                               task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(str(output / "adapter"))
    report = dict(base_model=model, base_revision=revision, dataset_sha256=sha(dataset / "dataset.json"),
                  max_length=max_length, epochs=epochs, dev_metrics=trainer.evaluate(), method=method,
                  feedback_sha256=sha(preference_dir / "feedback-dataset.json") if method == "dpo" else None)
    if trainer.is_world_process_zero():
        processor.save_pretrained(output / "adapter")
        save(output / "training.json", report)
    return report


def package(training: Path, output: Path) -> dict:
    require_training()
    import transformers
    from peft import PeftModel
    from transformers import AutoConfig, AutoProcessor

    if output.exists():
        raise FileExistsError(output)
    report = read(training / "training.json")
    adapter = training / "adapter"
    model_id, revision = report["base_model"], report["base_revision"]
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    model_class = getattr(transformers, config.architectures[0])
    base = model_class.from_pretrained(model_id, revision=revision, dtype="bfloat16")
    model = PeftModel.from_pretrained(base, adapter)
    model.merge_and_unload(safe_merge=True).save_pretrained(output)
    AutoProcessor.from_pretrained(adapter).save_pretrained(output)
    save(output / "evolver-model.json", report | {"training_sha256": sha(training / "training.json")})
    return report


def endpoint_identity() -> dict:
    return model_endpoint()


def evaluate(suite: Path, dataset: Path, output: Path, model_artifact: Path | None = None) -> dict:
    from minisweagent.mini_checkpoint.harbor_runner import directory_digest
    from minisweagent.mini_checkpoint.repository import Repository

    endpoint = model_endpoint(allow_release=False)
    artifact = read(model_artifact) if model_artifact else None
    manifest = read(dataset / "dataset.json")
    required = {name for name, split in manifest["groups"].items() if split == "holdout"}
    entries = read(suite)
    if artifact and artifact["dataset_sha256"] != sha(dataset / "dataset.json"):
        raise ValueError("Packaged model does not match the evaluation dataset")
    if not required or not entries:
        raise ValueError("The holdout suite must contain at least one task")
    cases = []
    for entry in entries:
        paths = {name: (suite.parent / entry[name]).resolve()
                 for name in ("analysis", "trajectory", "store", "task", "full_config")}
        group = paths["task"].name
        if group not in required:
            raise ValueError(f"Task {group} is outside the holdout split")
        tip = entry["source_checkpoint"]
        node = Repository(paths["store"]).get_checkpoint(tip)
        fingerprint = dict(group=group, tip=tip, checkpoint_manifest=node["manifest_digest"],
                           task_digest=directory_digest(paths["task"], ("instruction.md", "task.toml", "environment", "tests")),
                           config=sha(paths["full_config"]), trajectory=sha(paths["trajectory"]),
                           analysis={name: sha(paths["analysis"] / name)
                                     for name in ("analysis_report.json", "steps.json", "anchors.json", "segments.json", "graph.json", "task.txt")})
        if fingerprint["task_digest"] in manifest.get("training_task_digests", []):
            raise ValueError(f"Holdout task {group} has the same definition as a training or dev task")
        cases.append((paths, tip, fingerprint))
    if {case[2]["group"] for case in cases} != required:
        raise ValueError("The suite must cover every declared holdout task group")
    fingerprints = [json.dumps(case[2], sort_keys=True) for case in cases]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("Duplicate holdout case")
    suite_hash = hashlib.sha256(json.dumps(sorted(fingerprints)).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for index, (paths, tip, fingerprint) in enumerate(cases, 1):
        result = run_round(**paths, source_checkpoint=tip, output=output / f"case-{index:04}", proposal=None)
        valid = result.get("status") == "no_proposal" or (
            result["effect"]["validity"] == "completed" and
            (not result["full_validation"] or result["full_validation"]["status"] == "completed")
        )
        if result["endpoint"] != endpoint:
            raise ValueError("Endpoint changed during evaluation")
        results.append(dict(case=fingerprint, valid=valid, accepted=accepted(result), directory=f"case-{index:04}"))
    report = dict(endpoint=endpoint, dataset_sha256=sha(dataset / "dataset.json"), suite_sha256=suite_hash,
                  valid=all(row["valid"] for row in results), results=results,
                  model_artifact_sha256=sha(model_artifact) if model_artifact else None,
                  training_sha256=artifact["training_sha256"] if artifact else None)
    save(output / "evaluation.json", report)
    return report


def promote(training: Path, baseline: Path, candidate: Path, release: Path) -> dict:
    require_training()
    trained = read(training / "training.json")
    old, new = read(baseline), read(candidate)
    for key in ("suite_sha256", "dataset_sha256"):
        if old[key] != new[key]:
            raise ValueError(f"Baseline and candidate differ on {key}")
    if not new.get("model_artifact_sha256") or new.get("training_sha256") != sha(training / "training.json"):
        raise ValueError("Candidate evaluation must reference the packaged weights from this training run")
    if new["dataset_sha256"] != trained["dataset_sha256"]:
        raise ValueError("Evaluation did not use the training split manifest")
    if old["endpoint"] == new["endpoint"]:
        raise ValueError("Evaluate separate versioned deployments")
    before = {json.dumps(r["case"], sort_keys=True): r for r in old["results"]}
    after = {json.dumps(r["case"], sort_keys=True): r for r in new["results"]}
    if not before or before.keys() != after.keys() or not all(row["valid"] for row in [*before.values(), *after.values()]):
        raise ValueError("Both deployments need valid results on the same cases")
    gains = sum(row["accepted"] and not before[key]["accepted"] for key, row in after.items())
    regressions = sum(before[key]["accepted"] and not row["accepted"] for key, row in after.items())
    if regressions or not gains:
        raise ValueError(f"Promotion requires at least one gain and zero regressions (gains={gains}, regressions={regressions})")
    report = dict(version=1, endpoint=new["endpoint"], previous_endpoint=old["endpoint"],
                  training_sha256=sha(training / "training.json"), evaluation_sha256=sha(candidate),
                  suite_sha256=new["suite_sha256"], gains=gains, regressions=regressions)
    save(release, report)
    return report
