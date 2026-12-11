"""Assemble the deliverable: code + per-instance full-flow data + README.

Excludes replay artifacts that are derivable or huge (checkpoints/, per-strategy
agent-framework/ source snapshots, __pycache__, .pytest_cache, _reward_backup).
Each instance keeps the full flow:
  baseline/            original task trajectory
  analysis/baseline/   trajectory analysis of the original
  repairs/strategy-*/  strategy.json (optimization proposal) + proposal.diff
                       run/trajectory.json (optimized trajectory) + patch.diff
                       run/official-evaluation/ (SWE-bench result)
                       analysis/ (analysis of the optimized trajectory)
                       reward.json (reward for this optimization)
Plus reward_analysis.json / reward_summary.json / CURRENT_RESULTS.json.
"""
import json
import shutil
from pathlib import Path

ROOT = Path("/home/bwren/agent_checkpoint")
OUT = Path("/home/bwren/agent_checkpoint/deliverable")
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.egg-info")

CODE_DIRS = [
    ("agent-checkpoint-core-main", ROOT / "agent-checkpoint-core-main"),
    ("training", ROOT / "training"),
]
# Within tasks, skip these (derivable / huge).
TASK_SKIP_DIRS = {"checkpoints", "agent-framework", "_reward_backup", ".pytest_cache", "__pycache__"}


def copy_tree(src, dst, skip_dirs=None):
    skip_dirs = skip_dirs or set()
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name in skip_dirs or item.name in {"__pycache__", ".pytest_cache"}:
            continue
        target = dst / item.name
        if item.is_dir():
            copy_tree(item, target, skip_dirs)
        elif item.suffix == ".pyc":
            continue
        else:
            shutil.copy2(item, target)


def build_code():
    for name, src in CODE_DIRS:
        if not src.exists():
            continue
        dst = OUT / "code" / name
        copy_tree(src, dst, {"_reward_backup", "deliverable", "img", "images"})
    print(f"code -> {OUT/'code'}")


def build_instances():
    inst_root = OUT / "instances"
    for task_dir in sorted((ROOT / "tasks").iterdir()):
        if not task_dir.is_dir():
            continue
        dst = inst_root / task_dir.name
        copy_tree(task_dir, dst, TASK_SKIP_DIRS)
        # Keep only canonical strategy-NNN dirs; drop stale repair-00N snapshots.
        repairs = dst / "repairs"
        if repairs.exists():
            for v in repairs.iterdir():
                if v.is_dir() and not v.name.startswith("strategy-"):
                    shutil.rmtree(v, ignore_errors=True)
                elif v.is_dir() and not (v / "strategy.json").exists():
                    shutil.rmtree(v, ignore_errors=True)
        print(f"instance {task_dir.name}")
    print(f"instances -> {inst_root}")


def build_top_files():
    for name in ["reward_analysis.json", "reward_summary.json", "strict_reward_diagnostic.json",
                 "score_all_results.json", "CURRENT_RESULTS.json", "verify_reward_invariant.json"]:
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, OUT / name)
    # README is authored separately and copied here if present.
    for name in ["DELIVERABLE_README.md", "README.md"]:
        src = ROOT / "training" / name
        if src.exists():
            shutil.copy2(src, OUT / "README.md")
            break


def build_manifest():
    files, total = [], 0
    for p in OUT.rglob("*"):
        if p.is_file():
            files.append(str(p.relative_to(OUT)))
            total += p.stat().st_size
    (OUT / "MANIFEST.json").write_text(json.dumps(
        {"file_count": len(files), "total_bytes": total, "files": sorted(files)},
        ensure_ascii=False, indent=2))
    print(f"manifest: {len(files)} files, {total/1e6:.1f} MB")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    build_code()
    build_instances()
    build_top_files()
    build_manifest()
    print(f"\nDELIVERABLE READY: {OUT}")


if __name__ == "__main__":
    main()
