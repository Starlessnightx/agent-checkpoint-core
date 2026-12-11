import argparse
import difflib
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import tempfile

from agent_repair_grpo.experiment_tree import PROTECTED_CHECKPOINT_PATHS, TaskArtifactTree
from minisweagent.evolver.candidate_repair import validate
from minisweagent.evolver.prompts import PROPOSE_A
from minisweagent.evolver.schemas import Proposal
from minisweagent.evolver.search_model import SearchModel
from minisweagent.evolver.source_patch import read_sources, source_context


# ---------------------------------------------------------------------------
# Direction library. A "direction" is an optimization axis with a fixed name,
# a natural-language focus, a patch constraint (which surface it may touch) and
# the set of analysis signals it is designed to counter. Direction *selection*
# is adaptive (see score_categories); the concrete diff is always LLM-generated.
# Every direction may patch only src/minisweagent/agents/default.py (the existing
# validator enforces this); constraints differ in *which method* they touch.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Modifiable categories. We do NOT prescribe concrete optimization plans;
# instead we expose the *surfaces* of the harness the evolver may modify.
# A category declares: what it is, which files may be patched, a constraint
# string for the proposer, and which analysis signals hint at it (used only by
# the deterministic scorer as a weak prior). The concrete diff is always
# invented by the Proposer LLM from the category description + task evidence.
# ---------------------------------------------------------------------------

# analysis signals (rule + llm anchors) grouped by the failure class they imply
_CMD_ERR = {"command_error", "missing_artifact", "execution_anomaly"}
_VALIDATION = {"missing_critical_validation", "validation_discrepancy"}
_DECISION = {"unsupported_decision", "unsupported_claim", "contradiction", "questionable_assumption",
             "decision_inconsistency", "questionable_result", "unexpected_output", "partial_failure_possible"}

CATEGORIES = {
    "agent_loop": {
        "description": (
            "The DefaultAgent control flow: run / continue_run / step / execute_actions / query. "
            "Termination, step/cost/wall-time limits, consecutive-format-error handling, checkpoint "
            "boundaries, and how actions are dispatched. Improve how the loop decides what to do next, "
            "when to stop, or how to react to a step's outcome."
        ),
        "allowed_files": ["src/minisweagent/agents/default.py"],
        "constraint": (
            " Return a source_patch modifying only src/minisweagent/agents/default.py (DefaultAgent control flow). "
            "Do not add imports beyond what is already imported. Keep unified-diff hunks whose old context is "
            "copied verbatim from the supplied source so they apply cleanly. Do not modify the Docker environment "
            "or checkpoint implementation."
        ),
        "signals": _CMD_ERR | _VALIDATION,
        "failure_modes": {"LimitsExceeded", "CalledProcessError", "Submitted"},
    },
    "prompts": {
        "description": (
            "What the model is told: system_template, instance_template, format_error_template, "
            "observation_template, and the prompt-rendering code (get_template_vars / _render_template). "
            "Improve instructions, workflow guidance, honesty/verification requirements, or how context is "
            "exposed to the model."
        ),
        "allowed_files": ["src/minisweagent/config/default.yaml", "src/minisweagent/config/mini.yaml",
                          "src/minisweagent/config/mini_textbased.yaml", "src/minisweagent/agents/default.py"],
        "constraint": (
            " Return a source_patch that improves the agent's prompting. You may patch prompt templates under "
            "src/minisweagent/config/*.yaml (request them via inspect_files if needed) or the prompt-rendering "
            "code in src/minisweagent/agents/default.py. Keep unified-diff hunks whose old context is copied "
            "verbatim from the supplied or inspected source so they apply cleanly. Do not modify execute_actions "
            "action execution, the Docker environment, or checkpoint implementation."
        ),
        "signals": _DECISION,
        "failure_modes": {"Submitted", "LimitsExceeded"},
    },
    "tools": {
        "description": (
            "The action/tool interface: how commands are parsed from model output (models/utils/actions_text.py, "
            "actions_toolcall.py) and how they are executed (environments/local.py, docker.py). Improve action "
            "parsing robustness, add a guarded tool wrapper, or change execution semantics (e.g. refuse obviously "
            "dangerous commands, inject a verification command)."
        ),
        "allowed_files": ["src/minisweagent/models/utils/actions_text.py",
                          "src/minisweagent/models/utils/actions_toolcall.py",
                          "src/minisweagent/models/utils/actions_toolcall_response.py",
                          "src/minisweagent/environments/local.py", "src/minisweagent/environments/docker.py"],
        "constraint": (
            " Return a source_patch modifying only action parsing/execution in src/minisweagent/models/utils/actions_*.py "
            "or src/minisweagent/environments/*.py. Request the relevant source via inspect_files if needed. Keep "
            "unified-diff hunks whose old context is copied verbatim so they apply cleanly. Do not modify "
            "src/minisweagent/agents/default.py, the checkpoint implementation, or protected paths."
        ),
        "signals": _CMD_ERR,
        "failure_modes": {"CalledProcessError"},
    },
    "observation": {
        "description": (
            "How tool outputs are formatted back to the model: format_observation_messages, observation_template, "
            "truncation, and whether returncode / stderr / success-failure markers are visible. Improve the model's "
            "ability to tell a command actually succeeded or failed."
        ),
        "allowed_files": ["src/minisweagent/models/utils/actions_text.py",
                          "src/minisweagent/models/utils/actions_toolcall.py",
                          "src/minisweagent/config/default.yaml"],
        "constraint": (
            " Return a source_patch modifying only observation formatting in src/minisweagent/models/utils/actions_*.py "
            "or the observation_template in src/minisweagent/config/*.yaml. Request the relevant source via inspect_files "
            "if needed. Keep unified-diff hunks whose old context is copied verbatim. Do not modify execute_actions, the "
            "Docker environment, or checkpoint implementation."
        ),
        "signals": _CMD_ERR | {"unexpected_output", "partial_failure_possible"},
        "failure_modes": set(),
    },
    "skills": {
        "description": (
            "Reusable agent skills / procedural know-how: small helper modules under src/minisweagent/agents/utils/ "
            "(e.g. a verification skill, a debug-bisect skill, a test-selection skill) that the loop or prompt invokes. "
            "Introduce a bounded, general capability the agent can call on rather than a task-specific hack."
        ),
        "allowed_files": ["src/minisweagent/agents/utils", "src/minisweagent/agents/default.py"],
        "constraint": (
            " Return a source_patch that adds or modifies a reusable skill helper under src/minisweagent/agents/utils/ "
            "and/or wires it into DefaultAgent in src/minisweagent/agents/default.py. Request the relevant source via "
            "inspect_files if needed. Keep unified-diff hunks whose old context is copied verbatim so they apply cleanly. "
            "Do not modify the Docker environment, checkpoint implementation, or protected paths."
        ),
        "signals": _VALIDATION | _DECISION,
        "failure_modes": {"Submitted"},
    },
    "model_calls": {
        "description": (
            "Model adapter behavior: retry (models/utils/retry.py), response caching (cache_control.py), response "
            "parsing, cost/limit accounting. Improve robustness of model interactions or how the agent accounts for "
            "model failures."
        ),
        "allowed_files": ["src/minisweagent/models/litellm_model.py", "src/minisweagent/models/utils/retry.py",
                          "src/minisweagent/models/utils/cache_control.py"],
        "constraint": (
            " Return a source_patch modifying only model adapter behavior in src/minisweagent/models/*.py. Request the "
            "relevant source via inspect_files if needed. Keep unified-diff hunks whose old context is copied verbatim "
            "so they apply cleanly. Do not modify src/minisweagent/agents/default.py, the Docker environment, or "
            "checkpoint implementation."
        ),
        "signals": {"LimitsExceeded", "TimeExceeded"},
        "failure_modes": {"LimitsExceeded", "TimeExceeded"},
    },
}

# Backward-compat: the historical concrete directions map onto categories, so
# --legacy-order still reproduces the old strategy-001..005 semantics.
LEGACY_ORDER = ["agent_loop", "agent_loop", "prompts", "prompts", "agent_loop"]
LEGACY_FOCUS = {
    "agent_loop": "Improve the DefaultAgent control flow to counter the observed failure evidence.",
    "prompts": "Refine the agent's prompting to counter the observed failure evidence.",
}


def _anchor_signals(task_root: Path) -> dict:
    """Read anchors.json (signal -> count). Missing file -> empty."""
    try:
        anchors = json.loads((task_root / "analysis" / "baseline" / "anchors.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
    counts: dict = {}
    for a in anchors:
        s = a.get("signal")
        if s:
            counts[s] = counts.get(s, 0) + 1
    return counts


def score_categories(report: dict, signal_counts: dict, baseline_status: str):
    """Deterministically score every category against this task's evidence.
    Returns [(score, name, reasons)] sorted by descending score."""
    suspicious = len(report.get("suspicious_steps", []) or [])
    scored = []
    for rank, (name, c) in enumerate(CATEGORIES.items()):
        reasons, score = [], 0.0
        for sig, cnt in signal_counts.items():
            if sig in c["signals"]:
                score += float(cnt)
                reasons.append(f"{sig}x{cnt}")
        if baseline_status in c["failure_modes"]:
            score += 1.5
            reasons.append(f"baseline:{baseline_status}")
        if suspicious == 0 and name in ("prompts", "agent_loop"):
            score += 0.5
            reasons.append("no_anchor_general")
        score += (len(CATEGORIES) - rank) * 0.01  # stable tie-break
        scored.append((round(score, 4), name, reasons))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def select_categories(report: dict, signal_counts: dict, baseline_status: str, count: int,
                      force=None):
    """Pick `count` categories. If `force` is given, use it verbatim. Otherwise
    take the top-`count` by adaptive score. Returns [(name, description)] + trail."""
    if force:
        chosen = [(n, CATEGORIES[n]["description"]) for n in force if n in CATEGORIES]
        return chosen, [{"forced": True, "selection": force}]
    ranked = score_categories(report, signal_counts, baseline_status)
    trail = [{"score": s, "category": n, "reasons": r} for s, n, r in ranked]
    chosen = [(n, CATEGORIES[n]["description"]) for _, n, _ in ranked[:count]]
    return chosen, trail


CATEGORY_PLANNER = (
    "You are a repair-category planner for a coding-agent harness. Given the task, the trajectory analysis "
    "(suspicious steps and anomaly anchors), the baseline failure mode, and the history of categories already "
    "tried on this task, choose which modifiable categories the harness should be improved along. "
    "You choose CATEGORIES (modifiable surfaces), NOT concrete fixes: the Proposer will design the actual change "
    "from your chosen category's description plus the evidence. "
    "You may pick any subset of the available categories; prefer categories that target the dominant failure "
    "evidence, and avoid categories already tried without success (see history) so the search broadens rather "
    "than narrows. Return JSON only."
)


def _previous_attempts(task_root: Path) -> list[dict]:
    """Summarize categories already tried on this task and whether they resolved."""
    out = []
    for v in sorted((task_root / "repairs").glob("strategy-*")):
        sj = v / "strategy.json"
        if not sj.exists():
            continue
        try:
            s = json.loads(sj.read_text(encoding="utf-8"))
            rj = v / "reward.json"
            reward = json.loads(rj.read_text(encoding="utf-8")).get("reward") if rj.exists() else None
        except Exception:
            continue
        out.append({"strategy": v.name, "category": s.get("name"),
                    "resolved_reward": reward})
    return out


def plan_categories_llm(model, scope: str, task_root: Path, report: dict, signal_counts: dict,
                        baseline_status: str, count: int) -> tuple[list, list[dict]]:
    """Ask the LLM planner to choose categories. Returns [(name, description)] + trail.
    Falls back to deterministic selection if the planner fails."""
    menu = {name: {"description": c["description"], "allowed_files": c["allowed_files"]}
            for name, c in CATEGORIES.items()}
    payload = {
        "analysis_report": report,
        "signal_counts": signal_counts,
        "baseline_status": baseline_status,
        "previous_attempts": _previous_attempts(task_root),
        "available_categories": menu,
        "want_count": count,
    }
    contract = {
        "type": "object",
        "properties": {
            "categories": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string", "enum": list(CATEGORIES)},
                        "reasoning": {"type": "string", "maxLength": 400},
                    },
                    "required": ["category", "reasoning"],
                },
            }
        },
        "required": ["categories"],
    }

    def validator(value: dict) -> dict:
        if not isinstance(value, dict) or not isinstance(value.get("categories"), list):
            raise ValueError("Expected {\"categories\": [...]}")
        cleaned, seen = [], set()
        for item in value["categories"]:
            if not isinstance(item, dict):
                raise ValueError("Each choice must be an object")
            cat = str(item.get("category", "")).strip()
            if cat not in CATEGORIES:
                raise ValueError(f"category must be one of {list(CATEGORIES)}, got {cat!r}")
            if cat in seen:
                continue
            seen.add(cat)
            cleaned.append({"category": cat, "reasoning": str(item.get("reasoning", ""))[:400]})
        if not cleaned:
            raise ValueError("Planner returned no categories")
        return {"categories": cleaned[:count]}

    prompt = CATEGORY_PLANNER + " Output contract: " + json.dumps(contract)
    try:
        result = model.scope(f"{scope}:category_planner")(
            "plan_categories", "category_planner", prompt, payload, validator)
        cats = result["categories"]
    except Exception as error:
        chosen, trail = select_categories(report, signal_counts, baseline_status, count)
        trail = [{"llm_failed": type(error).__name__, "fallback": "deterministic"}] + trail
        return chosen, trail

    chosen, trail = [], []
    for c in cats[:count]:
        name = c["category"]
        chosen.append((name, CATEGORIES[name]["description"]))
        trail.append({"category": name, "reasoning": c["reasoning"]})
    if len(chosen) < count:  # top up deterministically
        ranked = score_categories(report, signal_counts, baseline_status)
        have = {n for n, _ in chosen}
        for _, n, _ in ranked:
            if n not in have:
                chosen.append((n, CATEGORIES[n]["description"]))
                trail.append({"category": n, "topped_up": True})
                if len(chosen) >= count:
                    break
    return chosen, trail


def base_url(value: str) -> str:
    return value.removesuffix("/chat/completions").rstrip("/")



def patch_path_for_validation(diff: str, root: Path) -> Path:
    patch = root / "candidate.diff"
    patch.write_text(diff)
    return patch


def _path_allowed(path: str, allowed: set) -> bool:
    """A patched path is allowed if it equals or lives under an allowed entry.
    Allowed entries may be a file ('src/.../default.py') or a dir ('src/.../utils')."""
    for entry in allowed:
        if path == entry or path.startswith(entry.rstrip("/") + "/"):
            return True
    return False


def _read_category_sources(allowed: set, framework_source: Path) -> dict:
    """Read up to 6 source files for the category's allowed set, to pre-seed the
    proposer context. Dirs are expanded to their .py/.yaml files (capped)."""
    files = []
    for entry in sorted(allowed):
        root = framework_source / entry
        if root.is_file():
            files.append(entry)
        elif root.is_dir():
            files.extend(sorted(p.relative_to(framework_source).as_posix()
                                for p in root.rglob("*")
                                if p.suffix in {".py", ".yaml", ".yml"} and "__pycache__" not in p.parts))
    out = {}
    for rel in files[:6]:
        try:
            out[rel] = (framework_source / rel).read_text(encoding="utf-8")
        except Exception:
            continue
    return out


def normalize_patch_hunks(diff: str, source_root: Path) -> str:
    lines = diff.splitlines()
    output = []
    current_path = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("+++ b/"):
            current_path = line[6:]
            output.append(line)
            i += 1
            continue
        if not line.startswith("@@ "):
            output.append(line)
            i += 1
            continue
        match = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)", line)
        if not match or not current_path:
            raise ValueError("Malformed or pathless unified diff hunk")
        body = []
        j = i + 1
        while j < len(lines) and not lines[j].startswith("@@ ") and not lines[j].startswith("--- a/") and not lines[j].startswith("+++ b/"):
            body.append(lines[j])
            j += 1
        old_lines = [item[1:] for item in body if item.startswith((" ", "-"))]
        new_count = sum(item.startswith((" ", "+")) for item in body)
        source_file = source_root / current_path
        if not source_file.exists():
            raise ValueError(f"Patch creates a new file {current_path!r}; only existing files may be modified. "
                             "Restrict the change to files already present in the harness source.")
        source = source_file.read_text(encoding="utf-8").splitlines()
        matches = [start for start in range(len(source) - len(old_lines) + 1)
                   if source[start:start + len(old_lines)] == old_lines]
        if current_path == "src/minisweagent/agents/default.py" and any(line.strip().startswith("def execute_actions(") for line in old_lines):
            if current_path != "src/minisweagent/agents/default.py" or not any(line.strip().startswith("def execute_actions(") for line in old_lines):
                raise ValueError(f"Diff context for {current_path} matched {len(matches)} source locations")
            proposed_lines = [item[1:] for item in body if item.startswith((" ", "+"))]
            method_start = next((k for k,line in enumerate(proposed_lines) if line.strip().startswith("def execute_actions(")), None)
            if method_start is None:
                raise ValueError("The patch does not provide the complete execute_actions method")
            method_end = next((k for k in range(method_start+1,len(proposed_lines)) if proposed_lines[k].startswith("    def ")), len(proposed_lines))
            replacement = proposed_lines[method_start:method_end]
            if not any("return " in line for line in replacement) or not any("self.env.execute" in line for line in replacement):
                raise ValueError("The patch must preserve a complete execute_actions implementation")
            if replacement and replacement[-1].strip():
                replacement.append("")
            actual_start = next(k for k,line in enumerate(source) if line.startswith("    def execute_actions("))
            actual_end = next((k for k in range(actual_start+1,len(source)) if source[k].startswith("    def ")), len(source))
            updated_source = source[:actual_start] + replacement + source[actual_end:]
            diff_lines = list(difflib.unified_diff(
                source, updated_source,
                fromfile="a/" + current_path, tofile="b/" + current_path,
                n=3, lineterm=""))
            output = ["diff --git a/" + current_path + " b/" + current_path] + diff_lines
            normalized = "\n".join(output) + "\n"
            try:
                subprocess.run(["git", "apply", "--check", "-"], cwd=source_root, input=normalized,
                               text=True, capture_output=True, check=True, timeout=30)
            except subprocess.CalledProcessError as error:
                raise ValueError("Rebuilt source patch still does not apply cleanly: " + error.stderr[-500:]) from None
            return normalized
        if len(matches) != 1:
            raise ValueError(f"Diff context for {current_path} matched {len(matches)} source locations")
        old_start = matches[0] + 1
        old_count = len(old_lines)
        output.append(f"@@ -{old_start},{old_count} +{old_start},{new_count} @@{match.group(5)}")
        output.extend(body)
        i = j
    normalized = "\n".join(output) + "\n"
    try:
        subprocess.run(["git", "apply", "--check", "-"], cwd=source_root, input=normalized,
                       text=True, capture_output=True, check=True, timeout=30)
    except subprocess.CalledProcessError as error:
        raise ValueError("Normalized diff does not apply cleanly: " + (error.stderr or "")[-500:]) from None
    return normalized

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.home() / "agent_checkpoint")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--version-prefix", default="evo-")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--start-index", type=int, default=1,
                        help="1-based index into the LEGACY ordered focus list (used only with --legacy-order)")
    parser.add_argument("--legacy-order", action="store_true",
                        help="Use the fixed historical FOCUSES order (strategy-001..005 semantics) instead of adaptive selection")
    parser.add_argument("--selector", choices=["deterministic", "llm"], default="deterministic",
                        help="Direction selector: deterministic (evidence scoring) or llm (planner reads evidence, may invent new directions)")
    parser.add_argument("--directions", nargs="*", default=None,
                        help="Force an explicit list of directions (manual override), e.g. --directions prompt_refinement observation_format")
    parser.add_argument("--framework-source", type=Path, default=Path.home() / "agent_checkpoint/agent-checkpoint-core-main")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    row = next(item for item in rows if item["instance_id"] == args.instance)
    task_root = args.root / "tasks" / args.instance
    analysis = task_root / "analysis" / "baseline"
    report = json.loads((analysis / "analysis_report.json").read_text())
    steps = json.loads((analysis / "steps.json").read_text())
    tree = TaskArtifactTree(args.root, args.instance, args.framework_source)
    tree.initialize(row)
    endpoint = {"model": os.environ["BINGXING_MODEL"], "base_url": base_url(os.environ["BINGXING_URL"])}
    model = SearchModel(task_root / "evolver" / "role-interactions", endpoint, retries=2, maximum=100, timeout=180)
    context = {
        "task": row["problem_statement"],
        "analysis_report": report,
        "suspicious_step_evidence": [
            {
                "step_id": step.get("step_id"),
                "assistant_text": step.get("assistant_text", "")[:500],
                "tool_calls": [
                    {"tool": call.get("tool"), "command": call.get("command", "")[:300]}
                    for call in step.get("tool_calls", [])[:3]
                ],
                "observations": [
                    {"returncode": obs.get("returncode"), "text": obs.get("summary", obs.get("text", ""))[:600]}
                    for obs in step.get("observations", [])[:3]
                ],
            }
            for step in steps if step.get("step_id") in {
                sid for item in report["suspicious_steps"][:2]
                for sid in [item["source_step_id"], *item.get("evidence_step_ids", [])]
            }
        ],
        "parent": {
            "files": ["src/minisweagent/agents/default.py"],
            "excerpts": {"src/minisweagent/agents/default.py":
                (args.framework_source / "src/minisweagent/agents/default.py").read_text()},
        },
        "output_contract": Proposal.model_json_schema(),
    }
    os.environ["MINI_EVOLVER_API_KEY"] = os.environ["BINGXING_TOKEN"]
    generated = []

    # --- category selection: legacy | deterministic | llm ---
    if args.legacy_order:
        start = args.start_index
        cat_names = LEGACY_ORDER[start - 1: start - 1 + args.count]
        trail = [{"legacy_order": True, "selection": cat_names}]
        selection = [(n, LEGACY_FOCUS.get(n, CATEGORIES[n]["description"])) for n in cat_names]
    else:
        signal_counts = _anchor_signals(task_root)
        try:
            baseline_status = json.loads(
                (task_root / "baseline" / "run-summary.json").read_text(encoding="utf-8")).get("status", "")
        except Exception:
            baseline_status = ""
        if args.directions:
            cat_names = [n for n in args.directions if n in CATEGORIES]
            chosen = [(n, CATEGORIES[n]["description"]) for n in cat_names]
            trail = [{"forced": True, "selection": cat_names}]
        elif args.selector == "llm":
            chosen, trail = plan_categories_llm(
                model, f"{args.instance}:{args.version_prefix}plan", task_root, report,
                signal_counts, baseline_status, args.count)
            cat_names = [name for name, _ in chosen]
        else:  # deterministic
            chosen, trail = select_categories(report, signal_counts, baseline_status, args.count)
            cat_names = [name for name, _ in chosen]
        selection = [(name, CATEGORIES[name]["description"]) for name in cat_names]
        start = 1  # adaptive selections are numbered strategy-001.. in chosen order
    # Persist the selection audit so every adaptive choice is reproducible.
    audit_dir = task_root / "evolver" / "direction-selection"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / f"{args.version_prefix}selection.json").write_text(
        json.dumps({"instance": args.instance, "count": args.count, "selector": args.selector,
                    "selection": cat_names, "trail": trail,
                    "signal_counts": _anchor_signals(task_root)}, ensure_ascii=False, indent=2))
    print(json.dumps({"selected": cat_names, "trail": trail}, ensure_ascii=False, indent=2), flush=True)

    for number, (name, focus) in enumerate(selection, start):
        version = f"{args.version_prefix}{number:03}"
        if (task_root / "repairs" / version / "strategy.json").exists():
            continue
        category = CATEGORIES[name]
        allowed = set(category["allowed_files"])
        constraint = category["constraint"]
        prompt = (PROPOSE_A + " Required modification category: " + name + ". " + focus + constraint +
                  " In this framework, task submission is signaled only when a shell command output begins with the exact line COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT and has returncode 0; tool actions are dictionaries with a command field. Ground the change in the supplied suspicious-step evidence. You must design the concrete change yourself; do not assume a specific fix was prescribed. Do NOT create new files; modify only files already present in the supplied or inspected source.")
        payload = context | {"strategy_name": name, "strategy_focus": focus, "category": name,
                             "allowed_files": sorted(allowed)}
        # Supply the allowed source files so the proposer need not inspect them.
        payload.setdefault("requested_source", {}).update(
            _read_category_sources(allowed, args.framework_source))
        call = model.scope(f"{args.instance}:{version}:compile_retry_validation")

        def validator(value: dict) -> dict:
            if "inspect_files" in value:
                return {"inspect_files": value["inspect_files"]}
            normalized = dict(value)
            evidence = normalized.get("evidence")
            if isinstance(evidence, dict):
                evidence = dict(evidence)
                if "contains" not in evidence and isinstance(evidence.get("text"), str):
                    evidence["contains"] = evidence.pop("text")
                if (evidence.get("role") not in {"user", "system", "assistant", "tool", "exit"}
                        or not isinstance(evidence.get("contains"), str)
                        or not 1 <= len(evidence["contains"]) <= 500):
                    normalized.pop("evidence", None)
                else:
                    normalized["evidence"] = evidence
            proposal = validate(normalized)
            if proposal.get("hook") != "source_patch":
                raise ValueError("This experiment requires a source_patch")
            changed = []
            for line in proposal["diff"].splitlines():
                if line.startswith("+++ b/"):
                    changed.append(line[6:])
            if any(path == protected or path.startswith(protected + "/")
                   for path in changed for protected in PROTECTED_CHECKPOINT_PATHS):
                raise ValueError("Checkpoint framework paths are protected")
            bad = [p for p in changed if not _path_allowed(p, allowed)]
            if bad:
                raise ValueError(f"Patch modifies files outside category {name!r} allowed set: {bad}")
            proposal["diff"] = normalize_patch_hunks(proposal["diff"], args.framework_source)
            # Stage the whole src/minisweagent tree, apply the patch, compile every changed .py.
            with tempfile.TemporaryDirectory() as temporary:
                staged = Path(temporary)
                shutil.copytree(args.framework_source / "src", staged / "src",
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                subprocess.run(["git", "apply", str(patch_path_for_validation(proposal["diff"], staged))],
                               cwd=staged, check=True)
                for rel in changed:
                    if rel.endswith(".py"):
                        compiled = staged / rel
                        try:
                            compile(compiled.read_text(encoding="utf-8"), str(compiled), "exec")
                        except SyntaxError as error:
                            raise ValueError(f"Generated candidate has invalid Python syntax in {rel}: {error}") from error
            return proposal

        for inspection in range(4):
            proposal = call("proposal" if not inspection else f"proposal:inspect:{inspection}",
                            "proposer_a", prompt, payload, validator)
            if "inspect_files" not in proposal:
                break
            payload.setdefault("requested_source", {}).update(
                read_sources(proposal["inspect_files"], args.framework_source)
            )
        else:
            raise RuntimeError(f"inspection budget exhausted for {version}")
        target = tree.create_repair(version, "baseline", {
            "name": name, "focus": focus, "proposal": proposal, "generation_status": "evolver_proposer",
            "source_step_id": (report["suspicious_steps"][0]["source_step_id"]
                               if report.get("suspicious_steps") else 1),
        })
        patch_path = target / "proposal.diff"
        patch_path.write_text(proposal["diff"])
        try:
            subprocess.run(["git", "apply", "--check", str(patch_path)], cwd=target / "agent-framework", check=True)
            subprocess.run(["git", "apply", str(patch_path)], cwd=target / "agent-framework", check=True)
        except subprocess.CalledProcessError as error:
            raise ValueError("Generated proposal diff does not apply to the framework tree: "
                             + (error.stderr or "")[-500:]) from None
        tree.verify_checkpoint_framework(version)
        generated.append({"version": version, "name": name, "path": str(target)})
    print(json.dumps(generated, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
