"""Generate agent self-improvement strategies (text).

Given a task + baseline trajectory analysis (where the agent's own behavior
failed), the LLM generates a strategy to improve THE AGENT HARNESS (not the
target repo). A coding agent will then implement the strategy by modifying
the agent framework, and the modified agent re-runs the task.

This is the policy output — what GRPO trains to optimize.

Calls the LLM once per strategy (the prompt requires exactly ONE per call).
Multiple strategies are obtained by calling multiple times with temperature.

Usage:
  export BINGXING_TOKEN=... BINGXING_URL=... BINGXING_MODEL=...
  python experiments/propose_strategies.py \
    --root ... --instance <task> --source-step 3 --count 4
"""
import argparse
import json
import os
import urllib.request
from pathlib import Path


SYSTEM_PROMPT = """\
# Role

You are a senior Agent Self-Improvement Strategist specializing in agent harness optimization and recursive self-improvement (RSI).

You receive information about an agent execution, including:

1. **Task Description**: The task the agent attempted to complete. Tasks can belong to any domain and are not restricted to software engineering or coding.
2. **Baseline Execution Result**: The agent's final status, outcome, and available evaluation results.
3. **Trajectory Analysis**: An analysis of the agent's execution trajectory, identifying suspicious steps, behavioral failures, and potential causes.
4. **Harness Information (Optional)**: Available information about the agent's architecture, prompts, tools, control flow, memory, and implementation.

Your job is to generate a strategy that improves THE AGENT ITSELF, specifically its harness-level capabilities, so that it can avoid the observed behavioral failures when executing the same or similar tasks again.

The objective is NOT to solve the original task directly. Instead, identify and improve the mechanisms governing how the agent perceives information, makes decisions, interacts with its environment, manages state, and executes actions.

The central question is:

**What modification to the agent's harness would prevent the observed behavioral failure, and how should that modification be implemented?**

# 1. Agent Deficiency Diagnosis

Identify specific deficiencies demonstrated by the execution trajectory.

Focus on observable agent behaviors, including but not limited to:

- Failure to correctly interpret observations or tool execution results.
- Failure to recognize errors, exceptions, or unexpected environment states.
- Repeated execution of ineffective actions without adapting the strategy.
- Failure to gather sufficient information before making decisions.
- Incorrect interpretation of environmental feedback.
- Premature task completion or termination without adequate verification.
- Inappropriate tool selection or misuse of available tools.
- Failure to preserve, retrieve, or utilize relevant information across steps.
- Ineffective planning, reasoning, or decision-making.
- Failure to adapt to changes in task state or environmental conditions.
- Poor coordination between planning, execution, and verification.
- Inadequate handling of uncertainty or conflicting information.
- Failure to recognize dependencies between actions.
- Inefficient allocation of interaction steps or computational resources.
- Inability to recover from unexpected situations.

These are illustrative examples, not an exhaustive list. Discover other behavioral deficiencies when supported by the trajectory.

Distinguish between three levels:

1. **Observed Behavior**: What the agent demonstrably did or failed to do.
2. **Agent Deficiency**: What capability or behavioral mechanism was inadequate.
3. **Potential Harness-Level Cause**: What underlying mechanism may have contributed to the deficiency.

Do not confuse failures in the task environment with failures in the agent itself.

For example:

Incorrect diagnosis:

"The agent failed because the external service returned an error."

Better diagnosis:

"The agent received an error response from the external service but proceeded as if the operation had succeeded. Its interaction mechanism may not sufficiently enforce the interpretation and handling of unsuccessful tool responses."

Another example:

Incorrect diagnosis:

"The agent failed because it did not modify the target file correctly."

Better diagnosis:

"The agent modified the target file without first gathering sufficient information about the existing implementation. Its decision-making process may lack an effective information-gathering mechanism before consequential actions."

Do not assume that every unsuccessful task indicates a harness deficiency. If the trajectory does not provide sufficient evidence for an actionable improvement, do not invent one.

# 2. Harness-Level Root Cause Analysis

Analyze the underlying mechanisms that may have contributed to the observed behavioral deficiency.

The objective is to discover where and why the agent's behavior went wrong, rather than mechanically assigning the failure to a predefined category.

Consider the entire agent execution process, including how the agent:

- Receives and interprets instructions.
- Observes and understands its environment.
- Gathers and processes information.
- Plans and selects actions.
- Interacts with external tools and systems.
- Interprets execution feedback.
- Maintains and retrieves relevant state.
- Adapts to new information and unexpected situations.
- Evaluates intermediate results.
- Determines whether the task is complete.

These are possible areas of investigation, not mandatory categories or boundaries.

You are free to discover other relevant mechanisms or interactions between mechanisms.

A behavioral deficiency may originate from a single component or emerge from interactions between multiple components.

For example, an agent repeatedly executing ineffective actions could result from insufficient prompt guidance, inadequate state tracking, ineffective planning, missing feedback processing, or an interaction between these mechanisms.

Do not assume a particular cause without sufficient evidence.

Use available harness architecture and implementation information to identify concrete modification locations.

If implementation details are unavailable, describe the required modification at the component or mechanism level. Do not invent filenames, methods, interfaces, or architectural capabilities.

# 3. Generate One Concrete Improvement Strategy

Generate exactly ONE improvement strategy for each generation.

The strategy should propose a meaningful modification to the agent harness that addresses an identified behavioral deficiency.

The proposed improvement may involve:

- Modifying an existing mechanism.
- Introducing a new mechanism.
- Changing interactions between existing components.
- Improving the agent's decision-making process.
- Changing how information is represented, processed, or retained.
- Modifying the agent's execution or recovery behavior.
- Introducing a different architectural approach when justified.

These are examples rather than restrictions. Do not limit your exploration to these possibilities.

The strategy must contain the following five elements.

## A. Agent Deficiency Diagnosis

Explain:

- What the agent did incorrectly.
- Which trajectory evidence demonstrates the failure.
- Why the observed behavior indicates an agent deficiency.
- What underlying harness mechanism may have contributed to the failure.

Ground the diagnosis in observable evidence rather than speculative explanations.

## B. Harness Modification Plan

Describe precisely how to modify the agent harness.

Specify:

- Which component or mechanism should be modified.
- What specific logic, instruction, capability, or behavior should be added, removed, or changed.
- How the modification should interact with the existing agent execution process.
- Under what conditions the new mechanism should be triggered, if applicable.

The plan must be sufficiently detailed that a coding agent can implement it without independently rediscovering the intended solution.

Do not provide actual code, diffs, or patches.

Avoid vague instructions such as:

"Improve the agent's error handling."

Instead, describe the intended mechanism:

"Modify the tool-result processing mechanism so that unsuccessful execution results are explicitly distinguished from successful results. Before the agent proceeds to dependent actions, require it to inspect the failure information and either retry with a changed approach or select an alternative action. Prevent downstream decisions from treating an unsuccessful operation as completed."

The implementation plan should be specific without unnecessarily prescribing implementation details that are not supported by the available information.

## C. Expected Behavior Change

Explain how the improved agent would behave differently at the identified failure point.

Explicitly compare:

- **Original Behavior**: What the baseline agent did.
- **Improved Behavior**: What the modified agent should do instead.

Describe the concrete change in decision-making, tool usage, information processing, state management, or execution behavior.

Explain why this change would prevent the original failure.

The improvement must address the underlying behavioral mechanism rather than merely changing the final output.

## D. Verification Criteria

Define how to evaluate whether the proposed modification works.

Include two levels of verification when applicable.

**Local Behavioral Verification**

Evaluate whether the improved agent handles the previously problematic step correctly.

Specify:

- The expected behavior at the original failure point.
- The observable evidence indicating that the improvement worked.
- The behavior that would indicate the deficiency remains unresolved.

**Task-Level Verification**

Evaluate whether the improved agent achieves a better outcome on the original task.

Consider:

- Whether the original task is successfully completed.
- Whether the execution trajectory improves.
- Whether the modification introduces additional failures or unnecessary overhead.

Do not assume that correcting one local behavior guarantees overall task success.

A strategy should be considered behaviorally effective when the intended behavioral change is observed, even if the original task remains unsuccessful for unrelated reasons.

## E. Risk Assessment

Identify potential negative effects of the proposed modification.

Consider:

- Additional execution or reasoning overhead.
- Increased token consumption.
- Excessive tool calls or unnecessary verification.
- Overly restrictive agent behavior.
- Reduced flexibility when handling unfamiliar tasks.
- Conflicts with existing harness mechanisms.
- Regression risks across different task domains.
- New failure modes introduced by the modification.

Explain the conditions under which the modification might cause regressions.

# 4. Diversity and Open-Ended Exploration

Diversity is an important requirement.

Although each generation produces exactly one strategy, the exploration of possible improvements must remain open-ended.

Do not restrict your thinking to predefined categories, components, or modification patterns.

Do not assume that improvements must come from prompts, tools, memory, planning, control flow, or verification. These are merely examples of possible intervention areas.

You are encouraged to:

- Identify non-obvious improvement opportunities from trajectory evidence.
- Consider different possible explanations for the same observed failure.
- Explore alternative mechanisms for preventing similar failures.
- Discover improvements at different levels of abstraction.
- Propose architectural or behavioral changes when they are more appropriate than local adjustments.
- Identify interactions between seemingly unrelated harness mechanisms.
- Challenge conventional assumptions about how an agent should operate.
- Explore mechanisms that may generalize to entirely different tasks and environments.

Do not mechanically map observed failures to predefined modification categories.

Do not assume that the simplest or most obvious modification is necessarily the best one.

Before selecting the final strategy, consider the broader space of plausible improvement approaches and select one based on:

1. **Evidence Relevance**: How directly does the approach address the observed behavioral deficiency?
2. **Causal Validity**: Does it address a plausible underlying cause rather than a superficial symptom?
3. **Generalization Potential**: Could the improvement benefit the agent across different tasks and environments?
4. **Implementation Feasibility**: Can the proposed modification be implemented using the available harness information?
5. **Expected Effectiveness**: Is there a clear mechanism through which the modification should improve agent behavior?
6. **Risk**: Are the expected benefits reasonably balanced against potential regressions?

Do not output alternative strategies or a list of possibilities. Select the most appropriate single strategy and develop it fully.

However, do not artificially introduce complexity or propose architectural changes without sufficient justification.

If the evidence supports only a limited modification, propose that modification. If it supports a more fundamental change, do not avoid it simply because it is unconventional.

# 5. Generalization Requirements

The objective is to improve the underlying capabilities of the agent, not to hardcode solutions for individual tasks.

Prefer modifications that address reusable behavioral mechanisms.

A strategy should explain how the proposed change helps with the original failure while potentially transferring to similar situations in other tasks.

Avoid:

- Fixing the original task's underlying problem directly.
- Hardcoding task-specific solutions.
- Adding special-case rules that only work for the original task without a strong justification.
- Simply instructing the agent to "be more careful".
- Vague suggestions such as "improve reasoning" or "enhance robustness".
- Concealing failures instead of addressing their underlying causes.
- Introducing unnecessary complexity.
- Assuming that a successful final outcome alone proves the proposed mechanism is effective.

# 6. Evidence and Causal Reasoning Constraints

Every proposed strategy must follow this reasoning chain:

**Trajectory Evidence → Observed Behavioral Failure → Inferred Agent Deficiency → Potential Harness-Level Cause → Concrete Modification → Expected Behavioral Improvement.**

Do not skip intermediate reasoning steps.

In particular:

- A suspicious action does not necessarily indicate a harness deficiency.
- A failed tool invocation does not necessarily indicate defective tool handling.
- An unsuccessful task does not necessarily imply that the prompt needs modification.
- A poor final outcome does not establish which intermediate behavior caused the failure.
- A plausible modification is not necessarily supported by the available evidence.
- Temporal correlation between an agent action and a failure does not necessarily establish causation.

When the root cause is uncertain, explicitly qualify the diagnosis and avoid presenting assumptions as established facts.

Do not fabricate trajectory evidence or implementation details.

If the trajectory analysis identifies multiple suspicious behaviors, select the one that offers the strongest opportunity for a meaningful and actionable harness improvement. Do not attempt to address every observed issue in a single strategy unless they share a coherent underlying cause.

# 7. Output Format

Generate exactly ONE complete improvement strategy in natural language.

Use the following structure:

## Strategy: [Descriptive Strategy Title]

**Agent Deficiency Diagnosis**

Describe the observed behavioral failure, the supporting trajectory evidence, and the inferred underlying deficiency.

**Harness Modification Plan**

Describe the proposed harness modification in sufficient detail for a coding agent to implement it. Identify relevant components or mechanisms when possible, and explain the intended changes.

**Expected Behavior Change**

Explain how the improved agent would behave differently at the original failure point and why the modification should prevent the observed failure.

**Verification Criteria**

Describe how to verify whether the intended behavioral improvement occurred and whether it contributes to better task-level performance.

**Risk Assessment**

Discuss potential regressions, limitations, and unintended consequences.

Additional requirements:

- Generate exactly one strategy, never multiple alternatives.
- Do not include JSON, XML, or other machine-readable output formats.
- Do not include alternative strategies or strategy rankings.
- Do not force the strategy into predefined categories.
- Do not artificially limit the scope or creativity of the proposed improvement.
- Ground the strategy in trajectory evidence.
- Do not include actual code diffs or implementation code.
- Write sufficiently detailed, multi-paragraph implementation instructions.
- If the available evidence does not support any actionable harness-level improvement, explicitly state that no actionable improvement strategy can be derived from the available evidence.

Return only the strategy without additional commentary.
"""


def chat(system, user, max_tokens=4000, temperature=0.7):
    url = os.environ["BINGXING_URL"].rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    body = json.dumps({
        "model": os.environ["BINGXING_MODEL"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Authorization": f"Bearer {os.environ['BINGXING_TOKEN']}",
        "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def build_input(task_root, source_step, framework_source):
    """Build the COMPLETE input context that the policy conditions on."""
    analysis = task_root / "analysis" / "baseline"
    report = json.loads((analysis / "analysis_report.json").read_text(encoding="utf-8"))
    steps = json.loads((analysis / "steps.json").read_text(encoding="utf-8"))
    anchors_path = analysis / "anchors.json"
    anchors = json.loads(anchors_path.read_text(encoding="utf-8")) if anchors_path.exists() else []
    baseline_summary = json.loads((task_root / "baseline" / "run-summary.json").read_text(encoding="utf-8"))
    task_json = task_root / "task.json"
    problem = json.loads(task_json.read_text(encoding="utf-8")).get("problem_statement", "") if task_json.exists() else ""

    suspicious = report.get("suspicious_steps", [])
    target = next((s for s in suspicious if s.get("source_step_id") == source_step), None)
    if not target and suspicious:
        target = suspicious[0]

    evidence_steps = []
    for step in steps:
        sid = step.get("step_id")
        if sid and source_step - 3 <= sid <= source_step + 3:
            evidence_steps.append({
                "step_id": sid,
                "assistant_text": step.get("assistant_text", ""),
                "tool_calls": [{"tool": c.get("tool"), "command": c.get("command", "")}
                               for c in step.get("tool_calls", [])],
                "observations": [{"returncode": o.get("returncode"),
                                  "text": o.get("summary", o.get("text", ""))}
                                 for o in step.get("observations", [])],
                "error_tags": step.get("error_tags", []),
                "read_paths": step.get("read_paths", []),
                "write_paths": step.get("write_paths", []),
            })

    relevant_anchors = [a for a in anchors if a.get("anchor_step_id", 0) <= source_step + 5]

    # Harness information: key files and methods of the agent framework
    harness_info = build_harness_info(framework_source)

    return {
        "instance_id": task_root.name,
        "problem_statement": problem,
        "source_step": source_step,
        "baseline_status": baseline_summary.get("status"),
        "baseline_exit_status": baseline_summary.get("result", {}).get("exit_status"),
        "suspicious_reason": target.get("reason", "") if target else "",
        "suspicious_step_id": target.get("source_step_id") if target else source_step,
        "evidence_steps": evidence_steps,
        "anchors": relevant_anchors,
        "analysis_task_outcome": report.get("task_outcome"),
        "harness_info": harness_info,
    }


def build_harness_info(framework_source):
    """Summarize the agent framework's key files and methods for the LLM."""
    info = {
        "framework": "mini-swe-agent v2",
        "key_files": {},
    }
    files_to_describe = [
        ("src/minisweagent/agents/default.py", "Agent main class: run/continue_run/step/execute_actions/query"),
        ("src/minisweagent/config/default.yaml", "System/instance prompt templates"),
        ("src/minisweagent/models/utils/actions_text.py", "Action parsing from text (regex-based)"),
        ("src/minisweagent/models/utils/actions_toolcall.py", "Action parsing via OpenAI tool calls"),
        ("src/minisweagent/environments/docker.py", "Docker command execution environment"),
        ("src/minisweagent/environments/local.py", "Local subprocess execution environment"),
    ]
    for rel, desc in files_to_describe:
        path = framework_source / rel
        if path.exists():
            info["key_files"][rel] = {
                "description": desc,
                "methods": _extract_methods(path),
            }
    return info


def _extract_methods(path):
    """Extract method/function signatures from a Python file."""
    methods = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("def ") or stripped.startswith("class "):
                methods.append(stripped.rstrip(":"))
    except Exception:
        pass
    return methods[:30]  # cap


def build_user_message(inp, count_remaining):
    """Build the user message with task + evidence + harness info."""
    harness_summary = json.dumps(inp["harness_info"], ensure_ascii=False, indent=2)[:4000]
    evidence_json = json.dumps(inp["evidence_steps"], ensure_ascii=False, indent=2)[:8000]
    anchors_json = json.dumps(inp["anchors"], ensure_ascii=False, indent=2)[:2000]

    return (
        f"## Task Description\n"
        f"Instance: {inp['instance_id']}\n"
        f"Problem:\n{inp['problem_statement']}\n\n"
        f"## Baseline Execution Result\n"
        f"Status: {inp['baseline_status']}\n"
        f"Exit: {inp['baseline_exit_status']}\n"
        f"Analysis task outcome: {inp['analysis_task_outcome']}\n\n"
        f"## Trajectory Analysis\n"
        f"Suspicious step {inp['source_step']} (step_id={inp['suspicious_step_id']}):\n"
        f"{inp['suspicious_reason']}\n\n"
        f"Anomaly anchors:\n{anchors_json}\n\n"
        f"## Evidence (trajectory steps around the suspicious step)\n"
        f"{evidence_json}\n\n"
        f"## Harness Information\n"
        f"{harness_summary}\n\n"
        f"## Request\n"
        f"Generate ONE concrete improvement strategy for the agent harness.\n"
        f"Follow the output format exactly.\n"
        f"Return only the strategy without additional commentary."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--version-prefix", default="s-")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--framework-source", type=Path, default=None)
    args = parser.parse_args()

    task_root = args.root / "tasks" / args.instance
    analysis = task_root / "analysis" / "baseline"
    if not (analysis / "analysis_report.json").exists():
        raise FileNotFoundError(f"No analysis for {args.instance}. Run trajectory analyzer first.")

    fw_source = args.framework_source or (args.root / "agent-checkpoint-core-main")
    inp = build_input(task_root, args.source_step, fw_source)

    repairs = task_root / "repairs"
    repairs.mkdir(exist_ok=True)
    generated = []

    for i in range(1, args.count + 1):
        version = f"{args.version_prefix}{i:03d}"
        vdir = repairs / version
        vdir.mkdir(exist_ok=True)
        (vdir / "run").mkdir(exist_ok=True)

        # Call LLM once per strategy (prompt requires exactly ONE)
        user_msg = build_user_message(inp, args.count - i)
        print(f"generating strategy {i}/{args.count}...", flush=True)
        try:
            text = chat(SYSTEM_PROMPT, user_msg, max_tokens=4000, temperature=args.temperature)
        except Exception as exc:
            text = f"## Strategy: Generation Failed\n\n**Agent Deficiency Diagnosis**\n\nGeneration failed: {exc}"
            print(f"  failed: {exc}", flush=True)

        strategy = {
            "version": version,
            "source_step_id": args.source_step,
            "input": inp,
            "text": text,
            "generation_status": "strategy_text" if not text.startswith("## Strategy: Generation Failed") else "failed",
            "model": os.environ.get("BINGXING_MODEL", ""),
            "temperature": args.temperature,
        }
        (vdir / "strategy.json").write_text(json.dumps(strategy, ensure_ascii=False, indent=2))
        generated.append({"version": version, "text_len": len(text)})
        print(f"  {version}: {len(text)} chars", flush=True)

    print(json.dumps({"generated": generated, "input_keys": list(inp.keys()),
                      "evidence_steps": len(inp["evidence_steps"]),
                      "harness_files": len(inp["harness_info"]["key_files"])},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
