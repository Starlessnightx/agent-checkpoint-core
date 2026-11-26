"""Measure real replay costs at a deliberately exercised repeated-error hook."""
import json
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import forkevo_constructed as harness

harness.OUT = harness.OUT.with_name("forkevo-trigger-controlled")
harness.LIMIT = 7


def prefix(work, scene):
    state = harness.fixture(work, scene)
    for _ in range(2):
        start = time.monotonic()
        result = harness.shell(work, "python3 project.py")
        elapsed = time.monotonic() - start
        output = result.stdout + result.stderr
        assert result.returncode != 0
        error = [result.returncode, output.strip()]
        state["triggered"] = error == state["last_error"]
        state["last_error"] = error
        state["tool_seconds"] += elapsed
        state["messages"].extend([
            {"role":"assistant", "content":json.dumps({"command":"python3 project.py"})},
            {"role":"user", "content":f"Exit {result.returncode}\n{output}"}])
        state["events"].append({"origin":"harness-bootstrap","command":"python3 project.py",
                                "returncode":result.returncode,"output":output,"seconds":elapsed})
    assert state["triggered"]
    return state


def execute(scene, rep, phase):
    root = harness.OUT / phase / f"{scene}-{rep}"
    if (root/"result.json").exists():
        return json.loads((root/"result.json").read_text())
    if root.exists():
        root.rename(root.with_name(root.name+f"-incomplete-{time.time_ns()}"))
    root.mkdir(parents=True)
    started = time.monotonic()
    snapshot_seconds = restore_seconds = 0.0
    shared_state = None
    if phase != "full":
        shared = root/"prefix"
        shared_state = prefix(shared,scene)
        tick = time.monotonic()
        (root/"checkpoint.json").write_text(json.dumps(shared_state))
        snapshot = root/"snapshot"
        shutil.copytree(shared,snapshot,symlinks=True)
        snapshot_seconds = time.monotonic()-tick
    arms={}
    prefix_tools=[]
    order = random.Random(f"arms-{scene}-{rep}").sample(("H0","H1"),2)
    for arm in order:
        work=root/arm
        if shared_state is None:
            state=prefix(work,scene)
            prefix_tools.append(state["tool_seconds"])
        else:
            tick=time.monotonic()
            shutil.copytree(snapshot,work,symlinks=True)
            state=json.loads((root/"checkpoint.json").read_text())
            restore_seconds+=time.monotonic()-tick
        before=state["tool_seconds"]
        harness.act(work,state,arm=="H1")
        reward,verifier_seconds=harness.verify(work,scene)
        (root/f"{arm}-trajectory.json").write_text(json.dumps(state))
        arms[arm]=dict(reward=reward,tokens=state["tokens"],suffix_tool_seconds=state["tool_seconds"]-before,
                       verifier_seconds=verifier_seconds,calls=state["calls"])
    if shared_state is not None:
        prefix_tools.append(shared_state["tool_seconds"])
    result=dict(scene=scene,rep=rep,phase=phase,arms=arms,order=order,
                delta=arms["H1"]["reward"]-arms["H0"]["reward"],prefix_calls=2*len(prefix_tools),
                prefix_seconds=sum(prefix_tools),capture_seconds=snapshot_seconds,
                restore_seconds=restore_seconds,wall_seconds=time.monotonic()-started)
    (root/"result.json").write_text(json.dumps(result,indent=2))
    print(phase,scene,rep,result["delta"],flush=True)
    return result


def main():
    # Calibration is excluded. Formal scenarios are fixed before collecting their outcomes.
    execute(19,0,"calibration")
    scenarios=(1,2,3,7,8,9,13,14)
    jobs=[(scene, 0, phase) for scene in scenarios for phase in ("full","checkpoint")]
    (harness.OUT/"design.json").write_text(json.dumps(jobs))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(lambda args: execute(*args),jobs))
    (harness.OUT/"results.json").write_text(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
