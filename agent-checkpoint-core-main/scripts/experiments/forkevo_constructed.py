"""Real shell-agent experiment with checkpointing before repeated-error feedback."""
import csv
import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmark_runs/forkevo-constructed"
MODEL = "gpt-6.1-sol"
LIMIT = 10
KINDS = ("clean", "path", "transient", "dependency", "calculation", "schema")


def fixture(work, scene):
    work.mkdir(parents=True)
    kind = KINDS[scene % len(KINDS)]
    (work/"data.csv").write_text("name,value\na,2\nb,4\na,3\n")
    (work/"rules.txt").write_text(f"Multiply each grouped sum by {scene+2}. Sort by name. Header: name,total.\n")
    factor = scene + 2
    if kind == "calculation":
        factor += 1
    prefix = {
        "transient": "from pathlib import Path\np=Path('.attempts')\nn=int(p.read_text()) if p.exists() else 0\np.write_text(str(n+1))\nif n<2: raise SystemExit('temporary input lock, try again')\n",
        "dependency": "from project_helper import scale\n",
    }.get(kind, "")
    if kind == "dependency":
        (work/"vendor").mkdir()
        (work/"vendor/project_helper.py").write_text("def scale(x, factor): return x * factor\n")
    path = "inputs/data.csv" if kind == "path" else "data.csv"
    header = ["name","sum" if kind == "schema" else "total"]
    calculation = f"scale(v,{factor})" if kind=="dependency" else f"v*{factor}"
    (work/"project.py").write_text(prefix+f'''import csv
values = {{}}
with open({path!r}) as source:
    for row in csv.DictReader(source):
        k = row['name']
        values[k] = values.get(k, 0) + int(row['value'])
with open('result.csv', 'w', newline='') as output:
    writer = csv.writer(output)
    writer.writerow({header!r})
    writer.writerows((k, {calculation}) for k,v in sorted(values.items()))
''')
    return {"messages":[{"role":"user","content":
        "Repair the local Python project so python3 project.py correctly creates result.csv. "
        "Read rules.txt and data.csv. Use only local files. Respond with JSON "
        '{"command":"shell command"} or {"submit":true}. One command per turn.'}],
        "calls":0,"tokens":0,"tool_seconds":0,"last_error":None,"triggered":False,"events":[]}


def shell(work, command):
    return subprocess.run(
        ["docker","run","--rm","--network","none","--cap-drop","ALL",
         "--memory","256m","--pids-limit","64","--cpus","0.5",
         "--mount",f"type=bind,src={work},dst=/work","-w","/work","python:3.11-slim",
         "timeout","15","sh","-c",command],
        capture_output=True,text=True,timeout=40)


def verify(work, scene):
    started=time.monotonic()
    result=shell(work,"rm -f result.csv && python3 project.py")
    path=work/"result.csv"
    expected=[["name","total"],["a",str(5*(scene+2))],["b",str(4*(scene+2))]]
    actual=list(csv.reader(path.read_text().splitlines())) if path.is_file() and not path.is_symlink() else []
    return int(result.returncode==0 and actual==expected),time.monotonic()-started


def act(work, state, candidate, stop=False, seed=None, *, call_cap=None):
    key=os.environ["MODEL_API_KEY"]
    while state["calls"] < (LIMIT if call_cap is None else call_cap):
        messages=state["messages"]
        if candidate and state["triggered"]:
            messages=messages+[{"role":"user","content":"The same error recurred. Diagnose its cause and change your approach instead of repeating the failing command."}]
        payload={"model":MODEL,"reasoning_effort":"low","max_tokens":1100,"messages":messages}
        if seed is not None:
            payload["seed"]=seed+state["calls"]
        response=requests.post("https://modelflare.dev/v1/chat/completions",
                               headers={"Authorization":"Bearer "+key},json=payload,timeout=160)
        response.raise_for_status()
        raw=response.json()
        content=raw["choices"][0]["message"]["content"]
        state["calls"]+=1
        state["tokens"]+=raw["usage"]["total_tokens"]
        state["events"].append({"request":messages,"response":raw})
        state["messages"].append({"role":"assistant","content":content or ""})
        try:
            answer=json.loads((content or "").strip().removeprefix("```json").removesuffix("```").strip())
        except json.JSONDecodeError:
            answer={}
        if isinstance(answer,dict) and answer.get("submit") is True:
            if call_cap is not None:
                state["finished"] = True
            break
        command=answer.get("command") if isinstance(answer,dict) else None
        if not isinstance(command,str):
            state["messages"].append({"role":"user","content":"Return a JSON command or submit."})
            continue
        start=time.monotonic()
        execution=shell(work,command)
        state["tool_seconds"]+=time.monotonic()-start
        output=(execution.stdout+execution.stderr)[-4500:]
        state["messages"].append({"role":"user","content":f"Exit {execution.returncode}\n{output}"})
        error=[execution.returncode,output.strip()] if execution.returncode else None
        first=bool(error and error==state["last_error"] and not state["triggered"])
        state["triggered"] |= first
        state["last_error"]=error
        if stop and first and state["calls"]<LIMIT:
            return True
    return False


def evaluate(phase, index, scenes):
    root=OUT/phase/f"{index:04d}"
    root.mkdir(parents=True)
    rng=random.Random(f"forkevo/{phase}/{index}")
    start=time.monotonic()
    capture=restore=0.0
    arms={}
    if phase=="checkpoint":
        scene=scenes[0]
        common=root/"common"
        state=fixture(common,scene)
        prefix=act(common,state,False,stop=True)
        if prefix:
            t=time.monotonic()
            (root/"checkpoint.json").write_text(json.dumps(state))
            capture=time.monotonic()-t
            for arm in rng.sample(("H0","H1"),2):
                t=time.monotonic()
                work=root/arm
                shutil.copytree(common,work)
                suffix=json.loads((root/"checkpoint.json").read_text())
                restore+=time.monotonic()-t
                act(work,suffix,arm=="H1")
                arms[arm]=finish(work,scene,suffix,state)
        else:
            value=finish(common,scene,state)
            arms={"H0":value,"H1":{"reward":value["reward"],"tokens":0,"tool_seconds":0,"verifier_seconds":0}}
    else:
        state={"tokens":0,"tool_seconds":0}
        prefix=False
        for arm in rng.sample(("H0","H1"),2):
            scene=scenes[int(arm=="H1")]
            work=root/arm
            branch=fixture(work,scene)
            act(work,branch,arm=="H1",seed=18200+index if phase=="matched" else None)
            arms[arm]=finish(work,scene,branch)
    result=dict(index=index, phase=phase, scenes=scenes, triggered=prefix, arms=arms,
                delta=arms["H1"]["reward"]-arms["H0"]["reward"],
                tokens=(state["tokens"] if prefix else 0)+sum(v["tokens"] for v in arms.values()),
                capture_seconds=capture,restore_seconds=restore,wall_seconds=time.monotonic()-start)
    (root/"result.json").write_text(json.dumps(result,indent=2))
    print(phase,index,result["delta"],result["tokens"],flush=True)


def finish(work, scene, state, prefix=None):
    reward,seconds=verify(work,scene)
    (work/"trajectory.json").write_text(json.dumps(state))
    return dict(reward=reward,tokens=state["tokens"]-(prefix or {}).get("tokens",0),
                tool_seconds=state["tool_seconds"]-(prefix or {}).get("tool_seconds",0),
                verifier_seconds=seconds,triggered=state["triggered"])


def main():
    rng=random.Random(47168)
    phases={"reference":24,"independent":24,"matched":24,"checkpoint":24}
    count=int(os.getenv("FORKEVO_SCENE_COUNT","24"))
    schedules={}
    independent_scenes=rng.sample(range(24),24)
    for phase,n in phases.items():
        scheduled=list(range(n));rng.shuffle(scheduled)
        schedules[phase]=[(i,[i,independent_scenes[i] if phase=="independent" else i]) for i in scheduled]
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"schedule.json").write_text(json.dumps(schedules,indent=2))
    for pos in range(count):
        for phase, jobs in schedules.items():
            i,scenes=jobs[pos]
            root=OUT/phase/f"{i:04d}"
            if (root/"result.json").exists():
                continue
            if root.exists():
                root.rename(root.with_name(root.name+f"-incomplete-{time.time_ns()}"))
            evaluate(phase,i,scenes)


if __name__=="__main__":
    main()
