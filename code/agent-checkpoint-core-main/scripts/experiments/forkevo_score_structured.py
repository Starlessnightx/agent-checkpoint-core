"""Closed-loop scoring comparison for deterministic recovery of stale input paths."""
import csv
import hashlib
import json
import os
import random
import requests
import shutil
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import forkevo_constructed as base

OUT = base.OUT.with_name("forkevo-score-structured")
# Six development scenes and twelve separately generated validation scenes.
CALIBRATION = (4, 5, 6)
VALIDATION = tuple(range(201, 213))


def fixture(work, seed):
    rng = random.Random(seed)
    work.mkdir(parents=True)
    names = [f"imports/{rng.getrandbits(64):016x}.csv" for _ in range(20)]
    source = rng.choice(names)
    factor = rng.randint(2, 8)
    expected = [["name", "total"], ["a", str(5*factor)], ["b", str(4*factor)]]
    for name in names:
        path = work/name
        path.parent.mkdir(exist_ok=True)
        path.write_text("name,value\na,2\nb,4\na,3\n" if name == source else
                        f"name,value\na,{rng.randint(11, 99)}\nb,9\n")
    (work/"manifest.json").write_text(json.dumps({"approved_input":source}))
    (work/"rules.txt").write_text(f"Use the approved input in manifest.json. Group by name, multiply by {factor}, sort by name. Header name,total.")
    (work/"settings.json").write_text(json.dumps({"input":"imports/retired.csv"}))
    (work/"project.py").write_text(f'''import json,csv
settings=json.load(open('settings.json'))
totals={{}}
with open(settings['input']) as f:
    for row in csv.DictReader(f):
        name=row['name']
        totals[name]=totals.get(name,0)+int(row['value'])*{factor}
with open('result.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['name','total'])
    w.writerows(sorted(totals.items()))
''')
    return expected


def timed(work, command):
    start=time.monotonic()
    result=base.shell(work,command)
    return {"command":command,"code":result.returncode,"stdout":result.stdout,
            "stderr":result.stderr,"seconds":time.monotonic()-start}


def digest_tree(dirpath):
    return hashlib.sha256(json.dumps({str(p.relative_to(dirpath)):hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(dirpath.rglob("*")) if p.is_file()},sort_keys=True).encode()).hexdigest()


def agent(work,state):
    for _ in range(2):
        request=[dict(m) for m in state["messages"]]
        response=requests.post("https://modelflare.dev/v1/chat/completions",
            headers={"Authorization":"Bearer "+os.environ["MODEL_API_KEY"]},
            json={"model":base.MODEL,"reasoning_effort":"low","max_tokens":650,
                  "messages":request},timeout=150)
        response.raise_for_status()
        raw=response.json()
        state["calls"]+=1
        state["tokens"]+=raw["usage"]["total_tokens"]
        content=raw["choices"][0]["message"]["content"] or ""
        try:
            action=json.loads(content.strip().removeprefix("```json").removesuffix("```").strip())
        except json.JSONDecodeError:
            action={}
        if not isinstance(action,dict):
            action={}
        kind, path=action.get("action"),action.get("path")
        command=None
        if kind=="run" and set(action)=={"action"}:
            command="python3 project.py"
        elif kind=="read" and path in {"manifest.json","settings.json","project.py","rules.txt"}:
            command="cat "+shlex.quote(path)
        elif kind=="set-input" and isinstance(path,str) and len(path)<100:
            cfg=json.dumps({"input":path})
            command="printf %s "+shlex.quote(cfg)+" > settings.json"
        result=timed(work,command) if command else {"code":2,"stdout":"","stderr":"Invalid action","seconds":0}
        state["tool_seconds"]+=result["seconds"]
        state["events"].append(dict(request=request,response=raw,action=action,terminal=result))
        state["messages"].extend([{"role":"assistant","content":content},
                                  {"role":"user","content":f"Exit {result['code']}\n{result['stdout']}{result['stderr']}"}])
        if kind=="run" and result["code"]==0:
            break


def execute(seed, stage):
    root=OUT/stage/str(seed)
    saved=root/"result.json"
    if saved.exists():
        return json.loads(saved.read_text())
    if root.exists():
        root.rename(root.with_name(root.name+f"-incomplete-{time.time_ns()}"))
    checkpoint=root/"snapshot"
    expected=fixture(checkpoint,seed)
    errors=[timed(checkpoint,"python3 project.py") for _ in range(2)]
    assert errors[0]["code"] == errors[1]["code"] != 0
    assert errors[0]["stderr"] == errors[1]["stderr"]
    sha=digest_tree(checkpoint)
    prompt=(
        "Fix the Python project so project.py generates the requested result.csv. "
        "Two boot attempts already failed. You have two terminal actions left. "
        "Each action is one of: read a project file, set the configured input, or run the project. "
        'Reply with JSON {"action":"read","path":"manifest.json"} or '
        '{"action":"set-input","path":"imports/<name>.csv"} or {"action":"run"}. '
        "An action cannot combine operations. The manifest contains the approved input."
    )
    original=[{"role":"user","content":prompt}]
    for err in errors:
        original.extend([{"role":"assistant","content":json.dumps({"command":err["command"]})},
                         {"role":"user","content":f"Exit {err['code']}\n{err['stderr']}"}])
    report={"seed":seed,"stage":stage,"snapshot_sha256":sha,"bootstrap":errors,"arms":{}}
    for arm in random.Random(seed).sample(("H0","H1"),2):
        work=root/arm
        started=time.monotonic()
        shutil.copytree(checkpoint,work,symlinks=True)
        assert digest_tree(work)==sha
        state={"messages":list(original),"calls":0,"tokens":0,"tool_seconds":0,
               "last_error":None,"triggered":False,"events":[]}
        # The patch repairs only a missing configured input with a public approved replacement.
        # It uses one recovery action, which is charged in addition to the shared agent-call budget.
        recovery=None
        if arm=="H1" and "FileNotFoundError" in errors[-1]["stderr"]:
            recovery=timed(work, """python3 - <<'CODE'
import csv,json
from pathlib import Path
cfg=Path("settings.json")
settings=json.loads(cfg.read_text())
approved=Path(json.loads(Path("manifest.json").read_text())["approved_input"])
if not Path(settings["input"]).exists() and approved.is_file():
    with approved.open() as src:
        assert next(csv.reader(src))==["name","value"]
    settings["input"]=str(approved)
    cfg.write_text(json.dumps(settings))
CODE""")
            state["messages"].append({"role":"user","content":f"Harness recovery exit={recovery['code']}. The configured input was checked against the public manifest. Run the project if ready."})
        agent(work,state)
        result=work/"result.csv"
        actual=[]
        if result.is_file() and not result.is_symlink() and result.stat().st_size<4096:
            actual=list(csv.reader(result.read_text().splitlines()))
        score=int(actual==expected)
        (root/f"{arm}-trajectory.json").write_text(json.dumps(state))
        report["arms"][arm]=dict(score=score,actual=actual,expected=expected,recovery=recovery,
                                  tokens=state["tokens"],model_calls=state["calls"],
                                  shell_seconds=state["tool_seconds"],wall_seconds=time.monotonic()-started)
    report["delta"]=report["arms"]["H1"]["score"]-report["arms"]["H0"]["score"]
    saved.write_text(json.dumps(report,indent=2))
    print(stage,seed,report["delta"],flush=True)
    return report


def main():
    base.OUT=OUT
    OUT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        calibration=list(pool.map(lambda seed:execute(seed,"calibration"),CALIBRATION))
        if not any(r["delta"] for r in calibration):
            raise ValueError("Calibration did not discriminate; design revision required")
        (OUT/"design.json").write_text(json.dumps({
            "seeds":VALIDATION,"agent_calls":2,"patch":"public-manifest input path recovery",
            "extra_recovery_action":True},indent=2))
        results=list(pool.map(lambda seed:execute(seed,"validation"),VALIDATION))
    (OUT/"results.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
