"""Execute independent reference and budgeted estimators on real Python projects."""
import csv
import json
import random
import shutil
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import forkevo_constructed as base
from forkevo_score_structured import fixture, timed, agent

OUT = base.OUT.with_name("forkevo-accuracy-v2")
BATCHES = 12
BUDGET = 28
KINDS = ("clean", "stale", "absent")


def prepare(work, kind, seed):
    expected = fixture(work, seed)
    manifest = json.loads((work/"manifest.json").read_text())
    approved = work/manifest["approved_input"]
    if kind=="clean":
        (work/"settings.json").write_text(json.dumps({"input":manifest["approved_input"]}))
    if kind=="absent":
        approved.unlink()
    steps = ["python3 -m py_compile project.py", "python3 project.py", "python3 project.py"]
    observations = [timed(work, command) for command in steps]
    fail = observations[-1]
    triggered = fail["code"] != 0 and fail["stderr"]==observations[-2]["stderr"]
    return expected, observations, triggered


def suffix(work, prepared, arm):
    expected, observations, triggered = prepared
    recovery = None
    if triggered and arm=="H1":
        recovery = timed(work, """python3 - <<'CODE'
import json
from pathlib import Path
p=Path(json.loads(Path("manifest.json").read_text())["approved_input"])
if p.is_file():
    Path("settings.json").write_text(json.dumps({"input":str(p)}))
    print("UPDATED")
else:
    print("MISSING")
CODE""")
    messages=[{"role":"user","content":
        'Repair the project and run it. Use up to two terminal actions. JSON only: '
        '{"action":"read","path":"manifest.json"}, {"action":"set-input","path":"imports/file.csv"}, '
        'or {"action":"run"}. Each action is separate. Use only the manifest-approved input.'}]
    for step in observations:
        messages.extend([{"role":"assistant","content":json.dumps({"action":"run","command":step["command"]})},
                         {"role":"user","content":f"Exit {step['code']}\n{step['stdout']}{step['stderr']}"}])
    if recovery is not None:
        recovered = recovery["code"] == 0 and recovery["stdout"].strip() == "UPDATED"
        status = ("The harness successfully repaired the configured input. Run the project now."
                  if recovered else "The approved input is unavailable. No configuration was changed.")
        messages.append({"role":"user","content":status})
    state={"messages":messages,"calls":0,"tokens":0,"tool_seconds":0,"events":[]}
    agent(work,state)
    path=work/"result.csv"
    actual=list(csv.reader(path.read_text().splitlines())) if path.is_file() and not path.is_symlink() else []
    return dict(reward=int(actual==expected),expected=expected,actual=actual,recovery=recovery,
                tokens=state["tokens"],actions=state["calls"]+int(recovery is not None),trajectory=state)


def trial(method, batch, index, kinds, seed):
    root=OUT/method/f"{batch:02d}-{index:02d}"
    result=root/"result.json"
    if result.exists():
        return json.loads(result.read_text())
    if root.exists():
        root.rename(root.with_name(root.name+f"-interrupted-{time.time_ns()}"))
    root.mkdir(parents=True)
    start=time.monotonic()
    prefix=[]
    capture=restore=0.
    if method=="checkpoint":
        work=root/"common"
        shared=prepare(work,kinds[0],seed)
        prefix.append(shared[1])
        tick=time.monotonic()
        shutil.copytree(work,root/"snapshot",symlinks=True)
        (root/"checkpoint.json").write_text(json.dumps(shared))
        capture=time.monotonic()-tick
    arms={}
    for arm in random.Random(seed).sample(("H0","H1"),2):
        work=root/arm
        i=arm=="H1"
        if method=="checkpoint":
            tick=time.monotonic()
            shutil.copytree(root/"snapshot",work,symlinks=True)
            prepared=json.loads((root/"checkpoint.json").read_text())
            restore+=time.monotonic()-tick
        else:
            prepared=prepare(work,kinds[i],seed if method=="matched" else seed+int(i))
            prefix.append(prepared[1])
        arms[arm]=suffix(work,prepared,arm)
    row=dict(method=method,batch=batch,index=index,kinds=kinds,seed=seed,arms=arms,prefix=prefix,
             cost=sum(len(p) for p in prefix)+sum(a["actions"] for a in arms.values()),
             tokens=sum(a["tokens"] for a in arms.values()),
             capture_seconds=capture,restore_seconds=restore,wall_seconds=time.monotonic()-start,
             delta=arms["H1"]["reward"]-arms["H0"]["reward"])
    result.write_text(json.dumps(row,indent=2))
    print(method,batch,index,row["delta"],row["cost"],flush=True)
    return row


def batch(method, number):
    rng=random.Random(f"frozen-20261120-v2/{method}/{number}")
    rows=[]
    spent=0
    reserve=8 if method=="checkpoint" else 11
    for i in range(20):
        if spent+reserve>BUDGET:
            break
        first=rng.choice(KINDS)
        second=rng.choice(KINDS) if method=="independent" else first
        row=trial(method,number,i,(first,second),rng.randrange(1,10**10))
        spent+=row["cost"]
        rows.append(row)
    assert spent<=BUDGET
    return dict(method=method,batch=number,spent=spent,n=len(rows),
                estimate=statistics.mean(r["delta"] for r in rows),
                tokens=sum(r["tokens"] for r in rows),wall_seconds=sum(r["wall_seconds"] for r in rows))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    base.OUT=OUT
    rng=random.Random(7789573)
    refs=[(i,(KINDS[i%3],)*2,rng.randrange(1,10**10)) for i in range(24)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        ref=list(pool.map(lambda x:trial("reference",x[0],0,x[1],x[2]),refs))
        (OUT/"reference.json").write_text(json.dumps(ref,indent=2))
        jobs=[(method,i) for i in range(BATCHES) for method in ("independent","matched","checkpoint")]
        rows=list(pool.map(lambda args:batch(*args),jobs))
    (OUT/"batches.json").write_text(json.dumps(rows,indent=2))
    target=statistics.mean(r["delta"] for r in ref)
    result={}
    for method in ("independent","matched","checkpoint"):
        runs=[r for r in rows if r["method"]==method]
        values=[r["estimate"] for r in runs]
        result[method]=dict(mse=statistics.mean((x-target)**2 for x in values),
                            variance=statistics.variance(values),mean=statistics.mean(values),
                            pairs=sum(r["n"] for r in runs),spent=sum(r["spent"] for r in runs))
    (OUT/"summary.json").write_text(json.dumps(dict(reference=target,methods=result),indent=2))


if __name__=="__main__":
    main()
