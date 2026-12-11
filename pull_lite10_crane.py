import subprocess,time
from pathlib import Path
root=Path.home()/"agent_checkpoint"
images=(root/"data/lite-10-images.txt").read_text().splitlines()
status=root/"images/status.tsv"
crane=root/"bin/crane"
for i,image in enumerate(images,1):
    if subprocess.run(["docker","image","inspect",image],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
        print(f"[{i}/10] EXISTS {image}",flush=True); continue
    target=root/"downloads"/(image.rsplit(".",1)[-1]+".tar")
    state="FAIL"
    for attempt in range(1,9):
        target.unlink(missing_ok=True)
        print(f"[{i}/10] CRANE attempt={attempt} {image}",flush=True)
        code=subprocess.run([str(crane),"pull","--format=legacy",image+":latest",str(target)]).returncode
        if code==0:
            load=subprocess.run(["docker","load","-i",str(target)],text=True,capture_output=True)
            print(load.stdout,load.stderr,flush=True)
            if load.returncode==0:
                state="OK"; target.unlink(missing_ok=True); break
        print(f"[{i}/10] RETRY code={code} wait=30s",flush=True); time.sleep(30)
    with status.open("a") as f: f.write(f"{image}\t{state}\n")
    print(f"[{i}/10] {state} {image}",flush=True)
