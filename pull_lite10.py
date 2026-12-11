import subprocess,time
from pathlib import Path
images=(Path.home()/"agent_checkpoint/data/lite-10-images.txt").read_text().splitlines()
status=Path.home()/"agent_checkpoint/images/status.tsv"
for i,image in enumerate(images,1):
    if subprocess.run(["docker","image","inspect",image],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
        print(f"[{i}/10] EXISTS {image}",flush=True)
        with status.open("a") as f: f.write(f"{image}\tEXISTS\n")
        continue
    state="FAIL"
    for attempt in range(1,9):
        print(f"[{i}/10] PULL attempt={attempt} {image}",flush=True)
        code=subprocess.run(["docker","pull",image]).returncode
        if code==0:
            state="OK"; break
        print(f"[{i}/10] RETRY code={code} wait=60s",flush=True); time.sleep(60)
    with status.open("a") as f: f.write(f"{image}\t{state}\n")
    print(f"[{i}/10] {state} {image}",flush=True)
