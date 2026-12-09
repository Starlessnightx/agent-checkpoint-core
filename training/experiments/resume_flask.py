import subprocess,sys
from pathlib import Path
r=Path('/home/bwren/agent_checkpoint')
result=subprocess.run([sys.executable,str(r/'training/experiments/analyze_lite10.py'),'--dataset',str(r/'data/lite-10.jsonl'),'--instance','pallets__flask-4045'],cwd=r)
if (r/'tasks/pallets__flask-4045/analysis/baseline/steps.json').exists():
 subprocess.run([sys.executable,str(r/'training/experiments/advance_task.py'),'pallets__flask-4045'],cwd=r)