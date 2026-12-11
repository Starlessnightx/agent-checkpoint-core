import subprocess,sys,json
from pathlib import Path
r=Path('/home/bwren/agent_checkpoint')
rows=[json.loads(x) for x in (r/'data/lite-10.jsonl').read_text().splitlines() if x.strip()]
for row in rows:
 task=row['instance_id']
 if task not in ['mwaskom__seaborn-2848', 'psf__requests-1963', 'pydata__xarray-3364', 'django__django-10914', 'matplotlib__matplotlib-18869']: continue
 with (r/'tasks'/task/'proposals.log').open('w') as f:
  subprocess.run([sys.executable,str(r/'training/experiments/advance_task.py'),task],cwd=r,stdout=f,stderr=subprocess.STDOUT)
