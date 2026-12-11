import os,subprocess,sys,json
from pathlib import Path
r=Path('/home/bwren/agent_checkpoint'); task=sys.argv[1] if len(sys.argv)>1 else 'django__django-10914'
base=[sys.executable,str(r/'training/experiments/propose_lite10_repairs.py'),'--dataset',str(r/'data/lite-10.jsonl'),'--instance',task,'--version-prefix','strategy-','--count','3']
subprocess.run(base,cwd=r)
for v in sorted((r/'tasks'/task/'repairs').glob('strategy-*')):
 if (v/'run/run-summary.json').exists(): continue
 if not (v/'strategy.json').exists(): continue
 strategy=json.loads((v/'strategy.json').read_text())
 env=dict(os.environ); env['PYTHONPATH']=str(v/'agent-framework/src')+':'+str(r/'training')
 cmd=[sys.executable,str(r/'training/experiments/run_repair_from_checkpoint.py'),'--root',str(r),'--dataset',str(r/'data/lite-10.jsonl'),'--instance',task,'--version',v.name,'--framework-source',str(r/'agent-checkpoint-core-main'),'--source-step',str(strategy['source_step_id'])]
 with (v/'run/runner.log').open('w') as f: subprocess.run(cmd,env=env,cwd=r,stdout=f,stderr=subprocess.STDOUT)
 with (r/'PROGRESS.md').open('a') as f: f.write('\nDjango '+v.name+' rollout process finished; inspect saved summary.\n')