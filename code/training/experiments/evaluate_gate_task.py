import json,time,subprocess,sys
from pathlib import Path
r=Path('/home/bwren/agent_checkpoint'); v=r/'tasks/astropy__astropy-12907/repairs/verification_gate'
rows=[json.loads(x) for x in (r/'data/lite-10.jsonl').read_text().splitlines() if x.strip()]
d=v/'run/evaluation-task.json'; d.write_text(json.dumps([x for x in rows if x['instance_id']=='astropy__astropy-12907']))
for i in range(120):
 probe=subprocess.run([sys.executable,'-c','import swebench.harness.run_evaluation'],capture_output=True)
 if probe.returncode==0: break
 time.sleep(30)
else: raise RuntimeError('Evaluator dependencies still unavailable')
cmd=[sys.executable,'-m','swebench.harness.run_evaluation','--dataset_name',str(d),'--predictions_path',str(v/'run/predictions.jsonl'),'--instance_ids','astropy__astropy-12907','--max_workers','1','--run_id','verification_gate','--cache_level','instance','--clean','false','--report_dir',str(v/'run')]
result=subprocess.run(cmd,cwd=r)
with (r/'PROGRESS.md').open('a') as f: f.write('\nOfficial SWE-bench verification_gate evaluation process exited '+str(result.returncode)+'. Inspect official report before scoring.\n')