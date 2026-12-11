import json,os,sys,subprocess,fcntl,shutil
from pathlib import Path
from types import SimpleNamespace
from agent_trajectory_analyzer.cli import run
r=Path('/home/bwren/agent_checkpoint')
lock=(r/'postprocess.lock').open('w')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:sys.exit(0)
os.environ['ANTHROPIC_BASE_URL']=os.environ['BINGXING_URL']
os.environ['ANTHROPIC_AUTH_TOKEN']=os.environ['BINGXING_TOKEN']
os.environ['ANTHROPIC_MODEL']=os.environ['BINGXING_MODEL']
dataset={x['instance_id']:x for x in map(json.loads,(r/'data/lite-10.jsonl').read_text().splitlines())}
for summary_file in sorted((r/'tasks').glob('*/repairs/strategy-*/run/run-summary.json')):
 v=summary_file.parent.parent; task=v.parent.parent.name
 if not (v/'run/trajectory.json').exists():continue
 if not (v/'analysis/analysis_report.json').exists():
  try:run(SimpleNamespace(input=str(v/'run/trajectory.json'),output_dir=str(v/'analysis'),env_file='',top_k=5,max_llm_calls=6,llm_timeout=180))
  except Exception as e:
   (v/'analysis/error.json').write_text(json.dumps({'type':type(e).__name__,'error':str(e)}))
 summary=json.loads(summary_file.read_text())
 if summary['status']!='Submitted' or (v/'run/official-evaluation/report.json').exists():continue
 d=v/'run/evaluation-task.json';d.write_text(json.dumps([dataset[task]]))
 pred=v/'run/predictions.jsonl';pred.write_text(json.dumps({'instance_id':task,'model_name_or_path':v.name,'model_patch':(v/'run/patch.diff').read_text()})+'\n')
 with (v/'run/swe-evaluation.log').open('w') as log:
  subprocess.run([sys.executable,'-m','swebench.harness.run_evaluation','--dataset_name',str(d),'--predictions_path',str(pred),'--instance_ids',task,'--max_workers','1','--run_id',v.name,'--cache_level','instance','--clean','false','--report_dir',str(v/'run')],cwd=r,stdout=log,stderr=subprocess.STDOUT)
 src=r/'logs/run_evaluation'/v.name/v.name/task
 if (src/'report.json').exists():shutil.copytree(src,v/'run/official-evaluation',dirs_exist_ok=True)
 with (r/'PROGRESS.md').open('a') as f:f.write('\nPostprocessing attempted '+task+'/'+v.name+'; evidence in candidate analysis and run/official-evaluation.\n')