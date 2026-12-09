import json,os,time,subprocess
from pathlib import Path
from types import SimpleNamespace
root=Path('/home/bwren/agent_checkpoint')
v=root/'tasks/django__django-10914/repairs/strategy-003'
for _ in range(360):
 if (v/'run/run-summary.json').exists(): break
 time.sleep(30)
else: raise RuntimeError('No completed summary after three hours; inspect runner.log')
summary=json.loads((v/'run/run-summary.json').read_text())
with (root/'PROGRESS.md').open('a') as f:
 f.write('\nVerification gate rollout ended: '+json.dumps(summary,ensure_ascii=False)+'\n')
if (v/'run/trajectory.json').exists():
 from agent_trajectory_analyzer.cli import run
 os.environ['ANTHROPIC_BASE_URL']=os.environ['BINGXING_URL']
 os.environ['ANTHROPIC_AUTH_TOKEN']=os.environ['BINGXING_TOKEN']
 os.environ['ANTHROPIC_MODEL']=os.environ['BINGXING_MODEL']
 run(SimpleNamespace(input=str(v/'run/trajectory.json'),output_dir=str(v/'analysis'),env_file='',top_k=5,max_llm_calls=6,llm_timeout=180))
 with (root/'PROGRESS.md').open('a') as f: f.write('\nstrategy-003 analysis completed; reward comparison pending.\n')