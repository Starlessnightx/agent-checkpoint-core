import json
from pathlib import Path
r=Path('/home/bwren/agent_checkpoint');tasks=[];totals={'tasks':0,'strategies':0,'rollouts':0,'analyses':0,'official_evaluations':0,'resolved':0,'rewards':0}
for t in sorted((r/'tasks').iterdir()):
 if not t.is_dir():continue
 plans=[]
 for v in sorted((t/'repairs').glob('strategy-*')):
  if not (v/'strategy.json').exists():continue
  s=json.loads((v/'run/run-summary.json').read_text()) if (v/'run/run-summary.json').exists() else {}
  q=v/'run/official-evaluation/report.json';report=json.loads(q.read_text()).get(t.name,{}) if q.exists() else {}
  reward=json.loads((v/'reward.json').read_text()) if (v/'reward.json').exists() else {}
  a={'name':v.name,'path':str(v),'status':s.get('status','pending'),'steps':s.get('continuation_calls'),'trajectory':(v/'run/trajectory.json').exists(),'patch':(v/'run/patch.diff').exists(),'checkpoint_verified':s.get('checkpoint_verified'),'analysis':(v/'analysis/analysis_report.json').exists(),'task_completed':report.get('resolved'),'reward':reward.get('reward')}
  plans.append(a);totals['strategies']+=1;totals['rollouts']+=int(bool(s));totals['analyses']+=int(a['analysis']);totals['official_evaluations']+=int(bool(report));totals['resolved']+=int(report.get('resolved',False));totals['rewards']+=int(bool(reward))
 tasks.append({'task_id':t.name,'strategies':plans})
totals['tasks']=len(tasks)
(r/'CURRENT_RESULTS.json').write_text(json.dumps({'complete':False,'totals':totals,'tasks':tasks},indent=2))
print(totals)
with (r/'PROGRESS.md').open('a') as f:f.write('\n## 2026-12-05 07:19 CST\nRequests001/002 official unresolved;003 submitted after31 calls. Flask001/002 submitted after21/20 calls,003 ValueError after17 calls; postprocessing started. Main queue Xarray001. Started Astropy three-strategy generation/rollouts to complete its same-task group. CURRENT_RESULTS.json rebuilt from actual current strategy artifacts: '+json.dumps(totals)+'. Node rewards outside Django still pending evidence assessment.\n')