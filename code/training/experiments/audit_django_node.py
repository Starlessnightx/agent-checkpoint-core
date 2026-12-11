import json,shutil
from pathlib import Path
from agent_repair_grpo.models import BreakpointSpec,CheckSpec,RepairTask,RolloutResult
from agent_repair_grpo.reward import BinaryRepairReward
from agent_repair_grpo.oracles import CheckRegistryOracle
from agent_repair_grpo.advantages import group_relative_advantages
from agent_repair_grpo.experiment_tree import TaskArtifactTree
from minisweagent.mini_checkpoint.repository import Repository
r=Path('/home/bwren/agent_checkpoint');taskid='django__django-10914';t=r/'tasks'/taskid
def inspect(messages,start):
 tools={m.get('tool_call_id'):(i,m) for i,m in enumerate(messages) if m.get('role')=='tool'}
 errors=[];confirmed=[]
 for i,m in enumerate(messages):
  if i<start:continue
  for a in m.get('extra',{}).get('actions',[]):
   command=a.get('command','');pair=tools.get(a.get('tool_call_id'))
   if 'docs/ref/settings.txt' not in command or not pair:continue
   j,o=pair;content=o.get('extra',{}).get('raw_output',o.get('content',''))
   if 'UnicodeDecodeError' in content:errors.append({'assistant_index':i,'tool_index':j,'tool_call_id':a.get('tool_call_id')})
   if o.get('extra',{}).get('returncode')==0 and ('Default: '+chr(96)*2+'0o644'+chr(96)*2) in content:confirmed.append({'assistant_index':i,'tool_index':j,'tool_call_id':a.get('tool_call_id')})
 return {'same_error_occurrences':errors,'confirmed_document_results':confirmed}
baseline=inspect(json.loads((t/'baseline/trajectory.json').read_text())['messages'],0)
rows=[]
for name in ('strategy-001','strategy-002','strategy-003'):
 v=t/'repairs'/name;x=json.loads((v/'run/trajectory.json').read_text());s=json.loads((v/'run/run-summary.json').read_text())
 state=Repository(t/'checkpoints').load_agent(s['source_checkpoint_id']);start=len(state['messages'])
 evidence=inspect(x['messages'],start);node=not evidence['same_error_occurrences'] and bool(evidence['confirmed_document_results']) and not s.get('error')
 official=v/'run/official-evaluation/report.json';resolved=json.loads(official.read_text())[taskid]['resolved'] if official.exists() else None
 metrics={'reached':s['continuation_calls']>0,'fixed':node,'completed':resolved}
 checks=lambda k:[CheckSpec('metric_truthy',{'key':k})]
 bp=BreakpointSpec(breakpoint_id=taskid+':step-6',checkpoint_path=s['source_checkpoint_id'],reach_checks=checks('reached'),success_checks=checks('fixed'),forbidden_checks=[])
 task=RepairTask(task_id=taskid,prompt='Avoid recurrence of UnicodeDecodeError during documentation operation and confirm intended document update.',source_code_path=str(v/'agent-framework'),breakpoint=bp,task_checks=checks('completed'),max_steps=100-s['source_checkpoint_decision_cursor'])
 roll=RolloutResult(task_id=taskid,strategy_id=name,steps=s['continuation_calls'],trajectory=x['messages'],metrics=metrics,final_state={'metrics':metrics},valid=True)
 result=BinaryRepairReward(CheckRegistryOracle()).score(task,roll).to_dict()
 result.update({'evaluation_status':'evaluated' if resolved is not None else 'not_evaluated','eligible':resolved is not None,'official_task_completed':resolved,'node_evidence':evidence,'baseline_evidence':baseline,'continuation_start_message':start,'criterion':'No same UnicodeDecodeError in corresponding documentation operations after restore AND successful confirmed document update.','review_note':'Previous readback-only node verdict withdrawn: baseline already recovered and confirmed; both positive candidates repeated the original error.'})
 for p in (v/'reward.json',v/'run/reward.json'):
  if p.exists() and not p.with_suffix('.superseded.json').exists():shutil.copy2(p,p.with_suffix('.superseded.json'))
 TaskArtifactTree(r,taskid,r/'agent-checkpoint-core-main').record_result(name,result)
 (v/'run/reward.json').write_text(json.dumps(result,indent=2))
 rows.append({'strategy':name,'reward':result,'summary':s})
adv=group_relative_advantages([x['reward']['reward'] for x in rows])
for x,a in zip(rows,adv):x['group_advantage']=a
(t/'comparison.json').write_text(json.dumps(rows,indent=2))
(t/'node_reward_audit.json').write_text(json.dumps({'baseline':baseline,'strategies':rows},indent=2))
with (r/'PROGRESS.md').open('a') as f:f.write('\n## Node reward correction after user review\nBaseline already recovered and confirmed documentation update; readback-only positive verdict was invalid. Audited tool-call ID paired continuation operations. Strategies001/003 repeat UnicodeDecodeError,002 fails with NameError. Original reward formula unchanged; corrected rewards [0,0,0], group advantages [0,0,0]. Official task success remains true for001/003. Prior scores archived as superseded; node_reward_audit.json contains evidence.\n')
print([(x['strategy'],x['reward']['reward'],x['reward']['official_task_completed'],len(x['reward']['node_evidence']['same_error_occurrences'])) for x in rows])