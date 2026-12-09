"""Build a standalone copy of the supplied viewer with three native trajectories."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / 'benchmark_runs/tree-rsi-validation'

NATIVE_PARSER = r'''
function parseMiniRun(x,name){
 if(!x?.info?.config||!Array.isArray(x.messages))return null;
 const meta=x.viewer_meta||{},model=x.info.config.model?.model_name||'未知模型',steps=[];
 let active=null,call=0;
 const asText=v=>v==null?'':typeof v==='string'?v:JSON.stringify(v,null,2);
 const usageOf=m=>{const u=m.extra?.response?.usage;return u?{input_tokens:u.prompt_tokens??null,output_tokens:u.completion_tokens??null}:null};
 const step=(id,data,raw)=>({id,imported:true,duration_seconds:null,usage:null,raw,data});
 x.messages.forEach((m,index)=>{
  if(m.role==='assistant'){
   call++;const response=m.extra?.response||{choices:[{message:{content:m.content,tool_calls:m.tool_calls}}]};
   active=step(name+':'+index,{response,tools:[],sampling_index:call,origin:call<=(meta.inherited_calls||0)?'继承历史':'本次执行'},[m]);
   active.usage=usageOf(m);active.started=m.extra?.timestamp;active.data.native_messages=active.raw;steps.push(active);
   const actions=m.extra?.actions||[];
   active.data.tools=actions.map(a=>({type:'tool',name:'bash',arguments:{command:a.command},tool_call_id:a.tool_call_id}));
   if(!actions.length)for(const t of m.tool_calls||[]){let args=t.function?.arguments||{};try{if(typeof args==='string')args=JSON.parse(args)}catch{}active.data.tools.push({type:'tool',name:t.function?.name||'TOOL',arguments:args,tool_call_id:t.id})}
  }else if(m.role==='tool'&&active){
   const tool=active.data.tools.find(t=>t.tool_call_id===m.tool_call_id&&t.output==null);
   const entry=tool||{type:'tool',name:'bash',arguments:{},tool_call_id:m.tool_call_id};if(!tool)active.data.tools.push(entry);
   entry.output=m.content;entry.returncode=m.extra?.returncode;active.raw.push(m);
   const end=m.extra?.timestamp;if(Number.isFinite(end)&&Number.isFinite(active.started)&&end>=active.started)active.duration_seconds=end-active.started;
  }else{active=null;steps.push(step(name+':'+index,{prompt_role:m.role==='exit'?'结束状态':m.role.toUpperCase(),prompt_content:m.content,native_messages:[m]},[m]))}
 });
 const usages=steps.filter(s=>s.usage).map(s=>s.usage),total=(key)=>usages.length===call&&usages.every(u=>u[key]!=null)?usages.reduce((sum,u)=>sum+u[key],0):null;
 return {id:meta.id||name,format:'mini-native-view-v1',source:'mini',model,task:meta.label||name,reward:meta.reward??null,
  usage:{input_tokens:call===(meta.model_calls??x.info.model_stats?.api_calls??call)?total('input_tokens'):null,output_tokens:call===(meta.model_calls??x.info.model_stats?.api_calls??call)?total('output_tokens'):null,cost_usd:meta.financial_cost_known?x.info.model_stats?.instance_cost:null},
  steps,meta:{...meta,model_calls:meta.model_calls??x.info.model_stats?.api_calls??call,message_count:x.messages.length,status:x.info.exit_status},original:x};
}
'''

UI_EXTRAS = r'''
function renderProvenance(){
 const panel=$('#run-provenance');panel.replaceChildren();if(current?.source!=='mini')return;
 const m=current.meta;panel.append(make('strong','',current.task),make('span','',`模型调用 ${m.model_calls} · 消息 ${m.message_count} · 继承 ${m.inherited_calls||0} 次 / 新增 ${m.model_calls-(m.inherited_calls||0)} 次 · ${m.status||'—'}`));
 panel.append(make('span','',m.source_checkpoint?'来源检查点：'+m.source_checkpoint:'来源：原始完整 Science 任务轨迹'));
 panel.append(make('span','',m.verifier_note||'本轮未运行独立评分器，Submitted 表示执行提交结束。'));
}
'''


def build(template: Path, output: Path):
    report = json.loads((VALIDATION / 'continuation-chain/report.json').read_text())
    original_report = json.loads((ROOT / 'benchmark_runs/science-full-trajectory-20261117/report.json').read_text())
    inputs = [(ROOT / 'benchmark_runs/science-full-trajectory-20261117/full.traj.json', {
        'id': 'original', 'label': '原始轨迹 · dna-storage-codec', 'inherited_calls': 0,
        'reward': 0, 'financial_cost_known': False,
        'model_calls': original_report['final_calls'],
        'verifier_note': '原独立评分：4/6 通过，reward 0。', 'checkpoint_count': original_report['checkpoints'],
    })]
    for label, title in [('first', '第一次续跑 · 从原第 6 次调用节点'), ('second', '第二次续跑 · 从首次新增第 7 次调用节点')]:
        run = report[label]
        inputs.append((Path(run['trajectory']), {
            'id': label, 'label': title, 'inherited_calls': run['inherited_calls'],
            'source_checkpoint': run['source_checkpoint'], 'head': run['head'],
            'financial_cost_known': run['metrics'].get('continuation_cost') is not None,
            'checkpoint_count': len(run['new_checkpoints']), 'run_seconds': run['seconds'],
            'model_calls': run['final_calls'],
        }))
    payload = []
    for path, meta in inputs:
        data = json.loads(path.read_text())
        data['viewer_meta'] = meta
        payload.append(data)
    html = template.read_text()
    html = html.replace('<title>新任务轨迹 · 提示词与完整模型输出</title>', '<title>Science 检查点 · 三条完整轨迹</title>')
    html = html.replace('</style>', '.run-provenance{margin:0 11px 16px;padding:12px 16px;background:#f4f5f7;border-left:3px solid #294a7d;display:grid;gap:5px;font:12px/1.5 var(--mono);overflow-wrap:anywhere}.run-provenance:empty{display:none}.response-prose{white-space:pre-wrap}.demo-note{display:block;text-align:left;font-size:11px}\n</style>')
    html = html.replace('<main><div class="trajectory"', '<main><section class="run-provenance" id="run-provenance" aria-label="运行来源"></section><div class="trajectory"')
    html = html.replace('离线 slim 查看器 · 不连接 API · 仅展示文件已有信息', '三条完整轨迹 · 离线查看 · 不调用模型 API')
    html = html.replace('↔ DURATION (WIDER IS LONGER)', '↔ 工具执行时长（非 API 延迟）')
    html = html.replace("'MODEL · SAMPLING '+data.sampling_index", "'ASSISTANT RESPONSE · '+data.sampling_index")
    html = html.replace('function parseSlimPayload(payload,name){', NATIVE_PARSER+'\nfunction parseSlimPayload(payload,name){')
    html = html.replace("function parseRun(x,name){", "function parseRun(x,name){const native=parseMiniRun(x,name);if(native)return native;")
    html = html.replace("function renderAll(){renderMenus();updateStats();renderTimeline();renderCards()}", UI_EXTRAS+"\nfunction renderAll(){renderMenus();updateStats();renderProvenance();renderTimeline();renderCards()}")
    html = html.replace("if(data.prompt_role){", "if(data.origin)body.append(make('div','section-label',data.origin));if(data.native_messages)body.append(detail('原始消息 · 完整记录',data.native_messages,`${r.id}:native`));if(data.prompt_role){")
    html = html.replace("$('#chosen-score').textContent=s.reward==null?'—':s.reward;", "$('#chosen-score').textContent=s.reward==null?'未评分':s.reward;")
    html = html.replace("$('#summary-steps').textContent='STEPS: '+fmt(s.steps.length);", "$('#summary-steps').textContent=s.source==='mini'?`模型调用: ${s.meta.model_calls} · 消息: ${s.meta.message_count}`:'STEPS: '+fmt(s.steps.length);")
    html = html.replace("$('#summary-duration').textContent='DURATION: '+(d.length?duration(d.reduce((a,b)=>a+b,0)):'—');", "$('#summary-duration').textContent=s.source==='mini'?'本次续跑耗时: '+duration(s.meta.run_seconds):'DURATION: '+(d.length?duration(d.reduce((a,b)=>a+b,0)):'—');")
    html = html.replace("let data=current;if(current.source==='local')", "let data=current.original||current;if(current.source==='local')")
    old = "renderAll();$('#data-note').textContent='离线查看器：点击下方“选择本地 JSON / JSONL”，选择 slim 文件。支持多选，使用顶部 TASKS 切换；数据仅在浏览器内读取，不上传。';"
    new = "runs=JSON.parse(document.getElementById('embedded-trajectories').textContent).map((x,i)=>parseRun(x,'trajectory-'+i));current=runs[0];renderAll();$('#data-note').textContent='已载入三条完整轨迹 · 顶部 TASKS 切换 · 灰色标签区分继承历史与本次执行 · token 缺失或费用不明时显示 —';"
    assert old in html
    html = html.replace(old, new)
    embedded = json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    html = html.replace('<script>\n', '<script type="application/json" id="embedded-trajectories">'+embedded+'</script>\n<script>\n', 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=VALIDATION / 'viewer.html')
    args = parser.parse_args()
    build(args.template, args.output)
