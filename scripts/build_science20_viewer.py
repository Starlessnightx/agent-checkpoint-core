"""Embed the three exported runs and add checkpoint navigation to the existing viewer."""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'benchmark_runs/tree-rsi-validation/viewer.html'
EXPORT = ROOT / 'benchmark_runs/science20-gpt61-high/exports/task-trajectories'
QUEUE = ROOT / 'benchmark_runs/science20-gpt61-high/queue'


def build() -> None:
    backup = PAGE.with_name('viewer-before-science20.html')
    if not backup.exists():
        shutil.copy2(PAGE, backup)
    source = backup.read_text()
    manifest = json.loads((QUEUE / 'manifest.json').read_text())
    runs = []
    originals = EXPORT / 'original'
    originals.mkdir(exist_ok=True)
    for task in manifest['tasks'][1:4]:
        native = json.loads((Path(task['trial']) / 'agent/checkpoint-result.json').read_text())
        original = QUEUE / 'store/runs' / native['run_id'] / 'trajectory.json'
        target = originals / f"{task['task']}.json"
        shutil.copy2(original, target)
        assert target.read_bytes() == original.read_bytes()
        runs.append(json.loads((EXPORT / f"{task['task']}.json").read_text()))
    start = source.index('<script type="application/json" id="embedded-trajectories">')
    content = source.index('>', start) + 1
    end = source.index('</script>', content)
    source = source[:content] + json.dumps(runs, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c') + source[end:]
    style = '''<style>
.checkpoint-panel{padding:20px 28px;border-bottom:1px solid #ddd;background:#f7fafc}.checkpoint-panel h3{margin:0 0 8px}.checkpoint-chain{display:flex;gap:8px;overflow-x:auto;padding:14px 0}.checkpoint-node{flex:0 0 108px;border:1px solid #8da7be;border-radius:8px;padding:10px;background:white;text-align:left;cursor:pointer}.checkpoint-node.terminal{border-color:#357a55;background:#edf8f0}.checkpoint-node.active{outline:3px solid #426d9b}.checkpoint-node small{display:block;margin-top:5px}.checkpoint-detail{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}.checkpoint-link{align-self:center;color:#8497a6}.checkpoint-caption{font-size:12px;color:#526273}
</style>'''
    source = source.replace('</head>', style + '</head>')
    function = '''
function renderCheckpoints(){
 let panel=document.getElementById('checkpoint-panel');if(!panel){panel=make('section','checkpoint-panel');panel.id='checkpoint-panel';document.getElementById('run-provenance').after(panel)}panel.replaceChildren();
 const info=current?.original?.checkpoint_info, cps=info?.checkpoints||[];if(!cps.length){panel.hidden=true;return}panel.hidden=false;
 panel.append(make('h3','','检查点 · '+cps.length+' 个'),make('p','checkpoint-caption','C000 起按保存顺序编号，仅用于显示；调用号表示快照覆盖到第几次模型调用。点击节点可定位轨迹。编号跳跃不代表丢失轨迹，后台进程运行期间会暂缓快照。'));
 const chain=make('div','checkpoint-chain'),details=make('div','checkpoint-detail');
 cps.forEach((cp,i)=>{if(i)chain.append(make('span','checkpoint-link','→'));const b=make('button','checkpoint-node'+(cp.resume_phase==='terminal'?' terminal':''));b.type='button';const label='C'+String(i).padStart(3,'0');b.append(make('strong','',label),make('small','','调用 '+cp.model_call_count),make('small','',cp.resume_phase==='terminal'?'终点':cp.boundary_kind==='initial'?'初始':'可续跑边界'));b.title=cp.id;
 b.onclick=()=>{chain.querySelectorAll('button').forEach(x=>x.classList.remove('active'));b.classList.add('active');details.textContent=label+' · 调用 '+cp.model_call_count+'\\nID: '+cp.id+'\\n父节点: '+(cp.parent_id||'无（根节点）')+'\\n批次: '+info.run.batch_id+'\\n分支: '+cp.branch_id+'\\n边界: '+cp.boundary_kind+' / '+cp.resume_phase+'\\n审计游标: '+cp.audit_cursor+' · 决策游标: '+cp.decision_cursor+'\\n状态: '+cp.availability+' · '+(cp.resume_phase==='terminal'?'终点可复核评分，无下一轮模型调用':cp.can_continue_recorded_dependencies?'原存储依赖可用，可续跑':'需检查存储依赖')+'\\n保存时间: '+new Date(cp.created_at*1000).toLocaleString()+'\\nJSON 包含检查点元数据；实际恢复仍需要原 checkpoint store。';const index=current.steps.findIndex(s=>s.data.sampling_index===cp.model_call_count);if(index>=0)jump(index);};chain.append(b)});panel.append(chain,details);details.textContent='终点检查点：'+info.head_checkpoint_id+' · 点击节点查看详情和定位轨迹。';
}
'''
    source = source.replace('function renderAll(){renderMenus();updateStats();renderProvenance();renderTimeline();renderCards()}', function + '\nfunction renderAll(){renderMenus();updateStats();renderProvenance();renderTimeline();renderCards();renderCheckpoints()}')
    source = source.replace("已载入三条完整轨迹 · 顶部 TASKS 切换 · 灰色标签区分继承历史与本次执行 · token 缺失或费用不明时显示 —", "已载入 Science 三条完整轨迹 · 顶部 TASKS 切换 · 检查点链可点击定位 · 评分来自 Harbor verifier")
    PAGE.write_text(source)
    print(PAGE)


if __name__ == '__main__':
    build()
