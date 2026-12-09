"""Export a metadata-only batch tree from the local checkpoint Repository."""
import argparse
import json
from pathlib import Path

from minisweagent.mini_checkpoint.repository import Repository

ROOT = Path(__file__).resolve().parents[1]


def collect(store: Path, report: Path) -> dict:
    repo = Repository(store)
    run_report = json.loads(report.read_text())
    imported = json.loads((report.parent.parent / 'import-report.json').read_text())
    heads = [imported['checkpoint_id'], run_report['first']['head'], run_report['second']['head']]
    nodes, groups = {}, {}
    names = ['原始起跑', '原始续跑', '第一次验证续跑', '第二次验证续跑']
    for head in heads:
        for node in reversed(repo.ancestors(head)):
            if node['id'] in nodes:
                continue
            run = repo.get_run(node['run_id'])
            branch = repo.get_branch(node['branch_id'])
            key = run['id']
            if key not in groups:
                groups[key] = dict(id=key, batch_id=branch['batch_id'], branch_id=branch['id'],
                                   label=f'批次 {len(groups)+1:02d}', name=names[len(groups)],
                                   source=run['source_checkpoint_id'], status=run['status'], nodes=[])
            item = dict(id=node['id'], parent=node['parent_id'], run_id=key,
                        batch_id=branch['batch_id'], calls=node['model_call_count'],
                        decisions=node['decision_cursor'], boundary=node['boundary_kind'])
            nodes[item['id']] = item
            groups[key]['nodes'].append(item['id'])
    rows = list(groups.values())
    children = {key: [] for key in nodes}
    for node in nodes.values():
        if node['parent']:
            children[node['parent']].append(node['id'])
    for row in rows:
        row['inherited'] = nodes[row['source']]['calls'] if row['source'] else 0
        row['total'] = nodes[row['nodes'][-1]]['calls']
        row['new_calls'] = row['total'] - row['inherited']
    return dict(task='dna-storage-codec', rows=rows, nodes=list(nodes.values()), heads=heads,
                forks=[key for key, values in children.items() if len(values) > 1],
                batch_count=len({row['batch_id'] for row in rows}),
                new_calls=sum(row['new_calls'] for row in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--store', type=Path, default=ROOT / 'benchmark_runs/tree-rsi-validation/store')
    parser.add_argument('--report', type=Path, default=ROOT / 'benchmark_runs/tree-rsi-validation/continuation-chain/report.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'benchmark_runs/tree-rsi-validation/tree.html')
    args = parser.parse_args()
    data = collect(args.store, args.report)
    template = (ROOT / 'docs/checkpoint/tree-viewer.html').read_text()
    encoded = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    assert template.count('__TREE_DATA__') == 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace('__TREE_DATA__', encoded))
    print(json.dumps({'output': str(args.output), 'batches': data['batch_count'], 'forks': len(data['forks']), 'calls': data['new_calls'], 'checkpoints': len(data['nodes'])}))
