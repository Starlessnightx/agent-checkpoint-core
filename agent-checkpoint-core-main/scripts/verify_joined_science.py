"""Run the unchanged Science verifier against a separate copy of exported artifacts."""
import json
import shutil
import subprocess
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'benchmark_runs/joined-science'
TASK = Path(os.environ.get("SCIENCE_TASK_ROOT", ROOT / "benchmark_runs/automation/science-0.1-tasks")).expanduser() / "dna-storage-codec"
logs = OUT / 'verifier'
logs.mkdir(exist_ok=True)
work = OUT / 'verifier-app'
shutil.copytree(OUT / 'artifacts', work)
build = subprocess.run(['docker', 'build', '-t', 'mini-science-dna-verifier:local', str(TASK / 'tests')], capture_output=True, text=True)
(OUT / 'verifier-build.log').write_text(build.stdout + build.stderr)
build.check_returncode()
result = subprocess.run(['docker', 'run', '--rm', '--network=none', '--cpus=1', '--memory=4g', '-v', str(work) + ':/app', '-v', str(logs) + ':/logs/verifier', 'mini-science-dna-verifier:local', 'bash', '/tests/test.sh'], capture_output=True, text=True, timeout=420)
(OUT / 'verifier.log').write_text(result.stdout + result.stderr)
report = json.loads((OUT / 'report.json').read_text())
report.update(full_verifier_run=True, verifier_returncode=result.returncode, reward=(logs / 'reward.txt').read_text().strip())
if (logs / 'ctrf.json').exists():
    report['verifier_summary'] = json.loads((logs / 'ctrf.json').read_text()).get('results', {}).get('summary', {})
(OUT / 'report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
