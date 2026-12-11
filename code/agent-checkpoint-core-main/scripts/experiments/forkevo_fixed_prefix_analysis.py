"""Audit official outcomes and the finer score on a fixed checkpoint."""
import json
import re
import statistics
from pathlib import Path

from forkevo_fixed_prefix import N, NAME, OUT


def main():
    rows = json.loads((OUT/"rows.json").read_text())
    assert len(rows) == 2*N
    result={}
    for depth in (3,9):
        selected = [row for row in rows if row["depth"]==depth]
        assert len({row["source_checkpoint"] for row in selected}) == 1
        assert len({row["index"] for row in selected}) == N
        values=[]
        for row in selected:
            if "reward" not in row:
                continue
            for arm in (f"cp{depth}",f"cp{depth}-verify"):
                trial = OUT/"trials"/f"scale-{NAME}-{row['index']:02d}-{arm}-{row['attempt']}"
                log=trial/"verifier/test-stdout.txt"
                marker=trial/"checkpoint-evaluation.json"
                if not log.exists() or not marker.exists():
                    continue
                report=json.loads(marker.read_text())
                if report["status"]!="completed" or (report["score"]["rewards"] or {}).get("reward")!=row["reward"]:
                    continue
                counts=re.findall(r"Summary: (\d+) passed, (\d+) failed out of 63 tests",log.read_text(errors="replace"))
                if counts:
                    passed,failed=map(int,counts[-1])
                    assert passed+failed==63 and (passed==63)==row["reward"]
                    values.append(passed)
                    break
        result[depth]=dict(scores=values, mean=statistics.mean(values) if values else None,
                           standard_deviation=statistics.stdev(values) if len(values)>1 else None)
    (OUT/"subcase-analysis.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
