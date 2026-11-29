#!/usr/bin/env python3
"""Compare completed benchmark summaries without inventing missing values."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("summaries", nargs="+", type=Path, help="summary.json paths or run folders")
a = p.parse_args()
print("run\tmodel\tgen median t/s\tprompt median t/s\twall median s\truns")
for path in a.summaries:
    if path.is_dir(): path /= "summary.json"
    data = json.loads(path.read_text())
    vals = [str(data.get(k)) if data.get(k) is not None else "UNKNOWN" for k in
            ("generation_tps_median", "prompt_tps_median", "wall_s_median", "runs")]
    print(f"{path.parent.name}\t{Path(data.get('model_path') or '?').name}\t" + "\t".join(vals))
