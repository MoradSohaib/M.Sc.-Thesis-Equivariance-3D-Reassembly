"""V8's scripts.convert_external on an evenly spread subset of a source's assemblies (V8 unchanged: its own task
list, _convert and CSV layout). usage: convert_subset.py V8 SOURCE SUBSET OUT EDGE COUNT [--isotropic]"""
import csv, os, sys
from pathlib import Path
v8, source, subset, out, edge, count = sys.argv[1:7]
isotropic = "--isotropic" in sys.argv[7:]
sys.path[:0] = [os.path.join(v8, "src"), v8]
os.chdir(v8)
import numpy as np
import scripts.convert_external as ce
from reassembly.data.external import Preparation
tasks = ce._tasks(Path(source), "all", 0)
pick = sorted(set(np.linspace(0, len(tasks) - 1, int(count)).round().astype(int)))
tasks = [tasks[i] for i in pick]
settings = Preparation(edge=float(edge), isotropic=isotropic)
outdir = Path(out)
outdir.mkdir(parents=True, exist_ok=True)
print(f"{source} -> {outdir / subset}: {len(tasks)} of the assemblies (evenly spread)")
rows = []
for index, task in enumerate(tasks, 1):
    rows.append(ce._convert(task, str(outdir), subset, settings))
    print(f"\r  {index}/{len(tasks)}", end="", flush=True)
print()
columns = list(dict.fromkeys(k for r in rows for k in r))
with open(outdir / f"{subset}.csv", "w", newline="") as handle:
    w = csv.DictWriter(handle, fieldnames=columns)
    w.writeheader()
    w.writerows(rows)
print(ce._summary(subset, rows))
