"""V8's scripts.convert_external on the assemblies START..STOP of a source's task list (V8 unchanged), skipping any
already converted; rows go to OUT/<subset>.shard<START>.csv. usage: convert_shard.py V8 SOURCE SUBSET OUT EDGE START STOP
[--isotropic]   With MERGE as EDGE: write OUT/<subset>.csv from the shard files."""
import csv, glob, os, sys
from pathlib import Path
v8, source, subset, out, edge = sys.argv[1:6]
outdir = Path(out)
if edge == "MERGE":
    rows = []
    for f in sorted(glob.glob(str(outdir / f"{subset}.shard*.csv"))):
        rows += list(csv.DictReader(open(f)))
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(outdir / f"{subset}.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print("merged", len(rows), "rows"); sys.exit(0)
start, stop = int(sys.argv[6]), int(sys.argv[7])
isotropic = "--isotropic" in sys.argv[8:]
sys.path[:0] = [os.path.join(v8, "src"), v8]
os.chdir(v8)
import scripts.convert_external as ce
from reassembly.data.external import Preparation
tasks = ce._tasks(Path(source), "all", 0)[start:stop]
settings = Preparation(edge=float(edge), isotropic=isotropic)
outdir.mkdir(parents=True, exist_ok=True)
rows = []
for index, task in enumerate(tasks, 1):
    entry = task[2]
    if (outdir / subset / entry).is_dir():
        rows.append({"entry": entry, "status": "converted before (row not kept)"})
        continue
    rows.append(ce._convert(task, str(outdir), subset, settings))
    print(f"\r  {index}/{len(tasks)}", end="", flush=True)
print()
cols = list(dict.fromkeys(k for r in rows for k in r))
with open(outdir / f"{subset}.shard{start:04d}.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(ce._summary(subset, [r for r in rows if "scene" in r]))
