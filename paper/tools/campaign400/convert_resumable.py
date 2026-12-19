"""V8's scripts.convert_external, resumable after a machine restart (V8 unchanged: its own parser, task list,
_convert, CSV layout and summary). Every converted assembly's report row is kept in OUT/.rows/<subset>/ as it is
made, so a rerun converts only what is left; the CSV is written once every assembly has its row, in V8's order.

usage: convert_resumable.py V8 [--pick N] SOURCE... --out OUT [convert_external's density flags]
  --pick N   only N evenly spread assemblies of each source (as convert_subset.py), for the sweeps
"""
import csv
import json
import os
import re
import sys
from pathlib import Path

v8, argv = sys.argv[1], sys.argv[2:]
pick = 0
if "--pick" in argv:
    i = argv.index("--pick")
    pick = int(argv[i + 1])
    argv = argv[:i] + argv[i + 2:]
sys.path[:0] = [os.path.join(v8, "src"), v8]
os.chdir(v8)
import numpy as np                                                  # noqa: E402
import scripts.convert_external as ce                                # noqa: E402
from reassembly.data.external import Preparation                    # noqa: E402

args = ce.build_parser().parse_args(argv)
assert not args.reference, "the density is given explicitly in this campaign"
settings = Preparation(edge=args.edge, faces=args.faces, tolerance=args.tolerance, scale=args.scale,
                       isotropic=args.isotropic)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
sources = [Path(s) for s in args.sources]
subsets = args.subsets or [ce._subset_name(s) for s in sources]
for source, subset in zip(sources, subsets):
    tasks_all = ce._tasks(source, args.split, args.limit)
    wanted = len(tasks_all) if not pick else min(pick, len(tasks_all))
    if (out / f"{subset}.csv").is_file() and sum(1 for _ in open(out / f"{subset}.csv")) - 1 >= wanted:
        print(f"{subset}: converted before ({wanted} assemblies)")
        continue
    tasks = tasks_all
    if pick:
        tasks = [tasks[i] for i in sorted(set(np.linspace(0, len(tasks) - 1, pick).round().astype(int)))]
    cache = out / ".rows" / subset
    cache.mkdir(parents=True, exist_ok=True)
    report = out / f"{subset}.csv"
    if report.is_file():          # an earlier, smaller run (--pick fewer): keep its assemblies, convert the rest
        for row in csv.DictReader(open(report, newline="")):
            name = cache / (re.sub(r"[^A-Za-z0-9._-]+", "_", row["entry"]) + ".json")
            if not name.is_file() and (out / subset / row.get("scene", "-")).is_dir():
                name.write_text(json.dumps(row))
    print(f"\n{source} -> {out / subset}: {len(tasks)} assemblies", flush=True)
    rows = []
    for index, task in enumerate(tasks, 1):
        name = cache / (re.sub(r"[^A-Za-z0-9._-]+", "_", task[2]) + ".json")
        if name.is_file():
            rows.append(json.loads(name.read_text()))
            continue
        row = ce._convert(task, str(out), subset, settings)
        name.write_text(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        rows.append(row)
        print(f"\r  {index}/{len(tasks)}", end="", flush=True)
    print()
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(out / f"{subset}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(ce._summary(subset, rows))
