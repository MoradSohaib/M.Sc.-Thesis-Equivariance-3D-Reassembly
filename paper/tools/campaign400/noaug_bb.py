"""Breaking Bad: the model of an ablation run beside the reported model, for the ablations and the comparison tables of
the thesis and the paper. The runs are the model trained without augmentation (prefix noaug) and the one trained with
it but without the consistency term (prefix nocons).

Reads the run's results table (notebook 11's tables/checkpoint-<run>-best/breaking_bad.csv: one row per set, group and
label setting, from the full evaluations), the run's evaluation folder (eval/checkpoint-<run>-best/breaking_bad: every
assembly of every set), the reported model's full GPU evaluations (thesis/Pic/Results/data/bb_eval_epoch384.csv) and,
for the held-out everyday objects, the CPU campaign's scenes (campaign/eval/breaking_bad/everyday_val) to pair the two
models assembly by assembly.

Part accuracy, rotation error, translation error and Chamfer distance are means over assemblies, the convention of
bb_eval_epoch384.csv and of the published tables, and are computed from the run's per-assembly files. The run's table
gives the fracture head's precision and recall and serves as a check on part accuracy, translation and Chamfer
distance. Its "Euler RMSE" column is V8's mean over pieces, a different and larger number, and is never used.

Writes one row per set, group and label setting. The 2+ rows are the two groups weighted by their assemblies, as the
thesis's and the paper's tables pool them.

usage: python3 noaug_bb.py RUN_TABLE REPORTED_CSV OUT_CSV RUN_EVAL_BB [CAMPAIGN_EVAL_BB] [--prefix NAME]
       (NAME: the prefix of the run's columns, noaug by default)
"""
import csv
import glob
import json
import math
import sys
from pathlib import Path

args = sys.argv[1:]
prefix = "noaug"
if "--prefix" in args:
    i = args.index("--prefix")
    prefix = args[i + 1]
    del args[i:i + 2]
run_rows = list(csv.DictReader(open(args[0])))
reported_rows = list(csv.DictReader(open(args[1])))
OUT, RUN_EVAL = args[2], Path(args[3])
CAMPAIGN = Path(args[4]) if len(args) > 4 else None


def assemblies(folder):
    files = sorted(glob.glob(f"{folder}/*_metrics*.json"))
    return {s["_scene"]: s for s in json.load(open(files[0])).get("assembly_scenes", [])} if files else {}


def mean(x):
    return sum(x) / len(x)


def check(name, mine, table, tol=1e-6):
    if abs(mine - table) > tol * max(1.0, abs(table)):
        print(f"warning: {name}: {mine} from the assemblies, {table} in the run's table")


rows = []
for name in ("everyday_val", "everyday_train", "artifact", "vc_artifact", "vc_everyday"):
    for labels in ("predicted", "true"):
        groups = {}
        for group in ("2-20", "21+"):
            a = next((r for r in run_rows if (r["set"], r["group"], r["labels"], r["variant"]) == (name, group, labels, "default")), None)
            b = next((r for r in reported_rows if (r["set"], r["group"], r["labels"], r["variant"]) == (name, group, labels, "default")), None)
            scenes = assemblies(RUN_EVAL / name / group / labels)
            if not a or not b or not scenes:
                continue
            pa = [s["part_accuracy"] for s in scenes.values()]
            m = mean(pa)
            row = {"set": name, "group": group, "labels": labels, "assemblies": len(scenes),
                   f"{prefix}_PA": m, f"{prefix}_PA_se": math.sqrt(sum((v - m) ** 2 for v in pa) / (len(pa) - 1) / len(pa)),
                   f"{prefix}_RE": mean([s["euler_rmse_deg"] for s in scenes.values()]),
                   f"{prefix}_TE": mean([s["rmse_t"] for s in scenes.values()]),
                   f"{prefix}_CD": mean([s["chamfer"] for s in scenes.values()]),
                   f"{prefix}_head_precision": float(a["head precision"]), f"{prefix}_head_recall": float(a["head recall"]),
                   "reported_assemblies": int(b["scenes"]), "reported_PA": float(b["PA"]), "reported_RE": float(b["RMSE_R_euler_deg"]),
                   "reported_TE": float(b["RMSE_T"]), "reported_CD": float(b["CD"]),
                   "reported_head_precision": float(b["head_precision"]), "reported_head_recall": float(b["head_recall"]),
                   "paired_difference": "", "paired_se": "", "better": "", "worse": ""}
            where = f"{name} {group} {labels}"
            if int(a["scenes"]) != len(scenes):
                print(f"warning: {where}: {len(scenes)} assemblies, {a['scenes']} in the run's table")
            check(f"{where} PA", m, float(a["PA"]))
            check(f"{where} TE", row[f"{prefix}_TE"], float(a["RMSE(T)"]))
            check(f"{where} CD", row[f"{prefix}_CD"], float(a["CD"]))
            if CAMPAIGN and name == "everyday_val":
                y = assemblies(CAMPAIGN / name / group / labels)
                keys = sorted(set(scenes) & set(y))
                if keys:
                    d = [scenes[k]["part_accuracy"] - y[k]["part_accuracy"] for k in keys]
                    dm = mean(d)
                    row.update(paired_difference=dm, paired_se=math.sqrt(sum((v - dm) ** 2 for v in d) / (len(d) - 1) / len(d)),
                               better=sum(v > 1e-9 for v in d), worse=sum(v < -1e-9 for v in d))
            groups[group] = row
            rows.append(row)
        if len(groups) == 2:      # 2+: both groups weighted by their assemblies, as the tables pool them
            g, h = groups["2-20"], groups["21+"]
            n = g["assemblies"] + h["assemblies"]
            pooled = {"set": name, "group": "2+", "labels": labels, "assemblies": n,
                      "reported_assemblies": g["reported_assemblies"] + h["reported_assemblies"]}
            for k in (f"{prefix}_PA", f"{prefix}_RE", f"{prefix}_TE", f"{prefix}_CD", "reported_PA", "reported_RE", "reported_TE", "reported_CD"):
                pooled[k] = (g[k] * g["assemblies"] + h[k] * h["assemblies"]) / n
            rows.append(pooled)
fields = list(rows[0].keys())
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow({k: (float(f"{v:.9g}") if isinstance(v, float) else v) for k, v in r.items()})
print(len(rows), "rows ->", OUT)
