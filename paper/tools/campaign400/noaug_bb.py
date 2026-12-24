"""Breaking Bad: the model trained without augmentation beside the reported model, for the ablation and the comparison
tables of the thesis and the paper.

Reads the run's own results table (notebook 11's tables/checkpoint-v8-400-noaug-best/breaking_bad.csv: one row per set,
group and label setting, from the full evaluations), the reported model's full GPU evaluations
(thesis/Pic/Results/data/bb_eval_epoch384.csv), and, for the held-out everyday objects, both models' scenes (the run's
eval/checkpoint-v8-400-noaug-best/breaking_bad/everyday_val and the CPU campaign's eval/breaking_bad/everyday_val) to
pair them assembly by assembly. Writes one row per set, group and label setting; the 2+ rows are the two groups weighted
by their assemblies, as the thesis's and the paper's tables pool them.

usage: python3 noaug_bb.py NOAUG_TABLE REPORTED_CSV OUT_CSV [NOAUG_EVAL_BB CAMPAIGN_EVAL_BB]
"""
import csv
import json
import math
import sys
from pathlib import Path

noaug_rows = list(csv.DictReader(open(sys.argv[1])))
reported_rows = list(csv.DictReader(open(sys.argv[2])))
OUT = sys.argv[3]
pair_dirs = (Path(sys.argv[4]), Path(sys.argv[5])) if len(sys.argv) > 5 else None


def scenes(folder):
    files = sorted(folder.glob("*_metrics*.json"))
    if not files:
        return {}
    return {s["_scene"]: s["part_accuracy"] for s in json.load(open(files[0])).get("assembly_scenes", [])}


rows = []
for name in ("everyday_val", "everyday_train", "artifact", "vc_artifact", "vc_everyday"):
    for labels in ("predicted", "true"):
        groups = {}
        for group in ("2-20", "21+"):
            a = next((r for r in noaug_rows if (r["set"], r["group"], r["labels"], r["variant"]) == (name, group, labels, "default")), None)
            b = next((r for r in reported_rows if (r["set"], r["group"], r["labels"], r["variant"]) == (name, group, labels, "default")), None)
            if not a or not b:
                continue
            row = {"set": name, "group": group, "labels": labels, "assemblies": int(a["scenes"]),
                   "noaug_PA": float(a["PA"]), "noaug_PA_se": float(a["PA s.e."]), "noaug_RE": float(a["Euler RMSE"]),
                   "noaug_TE": float(a["RMSE(T)"]), "noaug_CD": float(a["CD"]),
                   "noaug_head_precision": float(a["head precision"]), "noaug_head_recall": float(a["head recall"]),
                   "reported_assemblies": int(b["scenes"]), "reported_PA": float(b["PA"]), "reported_RE": float(b["RMSE_R_euler_deg"]),
                   "reported_TE": float(b["RMSE_T"]), "reported_CD": float(b["CD"]),
                   "reported_head_precision": float(b["head_precision"]), "reported_head_recall": float(b["head_recall"]),
                   "paired_difference": "", "paired_se": "", "better": "", "worse": ""}
            if pair_dirs and name == "everyday_val":
                x, y = scenes(pair_dirs[0] / name / group / labels), scenes(pair_dirs[1] / name / group / labels)
                keys = sorted(set(x) & set(y))
                if keys:
                    d = [x[k] - y[k] for k in keys]
                    m = sum(d) / len(d)
                    row.update(paired_difference=m, paired_se=math.sqrt(sum((v - m) ** 2 for v in d) / (len(d) - 1) / len(d)),
                               better=sum(v > 1e-9 for v in d), worse=sum(v < -1e-9 for v in d))
            groups[group] = row
            rows.append(row)
        if len(groups) == 2:      # 2+: both groups weighted by their assemblies, as the tables pool them
            g, h = groups["2-20"], groups["21+"]
            n = g["assemblies"] + h["assemblies"]
            pooled = {"set": name, "group": "2+", "labels": labels, "assemblies": n,
                      "reported_assemblies": g["reported_assemblies"] + h["reported_assemblies"]}
            for k in ("noaug_PA", "noaug_RE", "noaug_TE", "noaug_CD", "reported_PA", "reported_RE", "reported_TE", "reported_CD"):
                pooled[k] = (g[k] * g["assemblies"] + h[k] * h["assemblies"]) / n
            rows.append(pooled)
fields = list(rows[0].keys())
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
print(len(rows), "rows ->", OUT)
