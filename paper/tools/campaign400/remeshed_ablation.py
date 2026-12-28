"""The remeshed Breaking Bad test for the two ablation runs beside the reported model: every held-out everyday assembly
of 2-20 pieces (5,946), each piece remeshed on its own (edge drawn from 0.012-0.018), its breaks opened by up to 0.003
and their vertices jittered by 0.0005, with predicted and with true breaks. This is the "Remeshed, opened, jittered"
test of the paper's evaluation-choices table (Sec. bbextra) and notebook 11's bb_extra variant "remeshed".

Reads each model's val_metrics JSON of the test: for the two runs the files of the outputs bucket
(v8-400-<run>/eval/checkpoint-v8-400-<run>-best/breaking_bad/everyday_val/2-20/<labels>-remeshed/
val_metrics_iso0.012-0.018j0.0005g0.003.json, GPU), for the reported model the CPU campaign's
(campaign/eval/breaking_bad/everyday_val/2-20/<labels>-remeshed/val_metrics.json). The settings of every file are
checked against each other, and the models are paired assembly by assembly.

Writes a summary (one row per model and label setting: part accuracy, rotation error = mean over assemblies of each
assembly's euler_rmse_deg, as in the tables, translation error, Chamfer distance, the break head's precision and recall
with predicted breaks, and the paired difference to the reported model with its standard error and the assemblies that
changed) and every assembly's part accuracy for every model and setting.

usage: python3 remeshed_ablation.py SUMMARY.csv SCENES.csv REPORTED_PRED REPORTED_TRUE \
           --run noaug PRED TRUE --run nocons PRED TRUE
"""
import csv
import json
import math
import statistics as st
import sys

args = sys.argv[1:]
summary_path, scenes_path, rep_pred, rep_true = args[:4]
models = {"reported": (rep_pred, rep_true)}
rest = args[4:]
while rest:
    assert rest[0] == "--run", rest
    models[rest[1]] = (rest[2], rest[3])
    rest = rest[4:]


def settings(j):
    """The remeshing settings of a file: (edge low, edge high, gap, jitter)."""
    if "remesh" in j:   # an evaluation of notebook 11
        r = j["remesh"]
        return (float(r["edge"][0]), float(r["edge"][1]), float(r["gap"]), float(r["jitter"]))
    f = j["flags"]       # the CPU campaign
    i = f.index("--remesh_edge")
    return (float(f[i + 1]), float(f[i + 2]), float(f[f.index("--remesh_gap") + 1]),
            float(f[f.index("--remesh_jitter") + 1]))


data, head = {}, {}
for name, paths in models.items():
    for labels, path in zip(("predicted", "true"), paths):
        j = json.load(open(path))
        if (name, labels) != ("reported", "predicted"):
            assert settings(j) == settings(json.load(open(models["reported"][0]))), (name, labels, settings(j))
        data[name, labels] = {s["_scene"]: s for s in j["assembly_scenes"]}
        head[name, labels] = (j.get("seg_precision"), j.get("seg_recall"))
keys = sorted(set.intersection(*(set(v) for v in data.values())))
assert all(len(v) == len(keys) for v in data.values()), {k: len(v) for k, v in data.items()}

rows = []
for (name, labels), scenes in data.items():
    pa = [scenes[k]["part_accuracy"] for k in keys]
    ref = [data["reported", labels][k]["part_accuracy"] for k in keys]
    diff = [a - b for a, b in zip(pa, ref)]
    p, r = head[name, labels]
    rows.append({
        "model": name, "labels": labels, "assemblies": len(keys),
        "part_accuracy": round(100 * st.mean(pa), 4),   # four decimals: the tables round once
        "rotation_error_deg": round(st.mean(scenes[k]["euler_rmse_deg"] for k in keys), 2),
        "translation_error": round(st.mean(scenes[k]["rmse_t"] for k in keys), 5),
        "chamfer": round(st.mean(scenes[k]["chamfer"] for k in keys), 6),
        "head_precision": round(p, 3) if labels == "predicted" and p is not None else "",
        "head_recall": round(r, 3) if labels == "predicted" and r is not None else "",
        "minus_reported": "" if name == "reported" else round(100 * st.mean(diff), 3),
        "minus_reported_se": "" if name == "reported" else round(100 * st.stdev(diff) / math.sqrt(len(diff)), 3),
        "better": "" if name == "reported" else sum(d > 1e-9 for d in diff),
        "worse": "" if name == "reported" else sum(d < -1e-9 for d in diff),
    })
with open(summary_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with open(scenes_path, "w", newline="") as f:
    cols = [f"{name}_{labels}" for name, labels in data]
    w = csv.writer(f)
    w.writerow(["scene", "fragments"] + cols)
    for k in keys:
        w.writerow([k, data["reported", "predicted"][k]["fragments"]]
                   + [round(data[c][k]["part_accuracy"], 4) for c in data])
for r in rows:
    print(r)
