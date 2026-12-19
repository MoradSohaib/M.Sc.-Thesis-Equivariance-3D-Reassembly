"""Collect every finished evaluation of the campaign: one summary row per evaluation folder and one row per scene.
usage: python3 collect.py CAMPAIGN_DIR OUT_DIR [EVAL_FOLDER]   (EVAL_FOLDER: eval, the default, or eval_last)
Writes OUT_DIR/summary.csv (dataset, set, group, labels/variant, scenes, PA, PA s.e., RE (Euler, per scene), TE, CD,
geodesic per scene, fragment acc@5, head precision and recall) and OUT_DIR/per_scene.csv."""
import csv
import glob
import json
import math
import os
import sys

camp, out = sys.argv[1:3]
EV = sys.argv[3] if len(sys.argv) > 3 else "eval"
os.makedirs(out, exist_ok=True)
summary, scenes = [], []
for path in sorted(glob.glob(os.path.join(camp, EV, "**", "*_metrics*.json"), recursive=True)):   # val_metrics_jitter0.01.json too
    folder = os.path.relpath(os.path.dirname(path), os.path.join(camp, EV))
    parts = folder.split(os.sep)
    if len(parts) < 4:
        continue
    dataset, name, group, tag = parts[0], parts[1], parts[2], parts[3]
    labels, _, variant = tag.partition("-")
    d = json.load(open(path))
    rows = d.get("assembly_scenes") or []
    if not rows:
        continue
    pa = [float(r["part_accuracy"]) for r in rows]
    n = len(pa)
    mean = sum(pa) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in pa) / max(n - 1, 1) / n) if n > 1 else float("nan")
    avg = lambda k: sum(float(r[k]) for r in rows) / n
    summary.append({"dataset": dataset, "set": name, "group": group, "labels": labels, "variant": variant or "default",
                    "scenes": n, "PA": mean, "PA_se": se, "RE": avg("euler_rmse_deg"), "TE": avg("rmse_t"),
                    "CD": avg("chamfer"), "geo_scene": avg("geodesic_deg"),
                    "frag_acc5": d.get("acc@5deg"), "frag_median_deg": d.get("geodesic_median_deg"),
                    "head_precision": d.get("seg_precision"), "head_recall": d.get("seg_recall"),
                    "fragments": d.get("geodesic_fragments") or d.get("fragments"), "folder": folder})
    for r in rows:
        scenes.append({"dataset": dataset, "set": name, "group": group, "labels": labels,
                       "variant": variant or "default", "scene": r.get("_scene"), "category": r.get("_category"),
                       "pieces": r.get("fragments"), "PA": r["part_accuracy"], "RE": r["euler_rmse_deg"],
                       "TE": r["rmse_t"], "CD": r["chamfer"], "geo": r["geodesic_deg"]})
for name, rows in (("summary.csv", summary), ("per_scene.csv", scenes)):
    if rows:
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
print(len(summary), "evaluations,", len(scenes), "scene rows")
for r in summary:
    print(f"{r['folder']:70s} n={r['scenes']:5d} PA {100 * r['PA']:5.1f} ±{100 * r['PA_se']:4.1f} RE {r['RE']:6.2f} "
          f"TE {100 * r['TE']:5.2f} CD {1000 * r['CD']:6.2f} head P {r['head_precision'] if r['head_precision'] is None else round(r['head_precision'], 3)} "
          f"R {r['head_recall'] if r['head_recall'] is None else round(r['head_recall'], 3)}")
