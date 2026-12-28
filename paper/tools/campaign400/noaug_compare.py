"""The model of an ablation run beside the reported model, for the thesis's and the paper's ablations. The runs are
the model trained without augmentation (prefix noaug) and the one trained with it but without the consistency term
(prefix nocons).

Reads notebook 11's evaluation folder of the run (eval/checkpoint-<run>-best: scans/, stored/ and preparations/,
where the variant "augmented" is the reported model scored in the same GPU run) and the CPU campaign's evaluations of
the reported model (campaign/eval), and writes one row per set, preparation and label setting: part accuracy and its
standard error, the fracture head's precision and recall, and the paired difference over the same assemblies
(reported minus the run's model; against the same GPU run where it scored the reported model, else against the CPU
campaign). With the two training histories it also writes the seconds of every epoch. With --scenes it also writes
both models' part accuracy for every assembly of the scan sets in their reported preparations, as scored in the
run's GPU run.

usage: python3 noaug_compare.py RUN_EVAL CAMPAIGN_EVAL OUT_CSV [REPORTED_HISTORY RUN_HISTORY OUT_EPOCHS_CSV]
       [--prefix NAME] [--scenes OUT_SCENES_CSV]   (NAME: the prefix of the run's columns, noaug by default)
"""
import csv
import json
import math
import sys
from pathlib import Path

args = sys.argv[1:]
options = {"--prefix": "noaug", "--scenes": None}
for flag in options:
    if flag in args:
        i = args.index(flag)
        options[flag] = args[i + 1]
        del args[i:i + 2]
prefix = options["--prefix"]
N, C, OUT = Path(args[0]), Path(args[1]), args[2]
PREPS = {"fantastic_breaks": ["fb_iso0.01", "fb_iso0.0125", "fb_iso0.015", "fb_iso0.0175", "fb_iso0.02", "fb_thin0.015"],
         "fractura_real": ["fractura_iso0.0075", "fractura_iso0.01", "fractura_iso0.0125", "fractura_iso0.0175",
                           "fractura_iso0.02", "fractura_thin0.015"],
         "bone_real": ["fractura_iso0.0075", "fractura_iso0.01", "fractura_iso0.0125", "fractura_iso0.015",
                       "fractura_iso0.0175", "fractura_iso0.02", "fractura_thin0.015"],
         "bone_synthetic": ["fractura_iso0.0075", "fractura_iso0.01", "fractura_iso0.0125", "fractura_iso0.015",
                            "fractura_iso0.0175", "fractura_iso0.02", "fractura_thin0.015"]}
# the preparation each set is reported with (thesis Table tab:sets), and the campaign's names of the edge lengths
REPORTED = {"fantastic_breaks": "fb_iso0.0075", "fractura_real": "fractura_iso0.015", "bone_real": "fractura_iso0.0125",
            "bone_synthetic": "cleaned"}
CAMPAIGN_NAME = {"fb_iso0.01": "fb_iso0.010", "fb_iso0.02": "fb_iso0.020", "fractura_iso0.01": "fractura_iso0.010",
                 "fractura_iso0.02": "fractura_iso0.020"}


def load(path):
    if not path.is_file():
        return None
    d = json.load(open(path))
    scenes = {s["_scene"]: s["part_accuracy"] for s in d.get("assembly_scenes", [])}
    if not scenes:
        return None
    x = list(scenes.values())
    m = sum(x) / len(x)
    se = math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x)) if len(x) > 1 else float("nan")
    return {"scenes": scenes, "pa": m, "se": se, "precision": d.get("seg_precision"), "recall": d.get("seg_recall")}


def paired(a, b):
    keys = sorted(set(a["scenes"]) & set(b["scenes"]))
    diff = [b["scenes"][k] - a["scenes"][k] for k in keys]
    m = sum(diff) / len(diff)
    se = math.sqrt(sum((v - m) ** 2 for v in diff) / (len(diff) - 1) / len(diff)) if len(diff) > 1 else float("nan")
    return m, se, sum(v > 1e-9 for v in diff), sum(v < -1e-9 for v in diff), len(keys)


def fmt(v, digits=4):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else (round(v, digits) if isinstance(v, float) else v)


rows = []
for st in PREPS:
    for lab in ("predicted", "true"):
        runs = [("reported", REPORTED[st], N / f"scans/{st}/2-20/{lab}", N / f"scans/{st}/2-20/{lab}-augmented",
                 C / f"scans/{st}/2-20/{lab}"),
                ("stored", "stored", N / f"stored/{st}/2-20/{lab}", N / f"stored/{st}/2-20/{lab}-augmented", None),
                ("chance", REPORTED[st], N / f"scans/{st}/2-20/{lab}-chance", None, None)]
        runs += [(p, p, N / f"preparations/{st}@{p}/2-20/{lab}", None,
                  C / f"preparations/{st}@{CAMPAIGN_NAME.get(p, p)}/2-20/{lab}") for p in PREPS[st]]
        for kind, prep, run_dir, gpu_dir, cpu_dir in runs:
            a = load(run_dir / "all_metrics.json")
            if a is None:
                continue
            g = load(gpu_dir / "all_metrics.json") if gpu_dir else None
            c = load(cpu_dir / "all_metrics.json") if cpu_dir else None
            ref, against = (g, "gpu") if g else ((c, "cpu") if c else (None, ""))
            p = paired(a, ref) if ref else (None,) * 5
            edge = prep.split("iso")[1] if "iso" in prep else ""
            rows.append({"set": st, "labels": lab, "run": kind, "preparation": prep, "edge": edge,
                         "assemblies": len(a["scenes"]), f"{prefix}_PA": fmt(a["pa"]), f"{prefix}_PA_se": fmt(a["se"]),
                         f"{prefix}_head_precision": fmt(a["precision"]), f"{prefix}_head_recall": fmt(a["recall"]),
                         "reported_gpu_PA": fmt(g["pa"]) if g else "", "reported_gpu_PA_se": fmt(g["se"]) if g else "",
                         "reported_gpu_head_precision": fmt(g["precision"]) if g else "",
                         "reported_gpu_head_recall": fmt(g["recall"]) if g else "",
                         "reported_cpu_PA": fmt(c["pa"]) if c else "", "reported_cpu_PA_se": fmt(c["se"]) if c else "",
                         "reported_cpu_head_precision": fmt(c["precision"]) if c else "",
                         "reported_cpu_head_recall": fmt(c["recall"]) if c else "",
                         "paired_against": against, "paired_difference": fmt(p[0]), "paired_se": fmt(p[1]),
                         "better": fmt(p[2]), "worse": fmt(p[3]), "paired_assemblies": fmt(p[4]),
                         "gpu_cpu_scenes_differing": (sum(abs(g["scenes"][k] - c["scenes"][k]) > 1e-9
                                                          for k in set(g["scenes"]) & set(c["scenes"])) if g and c else "")})
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows ->", OUT)

if options["--scenes"]:
    scene_rows = []
    for st in PREPS:
        for lab in ("predicted", "true"):
            mine = N / f"scans/{st}/2-20/{lab}/all_metrics.json"
            theirs = N / f"scans/{st}/2-20/{lab}-augmented/all_metrics.json"
            if not (mine.is_file() and theirs.is_file()):
                continue
            a = {s["_scene"]: s for s in json.load(open(mine))["assembly_scenes"]}
            b = {s["_scene"]: s for s in json.load(open(theirs))["assembly_scenes"]}
            for k in sorted(set(a) & set(b)):
                scene_rows.append({"set": st, "labels": lab, "scene": k, "category": a[k]["_category"],
                                   "fragments": int(a[k]["fragments"]), f"{prefix}_PA": round(a[k]["part_accuracy"], 6),
                                   "reported_PA": round(b[k]["part_accuracy"], 6)})
    with open(options["--scenes"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scene_rows[0]))
        w.writeheader()
        w.writerows(scene_rows)
    print(len(scene_rows), "assemblies ->", options["--scenes"])

if len(args) > 5:
    histories = [{r["epoch"]: r["seconds"] for r in json.load(open(p)) if r.get("seconds")} for p in args[3:5]]
    with open(args[5], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "seconds_reported", f"seconds_{prefix}"])
        for e in sorted(set(histories[0]) | set(histories[1])):
            w.writerow([e, histories[0].get(e, ""), histories[1].get(e, "")])
    med = [sorted(h.values())[len(h) // 2] for h in histories]
    print("median seconds per epoch: reported", med[0], prefix, med[1], "->", args[5])
