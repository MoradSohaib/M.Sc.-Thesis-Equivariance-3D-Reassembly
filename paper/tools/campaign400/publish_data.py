"""Copy the campaign's results into the thesis data folder: the evaluation summaries and scenes (collect.py), the
analysis groups merged into one file, the robustness and equivariance results.
usage: python3 publish_data.py CAMPAIGN_DIR THESIS_DATA_DIR"""
import glob, json, os, shutil, sys
camp, data = sys.argv[1:3]
os.makedirs(data, exist_ok=True)
for src, dst in (("results/summary.csv", "campaign_summary.csv"), ("results/per_scene.csv", "campaign_scenes.csv"),
                 ("results_sampled/summary.csv", "campaign_summary_sampled.csv"),     # evenly spread samples (eval_sampled)
                 ("results_sampled/per_scene.csv", "campaign_scenes_sampled.csv"),
                 ("results/pieces_everyday_val.csv", "pieces_everyday_val.csv")):      # pieces_full.py
    if os.path.exists(os.path.join(camp, src)):
        shutil.copy(os.path.join(camp, src), os.path.join(data, dst))
merged = {}
for f in sorted(glob.glob(os.path.join(camp, "analysis", "ana_*.json"))):
    d = json.load(open(f))
    key = d["group"] if not f.endswith("ana_fb_head.json") else "Fantastic Breaks (head, all scenes)"
    d.pop("per_scene", None)
    merged[key] = d
if merged:
    json.dump(merged, open(os.path.join(data, "analysis400.json"), "w"), indent=1)
# the missing/extra test on all 1,801 combinations replaces the 200-combination sample once it has finished
robust = "eval/robust_full/robust.json" if os.path.exists(os.path.join(camp, "state", "best_robust_full.done")) else "eval/robust/robust.json"
for src, dst in ((robust, "robust400.json"), ("eval/equivariance/equivariance.json", "equivariance400.json")):
    if os.path.exists(os.path.join(camp, src)):
        shutil.copy(os.path.join(camp, src), os.path.join(data, dst))
print(sorted(os.listdir(data)))
