"""Writes Pic/Results/data/training.csv from the training history (history.json of the reported run).
usage: python3 Pic/Results/gen/training_data.py PATH/TO/history.json   (from the thesis folder)
"""
import json, sys, math
rows = json.load(open(sys.argv[1]))
keys = [("epoch", "epoch"), ("train_match", "train_match@1"), ("val_match", "val_match@1"), ("acc5", "val_acc@5deg"),
        ("acc10", "val_acc@10deg"), ("acc30", "val_acc@30deg"), ("reached", "val_reached"), ("geo_mean", "val_geodesic_deg"),
        ("geo_median", "val_geodesic_median_deg"), ("euler", "val_euler_rmse_deg")]
n = 0
with open("Pic/Results/data/training.csv", "w") as f:
    f.write(",".join(k for k, _ in keys) + "\n")
    for r in rows:
        if r.get("partial"):
            continue
        vals = [r.get(c) for _, c in keys]
        if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
            continue
        f.write(",".join(f"{float(v):.5g}" for v in vals) + "\n"); n += 1
print(n, "epochs written; last:", rows[-1]["epoch"], {k: rows[-1][c] for k, c in keys[3:7]})
