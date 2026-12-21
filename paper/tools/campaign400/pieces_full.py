"""Part accuracy against the number of pieces on EVERY held-out everyday assembly, from the full evaluation's
per-scene results (collect.py's per_scene.csv, groups 2-20 and 21+). Each scene is binned by its break pattern's
piece count as V8 counts it for --min/--max_fragments (reassembly.data.scene.piece_count: the label file's largest
label + 1), so a bin holds the same patterns as an evaluation run with that bin's --min/--max_fragments. A pattern
can load with fewer pieces than its label file says (V8 drops empty labels); it stays in its pattern's bin, as in
V8's own 2-20 / 21+ split.
Writes OUT.csv (scene, pieces, scored, PA) for paper/figures/src/make_pieces.py and prints the bins.
usage: python3 -I pieces_full.py PER_SCENE.csv BB_ROOT OUT.csv [LABELS]"""
import csv
import sys
from pathlib import Path

import numpy as np

per_scene, root, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
labels = sys.argv[4] if len(sys.argv) > 4 else "predicted"
BINS = [(2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 14), (15, 20), (21, 30), (31, 50), (51, 10 ** 6)]


def piece_count(scene):
    """V8's reassembly.data.scene.piece_count for scene 'everyday_compressed/<cat>/<object>/<mode>'."""
    subset = scene.split("/")[0]
    label_file = root / subset / scene / "compressed_fracture.npy"
    values = np.load(label_file, allow_pickle=False)
    return int(values.max()) + 1 if values.size else 0


rows = [r for r in csv.DictReader(open(per_scene))
        if r["dataset"] == "breaking_bad" and r["set"] == "everyday_val" and r["labels"] == labels
        and r["variant"] == "default" and r["group"] in ("2-20", "21+")]
groups = {g: [r for r in rows if r["group"] == g] for g in ("2-20", "21+")}
table = []
for group, members in groups.items():
    for r in members:
        table.append({"scene": r["scene"], "group": group, "pieces": piece_count(r["scene"]),
                      "scored": int(float(r["pieces"])), "PA": float(r["PA"])})
with open(out, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["scene", "group", "pieces", "scored", "PA"])
    writer.writeheader()
    writer.writerows(table)
print(f"{len(table)} scenes ({', '.join(f'{g}: {len(m)}' for g, m in groups.items())}), labels {labels}")
wrong = [t for t in table if (t["group"] == "2-20") != (t["pieces"] <= 20)]
print("scenes whose pattern count disagrees with their group:", len(wrong))
for low, high in BINS:
    inside = [t["PA"] for t in table if low <= t["pieces"] <= high]
    name = f"{low}" if low == high else (f"{low}+" if high > 1000 else f"{low}-{high}")
    print(f"  {name:>6}: n={len(inside):5d}  PA {100 * sum(inside) / len(inside):5.1f}" if inside else f"  {name}: none")
for group, members in groups.items():
    if members:
        print(f"group {group}: n={len(members)} PA {100 * sum(float(r['PA']) for r in members) / len(members):.1f}")
