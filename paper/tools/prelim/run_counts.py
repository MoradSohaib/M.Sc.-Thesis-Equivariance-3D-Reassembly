"""Part accuracy against the number of fragments on a stratified sample of Breaking Bad everyday
(held-out objects, 'fractured_*' patterns as in Table 1), for the fragment-count figure.
usage: run_counts.py V8_REPO BB_ROOT CHECKPOINT OUT.json PER_BIN"""
import dataclasses
import json
import sys
import time
from pathlib import Path

repo, root, checkpoint, out, per_bin = sys.argv[1:6]
sys.path[:0] = [repo + "/src", repo, str(Path(__file__).parent)]
import numpy as np                                                        # noqa: E402
from reassembly.data.scene import piece_count                             # noqa: E402
from reassembly.training import BreakingBadScenes, Config, load_checkpoint  # noqa: E402
import robustness as rb                                                   # noqa: E402

config = dataclasses.replace(Config(), root=root, subsets=["everyday_compressed"],
                             max_fragments=None, official_subset="everyday")
model, config, state, path = load_checkpoint(checkpoint, config, "cpu", override=("subsets", "max_fragments"))
config = dataclasses.replace(config, modes_per_scene=None)
dataset = BreakingBadScenes(config, "val", epoch_seed=0)
counts = [piece_count(dataset._directories[(o, m)], m) for o, m in dataset.items]
BINS = [(2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 14), (15, 20), (21, 30), (31, 50), (51, 10**6)]
rng = np.random.default_rng(0)
chosen = []
for lo, hi in BINS:
    members = [i for i, c in enumerate(counts) if lo <= c <= hi]
    cap = {(21, 30): 8, (31, 50): 6, (51, 10**6): 4}.get((lo, hi), int(per_bin))   # large scenes are slow on CPU
    take = rng.choice(members, size=min(int(per_bin), len(members)), replace=False)[:cap] if members else []
    chosen += [(lo, hi, int(i), len(members)) for i in take]
print(len(dataset), "scenes;", len(chosen), "chosen", flush=True)
import os
rows = json.load(open(out))["rows"] if os.path.exists(out) else []
done = {r["scene"] for r in rows}
for lo, hi, i, population in chosen:
    if dataset.key(i) in done:
        continue
    t0 = time.time()
    n = len(BreakingBadScenes.meshes(dataset, i))     # loaded pieces (labels can count more)
    result = rb.run_scene(dataset, i, model, config, "cpu", own=n)
    rows.append({"scene": dataset.key(i), "pieces": n, "bin": [lo, hi], "bin_population": population,
                 **result, "seconds": round(time.time() - t0, 1)})
    print(rows[-1]["scene"].split("/", 2)[-1], n, result.get("part_accuracy"), rows[-1]["seconds"], flush=True)
    json.dump({"checkpoint_epoch": state.get("epoch"), "bins": BINS, "rows": rows}, open(out, "w"), indent=1)
