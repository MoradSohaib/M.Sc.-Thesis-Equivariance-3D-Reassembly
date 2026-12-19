"""CPU check of the missing/extraneous protocol on a few scenes (the notebook runs it at scale).
usage: run_robust.py V8_REPO BB_ROOT CHECKPOINT OUT.json COUNT SEED DONOR_ROOT DONOR_SUBSET"""
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

repo, root, checkpoint, out, count = sys.argv[1:6]
seed = int(sys.argv[6])
donor_root, donor_subset = sys.argv[7], sys.argv[8]
sys.path[:0] = [repo + "/src", repo, str(Path(__file__).parent)]
import numpy as np                                                       # noqa: E402
from reassembly.data.scene import piece_count                            # noqa: E402
from reassembly.training import BreakingBadScenes, Config, load_checkpoint  # noqa: E402
import robustness as rb                                                  # noqa: E402

DEVICE = os.environ.get("ROBUST_DEVICE", "cpu")      # cuda on a GPU machine (gpu_eval_all.py sets it)

config = dataclasses.replace(Config(), root=root, subsets=["volume_constrained-everyday_compressed"],
                             mode_filter=None, max_fragments=None, official_subset="everyday")
model, config, state, path = load_checkpoint(
    checkpoint, config, DEVICE, override=("subsets", "mode_filter", "max_fragments", "official_subset"))
config = dataclasses.replace(config, modes_per_scene=None)
Scenes = rb.modified_dataset_class(BreakingBadScenes)
dataset = Scenes(config, "val", epoch_seed=0)
dataset.plan = {}

counts = []
for i, (obj, mode) in enumerate(dataset.items):
    counts.append(piece_count(dataset._directories[(obj, mode)], mode))
eligible = [i for i, c in enumerate(counts) if rb.MIN_PIECES <= c <= rb.MAX_PIECES]
print(f"{len(dataset)} scenes, {len(eligible)} with {rb.MIN_PIECES}-{rb.MAX_PIECES} pieces")
chosen = [eligible[k] for k in np.linspace(0, len(eligible) - 1, int(count)).round().astype(int)]


def category(i):
    """The category's own name: a volume-constrained copy nests its base subset in it."""
    return (dataset.catalog.objects[dataset.items[i][0]].category or "").split("/")[-1]


donors = BreakingBadScenes(dataclasses.replace(config, root=donor_root, subsets=[donor_subset]),
                           "all", epoch_seed=0)
by_category = {}
for j, (obj, _mode) in enumerate(donors.items):
    entry = donors.catalog.objects[obj]
    by_category.setdefault((entry.category or "").split("/")[-1], {}).setdefault(entry.name, []).append(j)


def donor_pool(i, rng, objects=4, patterns=1):
    """Fragments of ``patterns`` break pattern(s) of up to ``objects`` other objects of i's
    category, drawn from the donor dataset (every object of the subset, any split)."""
    name = dataset.catalog.objects[dataset.items[i][0]].name
    others = {k: v for k, v in by_category.get(category(i), {}).items() if k != name}
    pool = []
    for k in rng.permutation(sorted(others))[:objects]:
        for j in rng.choice(others[k], size=min(patterns, len(others[k])), replace=False):
            pool += list(BreakingBadScenes.meshes(donors, int(j)))
    return pool


rows = []
if Path(out).is_file():         # resume after a restart: every row depends only on its scene and the seed
    rows = json.load(open(out)).get("rows", [])
done = {r["scene"] for r in rows}
for i in chosen:
    if dataset.key(i) in done:
        continue
    rng = np.random.default_rng([seed, i])
    base = BreakingBadScenes.meshes(dataset, i)
    n = len(base)
    row = {"scene": dataset.key(i), "category": category(i), "pieces": n}
    t0 = time.time()
    dataset.plan = {}
    row["complete"] = rb.run_scene(dataset, i, model, config, DEVICE, own=n)
    drop = rb.plan_missing(base)
    dataset.plan = {i: ("missing", drop)}
    row["missing"] = rb.run_scene(dataset, i, model, config, DEVICE, own=n - len(drop))
    row["missing_removed"] = len(drop)
    extra = rb.plan_extra(base, donor_pool(i, rng), rng)
    if extra:
        dataset.plan = {i: ("extra", extra)}
        row["extra"] = rb.run_scene(dataset, i, model, config, DEVICE, own=n)
    row["extra_added"] = len(extra)
    dataset.plan = {}
    row["seconds"] = round(time.time() - t0, 1)
    rows.append(row)
    print(json.dumps({k: (v if not isinstance(v, dict) else {a: round(b, 3) if isinstance(b, float) else b
                                                             for a, b in v.items()}) for k, v in row.items()}),
          flush=True)
    json.dump({"checkpoint_epoch": state.get("epoch"), "rows": rows}, open(out, "w"), indent=1)
