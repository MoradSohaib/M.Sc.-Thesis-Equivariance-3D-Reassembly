"""Dump our model's reassembly of chosen Breaking Bad scenes (V8's dump format, one .npz each).

V8's scripts.dump_prediction adopts the checkpoint's data settings (subsets, pattern filter,
piece limit), which hold only the everyday 'fractured_*' patterns; GARF's figure shows
volume-constrained 'mode_*' patterns, and artifact objects. This driver overrides those
settings, reads every object of one subset (split "all"), and calls V8's own dump() for each
scene. V8 itself is not changed.

usage: python3 dump_find.py V8_REPO BB_ROOT CHECKPOINT OUTDIR SEED SUBSET OFFICIAL KEY_SUFFIX...
  SEED -1: each scene's own validation scatter (the one --evaluate scores)
  e.g. SUBSET volume_constrained-everyday_compressed, OFFICIAL everyday, KEY Mug/<id>/mode_10
"""
import dataclasses
import sys
from pathlib import Path

repo, root, checkpoint, outdir, seed, subset, official, *wanted = sys.argv[1:]
sys.path[:0] = [repo + "/src", repo]
from scripts.dump_prediction import dump                                           # noqa: E402
from reassembly.training import BreakingBadScenes, Config, load_checkpoint        # noqa: E402

config = dataclasses.replace(Config(), root=root, subsets=[subset], mode_filter=None,
                             max_fragments=None, official_subset=official)
model, config, state, path = load_checkpoint(
    checkpoint, config, "cpu", override=("subsets", "mode_filter", "max_fragments", "official_subset"))
config = dataclasses.replace(config, modes_per_scene=None)
dataset = BreakingBadScenes(config, "all", epoch_seed=0)
keys = [dataset.key(i) for i in range(len(dataset))]
for key in wanted:
    hits = [i for i, k in enumerate(keys) if k.endswith(key)]
    if len(hits) != 1:
        print("not unique:", key, [keys[i] for i in hits][:5])
        continue
    out = Path(outdir) / (key.replace("/", "_") + ".npz")
    result = dump(dataset, hits[0], model, config, "cpu", int(seed), out,
                  checkpoint=str(path), epoch=state.get("epoch", -1))
    print(keys[hits[0]], "PA=%.3f" % result["scene"].get("part_accuracy", float("nan")),
          "geodesic (deg):", [round(float(g), 1) for g in result["geodesic"]])
