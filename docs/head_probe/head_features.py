"""Diagnostic (no V8 code changed): the fracture head's input features and logits, with the true break and each
vertex's roughness (1 - mean cosine between its normal and its neighbours'), for a probe.
usage: head_features.py REPO CHECKPOINT ROOT SUBSET OUT.npz [VERTICES_PER_SCENE] [SPLIT] [REMESH_EDGE] [SCENES]"""
import sys
import tempfile

import numpy as np

repo, checkpoint, root, subset, out = sys.argv[1:6]
per_scene = int(sys.argv[6]) if len(sys.argv) > 6 else 2000
split = sys.argv[7] if len(sys.argv) > 7 else "all"
remesh_edge = float(sys.argv[8]) if len(sys.argv) > 8 and float(sys.argv[8]) > 0 else None
limit = int(sys.argv[9]) if len(sys.argv) > 9 else 0
sys.path[:0] = [repo, repo + "/src"]

import torch  # noqa: E402

from scripts.config_flags import config_from_args  # noqa: E402
from scripts.train import build_parser  # noqa: E402
from reassembly.data.features import complete_batch  # noqa: E402
from reassembly.training import (BreakingBadScenes, Skipped, _collate_samples, _forward,  # noqa: E402
                                 build_criterion, load_checkpoint)

torch.set_num_threads(2)
args = build_parser().parse_args(["--evaluate", "--checkpoint", checkpoint, "--root_dir", root,
                                  "--data_subsets", subset, "--split", split, "--modes_per_scene", "0",
                                  "--max_fragments", "20", "--num_gpus", "0",
                                  "--checkpoint_dir", tempfile.mkdtemp()])
config = config_from_args(args)
model, config, state, _path = load_checkpoint(checkpoint, config, "cpu", data_from_checkpoint=True,
                                              override=("max_fragments", "subsets"))
from reassembly.data.remesh import Remesh  # noqa: E402

spec = Remesh(1.0, 1.0, 0.0, 0.0, edge=(remesh_edge, remesh_edge)) if remesh_edge else None
dataset = BreakingBadScenes(config, split, epoch_seed=0, remesh=spec)
dataset.remesh = spec
order = range(len(dataset)) if not limit else np.unique(np.linspace(0, len(dataset) - 1, limit).round().astype(int))
criterion = build_criterion(config)
store = {}
model.fracture_head.register_forward_hook(lambda m, inp, out_: store.update(x=inp[0].detach(), logit=out_.detach()))
rng = np.random.default_rng(0)
xs, logits, truths, scenes, categories, shares, roughs = [], [], [], [], [], [], []
for i in order:
    sample = dataset[i]
    if isinstance(sample, Skipped):
        print("skipped", i, sample)
        continue
    batch, _dropped = _collate_samples([sample])
    batch = complete_batch(batch)
    if batch.breaks is None:
        print("no truth for", i)
        continue
    with torch.no_grad():
        _forward(model, batch, criterion, config, score=False)
    x, logit = store["x"].numpy(), store["logit"].numpy()
    truth = batch.breaks.numpy().astype(bool)
    known = np.ones(len(truth), bool) if batch.breaks_known is None else \
        batch.breaks_known[batch.fragment_scene[batch.vertex_fragment]].numpy().astype(bool)
    normals = batch.node_features[:, 1, :].numpy()
    src, dst = batch.edge_index.numpy()
    cosine = (normals[src] * normals[dst]).sum(-1)
    rough = 1.0 - np.bincount(src, cosine, len(normals)) / np.maximum(np.bincount(src, minlength=len(normals)), 1)
    index = np.flatnonzero(known)
    pick = np.sort(rng.choice(index, min(per_scene, len(index)), replace=False))
    xs.append(x[pick].astype(np.float16))
    logits.append(logit[pick])
    truths.append(truth[pick])
    roughs.append(rough[pick])
    key = batch.scene_keys[0]
    scenes += [key] * len(pick)
    categories += [batch.categories[0]] * len(pick)
    shares.append(truth[index].mean())
    print(f"{i + 1}/{len(dataset)} {key}: {len(truth)} vertices, break share {truth[index].mean():.3f}, "
          f"head marks {(logit[index] > 0).mean():.3f}", flush=True)
np.savez_compressed(out, x=np.concatenate(xs), logit=np.concatenate(logits), truth=np.concatenate(truths), rough=np.concatenate(roughs),
                    scene=np.array(scenes), category=np.array(categories))
print("saved", out, sum(len(t) for t in truths), "vertices from", len(truths), "scenes; median break share",
      float(np.median(shares)))
