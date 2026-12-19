"""The 400-epoch checkpoint on chosen scenes, exactly as --evaluate runs them (the scene's own validation scatter,
rotations fitted from the matches, checked placement), saving what the figures need: the dump of
src/reassembly/assembly/dump.py plus, per vertex, the head's probability, the true break, the tokens and the
32-d descriptor (the dossier's scripts/predict_scenes.py, with this checkpoint and these preparations).

usage: python3 predict400.py V8 CKPT OUTDIR NAME ROOT SUBSET KEY [NAME ROOT SUBSET KEY ...]
       python3 predict400.py V8 CKPT --list ROOT SUBSET SPLIT [PATTERN]"""
import dataclasses
import os
import sys

import numpy as np

v8, ckpt = sys.argv[1:3]
sys.path[:0] = [os.path.join(v8, "src"), v8]
import torch                                                     # noqa: E402
from reassembly import training                                   # noqa: E402
from reassembly.assembly import score_batch                       # noqa: E402
from reassembly.assembly.dump import dump_arrays                  # noqa: E402
from reassembly.data.features import collate, complete_batch      # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))


def load(root, subset, split="all"):
    config = dataclasses.replace(training.Config(), root=root, subsets=[subset], max_fragments=20,
                                 official_subset="everyday")
    model, config, state, _ = training.load_checkpoint(ckpt, config, "cpu",
                                                       override=("subsets", "max_fragments", "official_subset"))
    model.eval()
    config = dataclasses.replace(config, modes_per_scene=None)
    return model, config, state, training.BreakingBadScenes(config, split, epoch_seed=0)


if sys.argv[3] == "--list":
    root, subset, split = sys.argv[4:7]
    pattern = sys.argv[7] if len(sys.argv) > 7 else ""
    _, _, _, ds = load(root, subset, split)
    from reassembly.data.scene import piece_count
    for i in range(len(ds)):
        k = ds.key(i)
        if pattern in k:
            o, m = ds.items[i]
            print(k, piece_count(ds._directories[(o, m)], m))
    sys.exit(0)

out = sys.argv[3]
os.makedirs(out, exist_ok=True)
rest = sys.argv[4:]
for name, root, subset, key in zip(rest[0::4], rest[1::4], rest[2::4], rest[3::4]):
    split = "val" if subset == "everyday_compressed" else "all"
    model, config, state, dataset = load(root, subset, split)
    index = next(i for i in range(len(dataset)) if dataset.key(i) == key)
    meshes = dataset.pieces(index)
    sample = dataset.build(index)
    batch = complete_batch(training._to_device(collate([sample]), "cpu"))
    keep = {}
    with torch.no_grad():
        training._forward(model, batch, training.build_criterion(config), config, keep=keep, score=True)
    scene = score_batch(keep["batch"], keep["prediction"], seed=config.seed, placement="checked",
                        matched=keep["matched"], cosine=config.match_metric == "cosine")[0]
    arrays = dump_arrays(meshes, scene, batch.target_rotation, axis=config.symmetry_axis, key=key,
                         checkpoint=ckpt, epoch=int(state.get("epoch", -1)), seed=-1, placement="checked")
    prediction = keep["prediction"]
    n = sum(len(m.vertices) for m in meshes)
    assert prediction.fracture_logit.shape[0] == n, (prediction.fracture_logit.shape, n)
    token = np.zeros(n, bool)
    if prediction.token_index is not None:
        token[prediction.token_index.numpy()] = True
    arrays.update(prob=torch.sigmoid(prediction.fracture_logit).numpy().astype(np.float32),
                  truth=keep["batch"].breaks.bool().numpy(), token=token,
                  z=prediction.vertex_embedding.numpy().astype(np.float32))
    np.savez_compressed(os.path.join(out, f"{name}.npz"), **arrays)
    p, t = arrays["prob"] > 0.5, arrays["truth"]
    print(f"{name}: {key}: {len(meshes)} pieces, {n:,} vertices, part accuracy {scene['part_accuracy']:.3f}, "
          f"head P {(p & t).sum() / max(p.sum(), 1):.2f} R {(p & t).sum() / max(t.sum(), 1):.2f}", flush=True)
