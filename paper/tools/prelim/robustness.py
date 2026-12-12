"""Missing and extraneous fragments, after GARF's Sec. 4.4 (its Table 4 and Fig. 6).

Two variants of every chosen Breaking Bad assembly (5 to 17 pieces), next to the complete one:
  missing  20% of the fragments removed, largest first, never the anchor (the largest by radius)
           and never one whose removal disconnects the remaining fragments' contact graph;
  extra    20% more fragments, taken from other objects of the same category: each smaller
           than the anchor (by volume and by radius, so it can neither become the anchor nor
           change the scene's scale) and larger than 5% of the object's volume.
The model sees every fragment it is given; the score covers the object's own fragments only.

V8 is not changed: ModifiedScenes is V8's own dataset with meshes(i) overridden, so the
perturbation, the true break, the forward pass and the scoring are V8's.
"""
import dataclasses
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

SHARE = 0.2              # GARF: 20% of the fragments
MIN_PIECES, MAX_PIECES = 5, 17
MIN_EXTRA_VOLUME = 0.05  # share of the object's volume an extraneous fragment must exceed
THRESHOLD = 0.01         # V8's part-accuracy threshold (assembly/scoring.py)


def fragment_volume(mesh) -> float:
    """Volume enclosed by a fragment mesh (divergence theorem; Breaking Bad pieces are closed)."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return 0.0
    t = v[f]
    return abs(float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6.0)


def fragment_radius(mesh) -> float:
    """V8's radius (data/transforms.normalize_fragments): farthest vertex from the vertex mean."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    return float(np.linalg.norm(v - v.mean(axis=0), axis=1).max()) if len(v) else 0.0


def contact_graph(meshes, tolerance: float = 1e-6) -> np.ndarray:
    """Which fragments touch in the assembled pose: some vertex of one within ``tolerance`` of the
    other (stored Breaking Bad pieces share their break vertices exactly)."""
    from scipy.spatial import cKDTree

    trees = [cKDTree(np.asarray(m.vertices, dtype=np.float64)) for m in meshes]
    n = len(meshes)
    adjacent = np.zeros((n, n), dtype=bool)
    for a in range(n):
        for b in range(a + 1, n):
            d, _ = trees[b].query(np.asarray(meshes[a].vertices, dtype=np.float64),
                                  distance_upper_bound=tolerance)
            adjacent[a, b] = adjacent[b, a] = bool(np.isfinite(d).any())
    return adjacent


def connected(adjacent: np.ndarray, keep: Sequence[int]) -> bool:
    keep = list(keep)
    if len(keep) <= 1:
        return True
    seen, stack = {keep[0]}, [keep[0]]
    allowed = set(keep)
    while stack:
        a = stack.pop()
        for b in np.nonzero(adjacent[a])[0]:
            b = int(b)
            if b in allowed and b not in seen:
                seen.add(b)
                stack.append(b)
    return len(seen) == len(keep)


def count_to_change(n: int, share: float = SHARE) -> int:
    return max(1, int(round(share * n)))


def plan_missing(meshes, share: float = SHARE) -> List[int]:
    """Fragments to remove: largest volume first, skipping the anchor and any whose removal
    would disconnect the rest. Fewer than asked when no removal keeps the graph connected."""
    n = len(meshes)
    radii = [fragment_radius(m) for m in meshes]
    anchor = int(np.argmax(radii))
    volumes = [fragment_volume(m) for m in meshes]
    adjacent = contact_graph(meshes)
    keep = list(range(n))
    removed: List[int] = []
    for k in sorted(range(n), key=lambda k: -volumes[k]):
        if len(removed) == count_to_change(n, share):
            break
        if k == anchor:
            continue
        trial = [j for j in keep if j != k]
        if connected(adjacent, trial):
            keep, removed = trial, removed + [k]
    return removed


def plan_extra(meshes, donors: Sequence, rng: np.random.Generator, share: float = SHARE) -> List:
    """Fragments to add, from ``donors`` (fragments of other objects of the same category):
    smaller than the anchor by volume and by radius, larger than 5% of the object's volume."""
    radii = [fragment_radius(m) for m in meshes]
    anchor = int(np.argmax(radii))
    volumes = [fragment_volume(m) for m in meshes]
    total = sum(volumes)
    fits = [d for d in donors
            if MIN_EXTRA_VOLUME * total < fragment_volume(d) < volumes[anchor]
            and fragment_radius(d) < radii[anchor]]
    want = count_to_change(len(meshes), share)
    if len(fits) < want:
        return []
    return [fits[k] for k in rng.choice(len(fits), size=want, replace=False)]


def modified_dataset_class(base):
    """V8's dataset class with ``meshes(i)`` read from a plan: ``plan[i] = ("missing", [indices])``
    or ``("extra", [meshes])``. Everything else -- the perturbation, the true break, the model
    input -- is V8's own, computed from the fragments it now returns."""

    class ModifiedScenes(base):
        plan: Dict[int, Tuple[str, list]] = {}

        def meshes(self, i):
            fragments = super().meshes(i)
            action = self.plan.get(i)
            if action is None:
                return fragments
            kind, spec = action
            if kind == "missing":
                drop = set(spec)
                return [m for k, m in enumerate(fragments) if k not in drop]
            return list(fragments) + list(spec)

    return ModifiedScenes


def score_own(scene: dict, batch, own: int) -> dict:
    """V8's per-scene numbers, restricted to the object's own fragments (the first ``own``):
    part accuracy, RMSE(R) (Euler, as V8 and GARF) and RMSE(T), each without the anchor, as
    V8 leaves it out."""
    from reassembly.nn.losses import euler_rmse, geodesic_angle

    anchor = int(scene["_anchor"])
    own = min(own, len(scene["_part_chamfer"]))   # a pattern can load fewer pieces than its labels
    scored = [f for f in range(own) if f != anchor]
    if not scored:
        return {}
    part = np.asarray(scene["_part_chamfer"], dtype=np.float64)[scored]
    predicted = torch.as_tensor(np.asarray(scene["_rotation"]), dtype=torch.float64)[scored]
    target = batch.target_rotation.double().cpu()[scored]
    t_pred = np.asarray(scene["_translation"], dtype=np.float64)
    centroid = batch.centroid.double().cpu().numpy()
    reference = centroid[anchor] if anchor >= 0 else centroid[:own].mean(axis=0)
    t_true = centroid - reference
    error_t = np.sqrt(((t_pred - t_true) ** 2).mean(axis=1))[scored]
    return {"part_accuracy": float((part < THRESHOLD).mean()),
            "euler_rmse_deg": float(euler_rmse(predicted, target)),
            "geodesic_deg": float(torch.rad2deg(geodesic_angle(predicted, target)).mean()),
            "rmse_t": float(error_t.mean()),
            "fragments": len(scored) + 1}


def run_scene(dataset, i, model, config, device, own: int) -> dict:
    """One scene through V8's forward pass and scorer (as scripts.dump_prediction does), scored
    on its own fragments."""
    from reassembly.assembly import check_placement, score_batch
    from reassembly.data.features import collate, complete_batch
    from reassembly.training import Skipped, _forward, _to_device, build_criterion

    sample = dataset.build(i)
    if isinstance(sample, Skipped):
        return {"skipped": sample.reason}
    batch = complete_batch(_to_device(collate([sample]), device))
    keep = {}
    with torch.no_grad():
        _forward(model, batch, build_criterion(config), config, keep=keep, score=True)
    scene = score_batch(keep["batch"], keep["prediction"], seed=config.seed,
                        placement=check_placement(None), matched=keep["matched"],
                        cosine=config.match_metric == "cosine")[0]
    return score_own(scene, keep["batch"], own)
