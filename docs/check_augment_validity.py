"""Check that the training augmentation leaves every fragment a valid surface: no face turned over and no new
self-intersection (see docs/KNOWN_ISSUES.md, item 1).

The augmentation is that of branch V8 (src/reassembly/data/remesh.py), called as training calls it, step by step
(open, wear, bend, ripple, jitter) at the released run's settings, once with every per-scene amount at its largest
draw and then for a number of random draws. The meshes are the showcase objects of the project website's
augmentation explorer, remeshed at edge 0.015 by the training remesher (data/<object>/e0.015.js).

For every step it reports the worst case over the draws:
  * faces turned in the step: normal more than 90 degrees from where it was at the start of the step;
  * faces turned since remeshing: the same, measured from the remeshed mesh (turns add up over steps);
  * new self-crossing pairs: pairs of triangles of one fragment that cross each other, minus those the remeshed
    fragment already had. Neighbouring triangles are tested through the edge away from the shared vertex; a pair
    that shares an edge cannot cross without turning a face, which the first two counts see.
Exit status 1 if any draw ends with a turned face or a new self-crossing.

usage: python check_augment_validity.py <site>/data <V8 checkout>/src [draws] [--all]
  <site>/data   a copy of the website's data folder (<object>/meta.js and <object>/e0.015.js), e.g. from
                https://sohaib1424.github.io/Equivariance-3D-Fracture-Reassembly/data/
  draws         random draws per object (default 20), besides the largest draw
  --all         also the scanned objects (training only augments Breaking Bad)
needs: numpy, scipy
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "paper", "figures", "src"))
from prepare_augment_data import MaxDraws, variant  # noqa: E402  (the website's mesh format; largest draws)

GAP, SMOOTH, DEFORM, NOISE, JITTER = 0.003, 1, 0.0004, 0.0003, 0.0005      # the released run (config_model_v4)
STEPS = ("open", "wear", "bend", "ripple", "jitter")


def normals(v, f):
    return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])


def turned(before, after, f):
    """Faces whose normal turned by more than 90 degrees (faces of no area left out)."""
    a, b = normals(before, f), normals(after, f)
    return int(((np.einsum("ij,ij->i", a, b) <= 0) & (np.linalg.norm(a, axis=1) > 0)).sum())


def segment_crosses_triangle(p0, p1, a, b, c, eps=1e-12):
    """Row by row: does the segment p0-p1 pass through the inside of the triangle abc (Moeller-Trumbore)?"""
    d, e1, e2 = p1 - p0, b - a, c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p0 - a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    w = inv * np.einsum("ij,ij->i", d, q)
    t = inv * np.einsum("ij,ij->i", e2, q)
    return ok & (u > eps) & (w > eps) & (u + w < 1 - eps) & (t > eps) & (t < 1 - eps)


def self_crossings(v, f):
    """The number of pairs of triangles of one mesh that cross each other."""
    from scipy.spatial import cKDTree
    tri = v[f]
    centre = tri.mean(1)
    radius = np.linalg.norm(tri - centre[:, None], axis=2).max(1)
    pairs = cKDTree(centre).query_pairs(2.0 * radius.max(), output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    close = np.linalg.norm(centre[i] - centre[j], axis=1) <= radius[i] + radius[j]
    i, j = i[close], j[close]
    shared = (f[i][:, :, None] == f[j][:, None, :]).sum((1, 2))
    i, j = i[shared < 2], j[shared < 2]
    hit = np.zeros(len(i), bool)
    for x, y in ((i, j), (j, i)):
        for k in range(3):
            a, b = f[x, k], f[x, (k + 1) % 3]
            free = ~((a[:, None] == f[y]).any(1) | (b[:, None] == f[y]).any(1))   # an edge through a shared vertex only touches
            hit[free] |= segment_crosses_triangle(v[a[free]], v[b[free]], tri[y[free], 0], tri[y[free], 1],
                                                  tri[y[free], 2])
    return int(hit.sum())


def step(R, name, pieces, faces, breaks, rng):
    if name == "open":
        return R.open_pieces(pieces, faces, breaks, rng, GAP)
    if name == "wear":
        return R.smooth_pieces(pieces, faces, breaks, rng, SMOOTH)
    if name == "bend":
        return R.deform_pieces(pieces, rng, DEFORM)
    if name == "ripple":
        return R.noise_pieces(pieces, faces, rng, NOISE)
    return R.jitter_pieces(pieces, breaks, rng, JITTER)


def dataset(folder):
    text = open(os.path.join(folder, "meta.js"), encoding="utf-8").read()
    meta = json.loads(re.search(r"register\(\s*\"[^\"]+\"\s*,\s*(.*)\)\s*;?\s*$", text, re.S).group(1))
    return meta.get("summary", {}).get("dataset", "")


def main(site, v8, draws=20, everything=False):
    sys.path.insert(0, v8)
    from reassembly.data import remesh as R

    invalid = 0
    for obj in sorted(os.listdir(site)):
        folder = os.path.join(site, obj)
        if not os.path.isfile(os.path.join(folder, "e0.015.js")):
            continue
        if not everything and "Breaking Bad" not in dataset(folder):
            continue
        pieces = variant(folder, "e0.015")
        V, F, M = [p[0] for p in pieces], [p[1] for p in pieces], [p[2] for p in pieces]
        base = [self_crossings(V[n], F[n]) for n in range(len(V))]
        print(f"{obj}: {len(V)} fragments, {sum(len(f) for f in F)} faces, self-crossing pairs as remeshed: {sum(base)}")
        worst = {s: [0, 0, 0] for s in STEPS}
        bad = 0
        runs = [MaxDraws(7)] + [np.random.default_rng(100 + k) for k in range(draws)]
        for rng in runs:
            prev = V
            for s in STEPS:
                nxt = step(R, s, prev, F, M, rng)
                counts = (sum(turned(prev[n], nxt[n], F[n]) for n in range(len(V))),
                          sum(turned(V[n], nxt[n], F[n]) for n in range(len(V))),
                          sum(max(self_crossings(nxt[n], F[n]) - base[n], 0) for n in range(len(V))))
                worst[s] = [max(a, b) for a, b in zip(worst[s], counts)]
                prev = nxt
            if counts[1] or counts[2]:
                bad += 1
        for s in STEPS:
            print(f"  after {s:6s}  turned in the step {worst[s][0]:4d}   turned since remeshing {worst[s][1]:4d}   "
                  f"new self-crossing pairs {worst[s][2]:4d}")
        print(f"  draws that end invalid: {bad} of {len(runs)}")
        invalid += bad
    return 1 if invalid else 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--all"]
    sys.exit(main(args[0], args[1], int(args[2]) if len(args) > 2 else 20, "--all" in sys.argv))
