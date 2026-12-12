"""Data for the figure on simulated and scanned breaks (fig:scans): the vertices of both sides of one
break seen face-on, a cut across that break, and the mesh resolution of every set before and after
remeshing. Writes scans_data.npz next to this file; make_scans.py draws it.

usage: python3 prepare_scans_data.py V8_REPO BREAKING_BAD_ROOT FB_ROOT FRACTURA_ROOT CSV_DIR FB_CSV
  BREAKING_BAD_ROOT  holds volume_constrained-everyday_compressed (stored meshes: shared vertices)
  FB_ROOT            a converted Fantastic Breaks root (scripts.convert_external; remeshed 0.0075)
  FRACTURA_ROOT      a converted Fractura real root (remeshed 0.015)
  CSV_DIR            the conversion summaries fractura_real.csv, bone_real.csv, bone_synthetic.csv
  FB_CSV             Fantastic Breaks' conversion summary
"""
import csv
import sys
from pathlib import Path

import numpy as np

repo, bb_root, fb_root, fr_root, csv_dir, fb_csv = sys.argv[1:7]
sys.path.insert(0, repo + "/src")
from reassembly.data.paths import find_scenes   # noqa: E402
from reassembly.data.scene import SceneReader   # noqa: E402

# Half-widths of the face-on window and of the cut, in units of the object's largest side, per
# case: each window sits inside its break face, so the cut shows the break and not the walls.


def load(root, subset, suffix, mode=None):
    scene = next(s for s in find_scenes(root, [subset]) if str(s.path).endswith(suffix))
    reader = SceneReader(scene.path)
    loaded = reader.load_mode(mode or reader.mode_names()[0])
    meshes = [(np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)) for m in loaded.fragments]
    masks = reader.break_masks(loaded)
    return meshes, masks


def shared_masks(meshes):
    """Break vertices of stored Breaking Bad pieces: those another piece shares."""
    from scipy.spatial import cKDTree
    masks = []
    for i, (v, _) in enumerate(meshes):
        mask = np.zeros(len(v), bool)
        for j, (w, _) in enumerate(meshes):
            if i != j:
                d, _ = cKDTree(w).query(v, distance_upper_bound=1e-9)
                mask |= np.isfinite(d)
        masks.append(mask)
    return masks


def best_pair(meshes, masks):
    """The two pieces whose break vertices lie closest together most often."""
    from scipy.spatial import cKDTree
    best, score = (0, 1), -1
    for i in range(len(meshes)):
        for j in range(i + 1, len(meshes)):
            a, b = meshes[i][0][masks[i]], meshes[j][0][masks[j]]
            if len(a) and len(b):
                near = (cKDTree(b).query(a)[0] < 0.01).sum()
                if near > score:
                    best, score = (i, j), near
    return best


def plane_section(v, f, origin, normal, u_axis, w_axis, half):
    """Segments where a triangle mesh crosses the plane through origin with that normal, in the
    plane's (u, w) coordinates, kept within ``half`` of the origin."""
    d = (v - origin) @ normal
    tri = f[(np.sign(d[f]).min(1) < 0) & (np.sign(d[f]).max(1) > 0)]
    segments = []
    for t in tri:
        points = []
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if (d[a] < 0) != (d[b] < 0):
                s = d[a] / (d[a] - d[b])
                points.append(v[a] + s * (v[b] - v[a]))
        if len(points) == 2:
            seg = np.array([[(p - origin) @ u_axis, (p - origin) @ w_axis] for p in points])
            if np.abs(seg).max() < half:
                segments.append(seg)
    return np.array(segments).reshape(-1, 2, 2)


def break_views(meshes, masks, window_share, cut_share):
    i, j = best_pair(meshes, masks)
    va, vb = meshes[i][0], meshes[j][0]
    extent = float(np.ptp(np.concatenate([m[0] for m in meshes]), axis=0).max())
    a, b = va[masks[i]], vb[masks[j]]
    from scipy.spatial import cKDTree
    window = window_share * extent
    # the centre: the break vertex with the most break vertices of both sides around it
    tree_a, tree_b = cKDTree(a), cKDTree(b)
    crowd = np.array([len(tree_a.query_ball_point(p, window)) + len(tree_b.query_ball_point(p, window))
                      for p in a])
    centre = a[int(np.argmax(crowd))]
    near_a = a[np.linalg.norm(a - centre, axis=1) < 2 * window]
    near_b = b[np.linalg.norm(b - centre, axis=1) < 2 * window]
    both = np.concatenate([near_a, near_b])
    _, _, axes = np.linalg.svd(both - both.mean(0), full_matrices=False)
    t1, t2, normal = axes
    face = lambda p: np.stack([(p - centre) @ t1, (p - centre) @ t2], 1) / extent
    keep = lambda q: q[(np.abs(q) < window_share).all(1)]
    cut = [plane_section(m[0], m[1], centre, t2, t1, normal, cut_share * extent) / extent
           for m in (meshes[i], meshes[j])]
    return keep(face(near_a)), keep(face(near_b)), cut[0], cut[1]


out = {}
cases = {   # a solid simulated object, so that its break is a broad face (a thin wall's is a strip)
    "bb": (bb_root, "volume_constrained-artifact_compressed", "81369_sf", "mode_7", 0.04, 0.04),
    "fb": (fb_root, "fantastic_breaks", "00/00002", None, 0.04, 0.04),
    "fr": (fr_root, "fractura_real", "bones/limb6", None, 0.02, 0.02),
}
out["windows"] = np.array([[c[4], c[5]] for c in cases.values()])
for name, (root, subset, suffix, mode, window, cut) in cases.items():
    meshes, masks = load(root, subset, suffix, mode)
    if masks is None:
        masks = shared_masks(meshes)
    a, b, cut_a, cut_b = break_views(meshes, [np.asarray(m, bool) for m in masks], window, cut)
    out.update({f"{name}_face_a": a, f"{name}_face_b": b, f"{name}_cut_a": cut_a, f"{name}_cut_b": cut_b})
    print(name, len(a), len(b), "face points;", len(cut_a), len(cut_b), "cut segments")


def edges(path, column):
    rows = list(csv.DictReader(open(path)))
    return np.array([float(r[column]) for r in rows if r.get(column) not in (None, "")])


for name, path in (("fractura_real", Path(csv_dir) / "fractura_real.csv"),
                   ("bone_real", Path(csv_dir) / "bone_real.csv"),
                   ("bone_synthetic", Path(csv_dir) / "bone_synthetic.csv"),
                   ("fantastic_breaks", Path(fb_csv))):
    out[f"edge_raw_{name}"] = edges(path, "edge_before")
    out[f"edge_prepared_{name}"] = edges(path, "edge_after")

# Breaking Bad as stored: median edge length over the object's largest side, held-out everyday objects
bb = []
for scene in find_scenes(bb_root, ["volume_constrained-everyday_compressed"])[:60]:
    reader = SceneReader(scene.path)
    pieces = reader.load_mode(reader.mode_names()[0]).fragments
    v = np.concatenate([np.asarray(m.vertices, float) for m in pieces])
    lengths = np.concatenate([np.linalg.norm(np.asarray(m.vertices)[np.asarray(m.faces)[:, [0, 1, 2]]]
                                             - np.asarray(m.vertices)[np.asarray(m.faces)[:, [1, 2, 0]]], axis=2).ravel()
                              for m in pieces])
    bb.append(np.median(lengths) / np.ptp(v, axis=0).max())
out["edge_raw_breaking_bad"] = np.array(bb)
for k, v in out.items():
    if k.startswith("edge_"):
        print(k, len(v), "median %.4f" % np.median(v) if len(v) else "")
np.savez_compressed(Path(__file__).with_name("scans_data.npz"), **out)
