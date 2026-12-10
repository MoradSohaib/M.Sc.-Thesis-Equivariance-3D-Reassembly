"""Real Breaking Bad objects (everyday subset), per fragment: the wall thickness at the break, how much of the break the
training remesher keeps (edge 0.015), and whether the augmentation at the released settings leaves the surface valid
(docs/KNOWN_ISSUES.md, items 1 and 2).

For each category, a few objects of the official train and val lists, one fracture pattern of 2-20 pieces each, read
with branch V8's own reader (SceneReader). Per fragment: the wall thickness near the break (rays along minus the normal
from intact vertices 0.005-0.03 from the break, to the opposite surface), the break vertices and faces before and after
remeshing with V8's remesh_isotropic (labels carried as training carries them, break_masks), and, per scene, two draws
of the five perturbations, counting turned faces and new self-crossing pairs (check_augment_validity.py).

usage: python measure_breaks_breaking_bad.py <root>/everyday_compressed/everyday_compressed <root>/data_split/data_split
           <V8 checkout>/src [extra library folders ...] -- out.json [objects per category, default 6]
needs: numpy, scipy, trimesh (+ rtree), libigl, pymeshlab
"""
import sys, json, os
args = sys.argv[1:]
sep = args.index("--")
root, split_dir, v8 = args[0], args[1], args[2]
for lib in args[3:sep]:
    sys.path.insert(0, lib)
sys.path.insert(0, v8)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
out_path = args[sep + 1]
per_cat = int(args[sep + 2]) if len(args) > sep + 2 else 6
import numpy as np
from scipy.spatial import cKDTree
import trimesh
from reassembly.data.scene import SceneReader, piece_count
from reassembly.data import remesh as R
from reassembly.mesh.fracture import fracture_vertex_masks
import check_augment_validity as C

EDGE = 0.015


def thickness_near_break(v, f, mask):
    """Median distance through the wall, by a ray along minus the normal from intact vertices 0.005-0.03 from the break."""
    if not mask.any() or mask.all():
        return np.nan
    mesh = trimesh.Trimesh(v, f, process=False)
    d = cKDTree(v[mask]).query(v)[0]
    pick = np.flatnonzero((~mask) & (d > 0.005) & (d < 0.03))
    if len(pick) < 5:
        pick = np.flatnonzero((~mask) & (d < 0.03))
    if not len(pick):
        return np.nan
    if len(pick) > 400:
        pick = np.random.default_rng(0).choice(pick, 400, replace=False)
    n = mesh.vertex_normals[pick]
    origin = v[pick] - 1e-4 * n
    loc, idx, _ = mesh.ray.intersects_location(origin, -n, multiple_hits=True)
    if not len(idx):
        return np.nan
    dist = np.full(len(pick), np.inf)
    d = np.linalg.norm(loc - origin[idx], axis=1)
    ok = d > 2e-4                                 # not the surface the ray starts on
    np.minimum.at(dist, idx[ok], d[ok])
    dist = dist[np.isfinite(dist)] + 1e-4
    return float(np.median(dist)) if len(dist) else np.nan


def areas(v, f):
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def break_area(v, f, mask):
    return float(areas(v, f)[mask[f].all(1)].sum())


objects = []
for split in ("everyday.train.txt", "everyday.val.txt"):
    for line in open(os.path.join(split_dir, split)):
        parts = line.strip().split("/")
        if len(parts) == 3:
            objects.append((parts[1], parts[2], split.split(".")[1]))
by_cat = {}
for cat, obj, split in objects:
    by_cat.setdefault(cat, []).append((obj, split))
rng = np.random.default_rng(1)
results = []
for cat in sorted(by_cat):
    chosen = by_cat[cat]
    if len(chosen) > per_cat:
        chosen = [chosen[i] for i in rng.choice(len(chosen), per_cat, replace=False)]
    for obj, split in chosen:
        scene = os.path.join(root, cat, obj)
        reader = SceneReader(scene)
        modes = [m for m in reader.mode_names() if 2 <= piece_count(scene, m) <= 20]
        if not modes:
            continue
        mode = modes[int(rng.integers(len(modes)))]
        result = reader.load_mode(mode)
        V = [np.asarray(m.vertices, np.float64) for m in result.fragments]
        F = [np.asarray(m.faces, np.int64) for m in result.fragments]
        extent = float((np.concatenate(V).max(0) - np.concatenate(V).min(0)).max())
        M = fracture_vertex_masks(V)
        try:
            closed, faces = [], []
            for v, f in zip(V, F):
                cv, cf = R.remesh_isotropic(v, f, EDGE)
                closed.append(cv); faces.append(cf)
        except Exception as e:
            print(cat, obj, "remesh failed", e); continue
        Mr = R.break_masks(V, closed)
        frag = []
        for k in range(len(V)):
            a = break_area(V[k], F[k], M[k])
            total = float(areas(V[k], F[k]).sum())
            frag.append(dict(faces=int(len(F[k])), break_stored=int(M[k].sum()), break_area=a, area=total,
                             thickness=thickness_near_break(V[k], F[k], M[k]),
                             vertices_remeshed=int(len(closed[k])), break_remeshed=int(Mr[k].sum()),
                             break_faces_remeshed=int(Mr[k][faces[k]].all(1).sum()),
                             kept=(Mr[k].mean() / (a / total)) if a > 0 else np.nan))
        # the augmentation at the released settings, two draws
        invalid = 0
        draws = []
        remesher_made = sum(C.self_crossings(closed[n], faces[n]) for n in range(len(closed)))
        for d in range(2):
            g = np.random.default_rng(1000 + d)
            x = closed
            for s in C.STEPS:
                x = C.step(R, s, x, faces, Mr, g)
            base = [C.self_crossings(closed[n], faces[n]) for n in range(len(closed))]
            new = sum(max(C.self_crossings(x[n], faces[n]) - base[n], 0) for n in range(len(closed)))
            turned = sum(C.turned(closed[n], x[n], faces[n]) for n in range(len(closed)))
            invalid += bool(new or turned)
            draws.append(dict(new_crossings=int(new), turned=int(turned)))
        results.append(dict(category=cat, object=obj, split=split, mode=mode, extent=extent, fragments=frag,
                            invalid_draws=invalid, draws=draws, remesher_crossings=int(remesher_made),
                            faces_remeshed=int(sum(len(f) for f in faces))))
        th = np.nanmedian([q["thickness"] for q in frag])
        kept = np.nanmedian([q["kept"] for q in frag])
        few = sum(q["break_remeshed"] < 5 for q in frag)
        print(f"{cat:16s} {obj[:8]} {split:5s} {mode:13s} pieces {len(V):2d} wall {th:.4f} kept {kept:.2f} "
              f"frags<5 {few} remesher-crossings {remesher_made} draws {[(q['new_crossings'], q['turned']) for q in draws]}",
              flush=True)
        json.dump(results, open(out_path, "w"))
