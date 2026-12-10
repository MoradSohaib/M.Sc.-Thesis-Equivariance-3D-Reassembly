"""Fractura (GARF's HDF5 files), per fragment: the wall thickness at the break and how much of the break survives
remeshing at edge 0.015, as the conversion of real data remeshes it (docs/KNOWN_ISSUES.md, item 2).

Every assembly of the file, scaled so the object's largest side is 1. The break is the dataset's marks
(shared_faces) or, where it marks none (the real bones), V8's estimate from the assembled pose (estimated_breaks).
Wall thickness: rays along minus the normal from vertices 0.005-0.03 from the break, to the opposite surface, on a
lighter copy of the mesh. Remeshing: V8's remesh_isotropic; labels carried by the nearest original vertex.

usage: python measure_breaks_fractura.py <file.hdf5> <V8 checkout>/src [extra library folders ...] -- out.json
needs: numpy, scipy, h5py, trimesh (+ rtree), fast_simplification, pymeshlab
"""
import sys, json
args = sys.argv[1:]
sep = args.index("--")
path, v8 = args[0], args[1]
for lib in args[2:sep]:
    sys.path.insert(0, lib)
sys.path.insert(0, v8)
out_path = args[sep + 1]
import numpy as np
from scipy.spatial import cKDTree
import trimesh
import fast_simplification
from reassembly.data.external import garf_entries, read_garf, estimated_breaks
from reassembly.data import remesh as R

EDGE = 0.015


def areas(v, f):
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def thickness_near_break(v, f, mask, rng):
    if not mask.any() or mask.all():
        return np.nan
    if len(f) > 120000:                                   # for the rays only: a lighter copy of the same surface
        vs, fs = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), 1 - 120000 / len(f))
        vs, fs = np.asarray(vs, np.float64), np.asarray(fs, np.int64)
    else:
        vs, fs = v, f
    mesh = trimesh.Trimesh(vs, fs, process=False)
    d = cKDTree(v[mask]).query(vs)[0]
    pick = np.flatnonzero((d > 0.005) & (d < 0.03))
    if len(pick) < 5:
        return np.nan
    if len(pick) > 400:
        pick = rng.choice(pick, 400, replace=False)
    n = mesh.vertex_normals[pick]
    origin = vs[pick] - 1e-4 * n
    loc, idx, _ = mesh.ray.intersects_location(origin, -n, multiple_hits=True)
    if not len(idx):
        return np.nan
    dist = np.full(len(pick), np.inf)
    dd = np.linalg.norm(loc - origin[idx], axis=1)
    ok = dd > 2e-4
    np.minimum.at(dist, idx[ok], dd[ok])
    dist = dist[np.isfinite(dist)] + 1e-4
    return float(np.median(dist)) if len(dist) else np.nan


rng = np.random.default_rng(0)
results = []
for entry, split in garf_entries(path):
    asm = read_garf(path, entry, split)
    allv = np.concatenate([p[0] for p in asm.pieces])
    extent = float((allv.max(0) - allv.min(0)).max())
    frag = []
    pieces = [(v / extent, f) for v, f in asm.pieces]
    marks_all = asm.breaks
    marked = sum(int(m.sum()) for m in marks_all if m is not None)
    total = sum(len(f) for _, f in pieces)
    source = "marked"
    if marked < 0.005 * total:                       # marks nothing, or only debris: estimate, as V8's converter does
        marks_all = estimated_breaks(pieces)
        source = "estimated"
    for (v, f), marks in zip(pieces, marks_all):
        if marks is None:
            continue
        vm = np.zeros(len(v), bool)
        vm[f[marks].ravel()] = True
        a = areas(v, f)
        share_area = float(a[marks].sum() / a.sum())
        th = thickness_near_break(v, f, vm, rng)
        try:
            rv, rf = R.remesh_isotropic(v, f, EDGE)
        except Exception as e:
            print(entry, "remesh failed", e, flush=True)
            continue
        rm = vm[cKDTree(v).query(rv)[1]]
        frag.append(dict(vertices=int(len(v)), break_share_area=share_area, thickness=th,
                         vertices_remeshed=int(len(rv)), break_remeshed=int(rm.sum()),
                         break_faces_remeshed=int(rm[rf].all(1).sum()),
                         kept=float(rm.mean() / share_area) if share_area > 0 else np.nan))
    results.append(dict(entry=entry, split=split, extent=extent, fragments=frag, break_source=source))
    print(f"{entry:28s} {source:9s} pieces {len(frag)} walls {[round(q['thickness'], 4) for q in frag]} kept "
          f"{[round(q['kept'], 2) for q in frag]} break vertices after remeshing {[q['break_remeshed'] for q in frag]}",
          flush=True)
    json.dump(results, open(out_path, "w"))
