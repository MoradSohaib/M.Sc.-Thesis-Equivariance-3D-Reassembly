"""Prepare the data of the augmentation figure (Fig. 3).

Inputs: the showcase meshes of the project website (data/<object>/*.js of the augmentation explorer, written by
its build from the training remesher), here the Breaking Bad figurine (two pieces, one break) as stored and
remeshed at edge 0.015, and the Fantastic Breaks block (a scanned break) remeshed at edge 0.015; and the
training code of branch V8 (src/reassembly/data/remesh.py), whose augmentation functions are called as they are.

Every augmentation is applied to the remeshed figurine at the released run's settings (config_model_v4: gap 0.003,
smooth 1, deform 0.0004, noise 0.0003, jitter 0.0005), with the per-scene amount set to the largest value training
draws (the random fields and the jitter are drawn as in training). Each is applied alone, and all in training's
order with the same fields. Output: augment_data.npz with the meshes, the moved vertices, the cross-sections through
the break, and a few measured numbers.

usage: python prepare_augment_data.py <site>/data <V8 checkout>/src augment_data.npz
needs: numpy, scipy
"""
import json
import re
import sys
import base64

import numpy as np

GAP, SMOOTH, DEFORM, NOISE, JITTER = 0.003, 1, 0.0004, 0.0003, 0.0005      # the released run (config_model_v4)
SEEDS = {"open": 11, "wear": 12, "bend": 13, "ripple": 14, "jitter": 15}


def payload(path):
    text = open(path, encoding="utf-8").read()
    return json.loads(re.search(r"register\(\s*\"[^\"]+\"\s*,\s*(.*)\)\s*;?\s*$", text, re.S).group(1))


def variant(folder, name):
    """The pieces of one variant of a showcase object: [(V, F, break mask)]."""
    meta = payload(f"{folder}/meta.js")
    var = meta["variants"][name]
    raw = base64.b64decode(payload(f"{folder}/{var['file']}"))
    out = []
    for p in var["pieces"]:
        v = np.frombuffer(raw, np.float32, 3 * p["vertices"], p["positions"]).reshape(-1, 3).astype(np.float64)
        dtype = np.uint16 if p["index"] == "u16" else np.uint32
        f = np.frombuffer(raw, dtype, 3 * p["triangles"], p["indices"]).reshape(-1, 3).astype(np.int64)
        m = np.frombuffer(raw, np.uint8, p["vertices"], p["mask"]).astype(bool)
        out.append((v, f, m))
    return out


class MaxDraws:
    """A random generator for the training functions whose per-scene amounts come out at their largest -- a bare
    uniform() returns 1 and integers(0, n) returns n - 1 -- while the random fields and the jitter are drawn as in
    training, from a seeded generator."""

    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def uniform(self, *args, **kwargs):
        return 1.0 if not args and not kwargs else self.g.uniform(*args, **kwargs)

    def integers(self, low, high=None, size=None, **kwargs):
        return np.full(size, high - 1, dtype=np.int64) if size is not None else high - 1

    def normal(self, *args, **kwargs):
        return self.g.normal(*args, **kwargs)


def rigid_residual(before, after):
    """`after` minus the best rigid motion of `before` onto it (Kabsch): the change of shape alone."""
    ca, cb = before.mean(0), after.mean(0)
    u, _, vt = np.linalg.svd((before - ca).T @ (after - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return after - ((before - ca) @ r.T + cb)


def section(v, f, origin, normal):
    """The closed polygons where the plane through `origin` with `normal` cuts a closed mesh: a list of (k, 3)
    arrays. Each crossing is computed once per edge (from its lower to its higher vertex index), so the two
    triangles of an edge give the same point and the segments chain exactly."""
    side = (v - origin) @ normal
    below = side < 0
    nxt = {}
    for tri in f:
        cut = [tuple(sorted((tri[a], tri[b]))) for a, b in ((0, 1), (1, 2), (2, 0)) if below[tri[a]] != below[tri[b]]]
        if len(cut) == 2:
            a, b = cut
            nxt.setdefault(a, []).append(b)
            nxt.setdefault(b, []).append(a)
    point = {}
    for e in nxt:
        i, j = e
        t = side[i] / (side[i] - side[j])
        point[e] = v[i] + t * (v[j] - v[i])
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            options = [e for e in nxt[cur] if e != prev]
            if not options:
                break
            prev, cur = cur, options[0]
            if cur == start:
                break
            if cur in seen:
                break
            seen.add(cur)
            loop.append(cur)
        loops.append(np.array([point[e] for e in loop]))
    return loops


def break_rim(f, m):
    """The break vertices that have a neighbour off the break."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    rim = np.zeros(len(m), bool)
    rim[e[m[e[:, 0]] & ~m[e[:, 1]], 0]] = True
    return rim


def break_frame(pieces, radius=0.08):
    """Where and how to cut across the break of a two-piece scene: p, the break vertex of piece 1 farthest from the
    rim of either break (the middle of the break); t, along the break, its longest direction near p; n, across it,
    out of piece 1 (towards piece 0); and b = n x t, the normal of the cutting plane, which contains t and n."""
    from scipy.spatial import cKDTree
    (v0, f0, m0), (v1, f1, m1) = pieces
    rim = np.concatenate([v0[break_rim(f0, m0)], v1[break_rim(f1, m1)]])
    pts = v1[m1]
    p = pts[np.argmax(cKDTree(rim).query(pts)[0])]
    near = pts[np.linalg.norm(pts - p, axis=1) < radius]
    _, _, vt = np.linalg.svd(near - near.mean(0), full_matrices=False)
    t, n = vt[0], vt[2]
    tri = v1[f1]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    close = m1[f1].all(1) & (np.linalg.norm(tri.mean(1) - p, axis=1) < radius)
    if normals[close].sum(0) @ n < 0:
        n = -n
    return p, t, n, np.cross(n, t)


def point_triangle(p, a, b, c):
    """Distances from points p to triangles (a, b, c), row by row (the closest-point regions of Ericson, 2004)."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    safe = lambda x: np.where(x == 0, 1.0, x)
    den = safe(va + vb + vc)
    q = a + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]
    for region, point in (
            ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + (c - b) * ((d4 - d3) / safe(d4 - d3 + d5 - d6))[:, None]),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / safe(d2 - d6))[:, None]),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / safe(d1 - d3))[:, None]),
            ((d6 >= 0) & (d5 <= d6), c), ((d3 >= 0) & (d4 <= d3), b), ((d1 <= 0) & (d2 <= 0), a)):
        q = np.where(region[:, None], point, q)
    return np.linalg.norm(p - q, axis=1)


def surface_distance(points, v, f, k=24):
    """Distance from each point to the surface (v, f), over the k triangles with the nearest centroids."""
    from scipy.spatial import cKDTree
    _, idx = cKDTree(v[f].mean(1)).query(points, k=k)
    best = np.full(len(points), np.inf)
    for j in range(k):
        tri = v[f[idx[:, j]]]
        best = np.minimum(best, point_triangle(points, tri[:, 0], tri[:, 1], tri[:, 2]))
    return best


def nearest_distance(a, b):
    from scipy.spatial import cKDTree
    return cKDTree(b).query(a)[0]


def main(site, v8, target):
    sys.path.insert(0, v8)
    from reassembly.data import remesh as R

    fig = f"{site}/bb-figurine"
    stored, remeshed = variant(fig, "stored"), variant(fig, "e0.015")
    V = [p[0] for p in remeshed]
    F = [p[1] for p in remeshed]
    M = [p[2] for p in remeshed]
    alone = {
        "open": R.open_pieces(V, F, M, MaxDraws(SEEDS["open"]), GAP),
        "wear": R.smooth_pieces(V, F, M, MaxDraws(SEEDS["wear"]), SMOOTH),
        "bend": R.deform_pieces(V, MaxDraws(SEEDS["bend"]), DEFORM),
        "ripple": R.noise_pieces(V, F, MaxDraws(SEEDS["ripple"]), NOISE),
        "jitter": R.jitter_pieces(V, M, MaxDraws(SEEDS["jitter"]), JITTER),
    }
    chain = R.open_pieces(V, F, M, MaxDraws(SEEDS["open"]), GAP)
    chain = R.smooth_pieces(chain, F, M, MaxDraws(SEEDS["wear"]), SMOOTH)
    chain = R.deform_pieces(chain, MaxDraws(SEEDS["bend"]), DEFORM)
    chain = R.noise_pieces(chain, F, MaxDraws(SEEDS["ripple"]), NOISE)
    chain = R.jitter_pieces(chain, M, MaxDraws(SEEDS["jitter"]), JITTER)
    alone["all"] = chain

    out = {}
    for k in range(2):
        out[f"stored_v{k}"], out[f"stored_f{k}"], out[f"stored_m{k}"] = stored[k]
        out[f"remesh_v{k}"], out[f"remesh_f{k}"], out[f"remesh_m{k}"] = remeshed[k]
        for name, pieces in alone.items():
            moved = pieces[k]
            delta = rigid_residual(V[k], moved) if name in ("bend", "all") else moved - V[k]
            out[f"{name}_v{k}"] = moved
            out[f"{name}_d{k}"] = np.linalg.norm(delta, axis=1)
    # measured: how close the other piece's nearest vertex is, from the break vertices of piece 1
    for label, pieces in (("stored", stored), ("remesh", remeshed)):
        d = nearest_distance(pieces[1][0][pieces[1][2]], pieces[0][0])
        out[f"twin_share_{label}"] = np.array((d < 1e-6).mean())
        out[f"twin_median_{label}"] = np.array(np.median(d))
    out["edge"] = np.array(float(np.median(np.linalg.norm(V[1][F[1][:, [1, 2, 0]]] - V[1][F[1]], axis=2))))
    for name in alone:
        out[f"max_{name}"] = np.array(max(float(out[f"{name}_d{k}"].max()) for k in range(2)))
        out[f"rms_{name}"] = np.array(float(np.sqrt(np.mean(np.concatenate(
            [out[f"{name}_d{k}"][M[k]] ** 2 for k in range(2)])))))

    # cross-sections across the figurine's break, through its middle: stored, remeshed, all augmentations, and all
    # augmentations ten times over; u runs along the break, w across it, towards piece 0
    p, t, n, b = break_frame(remeshed)
    out.update(sec_origin=p, sec_t=t, sec_n=n, sec_b=b)
    states = {"stored": [q[0] for q in stored], "remesh": V, "all": chain,
              "all10": [V[k] + 10.0 * (chain[k] - V[k]) for k in range(2)]}
    faces = {"stored": [q[1] for q in stored], "remesh": F, "all": F, "all10": F}

    def keep(name, loops, origin, along, across):
        flat = [np.stack([(q - origin) @ along, (q - origin) @ across], -1) for q in loops]
        out[f"{name}_pts"] = np.concatenate(flat) if flat else np.zeros((0, 2))
        out[f"{name}_len"] = np.array([len(q) for q in flat], dtype=np.int64)

    for name, pieces in states.items():
        for k in range(2):
            keep(f"sec_{name}_{k}", section(pieces[k], faces[name][k], p, b), p, t, n)
    # a scanned break, the Fantastic Breaks block, remeshed the same way (edge 0.015), cut through its middle
    block = variant(f"{site}/fb-block", "e0.015")
    pb, tb, nb, bb = break_frame(block)
    for k in range(2):
        keep(f"sec_scan_{k}", section(block[k][0], block[k][1], pb, bb), pb, tb, nb)
    gap = surface_distance(block[1][0][block[1][2]], block[0][0], block[0][1])
    out["scan_gap_median"] = np.array(np.median(gap))
    out["scan_gap_p10"], out["scan_gap_p90"] = np.array(np.percentile(gap, 10)), np.array(np.percentile(gap, 90))
    out["scan_gap_within_0.005"] = np.array((gap < 0.005).mean())
    gap_fig = surface_distance(V[1][M[1]], V[0], F[0])
    out["remesh_gap_median"] = np.array(np.median(gap_fig))
    np.savez_compressed(target, **out)
    for key in sorted(k for k in out if k.startswith(("twin", "max_", "rms_", "edge", "scan_gap", "remesh_gap"))):
        print(f"{key:22s} {float(out[key]):.5f}")
    print("wrote", target)


if __name__ == "__main__":
    main(*sys.argv[1:4])
