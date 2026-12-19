"""Mesh renders for the thesis's fracture-head figure (render_head) and descriptor figure (render_embedding), from the
prediction dumps of predict400.py, drawn by three.js in headless Chromium (render_vc.mjs).

usage: python3 figs400.py DUMPDIR OUTDIR head|embedding [NAME ...]
  head:      per object two images from one camera: the head against the true break, and its probability
  embedding: per two-piece scene, each piece seen from outside its own break (an open book), the true break
             coloured by the first three principal components of the 32-d descriptors of both pieces, and a third
             image: piece A's break vertices whose nearest descriptor on piece B is its partner (green) or not (red)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib import colormaps

HERE = Path(__file__).resolve().parent
RHO = 0.015
TP, FP, FN, TN = (np.array(c) / 255.0 for c in ((185, 28, 28), (249, 115, 22), (250, 204, 21), (209, 213, 219)))
GREY = np.array([0.80, 0.80, 0.82])
GOOD, BAD = np.array([22, 163, 74]) / 255.0, np.array([220, 38, 38]) / 255.0
LIDS = {("fb_18004", 1)}   # (dump, piece) whose long thin triangles form a lid that is not part of the object
MAGMA = colormaps["magma"]


def prob_colour(p):
    return MAGMA(0.12 + 0.86 * np.clip(p, 0, 1))[:, :3]


def linear(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def load(path):
    d = np.load(path)
    vo, fo = d["vertex_offsets"], d["face_offsets"]
    V, F = d["vertices"].astype(np.float64), d["faces"].astype(np.int64)
    pieces = [(V[vo[k]:vo[k + 1]], F[fo[k]:fo[k + 1]]) for k in range(len(vo) - 1)]
    return d, pieces, vo


def basis(dvec):
    up = np.array([0.0, 0.0, 1.0]) if abs(dvec[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    right = np.cross(up, dvec)
    right /= np.linalg.norm(right)
    return right, np.cross(dvec, right), up


def visible(pieces, masks, dvec, res=200):
    """Per piece, how many cells of a coarse depth buffer (face centroids, seen from dvec) show a masked face."""
    right, up, _ = basis(dvec)
    cents, depth, owner, flag = [], [], [], []
    for k, ((v, f), m) in enumerate(zip(pieces, masks)):
        c = v[f].mean(1)
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        front = (n @ dvec) > 0
        cents.append(c[front]); depth.append(c[front] @ dvec)
        owner.append(np.full(front.sum(), k)); flag.append(m[f[front]].mean(1) > 0.5)
    c, z, o, fl = (np.concatenate(a) for a in (cents, depth, owner, flag))
    allv = np.concatenate([p[0] for p in pieces])
    u, w = allv @ right, allv @ up
    lo, span = np.array([u.min(), w.min()]), max(np.ptp(u), np.ptp(w)) + 1e-9
    iu = np.clip(((c @ right - lo[0]) / span * (res - 1)).astype(int), 0, res - 1)
    iw = np.clip(((c @ up - lo[1]) / span * (res - 1)).astype(int), 0, res - 1)
    cell = iu * res + iw
    order = np.lexsort((-z, cell))
    first = np.ones(len(order), bool)
    first[1:] = cell[order][1:] != cell[order][:-1]
    top = order[first]
    return [int((fl[top] & (o[top] == k)).sum()) for k in range(len(pieces))], int(len(top))


def directions(n=600, el_lo=-10, el_hi=40):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    d = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    el = np.degrees(np.arcsin(d[:, 2]))
    return d[(el >= el_lo) & (el <= el_hi)]


def best_view(pieces, masks, need_all=False):
    best, arg = -1, None
    for dvec in directions():
        per, total = visible(pieces, masks, dvec)
        score = (min(per) if need_all else sum(per)) + 0.02 * total
        if score > best:
            best, arg = score, dvec
    return arg


def write_job(jobdir, name, meshes, dvec, size=(600, 420), fov=14.0, pad=1.04, per_face=False):
    allv = np.concatenate([m[0] for m in meshes])
    center = (allv.max(0) + allv.min(0)) / 2
    right, up, upw = basis(dvec)
    W, H = size
    half_v = np.abs((allv - center) @ up).max() * pad
    half_u = np.abs((allv - center) @ right).max() * pad
    t = np.tan(np.radians(fov / 2))
    depth = np.abs((allv - center) @ dvec).max()
    dist = max(half_v / t, half_u / (t * W / H)) + depth
    blob, ms = bytearray(), []
    if per_face:   # every triangle its own vertices and one colour, the mean of its corners' (no smearing)
        expanded = []
        for v, f, col in meshes:
            fc = col[f].mean(1)
            expanded.append((v[f].reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3), np.repeat(fc, 3, axis=0)))
        meshes = expanded
    for v, f, col in meshes:
        pos = v.astype(np.float32).tobytes()
        idx = f.astype(np.uint32).tobytes()
        cl = linear(col).astype(np.float32).tobytes()
        ms.append({"pos": [len(blob), len(v)], "idx": [len(blob) + len(pos), len(f) * 3],
                   "col": [len(blob) + len(pos) + len(idx), len(v)]})
        blob += pos + idx + cl
    Path(jobdir, name + ".bin").write_bytes(bytes(blob))
    job = {"name": name, "bin": name + ".bin", "meshes": ms, "size": [W, H],
           "camera": {"position": (center + dist * dvec).tolist(), "target": center.tolist(), "up": upw.tolist(),
                      "fov": fov, "near": dist * 0.05, "far": dist * 4}}
    Path(jobdir, name + ".json").write_text(json.dumps(job))


def render(jobdir, outdir, names, scale=2):
    subprocess.run(["node", str(HERE / "render_vc.mjs"), str(jobdir), str(outdir), str(scale), *names], check=True,
                   stdout=subprocess.DEVNULL)


def crop_together(paths, margin=8):
    """Crop images of one camera to their joint content box (alpha), on white."""
    ims = [Image.open(p).convert("RGBA") for p in paths]
    boxes = [im.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox() for im in ims]
    boxes = [b for b in boxes if b]
    x0, y0 = min(b[0] for b in boxes) - margin, min(b[1] for b in boxes) - margin
    x1, y1 = max(b[2] for b in boxes) + margin, max(b[3] for b in boxes) + margin
    for p, im in zip(paths, ims):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        bg.crop((max(x0, 0), max(y0, 0), min(x1, im.width), min(y1, im.height))).convert("RGB").save(p)


def head(dumpdir, outdir, names, explode):
    jobdir = Path(outdir) / "jobs"
    jobdir.mkdir(parents=True, exist_ok=True)
    stems = []
    for name in names:
        d, pieces, vo = load(Path(dumpdir) / f"{name}.npz")
        prob, truth = d["prob"], d["truth"].astype(bool)
        if name in explode:   # pull the other pieces away from the largest, so every break shows
            sizes = [len(v) for v, _ in pieces]
            base = int(np.argmax(sizes))
            c0 = pieces[base][0].mean(0)
            extent = np.ptp(np.concatenate([v for v, _ in pieces]), 0).max()
            moved = []
            for k, (v, f) in enumerate(pieces):
                if k != base:
                    step = v.mean(0) - c0
                    step /= np.linalg.norm(step) + 1e-12
                    v = v + explode[name] * extent * step
                moved.append((v, f))
            pieces = moved
        masks = [truth[vo[k]:vo[k + 1]] for k in range(len(pieces))]
        dvec = best_view(pieces, masks, need_all=name in explode)
        pred = prob > 0.5
        cat = np.where((pred & truth)[:, None], TP, np.where((pred & ~truth)[:, None], FP,
                       np.where((~pred & truth)[:, None], FN, TN)))
        for tag, col in (("t", cat), ("p", prob_colour(prob))):
            write_job(jobdir, f"head_{name}_{tag}", [(v, f, col[vo[k]:vo[k + 1]]) for k, (v, f) in enumerate(pieces)],
                      dvec)
            stems.append(f"head_{name}_{tag}")
        tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
        print(f"{name}: P {tp / max(tp + fp, 1):.2f} R {tp / max(tp + fn, 1):.2f} view {np.round(dvec, 2)}")
    render(jobdir, outdir, stems)
    for name in names:
        crop_together([Path(outdir) / f"head_{name}_{t}.png" for t in "tp"])
    bar = (prob_colour(np.linspace(1, 0, 256))[:, None, :] * 255).astype(np.uint8).repeat(24, 1)
    Image.fromarray(bar).save(Path(outdir) / "head_cbar.png")


def embedding(dumpdir, outdir, names):
    jobdir = Path(outdir) / "jobs"
    jobdir.mkdir(parents=True, exist_ok=True)
    stems, stats = [], {}
    for name in names:
        d, pieces, vo = load(Path(dumpdir) / f"{name}.npz")
        truth, z = d["truth"].astype(bool), d["z"].astype(np.float64)
        if len(pieces) > 2:   # the two largest pieces
            keep = sorted(np.argsort([len(v) for v, _ in pieces])[-2:])
        else:
            keep = [0, 1]
        sel = [np.arange(vo[k], vo[k + 1]) for k in keep]
        on = np.concatenate([s[truth[s]] for s in sel])
        zc = z[on] - z[on].mean(0)
        _, _, vt = np.linalg.svd(zc, full_matrices=False)
        pc = zc @ vt[:3].T
        lo, hi = np.percentile(pc, 2, 0), np.percentile(pc, 98, 0)
        rgb_on = np.clip((pc - lo) / (hi - lo + 1e-12), 0, 1)
        colour = np.tile(GREY, (len(z), 1))
        colour[on] = 0.08 + 0.84 * rgb_on
        # correctness: each break vertex of A, its nearest descriptor among B's break vertices
        a_on, b_on = sel[0][truth[sel[0]]], sel[1][truth[sel[1]]]
        V = d["vertices"].astype(np.float64)
        za, zb = z[a_on].astype(np.float32), z[b_on].astype(np.float32)
        nb = (zb ** 2).sum(1)
        nearest = []
        for start in range(0, len(za), 1024):     # squared distance up to a per-row constant, in small blocks
            dd = nb[None, :] - 2.0 * za[start:start + 1024] @ zb.T
            nearest.append(dd.argmin(1))
        nearest = b_on[np.concatenate(nearest)] if len(za) else np.array([], int)
        ok = np.linalg.norm(V[nearest] - V[a_on], axis=1) < RHO
        from scipy.spatial import cKDTree
        partner = cKDTree(V[b_on]).query(V[a_on])[0] < RHO if len(b_on) else np.zeros(len(a_on), bool)
        check = np.tile(GREY, (len(z), 1))
        check[a_on[partner]] = np.where(ok[partner][:, None], GOOD, BAD)
        stats[name] = {"hit_rate": float(ok[partner].mean()) if partner.any() else float("nan"),
                       "break_vertices_with_partner": int(partner.sum()),
                       "part_accuracy": float(d["part_accuracy"])}
        for tag, k, col in (("a", 0, colour), ("b", 1, colour), ("m", 0, check)):
            v, f = pieces[keep[k]]
            s = sel[k]
            if (name, k) in LIDS:
                # Not part of the object: the dataset's mesh of this piece closes its inner side with a lid of long
                # thin triangles (an edge over 4x the piece's median, a third of its area) that lies over the scanned
                # wall, which is complete beneath it. The lid has no vertex of its own inside, so leaving its
                # triangles out of the drawing hides no descriptor: every vertex is drawn on the real surface.
                e = np.linalg.norm(v[f] - v[np.roll(f, 1, axis=1)], axis=2).max(1)
                f = f[e <= 4.0 * np.median(np.linalg.norm(v[f] - v[np.roll(f, 1, axis=1)], axis=2))]
            normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            onf = truth[s][f].mean(1) > 0.5
            dvec = normals[onf].sum(0)
            dvec = dvec / (np.linalg.norm(dvec) + 1e-12)
            write_job(jobdir, f"emb_{name}_{tag}", [(v, f, col[s])], dvec, size=(600, 520), per_face=True)
            stems.append(f"emb_{name}_{tag}")
        print(name, stats[name])
    render(jobdir, outdir, stems)
    for name in names:
        crop_together([Path(outdir) / f"emb_{name}_{t}.png" for t in ("a", "m")])
        crop_together([Path(outdir) / f"emb_{name}_b.png"])
    Path(outdir, "embedding_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    dumpdir, outdir, which = sys.argv[1:4]
    names = sys.argv[4:]
    Path(outdir).mkdir(parents=True, exist_ok=True)
    if which == "head":
        head(dumpdir, outdir, names, explode={"fb_00003": 0.18})
    else:
        embedding(dumpdir, outdir, names)
