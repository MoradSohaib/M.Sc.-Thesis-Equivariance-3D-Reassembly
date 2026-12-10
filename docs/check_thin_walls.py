"""Thin walls through the training pipeline: how many break vertices survive remeshing, and whether the augmentation
leaves the surface valid, as the wall gets thinner than the remesh edge (see docs/KNOWN_ISSUES.md, items 1 and 2).

A slab 0.3 long, of wall thickness t, is broken in two across its length along a rough cut (the two halves share the
cut's vertices, as Breaking Bad's fragments do; stored edge 0.004). Each draw runs branch V8's remesh_scene as training
does: isotropic remeshing of each half to an edge drawn from U[0.012, 0.018], the break labels carried from the stored
halves, then open, wear, bend, ripple and jitter at the released settings. Printed per thickness: break vertices and
break faces per fragment after remeshing, the shortest edge of a break face, and, after the augmentation, the draws
that end invalid, the worst number of new self-crossing pairs, the worst number of turned faces, and the share of break
vertices whose normal turns by more than 45 degrees.

usage: python check_thin_walls.py <V8 checkout>/src
needs: numpy, scipy, pymeshlab (its remeshing plugin needs libOpenGL, e.g. apt-get install libopengl0)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import check_augment_validity as C  # noqa: E402
from reassembly.data import remesh as R  # noqa: E402

FINE = 0.004          # the stored (simulated) mesh's edge before remeshing


def vnormals(v, f):
    n = C.normals(v, f)
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


def grid(o, u, v, edge):
    na = max(1, int(round(np.linalg.norm(u) / edge))); nb = max(1, int(round(np.linalg.norm(v) / edge)))
    a, b = np.meshgrid(np.linspace(0, 1, na + 1), np.linspace(0, 1, nb + 1), indexing="ij")
    pts = o + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
    idx = np.arange((na + 1) * (nb + 1)).reshape(na + 1, nb + 1)
    f = []
    for i in range(na):
        for j in range(nb):
            p, q, r, s = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            f += [(p, q, r), (p, r, s)] if (i + j) % 2 == 0 else [(p, q, s), (q, r, s)]
    return pts, np.array(f)


def box(x0, x1, ly, t, edge):
    X, Y, Z = np.eye(3)
    lx = x1 - x0
    faces = [((x0, 0, 0), t * Z, ly * Y), ((x1, 0, 0), ly * Y, t * Z), ((x0, 0, 0), lx * X, t * Z),
             ((x0, ly, 0), t * Z, lx * X), ((x0, 0, 0), ly * Y, lx * X), ((x0, 0, t), lx * X, ly * Y)]
    V, Fs, n = [], [], 0
    for o, u, v in faces:
        p, f = grid(np.array(o, float), u, v, edge)
        Fs.append(f + n); V.append(p); n += len(p)
    V = np.round(np.concatenate(V), 12); F = np.concatenate(Fs)
    _, first, inv = np.unique(np.round(V / 1e-9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    V = V[first]; F = inv.reshape(-1)[F]
    return V, F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]


def rough(V, seed=3):
    """The same smooth roughness on the cut (x = 0) of both halves: x += 0.002 phi(y, z), phi of length 0.02."""
    g = np.random.default_rng(seed)
    om = g.normal(0, 1 / 0.02, (32, 2)); ph = g.uniform(0, 2 * np.pi, 32)
    out = []
    for v in V:
        v = v.copy(); cut = np.abs(v[:, 0]) < 1e-12
        v[cut, 0] += 0.002 * np.sqrt(2 / 32) * np.cos(v[cut][:, 1:] @ om.T + ph).sum(1)
        out.append(v)
    return out


spec = R.Remesh(low=0.0, high=0.0, jitter=0.0005, gap=0.003, edge=(0.012, 0.018), smooth=1, noise=0.0003, deform=0.0004)
print(" wall t  remesh: crossings  shortest break edge (median, min)   after augmentation: draws invalid, worst new crossings, worst turned, break normals > 45 deg (mean)")
for t in (0.004, 0.006, 0.009, 0.012, 0.018, 0.024, 0.036):
    A = box(-0.15, 0.0, 0.3, t, FINE); B = box(0.0, 0.15, 0.3, t, FINE)
    Vs = rough([A[0], B[0]]); Fs = [A[1], B[1]]
    cr0, bad, worst_c, worst_t, flips, se_med, se_min, nbv, nbf = [], 0, 0, 0, [], [], [], [], []
    for k in range(12):
        rng = np.random.default_rng(500 + k)
        closed, surface, moved, faces = R.remesh_scene(Vs, Fs, rng, spec)
        M = R.break_masks(Vs, closed)
        base = [C.self_crossings(closed[n], faces[n]) for n in range(2)]
        cr0.append(sum(base))
        for n in range(2):
            e = np.linalg.norm(closed[n][faces[n][:, [1, 2, 0]]] - closed[n][faces[n]], axis=2)
            onb = M[n][faces[n]].all(1)
            nbv.append(int(M[n].sum())); nbf.append(int(onb.sum()))
            if onb.any():
                se_med.append(np.median(e[onb].min(1))); se_min.append(e[onb].min())
        c = sum(max(C.self_crossings(moved[n], faces[n]) - base[n], 0) for n in range(2))
        tt = sum(C.turned(closed[n], moved[n], faces[n]) for n in range(2))
        nb = sum(int(m.sum()) for m in M)
        fl = sum(int((np.einsum("ij,ij->i", vnormals(closed[n], faces[n]), vnormals(moved[n], faces[n]))[M[n]]
                      < np.cos(np.radians(45))).sum()) for n in range(2)) / max(nb, 1)
        flips.append(fl); worst_c = max(worst_c, c); worst_t = max(worst_t, tt); bad += bool(c or tt)
    sm = f"{np.median(se_med):.4f}, {np.min(se_min):.5f}" if se_med else "  (no break face)  "
    print(f" {t:.3f}   {np.mean(cr0):6.1f} (max {max(cr0)})   break vertices/fragment {np.mean(nbv):5.1f}, break faces {np.mean(nbf):5.1f}, "
          f"shortest break edge {sm}   |  {bad:2d}/12, {worst_c:4d}, {worst_t:4d}, {100 * np.mean(flips):5.2f}%")
