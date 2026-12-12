"""Find which fracture pattern one of GARF's Fig. 4 ground-truth panels shows.

GARF colours fragment k of a pattern (file order) with colour k of its palette (garf_palette.py)
and draws Breaking Bad from one fixed camera (z up, azimuth about -90, elevation about 20).
For each object given, the object's surface is sampled once and seen from a small grid of
views around that camera; the view whose silhouette best fits the panel's alpha mask is kept.
Then every pattern of the object is scored by the share of the panel's pixels whose palette
colour equals the colour GARF would give the nearest fragment there. The right pattern
stands out: the bust (artifact 75654_sf, mode_18) scores 0.82, and no other pattern of the four
artifact busts (75496, 75651, 75654, 75663) reaches 0.6.

usage: python3 find_garf_scenes.py V8_REPO PANEL.png SCENE_DIR [SCENE_DIR ...]
  SCENE_DIR: one Breaking Bad object (compressed layout), e.g.
  <root>/volume_constrained-artifact_compressed/artifact_compressed/75654_sf
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing

sys.path.insert(0, str(Path(__file__).parent))
from garf_palette import GARF_IDX                       # noqa: E402

repo, panel, *scenes = sys.argv[1:]
sys.path.insert(0, repo + "/src")
from reassembly.data.scene import SceneReader           # noqa: E402

PAL = GARF_IDX * 255
G = 96                                                   # comparison grid, pixels


def panel_labels(path):
    """Square crop around the object, G x G: mask, nearest palette index (-1: unsure), object box."""
    im = np.asarray(Image.open(path).convert("RGBA")).astype(float)
    ys, xs = np.nonzero(im[..., 3] > 127)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.1
    box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    rgba = np.asarray(Image.fromarray(im.astype(np.uint8)).crop(tuple(int(round(b)) for b in box))
                      .resize((G, G), Image.BOX)).astype(float)
    mask = rgba[..., 3] > 200

    def chroma(rgb):                                    # colour without the shading
        s = rgb.sum(-1, keepdims=True)
        return np.concatenate([rgb / np.maximum(s, 1), s / 765], -1)
    c, pc = chroma(rgba[..., :3]), chroma(PAL)
    d = 10 * np.linalg.norm(c[..., None, :3] - pc[:, :3], axis=-1) + 0.5 * np.abs(c[..., None, 3] - pc[:, 3])
    label = d.argmin(-1)
    nearest = np.sort(d, -1)
    label[nearest[..., 1] - nearest[..., 0] < 0.08] = -1
    label[~mask] = -2
    obj_box = np.array([xs.min() - box[0], ys.min() - box[1], xs.max() - box[0], ys.max() - box[1]]) * G / side
    return mask, label, obj_box


def sample(v, f, n, rng):
    t = v[f]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    idx = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    return t[idx, 0] * (1 - r1)[:, None] + t[idx, 1] * (r1 * (1 - r2))[:, None] + t[idx, 2] * (r1 * r2)[:, None], idx


def view(points, az, el, fov, center, radius, obj_box):
    """Nearest sample per grid pixel (-1: none), the object scaled onto the panel's box."""
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross(-d, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, -d)
    p = points - center
    dist = radius / np.tan(np.radians(fov) / 2)
    k = dist / (dist - p @ d)
    xy = np.stack([p @ right * k, -(p @ up) * k], 1)
    lo, hi = xy.min(0), xy.max(0)
    s = ((obj_box[2] - obj_box[0]) / (hi[0] - lo[0]) + (obj_box[3] - obj_box[1]) / (hi[1] - lo[1])) / 2
    ij = np.floor((xy - (lo + hi) / 2) * s + (obj_box[:2] + obj_box[2:]) / 2).astype(int)
    ok = np.nonzero((ij >= 0).all(1) & (ij < G).all(1))[0]
    pix = ij[ok, 1] * G + ij[ok, 0]
    order = np.lexsort((-(p[ok] @ d), pix))             # per pixel, the nearest sample first
    pix, ok = pix[order], ok[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    buf = -np.ones(G * G, int)
    buf[pix[first]] = ok[first]
    return buf.reshape(G, G)


mask, label, obj_box = panel_labels(panel)
rng = np.random.default_rng(0)
rows = []
for scene in scenes:
    reader = SceneReader(scene)
    V, T = reader.vertices, reader.triangles
    points, tri = sample(V, T, 120000, rng)
    center = (V.min(0) + V.max(0)) / 2
    radius = np.linalg.norm(V - center, axis=1).max()
    views = []
    for az in np.arange(-108, -71, 3.0):
        for el in np.arange(8, 33, 3.0):
            buf = view(points, az, el, 15, center, radius, obj_box)
            seen = binary_closing(buf >= 0) | (buf >= 0)
            views.append(((seen & mask).sum() / (seen | mask).sum(), buf))
    views.sort(key=lambda t: -t[0])
    print(f"{Path(scene).name}: silhouette IoU {views[0][0]:.3f}")
    sure = label >= 0
    for mode in reader.mode_names():
        piece = np.asarray(reader.vertex_labels(mode)[T[:, 0]]).astype(int).ravel()[tri]
        score = 0.0
        for _, buf in views[:6]:
            hit = sure & (buf >= 0)
            score = max(score, float((piece[buf[hit]] % len(PAL) == label[hit]).sum() / sure.sum()))
        rows.append((score, Path(scene).name, mode))
for score, name, mode in sorted(rows, reverse=True)[:10]:
    print(f"{score:.3f}  {name} {mode}")
