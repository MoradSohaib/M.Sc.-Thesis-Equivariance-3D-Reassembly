"""Fit the camera of one of GARF's ground-truth panels by silhouette IoU.

Our ground-truth mesh (Breaking Bad file order, dataset frame, z up) is projected from an
(azimuth, elevation) with a pinhole whose half-angle sets the camera distance (fov 0: orthographic),
then scaled and shifted onto the panel's alpha mask. A coarse grid is refined around its best
view. With FIXED=1 only the coarse grid is searched, so a narrow AZ/EL range pins the view.

usage: fit_camera.py V8_REPO BB_ROOT SUBSET OBJECT_SUFFIX MODE PANEL.png OUT.json [AZLO:AZHI] [ELLO:ELHI]
env:   FIXED=1 (no refinement), FOV=<degrees> (the coarse grid's only field of view)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

repo, root, subset, suffix, mode, panel, out = sys.argv[1:8]
AZ = [float(x) for x in sys.argv[8].split(":")] if len(sys.argv) > 8 else [-180, 180]
EL = [float(x) for x in sys.argv[9].split(":")] if len(sys.argv) > 9 else [-30, 76]
sys.path.insert(0, repo + "/src")
from reassembly.data.paths import find_scenes        # noqa: E402
from reassembly.data.scene import SceneReader        # noqa: E402


def decimate(v, f, faces):
    if len(f) <= faces:
        return v, f
    import fast_simplification
    v2, f2 = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32),
                                          target_reduction=1 - faces / len(f))[:2]
    return np.asarray(v2, float), np.asarray(f2, np.int64)


scene = next(s for s in find_scenes(root, [subset]) if str(s.path).endswith(suffix))
pieces = SceneReader(scene.path).load_mode(mode).fragments
V, F, n = [], [], 0
for m in pieces:
    v, f = decimate(np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), 1200)
    V.append(v); F.append(f + n); n += len(v)
V, F = np.concatenate(V), np.concatenate(F)
center = (V.min(0) + V.max(0)) / 2
radius = np.linalg.norm(V - center, axis=1).max()
alpha = np.asarray(Image.open(panel).split()[3]) > 127
H, W = alpha.shape
ys, xs = np.nonzero(alpha)
gbox = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)
SMALL = 160
gsmall = np.asarray(Image.fromarray(alpha.astype(np.uint8) * 255).resize((SMALL, SMALL), Image.BILINEAR)) > 127


def project(az, el, fov):
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross(-d, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, -d)
    p = V - center
    x, y = p @ right, p @ up
    if fov > 0:
        dist = radius / np.tan(np.radians(fov) / 2)
        depth = dist - p @ d
        x, y = x * dist / depth, y * dist / depth
    return np.stack([x, -y], 1)                     # image y points down


def iou_of(xy):
    lo, hi = xy.min(0), xy.max(0)
    s = ((gbox[2] - gbox[0]) / max(hi[0] - lo[0], 1e-9) + (gbox[3] - gbox[1]) / max(hi[1] - lo[1], 1e-9)) / 2
    shift = (gbox[:2] + gbox[2:]) / 2 - (lo + hi) / 2 * s
    img = Image.new("L", (SMALL, SMALL), 0)
    draw = ImageDraw.Draw(img)
    for tri in (xy * s + shift)[F] * (SMALL / W):
        draw.polygon([tuple(p) for p in tri], fill=255)
    m = np.asarray(img) > 127
    return (m & gsmall).sum() / max((m | gsmall).sum(), 1), s, shift


best = (-1, None)
fovs = [float(os.environ["FOV"])] if os.environ.get("FOV") else (0, 15, 25)
for fov in fovs:
    for el in np.arange(EL[0], EL[1], 3 if EL[1] - EL[0] < 40 else 6):
        for az in np.arange(AZ[0], AZ[1], 3 if AZ[1] - AZ[0] < 40 else 6):
            score = iou_of(project(az, el, fov))[0]
            if score > best[0]:
                best = (score, (float(az), float(el), fov))
az0, el0, _ = best[1]
for fov in (() if os.environ.get("FIXED") else (0, 15, 25, 35, 50)):
    for el in np.arange(el0 - 6, el0 + 6.1, 1.5):
        for az in np.arange(az0 - 6, az0 + 6.1, 1.5):
            score = iou_of(project(az, el, fov))[0]
            if score > best[0]:
                best = (score, (float(az), float(el), fov))
az, el, fov = best[1]
score, s, shift = iou_of(project(az, el, fov))
json.dump({"suffix": suffix, "mode": mode, "panel": Path(panel).name, "azimuth": az, "elevation": el,
           "fov": fov, "iou": float(score), "scale_px": float(s), "shift_px": [float(shift[0]), float(shift[1])],
           "center": center.tolist(), "radius": float(radius), "panel_size": [W, H]},
          open(out, "w"), indent=1)
print(f"{suffix} {mode}: az {az:.1f} el {el:.1f} fov {fov} IoU {score:.3f}")
