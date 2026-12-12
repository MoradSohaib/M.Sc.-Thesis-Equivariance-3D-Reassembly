"""A camera for a panel GARF never drew: our ground truth seen from (azimuth, elevation), framed so
that it fills FILL of a 440-pixel panel, in the format fit_camera.py writes (prepare_jobs.py reads it).
usage: frame_camera.py DUMP.npz AZIMUTH ELEVATION OUT.json [FILL]"""
import json
import sys
import numpy as np
dump, az, el, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
fill = float(sys.argv[5]) if len(sys.argv) > 5 else 0.42
FOV, SIZE = 15.0, 440
v = np.load(dump)["vertices"].astype(np.float64)
center = (v.min(0) + v.max(0)) / 2
radius = float(np.linalg.norm(v - center, axis=1).max())
a, e = np.radians(az), np.radians(el)
d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
right = np.cross(-d, [0, 0, 1.0]); right /= np.linalg.norm(right)
up = np.cross(right, -d)
dist = radius / np.tan(np.radians(FOV) / 2)
p = v - center
depth = dist - p @ d
xy = np.stack([(p @ right) * dist / depth, -(p @ up) * dist / depth], 1)
lo, hi = xy.min(0), xy.max(0)
scale = fill * SIZE / max(hi - lo)
shift = np.array([SIZE / 2, SIZE / 2]) - (lo + hi) / 2 * scale
json.dump({"azimuth": az, "elevation": el, "fov": FOV, "scale_px": float(scale), "shift_px": shift.tolist(),
           "center": center.tolist(), "radius": radius, "panel_size": [SIZE, SIZE], "framed": True},
          open(out, "w"), indent=1)
