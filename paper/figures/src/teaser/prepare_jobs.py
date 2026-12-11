"""Turn a prediction dump + a fitted camera into three.js render jobs: the ground truth and our
reassembly, each fragment in GARF's colour for its file-order index, seen by the fitted camera.
usage: prepare_jobs.py DUMP.npz CAMERA.json NAME OUTDIR [AZ EL FOV]  (AZ EL FOV override the fit's view)"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from garf_palette import GARF_IDX

dump, cam_file, name, outdir = sys.argv[1:5]
d = np.load(dump)
cam = json.load(open(cam_file))
if len(sys.argv) > 7:
    cam["azimuth"], cam["elevation"], cam["fov"] = float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
vo, fo = d["vertex_offsets"], d["face_offsets"]
V, Fc = d["vertices"].astype(np.float64), d["faces"]
centroids = d["centroids"]
R = np.einsum("fij,fjk->fik", d["R_pred"], d["A"])          # R_pred A: scatter undone by the prediction
place = d["placement"]
frags_gt, frags_pred = [], []
for k in range(len(vo) - 1):
    v = V[vo[k]:vo[k + 1]]
    f = Fc[fo[k]:fo[k + 1]].astype(np.uint32)
    c = centroids[k]
    vp = (v - c) @ R[k].T + place[k]
    frags_gt.append((v, f)); frags_pred.append((vp, f))

# Camera: position, fov and principal-point shift reproducing fit_camera.py's projection.
az, el, fov = np.radians(cam["azimuth"]), np.radians(cam["elevation"]), cam["fov"] or 15.0
center = np.asarray(cam["center"]); radius = cam["radius"]
dvec = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
dist = radius / np.tan(np.radians(fov) / 2)
W, H = cam["panel_size"]
s = cam["scale_px"]
vfov = 2 * np.degrees(np.arctan(W / (2 * dist * s)))
shift = np.asarray(cam["shift_px"]) - np.array([W / 2, H / 2])


def write(tag, frags):
    meshes = []
    blob = bytearray()
    for k, (v, f) in enumerate(frags):
        if len(f) == 0:
            continue
        pos = v.astype(np.float32).tobytes(); idx = f.astype(np.uint32).tobytes()
        meshes.append({"pos": [len(blob), len(v)], "idx": [len(blob) + len(pos), len(f) * 3],
                       "color": [float(x) for x in GARF_IDX[k % len(GARF_IDX)]]})
        blob += pos + idx
    stem = f"{name}_{tag}"
    Path(outdir, stem + ".bin").write_bytes(bytes(blob))
    job = {"name": stem, "bin": stem + ".bin", "meshes": meshes, "size": [W, H],
           "camera": {"position": (center + dist * dvec).tolist(), "target": center.tolist(),
                      "up": [0, 0, 1], "fov": float(vfov), "shift": shift.tolist(), "near": dist * 0.05,
                      "far": dist * 4}}
    Path(outdir, stem + ".json").write_text(json.dumps(job))


write("gt", frags_gt)
write("ours", frags_pred)
print(name, "camera az %.1f el %.1f fov %.0f -> vfov %.2f" % (cam["azimuth"], cam["elevation"], fov, vfov))
