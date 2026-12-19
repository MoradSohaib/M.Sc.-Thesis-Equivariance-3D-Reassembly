"""The paper's appendix figure of scanned objects (fig:more): per object, our reassembly and the ground truth from
one camera, the largest piece salmon and the other yellow, from the prediction dumps of predict400.py.

usage: python3 render_appendix.py DUMPDIR OUTDIR NAME [NAME ...]
writes OUTDIR/<NAME>_ours.png and OUTDIR/<NAME>_gt.png, cropped to their joint content box
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figs400 import crop_together, directions, load, render, visible, write_job   # noqa: E402

SALMON, YELLOW = np.array([1.0, 0.50, 0.39]), np.array([1.0, 0.86, 0.45])
dumpdir, outdir, names = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
jobdir = outdir / "jobs"
jobdir.mkdir(parents=True, exist_ok=True)
stems = []
for name in names:
    d, pieces, vo = load(Path(dumpdir) / f"{name}.npz")
    R = np.einsum("fij,fjk->fik", d["R_pred"], d["A"])     # R_pred A: the scatter undone by the prediction
    gt, ours = [], []
    for k, (v, f) in enumerate(pieces):
        gt.append((v, f))
        ours.append(((v - d["centroids"][k]) @ R[k].T + d["placement"][k], f))
    base = int(np.argmax([len(v) for v, _ in pieces]))
    # look across the line joining the pieces' centres, so neither hides the other, then show most of both
    axis = np.diff([v.mean(0) for v, _ in gt[:2]], axis=0)[0]
    axis /= np.linalg.norm(axis)
    cands = [dv for dv in directions() if abs(dv @ axis) < 0.3]
    dvec = max(cands, key=lambda dv: min(visible(gt, [np.ones(len(v), bool) for v, _ in gt], dv)[0]))
    colours = [SALMON if k == base else YELLOW for k in range(len(pieces))]
    both = np.concatenate([v for v, _ in gt + ours])
    for tag, meshes in (("ours", ours), ("gt", gt)):
        # one framing for both images: pad the meshes with the other pose's extent through an invisible point set
        items = [(v, f, np.tile(c, (len(v), 1))) for (v, f), c in zip(meshes, colours)]
        frame = (both, np.zeros((0, 3), int), np.zeros((len(both), 3)))
        write_job(jobdir, f"app_{name}_{tag}", items + [frame], dvec)
        stems.append(f"app_{name}_{tag}")
    print(f"{name}: part accuracy {float(d['part_accuracy']):.2f}, errors {np.round(d['geodesic_deg'], 1)} deg, "
          f"view {np.round(dvec, 2)}")
render(jobdir, outdir, stems)
for name in names:
    paths = [outdir / f"app_{name}_{t}.png" for t in ("ours", "gt")]
    crop_together(paths)
    for p, t in zip(paths, ("ours", "gt")):
        im = Image.open(p)
        scale = 560 / max(im.size)
        im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS).save(outdir / f"{name}_{t}.png")
