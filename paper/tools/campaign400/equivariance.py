"""The notebook's equivariance check: six held-out everyday scenes under three scatter rotations
(dump_prediction --scatter-seed); per scene, the largest change of a piece's rotation error between rotations.
usage: equivariance.py V8 BB CKPT OUTDIR   (run from the V8 checkout)"""
import json, os, re, subprocess, sys
from pathlib import Path
import numpy as np
v8, bb, ckpt, outdir = sys.argv[1:5]
sys.path[:0] = [os.path.join(v8, "src"), v8]
from reassembly.data.paths import find_scenes, load_official_split
from reassembly.data.scene import piece_count
out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
val = load_official_split(bb, "val") or set()
objects = [s for s in find_scenes(bb, ["everyday_compressed"]) if (s.category, s.name) in val]
picks = [objects[i] for i in np.linspace(0, len(objects) - 1, 6).round().astype(int)]
rows = []
for obj in picks:
    modes = [m.name for m in obj.mode_dirs() if m.name.startswith("fractured_") and 2 <= piece_count(obj.path, m.name) <= 20]
    if not modes:
        continue
    key = f"{obj.object_key}/{modes[0]}"
    errors, matches, unreached = [], [], set()
    for seed in (0, 1, 2):
        dump = out / f"{key.replace('/', '__')}__{seed}.npz"
        p = subprocess.run([sys.executable, "-m", "scripts.dump_prediction", "--checkpoint", ckpt, "--root_dir", bb,
                            "--data_subsets", "everyday_compressed", "--scene", key, "--scatter-seed", str(seed),
                            "--out", str(dump), "--device", "cpu"], cwd=v8, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout[-2000:], p.stderr[-2000:]); break
        for line in (p.stdout + p.stderr).splitlines():
            m = re.search(r"not reached by the matching.*fragment\(s\)\s*([\d,\s]+)", line)
            if m:
                unreached |= {int(x) for x in re.findall(r"\d+", m.group(1))}
        with np.load(dump) as d:
            errors.append(np.asarray(d["geodesic_deg"], float)); matches.append(float(d["matches"]))
    if len(errors) != 3:
        continue
    errors = np.stack(errors); spread = errors.max(0) - errors.min(0)
    reached = np.array([i not in unreached for i in range(errors.shape[1])])
    rows.append({"scene": key, "pieces": int(errors.shape[1]), "matches": [round(m) for m in matches],
                 "reached": int(reached.sum()),
                 "max_diff_reached_deg": float(spread[reached].max()) if reached.any() else None,
                 "max_diff_unreached_deg": float(spread[~reached].max()) if (~reached).any() else None,
                 "errors_deg": errors.round(4).tolist()})
    print(rows[-1]["scene"], rows[-1]["pieces"], rows[-1]["matches"], rows[-1]["max_diff_reached_deg"], flush=True)
(out / "equivariance.json").write_text(json.dumps(rows, indent=1))
print("done", len(rows))
