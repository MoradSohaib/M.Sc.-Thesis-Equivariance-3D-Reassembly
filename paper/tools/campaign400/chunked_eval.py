"""A V8 evaluation of a fixed list of Breaking Bad scenes in resumable chunks, for machines that restart.

usage: chunked_eval.py V8 CKPT ROOT SUBSET REFERENCE.json WORKDIR OUT.json CHUNK [V8 flags ...]

The scenes are the scored scenes of REFERENCE.json (another evaluation's metrics, e.g. the 600-scene default), in its
order. Each chunk of CHUNK scenes is a folder of symlinks into ROOT that holds only those scenes' break patterns (and
their objects' meshes and the official split), scored by V8's own `scripts.train --evaluate` on all its scenes, with
batch size 1, so every scene is scored exactly as in one evaluation of the whole list: V8 draws a scene's rotations,
remeshing and RANSAC hypotheses from the scene's name and the seed, never from its position. A finished chunk keeps its
metrics in WORKDIR and is never run again. When all chunks are done, OUT.json gets their scenes and the pooled break-head
counts, fragment accuracy and median, in the fields collect.py reads.
"""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

v8, ckpt, root, subset, reference, work, out, chunk = sys.argv[1:9]
flags = sys.argv[9:]
root, work, out, chunk = Path(root), Path(work), Path(out), int(chunk)
scenes = [s["_scene"] for s in json.load(open(reference))["assembly_scenes"]]
chunks = [scenes[i:i + chunk] for i in range(0, len(scenes), chunk)]
work.mkdir(parents=True, exist_ok=True)


def metrics_of(folder):
    found = sorted(folder.glob("*metrics*.json")) if folder.is_dir() else []
    return found[0] if found else None


for k, part in enumerate(chunks):
    done = work / f"chunk{k:02d}"
    if metrics_of(done):
        continue
    tree = work / f"tree{k:02d}"
    shutil.rmtree(tree, ignore_errors=True)
    tree.mkdir(parents=True)
    for entry in os.listdir(root):                  # the split lists and the top-level files, copied as they are
        if entry != subset and (root / entry).is_file():
            shutil.copy(root / entry, tree / entry)
    if (root / "data_split").is_dir():
        shutil.copytree(root / "data_split", tree / "data_split")
    base = root / subset
    for key in part:                                 # key: <inner folder>/<category>/<object>/<pattern>
        rel = Path(key)
        obj = rel.parent
        target = tree / subset / obj                 # real folders, symlinked files (globbing never follows links)
        (target / rel.name).mkdir(parents=True, exist_ok=True)
        for f in os.listdir(base / obj):
            src = base / obj / f
            if src.is_file() and not (target / f).exists():
                os.symlink(src, target / f)
        for f in os.listdir(base / rel):
            os.symlink(base / rel / f, target / rel.name / f)
    shutil.rmtree(done, ignore_errors=True)
    cmd = [sys.executable, "-m", "scripts.train", "--evaluate", "--checkpoint", ckpt, "--root_dir", str(tree),
           "--data_subsets", subset, "--split", "val", "--modes_per_scene", "0", *flags,
           "--batch_size", "1", "--micro_batch_scenes", "1", "--num_workers", "0", "--checkpoint_dir", str(done)]
    print(f"chunk {k + 1}/{len(chunks)}: {len(part)} scenes", flush=True)
    subprocess.run(cmd, cwd=v8, check=True)
    shutil.rmtree(tree, ignore_errors=True)

rows, hit, chosen, marked, geo = [], 0.0, 0.0, 0.0, []
for k in range(len(chunks)):
    d = json.load(open(metrics_of(work / f"chunk{k:02d}")))
    rows += d["assembly_scenes"]
    b = d.get("batches") or len(d["assembly_scenes"])
    hit, chosen, marked = hit + d["seg_hit"] * b, chosen + d["seg_chosen"] * b, marked + d["seg_marked"] * b
    for s in d["assembly_scenes"]:
        geo += list(s.get("_scored_geodesic_deg", []))
geo.sort()
median = (geo[len(geo) // 2] if len(geo) % 2 else 0.5 * (geo[len(geo) // 2 - 1] + geo[len(geo) // 2])) if geo else math.nan
merged = {"assembly_scenes": rows, "seg_precision": hit / chosen if chosen else math.nan,
          "seg_recall": hit / marked if marked else math.nan, "acc@5deg": sum(g < 5 for g in geo) / len(geo),
          "acc@10deg": sum(g < 10 for g in geo) / len(geo), "geodesic_median_deg": median,
          "geodesic_fragments": len(geo), "merged_from_chunks": len(chunks), "flags": flags}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(merged))
missing = sorted(set(scenes) - {r["_scene"] for r in rows})
print(f"merged {len(rows)} scenes of {len(scenes)} into {out}" + (f"; not scored: {missing}" if missing else ""))
