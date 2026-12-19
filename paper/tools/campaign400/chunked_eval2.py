"""A V8 evaluation of a list of scenes in resumable chunks, for machines that restart (V8 unchanged).

usage: chunked_eval2.py V8 CKPT ROOT SUBSET SCENES WORKDIR OUT.json CHUNK V8_FLAGS...
  SCENES   a metrics file whose scored scenes are the list (e.g. the 600-scene default), or `auto`: every break
           pattern under ROOT for SUBSET (V8 itself then keeps the ones its flags select, e.g. 2-20 pieces)
  V8_FLAGS everything after the checkpoint and data, e.g. --split all --modes_per_scene 0 --max_fragments 20

Each chunk of CHUNK scenes is a folder of real directories holding symlinks to only those scenes' files (and their
objects' meshes), plus the root's own files and split lists, scored by V8's `scripts.train --evaluate` with batch size
1, so every scene is scored as in one evaluation of the whole list: V8 draws a scene's rotations, remeshing and RANSAC
hypotheses from the scene's name and the seed. A finished chunk keeps its metrics in WORKDIR and never runs again; when
all are done, OUT.json gets their scenes, the pooled break-head counts, fragment accuracy and median.
"""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

v8, ckpt, root, subset, scenes_arg, work, out, chunk = sys.argv[1:9]
flags = sys.argv[9:]
root, work, out, chunk = Path(root), Path(work), Path(out), int(chunk)
work.mkdir(parents=True, exist_ok=True)


def scene_dir(key):
    """(the folder holding the pattern's files, the path of that folder below the tree root)"""
    for base, rel in ((root / subset, Path(subset) / key), (root, Path(key))):
        if (base / key).is_dir():
            return base / key, rel
    raise SystemExit(f"{key}: not found under {root}")


if scenes_arg == "auto":
    listed = work / "scenes.json"
    if listed.is_file():
        scenes = json.loads(listed.read_text())
    else:
        scenes = []
        for dirpath, dirnames, filenames in sorted(os.walk(root / subset)):
            dirnames.sort()
            if "compressed_mesh.obj" in filenames:
                obj = Path(dirpath)
                for m in sorted(d for d in dirnames if (obj / d).is_dir()):
                    key = (obj / m).relative_to(root).as_posix()
                    if not (root / subset / key).is_dir():          # converted data: keys start at the root
                        scenes.append(key)
                    else:                                             # Breaking Bad: keys start below the subset
                        scenes.append((obj / m).relative_to(root / subset).as_posix())
                dirnames[:] = []
        listed.write_text(json.dumps(scenes))
else:
    scenes = [s["_scene"] for s in json.load(open(scenes_arg))["assembly_scenes"]]
chunks = [scenes[i:i + chunk] for i in range(0, len(scenes), chunk)]


def metrics_of(folder):
    found = sorted(folder.glob("*metrics*.json")) if folder.is_dir() else []
    return found[0] if found else None


for k, part in enumerate(chunks):
    done = work / f"chunk{k:03d}"
    if metrics_of(done) or (done / "EMPTY").is_file():
        continue
    tree = work / f"tree{k:03d}"
    shutil.rmtree(tree, ignore_errors=True)
    tree.mkdir(parents=True)
    for entry in os.listdir(root):                    # the root's own files (the conversion reports) as they are
        if (root / entry).is_file():
            shutil.copy(root / entry, tree / entry)
    if (root / "data_split").is_dir():
        shutil.copytree(root / "data_split", tree / "data_split")
    for key in part:
        src, rel = scene_dir(key)
        target = tree / rel
        target.mkdir(parents=True, exist_ok=True)
        for f in os.listdir(src.parent):              # the object's meshes, next to its patterns
            if (src.parent / f).is_file() and not (target.parent / f).exists():
                os.symlink(src.parent / f, target.parent / f)
        for f in os.listdir(src):
            os.symlink(src / f, target / f)
    shutil.rmtree(done, ignore_errors=True)
    cmd = [sys.executable, "-m", "scripts.train", "--evaluate", "--checkpoint", ckpt, "--root_dir", str(tree),
           "--data_subsets", subset, *flags, "--batch_size", "1", "--micro_batch_scenes", "1", "--num_workers", "0",
           "--checkpoint_dir", str(done)]
    print(f"chunk {k + 1}/{len(chunks)}: {len(part)} scenes", flush=True)
    run = subprocess.run(cmd, cwd=v8, capture_output=True, text=True)
    sys.stdout.write(run.stdout[-3000:])
    if run.returncode != 0:
        tail = (run.stdout + run.stderr)[-2000:]
        if "no break pattern" in tail:                # V8: no scene of this chunk in the flags' piece range
            done.mkdir(parents=True, exist_ok=True)
            (done / "EMPTY").write_text(tail)          # no scene of this chunk passes V8's filters
            print("  no scene of this chunk is scored", flush=True)
        else:
            sys.stderr.write(tail)
            raise SystemExit(run.returncode)
    shutil.rmtree(tree, ignore_errors=True)

rows, hit, chosen, marked, geo = [], 0.0, 0.0, 0.0, []
for k in range(len(chunks)):
    m = metrics_of(work / f"chunk{k:03d}")
    if m is None:
        continue
    d = json.load(open(m))
    rows += d["assembly_scenes"]
    b = d.get("batches") or len(d["assembly_scenes"])
    hit, chosen, marked = hit + d["seg_hit"] * b, chosen + d["seg_chosen"] * b, marked + d["seg_marked"] * b
    for s in d["assembly_scenes"]:
        geo += list(s.get("_scored_geodesic_deg", []))
geo.sort()
median = (geo[len(geo) // 2] if len(geo) % 2 else 0.5 * (geo[len(geo) // 2 - 1] + geo[len(geo) // 2])) if geo else math.nan
merged = {"assembly_scenes": rows, "seg_precision": hit / chosen if chosen else math.nan,
          "seg_recall": hit / marked if marked else math.nan,
          "acc@5deg": sum(g < 5 for g in geo) / len(geo) if geo else math.nan,
          "acc@10deg": sum(g < 10 for g in geo) / len(geo) if geo else math.nan, "geodesic_median_deg": median,
          "geodesic_fragments": len(geo), "merged_from_chunks": len(chunks), "flags": flags}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(merged))
print(f"merged {len(rows)} scored scenes from {len(scenes)} listed into {out}")
