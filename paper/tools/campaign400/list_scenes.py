"""V8's break patterns of a Breaking Bad subset, split and piece-count group, as scene keys (V8 unchanged: its own
scene finder, official split, pattern filter and piece counts), for chunked_eval2.py.
usage: list_scenes.py V8 ROOT SUBSET SPLIT MIN MAX OUT.json   (MAX 0: no upper limit; SPLIT all, train or val)"""
import json
import sys
from pathlib import Path

v8, root, subset, split, low, high, out = sys.argv[1:8]
low, high = int(low), int(high) or 10 ** 9
sys.path[:0] = [v8 + "/src", v8]
from reassembly.data.paths import find_scenes, load_official_split   # noqa: E402
from reassembly.data.scene import piece_count                        # noqa: E402
from reassembly.training import Config                               # noqa: E402

prefix = Config().mode_filter or ""
scenes = find_scenes(root, [subset])
if split in ("train", "val"):
    listed = load_official_split(root, split)
    # a volume-constrained copy nests its base subset in the category (everyday_compressed/BeerBottle)
    scenes = [s for s in scenes if ((s.category or "").split("/")[-1], s.name) in listed]
base = Path(root) / subset
keys = []
for s in scenes:
    for m in s.mode_dirs():
        if m.name.startswith(prefix) and low <= piece_count(s.path, m.name) <= high:
            keys.append((Path(s.path) / m.name).relative_to(base).as_posix())
Path(out).parent.mkdir(parents=True, exist_ok=True)
Path(out).write_text(json.dumps(sorted(keys)))
print(f"{subset} {split} {low}-{high if high < 10 ** 9 else ''}: {len(keys)} patterns of {len(scenes)} objects")
