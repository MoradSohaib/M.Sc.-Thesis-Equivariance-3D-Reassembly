"""Cut Figure 1's cells: per object, GARF's Jigsaw / PuzzleFusion++ / GARF / ground-truth panels
(extract_garf_panels.py) and our render (render.mjs), with one crop box per object, on white.

The box of an object is the joint content box of its five panels, so every row of a column shares
one scale. Without the GARF panels, the boxes are read from boxes.json (written by a full run) and
only our cells are cut. The objects in OURS_ONLY have no GARF panels at all: their two cells, our
result and our render of the ground truth, share the box of those two.

usage: python3 -I make_cells.py GARF_PANEL_DIR RENDER_DIR OUTDIR
"""
import json
import sys
from pathlib import Path

from PIL import Image

garf, renders, out = (Path(p) for p in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
OBJECTS = ("tube", "bowl", "cup", "mug", "plate", "cat")
OURS_ONLY = ("bone", "fb", "ceramic")    # Fractura synthetic, Fantastic Breaks, Fractura real
GARF_ROWS = ("jigsaw", "pfpp", "garf", "gt")
SIZE, PAD = 440, 6                       # GARF's panel size in pixels; margin around the content
stored = out / "boxes.json"
boxes = json.loads(stored.read_text()) if stored.exists() else {}


def on_white(im):
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB")


for name in OBJECTS:
    ours_big = Image.open(renders / f"{name}_ours.png").convert("RGBA")   # rendered at 2x
    k = ours_big.size[0] / SIZE
    panels = {row: garf / f"{name}_{row}.png" for row in GARF_ROWS}
    have_garf = all(p.exists() for p in panels.values())
    if have_garf:
        images = {row: Image.open(p).convert("RGBA") for row, p in panels.items()}
        images["ours"] = ours_big.resize((SIZE, SIZE), Image.LANCZOS)
        box = None
        for im in images.values():
            b = im.split()[3].point(lambda a: 255 if a > 8 else 0).getbbox()
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]),
                                         max(box[2], b[2]), max(box[3], b[3]))
        box = (max(box[0] - PAD, 0), max(box[1] - PAD, 0), min(box[2] + PAD, SIZE), min(box[3] + PAD, SIZE))
        boxes[name] = {"box": list(box), "aspect": round((box[2] - box[0]) / (box[3] - box[1]), 4)}
        for row in GARF_ROWS:
            on_white(images[row].crop(box)).save(out / f"{name}_{row}.png")
    elif name not in boxes:
        raise SystemExit(f"no GARF panels for {name} and no stored box: run extract_garf_panels.py first")
    box = boxes[name]["box"]
    on_white(ours_big.crop(tuple(round(c * k) for c in box))).save(out / f"{name}_ours.png")
    print(name, boxes[name])
for name in OURS_ONLY:
    pair = {row: Image.open(renders / f"{name}_{row}.png").convert("RGBA") for row in ("ours", "gt")}
    k = pair["ours"].size[0] / SIZE
    box = None
    for im in pair.values():
        b = im.split()[3].point(lambda a: 255 if a > 8 else 0).getbbox()
        box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    pad = round(PAD * k)
    box = (max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, pair["ours"].size[0]),
           min(box[3] + pad, pair["ours"].size[1]))
    for row, im in pair.items():
        on_white(im.crop(box)).save(out / f"{name}_{row}.png")
    boxes[name] = {"box": [round(c / k) for c in box], "aspect": round((box[2] - box[0]) / (box[3] - box[1]), 4)}
    print(name, boxes[name])
stored.write_text(json.dumps(boxes, indent=1) + "\n")
