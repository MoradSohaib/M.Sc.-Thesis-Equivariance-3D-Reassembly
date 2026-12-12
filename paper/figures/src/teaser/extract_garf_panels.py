"""Extract the panels of GARF's Fig. 4 (page 5 of its paper) that Figure 1 reuses, as RGBA PNGs.

GARF embeds every panel as its own 440 x 440 image with an alpha mask. pdfimages extracts them
losslessly, and their positions on the page (pdfplumber) tell which row and column each is. The
PuzzleFusion++ cup is two smaller images inside its cell; they are composited at their offsets.

usage: python3 -I extract_garf_panels.py GARF.pdf OUTDIR
writes OUTDIR/<object>_<row>.png, object in tube bowl cup mug plate cat bust rib hip vertebra,
row in jigsaw pfpp garf gt.
These panels are GARF's figure content: they are not committed (see paper/.gitignore).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import pdfplumber
from PIL import Image

pdf, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
PAGE = 5
COLUMNS = {87.46: "tube", 133.57: "bowl", 179.69: "cup", 225.86: "mug", 272.02: "plate", 318.13: "cat",
           364.25: "bust", 410.36: "rib", 456.48: "hip", 502.59: "vertebra"}
ROWS = {62.49: "jigsaw", 98.91: "pfpp", 136.44: "garf", 171.89: "gt"}
CELL_PT = 76.51                                     # a 440-pixel panel on the page, in points


def nearest(table, value, tolerance=1.0):
    key = min(table, key=lambda k: abs(k - value))
    return table[key] if abs(key - value) < tolerance else None


with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["pdfimages", "-png", "-f", str(PAGE), "-l", str(PAGE), pdf, f"{tmp}/p"], check=True)
    listing = subprocess.run(["pdfimages", "-list", "-f", str(PAGE), "-l", str(PAGE), pdf],
                             check=True, capture_output=True, text=True).stdout.splitlines()[2:]
    files = sorted(Path(tmp).glob("p-*.png"))
    images = {}                                      # object id -> RGBA image
    rows = [line.split() for line in listing]
    for i, row in enumerate(rows):
        if row[2] != "image":
            continue
        rgb = Image.open(files[i]).convert("RGB")
        if i + 1 < len(rows) and rows[i + 1][2] == "smask":
            mask = Image.open(files[i + 1]).convert("L").resize(rgb.size)
            rgb.putalpha(mask)
        images[int(row[10])] = rgb.convert("RGBA")
with pdfplumber.open(pdf) as document:
    placed = [(im["stream"].objid, im["x0"], im["top"], im["x1"]) for im in document.pages[PAGE - 1].images]
written = []
pieces = []
for objid, x0, top, x1 in placed:
    column, row = nearest(COLUMNS, x0), nearest(ROWS, top)
    if column and row and abs((x1 - x0) - CELL_PT) < 1:
        images[objid].save(out / f"{column}_{row}.png"); written.append(f"{column}_{row}")
    elif 179.69 < x0 < 179.69 + CELL_PT and 98.91 < top < 98.91 + CELL_PT:
        pieces.append((objid, x0, top))            # the PuzzleFusion++ cup, in two images
if pieces:
    cell = Image.new("RGBA", (440, 440), (255, 255, 255, 0))
    scale = 440 / CELL_PT
    for objid, x0, top in pieces:
        cell.alpha_composite(images[objid], (round((x0 - 179.69) * scale), round((top - 98.91) * scale)))
    cell.save(out / "cup_pfpp.png"); written.append("cup_pfpp")
print(len(written), "panels:", " ".join(sorted(written)))
