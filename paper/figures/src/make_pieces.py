"""Figure fig:pieces: part accuracy against the number of fragments (as GARF's Fig. 7), on Breaking Bad's
held-out everyday objects with predicted breaks, with GARF's and SARe's published part accuracy for 2-20 and
21-50 pieces (SARe's Table 1) as horizontal segments. Reads a CSV of scored scenes (scene, pieces, PA in [0, 1]):
thesis/Pic/Results/data/pieces_everyday_val.csv, every held-out assembly of the full evaluation with its break
pattern's piece count as V8 counts it (paper/tools/campaign400/pieces_full.py). Writes ../pieces.pdf.

usage: python3 make_pieces.py SCENES.csv [--sample]   (--sample: the bins hold a stratified sample)
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = sys.argv[1]
sample = "--sample" in sys.argv
rows = [r for r in csv.DictReader(open(path))]
pieces = np.array([int(float(r["pieces"])) for r in rows])
pa = np.array([float(r["PA"]) for r in rows])
BINS = [(2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 14), (15, 20), (21, 30), (31, 50), (51, 10 ** 6)]
PUBLISHED = {"GARF": {(2, 20): 93.22, (21, 50): 51.80}, "SARe": {(2, 20): 96.75, (21, 50): 83.05}}
labels = [f"{a}" if a == b else (f"{a}+" if b > 1000 else f"{a}–{b}") for a, b in BINS]
means, counts = [], []
for low, high in BINS:
    inside = (pieces >= low) & (pieces <= high)
    means.append(100 * pa[inside].mean() if inside.any() else np.nan)
    counts.append(int(inside.sum()))

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5})
figure, ax = plt.subplots(figsize=(3.3, 1.9))
bars = ax.bar(range(len(BINS)), means, color="#3E9CD7", width=0.72, label="RIVET (ours)", zorder=2)
for bar, n, value in zip(bars, counts, means):
    if n:
        ax.text(bar.get_x() + bar.get_width() / 2, 3, f"{n}", ha="center", va="bottom", fontsize=5.5,
                color="white", zorder=3)
for (method, spans), style in zip(PUBLISHED.items(), ("--", ":")):
    for (low, high), value in spans.items():
        index = [k for k, (a, b) in enumerate(BINS) if a >= low and b <= high]
        ax.hlines(value, min(index) - 0.42, max(index) + 0.42, colors="black", linestyles=style, lw=1.0,
                  label=method if low == 2 else None, zorder=4)
ax.set_xticks(range(len(BINS)), labels, fontsize=6)
ax.set_xlabel("number of fragments", labelpad=1)
ax.set_ylabel("PA (%)", labelpad=1)
ax.set_ylim(0, 104)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.8,
          borderaxespad=0.1)
figure.tight_layout(pad=0.2)
out = Path(__file__).resolve().parent.parent / "pieces.pdf"
figure.savefig(out)
print("wrote", out, "| scenes per bin:", dict(zip(labels, counts)), "| sample" if sample else "")
