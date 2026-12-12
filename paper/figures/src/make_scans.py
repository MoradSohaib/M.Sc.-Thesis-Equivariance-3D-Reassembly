"""Figure fig:scans: how scanned breaks differ from simulated ones, and which training step imitates
each difference (Sec. 5). Reads scans_data.npz (prepare_scans_data.py); writes ../scans.pdf.

usage: python3 make_scans.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

here = Path(__file__).parent
d = np.load(here / "scans_data.npz")
SIDE_A, SIDE_B, GREY = "#3E9CD7", "#D05F47", "#555555"
plt.rcParams.update({"font.size": 6.5, "font.family": "serif", "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.labelsize": 6,
                     "ytick.labelsize": 6})

fig = plt.figure(figsize=(4.8, 3.1))
windows = dict(zip(("bb", "fb", "fr"), d["windows"]))
W, H = 4.8, 3.1
size = 0.165                                   # panel width, as a share of the figure width
height = size * W / H                          # square panels
left, gap, bottom = 0.015, 0.025, 0.56
faces = [("bb", "Breaking Bad\n(simulated)"), ("fb", "Fantastic Breaks\n(scanned)"),
         ("fr", "Fractura bone\n(scanned one by one)")]
for k, (name, label) in enumerate(faces):
    ax = fig.add_axes([left + k * (size + gap), bottom, size, height])
    a, b = d[f"{name}_face_a"], d[f"{name}_face_b"]
    w = windows[name][0]
    pick = np.random.default_rng(1)
    a = a[pick.permutation(len(a))[:120]]          # a dense side is thinned for legibility
    b = b[pick.permutation(len(b))[:120]]
    ax.scatter(a[:, 0], a[:, 1], s=5, color=SIDE_A, lw=0, zorder=2)
    ax.scatter(b[:, 0], b[:, 1], s=16, facecolor="none", edgecolor=SIDE_B, lw=0.5, zorder=3)
    ax.set_xlim(-w, w); ax.set_ylim(-w, w); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(label, fontsize=6, labelpad=2, linespacing=1.0)
cut_left = left + 3 * (size + gap) + 0.03
for k, (name, label) in enumerate([("bb", "Breaking Bad\n(simulated)"), ("fr", "Fractura bone\n(scanned one by one)")]):
    ax = fig.add_axes([cut_left + k * (size + gap), bottom, size, height])
    for key, colour, width in ((f"{name}_cut_b", SIDE_B, 2.2), (f"{name}_cut_a", SIDE_A, 0.9)):
        segments = d[key]
        if len(segments):
            ax.add_collection(LineCollection(segments, colors=colour, lw=width))
    w = windows[name][1] * (0.6 if name == "bb" else 1.0)   # the simulated cut: just the shared break
    ax.set_xlim(-w, w); ax.set_ylim(-w, w); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(label, fontsize=6, labelpad=2, linespacing=1.0)

# group titles, what they show, and the training step that imitates each difference
face_mid = left + 1.5 * size + gap
cut_mid = cut_left + size + gap / 2
fig.text(face_mid, 0.985, "Two sides of a break, face-on", ha="center", va="top", fontsize=7, weight="bold")
fig.text(cut_mid, 0.985, "Cut across the break", ha="center", va="top", fontsize=7, weight="bold")
fig.text(face_mid, 0.925, "simulated sides share every vertex, scanned sides do not", ha="center",
         va="top", fontsize=6, color=GREY)
fig.text(cut_mid, 0.925, "scanned sides stand apart and differ", ha="center", va="top", fontsize=6,
         color=GREY)
fig.text(face_mid, 0.425, r"$\rightarrow$ remesh each fragment on its own (Sec. 5.1)", ha="center",
         va="top", fontsize=6.5, style="italic")
fig.text(cut_mid, 0.425, r"$\rightarrow$ open, wear, bend, ripple, jitter (Sec. 5.2)", ha="center",
         va="top", fontsize=6.5, style="italic")

# bottom: mesh resolution before and after preparation
ax = fig.add_axes([0.235, 0.085, 0.745, 0.215])
rows = [("Breaking Bad (stored)", "edge_raw_breaking_bad", None),
        ("Fractura synthetic", "edge_raw_bone_synthetic", "edge_prepared_bone_synthetic"),
        ("Fantastic Breaks", "edge_raw_fantastic_breaks", "edge_prepared_fantastic_breaks"),
        ("Fractura real", "edge_raw_fractura_real", "edge_prepared_fractura_real"),
        ("Fractura pig bones", "edge_raw_bone_real", "edge_prepared_bone_real")]
ax.axvspan(0.012, 0.018, color="#E9E1C9", lw=0, zorder=0)
ax.text(0.0186, -0.45, "training remesh", ha="left", va="bottom", fontsize=5.5, color="#7A6A3A")
rng = np.random.default_rng(0)
for y, (label, raw, prepared) in enumerate(rows[::-1]):
    values = d[raw]
    ax.scatter(values, y + rng.uniform(-0.18, 0.18, len(values)), s=4, color=GREY, lw=0, zorder=2)
    if prepared is not None and len(d[prepared]):
        ax.scatter([np.median(d[prepared])], [y], marker="D", s=12, facecolor="white",
                   edgecolor="black", lw=0.6, zorder=3)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
ax.set_xscale("log"); ax.set_xlim(5e-4, 4e-2); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel("median edge length / object size", labelpad=1)
ax.tick_params(axis="y", length=0)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.scatter([], [], s=4, color=GREY, label="as given")
ax.scatter([], [], marker="D", s=12, facecolor="white", edgecolor="black", lw=0.6, label="as tested")
ax.legend(loc="upper left", ncol=1, frameon=False, fontsize=6, handletextpad=0.2,
          borderaxespad=0.2, labelspacing=0.3)
ax.text(1.0, 1.04, r"$\rightarrow$ remesh to one edge length, a downsampling for scans (Sec. 5.1)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, style="italic")
fig.savefig(here.parent / "scans.pdf")
print("wrote", here.parent / "scans.pdf")
