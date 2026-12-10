"""The augmentation figure (Fig. 3, a landscape page) as SVG, from augment_data.npz (prepare_augment_data.py).

Top: one piece of a Breaking Bad figurine, seen facing its break, through each training augmentation at the
released run's settings (the largest amount each draws): as stored, remeshed, then each perturbation alone,
coloured by how far every vertex moved, and all of them in training's order. Under each, its formula and what it
imitates. Bottom left: cross-sections through the break of both pieces, from stored to augmented, next to a
scanned break. Bottom right: how the augmentations enter training.

usage: python make_augment.py [out.svg]      (default: ../augment.svg)
Writes the SVG with real text and <name>_paths.svg with the text as outlines (for svg2pdf.js).
needs: numpy, fontTools; the Latin Modern fonts of TeX Live.
"""
import os
import sys

import numpy as np

from make_overview import (BLUE, GREEN, GREY, INK, MUTED, ORANGE, RED, SMALL, TEXT, TITLE, MATH, WIRE, YELLOW,
                           arrow, chip, dot, fit, fitted_view, line, rect, text_lines)
from meshsvg import View, hexcolor, painter, polygons, rgb_of, rotation
from svgtext import outline, rich, width

HERE = os.path.dirname(os.path.abspath(__file__))
A = np.load(os.path.join(HERE, "augment_data.npz"))
W, H = 540.0, 288.0
RAMP = [rgb_of(c) for c in ("#dcdce2", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000")]   # as the explorer
PIECE_FILL = (rgb_of("#d6e4f5"), rgb_of("#fde2c4"))
PIECE_LINE = ("#2f6db5", "#d9822b")
FRAME = ("#f6f6f8", "#9a9aa6")


def ramp(t):
    t = np.clip(np.asarray(t, float), 0, 1) * (len(RAMP) - 1)
    i = np.minimum(t.astype(int), len(RAMP) - 2)
    f = (t - i)[:, None]
    lo = np.array([RAMP[k] for k in i])
    hi = np.array([RAMP[k + 1] for k in i])
    return lo + (hi - lo) * f


def framed(x, y, w, h, title, sub=""):
    fill, stroke = FRAME
    out = [rect(x, y, w, h, fill, stroke, 0.6, 3.0), rich(x + 6.0, y + 10.5, title, size=TITLE, weight="bold")]
    if sub:
        out.append(rich(x + 8.5 + width(title, TITLE, "bold"), y + 10.5, sub, size=SMALL, fill=MUTED))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Top: the steps on one piece
# ---------------------------------------------------------------------------------------------------------------
COL_W, COL_GAP = 63.0, 4.4
PIECE = 1                                     # the smaller piece, whose break is a larger share of it


def col_x(i):
    return 2.5 + i * (COL_W + COL_GAP)


def break_view(v, f, mask, box, turn=13.0, tilt=10.0):
    """A view looking at the break from outside the piece, turned a little so its side shows too."""
    tri = v[f]
    on = mask[f].all(1)
    normal = np.cross(tri[on, 1] - tri[on, 0], tri[on, 2] - tri[on, 0]).sum(0)
    normal /= np.linalg.norm(normal)
    if np.dot(v[mask].mean(0) - v.mean(0), normal) < 0:
        normal = -normal
    b = v[mask] - v[mask].mean(0)
    _, _, vt = np.linalg.svd(b, full_matrices=False)
    right = vt[0] - np.dot(vt[0], normal) * normal
    right /= np.linalg.norm(right)
    up = np.cross(normal, right)
    rot = np.stack([right, up, normal])
    rot = rotation([1, 0, 0], tilt) @ rotation([0, 1, 0], turn) @ rot
    return fitted_view(rot, v, box)


STEPS = [
    ("stored", "Stored", "as simulated", None, None),
    ("remesh", "Remeshed", r"edge $∼\c{U}[0.012,0.018]$", None, None),
    ("open", "Opened", r"mean gap $≤0.003$, $ℓ=0.026$",
     [r"$\b{x}_v←\b{x}_v−s_v\,\b{d}_v$", r"$s_v=m\,(1+φ(\b{x}_v))$"],
     ["scanned sides stand apart,", "touching in places"]),
    ("wear", "Worn", r"$≤1$ smoothing step",
     [r"$\b{x}_v←\b{x}_v+λw_v(\b{c}_v−\b{x}_v)$", r"$\b{c}_v$: mean of neighbours"],
     ["rims rounded, the finest", "roughness gone"]),
    ("bend", "Bent", r"$σ≤0.0004$, $ℓ=0.3$",
     [r"$\b{x}←\b{x}+σ\,\b{φ}(\b{x})$", r"one field per axis"],
     ["each scan registered with", "its own small error"]),
    ("ripple", "Rippled", r"$σ≤0.0003$, $ℓ=0.02$",
     [r"$\b{x}_v←\b{x}_v+σ\,φ(\b{x}_v)\,\b{n}_v$", r"along the normal"],
     ["correlated scanner", "noise"]),
    ("jitter", "Jittered", r"$σ=0.0005$, break only",
     [r"$\b{x}_v←\b{x}_v+\bi{ε}_v$", r"$\bi{ε}_v∼\c{N}(\b{0},σ^2\b{I})$"],
     ["fine noise on", "the break"]),
    ("all", "All, in order", "what the network reads", None, None),
]


def steps_band():
    out = []
    v_ref, m_ref = A[f"remesh_v{PIECE}"], A[f"remesh_m{PIECE}"]
    box_y0, box_y1 = 19.0, 74.0
    for i, (key, title, setting, formula, imitates) in enumerate(STEPS):
        x = col_x(i)
        out.append(rich(x + COL_W / 2, 8.0, title, size=TITLE, anchor="middle", weight="bold"))
        out.append(rich(x + COL_W / 2, 15.6, setting, size=fit(setting, 5.9, COL_W), anchor="middle", fill=MUTED))
        if key == "stored":
            v, f, m = A[f"stored_v{PIECE}"], A[f"stored_f{PIECE}"], A[f"stored_m{PIECE}"]
        else:
            v, f, m = A[f"{key}_v{PIECE}"] if key not in ("remesh",) else v_ref, A[f"remesh_f{PIECE}"], m_ref
        view = break_view(v_ref if key != "stored" else v, A[f"remesh_f{PIECE}"] if key != "stored" else f,
                          m_ref if key != "stored" else m, (x + 2.0, box_y0, x + COL_W - 2.0, box_y1))
        if key in ("stored", "remesh"):
            rgb = np.where(m[f].mean(1)[:, None] > 0.5, rgb_of(YELLOW)[None], GREY[None])
            out += painter(polygons(view, v, f, rgb, wire=WIRE, wire_width=0.11, ambient=0.5))
        else:
            d = A[f"{key}_d{PIECE}"]
            largest = float(A[f"max_{key}"])
            out += painter(polygons(view, v, f, ramp(d[f].mean(1) / largest), wire=None, ambient=0.62))
        # a line under the picture: what changed, measured
        if key == "stored":
            note = "every break vertex shared"
        elif key == "remesh":
            note = f"{100 * float(A['twin_share_remesh']):.1f}% shared"
        else:
            note = f"moves up to {float(A[f'max_{key}']):.4f}"
        out.append(rich(x + COL_W / 2, 81.0, note, size=fit(note, 5.8, COL_W), anchor="middle", fill=MUTED))
        if formula:
            out += [rich(x + COL_W / 2, 90.5 + 8.6 * n, s, size=fit(s, 6.4, COL_W + 2.0), anchor="middle")
                    for n, s in enumerate(formula)]
            out += [rich(x + COL_W / 2, 110.5 + 7.4 * n, s, size=fit(s, 5.8, COL_W), anchor="middle", fill=MUTED,
                         style="italic") for n, s in enumerate(imitates)]
    # under the first two columns: what remeshing does
    x0, x1 = col_x(0), col_x(1) + COL_W
    edge, twin = float(A["edge"]), float(A["twin_median_remesh"])
    lines = [("each fragment remeshed on its own,", INK, 6.0), ("isotropic, 3 passes; the nearest", MUTED, 5.8),
             (f"vertex across {twin:.4f} ({twin / edge:.2f} edge)", MUTED, 5.8)]
    for n, (s, color, size) in enumerate(lines):
        out.append(rich((x0 + x1) / 2, 90.5 + 8.0 * n, s, size=fit(s, size, x1 - x0), anchor="middle", fill=color))
    # under the last column: the chain
    x = col_x(7)
    for n, s in enumerate(("open, wear, bend,", "ripple, jitter;", "labels and pairs", "taken before")):
        out.append(rich(x + COL_W / 2, 90.5 + 8.0 * n, s, size=6.0, anchor="middle", fill=INK if n < 2 else MUTED))
    # arrows between the columns
    for i in range(1, 8):
        xa = col_x(i) - COL_GAP + 0.6
        out.append(f'<path d="M{xa:.2f},{44.0:.2f} l{COL_GAP - 1.2:.2f},2.6 l{-(COL_GAP - 1.2):.2f},2.6 z" '
                   f'fill="#bdbdbd"/>')
    # the random field, under the perturbations; the colour scale, under the remeshing notes
    y = 129.5
    s = (r"$φ$: a smooth random field of unit variance, $φ(\b{x})=(2/K)^{1/2}∑_{k=1}^{K}\cos(\b{ω}_k^{⊤}\b{x}+β_k)$, "
         r"$\b{ω}_k∼\c{N}(\b{0},ℓ^{-2}\b{I})$, $β_k∼\c{U}[0,2π)$: correlated over the length $ℓ$")
    out.append(rich((col_x(2) + col_x(7) + COL_W) / 2, y, s, size=fit(s, 6.4, col_x(7) + COL_W - col_x(2) - 4.0),
                    anchor="middle"))
    x0, x1 = col_x(0), col_x(1) + COL_W
    out.append(rich((x0 + x1) / 2, 117.0, "colour: how far each vertex moved,", size=5.7, anchor="middle", fill=INK))
    out.append(rich((x0 + x1) / 2, 123.4, "each column on its own scale", size=5.7, anchor="middle", fill=MUTED))
    gx, gw = (x0 + x1) / 2 - 36.0, 72.0
    for k in range(48):
        out.append(rect(gx + k * gw / 48, 126.2, gw / 48 + 0.05, 3.0, hexcolor(ramp([k / 47])[0])))
    out.append(rich(gx - 2.0, 128.8, "0", size=5.2, anchor="end", fill=MUTED))
    out.append(rich(gx + gw + 2.0, 128.8, "largest", size=5.2, fill=MUTED))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Bottom left: cross-sections through the break
# ---------------------------------------------------------------------------------------------------------------
def cut(key, k):
    """The cut through piece k in state `key`: its closed polygons in (u, w)."""
    pts, lens = A[f"sec_{key}_{k}_pts"], A[f"sec_{key}_{k}_len"]
    return np.split(pts, np.cumsum(lens)[:-1]) if len(lens) else []


def crossings(polys, u):
    """The w at which the polygons cross the vertical line at u."""
    out = []
    for q in polys:
        a, b = q, np.roll(q, -1, axis=0)
        hit = (a[:, 0] - u) * (b[:, 0] - u) < 0
        t = (u - a[hit, 0]) / (b[hit, 0] - a[hit, 0])
        out += list(a[hit, 1] + t * (b[hit, 1] - a[hit, 1]))
    return np.array(out)


def gap_range(key, half_u):
    """The smallest and largest distance between the two outlines across the window (the crossings nearest w = 0)."""
    gaps = []
    for u in np.linspace(-0.9 * half_u, 0.9 * half_u, 60) + 1.234e-7:      # off the vertices
        w0, w1 = crossings(cut(key, 0), u), crossings(cut(key, 1), u)
        w0, w1 = w0[np.abs(w0) < 0.05], w1[np.abs(w1) < 0.05]
        if len(w0) and len(w1):
            gaps.append(w0[np.argmin(np.abs(w0))] - w1[np.argmin(np.abs(w1))])
    return min(gaps), max(gaps)


def section_panel(x, y, w, key, title, note, half_u, wh, clip_id, ghost=None):
    """One cut: title, the window (both pieces filled, outlines, dots where the cut crosses an edge), a note."""
    out = [rich(x + w / 2, y + 7.0, title, size=6.4, anchor="middle", weight="bold")]
    wy0 = y + 10.0
    scale = w / (2 * half_u)
    cx, cy = x + w / 2, wy0 + wh / 2

    def xy(p):
        return cx + scale * p[0], cy - scale * p[1]

    out.append(f'<clipPath id="{clip_id}"><rect x="{x:.2f}" y="{wy0:.2f}" width="{w:.2f}" height="{wh:.2f}"/>'
               f'</clipPath>')
    out.append(rect(x, wy0, w, wh, "#ffffff"))
    fills, lines, dots = [], [], []
    fill_hex = ("#9dbfe6", "#f6c08a")
    for k in range(2):
        polys = cut(key, k)
        d = "".join("M" + "L".join(f"{a:.2f},{b:.2f}" for a, b in map(xy, q)) + "Z" for q in polys)
        fills.append(f'<path d="{d}" fill="{fill_hex[k]}" fill-opacity="0.55" fill-rule="evenodd" stroke="none"/>')
        lines.append(f'<path d="{d}" fill="none" stroke="{PIECE_LINE[k]}" stroke-width="0.7" '
                     f'stroke-linejoin="round"/>')
        pts = np.concatenate(polys) if polys else np.zeros((0, 2))
        inside = (np.abs(pts[:, 0]) < half_u * 1.02) & (np.abs(pts[:, 1]) < (wh / 2 / scale) * 1.05)
        r = 0.95 if k == 0 else 0.55
        dots += [dot(*xy(p), r, PIECE_LINE[k], "none", 0) for p in pts[inside]]
    before = []
    if ghost:                                          # the outlines before the perturbations, dashed
        for k in range(2):
            d = "".join("M" + "L".join(f"{a:.2f},{b:.2f}" for a, b in map(xy, q)) + "Z" for q in cut(ghost, k))
            before.append(f'<path d="{d}" fill="none" stroke="#7a7a86" stroke-width="0.45" '
                          f'stroke-dasharray="1.3,0.9"/>')
    out.append(f'<g clip-path="url(#{clip_id})">' + "".join(fills + before + lines + dots) + "</g>")
    out.append(rect(x, wy0, w, wh, "none", "#b8b8c2", 0.4))
    out.append(rich(x + w / 2, wy0 + wh + 7.0, note, size=fit(note, 5.7, w), anchor="middle", fill=MUTED))
    # scale bar of 0.01
    bar = 0.01 * scale
    out.append(line(x + w - 3.5 - bar, wy0 + wh - 2.6, x + w - 3.5, wy0 + wh - 2.6, INK, 0.5))
    out.append(rich(x + w - 3.5 - bar / 2, wy0 + wh - 4.0, "0.01", size=4.6, anchor="middle", fill=INK))
    return out


def sections_box(x0, y0, w, h):
    out = framed(x0, y0, w, h, "Across the break", "a cut through both fragments (blue and orange); "
                                                     "dots: where the cut crosses an edge")
    gap, inner = 6.0, w - 12.0
    pw = (inner - 2 * gap) / 3
    half = 0.03                                        # the half-width of a window, in world units
    wh = 46.0
    lo, hi = gap_range("all", half)
    lo_s, hi_s = gap_range("scan", half)
    med = float(A["scan_gap_median"])
    row1 = [("stored", "Stored", "one surface, every vertex shared", None),
            ("remesh", "Remeshed", "two meshes on one surface", None),
            ("all", "Augmented", f"{max(lo, 0):.3f}–{hi:.3f} apart here; dashed: before", "remesh")]
    for n, (key, title, note, ghost) in enumerate(row1):
        out += section_panel(x0 + 6.0 + n * (pw + gap), y0 + 15.0, pw, key, title, note, half, wh, f"cut{n}", ghost)
    y2 = y0 + 15.0 + wh + 22.0
    out += section_panel(x0 + 6.0, y2, 2 * pw + gap, "all", "Augmented, the whole break, at half the scale",
                         "the gap varies along the break; dashed: before", half * (2 * pw + gap) / pw,
                         wh, "cut3", "remesh")
    out += section_panel(x0 + 6.0 + 2 * (pw + gap), y2, pw, "scan", "A scanned break, remeshed",
                         f"{max(lo_s, 0):.4f}–{hi_s:.4f} apart here, {med:.4f} median", half, wh, "cut4")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Bottom right: training
# ---------------------------------------------------------------------------------------------------------------
def training_box(x0, y0, w, h):
    out = framed(x0, y0, w, h, "In training")
    # every step: 80 of 128 scenes augmented, 48 as stored
    bx, by, bw = x0 + 6.0, y0 + 22.0, w - 12.0
    cell = bw / 128
    for k in range(128):
        color = "#fc8d59" if k < 80 else "#c9cbd3"
        out.append(rect(bx + k * cell, by, cell + 0.02, 5.5, color))
    out.append(rect(bx, by, bw, 5.5, "none", "#8a8a8a", 0.35))
    out.append(rich(bx, by - 2.0, "one optimizer step: 128 objects", size=5.9, fill=MUTED))
    out.append(rich(bx, by + 13.0, "80 remeshed and perturbed", size=6.0, fill="#c4541d"))
    out.append(rich(bx + bw, by + 13.0, "48 as stored", size=6.0, anchor="end", fill="#6b6b78"))
    out.append(rich(bx, by + 21.5, "validation: every object remeshed and perturbed", size=5.8, fill=MUTED))
    # the consistency term
    cy = y0 + 56.0
    out.append(rich(x0 + 6.0, cy, "Consistency with the stored scene", size=6.6, weight="bold"))
    out.append(rich(x0 + 6.0, cy + 8.0, r"$π(v)$: the stored vertex nearest to $v$ before $v$ moved", size=5.8,
                    fill=MUTED))
    v_s, f_s, m_s = A[f"stored_v{PIECE}"], A[f"stored_f{PIECE}"], A[f"stored_m{PIECE}"]
    v_a, f_a, m_a = A[f"all_v{PIECE}"], A[f"remesh_f{PIECE}"], A[f"remesh_m{PIECE}"]
    top, bottom = cy + 12.0, cy + 48.0
    vs = break_view(v_s, f_s, m_s, (x0 + 6.0, top, x0 + 62.0, bottom))
    va = break_view(v_s, f_s, m_s, (x0 + 76.0, top, x0 + 132.0, bottom))
    out += painter(polygons(vs, v_s, f_s, np.where(m_s[f_s].mean(1)[:, None] > 0.5, rgb_of(YELLOW)[None], GREY[None]),
                            wire=None, ambient=0.55))
    out += painter(polygons(va, v_a, f_a, ramp(A[f"all_d{PIECE}"][f_a].mean(1) / float(A["max_all"])), wire=None,
                            ambient=0.62))
    # a break vertex of the augmented piece and the stored vertex it came from
    rv = A[f"remesh_v{PIECE}"]
    idx = np.flatnonzero(m_a)
    pick = idx[np.argmin(np.linalg.norm(rv[idx] - rv[idx].mean(0), axis=1))]
    src = int(np.argmin(np.linalg.norm(v_s - rv[pick], axis=1)))
    (ax, ay), (sx, sy) = va.xy(v_a[pick]), vs.xy(v_s[src])
    out.append(line(sx, sy, ax, ay, "#4a4a55", 0.5, ' stroke-dasharray="1.4,1.0"'))
    out.append(dot(ax, ay, 1.3, RED, "#ffffff", 0.35))
    out.append(dot(sx, sy, 1.3, RED, "#ffffff", 0.35))
    out.append(rect(sx - 14.2, sy - 4.0, 12.4, 7.4, "#ffffff", "none", 0, 1.2, ' fill-opacity="0.85"'))
    out.append(rich(sx - 2.5, sy + 1.8, r"$π(v)$", size=6.0, anchor="end", fill=RED))
    out.append(rect(ax + 1.6, ay - 8.6, 5.2, 6.2, "#ffffff", "none", 0, 1.2, ' fill-opacity="0.85"'))
    out.append(rich(ax + 2.6, ay - 3.6, r"$v$", size=6.4, fill=RED))
    out.append(rich((x0 + 34.0), bottom + 6.5, "as stored, no gradient", size=5.6, anchor="middle", fill=MUTED))
    out.append(rich((x0 + 104.0), bottom + 6.5, "augmented", size=5.6, anchor="middle", fill=MUTED))
    # descriptors and the term
    zx, z1, z2 = x0 + 152.0, cy + 15.0, cy + 37.0
    out.append(chip(zx, z1, [0.3, 0.8, 0.5, 0.9, 0.2], cell=2.0))
    out.append(chip(zx, z2, [0.35, 0.7, 0.55, 0.85, 0.3], cell=2.0))
    out.append(rich(zx + 6.5, z1 + 2.0, r"$\b{z}^{\r{st}}_{π(v)}$", size=6.0, fill=ORANGE))
    out.append(rich(zx + 6.5, z2 + 2.0, r"$\b{z}_v$", size=6.0, fill=ORANGE))
    out.append(arrow(x0 + 58.0, top + 2.5, zx - 6.5, z1, "#9a9a9a", 0.45, 1.6, 0.7))
    out.append(arrow(x0 + 132.0, (top + bottom) / 2 + 4.0, zx - 6.5, z2, "#9a9a9a", 0.45, 1.6, 0.7))
    out.append(line(zx, z1 + 2.2, zx, z2 - 2.2, "#9a9a9a", 0.45))
    out.append(rich(zx + 2.5, (z1 + z2) / 2 + 2.0, "1 − cos", size=5.6, fill=MUTED))
    out += text_lines(x0 + 6.0, bottom + 18.0, [
        (r"$\c{L}_{\r{cons}}=\r{mean}_{v∈\c{B}}(1−\cos(\b{z}_v,\r{sg}[\b{z}^{\r{st}}_{π(v)}]))$", INK, MATH),
        (r"weight 0.5; $\c{B}$: up to 1,024 break vertices per pass", MUTED, SMALL),
        (r"break labels from the stored fragment; pairs $\c{P}$ before moving", MUTED, SMALL)],
        w - 12.0, 8.6)
    return out


def main(path):
    top = 137.0
    body = steps_band() + sections_box(0.0, top, 352.0, H - top) + training_box(358.0, top, W - 358.0, H - top)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}" '
           f'style="font-kerning:none;font-variant-ligatures:none">\n' + "\n".join(body) + "\n</svg>\n")
    with open(path, "w") as f:
        f.write(svg)
    paths = path.replace(".svg", "_paths.svg")
    with open(paths, "w") as f:
        f.write(outline(svg))
    print("wrote", path, f"{len(svg) / 1e3:.0f} kB, and", os.path.basename(paths))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "augment.svg"))
