"""The overview figure of EquiMatch (Fig. 2, a landscape page) as SVG, from overview_data.npz
(prepare_overview_data.py).

Top row: real outputs of the released model on a scanned ceramic bottle in four pieces (fractura_real,
narrow_bottle4): the input, the predicted break with the tokens, the descriptors with their matches, and the
reassembly. The attention lines are illustrative (drawn from descriptor similarity); everything else is real.
Then the order of the layers, and five panels in three columns: (A) vector features and why the network is
equivariant, (B) an intra layer, (C) a cross layer, (D) the training losses, (E) the geometric stage in four
steps. The canvas is wide, for a page turned sideways (sidewaysfigure in LaTeX).

usage: python make_overview.py [out.svg]      (default: ../overview.svg)
Writes the SVG with real text (to edit), and next to it <name>_paths.svg with the text as outlines, which
svg2pdf.js turns into the PDF for LaTeX (no fonts to embed). build.sh runs both steps.
needs: numpy, fontTools; the Latin Modern fonts of TeX Live.
"""
import colorsys
import os
import sys

import numpy as np

from meshsvg import View, ZBuffer, euler, farthest, hexcolor, painter, polygons, rgb_of, rotation
from svgtext import outline, rich, width

HERE = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(HERE, "overview_data.npz"))
W, H = 540.0, 286.0

INK, MUTED = "#1a1a1a", "#666666"
GREY, WIRE = rgb_of("#dedede"), "#828282"
YELLOW, RED, GREEN = "#f2bf27", "#d42a3c", "#1f9a4c"
BLUE, ORANGE, PURPLE = "#2160c4", "#e07b00", "#7a3db8"
SLATE, BROWN = "#4b5563", "#8a5a00"
TINT = {"vec": ("#f2f3f5", SLATE), "intra": ("#edf3fc", BLUE), "cross": ("#fdeff1", RED),
        "train": ("#fbf5e8", BROWN), "geo": ("#ebf7ef", GREEN), "head": ("#fdf5d8", "#b8890b"),
        "plain": ("#f3f3f3", "#8f8f8f")}
SMALL, TEXT, TITLE, MATH = 6.4, 6.8, 7.6, 7.0          # font sizes in pt

PIECES = int(D["pieces"])
V = [D[f"v{k}"].astype(float) for k in range(PIECES)]
F = [D[f"f{k}"] for k in range(PIECES)]
BREAK = [D[f"face_prob{k}"] > 0.5 for k in range(PIECES)]
TRUE_BREAK = [D[f"face_truth{k}"] > 0.5 for k in range(PIECES)]
TOK_XYZ, TOK_PIECE = D["token_xyz"].astype(float), D["token_piece"]
GHOST = rgb_of("#ebebeb")


def quat(index, seed=1):
    """The index-th random rotation of the contact sheet that the views were chosen from."""
    rng = np.random.default_rng(seed)
    for _ in range(index + 1):
        q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def descriptor_color(pc):
    """A colour for descriptor principal components: hue from the first two, so similar z, similar colour."""
    out = []
    for a, b, c in np.atleast_2d(pc):
        hue = (np.arctan2(b, a) / (2 * np.pi)) % 1.0
        sat = float(np.clip(0.45 + 0.55 * np.hypot(a, b), 0, 0.95))
        val = float(np.clip(0.80 + 0.12 * c, 0, 1))
        out.append(colorsys.hsv_to_rgb(hue, sat, val))
    return np.array(out)


def fit(s, size, room, least=5.9):
    """The largest font size up to `size` at which `s` fits in `room` pt."""
    while width(s, size) > room and size > least:
        size -= 0.1
    return size


# ---------------------------------------------------------------------------------------------------------------
# Small drawing helpers (all coordinates in pt, y down)
# ---------------------------------------------------------------------------------------------------------------
def dot(x, y, r, fill, stroke="#ffffff", sw=0.3, extra=""):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>'


def line(x1, y1, x2, y2, color, w=0.4, extra=""):
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" '
            f'stroke-width="{w}" stroke-linecap="round"{extra}/>')


def rect(x, y, w, h, fill, stroke="none", sw=0.5, rx=0.0, extra=""):
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"{extra}/>')


def head(x, y, dx, dy, color, length=2.2, half=0.95, opacity=1.0):
    """A filled arrowhead with its tip at (x, y), pointing along (dx, dy)."""
    n = np.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    bx, by = x - ux * length, y - uy * length
    pts = f"{x:.2f},{y:.2f} {bx - uy * half:.2f},{by + ux * half:.2f} {bx + uy * half:.2f},{by - ux * half:.2f}"
    op = f' fill-opacity="{opacity:.2f}"' if opacity < 1 else ""
    return f'<polygon points="{pts}" fill="{color}"{op}/>'


def arrow(x1, y1, x2, y2, color, w=0.5, length=2.2, half=0.95, opacity=1.0, dash=None):
    """A straight arrow from (x1, y1) to the tip (x2, y2)."""
    n = np.hypot(x2 - x1, y2 - y1)
    ex, ey = x2 - (x2 - x1) / n * length * 0.8, y2 - (y2 - y1) / n * length * 0.8
    extra = (f' stroke-opacity="{opacity:.2f}"' if opacity < 1 else "") + \
            (f' stroke-dasharray="{dash}"' if dash else "")
    return line(x1, y1, ex, ey, color, w, extra) + head(x2, y2, x2 - x1, y2 - y1, color, length, half, opacity)


def curved_arrow(x1, y1, x2, y2, bend, color, w=0.5, length=2.2, half=0.95, opacity=1.0):
    """A quadratic arrow bent sideways by `bend` times its length."""
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    cx, cy = mx - (y2 - y1) * bend, my + (x2 - x1) * bend
    tx, ty = x2 - cx, y2 - cy
    n = np.hypot(tx, ty)
    ex, ey = x2 - tx / n * length * 0.8, y2 - ty / n * length * 0.8
    op = f' stroke-opacity="{opacity:.2f}"' if opacity < 1 else ""
    return (f'<path d="M{x1:.2f},{y1:.2f} Q{cx:.2f},{cy:.2f} {ex:.2f},{ey:.2f}" fill="none" stroke="{color}" '
            f'stroke-width="{w}" stroke-linecap="round"{op}/>' + head(x2, y2, tx, ty, color, length, half, opacity))


def chip(x, y, values, cell=2.1, color=ORANGE):
    """A small vector of invariant numbers: a row of cells shaded by value, centred at (x, y)."""
    n = len(values)
    w, h = cell * n, cell
    out = [rect(x - w / 2 - 0.25, y - h / 2 - 0.25, w + 0.5, h + 0.5, "#ffffff", color, 0.35, 0.4)]
    base = rgb_of(color)
    for i, v in enumerate(values):
        out.append(rect(x - w / 2 + i * cell, y - h / 2, cell, cell, hexcolor(1 - (1 - base) * (0.2 + 0.8 * v)),
                        "#ffffff", 0.2))
    return "".join(out)


def matrix(x, y, n=4, cell=2.0, color=ORANGE, seed=0):
    """A small n x n matrix of invariant numbers, centred at (x, y)."""
    values = np.random.default_rng(seed).uniform(0.05, 1.0, (n, n))
    out = [rect(x - n * cell / 2 - 0.3, y - n * cell / 2 - 0.3, n * cell + 0.6, n * cell + 0.6, "#ffffff", color,
                0.4, 0.4)]
    base = rgb_of(color)
    for i in range(n):
        for j in range(n):
            out.append(rect(x - n * cell / 2 + j * cell, y - n * cell / 2 + i * cell, cell, cell,
                            hexcolor(1 - (1 - base) * (0.2 + 0.8 * values[i, j])), "#ffffff", 0.2))
    return "".join(out)


def bundle(x, y, dirs, length, color=BLUE, w=0.5):
    """Arrows from (x, y) along the 2D directions dirs (rows), scaled by length."""
    return "".join(arrow(x, y, x + d[0] * length, y + d[1] * length, color, w, 1.7, 0.75) for d in dirs)


def screen_dirs(vectors, rot):
    """3D vectors seen by a camera rotation, as unit 2D directions in SVG coordinates (y down)."""
    d = (np.asarray(vectors, float) @ rot.T)[:, :2] * np.array([1, -1])
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def badge(cx, cy, letter, color, r=4.1):
    return (dot(cx, cy, r, color, "none", 0) +
            rich(cx, cy + 2.15, letter, size=5.9, anchor="middle", fill="#ffffff", weight="bold"))


def panel(x, y, w, h, kind, letter, title, sub):
    """A framed panel with a lettered title."""
    fill, stroke = TINT[kind]
    return [rect(x, y, w, h, fill, stroke, 0.6, 3.0), badge(x + 8.6, y + 8.6, letter, stroke),
            rich(x + 15.6, y + 11.2, title, size=TITLE, weight="bold", fill=stroke),
            rich(x + 15.6 + width(title, TITLE, "bold") + 3.5, y + 11.2, sub, size=SMALL, fill=MUTED)]


def step(x, y, n, text, color):
    """A numbered step label: a filled circle with the number, then the text."""
    return (dot(x + 3.0, y - 2.3, 3.1, color, "none", 0) +
            rich(x + 3.0, y - 0.05, str(n), size=5.7, anchor="middle", fill="#ffffff", weight="bold") +
            rich(x + 8.4, y, text, size=TEXT, weight="bold", fill=INK))


def fitted_view(rot, points, box, max_scale=1e9):
    """A view with rotation rot that fits the points into box = (x0, y0, x1, y1), centred."""
    cam = np.asarray(points, float) @ rot.T
    lo, hi = cam[:, :2].min(0), cam[:, :2].max(0)
    scale = min((box[2] - box[0]) / (hi[0] - lo[0]), (box[3] - box[1]) / (hi[1] - lo[1]), max_scale)
    mid = (lo + hi) / 2
    centre = mid[0] * rot[0] + mid[1] * rot[1]               # the point that lands in the middle of the box
    return View(rot, scale, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, centre)


def visible(view, k, points, tol=0.02, verts=None):
    return ZBuffer(view, V[k] if verts is None else verts, F[k]).visible(view, points, tol)


def visible_tokens(view, k, count):
    idx = np.flatnonzero(TOK_PIECE == k)
    vis = idx[visible(view, k, TOK_XYZ[idx])]
    return vis[farthest(TOK_XYZ[vis], count)] if len(vis) else vis


def mesh(view, k, rgb, wire=WIRE, wire_width=0.13, ambient=0.5, verts=None):
    return painter(polygons(view, V[k] if verts is None else verts, F[k], rgb, wire=wire, wire_width=wire_width,
                            ambient=ambient))


def break_colors(k, base=GREY, brk=YELLOW, truth=False):
    mask = TRUE_BREAK[k] if truth else BREAK[k]
    return np.where(mask[:, None], rgb_of(brk)[None], np.asarray(base, float)[None])


# ---------------------------------------------------------------------------------------------------------------
# Top row: the same scattered pieces, in a row per cell, then the reassembly
# ---------------------------------------------------------------------------------------------------------------
CELL_W, CELL_GAP, CELL_TOP, CELL_H = 120.0, 20.0, 20.0, 44.0
SCALE = 44.0                                        # pt per unit (the object's largest side is 1)
ROTATION = {1: quat(6), 3: quat(6), 0: quat(13), 2: quat(1)}
ORDER = (3, 1, 0, 2)                                # left to right in each cell
RAISE = {3: 0.0, 1: 0.0, 0: 3.0, 2: -9.0}           # vertical nudges (pt, down positive)


def cell_x(i):
    return i * (CELL_W + CELL_GAP)


def _row_positions():
    """Where each piece's centroid lands in a cell (relative to its top-left corner), pieces side by side."""
    boxes = {}
    for k in ORDER:
        cam = (V[k] - V[k].mean(0)) @ ROTATION[k].T * SCALE
        boxes[k] = (cam[:, 0].min(), cam[:, 0].max(), cam[:, 1].min(), cam[:, 1].max())
    total = sum(b[1] - b[0] for b in boxes.values())
    gap = (CELL_W - total) / (len(ORDER) + 1)
    pos, x = {}, gap
    for k in ORDER:
        x0, x1, y0, y1 = boxes[k]
        pos[k] = (x - x0, CELL_H / 2 + (y0 + y1) / 2 + RAISE[k])
        x += (x1 - x0) + gap
    return pos


POSITION = _row_positions()


def piece_view(k, i):
    cx, cy = POSITION[k]
    return View(ROTATION[k], SCALE, cell_x(i) + cx, CELL_TOP + cy, V[k].mean(0))


def storyboard():
    out = []
    titles = [("Input fragments", "meshes in unknown poses"),
              ("Break and tokens", "with cross attention"),
              ("Descriptors and matches", r"colour shows $\b{z}_v$"),
              ("Reassembly", r"poses $T_f$ from geometry")]
    for i, (title, sub) in enumerate(titles):
        x = cell_x(i) + CELL_W / 2
        out.append(rich(x, 7.6, title, size=TITLE, anchor="middle", weight="bold"))
        out.append(rich(x, 15.6, sub, size=SMALL, anchor="middle", fill=MUTED))
    for i in range(3):
        x0, y0 = cell_x(i) + CELL_W + 5.0, CELL_TOP + CELL_H / 2
        out.append(f'<path d="M{x0:.2f},{y0 - 3.6:.2f} l{CELL_GAP - 10:.2f},3.6 l{-(CELL_GAP - 10):.2f},3.6 z" '
                   f'fill="#bdbdbd"/>')
    for k in range(PIECES):                                  # 1: the input
        out += mesh(piece_view(k, 0), k, GREY)
    views = {k: piece_view(k, 1) for k in range(PIECES)}     # 2: predicted break, tokens, attention
    for k in range(PIECES):
        out += mesh(views[k], k, break_colors(k))
    shown = {k: visible_tokens(views[k], k, n) for k, n in zip(range(PIECES), (7, 14, 6, 10))}
    out += attention_lines(views, shown)
    for k in range(PIECES):
        for t in shown[k]:
            out.append(dot(*views[k].xy(TOK_XYZ[t]), 0.9, RED, sw=0.25))
    views = {k: piece_view(k, 2) for k in range(PIECES)}     # 3: descriptors on the break, matches
    for k in range(PIECES):
        rgb = np.where(BREAK[k][:, None], descriptor_color(D[f"face_pc{k}"]), GREY[None])
        out += mesh(views[k], k, rgb)
    out += match_lines(views)
    x = cell_x(3)                                            # 4: the reassembly, lying on its side
    out += reassembly(0, 0, 0, box=(x + 4.0, CELL_TOP + 1.0, x + CELL_W - 4.0, CELL_TOP + CELL_H - 1.0),
                      roll=-90.0, yaw=25.0)
    return out


def attention_lines(views, shown):
    """Illustrative: three tokens, each linked to the tokens of other pieces with the most similar descriptor."""
    z = D["token_z"].astype(float)
    centre = views[1].xy(V[1].mean(0))
    out = []
    for k in (3, 0, 2):
        xy = np.array([views[k].xy(TOK_XYZ[t]) for t in shown[k]])
        t = shown[k][int(np.argmin(np.linalg.norm(xy - centre, axis=1)))]      # the token facing piece 1
        others = np.concatenate([shown[j] for j in range(PIECES) if j != k])
        dist = np.linalg.norm(z[others] - z[t], axis=1)
        w = np.exp(-(dist - dist.min()) / 1.2)
        x0, y0 = views[k].xy(TOK_XYZ[t])
        for j in np.argsort(-w)[:4]:
            x1, y1 = views[TOK_PIECE[others[j]]].xy(TOK_XYZ[others[j]])
            out.append(line(x0, y0, x1, y1, RED, w=0.3, extra=f' stroke-opacity="{0.35 + 0.55 * w[j]:.2f}"'))
    return out


def match_lines(views, per_pair=3):
    a, b = D["match_a"].astype(float), D["match_b"].astype(float)
    pa, pb, inl = D["match_piece_a"], D["match_piece_b"], D["match_inlier"]
    ca, cb = descriptor_color(D["match_pc_a"]), descriptor_color(D["match_pc_b"])
    out, dots = [], []
    for i, j in D["tree"]:
        i, j = int(min(i, j)), int(max(i, j))
        sel = np.flatnonzero((pa == i) & (pb == j) & inl)
        vis = sel[visible(views[i], i, a[sel]) & visible(views[j], j, b[sel])]
        for m in vis[farthest(a[vis], per_pair)] if len(vis) else []:
            (x0, y0), (x1, y1) = views[i].xy(a[m]), views[j].xy(b[m])
            out.append(line(x0, y0, x1, y1, GREEN, w=0.42, extra=' stroke-opacity="0.85"'))
            dots += [dot(x0, y0, 0.95, hexcolor(ca[m]), "#333333", 0.25),
                     dot(x1, y1, 0.95, hexcolor(cb[m]), "#333333", 0.25)]
    return out + dots


def assembled_vertices(k, points=None):
    """Piece k (or points of it) in its predicted pose, the assembly moved so that the anchor sits as in the truth."""
    m, o = D["pose_m"].astype(float), D["pose_o"].astype(float)
    a = int(D["root"])
    p = V[k] if points is None else points
    return (p @ m[k].T + o[k] - o[a]) @ m[a]


def reassembly(cx, cy, scale, wire=WIRE, explode=0.0, arrows=False, yaw=25.0, box=None, roll=0.0):
    """The predicted assembly; with explode > 0 the pieces are pushed out from the anchor, and arrows point back.
    With box = (x0, y0, x1, y1) the view is fitted into it instead of using cx, cy and scale."""
    parts = [assembled_vertices(k) for k in range(PIECES)]
    root = int(D["root"])
    shifts = []
    for k in range(PIECES):
        d = parts[k].mean(0) - parts[root].mean(0)
        shifts.append(explode * d / np.linalg.norm(d) if explode and k != root else np.zeros(3))
    rot = euler(yaw, 12, roll)
    moved = np.concatenate([p + s for p, s in zip(parts, shifts)])
    view = View(rot, scale, cx, cy, (moved.max(0) + moved.min(0)) / 2) if box is None else fitted_view(rot, moved, box)
    items, extra = [], []
    for k in range(PIECES):
        rgb = rgb_of("#cfe9d8") if arrows and k == root else GREY
        items += polygons(view, parts[k] + shifts[k], F[k], rgb, wire=wire, wire_width=0.12, ambient=0.55)
        if arrows and k != root:
            (x0, y0), (x1, y1) = view.xy(parts[k].mean(0) + 1.1 * shifts[k]), view.xy(parts[k].mean(0) + 0.2 * shifts[k])
            extra.append(arrow(x0, y0, x1, y1, GREEN, 0.75, 2.3, 1.05))
    if arrows:
        x, y = view.xy(parts[root].mean(0))
        extra.append(rich(x, y + 2.4, r"$a$", size=TEXT, anchor="middle", fill=GREEN))
    return painter(items) + extra


# ---------------------------------------------------------------------------------------------------------------
# The layers in order; the letters point to the panels below
# ---------------------------------------------------------------------------------------------------------------
STRIP_Y, STRIP_H = 69.0, 11.5
COL_X, COL_W = (0.0, 182.0, 364.0), 176.0
ROW_Y, ROW_H = (87.0, 185.0), 92.0
E_H = ROW_Y[1] + ROW_H - ROW_Y[0]


def architecture():
    blocks = [("VN embedding", "plain", "A"), ("6× intra", "intra", "B"), ("break head", "head", None),
              ("context", "plain", None), ("3× (cross, intra)", "cross", "C"), ("readout", "plain", "D"),
              ("geometry, no learning", "geo", "E")]
    letter_kind = {"A": "vec", "B": "intra", "C": "cross", "D": "train", "E": "geo"}
    widths = [width(t, SMALL) + 8.0 + (9.5 if b else 0.0) for t, _, b in blocks]
    gap = (W - sum(widths)) / (len(blocks) - 1)
    out, x = [], 0.0
    for (text, kind, letter), w in zip(blocks, widths):
        fill, stroke = TINT[kind]
        out.append(rect(x, STRIP_Y, w, STRIP_H, fill, stroke, 0.55, 2.0))
        tx = x + 4.0
        if letter:
            out.append(badge(x + 7.6, STRIP_Y + STRIP_H / 2, letter, TINT[letter_kind[letter]][1], 3.5))
            tx += 9.5
        out.append(rich(tx, STRIP_Y + 7.9, text, size=SMALL))
        if x + w < W - 1:
            out.append(arrow(x + w + 2.0, STRIP_Y + STRIP_H / 2, x + w + gap - 2.0, STRIP_Y + STRIP_H / 2, "#9a9a9a",
                             0.5, 1.8, 0.8))
        x += w + gap
    return out


def text_lines(x, y, lines, room, step=8.8):
    """Lines of (text, colour, size), shrunk to fit `room`, one below the other."""
    out = []
    for n, (s, color, size) in enumerate(lines):
        out.append(rich(x, y + step * n, s, size=fit(s, size, room), fill=color))
    return out


# ---------------------------------------------------------------------------------------------------------------
# A: vector features, and why the network is equivariant
# ---------------------------------------------------------------------------------------------------------------
def panel_vectors(x0, y0, w, h):
    out = panel(x0, y0, w, h, "vec", "A", "Vector features", "turn with their fragment")
    k = 0
    rot = ROTATION[k]
    turn = rotation([0.35, 1.0, 0.2], 80)                    # the rotation A applied to the fragment
    c = V[k].mean(0)
    v1 = View(rot, 52.0, x0 + 34.0, y0 + 37.0, c)
    v2 = View(rot @ turn, 52.0, x0 + 122.0, y0 + 37.0, c)
    for view in (v1, v2):
        out += mesh(view, k, break_colors(k))
    idx = np.flatnonzero(TOK_PIECE == k)                     # a confident token on the break, seen in both
    ok = idx[visible(v1, k, TOK_XYZ[idx]) & visible(v2, k, TOK_XYZ[idx])]
    xy1 = v1.xy(TOK_XYZ[ok])
    score = np.abs(xy1[:, 0] - (x0 + 40.0)) + np.abs(xy1[:, 1] - (y0 + 29.0)) + 40.0 * (1.0 - D["token_prob"][ok])
    t = ok[int(np.argmin(score))]
    feats = np.array([[0.05, 1.0, 0.25], [-0.9, 0.45, 0.3], [0.75, 0.55, -0.35]]) @ rot   # rows of X (object frame)
    for view in (v1, v2):
        x, y = view.xy(TOK_XYZ[t])
        out.append(bundle(x, y, screen_dirs(feats, view.rot), 10.0, BLUE, 0.65))
        out.append(dot(x, y, 1.25, RED, "#ffffff", 0.3))
    (ax, ay), (bx2, by2) = v1.xy(TOK_XYZ[t]), v2.xy(TOK_XYZ[t])
    out.append(rich(ax - 4.5, ay - 7.5, r"$\b{X}_v$", size=TEXT, anchor="end", fill=BLUE))
    out.append(rich(bx2 + 9.0, by2 - 5.0, r"$\b{X}_v\b{A}^{⊤}$", size=TEXT, fill=BLUE))
    out.append(curved_arrow(x0 + 58.0, y0 + 27.0, x0 + 96.0, y0 + 27.0, -0.18, SLATE, 0.7, 2.3, 1.05))
    out.append(rich(x0 + 77.0, y0 + 19.8, r"rotate by $\b{A}$", size=SMALL, anchor="middle", fill=SLATE))
    z = D["token_z"].astype(float)
    lo, hi = np.percentile(z[:, :8], 5, axis=0), np.percentile(z[:, :8], 95, axis=0)
    vals = np.clip((z[t, :8] - lo) / (hi - lo), 0, 1)
    p = float(D["token_prob"][t])
    for cx in (x0 + 34.0, x0 + 122.0):
        out.append(chip(cx - 5.0, y0 + 56.0, vals, cell=2.0))
        out.append(rich(cx - 15.5, y0 + 58.2, r"$\b{z}_v$", size=SMALL, anchor="end", fill=ORANGE))
        out.append(rich(cx + 5.6, y0 + 58.2, rf"$p_v={p:.2f}$", size=SMALL, fill=ORANGE))
    out.append(rich(x0 + 80.0, y0 + 58.6, "=", size=9.0, anchor="middle", fill=ORANGE))
    out.append(rich(x0 + 80.0, y0 + 65.2, "unchanged", size=SMALL - 0.4, anchor="middle", fill=ORANGE))
    out += text_lines(x0 + 6.0, y0 + 72.5, [
        (r"Layers: $\b{X}↦\b{W}\b{X}$ (no bias), VN-LeakyReLU, VN-LayerNorm", INK, SMALL),
        (r"$\r{inv}(\b{X})=[⟨\b{X}_c,\b{U}_i⟩,‖\b{X}_c‖]$ with $\b{U}=\b{W}_u\b{X}$ ignores $\b{A}$", INK, SMALL),
        (r"First layer: $\b{x}_v,\b{n}_v$ to $C$ channels, a gain from $\log r_f$", MUTED, SMALL)], w - 12.0, 7.9)
    return out


# ---------------------------------------------------------------------------------------------------------------
# B: an intra layer on the one-ring of a vertex
# ---------------------------------------------------------------------------------------------------------------
def one_ring():
    rng = np.random.default_rng(4)
    a_in = np.radians(np.arange(6) * 60 + 15 + rng.uniform(-7, 7, 6))
    r_in = 1 + rng.uniform(-0.07, 0.07, 6)
    a_out = np.radians(np.arange(12) * 30 + rng.uniform(-5, 5, 12))
    r_out = 1.72 + rng.uniform(-0.07, 0.07, 12)
    pts = np.array([[0.0, 0.0]] + [[r * np.cos(a), r * np.sin(a)] for r, a in zip(r_in, a_in)] +
                   [[r * np.cos(a), r * np.sin(a)] for r, a in zip(r_out, a_out)])
    z = -0.16 * (pts ** 2).sum(1) + rng.uniform(-0.03, 0.03, len(pts))
    inner = [(0, 1 + i, 1 + (i + 1) % 6) for i in range(6)]
    outer = []
    for i in range(6):
        a, b = 1 + i, 1 + (i + 1) % 6
        o0, o1, o2 = 7 + 2 * i, 7 + 2 * i + 1, 7 + (2 * i + 2) % 12
        outer += [(a, o0, o1), (a, o1, b), (b, o1, o2)]
    return np.column_stack([pts, z]), np.array(inner), np.array(outer)


def panel_intra(x0, y0, w, h):
    out = panel(x0, y0, w, h, "intra", "B", "Intra layer", "attention along mesh edges")
    verts, inner, outer = one_ring()
    view = View(rotation([1, 0, 0], -52) @ rotation([0, 0, 1], -12), 21.0, x0 + 46.0, y0 + 43.0, np.zeros(3))
    u = 1                                        # the neighbour u of the edge e = (u -> v)
    e_faces = [n for n, f in enumerate(inner) if u in f]
    items = polygons(view, verts, outer, np.minimum(GREY * 1.03, 1), wire="#adadad", wire_width=0.18, ambient=0.62)
    items = [(d, s.replace("<polygon", '<polygon opacity="0.5"')) for d, s in items]
    tint = np.array([rgb_of("#e4d8f6") if n in e_faces else GREY for n in range(len(inner))])
    items += polygons(view, verts, inner, tint, wire="#8a8a8a", wire_width=0.25, ambient=0.62)
    out += painter(items)
    xy = view.xy(verts)
    vx, vy = xy[0]
    ux, uy = xy[u]
    out.append(line(vx, vy, ux, uy, PURPLE, 0.85))
    alpha = np.array([0.20, 0.10, 0.07, 0.33, 0.06, 0.24])           # attention weights, one per edge into v
    for i in range(6):
        x1, y1 = xy[1 + i]
        dx, dy = vx - x1, vy - y1
        n = np.hypot(dx, dy)
        out.append(curved_arrow(x1 + dx / n * 2.0, y1 + dy / n * 2.0, vx - dx / n * 3.2, vy - dy / n * 3.2, 0.17, RED,
                                w=0.3 + 2.4 * alpha[i], length=2.1, half=0.85 + 1.0 * alpha[i], opacity=0.85))
    x1, y1 = xy[1 + int(np.argmax(alpha))]
    dx, dy = vx - x1, vy - y1
    out.append(rich((x1 + vx) / 2 - dy * 0.3, (y1 + vy) / 2 + dx * 0.3 + 2.6, r"$α_e$", size=TEXT, anchor="middle",
                    fill=RED))
    dv = np.array([[-0.95, -0.32], [-0.5, -0.87], [0.08, -1.0]])
    du = np.array([[0.95, -0.3], [0.62, -0.78], [0.99, 0.15]])
    out.append(bundle(vx, vy, dv / np.linalg.norm(dv, axis=1, keepdims=True), 10.0, BLUE, 0.6))
    out.append(bundle(ux, uy, du / np.linalg.norm(du, axis=1, keepdims=True), 6.5, BLUE, 0.5))
    out.append(dot(vx, vy, 1.35, INK, "#ffffff", 0.35))
    for i in range(6):
        out.append(dot(*xy[1 + i], 0.85, "#4a4a4a", "#ffffff", 0.3))
    out.append(rich(vx - 2.0, vy + 7.2, r"$v$", size=TEXT, anchor="end"))
    out.append(rich(ux + 0.5, uy + 7.2, r"$u$", size=TEXT))
    out.append(rich(vx - 10.0, vy - 8.6, r"$\b{X}_v∈ℝ^{C×3}$", size=SMALL, anchor="end", fill=BLUE))
    # the edge features of e, in a callout: the normals of its two faces and the edge vector from v to u
    cx0, cy0, cw, ch = x0 + w - 58.0, y0 + 15.0, 53.0, 45.0
    mx, my = (vx + ux) / 2, (vy + uy) / 2
    out.append(line(mx, my, cx0 + 8.0, cy0 + ch, PURPLE, 0.4, ' stroke-dasharray="1.2,0.8"'))
    out.append(rect(cx0, cy0, cw, ch, "#ffffff", PURPLE, 0.45, 2.0))
    ex, ey0, ey1 = cx0 + 26.5, cy0 + 31.0, cy0 + 11.0            # the edge, from v (bottom) to u (top)
    left, right = (cx0 + 12.5, cy0 + 23.5), (cx0 + 40.5, cy0 + 18.5)
    for apex, fill in ((left, "#e4d8f6"), (right, "#d9caf0")):
        out.append(f'<polygon points="{ex:.2f},{ey0:.2f} {ex:.2f},{ey1:.2f} {apex[0]:.2f},{apex[1]:.2f}" '
                   f'fill="{fill}" stroke="#8a8a8a" stroke-width="0.3"/>')
    out.append(arrow(ex, ey0, ex, ey1 + 0.4, PURPLE, 0.8, 2.3, 1.0))
    out.append(dot(ex, ey0, 0.9, INK, "#ffffff", 0.25))
    out.append(dot(ex, ey1, 0.75, "#4a4a4a", "#ffffff", 0.25))
    out.append(rich(ex - 1.5, ey0 + 5.6, r"$v$", size=5.6, anchor="end"))
    out.append(rich(ex - 1.5, ey1 - 1.0, r"$u$", size=5.6, anchor="end"))
    for (px, py), (qx, qy), label, anchor in (
            (((2 * ex + left[0]) / 3, (ey0 + ey1 + left[1]) / 3), (-5.5, -8.0), r"$\b{n}^{(1)}_e$", "end"),
            (((2 * ex + right[0]) / 3, (ey0 + ey1 + right[1]) / 3), (5.5, -8.0), r"$\b{n}^{(2)}_e$", "start")):
        out.append(dot(px, py, 0.6, PURPLE, "none", 0))
        out.append(arrow(px, py, px + qx, py + qy, PURPLE, 0.6, 1.9, 0.85))
        out.append(rich(px + qx + (-0.6 if anchor == "end" else 0.6), py + qy + 1.2, label, size=SMALL,
                        anchor=anchor, fill=PURPLE))
    out.append(rich(ex + 1.5, (ey0 + ey1) / 2 + 6.0, r"$\bi{δ}_e$", size=SMALL, fill=PURPLE))
    out.append(rich(cx0 + cw / 2, cy0 + ch - 2.8, r"$\b{E}_e=[\b{n}^{(1)}_e,\b{n}^{(2)}_e,\bi{δ}_e]$", size=5.6,
                    anchor="middle", fill=PURPLE))
    out += text_lines(x0 + 6.0, y0 + 71.0, [
        (r"$α_e=\r{softmax}_{e→v}⟨\b{X}^{q}_v,\b{X}^{k}_e⟩$,  $\b{X}^{m}_e=\b{W}_{\r{ms}}\b{X}_u+\b{W}_{\r{me}}\b{E}_e$",
         INK, MATH),
        (r"$\b{X}_v←\b{X}_v+∑_{e→v}α_e\,\b{X}^{m}_e$", INK, MATH),
        ("Less memory: project per vertex, then copy to the edges", MUTED, SMALL)], w - 12.0, 8.4)
    return out


# ---------------------------------------------------------------------------------------------------------------
# C: a cross layer between two pieces that touch
# ---------------------------------------------------------------------------------------------------------------
def panel_cross(x0, y0, w, h):
    out = panel(x0, y0, w, h, "cross", "C", "Cross layer", "attention between fragments, on tokens")
    left, right = 3, 1
    views = {left: View(quat(6) @ rotation([0, 0, 1], 30), 38.0, x0 + 33.0, y0 + 38.0, V[left].mean(0)),
             right: View(quat(12), 33.0, x0 + 142.0, y0 + 37.0, V[right].mean(0))}
    for k, view in views.items():
        out += mesh(view, k, break_colors(k, GHOST, "#f6e2a0"), wire=None, wire_width=0.15, ambient=0.75)
    tl = visible_tokens(views[left], left, 40)
    xs = views[left].xy(TOK_XYZ[tl])
    t = tl[int(np.argmax(xs[:, 0] - 0.3 * np.abs(xs[:, 1] - (y0 + 38))))]
    tr = visible_tokens(views[right], right, 60)
    partner = tr[int(np.argmin(np.linalg.norm(TOK_XYZ[tr] - TOK_XYZ[t], axis=1)))]
    rest = tr[farthest(TOK_XYZ[tr], 12)]
    others = [partner] + [j for j in rest if np.linalg.norm(TOK_XYZ[j] - TOK_XYZ[partner]) > 0.12][:2]
    txy = views[left].xy(TOK_XYZ[t])
    beta = [0.62, 0.23, 0.15]
    rng = np.random.default_rng(2)
    chips = []
    for n, j in enumerate(others):
        jxy = views[right].xy(TOK_XYZ[j])
        out.append(line(*jxy, *txy, RED, w=0.4 + 1.8 * beta[n], extra=' stroke-opacity="0.8"'))
        mx, my = 0.45 * jxy[0] + 0.55 * txy[0], 0.45 * jxy[1] + 0.55 * txy[1]
        chips.append((mx, my))
        out.append(chip(mx, my, rng.uniform(0.1, 1.0, 4), cell=1.9))
    top = min(chips, key=lambda c: c[1])
    out.append(rich(top[0] + 1.0, top[1] - 3.4, r"$\b{k}_j,\b{v}_j$", size=SMALL, anchor="middle", fill=ORANGE))
    out.append(rich((txy[0] + views[right].xy(TOK_XYZ[others[0]])[0]) / 2, txy[1] + 8.2, r"$β_{tj}$", size=SMALL,
                    anchor="middle", fill=RED))
    base = np.array([[0.3, 0.9, 0.2], [-0.8, 0.4, 0.3], [0.5, -0.1, 0.85]])
    for k, j_list in ((left, [t]), (right, others)):
        for j in j_list:
            x, y = views[k].xy(TOK_XYZ[j])
            out.append(bundle(x, y, screen_dirs(base, views[k].rot), 7.5 if k == left else 6.0, BLUE,
                              0.55 if k == left else 0.45))
    for k, j_list in ((left, [t]), (right, others)):
        for j in j_list:
            out.append(dot(*views[k].xy(TOK_XYZ[j]), 1.1, RED, "#ffffff", 0.3))
    out.append(rich(txy[0] - 3.0, txy[1] + 8.0, r"$t$", size=TEXT, anchor="end"))
    jx, jy = views[right].xy(TOK_XYZ[others[0]])
    out.append(rich(jx + 1.5, jy + 7.6, r"$j$", size=TEXT))
    out.append(rich(x0 + 33.0, y0 + 63.5, r"fragment $f$", size=SMALL, anchor="middle", fill=MUTED))
    out.append(rich(x0 + 142.0, y0 + 63.5, r"fragment $f'$", size=SMALL, anchor="middle", fill=MUTED))
    gx, gy = txy[0] - 12.0, y0 + 22.0
    out.append(matrix(gx, gy, 4, 2.0, ORANGE, seed=5))
    out.append(rich(gx + 5.8, gy + 2.2, r"$\b{G}_t=\r{MLP}(\b{c}_t,\b{y}_t)$", size=SMALL, fill=ORANGE))
    out.append(curved_arrow(gx, gy + 5.0, txy[0] - 2.5, txy[1] - 5.5, 0.18, ORANGE, 0.55, 1.9, 0.85))
    out += text_lines(x0 + 6.0, y0 + 71.5, [
        (r"$β_{tj}=\r{softmax}_j⟨\b{q}_t,\b{k}_j⟩,\quad\b{c}_t=∑_jβ_{tj}\b{v}_j$", INK, MATH),
        (r"$\b{X}_t←\b{X}_t+\b{W}_{\r{p}}\b{G}_t\b{X}_t$:  shape crosses, pose does not", INK, MATH),
        (r"$\b{q},\b{k},\b{v}$ linear in $\b{y}=\r{inv}(\b{X})$; one $\b{G}_t$ per token, not per pair", MUTED, SMALL)],
        w - 12.0, 8.4)
    return out


# ---------------------------------------------------------------------------------------------------------------
# D: training
# ---------------------------------------------------------------------------------------------------------------
def panel_training(x0, y0, w, h):
    out = panel(x0, y0, w, h, "train", "D", "Training", "two losses, none on poses")
    i, j = 0, 1                                              # the bottom piece and the body, as assembled
    ci, cj = V[i].mean(0), V[j].mean(0)
    sep = 0.14 * (cj - ci) / np.linalg.norm(cj - ci)
    view = fitted_view(euler(205, 24, 0), np.concatenate([V[i] - sep, V[j] + sep]),
                       (x0 + 50.0, y0 + 15.0, x0 + 100.0, y0 + 66.0))
    a, b = D["true_a"].astype(float), D["true_b"].astype(float)
    sel = np.flatnonzero((D["true_piece_a"] == i) & (D["true_piece_b"] == j))
    ok = sel[visible(view, i, a[sel] - sep, verts=V[i] - sep) & visible(view, j, b[sel] + sep, verts=V[j] + sep)]
    items = []
    for k, shift in ((i, -sep), (j, sep)):
        items += polygons(view, V[k] + shift, F[k], break_colors(k, truth=True), wire=WIRE, wire_width=0.12)
    out += painter(items)
    for m in ok[farthest(a[ok], 10)] if len(ok) else []:
        (xa, ya), (xb, yb) = view.xy(a[m] - sep), view.xy(b[m] + sep)
        out.append(line(xa, ya, xb, yb, GREEN, 0.55))
        out.append(dot(xa, ya, 0.75, GREEN, "#ffffff", 0.2))
        out.append(dot(xb, yb, 0.75, GREEN, "#ffffff", 0.2))
    for n, s in enumerate((r"true pairs $\c{P}$:", r"within $ρ$ when", "assembled")):
        out.append(rich(x0 + 6.0, y0 + 40.0 + 8.4 * n, s, size=SMALL, fill=GREEN))
    cx, cy, r = x0 + 141.0, y0 + 38.0, 16.5          # descriptor space: pairs pulled together, others pushed
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#ffffff" stroke="#9a9a9a" stroke-width="0.5"/>')

    def on_circle(deg, rad=r):
        return cx + rad * np.cos(np.radians(deg)), cy - rad * np.sin(np.radians(deg))

    def arc_arrow(deg0, deg1, color, rad):
        pts = [on_circle(deg0 + (deg1 - deg0) * q / 12, rad) for q in range(13)]
        path = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts[:-1])
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
        return (f'<path d="{path}" fill="none" stroke="{color}" stroke-width="0.6" stroke-linecap="round"/>' +
                head(xb, yb, xb - xa, yb - ya, color, 1.7, 0.75))

    for deg in (70.0, 90.0):
        out.append(arc_arrow(deg - 3.0, deg - 16.0, GREEN, r + 3.0))
        out.append(dot(*on_circle(deg), 1.25, GREEN, "#ffffff", 0.3))
    for deg in (160.0, 235.0, 300.0):
        d = 15.0 if deg < 220.0 else -15.0
        out.append(arc_arrow(deg + 0.4 * d, deg + 1.4 * d, "#8a8a8a", r + 3.0))
        out.append(dot(*on_circle(deg), 1.1, "#8a8a8a", "#ffffff", 0.3))
    ax, ay = on_circle(40.0)
    out.append(dot(ax, ay, 1.6, BROWN, "#ffffff", 0.35))
    out.append(rich(ax + 3.2, ay + 2.0, r"$i$", size=TEXT, fill=BROWN))
    px, py = on_circle(92.0, r + 5.5)
    out.append(rich(px, py - 0.6, r"$\c{P}(i)$", size=SMALL, anchor="middle", fill=GREEN))
    out.append(rich(cx, cy + 2.2, r"$\b{z}/‖\b{z}‖$", size=SMALL, anchor="middle", fill=MUTED))
    out.append(rich(cx, y0 + 66.0, "pull pairs, push others", size=SMALL, anchor="middle", fill=MUTED))
    out += text_lines(x0 + 6.0, y0 + 75.0, [
        (r"$\c{L}_{\r{prox}}$: InfoNCE, positives in $\c{P}$, other anchors negative", INK, MATH),
        (r"$\c{L}_{\r{seg}}$: focal loss of $p_v$ against the true break $b_v$ (yellow)", INK, MATH)], w - 12.0, 8.8)
    return out


# ---------------------------------------------------------------------------------------------------------------
# E: the geometric stage in four steps, one below the other
# ---------------------------------------------------------------------------------------------------------------
def panel_geometry(x0, y0, w, h):
    out = panel(x0, y0, w, h, "geo", "E", "Poses from geometry", "no learning")
    s = "from the descriptors, break probabilities and input coordinates"
    out.append(rich(x0 + 6.0, y0 + 21.0, s, size=fit(s, SMALL, w - 12.0), fill=MUTED))
    a, b = D["match_a"].astype(float), D["match_b"].astype(float)
    pa, pb, inl = D["match_piece_a"], D["match_piece_b"], D["match_inlier"]
    ca, cb = descriptor_color(D["match_pc_a"]), descriptor_color(D["match_pc_b"])
    root = int(D["root"])
    sel = np.flatnonzero((pa == 1) & (pb == 3))
    tx, room, sh = x0 + 74.0, w - 80.0, 40.5            # text column, its width, and the height of one step
    tops = [y0 + 25.0 + sh * n for n in range(4)]
    for n in range(1, 4):
        out.append(line(x0 + 6.0, tops[n] - 1.5, x0 + w - 6.0, tops[n] - 1.5, "#cfe3d6", 0.5))
    # 1: matches between candidates, by descriptor
    y = tops[0]
    out.append(step(x0 + 5.0, y + 8.0, 1, "Matches", GREEN))
    va = View(ROTATION[3], 25.0, x0 + 18.0, y + 25.5, V[3].mean(0))
    vb = View(ROTATION[1], 25.0, x0 + 56.0, y + 24.5, V[1].mean(0))
    out += mesh(va, 3, break_colors(3, GHOST, "#f6e2a0"), wire=None, ambient=0.7)
    out += mesh(vb, 1, break_colors(1, GHOST, "#f6e2a0"), wire=None, ambient=0.7)
    vis = sel[visible(va, 3, b[sel], 0.03) & visible(vb, 1, a[sel], 0.03)]
    dots = []
    for m in vis[farthest(b[vis], 6)]:
        (x1, y1), (x2, y2) = va.xy(b[m]), vb.xy(a[m])
        out.append(line(x1, y1, x2, y2, GREEN, 0.4, ' stroke-opacity="0.85"'))
        dots += [dot(x1, y1, 0.85, hexcolor(cb[m]), "#333333", 0.2), dot(x2, y2, 0.85, hexcolor(ca[m]), "#333333", 0.2)]
    out += dots
    out += text_lines(tx, y + 19.0, [(r"candidates $p_v>0.5$,", MUTED, SMALL),
                                     (r"mutual nearest in $\b{z}$", INK, MATH)], room, 9.4)
    # 2: a rigid fit per pair, RANSAC against the wrong matches; on its inliers the two pieces meet
    y = tops[1]
    out.append(step(x0 + 5.0, y + 8.0, 2, "Pairwise fits", GREEN))
    parts = {k: assembled_vertices(k) for k in (1, 3)}
    pv = fitted_view(euler(115, 10, -90), np.concatenate([parts[1], parts[3]]), (x0 + 6.0, y + 12.0, x0 + 68.0, y + 37.0))
    items = []
    for k, rgb in ((1, GREY), (3, rgb_of("#e9dcc6"))):              # two tints, so the seam shows
        items += polygons(pv, parts[k], F[k], rgb, wire=WIRE, wire_width=0.1, ambient=0.55)
    out += painter(items)
    good = sel[inl[sel]]
    pts = assembled_vertices(1, a[good])                                   # the inliers, on the assembled pair
    keep = visible(pv, 1, pts, 0.03, verts=parts[1])
    for p in pts[keep][farthest(pts[keep], 10)] if keep.any() else []:
        out.append(dot(*pv.xy(p), 0.8, GREEN, "#ffffff", 0.2))
    out += text_lines(tx, y + 19.0, [("RANSAC, then Kabsch:", MUTED, SMALL),
                                     (r"$\min∑‖\b{R}\b{p}+\b{t}−\b{q}‖^2→\b{R}_{ij}$", INK, MATH)], room, 9.4)
    # 3: rotations chained from the anchor along the maximum spanning tree of inlier counts
    y = tops[2]
    out.append(step(x0 + 5.0, y + 8.0, 3, "Rotations", GREEN))
    kids = [int(j) if int(i) == root else int(i) for i, j in D["tree"]]
    pos = {root: (x0 + 14.0, y + 25.0)}
    for n, k in enumerate(kids):
        pos[k] = (x0 + 44.0, y + 15.5 + 9.6 * n)
    pairs = {(int(i), int(j)): int(n) for i, j, _, n in D["pairs"]}
    tree = {(int(min(i, j)), int(max(i, j))) for i, j in D["tree"]}
    for (i, j), n in pairs.items():
        if n < 6:
            continue
        on = (i, j) in tree
        if j == root:
            i, j = j, i
        (x1, y1), (x2, y2) = pos[i], pos[j]
        if on:
            out.append(line(x1, y1, x2, y2, GREEN, 0.9))
            lx = x2 - 9.5
            ly = y1 + (y2 - y1) * (lx - x1) / (x2 - x1)
            out.append(rich(lx, ly - 1.5, str(n), size=5.2, anchor="middle", fill=GREEN))
        else:
            out.append(f'<path d="M{x1 + 4.2:.2f},{y1:.2f} C{x1 + 10:.2f},{y1:.2f} {x2 + 10:.2f},{y2:.2f} '
                       f'{x2 + 4.2:.2f},{y2:.2f}" fill="none" stroke="#9a9a9a" stroke-width="0.45" '
                       f'stroke-dasharray="1.1,0.9"/>')
            out.append(rich(x2 + 12.6, (y1 + y2) / 2 + 1.8, str(n), size=5.2, anchor="middle", fill=MUTED))
    for k, (px, py) in pos.items():
        out.append(dot(px, py, 4.2, "#ffffff", GREEN if k == root else "#9a9a9a", 0.8 if k == root else 0.45))
        out += mesh(View(ROTATION[k], 12.0, px, py, V[k].mean(0)), k, GREY, wire=None, ambient=0.55)
    rx, ry = pos[root]
    out.append(rich(rx - 7.0, ry + 2.3, r"$a$", size=TEXT, anchor="end", fill=GREEN))
    out += text_lines(tx, y + 19.0, [("max. spanning tree:", MUTED, SMALL),
                                     (r"$\b{R}_a=\b{I},\ \b{R}_j=\b{R}_i\b{R}_{ij}^{⊤}$", INK, MATH)], room, 9.4)
    # 4: translations by least squares over the inliers, the anchor fixed
    y = tops[3]
    out.append(step(x0 + 5.0, y + 8.0, 4, "Placement", GREEN))
    out += reassembly(0, 0, 0, wire=None, explode=0.15, arrows=True, box=(x0 + 6.0, y + 11.0, x0 + 68.0, y + 30.5),
                      roll=-90.0, yaw=35.0)
    out += text_lines(tx, y + 19.0, [(r"least squares, $\b{t}_a=\b{0}$,", MUTED, SMALL),
                                     (r"Huber weights $w_m$:", MUTED, SMALL)], room, 8.4)
    s = r"$\min_{\b{t}}∑_m w_m‖\b{R}_f\b{p}_m+\b{t}_f−\b{R}_{f'}\b{q}_m−\b{t}_{f'}‖^2$"
    out.append(rich(x0 + 6.0, y + 38.5, s, size=fit(s, MATH, w - 12.0)))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------------------------------------------
def legend():
    y = H - 2.5

    def sw_break(x):
        return rect(x, y - 4.4, 7.0, 4.7, YELLOW, "#b8890b", 0.3, 0.6), 9.0

    def sw_token(x):
        return dot(x + 1.6, y - 2.0, 1.25, RED, "#ffffff", 0.3), 4.8

    def sw_att(x):
        return line(x, y - 2.0, x + 8.0, y - 2.0, RED, 0.65), 10.0

    def sw_match(x):
        return (line(x + 0.8, y - 2.0, x + 8.2, y - 2.0, GREEN, 0.6) + dot(x + 0.8, y - 2.0, 0.9, GREEN, "#ffffff", 0.25) +
                dot(x + 8.2, y - 2.0, 0.9, GREEN, "#ffffff", 0.25)), 10.8

    def sw_vec(x):
        return arrow(x, y - 0.3, x + 7.5, y - 3.9, BLUE, 0.65, 1.9, 0.85), 9.5

    def sw_inv(x):
        return chip(x + 4.0, y - 2.0, [0.3, 0.9, 0.5, 0.7], cell=1.9), 9.5

    def sw_edge(x):
        return arrow(x, y - 0.3, x + 7.5, y - 3.9, PURPLE, 0.65, 1.9, 0.85), 9.5

    entries = [(sw_break, "break"), (sw_token, "token"), (sw_att, "attention"), (sw_match, "match or true pair"),
               (sw_vec, "vector feature (turns with its fragment)"), (sw_inv, "invariant numbers"),
               (sw_edge, "edge feature")]
    gap = 10.0
    total = sum(f(0)[1] + width(t, SMALL) for f, t in entries) + gap * (len(entries) - 1)
    assert total <= W, total
    x = (W - total) / 2
    items = []
    for f, text in entries:
        svg, w = f(x)
        items += [svg, rich(x + w, y, text, size=SMALL, fill=INK)]
        x += w + width(text, SMALL) + gap
    return items


def main(path):
    body = (storyboard() + architecture() +
            panel_vectors(COL_X[0], ROW_Y[0], COL_W, ROW_H) + panel_intra(COL_X[0], ROW_Y[1], COL_W, ROW_H) +
            panel_cross(COL_X[1], ROW_Y[0], COL_W, ROW_H) + panel_training(COL_X[1], ROW_Y[1], COL_W, ROW_H) +
            panel_geometry(COL_X[2], ROW_Y[0], COL_W, E_H) + legend())
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}" '
           f'style="font-kerning:none;font-variant-ligatures:none">\n' + "\n".join(body) + "\n</svg>\n")
    with open(path, "w") as f:
        f.write(svg)
    paths = path.replace(".svg", "_paths.svg")
    with open(paths, "w") as f:
        f.write(outline(svg))
    print("wrote", path, f"{len(svg) / 1e3:.0f} kB, and", os.path.basename(paths))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "overview.svg"))
