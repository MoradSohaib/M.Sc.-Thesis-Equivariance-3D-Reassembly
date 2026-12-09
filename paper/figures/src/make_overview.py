"""The overview figure of EquiMatch (Fig. 2) as SVG, from overview_data.npz (prepare_overview_data.py).

Top row: real outputs of the released model on a scanned ceramic bottle in four pieces (fractura_real,
narrow_bottle4): the input, the predicted break with the tokens, the descriptors with their matches, and the
reassembly. The attention lines are illustrative (drawn from descriptor similarity); everything else is real.
Middle: the order of the layers. Bottom: how an intra layer, a cross layer and the geometric stage work.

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
W, H = 360.0, 250.0

INK, MUTED = "#1a1a1a", "#666666"
GREY, WIRE = rgb_of("#dedede"), "#828282"
YELLOW, RED, GREEN = "#f2bf27", "#d42a3c", "#1f9a4c"
BLUE, ORANGE, PURPLE = "#2160c4", "#e07b00", "#7a3db8"
TINT = {"intra": ("#edf3fc", BLUE), "cross": ("#fdeff1", RED), "geo": ("#ebf7ef", GREEN),
        "head": ("#fdf5d8", "#b8890b"), "plain": ("#f3f3f3", "#8f8f8f")}
SMALL, TEXT, TITLE, MATH = 6.2, 6.6, 7.2, 6.9          # font sizes in pt

PIECES = int(D["pieces"])
V = [D[f"v{k}"].astype(float) for k in range(PIECES)]
F = [D[f"f{k}"] for k in range(PIECES)]
BREAK = [D[f"face_prob{k}"] > 0.5 for k in range(PIECES)]
TOK_XYZ, TOK_PIECE = D["token_xyz"].astype(float), D["token_piece"]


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
    pc = np.atleast_2d(pc)
    out = []
    for a, b, c in pc:
        hue = (np.arctan2(b, a) / (2 * np.pi)) % 1.0
        sat = float(np.clip(0.45 + 0.55 * np.hypot(a, b), 0, 0.95))
        val = float(np.clip(0.80 + 0.12 * c, 0, 1))
        out.append(colorsys.hsv_to_rgb(hue, sat, val))
    return np.array(out)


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


def chip(x, y, values, cell=2.1, vertical=False, color=ORANGE):
    """A small vector of invariant numbers: cells shaded by value, centred at (x, y)."""
    n = len(values)
    w, h = (cell, cell * n) if vertical else (cell * n, cell)
    out = [rect(x - w / 2 - 0.25, y - h / 2 - 0.25, w + 0.5, h + 0.5, "#ffffff", color, 0.35, 0.4)]
    base = rgb_of(color)
    for i, v in enumerate(values):
        c = hexcolor(1 - (1 - base) * (0.25 + 0.75 * v))
        cx, cy = (x - w / 2, y - h / 2 + i * cell) if vertical else (x - w / 2 + i * cell, y - h / 2)
        out.append(rect(cx, cy, cell, cell, c, "#ffffff", 0.2))
    return "".join(out)


def matrix(x, y, n=4, cell=2.0, color=ORANGE, seed=0):
    """A small n x n matrix of invariant numbers, centred at (x, y)."""
    rng = np.random.default_rng(seed)
    return chip_grid(x, y, rng.uniform(0.05, 1.0, (n, n)), cell, color)


def chip_grid(x, y, values, cell, color):
    n, m = values.shape
    out = [rect(x - m * cell / 2 - 0.3, y - n * cell / 2 - 0.3, m * cell + 0.6, n * cell + 0.6, "#ffffff", color,
                0.4, 0.4)]
    base = rgb_of(color)
    for i in range(n):
        for j in range(m):
            c = hexcolor(1 - (1 - base) * (0.2 + 0.8 * values[i, j]))
            out.append(rect(x - m * cell / 2 + j * cell, y - n * cell / 2 + i * cell, cell, cell, c, "#ffffff", 0.2))
    return "".join(out)


def bundle(x, y, dirs, length, color=BLUE, w=0.5, opacity=1.0):
    """Arrows from (x, y) along the 2D directions dirs (rows), scaled by length."""
    return "".join(arrow(x, y, x + d[0] * length, y + d[1] * length, color, w, 1.7, 0.75, opacity) for d in dirs)


# ---------------------------------------------------------------------------------------------------------------
# Top row: the same scattered pieces, then the reassembly
# ---------------------------------------------------------------------------------------------------------------
CELL_W, CELL_GAP, CELL_TOP, CELL_H = 78.0, 16.0, 19.0, 66.0
SCALE = 46.0                                        # pt per unit (the object's largest side is 1)
LAYOUT = {1: (quat(6), (20.0, 27.0)), 3: (quat(6), (60.0, 19.0)), 0: (quat(13), (61.0, 52.0)),
          2: (quat(1), (11.0, 57.0))}


def cell_x(i):
    return i * (CELL_W + CELL_GAP)


def piece_view(k, i):
    rot, (cx, cy) = LAYOUT[k]
    return View(rot, SCALE, cell_x(i) + cx, CELL_TOP + cy, V[k].mean(0))


def visible_tokens(view, k, count):
    idx = np.flatnonzero(TOK_PIECE == k)
    zb = ZBuffer(view, V[k], F[k])
    vis = idx[zb.visible(view, TOK_XYZ[idx], tol=0.02)]
    return vis[farthest(TOK_XYZ[vis], count)] if len(vis) else vis


def storyboard():
    out = []
    titles = [("Input fragments", "meshes in unknown poses"),
              ("Break and tokens", "with cross attention"),
              ("Descriptors and matches", r"colour shows $\b{z}_v$"),
              ("Reassembly", r"poses $T_f$ from geometry")]
    for i, (title, sub) in enumerate(titles):
        x = cell_x(i) + CELL_W / 2
        out.append(rich(x, 7.5, title, size=TITLE, anchor="middle", weight="bold"))
        out.append(rich(x, 15.0, sub, size=SMALL, anchor="middle", fill=MUTED))
    for i in range(3):
        x0 = cell_x(i) + CELL_W + 4.0
        y0 = CELL_TOP + CELL_H / 2
        out.append(f'<path d="M{x0:.2f},{y0 - 3.2:.2f} l{CELL_GAP - 8:.2f},3.2 l{-(CELL_GAP - 8):.2f},3.2 z" '
                   f'fill="#bdbdbd"/>')
    # 1: the input
    for k in range(PIECES):
        out += painter(polygons(piece_view(k, 0), V[k], F[k], GREY, wire=WIRE))
    # 2: predicted break (p_v > 0.5) and tokens, with illustrative attention lines
    views = {k: piece_view(k, 1) for k in range(PIECES)}
    for k in range(PIECES):
        rgb = np.where(BREAK[k][:, None], rgb_of(YELLOW)[None], GREY[None])
        out += painter(polygons(views[k], V[k], F[k], rgb, wire=WIRE))
    shown = {k: visible_tokens(views[k], k, n) for k, n in zip(range(PIECES), (7, 15, 6, 11))}
    out += attention_lines(views, shown)
    for k in range(PIECES):
        for t in shown[k]:
            x, y = views[k].xy(TOK_XYZ[t])
            out.append(dot(x, y, 0.85, RED, sw=0.25))
    # 3: descriptor colours on the break, and matches with RANSAC inliers
    views = {k: piece_view(k, 2) for k in range(PIECES)}
    for k in range(PIECES):
        rgb = np.where(BREAK[k][:, None], descriptor_color(D[f"face_pc{k}"]), GREY[None])
        out += painter(polygons(views[k], V[k], F[k], rgb, wire=WIRE))
    out += match_lines(views)
    # 4: the reassembly
    out += reassembly(cell_x(3) + CELL_W / 2, CELL_TOP + CELL_H / 2)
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


def match_lines(views):
    a, b = D["match_a"].astype(float), D["match_b"].astype(float)
    pa, pb, inl = D["match_piece_a"], D["match_piece_b"], D["match_inlier"]
    ca, cb = descriptor_color(D["match_pc_a"]), descriptor_color(D["match_pc_b"])
    zbs = {k: ZBuffer(views[k], V[k], F[k]) for k in range(PIECES)}
    out, dots = [], []
    for i, j in D["tree"]:
        i, j = int(min(i, j)), int(max(i, j))
        sel = np.flatnonzero((pa == i) & (pb == j) & inl)
        vis = sel[zbs[i].visible(views[i], a[sel], 0.02) & zbs[j].visible(views[j], b[sel], 0.02)]
        for m in vis[farthest(a[vis], 3)] if len(vis) else []:
            x0, y0 = views[i].xy(a[m])
            x1, y1 = views[j].xy(b[m])
            out.append(line(x0, y0, x1, y1, GREEN, w=0.42, extra=' stroke-opacity="0.85"'))
            dots += [dot(x0, y0, 0.95, hexcolor(ca[m]), "#333333", 0.25), dot(x1, y1, 0.95, hexcolor(cb[m]), "#333333", 0.25)]
    return out + dots


def assembled_vertices(k):
    """Piece k in its predicted pose; the whole assembly moved so that the anchor sits as in the truth."""
    m, o = D["pose_m"].astype(float), D["pose_o"].astype(float)
    a = int(D["root"])
    return (V[k] @ m[k].T + o[k] - o[a]) @ m[a]


def reassembly(cx, cy):
    allv = np.concatenate([assembled_vertices(k) for k in range(PIECES)])
    view = View(euler(25, 12, 0), 60.0, cx, cy, (allv.max(0) + allv.min(0)) / 2)
    items = []
    for k in range(PIECES):
        items += polygons(view, assembled_vertices(k), F[k], GREY, wire=WIRE, wire_width=0.12)
    return painter(items)


# ---------------------------------------------------------------------------------------------------------------
# Middle: the layers in order, with zoom wedges to the boxes below
# ---------------------------------------------------------------------------------------------------------------
STRIP_Y, STRIP_H = 91.0, 11.0
BOX_Y, BOX_H, BOX_GAP = 112.0, 123.0, 6.0
BOX_WS = (108.0, 118.0, 122.0)


def box_x(i):
    return sum(BOX_WS[:i]) + i * BOX_GAP


def architecture():
    blocks = [("VN embedding", "plain"), ("6× intra", "intra"), ("break head", "head"), ("context", "plain"),
              ("3× (cross, intra)", "cross"), ("readout", "plain"), ("geometry, no learning", "geo")]
    widths = [width(t, SMALL) + 8.0 for t, _ in blocks]
    gap = (W - sum(widths)) / (len(blocks) - 1)
    out, x, where = [], 0.0, {}
    for (text, kind), w in zip(blocks, widths):
        fill, stroke = TINT[kind]
        out.append(rect(x, STRIP_Y, w, STRIP_H, fill, stroke, 0.55, 2.0))
        out.append(rich(x + w / 2, STRIP_Y + 7.6, text, size=SMALL, anchor="middle"))
        where[kind] = (x, x + w)
        if x + w < W - 1:
            out.append(arrow(x + w + 1.2, STRIP_Y + STRIP_H / 2, x + w + gap - 1.2, STRIP_Y + STRIP_H / 2, "#9a9a9a",
                             0.5, 1.8, 0.8))
        x += w + gap
    wedges = []
    for kind, i in (("intra", 0), ("cross", 1), ("geo", 2)):
        x0, x1 = where[kind]
        fill, stroke = TINT[kind]
        wedges.append(f'<polygon points="{x0:.2f},{STRIP_Y + STRIP_H:.2f} {x1:.2f},{STRIP_Y + STRIP_H:.2f} '
                      f'{box_x(i) + BOX_WS[i]:.2f},{BOX_Y:.2f} {box_x(i):.2f},{BOX_Y:.2f}" fill="{fill}" '
                      f'stroke="none"/>')
    return wedges + out


def mech_box(i, kind, title, sub):
    fill, stroke = TINT[kind]
    x = box_x(i)
    return [rect(x, BOX_Y, BOX_WS[i], BOX_H, fill, stroke, 0.6, 3.0),
            rich(x + 5.0, BOX_Y + 9.5, title, size=TITLE, weight="bold", fill=stroke),
            rich(x + 5.0 + width(title, TITLE, "bold") + 3.0, BOX_Y + 9.5, sub, size=SMALL, fill=MUTED)]


def fit(s, size, room, least=5.9):
    """The largest font size up to `size` at which `s` fits in `room` pt."""
    while width(s, size) > room and size > least:
        size -= 0.1
    return size


def step(x, y, n, text, color):
    """A numbered step label: a filled circle with the number, then the text."""
    return (dot(x + 2.9, y - 2.2, 3.0, color, "none", 0) +
            rich(x + 2.9, y - 0.05, str(n), size=5.6, anchor="middle", fill="#ffffff", weight="bold") +
            rich(x + 8.0, y, text, size=TEXT, fill=INK))


# ---------------------------------------------------------------------------------------------------------------
# Box 1: an intra layer on the one-ring of a vertex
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


def intra_box():
    out = mech_box(0, "intra", "Intra layer", "along mesh edges")
    bx, by, bw = box_x(0), BOX_Y, BOX_WS[0]
    verts, inner, outer = one_ring()
    view = View(rotation([1, 0, 0], -52) @ rotation([0, 0, 1], -12), 24.0, bx + 45.0, by + 59.5, np.zeros(3))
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
    out.append(line(vx, vy, ux, uy, PURPLE, 0.9))
    # attention: curved arrows from each neighbour into v, as wide as their weight
    alpha = np.array([0.20, 0.10, 0.07, 0.33, 0.06, 0.24])
    for i in range(6):
        x1, y1 = xy[1 + i]
        dx, dy = vx - x1, vy - y1
        n = np.hypot(dx, dy)
        out.append(curved_arrow(x1 + dx / n * 2.0, y1 + dy / n * 2.0, vx - dx / n * 3.4, vy - dy / n * 3.4, 0.17, RED,
                                w=0.3 + 2.4 * alpha[i], length=2.1, half=0.85 + 1.1 * alpha[i], opacity=0.85))
    x1, y1 = xy[1 + int(np.argmax(alpha))]
    dx, dy = vx - x1, vy - y1
    out.append(rich((x1 + vx) / 2 - dy * 0.3, (y1 + vy) / 2 + dx * 0.3 + 2.4, r"$α_e$", size=TEXT, anchor="middle",
                    fill=RED))
    # vector features: rows of X at v and at u (each a 3D vector)
    dv = np.array([[-0.95, -0.32], [-0.5, -0.87], [0.08, -1.0]])
    du = np.array([[0.95, -0.3], [0.62, -0.78], [0.99, 0.15]])
    out.append(bundle(vx, vy, dv / np.linalg.norm(dv, axis=1, keepdims=True), 10.0, BLUE, 0.6))
    out.append(bundle(ux, uy, du / np.linalg.norm(du, axis=1, keepdims=True), 6.5, BLUE, 0.5))
    out.append(dot(vx, vy, 1.35, INK, "#ffffff", 0.35))
    for i in range(6):
        out.append(dot(*xy[1 + i], 0.85, "#4a4a4a", "#ffffff", 0.3))
    out.append(rich(vx - 2.0, vy + 7.0, r"$v$", size=TEXT, anchor="end"))
    out.append(rich(ux + 0.5, uy + 7.0, r"$u$", size=TEXT))
    out.append(rich(vx - 10.5, vy - 9.0, r"$\b{X}_v∈ℝ^{C×3}$", size=SMALL, anchor="end", fill=BLUE))
    # the edge features of e, in a callout: the normals of its two faces and the edge vector from v to u
    cx0, cy0, cw, ch = bx + bw - 48.0, by + 14.0, 43.0, 36.0
    mx, my = (vx + ux) / 2, (vy + uy) / 2
    out.append(line(mx, my, cx0 + 8.0, cy0 + ch, PURPLE, 0.4, ' stroke-dasharray="1.2,0.8"'))
    out.append(rect(cx0, cy0, cw, ch, "#ffffff", PURPLE, 0.45, 2.0))
    ex, ey0, ey1 = cx0 + 21.5, cy0 + 25.5, cy0 + 8.5           # the edge, from v (bottom) to u (top)
    left, right = (cx0 + 10.0, cy0 + 19.0), (cx0 + 33.0, cy0 + 15.0)
    out.append(f'<polygon points="{ex:.2f},{ey0:.2f} {ex:.2f},{ey1:.2f} {left[0]:.2f},{left[1]:.2f}" fill="#e4d8f6" '
               f'stroke="#8a8a8a" stroke-width="0.3"/>')
    out.append(f'<polygon points="{ex:.2f},{ey0:.2f} {ex:.2f},{ey1:.2f} {right[0]:.2f},{right[1]:.2f}" fill="#d9caf0" '
               f'stroke="#8a8a8a" stroke-width="0.3"/>')
    out.append(arrow(ex, ey0, ex, ey1 + 0.4, PURPLE, 0.75, 2.2, 0.95))
    for (px, py), (qx, qy), label, anchor in (
            (((ex + ex + left[0]) / 3, (ey0 + ey1 + left[1]) / 3), (-5.0, -7.0), r"$\b{n}^{(1)}_e$", "end"),
            (((ex + ex + right[0]) / 3, (ey0 + ey1 + right[1]) / 3), (5.0, -7.0), r"$\b{n}^{(2)}_e$", "start")):
        out.append(dot(px, py, 0.55, PURPLE, "none", 0))
        out.append(arrow(px, py, px + qx, py + qy, PURPLE, 0.55, 1.8, 0.8))
        out.append(rich(px + qx + (-0.8 if anchor == "end" else 0.8), py + qy + 1.0, label, size=5.6, anchor=anchor,
                        fill=PURPLE))
    out.append(rich(ex + 1.3, (ey0 + ey1) / 2 + 5.4, r"$\bi{δ}_e$", size=5.8, fill=PURPLE))
    out.append(rich(cx0 + cw / 2, cy0 + ch - 2.6, r"$\b{E}_e=[\b{n}^{(1)}_e,\b{n}^{(2)}_e,\bi{δ}_e]$", size=5.0,
                    anchor="middle", fill=PURPLE))
    # formulas
    y = by + 99.0
    out.append(rich(bx + 6, y, r"$α_e=\r{softmax}_{e→v}⟨\b{X}^{q}_v,\b{X}^{k}_e⟩$", size=MATH))
    out.append(rich(bx + 6, y + 10.0, r"$\b{X}_v←\b{X}_v+∑_{e→v}α_e\,\b{X}^{m}_e$", size=MATH))
    s = r"message $\b{X}^{m}_e$: linear in $\b{X}_u$ and $\b{E}_e$"
    out.append(rich(bx + 6, y + 19.5, s, size=fit(s, SMALL, bw - 12), fill=MUTED))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Box 2: a cross layer between two pieces that touch
# ---------------------------------------------------------------------------------------------------------------
def cross_box():
    out = mech_box(1, "cross", "Cross layer", "between fragments")
    bx, by, bw = box_x(1), BOX_Y, BOX_WS[1]
    left, right = 3, 1
    views = {left: View(quat(6) @ rotation([0, 0, 1], 30), 40.0, bx + 28.0, by + 50.0, V[left].mean(0)),
             right: View(quat(12), 34.0, bx + 91.0, by + 48.0, V[right].mean(0))}
    ghost, ghost_break = rgb_of("#ebebeb"), rgb_of("#f6e2a0")
    for k, view in views.items():
        rgb = np.where(BREAK[k][:, None], ghost_break[None], ghost[None])
        out += painter(polygons(view, V[k], F[k], rgb, wire=None, wire_width=0.15, ambient=0.75))
    # token t on the left piece, facing right; three tokens j on the right piece, the first its true partner
    tl = visible_tokens(views[left], left, 40)
    xs = views[left].xy(TOK_XYZ[tl])
    t = tl[int(np.argmax(xs[:, 0] - 0.3 * np.abs(xs[:, 1] - (by + 50))))]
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
    out.append(rich(top[0], top[1] - 3.4, r"$\b{k}_j,\b{v}_j$", size=SMALL, anchor="middle", fill=ORANGE))
    # vector features: each bundle turns with its own piece, and none of them crosses
    base = np.array([[0.3, 0.9, 0.2], [-0.8, 0.4, 0.3], [0.5, -0.1, 0.85]])
    for k, j_list in ((left, [t]), (right, others)):
        for j in j_list:
            d2 = (base @ views[k].rot.T)[:, :2] * np.array([1, -1])
            x, y = views[k].xy(TOK_XYZ[j])
            out.append(bundle(x, y, d2 / np.linalg.norm(d2, axis=1, keepdims=True), 7.5 if k == left else 6.0,
                              BLUE, 0.55 if k == left else 0.45))
    for k, j_list in ((left, [t]), (right, others)):
        for j in j_list:
            out.append(dot(*views[k].xy(TOK_XYZ[j]), 1.1, RED, "#ffffff", 0.3))
    out.append(rich(txy[0] - 3.0, txy[1] + 8.0, r"$t$", size=TEXT, anchor="end"))
    jx, jy = views[right].xy(TOK_XYZ[others[0]])
    out.append(rich(jx + 1.5, jy + 7.5, r"$j$", size=TEXT))
    out.append(rich(bx + 28.0, by + 76.0, r"fragment $f$", size=SMALL, anchor="middle", fill=MUTED))
    out.append(rich(bx + 91.0, by + 76.0, r"fragment $f'$", size=SMALL, anchor="middle", fill=MUTED))
    # the token turns what arrives into a matrix that mixes its own vectors
    gx, gy = txy[0] - 12.0, by + 23.5
    out.append(matrix(gx, gy, 4, 2.0, ORANGE, seed=5))
    out.append(rich(gx + 5.5, gy + 2.2, r"$\b{G}_t=\r{MLP}(\b{c}_t,\b{y}_t)$", size=SMALL, fill=ORANGE))
    out.append(curved_arrow(gx, gy + 5.0, txy[0] - 2.5, txy[1] - 5.5, 0.18, ORANGE, 0.5, 1.8, 0.8))
    # formulas
    y = by + 87.0
    s = r"$β_{tj}=\r{softmax}_j⟨\b{q}_t,\b{k}_j⟩,\;\b{c}_t=∑_jβ_{tj}\b{v}_j$"
    out.append(rich(bx + 6, y, s, size=fit(s, MATH, bw - 12)))
    out.append(rich(bx + 6, y + 9.8, r"$\b{X}_t←\b{X}_t+\b{W}_{\r{p}}\b{G}_t\b{X}_t$", size=MATH))
    out.append(rich(bx + 6, y + 19.0, r"with $\b{q},\b{k},\b{v}$ linear in $\b{y}=\r{inv}(\b{X})$", size=SMALL,
                    fill=MUTED))
    out.append(rich(bx + 6, y + 28.0, "Shape crosses, pose does not.", size=SMALL, style="italic", fill=RED))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Box 3: the geometric stage
# ---------------------------------------------------------------------------------------------------------------
def geometry_box():
    out = mech_box(2, "geo", "Poses from geometry", "no learning")
    bx, by, bw = box_x(2), BOX_Y, BOX_WS[2]
    tx = bx + 58.0                                   # where the text column starts
    room = bx + bw - 5.0 - tx
    # 1: a pairwise fit, on the real matches of the pieces 3 and 1 (inliers green, outliers dashed)
    out.append(step(bx + 5, by + 22.0, 1, "Pairwise fits", GREEN))
    a, b = D["match_a"].astype(float), D["match_b"].astype(float)
    pa, pb, inl = D["match_piece_a"], D["match_piece_b"], D["match_inlier"]
    va = View(LAYOUT[3][0], 21.0, bx + 16.0, by + 39.0, V[3].mean(0))
    vb = View(LAYOUT[1][0], 21.0, bx + 41.0, by + 38.0, V[1].mean(0))
    for view, k in ((va, 3), (vb, 1)):
        rgb = np.where(BREAK[k][:, None], rgb_of("#f6e2a0")[None], rgb_of("#e6e6e6")[None])
        out += painter(polygons(view, V[k], F[k], rgb, wire=None, ambient=0.7))
    sel = np.flatnonzero((pa == 1) & (pb == 3))
    zb_a, zb_b = ZBuffer(va, V[3], F[3]), ZBuffer(vb, V[1], F[1])
    vis = sel[zb_a.visible(va, b[sel], 0.03) & zb_b.visible(vb, a[sel], 0.03)]
    good = vis[inl[vis]]
    bad = vis[~inl[vis]]
    for m in good[farthest(b[good], 5)]:
        out.append(line(*va.xy(b[m]), *vb.xy(a[m]), GREEN, 0.45))
    for m in bad[farthest(b[bad], 2)] if len(bad) else []:
        out.append(line(*va.xy(b[m]), *vb.xy(a[m]), "#8c8c8c", 0.45, ' stroke-dasharray="1.1,0.9"'))
    out.append(rich(tx, by + 31.0, "RANSAC, Kabsch:", size=SMALL, fill=MUTED))
    s = r"$\min∑‖\b{R}\b{p}+\b{t}−\b{q}‖^2$"
    out.append(rich(tx, by + 40.5, s, size=fit(s, MATH, room)))
    out.append(rich(tx, by + 49.5, r"gives $\b{R}_{ij}$, inliers", size=SMALL, fill=MUTED))
    # 2: rotations, chained from the anchor along the maximum spanning tree of inlier counts
    out.append(step(bx + 5, by + 62.0, 2, "Rotations", GREEN))
    root = int(D["root"])
    kids = [int(j) if int(i) == root else int(i) for i, j in D["tree"]]
    pos = {root: (bx + 12.0, by + 78.5)}
    for n, k in enumerate(kids):
        pos[k] = (bx + 40.0, by + 68.5 + 10.0 * n)
    pairs = {(int(i), int(j)): int(n) for i, j, _, n in D["pairs"]}
    tree = {(int(min(i, j)), int(max(i, j))) for i, j in D["tree"]}
    for (i, j), n in pairs.items():
        if n < 6:
            continue
        on = (i, j) in tree
        if j == root:
            i, j = j, i                                  # draw tree edges from the root outwards
        (x0, y0), (x1, y1) = pos[i], pos[j]
        if on:
            out.append(line(x0, y0, x1, y1, GREEN, 0.9))
            lx = x1 - 9.0
            ly = y0 + (y1 - y0) * (lx - x0) / (x1 - x0)
            out.append(rich(lx, ly - 1.6, str(n), size=5.3, anchor="middle", fill=GREEN))
        else:
            out.append(f'<path d="M{x0 + 4.4:.2f},{y0:.2f} C{x0 + 10:.2f},{y0:.2f} {x1 + 10:.2f},{y1:.2f} {x1 + 4.4:.2f},{y1:.2f}" '
                       f'fill="none" stroke="#9a9a9a" stroke-width="0.45" stroke-dasharray="1.1,0.9"/>')
            out.append(rich(x1 + 12.2, (y0 + y1) / 2 + 1.8, str(n), size=5.3, anchor="middle", fill=MUTED))
    for k, (x, y) in pos.items():
        out.append(dot(x, y, 4.4, "#ffffff", GREEN if k == root else "#9a9a9a", 0.8 if k == root else 0.45))
        out += painter(polygons(View(LAYOUT[k][0], 12.5, x, y, V[k].mean(0)), V[k], F[k], GREY, wire=None,
                                ambient=0.55))
    rx, ry = pos[root]
    out.append(rich(rx, ry + 10.5, r"$a$", size=TEXT, anchor="middle", fill=GREEN))
    out.append(rich(tx, by + 71.0, "max. spanning tree:", size=SMALL, fill=MUTED))
    s = r"$\b{R}_a=\b{I},\ \b{R}_j=\b{R}_i\b{R}_{ij}^{⊤}$"
    out.append(rich(tx, by + 80.5, s, size=fit(s, MATH, room)))
    out.append(rich(tx, by + 89.5, r"from the anchor $a$", size=SMALL, fill=MUTED))
    # 3: placement by least squares over the inliers, with the anchor fixed
    out.append(step(bx + 5, by + 103.0, 3, r"Placement, $\b{t}_a=\b{0}$", GREEN))
    s = r"$\min_{\b{t}}∑_m w_m‖\b{R}_f\b{p}_m+\b{t}_f−\b{R}_{f'}\b{q}_m−\b{t}_{f'}‖^2$"
    out.append(rich(bx + 6, by + 115.5, s, size=fit(s, MATH, bw - 12)))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------------------------------------------
def legend():
    y = H - 4.0
    def sw_break(x):
        return rect(x, y - 4.3, 7.0, 4.6, YELLOW, "#b8890b", 0.3, 0.6), 9.0
    def sw_token(x):
        return dot(x + 1.6, y - 1.9, 1.2, RED, "#ffffff", 0.3), 4.6
    def sw_att(x):
        return line(x, y - 1.9, x + 8.0, y - 1.9, RED, 0.6), 10.0
    def sw_match(x):
        return (line(x + 0.8, y - 1.9, x + 8.2, y - 1.9, GREEN, 0.6) + dot(x + 0.8, y - 1.9, 0.9, GREEN, "#ffffff", 0.25) +
                dot(x + 8.2, y - 1.9, 0.9, GREEN, "#ffffff", 0.25)), 10.8
    def sw_vec(x):
        return arrow(x, y - 0.3, x + 7.5, y - 3.8, BLUE, 0.6, 1.8, 0.8), 9.5
    def sw_inv(x):
        return chip(x + 4.0, y - 1.9, [0.3, 0.9, 0.5, 0.7], cell=1.9), 9.5
    def sw_edge(x):
        return arrow(x, y - 0.3, x + 7.5, y - 3.8, PURPLE, 0.6, 1.8, 0.8), 9.5
    entries = [(sw_break, r"break, $p_v>0.5$"), (sw_token, "token"), (sw_att, "attention"), (sw_match, "match"),
               (sw_vec, "vector feature"), (sw_inv, "invariant numbers"),
               (sw_edge, "edge feature")]
    gap = 7.5
    total = sum(f(0)[1] + width(t, SMALL) for f, t in entries) + gap * (len(entries) - 1)
    x = (W - total) / 2
    items = []
    for f, text in entries:
        svg, w = f(x)
        items += [svg, rich(x + w, y, text, size=SMALL, fill=INK)]
        x += w + width(text, SMALL) + gap
    print(f"legend width {total:.1f} of {W}")
    return items


def main(path):
    body = storyboard() + architecture() + intra_box() + cross_box() + geometry_box() + legend()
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
