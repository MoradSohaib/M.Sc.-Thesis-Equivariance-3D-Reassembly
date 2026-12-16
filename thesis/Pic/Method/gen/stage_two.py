"""Writes Pic/Method/src/stage_two.tex: the parameter-free geometric stage, in four panels.

A flat object of five fragments (A is the anchor). (a) mutual nearest neighbours between the break vertices
of A and B, coloured by descriptor; (b) the best RANSAC hypothesis moves B onto A; (c) the fragment graph,
weighted by inlier counts, and its maximum spanning tree from A; (d) the check of the other fitted pairs
against the chained rotations, and the placed fragments.
usage: python3 Pic/Method/gen/stage_two.py   (from the thesis folder)
"""
import math, colorsys, random

random.seed(3)
# ------------------------------------------------------------------ the object, in its assembled frame
b1 = [(2.5, 0), (2.3, 0.8), (2.6, 1.5), (2.35, 2.3), (2.6, 3.1), (2.4, 4)]
b2 = [(2.6, 1.5), (3.4, 1.75), (4.2, 1.45), (5.1, 1.8), (6, 1.6)]
b3 = [(4.2, 1.45), (4.5, 0.7), (4.35, 0)]
b4 = [(5.1, 1.8), (4.8, 2.7), (5.05, 3.4), (4.9, 4)]
FR = {
    "A": [(0, 0)] + b1 + [(0, 4)],
    "B": [(2.5, 0), (2.3, 0.8), (2.6, 1.5), (3.4, 1.75), (4.2, 1.45), (4.5, 0.7), (4.35, 0)],
    "C": [(4.35, 0), (4.5, 0.7), (4.2, 1.45), (5.1, 1.8), (6, 1.6), (6, 0)],
    "D": [(2.6, 1.5), (2.35, 2.3), (2.6, 3.1), (2.4, 4), (4.9, 4), (5.05, 3.4), (4.8, 2.7), (5.1, 1.8), (4.2, 1.45), (3.4, 1.75)],
    "E": [(5.1, 1.8), (4.8, 2.7), (5.05, 3.4), (4.9, 4), (6, 4), (6, 1.6)],
}
COL = {"A": "eqblue", "B": "invorange", "C": "outgreen", "D": "headD", "E": "badred"}
NAME = {"A": "a", "B": "b", "C": "c", "D": "d", "E": "e"}

def cen(P):
    return (sum(p[0] for p in P) / len(P), sum(p[1] for p in P) / len(P))

def tf(P, ang=0.0, s=1.0, d=(0, 0), c=(0, 0)):
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    return [(d[0] + s * (ca * (x - c[0]) - sa * (y - c[1])), d[1] + s * (sa * (x - c[0]) + ca * (y - c[1]))) for x, y in P]

def poly(P, style):
    return f"\\draw[{style}] " + " -- ".join(f"({x:.3f},{y:.3f})" for x, y in P) + " -- cycle;"

def along(curve, t):                                  # point at arc-length fraction t of a polyline
    seg = [math.dist(curve[i], curve[i + 1]) for i in range(len(curve) - 1)]
    L = sum(seg) * t
    for i, s in enumerate(seg):
        if L <= s or i == len(seg) - 1:
            u = min(L / s, 1.0)
            return (curve[i][0] + u * (curve[i + 1][0] - curve[i][0]), curve[i][1] + u * (curve[i + 1][1] - curve[i][1]))
        L -= s

def hue(t):                                            # descriptor colour along the break
    r, g, b = colorsys.hsv_to_rgb(0.78 - 0.66 * t, 0.85, 0.85)
    return f"{{rgb,255:red,{int(r * 255)};green,{int(g * 255)};blue,{int(b * 255)}}}"

out = [r"""\documentclass[border=3pt]{standalone}
\input{Pic/figpreamble}
\begin{document}
\begin{tikzpicture}[font=\small, ttl/.style={font=\small\bfseries, anchor=north},
  lab/.style={font=\scriptsize, text=black!75}, frag/.style={line width=0.7pt, line join=round}]"""]
def title(x, y, txt):
    out.append(f"\\node[ttl] at ({x},{y}) {{\\rl{{{txt}}}}};")
def frag(key, P, alpha=18, extra=""):
    out.append(poly(P, f"frag, draw={COL[key]}, fill={COL[key]}!{alpha}{extra}"))

# break of the A-B contact: lower part of b1
brk = b1[:3]
ta = [0.06 + 0.88 * k / 6 for k in range(7)]                     # A's break vertices
tb = [min(0.97, t + 0.045) for t in ta]                          # B's own sampling, shifted
pa = [along(brk, t) for t in ta]; pb = [along(brk, t) for t in tb]
match = list(range(7)); match[2], match[5] = 5, 2               # two wrong matches

# ------------------------------------------------------------------ (a) matching, top right
S, ox, oy = 0.74, 8.45, 5.75
A_a = tf(FR["A"], s=S, d=(ox, oy))
cB = cen(FR["B"]); posB = (13.4, 7.75); angB = 38
B_a = tf(FR["B"], ang=angB, s=S, d=posB, c=cB)
frag("A", A_a); frag("B", B_a)
pa_a = tf(pa, s=S, d=(ox, oy)); pb_a = tf(pb, ang=angB, s=S, d=posB, c=cB)
for k in range(7):
    j = match[k]; good = j == k
    (x1, y1), (x2, y2) = pa_a[k], pb_a[j]
    st = "outgreen!80!black" if good else "badred"
    out.append(f"\\draw[{st}, line width=0.7pt{'' if good else ', densely dashed'}] ({x1:.3f},{y1:.3f}) -- ({x2:.3f},{y2:.3f});")
for P, T in ((pa_a, ta), (pb_a, tb)):
    for (x, y), t in zip(P, T):
        out.append(f"\\fill[fill={hue(t)}, draw=white, line width=0.3pt] ({x:.3f},{y:.3f}) circle (2.3pt);")
out.append(f"\\node[font=\\small\\bfseries, text={COL['A']}!80!black] at ({ox + 1.0 * S:.2f},{oy + 2.0 * S:.2f}) {{$a$}};")
out.append(f"\\node[font=\\small\\bfseries, text={COL['B']}!80!black] at ({posB[0] + 0.25:.2f},{posB[1] - 0.05:.2f}) {{$b$}};")
title(12.0, 10.05, "(الف) تطبیق رأس‌های شکست با توصیفگرها")
out.append(r"\node[lab, anchor=north, text width=4.0cm, rtl] at (13.55,6.05) {\centering رنگ هر نقطه، توصیفگر آن را نشان می‌دهد. خط سبز تطبیق درست و خط قرمز تطبیق نادرست است.\par};")

# ------------------------------------------------------------------ (b) RANSAC, top left
S2 = 1.25; ox2, oy2 = 0.3 - S2 * 1.2, 6.55              # zoom on the contact of a and b
out.append(r"\begin{scope}\clip (0.2,5.35) rectangle (3.75,9.55);")
A_b = tf(FR["A"], s=S2, d=(ox2, oy2))
B_b = tf(FR["B"], s=S2, d=(ox2, oy2))                              # b moved by the best hypothesis
frag("A", A_b); frag("B", B_b, alpha=10, extra=", densely dashed")
out.append(r"\end{scope}")
pa_b = tf(pa, s=S2, d=(ox2, oy2)); pb_b = tf(pb, s=S2, d=(ox2, oy2))
for k in range(7):
    j = match[k]; good = j == k
    (x1, y1), (x2, y2) = pa_b[k], pb_b[j]
    if good:
        out.append(f"\\draw[outgreen!80!black, line width=1.6pt] ({x1:.3f},{y1:.3f}) -- ({x2:.3f},{y2:.3f});")
    else:
        mx, my = (x1 + x2) / 2 + 0.75, (y1 + y2) / 2
        out.append(f"\\draw[badred, line width=0.7pt, densely dashed] ({x1:.3f},{y1:.3f}) .. controls ({mx:.3f},{my:.3f}) .. ({x2:.3f},{y2:.3f});")
for k in (0, 3, 6):                                               # the sampled triple
    x, y = pa_b[k]
    out.append(f"\\draw[black, line width=0.8pt] ({x:.3f},{y:.3f}) circle (4.2pt);")
x, y = pa_b[4]
out.append(f"\\draw[outgreen!70!black, line width=0.5pt, densely dotted] ({x:.3f},{y:.3f}) circle (8pt);")
out.append(f"\\draw[lab, -{{Stealth[length=1.6mm]}}, black!55] ({x - 0.95:.3f},{y + 0.15:.3f}) node[left, lab] {{$\\tau$}} -- ({x - 0.36:.3f},{y + 0.05:.3f});")
out.append(f"\\node[font=\\small\\bfseries, text={COL['A']}!80!black] at (0.75,8.9) {{$a$}};")
out.append(f"\\node[font=\\small\\bfseries, text={COL['B']}!80!black] at ({ox2 + 3.6 * S2:.2f},{oy2 + 0.55 * S2:.2f}) {{$b$}};")
title(3.8, 10.05, "(ب) برازش جفت قطعه با \\lr{RANSAC}")
steps = [r"انتخاب سه تطبیق تصادفی (دایره‌های سیاه)، ۲۵۶ بار", r"برازش یک تبدیل صلب با کابش",
         r"شمارش جفت‌های سازگار با فاصله کمتر از $\tau$", r"برازش دوباره روی بهترین فرضیه"]
prev = None
for i, sline in enumerate(steps + [r"خروجی، دوران $\mathbf{R}_{ab}$ و تعداد جفت‌های سازگار $n_{ab}$"]):
    num = f"{i + 1}. " if i < len(steps) else ""
    where = "at (7.55,9.5)" if prev is None else f"[below=1.2mm of s{i - 1}.south east, anchor=north east]"
    node = f"\\node[lab, anchor=north east, rtl, text width=3.55cm, inner sep=0pt] (s{i}) " if prev is None else f"\\node[lab, rtl, text width=3.55cm, inner sep=0pt, below=1.2mm of s{i - 1}.south east, anchor=north east] (s{i}) "
    out.append(node + ("at (7.55,9.5) " if prev is None else "") + f"{{{num}{sline}\\par}};")
    prev = i

# ------------------------------------------------------------------ (c) fragment graph, bottom right
gs, gx, gy = 1.0, 8.45, 0.05
pos = {k: (gx + gs * cen(P)[0], gy + gs * cen(P)[1]) for k, P in FR.items()}
pos["A"] = (gx + 0.75, gy + 1.75); pos["B"] = (gx + 3.0, gy + 0.55); pos["D"] = (gx + 3.25, gy + 2.85)
pos["C"] = (gx + 5.6, gy + 0.5); pos["E"] = (gx + 5.75, gy + 2.85)
W = {("A", "B"): 41, ("A", "D"): 38, ("B", "D"): 22, ("B", "C"): 30, ("C", "D"): 9, ("C", "E"): 27, ("D", "E"): 33}
TREE = [("A", "B"), ("A", "D"), ("D", "E"), ("B", "C")]
for (u, v), w in W.items():
    (x1, y1), (x2, y2) = pos[u], pos[v]
    if (u, v) in TREE:
        out.append(f"\\draw[-{{Stealth[length=2.6mm]}}, outgreen!80!black, line width=1.8pt, shorten <=8pt, shorten >=8pt]"
                   f" ({x1:.3f},{y1:.3f}) -- ({x2:.3f},{y2:.3f}) node[midway, fill=white, inner sep=0.8pt, font=\\scriptsize] {{${w}$}};")
    else:
        out.append(f"\\draw[black!45, line width=0.8pt, dash pattern=on 3pt off 2pt, shorten <=8pt, shorten >=8pt]"
                   f" ({x1:.3f},{y1:.3f}) -- ({x2:.3f},{y2:.3f}) node[midway, fill=white, inner sep=0.8pt, font=\\scriptsize] {{${w}$}};")
for k, (x, y) in pos.items():
    out.append(f"\\node[circle, draw={COL[k]}, fill={COL[k]}!18, line width=0.9pt, minimum size=6.2mm, inner sep=0pt, font=\\small] at ({x:.3f},{y:.3f}) {{${NAME[k]}$}};")
xa, ya = pos["A"]
out.append(f"\\node[lab, anchor=north] at ({xa:.3f},{ya - 0.36:.3f}) {{\\rl{{لنگر، $\\mathbf{{R}}_a=\\mathbf{{I}}$}}}};")
xd, yd = pos["D"]
out.append(f"\\node[lab, anchor=south east] at ({(xa + xd) / 2 - 0.05:.3f},{(ya + yd) / 2 + 0.2:.3f}) {{$\\mathbf{{R}}_d=\\mathbf{{R}}_a\\mathbf{{R}}_{{ad}}^{{\\top}}$}};")
title(12.0, 4.75, "(ج) گراف قطعه‌ها و درخت پوشای بیشینه")
out.append(r"\node[lab, anchor=north, text width=7.2cm, rtl] at (11.8,4.38) {\centering وزن هر یال، تعداد جفت‌های سازگار است. دوران‌ها از لنگر و در امتداد یال‌های سبز زنجیر می‌شوند.\par};")

# ------------------------------------------------------------------ (d) check and placement, bottom left
ds, dx, dy = 0.55, 0.25, 0.6
for k, P in FR.items():
    frag(k, tf(P, s=ds, d=(dx, dy)), alpha=22)
    cx, cy = cen(tf(P, s=ds, d=(dx, dy)))
    out.append(f"\\node[font=\\scriptsize\\bfseries, text={COL[k]}!75!black] at ({cx:.3f},{cy:.3f}) {{${NAME[k]}$}};")
def mark(p, ok, txt, anchor):
    x, y = dx + ds * p[0], dy + ds * p[1]
    sym = r"\checkmark" if ok else r"\times"
    col = "outgreen!80!black" if ok else "badred"
    out.append(f"\\node[circle, fill=white, draw={col}, line width=0.7pt, inner sep=0.6pt, font=\\scriptsize, text={col}] at ({x:.3f},{y:.3f}) {{${sym}$}};")
    out.append(f"\\node[font=\\scriptsize, text={col}, anchor={anchor}] at ({x:.3f},{y:.3f}) {{\\,${txt}$\\,}};")
mark((3.35, 1.72), True, r"2^\circ", "south")                    # b-d: kept
mark((5.55, 1.7), True, r"1^\circ", "north")                     # c-e: kept
mark((4.65, 1.62), False, r"37^\circ", "north east")             # c-d: rejected
for i, sline in enumerate([r"جفت‌های بیرون از درخت با دوران‌های زنجیرشده مقایسه می‌شوند و با اختلاف بیش از $5^\circ$ کنار می‌روند.",
                           r"انتقال‌ها با کمترین مربعات مقاوم روی جفت‌های سازگار به دست می‌آیند و $\mathbf{t}_a=\mathbf{0}$ است."]):
    out.append(f"\\node[lab, anchor=north east, rtl, text width=3.6cm] at (7.6,{4.15 - 1.75 * i:.2f}) {{{sline}\\par}};")
title(3.8, 4.75, "(د) بررسی سازگاری و جای‌گذاری")
out.append(r"\draw[black!20, line width=0.5pt] (7.85,0.1) -- (7.85,9.9) (0.2,4.95) -- (15.5,4.95);")
out.append(r"\end{tikzpicture}")
out.append(r"\end{document}")
open("Pic/Method/src/stage_two.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("wrote Pic/Method/src/stage_two.tex")
