"""Writes Pic/Method/src/head_gating.tex: how the attention heads weight the channels of the edge messages.

A vertex v with three incoming edges; H = 4 heads, each owning C/H = 32 of the C = 128 vector channels of the
shared message (three channels drawn per head). Each head turns its scores into weights with a softmax over the
incoming edges, and its weight multiplies only its own channels. The weighted sum is drawn exactly.
usage: python3 Pic/Method/gen/head_gating.py   (from the thesis folder)
"""
import math, random

random.seed(7)
H, E, K = 4, 3, 3                         # heads, incoming edges, channels drawn per head
ALPHA = [[0.70, 0.20, 0.10],               # ALPHA[h][e]: softmax over the edges, per head
         [0.15, 0.25, 0.60],
         [0.34, 0.33, 0.33],
         [0.05, 0.85, 0.10]]
HEADS = ["headA", "headB", "headC", "headD"]
vec = [[[(math.cos(a), math.sin(a)) for a in [random.uniform(0, 2 * math.pi) for _ in range(K)]]
        for _ in range(H)] for _ in range(E)]                   # vec[e][h][c], unit 2-D stand-ins
agg = [[(sum(ALPHA[h][e] * vec[e][h][c][0] for e in range(E)),
         sum(ALPHA[h][e] * vec[e][h][c][1] for e in range(E))) for c in range(K)] for h in range(H)]

BW, BH, GAP = 1.30, 0.78, 0.10            # block width, height, vertical gap (cm)
L = 0.30                                   # drawn length of a unit vector (cm)

def block(x, y, h, vectors, label=None, shade=1.0, scale=1.0):
    out = [f"\\draw[{HEADS[h]}, fill={HEADS[h]}!{int(8 + 22 * shade)}, rounded corners=1.5pt, line width=0.6pt]"
           f" ({x:.3f},{y:.3f}) rectangle ({x + BW:.3f},{y + BH:.3f});"]
    for c, (vx, vy) in enumerate(vectors):
        cx, cy = x + BW * (c + 0.5) / K, y + BH / 2
        out.append(f"\\draw[-{{Stealth[length=1.6mm]}}, {HEADS[h]}!80!black, line width=0.9pt]"
                   f" ({cx - vx * L * scale / 2:.3f},{cy - vy * L * scale / 2:.3f}) --"
                   f" ({cx + vx * L * scale / 2:.3f},{cy + vy * L * scale / 2:.3f});")
    if label:
        out.append(label)
    return out

lines = [r"""\documentclass[border=3pt]{standalone}
\input{Pic/figpreamble}
\begin{document}
\begin{tikzpicture}[font=\small, ttl/.style={font=\small\bfseries}]"""]
Y0 = 0.0                                    # bottom of the lowest block
def ytop(h):                                # head 1 on top
    return Y0 + (H - 1 - h) * (BH + GAP)

# ---------------- (a) scores and weights, on the right
gx, gy = 13.35, 3.55
pts = {"v": (gx, gy), "u1": (gx + 1.45, gy + 0.62), "u2": (gx + 1.7, gy - 0.12), "u3": (gx + 1.25, gy - 0.82)}
for i, u in enumerate(["u1", "u2", "u3"], 1):
    (x1, y1), (x2, y2) = pts[u], pts["v"]
    lines.append(f"\\draw[-{{Stealth[length=2mm]}}, black!55, line width=0.8pt, shorten <=5pt, shorten >=5pt]"
                 f" ({x1},{y1}) -- ({x2},{y2}) node[pos=0.45, font=\\scriptsize, fill=white, inner sep=0.5pt] {{$e_{i}$}};")
for name, (x, y) in pts.items():
    fill = "black!75" if name == "v" else "white"
    lines.append(f"\\node[circle, draw=black!70, fill={fill}, inner sep=1.6pt, line width=0.7pt] at ({x},{y}) {{}};")
    lab = "$v$" if name == "v" else f"$u_{name[1]}$"
    pos = "left" if name == "v" else "right"
    lines.append(f"\\node[{pos}=1.5pt, font=\\footnotesize] at ({x},{y}) {{{lab}}};")
# weight table: rows = edges, columns = heads
tx, ty, cw, ch = 12.05, -0.05, 0.80, 0.46
lines.append(f"\\node[font=\\scriptsize, anchor=south] at ({tx + 2 * cw},{ty + 3 * ch + 0.48}) "
             r"{\rl{وزن هر سر روی یال‌های ورودی $v$}};")
for h in range(H):
    lines.append(f"\\node[font=\\scriptsize, text={HEADS[h]}!80!black] at ({tx + (H - 1 - h + 0.5) * cw},{ty + 3 * ch + 0.22}) {{\\rl{{سر {h + 1}}}}};")
    for e in range(E):
        a = ALPHA[h][e]; x = tx + (H - 1 - h) * cw; y = ty + (E - 1 - e) * ch
        lines.append(f"\\draw[white, fill={HEADS[h]}!{int(8 + 72 * a)}] ({x:.3f},{y:.3f}) rectangle ({x + cw:.3f},{y + ch:.3f});")
        txt = "white" if a > 0.5 else "black"
        lines.append(f"\\node[font=\\scriptsize, text={txt}] at ({x + cw / 2:.3f},{y + ch / 2:.3f}) {{${a:.2f}$}};")
for e in range(E):
    lines.append(f"\\node[font=\\scriptsize, anchor=west] at ({tx + 4 * cw + 0.05},{ty + (E - 1 - e + 0.5) * ch}) {{$e_{e + 1}$}};")
lines.append(f"\\node[font=\\scriptsize, anchor=north, align=center] at ({tx + 2 * cw},{ty - 0.08}) "
             r"{\rl{جمع هر ستون یک است}\\[1pt] $\alpha^h_e=\operatorname{softmax}_{e\to v}\,a^h_e$};")
lines.append(f"\\node[ttl, anchor=south] at ({tx + 2 * cw},{gy + 1.25}) {{\\rl{{(الف) امتیاز و وزن هر سر}}}};")

# ---------------- (b) the three messages, in the middle
bx0 = 5.75; step = 2.05
lines.append(f"\\node[ttl, anchor=south] at ({bx0 + step + BW / 2},{gy + 1.25}) {{\\rl{{(ب) پیام هر یال، مشترک میان سرها}}}};")
for e in range(E):
    x = bx0 + (E - 1 - e) * step          # e1 on the right
    lines.append(f"\\node[font=\\footnotesize, anchor=south] at ({x + BW / 2},{ytop(0) + BH + 0.08}) {{$\\mathbf{{X}}^{{\\mathrm{{m}}}}_{{e_{e + 1}}}$}};")
    for h in range(H):
        a = ALPHA[h][e]
        lab = (f"\\node[font=\\scriptsize, anchor=west, inner sep=0.5pt, text={HEADS[h]}!75!black]"
               f" at ({x + BW + 0.03:.3f},{ytop(h) + BH / 2:.3f}) {{$\\times{a:.2f}$}};")
        lines += block(x, ytop(h), h, vec[e][h], label=lab, shade=0.4)
# brace: 4 x 32 = 128 channels
xb = bx0 - 0.42
lines.append(f"\\draw[decorate, decoration={{brace, amplitude=3pt, mirror}}, line width=0.6pt, black!55]"
             f" ({xb:.3f},{ytop(0) + BH:.3f}) -- ({xb:.3f},{ytop(3):.3f})"
             r" node[midway, left=3pt, font=\scriptsize, align=center] {$C=128$\\\rl{کانال}\\$4\times32$};")
# ---------------- (c) the weighted sum and the update, on the left
cx0 = 1.2
lines.append(f"\\node[ttl, anchor=south] at ({cx0 + BW / 2 + 0.3},{gy + 1.25}) {{\\rl{{(ج) جمع وزن‌دار در $v$}}}};")
lines.append(f"\\node[font=\\footnotesize, anchor=south] at ({cx0 + BW / 2},{ytop(0) + BH + 0.08}) "
             r"{$\sum_{e\to v}\boldsymbol{\alpha}_e\odot\mathbf{X}^{\mathrm{m}}_e$};")
for h in range(H):
    lines += block(cx0, ytop(h), h, [agg[h][c] for c in range(K)], shade=0.4)
lines.append(f"\\draw[-{{Stealth[length=2.2mm]}}, black!60, line width=1pt] ({bx0 - 1.75},{ytop(1) + 0.1}) -- ({cx0 + BW + 0.12},{ytop(1) + 0.1})"
             r" node[midway, above, font=\large] {$\sum$};")
# update chain below the sum
uy = ytop(3) - 0.62
lines.append(f"\\node[font=\\scriptsize, align=center, anchor=north, draw=eqblue, fill=eqbluel, rounded corners=2pt, inner sep=2.5pt]"
             f" (upd) at ({cx0 + BW / 2},{uy})"
             r" {$\mathbf{X}_v\leftarrow\mathbf{X}_v+\sigma\bigl(\mathrm{LN}(\mathbf{W}_{\mathrm{o}}(\,\cdot\,+\mathbf{W}_{\mathrm{self}}\mathbf{X}_v))\bigr)$};")
lines.append(f"\\draw[-{{Stealth[length=2mm]}}, black!60, line width=0.8pt] ({cx0 + BW / 2},{ytop(3) - 0.02}) -- (upd.north);")
# notes under the messages
lines.append(f"\\node[font=\\scriptsize, rtl, text width=7.2cm, anchor=north, align=right] at ({bx0 + step + BW / 2},{uy - 0.02})"
             r" {\centering وزن هر سر فقط در ۳۲ کانالِ همان سر ضرب می‌شود. وزن‌ها عددهای ناوردا هستند،"
             r" پس بردارها همچنان با قطعه می‌چرخند.\par};")
lines.append(r"\end{tikzpicture}")
lines.append(r"\end{document}")
open("Pic/Method/src/head_gating.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("wrote Pic/Method/src/head_gating.tex")
