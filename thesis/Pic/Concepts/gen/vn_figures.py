"""Writes Pic/Concepts/src/vn_activation.tex and Pic/Concepts/src/vn_invariant.tex.

vn_activation: (a) the vector-neuron LeakyReLU on one channel, and the same input rotated: the decision
direction is computed from the input, so the decision rotates with it; (b) ReLU on coordinates does not
commute with a rotation. vn_invariant: the invariant read-out of six channels with three learned
directions, before and after a random rotation (float64; the largest difference is printed in the figure).
usage: python3 Pic/Concepts/gen/vn_figures.py   (from the thesis folder)
"""
import math, random

def rot2(v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def mul(k, a): return tuple(k * x for x in a)

HEAD = r"""\documentclass[border=3pt]{standalone}
\input{Pic/figpreamble}
\begin{document}
\begin{tikzpicture}[font=\small, vec/.style={-{Stealth[length=2.2mm]}, line width=1.1pt}, lab/.style={font=\scriptsize}]
"""
TAIL = "\\end{tikzpicture}\n\\end{document}\n"

# ------------------------------------------------------------------ activation
out = [HEAD]
S = 1.35                                     # cm per unit
def arrow(o, v, style, label=None, pos="above"):
    x0, y0 = o; x1, y1 = o[0] + S * v[0], o[1] + S * v[1]
    out.append(f"\\draw[vec, {style}] ({x0:.3f},{y0:.3f}) -- ({x1:.3f},{y1:.3f})"
               + (f" node[lab, {pos}] {{{label}}};" if label else ";"))
def vn_panel(o, deg, title):
    d = rot2((0.75, 0.75), deg); q1 = rot2((1.05, -0.15), deg); q2 = rot2((-0.55, -0.9), deg)
    a = 0.2
    nd = math.hypot(*d)
    q2p = sub(q2, mul((1 - a) * dot(q2, d) / nd ** 2, d))      # a = 0.2
    q20 = sub(q2, mul(dot(q2, d) / nd ** 2, d))                 # a = 0: projection on the plane
    perp = (-d[1] / nd, d[0] / nd)
    # half-space <q, d> >= 0, clipped to the panel
    out.append(f"\\begin{{scope}}\\clip ({o[0] - 1.75:.3f},{o[1] - 1.75:.3f}) rectangle ({o[0] + 1.75:.3f},{o[1] + 1.75:.3f});")
    far = 4.0
    P = [(o[0] + far * perp[0], o[1] + far * perp[1]), (o[0] + far * perp[0] + far * d[0] / nd, o[1] + far * perp[1] + far * d[1] / nd),
         (o[0] - far * perp[0] + far * d[0] / nd, o[1] - far * perp[1] + far * d[1] / nd), (o[0] - far * perp[0], o[1] - far * perp[1])]
    out.append("\\fill[outgreenl] " + " -- ".join(f"({x:.3f},{y:.3f})" for x, y in P) + " -- cycle;")
    out.append(f"\\draw[outgreen, dashed, line width=0.7pt] ({P[0][0]:.3f},{P[0][1]:.3f}) -- ({P[3][0]:.3f},{P[3][1]:.3f});")
    out.append("\\end{scope}")
    out.append(f"\\draw[black!25] ({o[0] - 1.75:.3f},{o[1] - 1.75:.3f}) rectangle ({o[0] + 1.75:.3f},{o[1] + 1.75:.3f});")
    arrow(o, d, "outgreen!80!black", r"$\mathbf{d}$", "above")
    arrow(o, q1, "eqblue", r"\rl{$\mathbf{v}_1$ بدون تغییر}", "below")
    out.append(f"\\draw[vec, black!45, densely dashed] ({o[0]:.3f},{o[1]:.3f}) -- ({o[0] + S * q2[0]:.3f},{o[1] + S * q2[1]:.3f}) node[lab, below, text=black!60] {{$\\mathbf{{v}}_2$}};")
    arrow(o, q2p, "badred", r"$\mathbf{v}'_2$", "left")
    out.append(f"\\draw[black!45, densely dotted] ({o[0] + S * q2[0]:.3f},{o[1] + S * q2[1]:.3f}) -- ({o[0] + S * q20[0]:.3f},{o[1] + S * q20[1]:.3f});")
    out.append(f"\\fill[invorange] ({o[0] + S * q20[0]:.3f},{o[1] + S * q20[1]:.3f}) circle (1.6pt);")
    out.append(f"\\node[lab, anchor=south, text width=3.6cm, rtl] at ({o[0]:.3f},{o[1] + 1.82:.3f}) {{\\centering {title}\\par}};")
def relu_panel(o, first_rotate, title):
    v = (0.9, -0.6); deg = 150
    out.append(f"\\fill[outgreenl] ({o[0]:.3f},{o[1]:.3f}) rectangle ({o[0] + 1.7:.3f},{o[1] + 1.7:.3f});")
    out.append(f"\\draw[black!25] ({o[0] - 1.75:.3f},{o[1] - 1.75:.3f}) rectangle ({o[0] + 1.75:.3f},{o[1] + 1.75:.3f});")
    out.append(f"\\draw[black!35, line width=0.4pt] ({o[0] - 1.7:.3f},{o[1]:.3f}) -- ({o[0] + 1.7:.3f},{o[1]:.3f}) ({o[0]:.3f},{o[1] - 1.7:.3f}) -- ({o[0]:.3f},{o[1] + 1.7:.3f});")
    out.append(f"\\draw[vec, black!45, densely dashed] ({o[0]:.3f},{o[1]:.3f}) -- ({o[0] + S * v[0]:.3f},{o[1] + S * v[1]:.3f}) node[lab, right, text=black!60] {{$\\mathbf{{v}}$}};")
    if first_rotate:
        rv = rot2(v, deg); r = (max(rv[0], 0), max(rv[1], 0))
        arrow(o, rv, "eqblue", r"$\mathbf{R}\mathbf{v}$", "left")
        arrow(o, r, "badred", r"$\mathrm{ReLU}(\mathbf{R}\mathbf{v})$", "right")
    else:
        r0 = (max(v[0], 0), max(v[1], 0)); r = rot2(r0, deg)
        arrow(o, r0, "invorange", r"$\mathrm{ReLU}(\mathbf{v})$", "above")
        arrow(o, r, "badred", r"$\mathbf{R}\,\mathrm{ReLU}(\mathbf{v})$", "above")
    out.append(f"\\node[lab, anchor=south, text width=3.6cm, rtl] at ({o[0]:.3f},{o[1] + 1.82:.3f}) {{\\centering {title}\\par}};")
vn_panel((13.85, 0), 0, r"یک کانال و جهت تصمیم $\mathbf{d}=\mathbf{W}_d\mathbf{V}$")
vn_panel((9.95, 0), 70, r"همان ورودی پس از دوران، تصمیم با آن می‌چرخد")
relu_panel((5.65, 0), True, r"اول دوران، سپس \lr{ReLU} روی مختصات")
relu_panel((1.75, 0), False, r"اول \lr{ReLU} روی مختصات، سپس دوران")
out.append(r"\node[font=\small\bfseries, anchor=south] at (11.9,2.62) {\rl{(الف) تابع غیرخطی برداری}};")
out.append(r"\node[font=\small\bfseries, anchor=south] at (3.7,2.62) {\rl{(ب) \lr{ReLU} روی تک‌تک مختصات}};")
out.append(r"\draw[black!20, line width=0.5pt] (7.8,-1.9) -- (7.8,3.05);")
out.append(r"\node[lab, anchor=north, text width=7.6cm, rtl] at (11.9,-1.85) {\centering ناحیه سبز نیم‌فضای $\langle\mathbf{v},\mathbf{d}\rangle\ge0$ است. بردار $\mathbf{v}_2$ بیرون آن است و با $a=0.2$ به $\mathbf{v}'_2$ تبدیل می‌شود. نقطه نارنجی حالت $a=0$ را نشان می‌دهد.\par};")
out.append(r"\node[lab, anchor=north, text width=7.4cm, rtl] at (3.7,-1.85) {\centering دو بردار قرمز با هم برابر نیستند، چون \lr{ReLU} روی مختصات به محورهای دستگاه مختصات بستگی دارد. ناحیه سبز جایی است که \lr{ReLU} بردار را تغییر نمی‌دهد.\par};")
out.append(TAIL)
open("Pic/Concepts/src/vn_activation.tex", "w", encoding="utf-8").write("\n".join(out))

# ------------------------------------------------------------------ invariant read-out
random.seed(5)
C, K = 6, 3
X = [[random.gauss(0, 0.6) for _ in range(3)] for _ in range(C)]
Wu = [[random.gauss(0, 0.45) for _ in range(C)] for _ in range(K)]
U = [[sum(Wu[k][c] * X[c][i] for c in range(C)) for i in range(3)] for k in range(K)]
def g(X, U):
    return [[dot(X[c], U[k]) for k in range(K)] + [math.sqrt(dot(X[c], X[c]))] for c in range(C)]
# a random rotation (unit quaternion)
q = [random.gauss(0, 1) for _ in range(4)]; nq = math.sqrt(sum(t * t for t in q)); w, x, y, z = [t / nq for t in q]
R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
XR = [[dot(row, R[i]) for i in range(3)] for row in X]               # rows times R^T
UR = [[dot(row, R[i]) for i in range(3)] for row in U]
G0, G1 = g(X, U), g(XR, UR)
diff = max(abs(a - b) for r0, r1 in zip(G0, G1) for a, b in zip(r0, r1))
m = max(abs(v) for r in G0 for v in r)
out = [HEAD]
cw, ch = 0.95, 0.46
def table(x0, y0, G, title):
    out.append(f"\\node[font=\\small, anchor=south] at ({x0 + 2 * cw:.3f},{y0 + 0.62:.3f}) {{{title}}};")
    heads = [r"$\mathbf{u}_1$", r"$\mathbf{u}_2$", r"$\mathbf{u}_3$", r"$\|\mathbf{x}_c\|$"]
    for k, h in enumerate(heads):
        out.append(f"\\node[lab] at ({x0 + (k + 0.5) * cw:.3f},{y0 + 0.25:.3f}) {{{h}}};")
    for c in range(C):
        out.append(f"\\node[lab, anchor=east] at ({x0 - 0.05:.3f},{y0 - (c + 0.5) * ch:.3f}) {{$c={c + 1}$}};")
        for k in range(K + 1):
            v = G[c][k]; t = min(abs(v) / m, 1.0)
            col = ("badred" if v > 0 else "eqblue") + f"!{int(8 + 70 * t)}"
            out.append(f"\\fill[{col}] ({x0 + k * cw:.3f},{y0 - c * ch:.3f}) rectangle ({x0 + (k + 1) * cw:.3f},{y0 - (c + 1) * ch:.3f});")
            txt = "white" if t > 0.6 else "black"
            out.append(f"\\node[lab, text={txt}] at ({x0 + (k + 0.5) * cw:.3f},{y0 - (c + 0.5) * ch:.3f}) {{${v:+.2f}$}};")
    out.append(f"\\draw[white, line width=1.2pt] ({x0 + 3 * cw:.3f},{y0:.3f}) -- ({x0 + 3 * cw:.3f},{y0 - C * ch:.3f});")
table(8.6, 0, G0, r"\rl{ورودی $\mathbf{X}$}")
table(1.4, 0, G1, r"\rl{ورودی چرخانده‌شده $\mathbf{X}\mathbf{R}^\top$}")
out.append(f"\\draw[-{{Stealth[length=2.6mm]}}, invorange!90!black, line width=0.9pt] (8.15,{-C * ch / 2:.3f}) -- (5.55,{-C * ch / 2:.3f}) node[midway, above, lab] {{\\rl{{دوران با $\\mathbf{{R}}$}}}};")
e = int(math.floor(math.log10(diff))) if diff > 0 else -16
mant = diff / 10 ** e
out.append(f"\\node[lab, anchor=north, text width=12cm, rtl] at (6.85,{-C * ch - 0.15:.3f}) {{\\centering ضرب داخلی هر کانال $\\mathbf{{x}}_c$ با سه جهت یادگرفتنی $\\mathbf{{U}}=\\mathbf{{W}}_u\\mathbf{{X}}$ و طول هر کانال. "
           f"بیشترین اختلاف دو جدول ${mant:.1f}\\times10^{{{e}}}$ است.\\par}};")
out.append(TAIL)
open("Pic/Concepts/src/vn_invariant.tex", "w", encoding="utf-8").write("\n".join(out))
print("max difference", diff)
