"""Writes Pic/Method/src/tokens.tex: token selection for one object.

Left: the quota of each fragment (budget B = 2048), computed exactly as in the text: eligible vertices
(p_v > 0.5), eight likeliest vertices for a fragment with none, proportional floors (at least one, at most
the count), then the largest remainders. Right: farthest point sampling of the tokens inside one fragment,
starting from the eligible vertex farthest from their centroid.
usage: python3 Pic/Method/gen/tokens.py   (from the thesis folder)
"""
import math, random

B = 2048
eligible = [1450, 780, 120, 0]
n = [e if e > 0 else 8 for e in eligible]                       # fallback: eight likeliest vertices
tot = sum(n)
quota = [min(max(1, math.floor(k * B / tot)), k) for k in n]
rem = sorted(range(len(n)), key=lambda i: -(n[i] * B / tot - math.floor(n[i] * B / tot)))
left = B - sum(quota)
for i in rem:
    if left == 0:
        break
    if quota[i] < n[i]:
        quota[i] += 1; left -= 1
T = sum(quota)
pairs = sum(t * (T - t) for t in quota)
assert T == B

def fa(x):                                    # Persian digits with a thousands separator
    return str(x).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))

out = [r"""\documentclass[border=3pt]{standalone}
\input{Pic/figpreamble}
\begin{document}
\begin{tikzpicture}[font=\small, lab/.style={font=\scriptsize, text=black!75}]"""]
# ---------------------------------------------------------------- quota bars (RTL: bars grow to the left)
x0, w, top, row = 9.6, 4.4 / max(n), 4.3, 0.92
out.append(r"\node[font=\small\bfseries, anchor=north east] at (10.6,5.35) {\rl{(الف) سهم هر قطعه از $B=2048$ توکن}};")
for i, (e, k, q) in enumerate(zip(eligible, n, quota)):
    y = top - i * row
    out.append(f"\\node[anchor=west, font=\\small] at ({x0 + 0.12},{y - 0.17:.2f}) {{\\rl{{قطعه {fa(i + 1)}}}}};")
    out.append(f"\\fill[black!12] ({x0 - k * w:.3f},{y:.3f}) rectangle ({x0},{y - 0.28:.3f});")
    out.append(f"\\fill[invorange] ({x0 - q * w:.3f},{y - 0.08:.3f}) rectangle ({x0},{y - 0.2:.3f});")
    if e > 0:
        txt = f"{fa(e)} رأس واجد شرایط، {fa(q)} توکن"
    else:
        txt = f"بدون رأس واجد شرایط، {fa(k)} رأس محتمل‌تر، {fa(q)} توکن"
    out.append(f"\\node[lab, anchor=east] at ({x0 - max(k * w, 0.05) - 0.08:.3f},{y - 0.14:.3f}) {{\\rl{{{txt}}}}};")
out.append(f"\\draw[black!40, line width=0.5pt] ({x0},{top + 0.12}) -- ({x0},{top - 3 * row - 0.4});")
out.append(f"\\node[lab, anchor=north east, text width=9.4cm, rtl] at (10.6,{top - 3 * row - 0.45:.2f}) "
           f"{{سهم هر قطعه متناسب با تعداد رأس‌های واجد شرایط آن است و باقی‌مانده به بزرگ‌ترین کسرها می‌رسد. "
           f"تعداد جفت‌های توجه $\\sum_f t_f(T-t_f)=" + f"{pairs:,}".replace(",", "{,}") + "$ است که از $T^2$ کمتر است.\\par};")
# ---------------------------------------------------------------- farthest point sampling inside one fragment
random.seed(11)
cx, cy, R = 13.45, 2.55, 1.55
pts = []
while len(pts) < 170:
    x, y = random.uniform(-1, 1), random.uniform(-1, 1)
    r = math.hypot(x, y); a = math.atan2(y, x)
    lim = 0.78 + 0.18 * math.sin(3 * a) + 0.08 * math.cos(5 * a)
    if r < lim:
        pts.append((cx + R * x * 1.15, cy + R * y * 0.95))
mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
first = max(range(len(pts)), key=lambda i: (pts[i][0] - mx) ** 2 + (pts[i][1] - my) ** 2)
chosen = [first]; d = [math.dist(p, pts[first]) for p in pts]
while len(chosen) < 14:
    j = max(range(len(pts)), key=lambda i: d[i]); chosen.append(j)
    d = [min(d[i], math.dist(pts[i], pts[j])) for i in range(len(pts))]
out.append(r"\node[font=\small\bfseries, anchor=north] at (13.45,5.35) {\rl{(ب) پخش توکن‌ها در یک قطعه}};")
out.append(f"\\draw[black!30, fill=black!3, line width=0.5pt] plot[smooth cycle, tension=0.8] coordinates {{"
           + " ".join(f"({cx + R * 1.15 * (0.86 + 0.18 * math.sin(3 * a) + 0.08 * math.cos(5 * a)) * math.cos(a):.3f},"
                      f"{cy + R * 0.95 * (0.86 + 0.18 * math.sin(3 * a) + 0.08 * math.cos(5 * a)) * math.sin(a):.3f})"
                      for a in [2 * math.pi * k / 24 for k in range(24)]) + "};")
for i, (x, y) in enumerate(pts):
    if i not in chosen:
        out.append(f"\\fill[black!35] ({x:.3f},{y:.3f}) circle (0.9pt);")
out.append(f"\\draw[black!60, line width=0.5pt] ({mx - 0.09:.3f},{my:.3f}) -- ({mx + 0.09:.3f},{my:.3f}) ({mx:.3f},{my - 0.09:.3f}) -- ({mx:.3f},{my + 0.09:.3f});")
for r_, j in enumerate(chosen):
    x, y = pts[j]
    out.append(f"\\fill[invorange, draw=white, line width=0.4pt] ({x:.3f},{y:.3f}) circle (2.4pt);")
    if r_ < 4:
        out.append(f"\\node[font=\\tiny\\bfseries, text=invorange!70!black, above right=-1pt] at ({x:.3f},{y:.3f}) {{{fa(r_ + 1)}}};")
x, y = pts[first]
out.append(f"\\draw[black!50, densely dotted, line width=0.5pt] ({mx:.3f},{my:.3f}) -- ({x:.3f},{y:.3f});")
out.append(r"\node[lab, anchor=north, text width=4.6cm, rtl] at (13.45,0.75) {\centering نمونه‌برداری از دورترین رأس نسبت به مرکز (+) شروع می‌شود و هر توکن بعدی دورترین رأس از توکن‌های قبلی است.\par};")
out.append(r"\draw[black!20, line width=0.5pt] (11.0,0.1) -- (11.0,5.3);")
out.append(r"\end{tikzpicture}")
out.append(r"\end{document}")
open("Pic/Method/src/tokens.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("quota", quota, "pairs", pairs)
