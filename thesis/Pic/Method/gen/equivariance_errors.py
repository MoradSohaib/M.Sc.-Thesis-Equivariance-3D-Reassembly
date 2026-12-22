"""Writes Pic/Method/src/equivariance_errors.tex: measured equivariance error of each block (float64, random
rotations), against constructions that break equivariance. Values as measured for the dossier's figure.
Above the plot, a diagram of the test: the input is rotated and then passed through the block, or passed through
the block and then rotated, and the error is the largest difference of the two results.
usage: python3 Pic/Method/gen/equivariance_errors.py   (from the thesis folder)
"""
GROUPS = [  # (heading, colour, rows of (Persian label, error))
    ("بلوک‌های شبکه پیشنهادی", "eqblue", [
        ("لایه خطی برداری", 6.7e-16),
        ("تابع غیرخطی برداری", 1.8e-15),
        ("نرمال‌ساز لایه‌ای برداری", 4.4e-16),
        ("شبکه چندلایه برداری", 7.6e-16),
        ("دروازه مقیاس", 6.7e-16),
        ("خروجی ناوردا$^{\\ast}$", 3.6e-15),
        ("لایه درون‌قطعه‌ای", 5.2e-15),
        ("لایه میان‌قطعه‌ای، دوران خود قطعه", 8.9e-16),
        ("لایه میان‌قطعه‌ای، دوران قطعه دیگر$^{\\ast}$", 8.9e-16),
    ]),
    ("ساختارهای معمولی، برای مقایسه", "badred", [
        ("لایه خطی با بایاس", 4.3),
        ("\\lr{ReLU} روی هر مختصه", 1.9),
        ("نرمال‌سازی جداگانه هر مختصه", 7.0e-2),
        ("شبکه معمولی روی مختصات", 1.3),
        ("توجه برداری معمولی، دوران خود قطعه", 3.3),
        ("توجه برداری معمولی، دوران قطعه دیگر$^{\\ast}$", 4.1),
    ]),
]


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


# y positions from the top: a heading line, then the rows of the group, then a gap before the next heading
rows, heads, y = [], [], 0.0
for head, col, items in GROUPS:
    heads.append((head, col, y))
    y -= 1.0
    for lab, v in items:
        rows.append((lab, v, col, y))
        y -= 1.0
    y -= 0.6
ymin, ymax = y + 0.6 - 0.4, 0.6
blue = [r for r in rows if r[2] == "eqblue"]
blue_mid = (blue[0][3] + blue[-1][3]) / 2

out = [r"""\documentclass[border=3pt]{standalone}
\input{Pic/figpreamble}
\begin{document}
\begin{tikzpicture}
\begin{axis}[name=ax,
  width=10.0cm, height=9.6cm, xmode=log,
  xmin=1e-17, xmax=1e2, x dir=reverse, ymin=%(ymin)s, ymax=%(ymax)s,
  ytick={%(yt)s}, yticklabels={%(yl)s}, yticklabel pos=right, y tick label style={font=\small, anchor=west},
  xtick={1e-17,1e-14,1e-11,1e-8,1e-5,1e-2,1e1}, x tick label style={font=\footnotesize},
  xlabel={\rl{بیشترین خطا، مقیاس لگاریتمی}},
  xlabel style={font=\small}, axis x line*=bottom, axis y line*=right, axis line style={black!50}, tick style={black!50},
  enlarge y limits=false, clip=false,
]""" % {"ymin": f"{ymin:.2f}", "ymax": f"{ymax:.2f}", "yt": ",".join(f"{r[3]:.2f}" for r in rows),
        "yl": ",".join("{\\rl{" + r[0] + "}}" for r in rows)}]
for lab, v, col, y in rows:
    out.append(f"\\fill[{col}] (axis cs:1e-17,{y - 0.32:.2f}) rectangle (axis cs:{v},{y + 0.32:.2f});")
    out.append(f"\\node[font=\\scriptsize, anchor=east, text=black!75] at (axis cs:{v * 0.55},{y:.2f}) {{{sci(v)}}};")
for head, col, y in heads:
    out.append(f"\\node[font=\\small\\bfseries, text={col}!80!black, anchor=west] at (axis cs:1e-17,{y:.2f}) "
               f"{{\\rl{{{head}}}}};")
# the threshold of the automatic tests, from the first row to the last
top, bottom = rows[0][3] + 0.5, rows[-1][3] - 0.5
out.append(r"\draw[black!55, dash pattern=on 2pt off 2pt, line width=0.6pt] (axis cs:1e-10,%.2f) -- (axis cs:1e-10,%.2f);"
           % (bottom, top))
out.append(r"\node[font=\scriptsize, text=black!65, anchor=south] at (axis cs:1e-10,%.2f) {\rl{آستانه آزمون‌های خودکار، $10^{-10}$}};"
           % top)
# what the blue bars say, in the empty part of their rows
out.append(r"\node[font=\footnotesize, text=eqblue!80!black, align=center] at (axis cs:1e-4,%.2f) "
           r"{\rl{خطا در حد گرد کردن}\\ \rl{عددهای ۶۴ بیتی، پس این بلوک‌ها}\\ \rl{دقیقاً هم‌وردا هستند}};" % blue_mid)
out.append(r"\end{axis}")
# the test, above the plot: two ways from X to the output, which must give the same result
out.append(r"""\begin{scope}[shift={($(ax.north)+(0.9cm,1.95cm)$)}, every node/.style={font=\small},
  lab/.style={font=\scriptsize, text=black!65, above, inner sep=1.5pt},
  ar/.style={-{Stealth[length=2mm]}, line width=0.7pt, black!70}]
\node (x1) at (-3.9,0.55) {$\mathbf{X}$};
\node (r1) at (-1.5,0.55) {$\mathbf{X}\mathbf{R}^{\top}$};
\node (f1) at (1.2,0.55) {$f(\mathbf{X}\mathbf{R}^{\top})$};
\node (x2) at (-3.9,-0.55) {$\mathbf{X}$};
\node (r2) at (-1.5,-0.55) {$f(\mathbf{X})$};
\node (f2) at (1.2,-0.55) {$f(\mathbf{X})\,\mathbf{R}^{\top}$};
\draw[ar] (x1) -- node[lab] {\rl{دوران}} (r1);
\draw[ar] (r1) -- node[lab] {\rl{بلوک}} (f1);
\draw[ar] (x2) -- node[lab] {\rl{بلوک}} (r2);
\draw[ar] (r2) -- node[lab] {\rl{دوران}} (f2);
\draw[{Stealth[length=1.6mm]}-{Stealth[length=1.6mm]}, badred, line width=0.6pt] ($(f1.south)+(0.3,0)$) -- ($(f2.north)+(0.3,0)$);
\node[anchor=west, font=\footnotesize, text=black!75, align=right] at (2.3,0)
  {\rl{خطا، بیشترین اختلاف این دو}\\ \rl{با ورودی و دوران تصادفی}};
\node[font=\small\bfseries, text=black!75] at (-1.35,1.35) {\rl{آزمون هم‌وردایی، دو مسیر از ورودی تا خروجی}};
\node[font=\footnotesize, text=black!70] at (-1.35,-1.35)
  {\rl{$^{\ast}$ خروجی نباید تغییر کند، پس با $f(\mathbf{X})$ بدون دوران مقایسه می‌شود.}};
\end{scope}""")
out.append(r"\end{tikzpicture}")
out.append(r"\end{document}")
open("Pic/Method/src/equivariance_errors.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("wrote Pic/Method/src/equivariance_errors.tex")
