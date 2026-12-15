"""Writes Pic/Method/src/equivariance_errors.tex: measured equivariance error of each block (float64, random
rotations), against constructions that break equivariance. Values as measured for the dossier's figure.
usage: python3 Pic/Method/gen/equivariance_errors.py   (from the thesis folder)
"""
ROWS = [  # (Persian label, error, breaks equivariance)
    ("لایه خطی برداری", 6.7e-16, False),
    ("تابع غیرخطی برداری", 1.8e-15, False),
    ("نرمال‌ساز لایه‌ای برداری", 4.4e-16, False),
    ("شبکه چندلایه برداری", 7.6e-16, False),
    ("دروازه مقیاس", 6.7e-16, False),
    ("خروجی ناوردا (ناوردایی)", 3.6e-15, False),
    ("لایه درون‌قطعه‌ای", 5.2e-15, False),
    ("لایه میان‌قطعه‌ای، دوران قطعه خود", 8.9e-16, False),
    ("لایه میان‌قطعه‌ای، دوران قطعه دیگر", 8.9e-16, False),
    ("لایه خطی با بایاس", 4.3, True),
    ("\\lr{ReLU} روی هر مختصه", 1.9, True),
    ("نرمال‌سازی جداگانه هر مختصه", 7.0e-2, True),
    ("شبکه معمولی روی مختصات", 1.3, True),
    ("توجه برداری ساده، دوران قطعه خود", 3.3, True),
    ("توجه برداری ساده، دوران قطعه دیگر", 4.1, True),
]
def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"
n = len(ROWS)
out = [r"""\documentclass[border=3pt]{standalone}
\input{Pic/figpreamble}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
  width=12.0cm, height=8.4cm, xmode=log,
  xmin=1e-17, xmax=1e2, x dir=reverse, ymin=-0.7, ymax=%(ymax)s,
  ytick={%(yt)s}, yticklabels={%(yl)s}, yticklabel pos=right, y tick label style={font=\small, anchor=west},
  xtick={1e-17,1e-14,1e-11,1e-8,1e-5,1e-2,1e1}, x tick label style={font=\footnotesize},
  xlabel={\rl{بیشترین خطا، $\max\bigl|f(\mathbf{X}\mathbf{R}^\top)-f(\mathbf{X})\mathbf{R}^\top\bigr|$}},
  xlabel style={font=\small}, axis x line*=bottom, axis y line*=right, axis line style={black!50}, tick style={black!50},
  enlarge y limits=false, clip=false,
]""" % {"ymax": n - 0.3, "yt": ",".join(str(i) for i in range(n)),
        "yl": ",".join("{\\rl{" + r[0] + "}}" for r in reversed(ROWS))}]
for i, (lab, v, bad) in enumerate(reversed(ROWS)):
    col = "badred" if bad else "eqblue"
    out.append(f"\\fill[{col}] (axis cs:1e-17,{i - 0.32}) rectangle (axis cs:{v},{i + 0.32});")
    out.append(f"\\node[font=\\scriptsize, anchor=east, text=black!75] at (axis cs:{v * 0.55},{i}) {{{sci(v)}}};")
out.append(r"\draw[black!55, dash pattern=on 2pt off 2pt, line width=0.6pt] (axis cs:1e-10,-0.7) -- (axis cs:1e-10,%s);" % (n - 0.3))
out.append(r"\node[font=\scriptsize, text=black!65, anchor=south west, align=left] at (axis cs:1e-10,%s) {\rl{آستانه آزمون‌ها، $10^{-10}$}};" % (n - 0.3))
out.append(r"\end{axis}")
out.append(r"\end{tikzpicture}")
out.append(r"\end{document}")
open("Pic/Method/src/equivariance_errors.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("wrote Pic/Method/src/equivariance_errors.tex")
