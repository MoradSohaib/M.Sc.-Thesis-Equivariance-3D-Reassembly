"""Writes Pic/Results/src/matchability.tex and Pic/Results/src/edge_sweep.tex from the analysis and campaign
tables of the reported model (data folder of the dossier).
usage: python3 Pic/Results/gen/analysis_plots.py DATA_DIR   (from the thesis folder)
"""
import csv, sys, re, os
D = sys.argv[1]
HEAD = "\\documentclass[border=3pt]{standalone}\n\\input{Pic/figpreamble}\n\\begin{document}\n\\begin{tikzpicture}\n"
TAIL = "\\end{tikzpicture}\n\\end{document}\n"

# ---------------------------------------------------------------- matchability
LAYERS = ["input", "intra 3", "intra 6", "global", "cross 1", "intra 7", "cross 2", "intra 8", "cross 3", "intra 9", "embedding"]
LFA = ["ورودی", "درون ۳", "درون ۶", "زمینه", "میان ۱", "درون ۷", "میان ۲", "درون ۸", "میان ۳", "درون ۹", "توصیفگر"]
GROUPS = [("Breaking Bad", r"\lr{Breaking Bad}", "eqblue", "*"), ("synthetic bones", "استخوان شبیه‌سازی‌شده", "outgreen", "square*"),
          ("Fantastic Breaks", r"\lr{Fantastic Breaks}", "invorange", "triangle*"), ("ceramics (Fractura)", r"سرامیک \lr{Fractura}", "headD", "diamond*"),
          ("bone_real", "استخوان خوک", "badred", "pentagon*"), ("bones (Fractura)", r"استخوان \lr{Fractura}", "black!75", "*"),
          ("eggs (Fractura)", "پوسته تخم‌مرغ", "black!40", "o")]
def table(name):
    return {r["group"]: r for r in csv.DictReader(open(os.path.join(D, "analysis", name)))}
out = [HEAD, r"""\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.3cm},
  width=7.9cm, height=6.0cm, ymode=log, ymin=1e-4, ymax=1.3, xmin=-0.4, xmax=10.4,
  xtick={0,...,10}, xticklabels={%s}, x tick label style={font=\scriptsize, rotate=60, anchor=north east, inner sep=1pt},
  y tick label style={font=\scriptsize}, ytick={1e-4,1e-3,1e-2,1e-1,1},
  title style={font=\footnotesize\bfseries}, axis lines*=left, axis line style={black!50}, tick style={black!50},
  every axis plot/.append style={line width=0.8pt, mark size=1.4pt}]""" % ",".join("{\\rl{" + l + "}}" for l in LFA)]
for k, (fname, title) in enumerate([("hit_rate_oracle.csv", "(ب) توکن‌ها و نامزدها از شکست واقعی"),
                                    ("hit_rate_head_tokens.csv", "(الف) اجرای عادی روش")]):
    T = table(fname)
    opts = f"title={{\\rl{{{title}}}}}"
    if k == 0:
        opts += r", ylabel={\rl{نرخ اصابت}}, ylabel style={font=\footnotesize}"
    if k == 1:
        opts += r", legend to name=mleg, legend columns=4, legend style={draw=none, font=\scriptsize, /tikz/every even column/.append style={column sep=3mm}}"
    out.append(f"\\nextgroupplot[{opts}]")
    for x in (4, 6, 8):
        out.append(f"\\fill[eqblue!8] (axis cs:{x - 0.4},1e-4) rectangle (axis cs:{x + 0.4},1.3);")
    for g, lab, col, mark in GROUPS:
        r = T[g]
        pts = " ".join(f"({i},{max(float(r[l]), 1e-4):.5g})" for i, l in enumerate(LAYERS))
        out.append(f"\\addplot[{col}, mark={mark}] coordinates {{{pts}}};")
        if k == 1:
            out.append(f"\\addlegendentry{{\\rl{{{lab}}}}}")
out.append(r"\end{groupplot}")
out.append(r"\node[anchor=north] at ($(group c1r1.south east)!0.5!(group c2r1.south west)+(0,-1.45)$) {\pgfplotslegendfromname{mleg}};")
out.append(TAIL)
open("Pic/Results/src/matchability.tex", "w", encoding="utf-8").write("\n".join(out))

# ---------------------------------------------------------------- edge sweep
R = list(csv.DictReader(open(os.path.join(D, "campaign", "results.csv"))))
def val(s):
    m = re.match(r"\s*([0-9.]+)\s*±\s*([0-9.]+)", s or "")
    return (float(m.group(1)), float(m.group(2))) if m else None
EDGES = ["0.005", "0.0075", "0.010", "0.0125", "0.015", "0.0175", "0.020"]
def sweep(test_set, scenes):
    pred, true = [], []
    for e in EDGES:
        rows = [r for r in R if r["test_set"] == test_set and r["preparation"] == f"isotropic remesh {e}"
                and r["setting"] == "default" and r["scenes"] == scenes]
        if rows:
            p, t = val(rows[0]["predicted"]), val(rows[0]["true_breaks"])
            if p: pred.append((float(e), *p))
            if t: true.append((float(e), *t))
    star = [r for r in R if r["test_set"] == test_set and r["preparation"] == "training remesher 0.015" and r["setting"] == "default"]
    return pred, true, (val(star[0]["predicted"]) if star else None)
PANELS = [("Fractura bone_synthetic", "100", r"\rl{استخوان شبیه‌سازی‌شده}\\\rl{۱۰۰ شیء از ۳۴۷}"),
          ("Fractura bone_real", "18", r"\rl{استخوان خوک \lr{Fractura}}\\\rl{۱۸ شیء}"),
          ("Fractura real", "27", r"\rl{اشیای واقعی \lr{Fractura}}\\\rl{۲۷ شیء}"),
          ("Fantastic Breaks", "150", r"\lr{Fantastic Breaks}\\\rl{۱۵۰ شیء}")]
names = sorted({r["test_set"] for r in R})
out = [HEAD, r"""\begin{groupplot}[group style={group size=4 by 1, horizontal sep=0.55cm, y descriptions at=edge left},
  width=4.75cm, height=4.6cm, ymin=0, ymax=1.05, xmin=0.004, xmax=0.021, xtick={0.005,0.01,0.015,0.02},
  xticklabels={$0.005$,$0.010$,$0.015$,$0.020$}, tick label style={font=\scriptsize},
  title style={font=\footnotesize\bfseries, align=center}, axis lines*=left, axis line style={black!50}, tick style={black!50},
  scaled x ticks=false, xlabel={\rl{طول یال بازمش‌بندی}}, xlabel style={font=\footnotesize},
  every axis plot/.append style={line width=0.8pt, mark size=1.5pt},
  error bars/y dir=both, error bars/y explicit, error bars/error bar style={line width=0.5pt}]"""]
for i, (ts, sc, title) in enumerate(PANELS):
    ts_real = [n for n in names if n.startswith(ts[:18])][0]
    pred, true, star = sweep(ts_real, sc)
    opts = f"title={{{title}}}"
    if i == 3:
        opts += r", legend style={at={(0.03,0.03)}, anchor=south west, draw=none, fill=white, font=\scriptsize, cells={anchor=east}, legend cell align=right}"
    if i == 0:
        opts += r", ylabel={\rl{دقت قطعه}}, ylabel style={font=\footnotesize}"
    out.append(f"\\nextgroupplot[{opts}]")
    out.append("\\addplot[eqblue, mark=*] coordinates {" + " ".join(f"({e},{m}) +- (0,{s})" for e, m, s in pred) + "};")
    out.append("\\addplot[invorange, mark=square*] coordinates {" + " ".join(f"({e},{m}) +- (0,{s})" for e, m, s in true) + "};")
    if star:
        out.append(f"\\addplot[only marks, mark=star, mark size=3pt, headD, line width=1pt, forget plot] coordinates {{(0.015,{star[0]})}};")
    if ts.endswith("synthetic"):
        out.append(r"\draw[outgreen, dashed, line width=0.7pt] (axis cs:0.004,0.857) -- (axis cs:0.021,0.857);")
        out.append(r"\node[font=\scriptsize, text=outgreen!70!black, anchor=south] at (axis cs:0.0125,0.86) {\rl{پاک‌سازی بدون بازمش‌بندی}};")
        allp = [(float(e), *val(r["predicted"])) for e in EDGES for r in R if r["test_set"] == ts_real and r["scenes"] == "347"
                and r["preparation"] == f"isotropic remesh {e}" and r["setting"] == "default"]
        out.append("\\addplot[only marks, mark=diamond*, mark size=1.8pt, eqblue!60, forget plot] coordinates {" + " ".join(f"({e},{m})" for e, m, s in allp) + "};")
    if i == 3:
        out.append(r"\addlegendentry{\rl{شکست پیش‌بینی‌شده}}")
        out.append(r"\addlegendentry{\rl{شکست واقعی}}")
out.append(r"\end{groupplot}")
out.append(TAIL)
open("Pic/Results/src/edge_sweep.tex", "w", encoding="utf-8").write("\n".join(out))
print("ok")
