"""Writes Pic/Results/src/matchability.tex and Pic/Results/src/edge_sweep.tex from the CPU campaign of the reported
model (epoch 384): Pic/Results/data/analysis400.json (inside-the-network analysis, one entry per group) and
Pic/Results/data/campaign_summary.csv / campaign_scenes.csv (every evaluation, and every scene of it), and for the
edge sweep's grey line Pic/Results/data/noaug400.csv (the model trained without augmentation, notebook 11's GPU run).
usage: python3 Pic/Results/gen/campaign_plots.py   (from the thesis folder)
"""
import csv
import json
import math

HEAD = "\\documentclass[border=3pt]{standalone}\n\\input{Pic/figpreamble}\n\\begin{document}\n\\begin{tikzpicture}\n"
TAIL = "\\end{tikzpicture}\n\\end{document}\n"

# ---------------------------------------------------------------- matchability
LAYERS = ["input", "intra 3", "intra 6", "global", "cross 1", "intra 7", "cross 2", "intra 8", "cross 3", "intra 9",
          "embedding"]
LFA = ["ورودی", "درون ۳", "درون ۶", "زمینه", "میان ۱", "درون ۷", "میان ۲", "درون ۸", "میان ۳", "درون ۹", "توصیفگر"]
GROUPS = [("Breaking Bad", r"\lr{Breaking Bad}", "eqblue", "*"), ("synthetic bones", "استخوان شبیه‌سازی‌شده", "outgreen", "square*"),
          ("Fantastic Breaks", r"\lr{Fantastic Breaks}", "invorange", "triangle*"), ("ceramics (Fractura)", r"سرامیک \lr{Fractura}", "headD", "diamond*"),
          ("bone_real", "استخوان خوک", "badred", "pentagon*"), ("bones (Fractura)", r"استخوان \lr{Fractura}", "black!75", "*"),
          ("eggs (Fractura)", "پوسته تخم‌مرغ", "black!40", "o")]
A = json.load(open("Pic/Results/data/analysis400.json"))
out = [HEAD, r"""\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.3cm},
  width=7.9cm, height=6.0cm, ymode=log, ymin=1e-4, ymax=1.3, xmin=-0.4, xmax=10.4,
  xtick={0,...,10}, xticklabels={%s}, x tick label style={font=\scriptsize, rotate=60, anchor=north east, inner sep=1pt},
  y tick label style={font=\scriptsize}, ytick={1e-4,1e-3,1e-2,1e-1,1},
  title style={font=\footnotesize\bfseries}, axis lines*=left, axis line style={black!50}, tick style={black!50},
  every axis plot/.append style={line width=0.8pt, mark size=1.4pt}]""" % ",".join("{\\rl{" + l + "}}" for l in LFA)]
for k, (mode, title) in enumerate([("oracle", "(ب) توکن‌ها و نامزدها از شکست واقعی"), ("normal", "(الف) اجرای عادی روش")]):
    opts = f"title={{\\rl{{{title}}}}}"
    if k == 0:
        opts += r", ylabel={\rl{نرخ اصابت}}, ylabel style={font=\footnotesize}"
    if k == 1:
        opts += r", legend to name=mleg, legend columns=4, legend style={draw=none, font=\scriptsize, /tikz/every even column/.append style={column sep=3mm}}"
    out.append(f"\\nextgroupplot[{opts}]")
    for x in (4, 6, 8):
        out.append(f"\\fill[eqblue!8] (axis cs:{x - 0.4},1e-4) rectangle (axis cs:{x + 0.4},1.3);")
    for g, lab, col, mark in GROUPS:
        r = A[g]["hit_rate"][mode]
        pts = " ".join(f"({i},{max(float(r[l]), 1e-4):.5g})" for i, l in enumerate(LAYERS))
        out.append(f"\\addplot[{col}, mark={mark}] coordinates {{{pts}}};")
        if k == 1:
            out.append(f"\\addlegendentry{{\\rl{{{lab}}}}}")
out.append(r"\end{groupplot}")
out.append(r"\node[anchor=north] at ($(group c1r1.south east)!0.5!(group c2r1.south west)+(0,-1.45)$) {\pgfplotslegendfromname{mleg}};")
out.append(TAIL)
open("Pic/Results/src/matchability.tex", "w", encoding="utf-8").write("\n".join(out))

# ---------------------------------------------------------------- edge sweep
S = list(csv.DictReader(open("Pic/Results/data/campaign_summary.csv")))
P = list(csv.DictReader(open("Pic/Results/data/campaign_scenes.csv")))
EDGES = ["0.0075", "0.010", "0.0125", "0.015", "0.0175", "0.020"]
NOAUG = list(csv.DictReader(open("Pic/Results/data/noaug400.csv")))


def noaug_point(subset, edge, labels):
    """The model without augmentation at one edge length (its reported run where that is the set's preparation)."""
    hits = [r for r in NOAUG if r["set"] == subset and r["labels"] == labels and r["edge"]
            and abs(float(r["edge"]) - float(edge)) < 1e-9 and r["run"] in ("reported", r["preparation"])]
    return (float(hits[0]["noaug_PA"]), float(hits[0]["noaug_PA_se"]), int(hits[0]["assemblies"])) if hits else None


def row(dataset, name, labels, variant="default"):
    hits = [r for r in S if r["dataset"] == dataset and r["set"] == name and r["group"] == "2-20"
            and r["labels"] == labels and r["variant"] == variant]
    return (float(hits[0]["PA"]), float(hits[0]["PA_se"]), int(hits[0]["scenes"])) if hits else None


def restricted(dataset, name, labels, keep):
    """PA ± s.e. of an evaluation over the scenes in keep (object names)."""
    pa = [float(r["PA"]) for r in P if r["dataset"] == dataset and r["set"] == name and r["group"] == "2-20"
          and r["labels"] == labels and r["variant"] == "default" and r["scene"] in keep]
    if not pa:
        return None
    m = sum(pa) / len(pa)
    se = math.sqrt(sum((x - m) ** 2 for x in pa) / max(len(pa) - 1, 1) / len(pa))
    return m, se, len(pa)


def point(subset, edge, labels):
    """The sweep point of a set: its paper preparation from the scans' evaluation, else the preparations'."""
    paper = {"fractura_real": "fractura_iso0.015", "bone_real": "fractura_iso0.0125", "fantastic_breaks": "fb_iso0.0075"}
    prep = (f"fb_iso{edge}" if subset == "fantastic_breaks" else f"fractura_iso{edge}")
    if paper.get(subset) == prep:
        return row("scans", subset, labels)
    return row("preparations", f"{subset}@{prep}", labels)


PANELS = [("bone_synthetic", r"\rl{استخوان شبیه‌سازی‌شده}\\\rl{%s ترکیب}"),
          ("bone_real", r"\rl{استخوان خوک \lr{Fractura}}\\\rl{%s شیء}"),
          ("fractura_real", r"\rl{اشیای واقعی \lr{Fractura}}\\\rl{%s شیء}"),
          ("fantastic_breaks", r"\lr{Fantastic Breaks}\\\rl{%s شیء}")]
FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
out = [HEAD, r"""\begin{groupplot}[group style={group size=4 by 1, horizontal sep=0.55cm, y descriptions at=edge left},
  width=4.75cm, height=4.6cm, ymin=0, ymax=1.05, xmin=0.0062, xmax=0.0213, xtick={0.0075,0.01,0.0125,0.015,0.0175,0.02},
  xticklabels={$0.0075$,,$0.0125$,,$0.0175$,}, tick label style={font=\scriptsize},
  title style={font=\footnotesize\bfseries, align=center}, axis lines*=left, axis line style={black!50}, tick style={black!50},
  scaled x ticks=false, xlabel={\rl{طول یال بازمش‌بندی}}, xlabel style={font=\footnotesize},
  every axis plot/.append style={line width=0.8pt, mark size=1.5pt},
  error bars/y dir=both, error bars/y explicit, error bars/error bar style={line width=0.5pt}]"""]
for i, (subset, title) in enumerate(PANELS):
    pred = [(float(e), *point(subset, e, "predicted")) for e in EDGES if point(subset, e, "predicted")]
    true = [(float(e), *point(subset, e, "true")) for e in EDGES if point(subset, e, "true")]
    n = max(p[3] for p in pred)
    assert all(p[3] == n for p in pred + true), (subset, [p[3] for p in pred + true])   # every point on all of them
    title = title % str(n).translate(FA)
    opts = f"title={{{title}}}"
    if i == 3:
        # above the grey line of the model without augmentation, below the reported model's lines
        opts += r", legend style={at={(0.03,0.09)}, anchor=south west, draw=none, fill=white, fill opacity=0.85, text opacity=1, font=\scriptsize, cells={anchor=east}, legend cell align=right}"
    if i == 0:
        opts += r", ylabel={\rl{دقت قطعه}}, ylabel style={font=\footnotesize}"
    out.append(f"\\nextgroupplot[{opts}]")
    out.append("\\addplot[eqblue, mark=*] coordinates {" + " ".join(f"({e},{m:.3f}) +- (0,{s:.3f})" for e, m, s, _ in pred) + "};")
    out.append("\\addplot[invorange, mark=square*] coordinates {" + " ".join(f"({e},{m:.3f}) +- (0,{s:.3f})" for e, m, s, _ in true) + "};")
    without = [(float(e), *noaug_point(subset, e, "predicted")) for e in EDGES if noaug_point(subset, e, "predicted")]
    assert len(without) == len(EDGES) and all(p[3] == n for p in without), (subset, without)
    out.append("\\addplot[black!45, densely dashed, mark=o, mark options={solid}] coordinates {"
               + " ".join(f"({e},{m:.3f}) +- (0,{s:.3f})" for e, m, s, _ in without) + "};")
    thin = "fb_thin0.015" if subset == "fantastic_breaks" else "fractura_thin0.015"
    star = row("preparations", f"{subset}@{thin}+train0.015", "predicted")
    if star:
        out.append(f"\\addplot[only marks, mark=star, mark size=3pt, headD, line width=1pt, forget plot] coordinates {{(0.015,{star[0]:.3f})}};")
    if subset == "bone_synthetic":   # cleaning only (the preparation of the results), on the same assemblies
        clean = row("scans", "bone_synthetic", "predicted")
        out.append(f"\\draw[outgreen, dashed, line width=0.7pt] (axis cs:0.0062,{clean[0]:.3f}) -- (axis cs:0.0213,{clean[0]:.3f});")
        out.append(f"\\node[font=\\scriptsize, text=outgreen!70!black, anchor=south] at (axis cs:0.0137,{clean[0] + 0.005:.3f}) {{\\rl{{پاک‌سازی بدون بازمش‌بندی}}}};")
    if i == 3:
        out.append(r"\addlegendentry{\rl{شکست پیش‌بینی‌شده}}")
        out.append(r"\addlegendentry{\rl{شکست واقعی}}")
        out.append(r"\addlegendentry{\rl{بدون داده‌افزایی}}")
out.append(r"\end{groupplot}")
out.append(TAIL)
open("Pic/Results/src/edge_sweep.tex", "w", encoding="utf-8").write("\n".join(out))
print("written matchability.tex and edge_sweep.tex")
