"""The appendix's full table for the missing/extraneous test: GARF's Table 4 and our preliminary CPU check.
usage: robust_table.py robust.json appendix.tex"""
import json, re, sys
rows = json.load(open(sys.argv[1]))["rows"]
done = [r for r in rows if r.get("complete") and r.get("missing")]
extra = [r for r in done if r.get("extra")]
def mean(rs, cond, key, scale=1.0):
    return scale * sum(r[cond][key] for r in rs) / len(rs)
ours = {c: (mean(rs, c, "euler_rmse_deg"), mean(rs, c, "rmse_t", 100), mean(rs, c, "part_accuracy", 100))
        for c, rs in (("complete", done), ("missing", done), ("extra", extra))}
garf = {"Jigsaw~\\cite{lu2023jigsaw}": [(71.41, 15.83, 28.34, 21.94), (70.45, 15.54, 28.85, 21.58), (74.55, 19.02, 24.03, 26.15)],
        "PuzzleFusion++~\\cite{wang2025puzzlefusionpp}": [(59.26, 12.00, 49.38, 5.52), (61.14, 12.26, 44.71, 7.57), (61.25, 13.91, 40.59, 8.77)],
        "GARF~\\cite{li2025garf}": [(19.55, 3.83, 83.39, 0.62), (22.23, 4.75, 78.87, 1.40), (22.70, 4.62, 79.21, 1.29)]}
inputs = ("Complete", "20\\% missing", "20\\% extraneous")
lines = []
for name, values in garf.items():
    for k, (re_, te, pa, cd) in enumerate(values):
        lines.append(f"    {name if k == 0 else ''} & {inputs[k]} & {re_:.2f} & {te:.2f} & {pa:.2f} & {cd:.2f} \\\\")
    lines.append("    \\midrule")
for k, cond in enumerate(("complete", "missing", "extra")):
    re_, te, pa = ours[cond]
    label = "\\method{} (ours)" if k == 0 else ""
    lines.append(f"    {label} & {inputs[k]} & {re_:.2f} & {te:.2f} & {pa:.2f} & -- \\\\")
table = """\\begin{table}[h]
  \\centering\\scriptsize
  \\setlength{\\tabcolsep}{4pt}
  \\caption{Missing and extraneous fragments, all metrics. Others: GARF's
    Table~4~\\cite{li2025garf}. Ours: preliminary, %d assemblies (%d with an
    extraneous variant), public checkpoint.}
  \\label{tab:robustfull}
  \\begin{tabular}{@{}l l rrrr@{}}
    \\toprule
    Method & Input & RMSE(R)$\\downarrow$ & RMSE(T)$\\downarrow$ & PA$\\uparrow$ & CD$\\downarrow$ \\\\
           &       & deg & $10^{-2}$ & \\%% & $10^{-3}$ \\\\
    \\midrule
%s
    \\bottomrule
  \\end{tabular}
\\end{table}
""" % (len(done), len(extra), "\n".join(lines[:-0] if False else lines))
t = open(sys.argv[2]).read()
marker_start, marker_end = "% robust-table-begin\n", "% robust-table-end\n"
block = marker_start + table + marker_end
if marker_start in t:
    t = t[:t.index(marker_start)] + block + t[t.index(marker_end) + len(marker_end):]
else:
    anchor = "\\subsection{Missing and extraneous fragments}\\label{app:robust}\n"
    t = t.replace(anchor, anchor + block)
open(sys.argv[2], "w").write(t)
print({k: tuple(round(x, 2) for x in v) for k, v in ours.items()}, len(done), len(extra))
