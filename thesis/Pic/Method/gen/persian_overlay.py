"""Writes Pic/Method/src/<name>.tex: the paper's figure without text (Pic/Method/<name>_bg.pdf) with the Persian
labels of persian_labels.py set by XeLaTeX at the positions recorded by vector_textless.py.
usage: python3 Pic/Method/gen/persian_overlay.py NAME CALLS.json WIDTH_PT HEIGHT_PT   (from the thesis folder)
"""
import json, re, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from persian_labels import FA
name, calls_path, W, H = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
calls = json.load(open(calls_path))
UNI = {"⟨": r"\langle ", "⟩": r"\rangle ", "‖": r"\| ", "∑": r"\sum ", "←": r"\leftarrow ", "→": r"\to ", "↦": r"\mapsto ",
       "∈": r"\in ", "ℝ": r"\mathbb{R}", "⊤": r"\top ", "×": r"\times ", "≤": r"\le ", "∼": r"\sim ", "−": "-",
       "α": r"\alpha ", "β": r"\beta ", "δ": r"\delta ", "ε": r"\varepsilon ", "ω": r"\omega ", "φ": r"\phi ", "π": r"\pi ",
       "ρ": r"\rho ", "σ": r"\sigma ", "λ": r"\lambda ", "ℓ": r"\ell "}
def math(m):
    m = re.sub(r"\\bi\{", r"\\boldsymbol{", m)
    m = re.sub(r"\\b\{", r"\\mathbf{", m)
    m = re.sub(r"\\r\{", r"\\mathrm{", m)
    m = re.sub(r"\\c\{", r"\\mathcal{", m)
    m = re.sub(r"\\t\{", r"\\text{", m)
    for k, v in UNI.items():
        m = m.replace(k, v)
    return m
def convert(s):
    return re.sub(r"\$([^$]*)\$", lambda mt: "$" + math(mt.group(1)) + "$", s)
def colour(h):
    h = h.lstrip("#"); r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"{{rgb,255:red,{r};green,{g};blue,{b}}}"
def rgb(h):
    h = h.lstrip("#"); return "[RGB]{%d,%d,%d}" % (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
missing, out = set(), []
# a bold title followed on the same line by its subtitle becomes one node: the subtitle's slot ends the title's
merged, i = [], 0
while i < len(calls):
    c = calls[i]
    if (i + 1 < len(calls) and c["weight"] == "bold" and calls[i + 1]["weight"] != "bold" and c["anchor"] == "start"
            and calls[i + 1]["anchor"] == "start" and abs(calls[i + 1]["y"] - c["y"]) < 0.6 and calls[i + 1]["x"] > c["x"]):
        c = dict(c, sub=calls[i + 1], w=calls[i + 1]["x"] + calls[i + 1]["w"] - c["x"]); i += 2
    else:
        i += 1
    merged.append(c)
calls = merged
out.append(r"""\documentclass[border=0pt]{standalone}
\input{Pic/figpreamble}
\newsavebox\fitbox
\newcommand{\fitto}[2]{\sbox\fitbox{#2}\ifdim\wd\fitbox>#1\relax\resizebox{#1}{!}{\usebox\fitbox}\else\usebox\fitbox\fi}
\begin{document}
\begin{tikzpicture}[x=1bp, y=-1bp]   %% the recorded positions are in the SVG's units, PostScript points
\node[anchor=north west, inner sep=0pt, outer sep=0pt] at (0,0) {\includegraphics{Pic/Method/%s_bg.pdf}};""" % name)
for c in calls:
    s = c["s"]
    fa = FA.get(s)
    if fa is None:
        if re.search(r"[A-Za-z]{2,}", re.sub(r"\$[^$]*\$", "", s)):
            missing.add(s)
        fa = s
    body = convert(fa)
    sub = ""
    if "sub" in c:
        t = c["sub"]; fs = FA.get(t["s"], t["s"])
        sub = (r"\quad{\mdseries\fontsize{%.2f}{%.2f}\selectfont\color%s " % (t["size"] * 0.9, t["size"], rgb(t["fill"])) + convert(fs) + "}")
    rest = re.sub(r"\$[^$]*\$", "", body).strip(" ,;=:()")
    persian = bool(re.search(r"[\u0600-\u06FF]", body))
    size = c["size"]
    if persian:
        txt = r"\rl{" + body + sub + "}"; size *= 0.9
    elif rest == "" or re.fullmatch(r"[0-9.]+", rest):
        txt = r"\lr{" + (body if rest == "" else "$" + body + "$") + "}"
    else:
        txt = r"\lr{" + body + "}"
    if body.strip() == "=":
        txt = "$=$"
    anchor = {"start": "base west", "middle": "base", "end": "base east"}[c["anchor"]]
    font = rf"\fontsize{{{size:.2f}}}{{{size * 1.15:.2f}}}\selectfont" + (r"\bfseries" if c["weight"] == "bold" else "")
    room = max(c["w"] * 1.06, 6.0)
    if c["anchor"] == "middle" and "fit_room" in c:   # a centred label in a box: the box's room
        room = max(room, c["fit_room"])
    if "xmax" in c:                          # inside a panel: never past its inner margin
        room = min(room, max(c["xmax"] - c["x"], c["w"]))
    if "cy" in c:
        # a circled label: the glyph's box centred on the circle's centre, in the thesis's own Latin font
        glyph = r"\lr{%s}" % c["s"]
        out.append(f"\\node[anchor=center, inner sep=0pt, text={colour(c['fill'])}, font={font}] at ({c['x']:.2f},{c['cy']:.2f}) {{{glyph}}};")
        continue
    out.append(f"\\node[anchor={anchor}, inner sep=0pt, text={colour(c['fill'])}, font={font}] at ({c['x']:.2f},{c['y']:.2f}) {{\\fitto{{{room:.1f}pt}}{{{txt}}}}};")
out.append(r"\end{tikzpicture}")
out.append(r"\end{document}")
open(f"Pic/Method/src/{name}.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
print(f"wrote Pic/Method/src/{name}.tex;", "untranslated:", sorted(missing) if missing else "none")
