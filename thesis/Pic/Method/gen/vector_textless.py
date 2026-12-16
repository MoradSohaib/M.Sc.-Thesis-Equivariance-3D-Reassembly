"""Rebuilds the paper's overview or augmentation figure without its text, and records every text call.

The paper builds these figures with its own SVG text engine (Latin Modern, left to right). For the thesis the
text is set by XeLaTeX instead: this script runs the paper's builder with `rich` replaced by a recorder, writes
the figure without text and a JSON list of the text calls (position in pt from the top left, size, anchor,
colour, weight and the English string), from which Pic/Method/gen/persian_overlay.py writes the Persian labels.
usage: python3 vector_textless.py PAPER_FIGURES_SRC {overview|augment} OUT.svg OUT.json
"""
import json, os, sys
src, which, out_svg, out_json = sys.argv[1:5]
sys.path.insert(0, src)
os.chdir(src)
calls = []
import svgtext
def record(x, y, s, size=7.0, anchor="start", fill="#1a1a1a", weight="normal", style="normal", extra=""):
    calls.append(dict(x=x, y=y, s=s, size=size, anchor=anchor, fill=fill, weight=weight, style=style,
                      w=svgtext.width(s, size, weight, style)))
    return ""
import make_overview
make_overview.rich = record
if which == "augment":
    import make_augment
    make_augment.rich = record
    make_augment.main(out_svg)
else:
    make_overview.main(out_svg)
json.dump(calls, open(out_json, "w"), ensure_ascii=False, indent=0)
print(len(calls), "text calls recorded")
