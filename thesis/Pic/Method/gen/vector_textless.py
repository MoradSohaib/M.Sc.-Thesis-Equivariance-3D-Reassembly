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
    call = dict(x=x, y=y, s=s, size=size, anchor=anchor, fill=fill, weight=weight, style=style,
                w=svgtext.width(s, size, weight, style))
    if fill.lower() == "#ffffff" and weight == "bold" and len(s) == 1 and s.isalnum():
        # a circled label (a panel letter or a step number): record its circle's centre, so that the thesis
        # centres its own glyph there instead of reusing the paper font's baseline
        import make_overview
        call["cy"] = y - make_overview.label_dy(s, size)
    if last_fit.get("s") == s:
        call["fit_room"] = last_fit["room"]
    calls.append(call)
    return ""
import make_overview
make_overview.rich = record
# a label sized with fit() to the room of its box records that room, so the thesis may use all of it
_fit, last_fit = make_overview.fit, {}
def fit_recording(s, size, room, *args, **kwargs):
    last_fit.update(s=s, room=room)
    return _fit(s, size, room, *args, **kwargs)
make_overview.fit = fit_recording
if which == "augment":
    import make_augment
    make_augment.rich = record
    make_augment.main(out_svg)
else:
    make_overview.main(out_svg)
    # a line that starts inside one of the six panels may grow to the panel's inner margin (5 pt) and no further
    panels = [(make_overview.COL_X[c], make_overview.ROW_Y[r], make_overview.COL_W[c], make_overview.ROW_H[r])
              for r in range(len(make_overview.ROW_Y)) for c in range(len(make_overview.COL_X))]
    for call in calls:
        for (px, py, pw, ph) in panels:
            if call["anchor"] == "start" and px <= call["x"] <= px + pw and py <= call["y"] <= py + ph:
                call["xmax"] = px + pw - 5.0
json.dump(calls, open(out_json, "w"), ensure_ascii=False, indent=0)
print(len(calls), "text calls recorded")
