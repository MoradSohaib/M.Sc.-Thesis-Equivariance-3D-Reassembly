"""Write the CPU check's preliminary missing/extraneous numbers into the results' macros.
usage: fill_prelim.py robust.json results.tex"""
import json, re, sys
rows = json.load(open(sys.argv[1]))["rows"]
done = [r for r in rows if r.get("complete") and r.get("missing")]
extra = [r for r in done if r.get("extra")]
mean = lambda rs, k: 100 * sum(r[k]["part_accuracy"] for r in rs) / len(rs)
values = {"robustN": str(len(done)), "robustNX": str(len(extra)), "robustC": f"{mean(done, 'complete'):.1f}",
          "robustM": f"{mean(done, 'missing'):.1f}", "robustX": f"{mean(extra, 'extra'):.1f}"}
t = open(sys.argv[2]).read()
for k, v in values.items():
    t = re.sub(r"\\newcommand\{\\" + k + r"\}\{[^}]*\}", lambda m: "\\newcommand{\\" + k + "}{" + v + "}", t)
open(sys.argv[2], "w").write(t)
print(values)
