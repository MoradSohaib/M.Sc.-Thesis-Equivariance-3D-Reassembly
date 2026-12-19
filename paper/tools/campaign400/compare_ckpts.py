"""best.pt against last.pt, same assemblies, side by side: one table per set (part accuracy with predicted and true
breaks, rotation and translation errors, Chamfer distance, the break head's precision and recall) and the paired
difference in part accuracy over the same assemblies. usage: compare_ckpts.py CAMPAIGN OUT.md"""
import csv, json, math, os, sys
camp, out = sys.argv[1:3]
def load(folder):
    s = {(r["dataset"], r["set"], r["group"], r["labels"], r["variant"]): r
         for r in csv.DictReader(open(os.path.join(camp, folder, "summary.csv")))}
    p = {}
    for r in csv.DictReader(open(os.path.join(camp, folder, "per_scene.csv"))):
        p.setdefault((r["dataset"], r["set"], r["group"], r["labels"], r["variant"]), {})[r["scene"]] = float(r["PA"])
    return s, p
bs, bp = load("results")
ls, lp = load("results_last")
NAMES = {"fantastic_breaks": "Fantastic Breaks", "bone_synthetic": "Fractura simulated bones",
         "fractura_real": "Fractura real objects", "bone_real": "Pig bones"}
def f(r, k, m=1.0, d=2):
    v = r.get(k, "")
    return "-" if v in ("", "nan", None) else f"{float(v) * m:.{d}f}"
lines = ["# best.pt (epoch 384) vs last.pt (epoch 400), same assemblies", "",
         "Every scene of each set, V8's own evaluation, the same preparation and seed for both checkpoints.",
         "PA: part accuracy (%). RE: rotation error (deg). TE: translation error (x 10^-2). CD: Chamfer distance",
         "(x 10^-3). Head: the break head's precision / recall. Paired difference: last.pt minus best.pt, part accuracy",
         "per assembly, mean +- standard error over the same assemblies; better/worse: assemblies where last.pt",
         "places more/fewer pieces.", ""]
rows = sorted({k for k in ls if k[0] == "scans"} & set(bs), key=lambda k: (k[1], k[2], k[3]))
for setname in sorted({k[1] for k in rows}, key=lambda s: list(NAMES).index(s) if s in NAMES else 9):
    lines += [f"## {NAMES.get(setname, setname)}", "",
              "| group | breaks | assemblies | PA best | PA last | paired diff | better / worse | RE best / last | TE best / last | CD best / last | head best | head last |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in [k for k in rows if k[1] == setname]:
        b, l = bs[k], ls[k]
        common = sorted(set(bp[k]) & set(lp[k]))
        d = [lp[k][s] - bp[k][s] for s in common]
        mean = sum(d) / len(d)
        se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d)) if len(d) > 1 else float("nan")
        better, worse = sum(x > 0 for x in d), sum(x < 0 for x in d)
        lines.append(f"| {k[2]} | {k[3]} | {len(common)} | {f(b, 'PA', 100, 1)} | {f(l, 'PA', 100, 1)} | "
                     f"{100 * mean:+.1f} +- {100 * se:.1f} | {better} / {worse} | {f(b, 'RE')} / {f(l, 'RE')} | "
                     f"{f(b, 'TE', 100)} / {f(l, 'TE', 100)} | {f(b, 'CD', 1000)} / {f(l, 'CD', 1000)} | "
                     f"{f(b, 'head_precision', 1, 3)} / {f(b, 'head_recall', 1, 3)} | {f(l, 'head_precision', 1, 3)} / {f(l, 'head_recall', 1, 3)} |")
    lines.append("")
eq = {}
for tag, folder in (("best.pt", "eval"), ("last.pt", "eval_last")):
    p = os.path.join(camp, folder, "equivariance", "equivariance.json")
    if os.path.exists(p):
        eq[tag] = json.load(open(p))
if eq:
    lines += ["## Equivariance of the whole pipeline", "",
              "Six held-out Breaking Bad assemblies, each scored under three random rotations of its pieces, same RANSAC seed.", "",
              "| checkpoint | assemblies | identical match counts | largest change of a placed piece's rotation error (deg) |", "|---|---|---|---|"]
    for tag, rows_ in eq.items():
        same = sum(len(set(r["matches"])) == 1 for r in rows_)
        worst = max(r["max_diff_reached_deg"] for r in rows_)
        lines.append(f"| {tag} | {len(rows_)} | {same} of {len(rows_)} | {worst:.1e} |")
    lines.append("")
lines += ["## Not compared yet", "",
          "- Breaking Bad (held-out everyday objects, the other tests, volume-constrained, missing/extra, artifact,",
          "  training objects): last.pt runs on your GPU and uploads to Hugging Face; none has arrived yet.",
          "- The scans' preparation sweep, thinning and evaluation variants for last.pt: still queued on the CPU.", ""]
open(out, "w").write("\n".join(lines))
print("\n".join(lines))
