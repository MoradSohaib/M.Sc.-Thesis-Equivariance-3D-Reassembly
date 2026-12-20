"""best.pt against last.pt, same assemblies, side by side: one table per scan set (every evaluation variant), one
table per set for the preparation sweep, the paired difference in part accuracy over the same assemblies, the
equivariance check, and the list of last.pt jobs still to come. usage: compare_ckpts.py CAMPAIGN OUT.md"""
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
VARIANTS = {"default": "default", "cosine": "cosine matching", "global": "global placement",
            "collision": "collision check", "cutoff0.3": "head cutoff 0.3", "cutoff0.7": "head cutoff 0.7"}
COLS = ("| {} | breaks | assemblies | PA best | PA last | paired diff | better / worse | RE best / last | "
        "TE best / last | CD best / last | head best | head last |")
RULE = "|---|---|---|---|---|---|---|---|---|---|---|---|"


def f(r, k, m=1.0, d=2):
    v = r.get(k, "")
    return "-" if v in ("", "nan", None) else f"{float(v) * m:.{d}f}"


def row(first, k):
    b, l = bs[k], ls[k]
    common = sorted(set(bp.get(k, {})) & set(lp.get(k, {})))
    d = [lp[k][s] - bp[k][s] for s in common]
    mean = sum(d) / len(d) if d else float("nan")
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d)) if len(d) > 1 else float("nan")
    better, worse = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return (f"| {first} | {k[3]} | {len(common)} | {f(b, 'PA', 100, 1)} | {f(l, 'PA', 100, 1)} | "
            f"{100 * mean:+.1f} +- {100 * se:.1f} | {better} / {worse} | {f(b, 'RE')} / {f(l, 'RE')} | "
            f"{f(b, 'TE', 100)} / {f(l, 'TE', 100)} | {f(b, 'CD', 1000)} / {f(l, 'CD', 1000)} | "
            f"{f(b, 'head_precision', 1, 3)} / {f(b, 'head_recall', 1, 3)} | "
            f"{f(l, 'head_precision', 1, 3)} / {f(l, 'head_recall', 1, 3)} |")


def set_order(s):
    return list(NAMES).index(s) if s in NAMES else 9


lines = ["# best.pt (epoch 384) vs last.pt (epoch 400), same assemblies", "",
         "Every scene of each set, V8's own evaluation, the same preparation and seed for both checkpoints.",
         "PA: part accuracy (%). RE: rotation error (deg). TE: translation error (x 10^-2). CD: Chamfer distance",
         "(x 10^-3). Head: the break head's precision / recall. Paired difference: last.pt minus best.pt, part accuracy",
         "per assembly, mean +- standard error over the same assemblies; better/worse: assemblies where last.pt",
         "places more/fewer pieces.", ""]

# the scan sets: every evaluation variant (the chance rows do not depend on the checkpoint and are left out)
scan = sorted((k for k in ls if k[0] == "scans" and k[4] in VARIANTS and k in bs),
              key=lambda k: (list(VARIANTS).index(k[4]), k[2], k[3]))
for setname in sorted({k[1] for k in scan}, key=set_order):
    lines += [f"## {NAMES.get(setname, setname)}", "", COLS.format("evaluation, group"), RULE]
    lines += [row(f"{VARIANTS[k[4]]}, {k[2]}", k) for k in scan if k[1] == setname]
    lines.append("")

# the preparation sweep: the same scans prepared differently (the default preparation is the table above)
def prep_order(p):
    kind, _, rest = p.partition("_")[2].partition("0.")
    return ({"iso": 0, "thin": 2}.get(kind, 3) + ("+train" in p) * -1, rest)


def prep_name(p):
    p = p.partition("_")[2]                                   # fractura_iso0.0075 -> iso0.0075
    if p.startswith("iso"):
        return f"remeshed, edge {p[3:]}"
    if "+train" in p:
        a, b = p.split("+train")
        return f"thinned {a[4:]}, then the training remesher {b}"
    return f"thinned {p[4:]} only"


prep = [k for k in ls if k[0] == "preparations" and k in bs]
if prep:
    lines += ["## Preparation sweep", "",
              "The same scans prepared at other edge lengths (remeshed: V8's isotropic remesher; thinned: V8's",
              "thinning, which keeps the scan's topology; then the training remesher: thinned scans remeshed at",
              "evaluation with the remesher used in training). Each set's default preparation is in its table above.", ""]
    for setname in sorted({k[1].split("@")[0] for k in prep}, key=set_order):
        ks = sorted((k for k in prep if k[1].split("@")[0] == setname),
                    key=lambda k: (prep_order(k[1].split("@")[1]), k[2], k[3]))
        lines += [f"### {NAMES.get(setname, setname)}", "", COLS.format("preparation"), RULE]
        lines += [row(prep_name(k[1].split("@")[1]), k) for k in ks]
        lines.append("")

eq = {}
for tag, folder in (("best.pt", "eval"), ("last.pt", "eval_last")):
    p = os.path.join(camp, folder, "equivariance", "equivariance.json")
    if os.path.exists(p):
        eq[tag] = json.load(open(p))
if eq:
    lines += ["## Equivariance of the whole pipeline", "",
              "Six held-out Breaking Bad assemblies, each scored under three random rotations of its pieces, same "
              "RANSAC seed.", "",
              "| checkpoint | assemblies | identical match counts | largest change of a placed piece's rotation error "
              "(deg) |", "|---|---|---|---|"]
    for tag, rows_ in eq.items():
        same = sum(len(set(r["matches"])) == 1 for r in rows_)
        worst = max(r["max_diff_reached_deg"] for r in rows_)
        lines.append(f"| {tag} | {len(rows_)} | {same} of {len(rows_)} | {worst:.1e} |")
    lines.append("")

# what is still to come from this machine, and what was cancelled (cancelled_jobs.jsonl)
jobs = [json.loads(x) for x in open(os.path.join(camp, "jobs.jsonl")) if x.strip()]
state = set(os.listdir(os.path.join(camp, "state")))
todo = [j["id"] for j in jobs if j["id"].startswith("last_") and f"{j['id']}.done" not in state]
cpath = os.path.join(camp, "cancelled_jobs.jsonl")
cancelled = [json.loads(x)["id"] for x in open(cpath) if x.strip()] if os.path.exists(cpath) else []
cancelled = [c for c in cancelled if c.startswith("last_") and f"{c}.done" not in state]
lines += ["## Not compared yet", ""]
if todo:
    lines.append(f"- Scans, last.pt: {len(todo)} evaluations still running or queued on this machine:")
    lines += [f"  - {t[len('last_'):]}" for t in todo]
elif not cancelled:
    lines.append("- Scans, last.pt: none, every scan evaluation is in the tables above.")
if cancelled:
    lines.append(f"- Scans, last.pt: {len(cancelled)} evaluations not run (cancelled, last.pt's evaluation was stopped):")
    lines += [f"  - {t[len('last_'):]}" for t in cancelled]
lines.append("")
open(out, "w").write("\n".join(lines))
print("\n".join(lines))
