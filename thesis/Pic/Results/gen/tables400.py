"""Prints the numbers of the results chapter that come from the CPU campaign of the reported model (epoch 384), as
LaTeX rows to paste: the pieces figure, the missing/extra pieces table, the other Breaking Bad tests and the scan
variants. Reads Pic/Results/data: bb_eval_epoch384.csv (the full evaluations), campaign_summary.csv and
campaign_scenes.csv (every CPU evaluation and its scenes), pieces_everyday_val.csv, robust400.json and\nequivariance400.json.
usage: python3 Pic/Results/gen/tables400.py   (from the thesis folder)
"""
import csv
import json
import math
import os

D = "Pic/Results/data"
FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
GPU = list(csv.DictReader(open(f"{D}/bb_eval_epoch384.csv")))
S = list(csv.DictReader(open(f"{D}/campaign_summary.csv")))
P = list(csv.DictReader(open(f"{D}/campaign_scenes.csv")))


def fa(n):
    return str(n).translate(FA)


def summary(dataset, name, group, labels, variant):
    hits = [r for r in S if (r["dataset"], r["set"], r["group"], r["labels"], r["variant"])
            == (dataset, name, group, labels, variant)]
    return hits[0] if hits else None


def scenes(dataset, name, group, labels, variant):
    return {r["scene"]: r for r in P if (r["dataset"], r["set"], r["group"], r["labels"], r["variant"])
            == (dataset, name, group, labels, variant)}


def mean_se(xs):
    m = sum(xs) / len(xs)
    return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / max(len(xs) - 1, 1) / len(xs)) if len(xs) > 1 else float("nan"))


def metrics_row(label, n, pa, re, te, cd, extra=""):
    """PA in percent, RE in degrees, TE x 1e-2, CD x 1e-3, as in tab:bb."""
    return f"{label} & {fa(n)} & ${100 * pa:.1f}$ & ${re:.2f}$ & ${100 * te:.2f}$ & ${1000 * cd:.2f}$ {extra}\\\\"


# ---------------------------------------------------------------- pieces figure
# Every held-out everyday assembly of the full evaluation (pieces_everyday_val.csv, made by
# paper/tools/campaign400/pieces_full.py), binned by its break pattern's piece count as V8 counts it.
print("%% fig:pieces")
BINS = [(2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 14), (15, 20), (21, 30), (31, 50), (51, 10 ** 6)]
FULL = list(csv.DictReader(open(f"{D}/pieces_everyday_val.csv")))
coords, counts = [], []
for i, (low, high) in enumerate(BINS):
    pa = [float(r["PA"]) for r in FULL if low <= int(r["pieces"]) <= high]
    if pa:
        m, se = mean_se(pa)
        coords.append(f"({i},{100 * m:.1f})")
        counts.append(f"\\node[font=\\scriptsize, text=white] at (axis cs:{i},6) {{${len(pa)}$}};")
        print(f"%%   {low}-{high if high < 1000 else ''} n={len(pa):>5d} PA {100 * m:5.1f} +- {100 * se:4.1f}")
both = [float(r["PA"]) for r in FULL if 21 <= int(r["pieces"]) <= 50]
print(f"%%   21-50 together: n={len(both)} PA {100 * sum(both) / len(both):.1f}")
print("  " + " ".join(coords) + "};")
print("\n".join(counts))

# ---------------------------------------------------------------- missing and extra pieces
if os.path.exists(f"{D}/robust400.json"):
    rows = json.load(open(f"{D}/robust400.json"))["rows"]
    print(f"\n%% tab:robust ({len(rows)} combinations)")
    for key, label in (("complete", "کامل"), ("missing", "۲۰ درصد گمشده"), ("extra", "۲۰ درصد اضافی")):
        v = [r[key] for r in rows if isinstance(r.get(key), dict)]
        pa = mean_se([x["part_accuracy"] for x in v])
        re = sum(x["euler_rmse_deg"] for x in v) / len(v)
        te = sum(x["rmse_t"] for x in v) / len(v)
        print(f"& {label} & ${100 * pa[0]:.1f}$ & ${re:.2f}$ & ${100 * te:.2f}$ \\\\   %% n={len(v)} PA s.e. {100 * pa[1]:.1f}")
    both = [r for r in rows if isinstance(r.get("extra"), dict)]
    paired = [r["complete"]["part_accuracy"] for r in both]
    print(f"%%   complete on the {len(both)} combinations with extra pieces: PA {100 * sum(paired) / len(paired):.1f}")
    for key, rs in (("extra", both), ("missing", [r for r in rows if isinstance(r.get("missing"), dict)])):
        diff = [r[key]["part_accuracy"] - r["complete"]["part_accuracy"] for r in rs]
        print(f"%%   {key} minus complete on the same {len(diff)} combinations: {100 * sum(diff) / len(diff):+.2f} points")
    removed = [r["missing_removed"] for r in rows]
    added = [r["extra_added"] for r in both]
    print(f"%%   removed per combination {sum(removed) / len(removed):.2f}, added {sum(added) / len(added):.2f}")

# ---------------------------------------------------------------- other Breaking Bad tests
print("\n%% tab:bbextra, full set (GPU)")
NAMES = [("default", "predicted", "پیش‌فرض"), ("default", "true", "شکست واقعی"),
         ("cosine", "predicted", "تطبیق کسینوسی"), ("cosine", "true", "تطبیق کسینوسی، شکست واقعی"),
         ("global", "predicted", "جای‌گذاری سراسری"), ("collision", "predicted", "دور کردن قطعه‌ها"),
         ("cutoff0.3", "predicted", "آستانه سر $0.3$"), ("cutoff0.7", "predicted", "آستانه سر $0.7$"),
         ("chance", "predicted", "شبکه آموزش‌ندیده"), ("chance", "true", "شبکه آموزش‌ندیده، شکست واقعی")]
for variant, labels, label in NAMES:
    hits = [r for r in GPU if (r["set"], r["group"], r["labels"], r["variant"]) == ("everyday_val", "2-20", labels, variant)]
    if hits:
        r = hits[0]
        head = f"& ${float(r['head_precision']):.3f}$ / ${float(r['head_recall']):.3f}$ " if labels == "predicted" else "& "
        print(metrics_row(label, r["scenes"], float(r["PA"]), float(r["RMSE_R_euler_deg"]), float(r["RMSE_T"]),
                          float(r["CD"]), head))
print("%% tab:bbextra, the input changes and the seeds on every combination (CPU)")
CPU = [("remeshedclean", "predicted", "بازمش‌بندی هر قطعه"), ("remeshedclean", "true", "بازمش‌بندی هر قطعه، شکست واقعی"),
       ("remeshed", "predicted", "بازمش‌بندی، باز کردن و لرزش"), ("remeshed", "true", "بازمش‌بندی، باز کردن و لرزش، شکست واقعی"),
       ("jitter0.01", "predicted", "نویز $0.01$"), ("drop0.5", "predicted", "حذف نیمی از رأس‌های شکست"),
       ("seed1", "predicted", "بذر ۱"), ("seed2", "predicted", "بذر ۲")]
# each test against the default of the same label setting, on the same combinations (the CPU's full evaluation)
base = {labels: scenes("breaking_bad", "everyday_val", "2-20", labels, "default") for labels in ("predicted", "true")}
for variant, labels, label in CPU:
    r = summary("breaking_bad", "everyday_val", "2-20", labels, variant)
    if not r:
        print(f"%%   {variant} {labels}: not yet")
        continue
    extra = "& "
    if r["head_precision"] and labels == "predicted":
        extra = f"& ${float(r['head_precision']):.3f}$ / ${float(r['head_recall']):.3f}$ "
    print(metrics_row(label, r["scenes"], float(r["PA"]), float(r["RE"]), float(r["TE"]), float(r["CD"]), extra))
    mine = scenes("breaking_bad", "everyday_val", "2-20", labels, variant)
    common = sorted(set(mine) & set(base[labels]))
    if common:
        d = mean_se([float(mine[k]["PA"]) - float(base[labels][k]["PA"]) for k in common])
        worse = sum(float(mine[k]["PA"]) < float(base[labels][k]["PA"]) - 1e-9 for k in common)
        better = sum(float(mine[k]["PA"]) > float(base[labels][k]["PA"]) + 1e-9 for k in common)
        print(f"%%     paired against the {labels} default on {len(common)} combinations: {100 * d[0]:+.1f} +- "
              f"{100 * d[1]:.1f} (better {better}, worse {worse})")
print("%% tab:bbextra, the volume-constrained held-out objects (CPU)")
for group, labels, label in (("2-20", "predicted", "۲ تا ۲۰ قطعه"), ("2-20", "true", "۲ تا ۲۰ قطعه، شکست واقعی"),
                             ("21+", "predicted", "۲۱ قطعه و بیشتر"), ("21+", "true", "۲۱ قطعه و بیشتر، شکست واقعی")):
    r = next((x for x in S if x["dataset"] == "breaking_bad" and x["set"] == "vc_everyday_val" and x["group"] == group
              and x["labels"] == labels and x["variant"] == "default"), None)      # the full set, not the sample
    if not r:
        print(f"%%   vc {group} {labels}: not yet")
        continue
    print(metrics_row(label, r["scenes"], float(r["PA"]), float(r["RE"]), float(r["TE"]), float(r["CD"]),
                      f"& ${float(r['head_precision']):.3f}$ / ${float(r['head_recall']):.3f}$ "
                      if r["head_precision"] and labels == "predicted" else "& "))
if os.path.exists(f"{D}/equivariance400.json"):
    eq = json.load(open(f"{D}/equivariance400.json"))
    reached = [r["max_diff_reached_deg"] for r in eq if r["max_diff_reached_deg"] is not None]
    unreached = [r["max_diff_unreached_deg"] for r in eq if r["max_diff_unreached_deg"] is not None]
    print(f"%% equivariance: {len(eq)} scenes, pieces {[r['pieces'] for r in eq]}, matches {[r['matches'] for r in eq]}")
    print(f"%%   largest change of a reached piece's error: {max(reached) if reached else None}; "
          f"of an unreached piece: {max(unreached) if unreached else None}")

# ---------------------------------------------------------------- scan variants
print("\n%% tab:scanextra (PA in percent; the default restricted to the same scenes)")
SETS = [("bone_synthetic", "2-20"), ("bone_synthetic", "21+"), ("fantastic_breaks", "2-20"), ("fractura_real", "2-20"),
        ("bone_real", "2-20")]
VAR = [("default", "predicted"), ("default", "true"), ("cosine", "predicted"), ("cosine", "true"), ("global", "predicted"),
       ("collision", "predicted"), ("cutoff0.3", "predicted"), ("cutoff0.7", "predicted")]
ref = {s: scenes("scans", s[0], s[1], "predicted", "cosine") for s in SETS}
for variant, labels in VAR:
    cells = []
    for name, group in SETS:
        keep = set(ref[(name, group)]) or None
        if variant == "default":
            got = scenes("scans", name, group, labels, "default")
            vals = [float(r["PA"]) for k, r in got.items() if keep is None or k in keep]
        else:
            vals = [float(r["PA"]) for r in scenes("scans", name, group, labels, variant).values()]
        cells.append(f"${100 * sum(vals) / len(vals):.1f}$" if vals else "--")
    print(f"{variant}/{labels} & " + " & ".join(cells) + " \\\\")
print("%% scenes per set: " + ", ".join(f"{n} {g}: {len(ref[(n, g)])}" for n, g in SETS))
