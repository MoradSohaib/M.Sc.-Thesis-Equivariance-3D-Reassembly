"""Prints the numbers of the results chapter that come from the CPU campaign of the reported model (epoch 384), as
LaTeX rows to paste: the pieces figure, the missing/extra pieces table, the other Breaking Bad tests and the scan
variants. Reads Pic/Results/data: bb_eval_epoch384.csv (the full evaluations), campaign_summary.csv and
campaign_scenes.csv (every CPU evaluation and its scenes), pieces_everyday_val.csv, robust400.json,
equivariance400.json, noaug400.csv / noaug400_epochs.csv (the model trained without augmentation, from
paper/tools/campaign400/noaug_compare.py) and noaug400_bb.csv (its full Breaking Bad evaluations,
paper/tools/campaign400/noaug_bb.py), and the same four files nocons400*.csv for the model trained without the
consistency term (the same scripts with --prefix nocons; nocons400_scenes.csv holds every scan assembly of both models).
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

# ---------------------------------------------------------------- the models trained without augmentation and without the consistency term
print("\n%% tab:noaug (PA in percent, predicted / true: without augmentation, without the consistency term, the reported model)")
NA = list(csv.DictReader(open(f"{D}/noaug400.csv")))
NC = list(csv.DictReader(open(f"{D}/nocons400.csv")))


def na(name, run, labels, prep=None, table=None):
    hits = [r for r in (NA if table is None else table) if (r["set"], r["run"], r["labels"]) == (name, run, labels)
            and (prep is None or r["preparation"] == prep)]
    return hits[0] if hits else None


def pct(v):
    return f"${100 * float(v):.1f}$"


for name, label, run, prep in (("fantastic_breaks", "\\lr{Fantastic Breaks}", "reported", None),
                               ("fractura_real", "اشیای واقعی \\lr{Fractura}", "reported", None),
                               ("bone_real", "استخوان خوک \\lr{Fractura}", "reported", None),
                               ("bone_synthetic", "استخوان شبیه‌سازی‌شده، پاک‌سازی‌شده", "reported", None),
                               ("bone_synthetic", "استخوان شبیه‌سازی‌شده، بازمش‌بندی با یال $0.0125$", "fractura_iso0.0125", "fractura_iso0.0125")):
    p, q = na(name, run, "predicted", prep), na(name, run, "true", prep)
    pc, qc = na(name, run, "predicted", prep, NC), na(name, run, "true", prep, NC)
    ref = "reported_gpu_PA" if p["reported_gpu_PA"] else "reported_cpu_PA"
    assert (pc[ref], qc[ref]) == (p[ref], q[ref]), f"the reported model differs between the two runs on {name}"
    print(f"{label} & {fa(p['assemblies'])} & {pct(p['noaug_PA'])} & {pct(q['noaug_PA'])} & {pct(pc['nocons_PA'])} & {pct(qc['nocons_PA'])} "
          f"& {pct(p[ref])} & {pct(q[ref])} \\\\   %% reported from the {ref.split('_')[1]} run; paired (reported minus each) "
          f"{100 * float(p['paired_difference']):+.1f} (s.e. {100 * float(p['paired_se']):.1f}) / "
          f"{100 * float(pc['paired_difference']):+.1f} (s.e. {100 * float(pc['paired_se']):.1f}); true "
          f"{100 * float(qc['paired_difference']):+.1f} (s.e. {100 * float(qc['paired_se']):.1f})")
iso = [r for r in NA if r["set"] == "bone_synthetic" and r["edge"] and r["labels"] == "predicted"]
iso_true = [r for r in NA if r["set"] == "bone_synthetic" and r["edge"] and r["labels"] == "true"]
print(f"%%   simulated bones remeshed, every edge: without {min(100 * float(r['noaug_PA']) for r in iso):.1f}-"
      f"{max(100 * float(r['noaug_PA']) for r in iso):.1f} (true {min(100 * float(r['noaug_PA']) for r in iso_true):.1f}-"
      f"{max(100 * float(r['noaug_PA']) for r in iso_true):.1f}), reported {min(100 * float(r['reported_cpu_PA']) for r in iso):.1f}-"
      f"{max(100 * float(r['reported_cpu_PA']) for r in iso):.1f}; head recall without {max(float(r['noaug_head_recall']) for r in iso):.3f} at most")
scans = [na(s, "reported", "predicted") for s in ("fantastic_breaks", "fractura_real", "bone_real")]
print("%%   head recall on the scans: without " + ", ".join(f"{float(r['noaug_head_recall']):.3f}" for r in scans)
      + "; reported " + ", ".join(f"{float(r['reported_gpu_head_recall']):.3f}" for r in scans)
      + f"; cleaned simulated bones without {float(na('bone_synthetic', 'reported', 'predicted')['noaug_head_recall']):.3f}")
stored = [na(s, "stored", lab) for s in ("fantastic_breaks", "fractura_real", "bone_real") for lab in ("predicted", "true")]
print("%%   stored scans (without / reported): " + ", ".join(f"{r['set']} {r['labels']} {100 * float(r['noaug_PA']):.1f}/"
                                                     f"{100 * float(r['reported_gpu_PA']):.1f}" for r in stored))
stored_c = [na(s, "stored", lab, table=NC) for s in ("fantastic_breaks", "fractura_real", "bone_real") for lab in ("predicted", "true")]
print("%%   stored scans (without the consistency term / reported): " + ", ".join(
    f"{r['set']} {r['labels']} {100 * float(r['nocons_PA']):.1f}/{100 * float(r['reported_gpu_PA']):.1f}" for r in stored_c))
print("%%   GPU against CPU for the reported model, scenes differing: " + ", ".join(
    f"{r['set']} {r['labels']} {r['gpu_cpu_scenes_differing']} ({100 * float(r['reported_gpu_PA']):.1f} vs {100 * float(r['reported_cpu_PA']):.1f})"
    for r in NA if r["run"] == "reported" and r["gpu_cpu_scenes_differing"] != ""))


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# the real bones (Fractura's real bones and the pig bones) and Fractura's other real objects, both models in one GPU run
SC = list(csv.DictReader(open(f"{D}/nocons400_scenes.csv")))
for labels in ("predicted", "true"):
    for what, keep in (("real bones", lambda r: r["set"] == "bone_real" or (r["set"] == "fractura_real" and r["category"] == "bones")),
                       ("Fractura ceramics and eggs", lambda r: r["set"] == "fractura_real" and r["category"] != "bones")):
        rows = [r for r in SC if r["labels"] == labels and keep(r)]
        d = [float(r["nocons_PA"]) - float(r["reported_PA"]) for r in rows]
        m, se = mean_se(d)
        b, w = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d)
        print(f"%%   {what}, {labels}: {len(rows)} assemblies, without the consistency term "
              f"{100 * sum(float(r['nocons_PA']) for r in rows) / len(rows):.1f} vs {100 * sum(float(r['reported_PA']) for r in rows) / len(rows):.1f}, "
              f"{100 * m:+.1f} (s.e. {100 * se:.1f}; {b} better, {w} worse; sign test p {sign_p(b, w):.3f})")
EP = list(csv.DictReader(open(f"{D}/noaug400_epochs.csv")))
EC = list(csv.DictReader(open(f"{D}/nocons400_epochs.csv")))
med = [sorted(float(r[k]) for r in E if r[k])[len([r for r in E if r[k]]) // 2]
       for E, k in ((EP, "seconds_reported"), (EP, "seconds_noaug"), (EC, "seconds_nocons"))]
# all 400 epochs as V8 records them in each run's last.pt (paper/tools/campaign400/ckpt_info.py): 106.1 h with the
# augmentation (102.07 h at the reported epoch 384, best.pt), 53.0 h without (40.62 h at its best epoch 306) and 96.1 h
# without the consistency term (95.66 h at its best epoch 398; best validation acc@5deg 0.4393 against 0.4295)
print(f"%%   median seconds per epoch: reported {med[0]:.1f}, without augmentation {med[1]:.1f}, without the consistency term "
      f"{med[2]:.1f}; the term's share of the {med[0] - med[1]:.1f} s: {med[0] - med[2]:.1f} s")

# ---------------------------------------------------------------- Breaking Bad without augmentation
NB = list(csv.DictReader(open(f"{D}/noaug400_bb.csv")))


def nb(name, group, labels):
    return next(r for r in NB if (r["set"], r["group"], r["labels"]) == (name, group, labels))


print("\n%% tab:bb, the same network without augmentation (predicted breaks; 2+ weighted by assemblies, as the reported rows)")
for group, label in (("2-20", "۲ تا ۲۰"), ("21+", "۲۱ و بیشتر"), ("2+", "۲ و بیشتر")):
    e, a = nb("everyday_val", group, "predicted"), nb("artifact", group, "predicted")
    cells = [f"${100 * float(r['noaug_PA']):.1f}$ & ${float(r['noaug_RE']):.1f}$ & ${100 * float(r['noaug_TE']):.2f}$ & "
             f"${1000 * float(r['noaug_CD']):.2f}$" for r in (e, a)]
    print(f"& {label} & {cells[0]} & {cells[1]} \\\\   %% RE {float(e['noaug_RE']):.3f} / {float(a['noaug_RE']):.3f}")
NCB = list(csv.DictReader(open(f"{D}/nocons400_bb.csv")))


def ncb(name, group, labels):
    return next(r for r in NCB if (r["set"], r["group"], r["labels"]) == (name, group, labels))


print("%% tab:noaug, Breaking Bad rows (2+; predicted / true without augmentation, without the consistency term, then the reported model)")
for name, label in (("everyday_val", "اشیای روزمره \\lr{Breaking Bad}"), ("artifact", "آثار تاریخی \\lr{Breaking Bad}")):
    p_, q_ = nb(name, "2+", "predicted"), nb(name, "2+", "true")
    pc_, qc_ = ncb(name, "2+", "predicted"), ncb(name, "2+", "true")
    print(f"{label} & {fa(p_['assemblies'])} & {pct(p_['noaug_PA'])} & {pct(q_['noaug_PA'])} & {pct(pc_['nocons_PA'])} & {pct(qc_['nocons_PA'])} "
          f"& {pct(p_['reported_PA'])} & {pct(q_['reported_PA'])} \\\\")
for group in ("2-20", "21+"):
    for labels in ("predicted", "true"):
        r = nb("everyday_val", group, labels)
        print(f"%%   held out {group} {labels}: {100 * float(r['noaug_PA']):.1f} vs {100 * float(r['reported_PA']):.1f}, paired "
              f"{100 * float(r['paired_difference']):+.2f} (s.e. {100 * float(r['paired_se']):.2f}; {r['better']} better, {r['worse']} worse)")
for name in ("artifact", "vc_artifact"):
    r, s = nb(name, "2-20", "predicted"), nb(name, "2-20", "true")
    print(f"%%   {name} 2-20: {100 * float(r['noaug_PA']):.1f} vs {100 * float(r['reported_PA']):.1f}; true {100 * float(s['noaug_PA']):.1f} vs "
          f"{100 * float(s['reported_PA']):.1f}; head precision {float(r['noaug_head_precision']):.3f} vs {float(r['reported_head_precision']):.3f}")
for group in ("2-20", "21+"):
    for labels in ("predicted", "true"):
        r = ncb("everyday_val", group, labels)
        print(f"%%   without the consistency term, held out {group} {labels}: {100 * float(r['nocons_PA']):.1f} vs "
              f"{100 * float(r['reported_PA']):.1f}, paired {100 * float(r['paired_difference']):+.2f} (s.e. "
              f"{100 * float(r['paired_se']):.2f}; {r['better']} better, {r['worse']} worse)")
for name in ("artifact", "vc_artifact"):
    r, s_ = ncb(name, "2-20", "predicted"), ncb(name, "2-20", "true")
    print(f"%%   without the consistency term, {name} 2-20: {100 * float(r['nocons_PA']):.1f} vs {100 * float(r['reported_PA']):.1f}; "
          f"true {100 * float(s_['nocons_PA']):.1f} vs {100 * float(s_['reported_PA']):.1f}; head precision "
          f"{float(r['nocons_head_precision']):.3f} vs {float(r['reported_head_precision']):.3f}")
# The remeshed test of both ablation runs (paper/tools/campaign400/remeshed_ablation.py): the 5,946 held-out everyday
# assemblies of 2-20 pieces, every piece remeshed on its own, opened and jittered; the reported model from the CPU campaign.
RM = {(r["model"], r["labels"]): r for r in csv.DictReader(open(f"{D}/remeshed400_ablation.csv"))}
print("%% tab:noaug, the remeshed row (predicted / true without augmentation, without the consistency term, then the reported model)")
cells = " & ".join(pct(float(RM[m, l]["part_accuracy"]) / 100) for m in ("noaug", "nocons", "reported") for l in ("predicted", "true"))
print(f"اشیای روزمره، بازمش‌بندی‌شده، ۲ تا ۲۰ قطعه & {fa(RM['reported', 'predicted']['assemblies'])} & {cells} \\\\")
for m in ("noaug", "nocons"):
    for l in ("predicted", "true"):
        r = RM[m, l]
        print(f"%%   remeshed, {m} {l}: {float(r['part_accuracy']):.2f} vs {float(RM['reported', l]['part_accuracy']):.2f}, paired "
              f"{float(r['minus_reported']):+.2f} (s.e. {float(r['minus_reported_se']):.2f}; {r['better']} better, {r['worse']} worse)"
              + (f"; head precision / recall {r['head_precision']} / {r['head_recall']}" if r["head_precision"] else ""))
