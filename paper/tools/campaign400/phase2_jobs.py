"""Phase 2 of the CPU campaign: every scan test on all its instances, for best.pt and for last.pt.

- Fantastic Breaks' sweep preparations converted for all 150 objects (they held 50);
- best.pt: every sampled evaluation (simulated bones 100 of 347, Fantastic Breaks 50 of 150) again on all instances;
  the sampled results move to campaign/eval_sampled/;
- last.pt: every scan evaluation (reported preparations, sweep, thinning, the variants) on all instances, into
  campaign/eval_last/, and the equivariance check.
Long evaluations run through chunked_eval2.py (resumable). Appends to campaign/jobs.jsonl; rerunning adds nothing twice.
usage: python3 phase2_jobs.py   (paths from the environment: WORK, V8, CKPT, BB)"""
import json
import os
import shutil
from pathlib import Path

WORK, V8, CKPT, BB = (os.environ[k] for k in ("WORK", "V8", "CKPT", "BB"))
HERE = Path(WORK)
TOOLDIR = Path(__file__).resolve().parent
RUN = HERE / "campaign"
CONV, CHUNKS = RUN / "converted", RUN / "chunks"
LAST = str(Path(CKPT).with_name("last.pt"))
CHANCE = RUN / "chance" / "chance.pt"
FB_ROOT = HERE / "FB_v1"
EVALS = {"best": RUN / "eval", "last": RUN / "eval_last"}
CKPTS = {"best": CKPT, "last": LAST}
GROUPS = {"2-20": "--max_fragments 20", "21+": "--min_fragments 21 --max_fragments 0"}
LABELS = {"predicted": "", "true": "--label_method marked"}
VARIANTS = [("cosine", ["predicted", "true"], "--match_metric cosine"), ("global", ["predicted"], "--placement global"),
            ("collision", ["predicted"], "--collision"), ("cutoff0.3", ["predicted"], "--segment_threshold 0.3"),
            ("cutoff0.7", ["predicted"], "--segment_threshold 0.7")]
SCAN_SETS = {"fantastic_breaks": "fb_iso0.0075", "fractura_real": "fractura_iso0.015",
             "bone_real": "fractura_iso0.0125", "bone_synthetic": "bone_synthetic_cleaned"}
EDGES = ["0.020", "0.0175", "0.015", "0.0125", "0.010", "0.0075"]
CHUNK = {"fantastic_breaks": 25, "bone_synthetic": 60, "fractura_real": 30, "bone_real": 30}
jobs = []


def add(job_id, cmd, deps=(), prio=50):
    jobs.append({"id": job_id, "cmd": cmd, "deps": list(deps), "prio": prio, "cwd": V8})


def evaluate(job_id, ckpt, prep, subset, group, labels, out, extra="", deps=(), prio=50):
    """V8 --evaluate of every pattern of SUBSET in CONV/prep within GROUP, in resumable chunks."""
    flags = f"--split all --modes_per_scene 0 {GROUPS[group]} {LABELS[labels]} {extra}"
    cmd = (f"python3 {TOOLDIR}/chunked_eval2.py {V8} {ckpt} {CONV}/{prep} {subset} auto {CHUNKS}/{job_id} "
           f"{out}/all_metrics.json {CHUNK[subset] if group == '2-20' else 20} {' '.join(flags.split())}")
    add(job_id, cmd, deps, prio)


# ---- Fantastic Breaks' sweep preparations, now every object (the first 50 are kept)
CONVERT = f"python3 {TOOLDIR}/convert_resumable.py {V8}"
for e in ["0.020", "0.0175", "0.015", "0.0125", "0.010"]:
    add(f"conv_fb_full_iso{e}", f"{CONVERT} --pick 150 {FB_ROOT} --subsets fantastic_breaks --out {CONV}/fb_iso{e} "
        f"--edge {e} --isotropic", prio=10)
add("conv_fb_full_thin0.015", f"{CONVERT} --pick 150 {FB_ROOT} --subsets fantastic_breaks --out {CONV}/fb_thin0.015 "
    f"--edge 0.015", prio=10)


def preps(subset):
    """Every preparation of a set and the conversion job it waits for."""
    if subset == "fantastic_breaks":
        out = [(f"fb_iso{e}", f"conv_fb_full_iso{e}" if e != "0.0075" else None) for e in EDGES]
        out += [("fb_thin0.015", "conv_fb_full_thin0.015")]
    else:
        out = [(f"fractura_iso{e}", None) for e in EDGES] + [("fractura_thin0.015", None)]
        if subset == "bone_synthetic":
            out += [("bone_synthetic_cleaned", None)]
    return out


for which in ("best", "last"):
    ck, ev = CKPTS[which], EVALS[which]
    tag = "" if which == "best" else "last_"
    for subset, main in SCAN_SETS.items():
        groups = ["2-20", "21+"] if subset == "bone_synthetic" else ["2-20"]
        full_needed = which == "last" or subset in ("fantastic_breaks", "bone_synthetic")
        # the reported preparation: every test (best.pt's plain runs are complete already)
        for g in groups:
            for lab in LABELS:
                if which == "last":
                    evaluate(f"{tag}scan_{subset}_{g}_{lab}", ck, main, subset, g, lab,
                             f"{ev}/scans/{subset}/{g}/{lab}", prio=12)
            for variant, labs, flags in VARIANTS + ([("chance", ["predicted", "true"], "")] if which == "best" else []):
                for lab in labs:
                    if g == "21+" and which == "best":
                        continue                              # 37 of 37 already
                    if not full_needed and which == "best":
                        continue                              # Fractura's real sets ran on all instances
                    evaluate(f"{tag}scanfull_{subset}_{g}_{lab}-{variant}", CHANCE if variant == "chance" else ck,
                             main, subset, g, lab, f"{ev}/scans/{subset}/{g}/{lab}-{variant}", flags,
                             prio=20 if which == "best" else 30)
        # the sweep: every other preparation, and thinning followed by the training remesher (the figure's star)
        for prep, dep in preps(subset):
            if prep == main:
                continue
            for lab in LABELS:
                if which == "best" and not full_needed:
                    continue
                if which == "best" and subset == "fantastic_breaks" and prep == "fb_iso0.0075":
                    continue
                evaluate(f"{tag}prepfull_{subset}@{prep}_{lab}", ck, prep, subset, "2-20", lab,
                         f"{ev}/preparations/{subset}@{prep}/2-20/{lab}", deps=[dep] if dep else [],
                         prio=15 if which == "best" else 25)
        for lab in LABELS:
            thin = "fb_thin0.015" if subset == "fantastic_breaks" else "fractura_thin0.015"
            dep = "conv_fb_full_thin0.015" if subset == "fantastic_breaks" else None
            if which == "best" and not full_needed:
                continue
            evaluate(f"{tag}prepfull_{subset}@{thin}+train0.015_{lab}", ck, thin, subset, "2-20", lab,
                     f"{ev}/preparations/{subset}@{thin}+train0.015/2-20/{lab}", "--remesh_edge 0.015 0.015",
                     deps=[dep] if dep else [], prio=15 if which == "best" else 25)
add("last_bb_equivariance", f"python3 {TOOLDIR}/equivariance.py {V8} {BB} {LAST} {EVALS['last']}/equivariance", prio=13)

# ---- Breaking Bad's held-out everyday objects for last.pt, every pattern (the GPU may do it sooner; resumable here)
split_file = next(Path(BB, "data_split").rglob("everyday.val.txt"))      # lines: everyday/<category>/<object>
val = {l.strip().split("/", 1)[1] for l in open(split_file) if l.strip()}
listing = []
inner = Path(BB) / "everyday_compressed"          # the keys start at the inner everyday_compressed folder
for cat_obj in sorted(val):
    obj = inner / "everyday_compressed" / cat_obj
    if not obj.is_dir():
        continue
    for m in sorted(d for d in os.listdir(obj) if d.startswith("fractured_") and (obj / d).is_dir()):
        listing.append((obj / m).relative_to(inner).as_posix())      # everyday_compressed/<cat>/<obj>/fractured_k
for g, n in (("2-20", 60), ("21+", 20)):
    for lab in LABELS:
        jid = f"last_bb_full_{g}_{lab}"
        (CHUNKS / jid).mkdir(parents=True, exist_ok=True)
        if not (CHUNKS / jid / "scenes.json").is_file():
            (CHUNKS / jid / "scenes.json").write_text(json.dumps(listing))
        flags = f"--split val --modes_per_scene 0 {GROUPS[g]} {LABELS[lab]}"
        add(jid, f"python3 {TOOLDIR}/chunked_eval2.py {V8} {LAST} {BB} everyday_compressed auto {CHUNKS}/{jid} "
                 f"{EVALS['last']}/breaking_bad/everyday_val/{g}/{lab}/val_metrics.json {n} {' '.join(flags.split())}",
            prio=40 if g == "2-20" else 45)

# ---- append, and move the sampled results the full runs replace
listed = RUN / "jobs.jsonl"
have = {json.loads(l)["id"] for l in open(listed) if l.strip()}
new = [j for j in jobs if j["id"] not in have]
moved = 0
for j in new:
    out = Path(j["cmd"].split(" auto ")[1].split()[1]).parent if " auto " in j["cmd"] else None
    if out is not None and str(out).startswith(str(EVALS["best"])) and out.is_dir():
        dest = RUN / "eval_sampled" / out.relative_to(EVALS["best"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.move(str(out), str(dest))
            moved += 1
with open(listed, "a") as f:
    for j in new:
        f.write(json.dumps(j) + "\n")
# the sampled thin preparations of phase 1 are superseded by the full ones: never run them
for old_id in ("prep_bone_synthetic@fractura_thin0.015_predicted", "prep_bone_synthetic@fractura_thin0.015_true",
               "prep_fantastic_breaks@fb_thin0.015_predicted", "prep_fantastic_breaks@fb_thin0.015_true"):
    marker = RUN / "state" / f"{old_id}.done"
    if not marker.exists() and not (RUN / "state" / f"{old_id}.running").exists():
        marker.write_text("superseded by the full run (phase 2)\n")
print(f"{len(new)} jobs added ({len(jobs) - len(new)} listed before); {moved} sampled result folders moved")
