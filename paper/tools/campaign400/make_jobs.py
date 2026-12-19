"""Writes campaign/jobs.jsonl: every remaining test of notebook_3 (and the thesis's extra analyses) as CPU jobs.
usage: python3 make_jobs.py   (paths from the environment: WORK, V8, CKPT, BB, FRACTURA)
Rerunning rewrites the list; finished jobs keep their .done markers and are not run again."""
import json
import os
from pathlib import Path

WORK, V8, CKPT, BB, FRACTURA = (os.environ[k] for k in ("WORK", "V8", "CKPT", "BB", "FRACTURA"))
HERE = Path(WORK)                          # data: campaign/, FB_v1/, BB_full/ and the markers
TOOLDIR = Path(__file__).resolve().parent  # these scripts
RUN = HERE / "campaign"
CONV, EVAL = RUN / "converted", RUN / "eval"
CHANCE = RUN / "chance" / "chance.pt"
FB_ROOT = HERE / "FB_v1"
BB_FULL = HERE / "BB_full"
FB_SWEEP = 50   # Fantastic Breaks objects in the sweep preparations   # every subset of the Breaking Bad archive
FR = {n: f"{FRACTURA}/{n}.hdf5" for n in ("fractura_real", "bone_real", "bone_synthetic")}
TOOLS = TOOLDIR.parent / "prelim"
jobs = []


def add(job_id, cmd, deps=(), prio=50, cwd=V8):
    jobs.append({"id": job_id, "cmd": cmd, "deps": list(deps), "prio": prio, "cwd": cwd})


GROUPS = {"2-20": "--max_fragments 20", "21+": "--min_fragments 21 --max_fragments 0"}
LABELS = {"predicted": "", "true": "--label_method marked"}


def evaluate(job_id, root, subset, split, group, labels, out, extra="", limit=0, ckpt=CKPT, deps=(), prio=50):
    lim = f"--val_steps {limit} --batch_size 1 --micro_batch_scenes 1" if limit else ""
    cmd = (f"python3 -m scripts.train --evaluate --checkpoint {ckpt} --root_dir {root} --data_subsets {subset} "
           f"--split {split} --modes_per_scene 0 {GROUPS[group] if group in GROUPS else group} {LABELS[labels]} "
           f"{extra} {lim} --num_workers 0 --checkpoint_dir {out}")
    add(job_id, " ".join(cmd.split()), deps, prio)


# ---- the untrained network (the notebook's make_chance_checkpoint)
add("chance_ckpt", f"python3 {TOOLDIR}/make_chance.py {CKPT} {CHANCE}", prio=0)

# ---- scan preparations (notebook Section 6, with the sweep)
EDGES = ["0.020", "0.0175", "0.015", "0.0125", "0.010", "0.0075"]
FR_SRC = " ".join(FR.values())
conv_prio = {"0.015": 5, "0.0125": 5, "0.0075": 6}
# conversions: V8's scripts.convert_external, through convert_resumable.py (a rerun after a machine restart converts
# only what is left; the first preparations ran the CLI itself, which gives the same files)
CONVERT = f"python3 {TOOLDIR}/convert_resumable.py {V8}"
for e in EDGES:
    add(f"conv_fractura_iso{e}", f"{CONVERT} {FR_SRC} --out {CONV}/fractura_iso{e} --edge {e} --isotropic",
        prio=conv_prio.get(e, 60))
    if e == "0.0075":   # the paper's preparation: every object, in three shards run side by side
        shards = []
        for a, b in ((0, 50), (50, 100), (100, 150)):
            add(f"conv_fb_iso{e}_s{a}", f"python3 {TOOLDIR}/convert_shard.py {V8} {FB_ROOT} fantastic_breaks "
                f"{CONV}/fb_iso{e} {e} {a} {b} --isotropic", deps=["fb_extracted"], prio=3)
            shards.append(f"conv_fb_iso{e}_s{a}")
        add(f"conv_fb_iso{e}", f"python3 {TOOLDIR}/convert_shard.py {V8} {FB_ROOT} fantastic_breaks "
            f"{CONV}/fb_iso{e} MERGE", deps=shards, prio=3)
    else:               # the sweep: 50 evenly spread objects (about 3 CPU minutes an object per edge)
        add(f"conv_fb_iso{e}", f"{CONVERT} --pick {FB_SWEEP} {FB_ROOT} --subsets fantastic_breaks "
            f"--out {CONV}/fb_iso{e} --edge {e} --isotropic", deps=["fb_extracted"], prio=18 if e == "0.015" else 80)
add("conv_bone_synthetic_cleaned", f"{CONVERT} {FR['bone_synthetic']} --out {CONV}/bone_synthetic_cleaned "
    f"--no_thinning", prio=5)
add("conv_fractura_thin0.015", f"{CONVERT} {FR_SRC} --out {CONV}/fractura_thin0.015 --edge 0.015", prio=62)
add("conv_fb_thin0.015", f"{CONVERT} --pick {FB_SWEEP} {FB_ROOT} --subsets fantastic_breaks "
    f"--out {CONV}/fb_thin0.015 --edge 0.015", deps=["fb_extracted"], prio=62)
add("fb_extracted", f"sh -c 'while [ ! -f {HERE}/extract_fb.done ]; do sleep 30; done'", prio=0)

# ---- the scans in the paper's preparation (notebook Section 7): every test
SYN_N = 100
SCAN_SETS = {"fantastic_breaks": "fb_iso0.0075", "fractura_real": "fractura_iso0.015",
             "bone_real": "fractura_iso0.0125", "bone_synthetic": "bone_synthetic_cleaned"}
SCAN_EXTRA = [("chance", ["predicted", "true"], "", "chance"), ("cosine", ["predicted", "true"], "--match_metric cosine", None),
              ("global", ["predicted"], "--placement global", None), ("collision", ["predicted"], "--collision", None),
              ("cutoff0.3", ["predicted"], "--segment_threshold 0.3", None),
              ("cutoff0.7", ["predicted"], "--segment_threshold 0.7", None)]
for name, prep in SCAN_SETS.items():
    groups = ["2-20", "21+"] if name == "bone_synthetic" else ["2-20"]
    for g in groups:
        for lab in LABELS:
            evaluate(f"scan_{name}_{g}_{lab}", f"{CONV}/{prep}", name, "all", g, lab,
                     f"{EVAL}/scans/{name}/{g}/{lab}", deps=[f"conv_{prep}"], prio=10)
        for variant, labs, flags, which in SCAN_EXTRA:
            for lab in labs:
                is_chance = which == "chance"
                evaluate(f"scan_{name}_{g}_{lab}-{variant}", f"{CONV}/{prep}", name, "all", g, lab,
                         f"{EVAL}/scans/{name}/{g}/{lab}-{variant}", extra=flags,
                         ckpt=CHANCE if is_chance else CKPT,
                         deps=[f"conv_{prep}"] + (["chance_ckpt"] if is_chance else []),
                         prio=15 if is_chance else 70,
                         limit={"bone_synthetic": SYN_N, "fantastic_breaks": FB_SWEEP}.get(name, 0))

SYN_N = 100   # simulated bones: 100 spread scenes for the sweep and the other tests
# ---- every other preparation (the sweep, the dossier's Figure 25/26), default test, both labels
for e in EDGES:
    for subset in ("fractura_real", "bone_real", "bone_synthetic"):
        prep = f"fractura_iso{e}"
        if SCAN_SETS.get(subset) == prep:
            continue
        for lab in LABELS:
            evaluate(f"prep_{subset}@{prep}_{lab}", f"{CONV}/{prep}", subset, "all", "2-20", lab,
                     f"{EVAL}/preparations/{subset}@{prep}/2-20/{lab}", deps=[f"conv_{prep}"], prio=55,
                     limit=SYN_N if subset == "bone_synthetic" else 0)
    prep = f"fb_iso{e}"
    if SCAN_SETS["fantastic_breaks"] != prep:
        for lab in LABELS:
            evaluate(f"prep_fantastic_breaks@{prep}_{lab}", f"{CONV}/{prep}", "fantastic_breaks", "all", "2-20", lab,
                     f"{EVAL}/preparations/fantastic_breaks@{prep}/2-20/{lab}", deps=[f"conv_{prep}"], prio=55)
for subset, prep in [("fractura_real", "fractura_thin0.015"), ("bone_real", "fractura_thin0.015"),
                     ("bone_synthetic", "fractura_thin0.015"), ("fantastic_breaks", "fb_thin0.015")]:
    for lab in LABELS:
        evaluate(f"prep_{subset}@{prep}_{lab}", f"{CONV}/{prep}", subset, "all", "2-20", lab,
                 f"{EVAL}/preparations/{subset}@{prep}/2-20/{lab}", deps=[f"conv_{prep}"], prio=75,
                 limit=SYN_N if subset == "bone_synthetic" else 0)
        # the training remesher at 0.015 on the thinned scans (the edge figure's star)
        evaluate(f"prep_{subset}@{prep}+train0.015_{lab}", f"{CONV}/{prep}", subset, "all", "2-20", lab,
                 f"{EVAL}/preparations/{subset}@{prep}+train0.015/2-20/{lab}", extra="--remesh_edge 0.015 0.015",
                 deps=[f"conv_{prep}"], prio=65, limit=SYN_N if subset == "bone_synthetic" else 0)

# ---- Breaking Bad (notebook Section 3, the tests that did not run), on 600 scenes spread over the 2-20 group
N = 600
for lab in LABELS:
    evaluate(f"bb_default_{lab}", BB, "everyday_compressed", "val", "2-20", lab,
             f"{EVAL}/breaking_bad/everyday_val/2-20/{lab}-s{N}", limit=N, prio=20)
BB_EXTRA = [("remeshed", ["predicted", "true"], "--remesh_edge 0.012 0.018 --remesh_gap 0.003 --remesh_jitter 0.0005"),
            ("jitter0.01", ["predicted"], "--jitter 0.01"), ("drop0.5", ["predicted"], "--drop 0.5"),
            ("seed1", ["predicted"], "--seed 1"), ("seed2", ["predicted"], "--seed 2")]
# the variants score exactly the default's scenes, through chunked_eval.py: V8's --evaluate on chunks of 60 of them
# (symlinked subsets of the data), resumable after a machine restart and identical to one evaluation of the list
REF = f"{EVAL}/breaking_bad/everyday_val/2-20/predicted-s{N}/val_metrics.json"
# every piece remeshed on its own and nothing else (no opening, no jitter): the two sides of a break lie on one
# surface but share no vertices, as when point clouds are sampled per fragment
BB_EXTRA += [("remeshedclean", ["predicted", "true"], "--remesh_edge 0.012 0.018")]
for variant, labs, flags in BB_EXTRA:
    for lab in labs:
        add(f"bb_{variant}_{lab}", f"python3 {TOOLDIR}/chunked_eval.py {V8} {CKPT} {BB} everyday_compressed {REF} "
            f"{RUN}/chunks/bb_{variant}_{lab} {EVAL}/breaking_bad/everyday_val/2-20/{lab}-{variant}-s{N}/val_metrics.json "
            f"60 --max_fragments 20 {flags} {LABELS[lab]}".strip(), deps=["bb_default_predicted"],
            prio=85 if (variant, lab) == ("remeshedclean", "true") else 40)
for g in GROUPS:
    for lab in LABELS:
        evaluate(f"bb_vcval_{g}_{lab}", BB_FULL, "volume_constrained-everyday_compressed", "val", g, lab,
                 f"{EVAL}/breaking_bad/vc_everyday_val/{g}/{lab}" + (f"-s{N}" if g == "2-20" else ""),
                 limit=N if g == "2-20" else 0, prio=45, deps=["bb_full_ready"])
# accuracy against the number of pieces: a spread sample of every bin of the held-out everyday objects
BINS = [(2, 2, 100), (3, 3, 100), (4, 4, 100), (5, 6, 100), (7, 9, 100), (10, 14, 100), (15, 20, 100),
        (21, 30, 80), (31, 50, 60), (51, 0, 50)]
for lo, hi, n in BINS:
    # the two largest bins never side by side: together with two other jobs they outgrew a 14 GB memory limit
    evaluate(f"bb_pieces_{lo}-{hi}", BB, "everyday_compressed", "val", f"--min_fragments {lo} --max_fragments {hi}",
             "predicted", f"{EVAL}/breaking_bad/everyday_val_pieces/{lo}-{hi}/predicted", limit=n, prio=25,
             deps=["bb_pieces_51-0"] if lo == 31 else [])
# GARF's missing and extraneous protocol (the paper's tool, V8 unchanged)
add("bb_robust", f"mkdir -p {EVAL}/robust && python3 {TOOLS}/run_robust.py {V8} {BB_FULL} {CKPT} {EVAL}/robust/robust.json 200 0 {BB_FULL} "
    f"everyday_compressed", prio=22, deps=["bb_full_ready"])
add("bb_full_ready", f"sh -c 'while [ ! -f {HERE}/bb_full.done ]; do sleep 30; done'", prio=0)
# the equivariance check: the same scenes under three scatter rotations
add("bb_equivariance", f"python3 {TOOLDIR}/equivariance.py {V8} {BB} {CKPT} {EVAL}/equivariance", prio=30)

# ---- inside the network (the dossier's analysis report, Section 15), common preparation: isotropic 0.015
ANA = f"{TOOLDIR}/analysis400.py"
for job_id, group, dep, extra in [("ana_bb", "Breaking Bad", None, ""),
                                  ("ana_synth", "synthetic bones", "conv_fractura_iso0.015", ""),
                                  ("ana_ceramics", "ceramics (Fractura)", "conv_fractura_iso0.015", ""),
                                  ("ana_bones", "bones (Fractura)", "conv_fractura_iso0.015", ""),
                                  ("ana_eggs", "eggs (Fractura)", "conv_fractura_iso0.015", ""),
                                  ("ana_pig", "bone_real", "conv_fractura_iso0.015", ""),
                                  ("ana_fb", "Fantastic Breaks", "conv_fb_iso0.015", ""),
                                  ("ana_fb_head", "Fantastic Breaks", "conv_fb_iso0.015", "--limit 150 --parts head")]:
    add(job_id, f'python3 {ANA} {V8} {CKPT} "{group}" {RUN}/analysis/{job_id}.json {extra}',
        deps=[dep] if dep else [], prio=19)
add("ana_dir", f"mkdir -p {RUN}/analysis", prio=0)

RUN.mkdir(parents=True, exist_ok=True)
with open(RUN / "jobs.jsonl", "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(len(jobs), "jobs")
