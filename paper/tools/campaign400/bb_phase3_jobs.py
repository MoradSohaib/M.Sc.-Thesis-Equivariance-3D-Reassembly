"""Phase 3 of the CPU campaign: every Breaking Bad evaluation on all its instances, for best.pt and last.pt, through
chunked_eval2.py (resumable) on V8's own scene lists (list_scenes.py).

best.pt: the held-out everyday objects in full (per scene, for the piece-count figure and a like-for-like comparison),
  the tests that ran on 600 of them (remeshing, opened breaks, noise, dropped vertices, seeds) on all of them, the
  volume-constrained held-out objects in full and the missing/extra test on all 1,801 eligible assemblies; the GPU
  already scored the rest of its main table and its other tests on every instance.
last.pt: all of that, the remaining tests (cosine, global, collision, cut-offs) and its whole main table (artifact,
  volume-constrained artifact, everyday training objects, volume-constrained everyday).
usage: python3 bb_phase3_jobs.py   (paths from the environment: WORK, V8, CKPT, BB)"""
import json
import os
from pathlib import Path

WORK, V8, CKPT, BB = (os.environ[k] for k in ("WORK", "V8", "CKPT", "BB"))
HERE = Path(WORK)
TOOLDIR = Path(__file__).resolve().parent
RUN = HERE / "campaign"
CHUNKS = RUN / "chunks"
BB_FULL = HERE / "BB_full"
CKPTS = {"best": CKPT, "last": str(Path(CKPT).with_name("last.pt"))}
EVALS = {"best": RUN / "eval", "last": RUN / "eval_last"}
GROUPS = {"2-20": ("2", "20", "--max_fragments 20"), "21+": ("21", "0", "--min_fragments 21 --max_fragments 0")}
LABELS = {"predicted": "", "true": "--label_method marked"}
SETS = {"everyday_val": (BB, "everyday_compressed", "val"),
        "everyday_train": (BB, "everyday_compressed", "train"),
        "artifact": (BB_FULL, "artifact_compressed", "all"),
        "vc_artifact": (BB_FULL, "volume_constrained-artifact_compressed", "all"),
        "vc_everyday": (BB_FULL, "volume_constrained-everyday_compressed", "all"),
        "vc_everyday_val": (BB_FULL, "volume_constrained-everyday_compressed", "val")}
REMESHED = "--remesh_edge 0.012 0.018 --remesh_gap 0.003 --remesh_jitter 0.0005"
EXTRA = {"best": [("remeshed", ["predicted", "true"], REMESHED),
                  ("remeshedclean", ["predicted", "true"], "--remesh_edge 0.012 0.018"),
                  ("jitter0.01", ["predicted"], "--jitter 0.01"), ("drop0.5", ["predicted"], "--drop 0.5"),
                  ("seed1", ["predicted"], "--seed 1"), ("seed2", ["predicted"], "--seed 2")]}
EXTRA["last"] = [("cosine", ["predicted", "true"], "--match_metric cosine"), ("global", ["predicted"], "--placement global"),
                 ("collision", ["predicted"], "--collision"), ("cutoff0.3", ["predicted"], "--segment_threshold 0.3"),
                 ("cutoff0.7", ["predicted"], "--segment_threshold 0.7")] + EXTRA["best"]
jobs = []


def evaluate(job_id, which, name, group, labels, extra="", variant="default", prio=50):
    root, subset, split = SETS[name]
    low, high, flags = GROUPS[group]
    work = CHUNKS / job_id
    folder = f"{EVALS[which]}/breaking_bad/{name}/{group}/{labels}" + ("" if variant == "default" else f"-{variant}")
    chunk = 30 if group == "21+" else (80 if "remesh" in variant else 100)
    v8flags = f"--split {split} --modes_per_scene 0 {flags} {LABELS[labels]} {extra}"
    cmd = (f"mkdir -p {work} && ([ -f {work}/scenes.json ] || python3 {TOOLDIR}/list_scenes.py {V8} {root} {subset} "
           f"{split} {low} {high} {work}/scenes.json) && python3 {TOOLDIR}/chunked_eval2.py {V8} {CKPTS[which]} {root} "
           f"{subset} auto {work} {folder}/{split}_metrics.json {chunk} {' '.join(v8flags.split())}")
    jobs.append({"id": job_id, "cmd": cmd, "deps": [], "prio": prio, "cwd": V8})


for which in ("best", "last"):
    if which == "best":       # last.pt's held-out runs are listed already (phase 2); best.pt's here, in full
        for g in GROUPS:
            for lab in LABELS:
                evaluate(f"best_bb_full_{g}_{lab}", which, "everyday_val", g, lab, prio=41 if g == "2-20" else 46)
    for variant, labs, flags in EXTRA[which]:
        for lab in labs:
            evaluate(f"{which}_bbfull_{lab}-{variant}", which, "everyday_val", "2-20", lab, flags, variant, prio=50)
    for g in (["2-20"] if which == "best" else ["2-20", "21+"]):
        for lab in LABELS:
            evaluate(f"{which}_vcval_full_{g}_{lab}", which, "vc_everyday_val", g, lab, prio=55)
    out = EVALS[which] / "robust_full"
    jobs.append({"id": f"{which}_robust_full", "prio": 60, "deps": [], "cwd": V8,
                 "cmd": f"mkdir -p {out} && python3 {TOOLDIR.parent}/prelim/"
                        f"run_robust.py {V8} {BB_FULL} {CKPTS[which]} {out}/robust.json 1801 0 {BB_FULL} everyday_compressed"})
for name, prio in (("artifact", 70), ("vc_artifact", 70), ("everyday_train", 80), ("vc_everyday", 80)):
    for g in GROUPS:
        for lab in LABELS:
            evaluate(f"last_main_{name}_{g}_{lab}", "last", name, g, lab, prio=prio)

listed = RUN / "jobs.jsonl"
have = {json.loads(l)["id"] for l in open(listed) if l.strip()}
new = [j for j in jobs if j["id"] not in have]
with open(listed, "a") as f:
    for j in new:
        f.write(json.dumps(j) + "\n")
print(f"{len(new)} jobs added")
