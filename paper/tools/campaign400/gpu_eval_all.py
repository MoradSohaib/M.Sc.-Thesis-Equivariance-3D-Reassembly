"""Every Breaking Bad evaluation of the 400-epoch run on all its instances, for best.pt and last.pt, on a GPU, each
result uploaded to the Hugging Face repository the moment it is finished (V8 unchanged).

What runs, per checkpoint (skipped when its result is already on disk or in the repository):
  - the main table: everyday (held-out and training objects), artifact, volume-constrained artifact and everyday,
    each 2-20 and 21+ pieces, with predicted and with true breaks (notebook 3's cell "The main table");
  - every other test on all held-out everyday assemblies of 2-20 pieces: cosine matching, global placement, pushing
    pieces apart, head thresholds 0.3 and 0.7, every piece remeshed, remeshed with opened and jittered breaks, vertex
    noise 0.01, half the break vertices dropped, seeds 1 and 2 (the untrained network once, under best.pt);
  - the volume-constrained held-out everyday objects (2-20 and 21+, both labels);
  - GARF's missing and extraneous fragments test on all 1,801 eligible assemblies (paper/tools/prelim/run_robust.py).
Results go to OUT/<checkpoint>/<dataset>/<set>/<group>/<labels>[-<variant>]/ as V8 writes them, and to
results/<checkpoint>/... in the repository. A rerun (a new session) continues where the last one stopped.

usage (in the notebook's environment, from any folder):
  export HF_TOKEN=...                      # write access to --repo; never written to disk by this script
  python3 gpu_eval_all.py --v8 /path/to/v8-checkout --bb /path/to/breaking_bad --ckpt_dir /path/to/checkpoint-v8-400 \\
      --out /path/to/eval-400 --repo Shmits/test400 [--which best,last] [--only main,extra,vc,robust] [--dry_run]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--v8", required=True, help="the V8 checkout (its code is run, never changed)")
p.add_argument("--bb", required=True, help="Breaking Bad root holding every subset the notebook downloads")
p.add_argument("--ckpt_dir", required=True, help="folder with best.pt and last.pt")
p.add_argument("--out", required=True, help="results folder")
p.add_argument("--repo", default="Shmits/test400", help="Hugging Face repository the results are uploaded to")
p.add_argument("--which", default="best,last")
p.add_argument("--only", default="main,extra,vc,robust")
p.add_argument("--num_workers", type=int, default=4)
p.add_argument("--dry_run", action="store_true", help="print what would run, run nothing")
args = p.parse_args()
OUT = Path(args.out)
TOOLS = Path(__file__).resolve().parent

BB_SETS = {"everyday_val": ("everyday_compressed", "val"), "everyday_train": ("everyday_compressed", "train"),
           "artifact": ("artifact_compressed", "all"), "vc_artifact": ("volume_constrained-artifact_compressed", "all"),
           "vc_everyday": ("volume_constrained-everyday_compressed", "all")}
GROUPS = {"2-20": ["--max_fragments", "20"], "21+": ["--min_fragments", "21", "--max_fragments", "0"]}
LABELS = {"predicted": [], "true": ["--label_method", "marked"]}
EXTRA = [("cosine", ["predicted", "true"], ["--match_metric", "cosine"]),
         ("global", ["predicted"], ["--placement", "global"]), ("collision", ["predicted"], ["--collision"]),
         ("cutoff0.3", ["predicted"], ["--segment_threshold", "0.3"]),
         ("cutoff0.7", ["predicted"], ["--segment_threshold", "0.7"]),
         ("remeshedclean", ["predicted", "true"], ["--remesh_edge", "0.012", "0.018"]),
         ("remeshed", ["predicted", "true"], ["--remesh_edge", "0.012", "0.018", "--remesh_gap", "0.003",
                                              "--remesh_jitter", "0.0005"]),
         ("jitter0.01", ["predicted"], ["--jitter", "0.01"]), ("drop0.5", ["predicted"], ["--drop", "0.5"]),
         ("seed1", ["predicted"], ["--seed", "1"]), ("seed2", ["predicted"], ["--seed", "2"])]

api, remote = None, set()
if not args.dry_run:
    if not os.environ.get("HF_TOKEN"):
        sys.exit("set HF_TOKEN (write access to the repository) first, or pass --dry_run")
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    remote = {f for f in api.list_repo_files(args.repo) if f.startswith("results/")}


def uploaded(prefix):
    return any(f.startswith(prefix + "/") for f in remote)


def upload(folder, prefix):
    """The finished folder to results/<prefix> in the repository (a few tries: the network may hiccup)."""
    for attempt in range(4):
        try:
            api.upload_folder(folder_path=str(folder), path_in_repo=prefix, repo_id=args.repo,
                              commit_message=f"results: {prefix}")
            remote.add(prefix + "/done")
            print(f"    uploaded to {args.repo}: {prefix}", flush=True)
            return
        except Exception as error:                      # noqa: BLE001 -- retried, then reported
            print(f"    upload failed ({error}); retrying", flush=True)
            time.sleep(30 * (attempt + 1))
    print(f"    NOT uploaded: {prefix} (the result stays in {folder}; rerun to retry)", flush=True)


def evaluate(tag, ckpt, dataset, name, subset, split, group, labels, extra=(), variant="default"):
    folder = f"{dataset}/{name}/{group}/{labels}" + ("" if variant == "default" else f"-{variant}")
    out, prefix = OUT / tag / folder, f"results/{tag}/{folder}"
    found = sorted(out.glob(f"{split}_metrics*.json")) or (out / "EMPTY").is_file()
    if uploaded(prefix):
        return
    if not found:
        cmd = [sys.executable, "-m", "scripts.train", "--evaluate", "--checkpoint", str(ckpt), "--root_dir", args.bb,
               "--data_subsets", subset, "--split", split, "--modes_per_scene", "0", *GROUPS[group], *LABELS[labels],
               *extra, "--num_gpus", "1", "--num_workers", str(args.num_workers), "--checkpoint_dir", str(out)]
        print(f"  {tag}/{folder}", flush=True)
        if args.dry_run:
            print("    " + " ".join(cmd))
            return
        out.mkdir(parents=True, exist_ok=True)
        run = subprocess.run(cmd, cwd=args.v8, capture_output=True, text=True)
        (out / "log.txt").write_text(run.stdout[-200000:] + run.stderr[-50000:])
        if run.returncode != 0:
            if "no break pattern of" in run.stdout + run.stderr or "no objects left" in run.stdout + run.stderr:
                (out / "EMPTY").write_text("no scene in this group\n")
            else:
                print(f"    FAILED (exit {run.returncode}); see {out / 'log.txt'}", flush=True)
                return
    if not args.dry_run:
        upload(out, prefix)


def robust(tag, ckpt):
    out, prefix = OUT / tag / "robust", f"results/{tag}/robust"
    if uploaded(prefix):
        return
    if not (out / "robust.json").is_file():
        cmd = [sys.executable, str(TOOLS.parent / "prelim" / "run_robust.py"), args.v8, args.bb, str(ckpt),
               str(out / "robust.json"), "1801", "0", args.bb, "everyday_compressed"]
        print(f"  {tag}/robust (all 1,801 eligible assemblies)", flush=True)
        if args.dry_run:
            print("    " + " ".join(cmd))
            return
        out.mkdir(parents=True, exist_ok=True)
        run = subprocess.run(cmd, cwd=args.v8, capture_output=True, text=True, env=dict(os.environ, ROBUST_DEVICE="cuda"))
        (out / "log.txt").write_text(run.stdout[-200000:] + run.stderr[-50000:])
        if run.returncode != 0:
            print(f"    FAILED (exit {run.returncode}); see {out / 'log.txt'}", flush=True)
            return
    if not args.dry_run:
        upload(out, prefix)


# the held-out sets and the other tests first (they decide between the checkpoints), the large sets last
CKPTS = [(w, Path(args.ckpt_dir) / f"{w}.pt", f"{Path(args.ckpt_dir).name}-{w}") for w in args.which.split(",")]
only = set(args.only.split(","))
HELD_OUT = ["everyday_val"]
for which, ckpt, tag in CKPTS:
    print(f"{ckpt}:", flush=True)
    if "main" in only:
        for name in HELD_OUT:
            subset, split = BB_SETS[name]
            for group in GROUPS:
                for labels in LABELS:
                    evaluate(tag, ckpt, "breaking_bad", name, subset, split, group, labels)
    if "extra" in only:
        for variant, labs, flags in EXTRA:
            for labels in labs:
                evaluate(tag, ckpt, "breaking_bad", "everyday_val", "everyday_compressed", "val", "2-20", labels,
                         flags, variant)
        if which == "best":                              # the untrained network does not depend on the checkpoint
            chance = Path(args.ckpt_dir) / "chance.pt"
            if chance.is_file():
                for labels in LABELS:
                    evaluate(tag, chance, "breaking_bad", "everyday_val", "everyday_compressed", "val", "2-20",
                             labels, (), "chance")
    if "vc" in only:
        for group in GROUPS:
            for labels in LABELS:
                evaluate(tag, ckpt, "breaking_bad", "vc_everyday_val", "volume_constrained-everyday_compressed",
                         "val", group, labels)
for which, ckpt, tag in CKPTS:
    if "robust" in only:
        robust(tag, ckpt)
for which, ckpt, tag in CKPTS:
    if "main" in only:
        for name, (subset, split) in BB_SETS.items():
            if name in HELD_OUT:
                continue
            for group in GROUPS:
                for labels in LABELS:
                    evaluate(tag, ckpt, "breaking_bad", name, subset, split, group, labels)
print("done")
