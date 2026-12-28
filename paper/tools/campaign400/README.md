# CPU campaign for the reported model (epoch 384)

These scripts scored the reported checkpoint (the 400-epoch run, best at epoch 384) on every test that
notebook 3 defines but could not finish within its sessions, and ran the analyses of the thesis and the paper. Everything
runs on CPU with the V8 branch's own code, which is imported and never changed. The results feed
`thesis/Pic/Results/data` and the paper's tables.

## What runs

`make_jobs.py` writes `campaign/jobs.jsonl`, one shell command per job with its dependencies and priority:

| Jobs | What they measure |
|---|---|
| `bb_default_*`, `bb_remeshed_*`, `bb_jitter0.01_*`, `bb_drop0.5_*`, `bb_seed1/2_*` | held-out everyday objects, 2-20 pieces, an even sample of 600 assemblies: the default and the perturbed inputs |
| `bb_vcval_*` | the volume-constrained held-out everyday objects (2-20 pieces: 600 assemblies; 21+: all) |
| `bb_pieces_*` | an even sample of every piece-count bin (100 per bin up to 20 pieces, then 80, 60 and 50) |
| `bb_robust` | GARF's missing and extraneous fragments protocol (`../prelim/run_robust.py`), 200 of the 1,801 eligible assemblies |
| `bb_equivariance` | six held-out assemblies under three scatter rotations (`equivariance.py`) |
| `conv_*` | the scans converted by V8's `scripts.convert_external`: isotropic edges 0.020 to 0.0075, thinning, cleaning |
| `scan_*` | every scan set in its reported preparation, predicted and true breaks, with the untrained network (`make_chance.py`) and the variants cosine, global, collision and cut-offs 0.3 and 0.7 |
| `prep_*` | the preparation sweep (every edge length, thinning, and thinning followed by the training remesher at 0.015) |
| `ana_*` | inside the network (`analysis400.py`): hit rate after every layer, cross-attention, the break head and its texture tests |

Fantastic Breaks enters the sweep and the variants with 50 evenly spread objects, and the simulated bones with 100
assemblies (a CPU converts one Fantastic Breaks object per edge length in about three minutes).

## How to run

```sh
export WORK=/path/to/work            # campaign/, FB_v1/ and BB_full/ are made here
export V8=/path/to/v8-checkout       # the V8 branch
export CKPT=/path/to/best.pt         # the reported checkpoint
export BB=/path/to/breaking_bad      # a Breaking Bad root holding everyday_compressed
export FRACTURA=/path/to/fractura    # fractura_real.hdf5, bone_real.hdf5, bone_synthetic.hdf5
python3 extract_fb.py fantastic_breaks.zip $WORK/FB_v1 && touch $WORK/extract_fb.done
python3 extract_bb.py breaking_bad.zip $WORK/BB_full $WORK/bb_full.done
python3 make_jobs.py
echo 4 > $WORK/campaign/slots.txt     # jobs side by side, one thread each
setsid nohup python3 scheduler.py $WORK/campaign > $WORK/campaign/scheduler.log 2>&1 &
sh status.sh                          # progress; delete a .failed marker to run that job again
python3 collect.py $WORK/campaign $WORK/campaign/results
python3 publish_data.py $WORK/campaign ../../../thesis/Pic/Results/data
```

The scheduler can be stopped (`touch $WORK/campaign/STOP`) and restarted at any time: finished jobs keep their
`.done` markers, and a job cut off by a machine restart runs again. The long jobs resume instead of starting over:
`convert_resumable.py` (V8's converter, keeping every converted assembly's report row as it is made) and
`chunked_eval.py` (V8's `--evaluate` on chunks of 60 of the default's 600 scenes, each chunk a folder of symlinks to
its scenes; V8 draws a scene's rotations, remeshing and RANSAC hypotheses from its name and the seed, so the merged
result equals one evaluation of the list, which a check on the default and on seed 1 confirmed scene by scene). Each job peaks at about 4 GB, so four jobs fit in 16 GB but not always in a 14 GB limit
(`memlog.sh` records it); the two largest piece-count bins therefore never run side by side.

## Figures

Prediction dumps of chosen scenes (`predict400.py`) feed `renders/figs400.py` (the thesis's break-head and
descriptor renders) and `renders/render_appendix.py` (the paper's scanned objects), drawn by three.js in headless
Chromium (`renders/render_vc.mjs`; `npm install three@0.170.0` in `paper/figures/src/teaser/lib`).
`thesis/Pic/Results/gen/tables400.py` and `campaign_plots.py` turn the published data into the thesis's table rows
and plots.

## Phase 2: every instance, both checkpoints

`phase2_jobs.py` appends the second phase to the same job list: Fantastic Breaks' sweep preparations converted for all
150 objects, every scan evaluation that ran on a sample (simulated bones 100 of 347, Fantastic Breaks 50 of 150) again on
all instances for best.pt, and every scan evaluation, the equivariance check and the held-out everyday Breaking Bad
assemblies for last.pt (into `campaign/eval_last`; `collect.py CAMPAIGN OUT eval_last` reads them). The sampled
results move to `campaign/eval_sampled`. `chunked_eval2.py` generalises `chunked_eval.py` to the converted scans and to
scene lists found on disk; on Breaking Bad and on the scans it reproduced single evaluations scene by scene.

## Breaking Bad on a GPU

The full Breaking Bad evaluations (about 100,000 assemblies per checkpoint with the training objects) would take
weeks on four CPU cores. `gpu_eval_all.py` runs them on a GPU with V8's own `--evaluate`, for best.pt and last.pt, in
order of importance (the held-out everyday sets, every other test on all of them, the volume-constrained held-out
objects, the missing/extra test on all 1,801 eligible assemblies, then the remaining sets), and uploads each finished
result to the Hugging Face repository at once, so nothing is lost when a session ends; a rerun continues. Pointed at
notebook 3's evaluation folder (`--out .../output/eval`), it finds best.pt's finished evaluations there and only
uploads them.

## Phase 3: Breaking Bad on all instances, on CPU

`bb_phase3_jobs.py` adds every Breaking Bad evaluation of both checkpoints on all instances to the same queue: the
held-out everyday assemblies (per scene), every other test on all 5,946 held-out assemblies of 2-20 pieces, the
volume-constrained held-out objects, the missing/extra test on all 1,801 eligible assemblies (`run_robust.py` now
resumes from its own output), and last.pt's whole main table. `list_scenes.py` gives each job V8's own list of its
patterns (official split, pattern filter, piece counts: 5,951 + 1,329 held-out everyday patterns, as V8 counts them).
On four cores this phase takes about two weeks; `gpu_eval_all.py` does the same on a GPU in about 13 hours.
Once `best_robust_full` has finished, `publish_data.py` publishes its 1,801 combinations in place of the 200-combination sample. When best.pt was chosen as the reported checkpoint (20 Dec), last.pt's jobs that had not yet run were cancelled (`campaign/CANCELLED_JOBS.txt`); the 302 jobs left in the queue all finished on 24 Dec.

## The models trained without augmentation and without the consistency term

The ablation of the thesis (section «اثر داده‌افزایی و هزینه سازگاری») and the paper (Sec. 7.3) compares the reported
model with the same network trained for 400 epochs without the augmentation (and so without the consistency term, which
V8 allows only with remeshing; run `v8-400-noaug`), and with the augmentation but without the consistency term
(`--w_consistency 0`, every other setting as reported; run `v8-400-nocons`). Notebook 11 scored each on the same
prepared scans in its own GPU run, beside the reported model, which scored the same on every assembly in both runs.

`noaug_compare.py` reads a run's evaluation folder and this campaign's (the preparation sweep of the reported model),
pairs them assembly by assembly, and writes `thesis/Pic/Results/data/noaug400.csv`; given the two training histories it
also writes `noaug400_epochs.csv`, the seconds of every epoch. `noaug_bb.py` does the same for the run's full Breaking
Bad evaluations against notebook 3's (`noaug400_bb.csv`, paired assembly by assembly on the held-out set, 2+ pooled
by weighting each group with its assemblies as the tables do). It computes part accuracy, rotation and translation
error and Chamfer distance as means over assemblies, the convention of notebook 3's table and of the published tables,
from the run's per-assembly files. The "Euler RMSE" column of notebook 11's table is V8's mean over pieces, a different
number, and is not used (the first version of `noaug400_bb.csv` took it, which put rotation errors too large by up to
4.4 degrees into the no-augmentation rows of the comparison tables).

The same two scripts with `--prefix nocons` write the run without the consistency term: `nocons400.csv`,
`nocons400_epochs.csv` and `nocons400_bb.csv`, and with `--scenes` also `nocons400_scenes.csv`, both models' part
accuracy on every scan assembly of the shared GPU run (the real bones' paired comparison comes from it).
`thesis/Pic/Results/gen/tables400.py` and `campaign_plots.py` read all of them for the thesis's tables and the edge
sweep's grey line.

```sh
D=thesis/Pic/Results/data
python3 noaug_compare.py $RUN/eval/checkpoint-v8-400-nocons-best $WORK/campaign/eval $D/nocons400.csv \
    reported/history.json nocons/history.json $D/nocons400_epochs.csv --prefix nocons --scenes $D/nocons400_scenes.csv
python3 noaug_bb.py $RUN/tables/checkpoint-v8-400-nocons-best/breaking_bad.csv $D/bb_eval_epoch384.csv $D/nocons400_bb.csv \
    $RUN/eval/checkpoint-v8-400-nocons-best/breaking_bad $WORK/campaign/eval/breaking_bad --prefix nocons
```

`remeshed_ablation.py` adds the remeshed Breaking Bad test of both runs (notebook 11's `bb_extra` variant `remeshed`):
the 5,946 held-out everyday assemblies of 2-20 pieces, every piece remeshed on its own with an edge drawn from
0.012-0.018, its breaks opened by up to 0.003 and jittered by 0.0005, with predicted and with true breaks. It checks that
every file used the same settings, pairs each run with this campaign's result of the same test for the reported model
(the "Remeshed, opened, jittered" rows of the paper's evaluation-choices table), and writes `remeshed400_ablation.csv`
(one row per model and label setting) and `remeshed400_scenes.csv` (every assembly's part accuracy for every model and
setting). `tables400.py` prints the remeshed row of the ablation table from it.

```sh
# the runs' files, from the outputs bucket:
#   v8-400-<run>/eval/checkpoint-v8-400-<run>-best/breaking_bad/everyday_val/2-20/<labels>-remeshed/
#   val_metrics_iso0.012-0.018j0.0005g0.003.json
C=$WORK/campaign/eval/breaking_bad/everyday_val/2-20
python3 remeshed_ablation.py $D/remeshed400_ablation.csv $D/remeshed400_scenes.csv \
    $C/predicted-remeshed/val_metrics.json $C/true-remeshed/val_metrics.json \
    --run noaug noaug_predicted_remeshed.json noaug_true_remeshed.json \
    --run nocons nocons_predicted_remeshed.json nocons_true_remeshed.json
```

(`$RUN` is the run's folder of the outputs bucket, here `v8-400-nocons`; the no-augmentation run is written the same
way without `--prefix`.)
