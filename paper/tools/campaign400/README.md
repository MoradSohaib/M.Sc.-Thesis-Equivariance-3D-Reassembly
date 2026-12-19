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
