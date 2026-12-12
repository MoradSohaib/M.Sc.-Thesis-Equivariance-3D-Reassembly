#!/usr/bin/env bash
# Figure 1 (fig:teaser): GARF's Fig. 4 panels for six Breaking Bad assemblies, with ours added.
#
# Steps, as run for the paper (the variables are local paths):
#   V8    a checkout of the V8 branch (its code is used, not changed)
#   BB    a Breaking Bad root holding the volume-constrained everyday and artifact subsets
#   CKPT  our checkpoint (the figure used the public best.pt; re-run with the final one)
#   GARF  GARF's paper (arXiv 2504.05400), whose page 5 holds its Fig. 4
#   DOSSIER_DUMPS  the dossier's data/renders folder (prediction dumps of scanned scenes)
#
# Which scenes: GARF colours fragment k of a pattern (file order) with colour k of the palette
# in garf_palette.py. Under that rule the six panels match these volume-constrained patterns:
#   tube  everyday Cup/3a3b19614d545834cd321262c762dc9 mode_12
#   bowl  everyday Cup/4361d71e2fb5206b3db3d3acce75295 mode_10
#   cup   everyday Cup/fc035f7d732166b97b6fd5468f603b31 mode_15
#   mug   everyday Mug/1ea9ea99ac8ed233bf355ac8109b9988 mode_10
#   plate everyday Mirror/65a34810e74a58ab35836c728d324152 mode_8
#   cat   artifact 81369_sf mode_7
# cams/*.json hold the cameras fitted to GARF's ground-truth panels (fit_camera.py; the cup was
# pinned to azimuth -90, elevation 20, the view of the others, as its silhouette is round).
# The last three columns (bone, fb, ceramic) show objects GARF draws no panel for: a Fractura
# synthetic pig bone, Fantastic Breaks 00003 and Fractura's narrow_bottle4, from the dossier's
# prediction dumps (DOSSIER_DUMPS: syn_pig4.npz, fb_00003.npz, cer_bottle4.npz), framed by
# frame_camera.py at azimuth 30, elevation 20 (cams/bone.json, fb.json, ceramic.json).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${WORK:-$here/work}
mkdir -p "$work/dumps" "$work/jobs" "$work/renders" "$work/garf"
E=volume_constrained-everyday_compressed
A=volume_constrained-artifact_compressed

# 1. GARF's panels (not committed: GARF's figure content)
python3 -I "$here/extract_garf_panels.py" "$GARF" "$work/garf"

# 2. Our reassemblies (CPU is enough: about 20 s a scene)
python3 "$here/dump_find.py" "$V8" "$BB" "$CKPT" "$work/dumps" -1 $E everyday \
  Cup/3a3b19614d545834cd321262c762dc9/mode_12 Cup/4361d71e2fb5206b3db3d3acce75295/mode_10 \
  Cup/fc035f7d732166b97b6fd5468f603b31/mode_15 Mug/1ea9ea99ac8ed233bf355ac8109b9988/mode_10 \
  Mirror/65a34810e74a58ab35836c728d324152/mode_8
python3 "$here/dump_find.py" "$V8" "$BB" "$CKPT" "$work/dumps" -1 $A artifact 81369_sf/mode_7

# 3. Render jobs, then three.js in headless Chromium (needs node, playwright and
#    `npm install three@0.170.0` in $here/lib)
d=$work/dumps; j=$work/jobs
python3 "$here/prepare_jobs.py" "$d/Cup_3a3b19614d545834cd321262c762dc9_mode_12.npz" "$here/cams/tube.json" tube "$j"
python3 "$here/prepare_jobs.py" "$d/Cup_4361d71e2fb5206b3db3d3acce75295_mode_10.npz" "$here/cams/bowl.json" bowl "$j"
python3 "$here/prepare_jobs.py" "$d/Cup_fc035f7d732166b97b6fd5468f603b31_mode_15.npz" "$here/cams/cup.json" cup "$j"
python3 "$here/prepare_jobs.py" "$d/Mug_1ea9ea99ac8ed233bf355ac8109b9988_mode_10.npz" "$here/cams/mug.json" mug "$j"
python3 "$here/prepare_jobs.py" "$d/Mirror_65a34810e74a58ab35836c728d324152_mode_8.npz" "$here/cams/plate.json" plate "$j"
python3 "$here/prepare_jobs.py" "$d/81369_sf_mode_7.npz" "$here/cams/cat.json" cat "$j"
for pair in bone:syn_pig4 fb:fb_00003 ceramic:cer_bottle4; do
  python3 "$here/prepare_jobs.py" "$DOSSIER_DUMPS/${pair#*:}.npz" "$here/cams/${pair%%:*}.json" "${pair%%:*}" "$j"
done
node "$here/render.mjs" "$j" "$work/renders" 2 tube_ours bowl_ours cup_ours mug_ours plate_ours cat_ours \
  bone_ours bone_gt fb_ours fb_gt ceramic_ours ceramic_gt

# 4. The cells LaTeX reads (figures/teaser): GARF's four rows and ours, one crop box per object
python3 -I "$here/make_cells.py" "$work/garf" "$work/renders" "$here/../../teaser"
