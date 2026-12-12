#!/usr/bin/env bash
# Figure 1 (fig:teaser): GARF's Fig. 4 panels for seven Breaking Bad assemblies, with ours added.
#
# Steps, as run for the paper (the variables are local paths):
#   V8    a checkout of the V8 branch (its code is used, not changed)
#   BB    a Breaking Bad root holding the volume-constrained everyday and artifact subsets
#   CKPT  our checkpoint (the figure used the public best.pt; re-run with the final one)
#   GARF  GARF's paper (arXiv 2504.05400), whose page 5 holds its Fig. 4
#
# Which scenes: GARF colours fragment k of a pattern (file order) with colour k of the palette
# in garf_palette.py. Under that rule its seven Breaking Bad panels match these volume-constrained
# patterns (find_garf_scenes.py scores every pattern of a set of objects against a panel):
#   tube  everyday Cup/3a3b19614d545834cd321262c762dc9 mode_12
#   bowl  everyday Cup/4361d71e2fb5206b3db3d3acce75295 mode_10
#   cup   everyday Cup/fc035f7d732166b97b6fd5468f603b31 mode_15
#   mug   everyday Mug/1ea9ea99ac8ed233bf355ac8109b9988 mode_10
#   plate everyday Mirror/65a34810e74a58ab35836c728d324152 mode_8
#   cat   artifact 81369_sf mode_7
#   bust  artifact 75654_sf mode_18
# Its three Fractura synthetic bones are not in the released Fractura files (nor in the bone folder
# GARF's README links, which holds the same files, or in its repository's demo gallery), so they
# are left out.
# cams/*.json hold the cameras fitted to GARF's ground-truth panels (fit_camera.py; the cup was
# pinned to azimuth -90, elevation 20, the view of the others, as its silhouette is round).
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
python3 "$here/dump_find.py" "$V8" "$BB" "$CKPT" "$work/dumps" -1 $A artifact 81369_sf/mode_7 \
  75654_sf/mode_18

# 3. Render jobs, then three.js in headless Chromium (needs node, playwright and
#    `npm install three@0.170.0` in $here/lib)
d=$work/dumps; j=$work/jobs
python3 "$here/prepare_jobs.py" "$d/Cup_3a3b19614d545834cd321262c762dc9_mode_12.npz" "$here/cams/tube.json" tube "$j"
python3 "$here/prepare_jobs.py" "$d/Cup_4361d71e2fb5206b3db3d3acce75295_mode_10.npz" "$here/cams/bowl.json" bowl "$j"
python3 "$here/prepare_jobs.py" "$d/Cup_fc035f7d732166b97b6fd5468f603b31_mode_15.npz" "$here/cams/cup.json" cup "$j"
python3 "$here/prepare_jobs.py" "$d/Mug_1ea9ea99ac8ed233bf355ac8109b9988_mode_10.npz" "$here/cams/mug.json" mug "$j"
python3 "$here/prepare_jobs.py" "$d/Mirror_65a34810e74a58ab35836c728d324152_mode_8.npz" "$here/cams/plate.json" plate "$j"
python3 "$here/prepare_jobs.py" "$d/81369_sf_mode_7.npz" "$here/cams/cat.json" cat "$j"
python3 "$here/prepare_jobs.py" "$d/75654_sf_mode_18.npz" "$here/cams/bust.json" bust "$j"
node "$here/render.mjs" "$j" "$work/renders" 2 tube_ours bowl_ours cup_ours mug_ours plate_ours cat_ours \
  bust_ours

# 4. The cells LaTeX reads (figures/teaser): GARF's four rows and ours, one crop box per object
python3 -I "$here/make_cells.py" "$work/garf" "$work/renders" "$here/../../teaser"
