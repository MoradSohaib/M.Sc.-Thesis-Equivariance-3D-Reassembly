# Equivariant 3D Fracture Reassembly

Reassembling a shattered object from its fragments, with an SO(3)-equivariant
graph network trained on commodity hardware.

> **Branch V9** is V8 with one addition, texture-blind training, for a
> fine-tuning experiment. V8 stays the main version of the project.
> `--remesh_rough SHARE` roughens each perturbed training piece's intact surface
> toward its own break's roughness, by a share of the way drawn per piece from
> `[0, SHARE]` (`reassembly.data.remesh.roughen_pieces`). The fracture head
> learned that a rough surface is a break: on Breaking Bad a break is about 28
> times rougher than the intact surface, but on real bone only 3 to 4 times.
> With the flag at 0 (the default) V9 draws every number V8 draws and trains
> exactly as V8 does. The tests are in `tests/test_texture_blind.py`.

M.Sc. thesis project, built on the [Breaking Bad](https://breaking-bad-dataset.github.io/)
dataset. The data and geometry layer, the equivariant network and the training
engine are all here; the translation solver is not. Nothing has been trained on
the real dataset yet — see [Status](#status) before you plan around it.

**New here, or picking the project back up?** Start with
[`docs/PROJECT-STATE.md`](docs/PROJECT-STATE.md) — the pipeline, what the dataset
turned out to contain, every design decision and its evidence, and what is still
missing. [`docs/design-notes.md`](docs/design-notes.md) holds the technical
detail, and [`docs/figure-review.md`](docs/figure-review.md) checks the
explanatory GAT / VN / V-GAT posters against what the layers actually have to
satisfy — the V-GAT one specifies a layer that is **not** equivariant, so read
that before implementing anything from it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/fracture_reduction_dark.png">
  <img alt="Share of each fragment kept as fracture surface, and the spread across fragments" src="docs/fracture_reduction.png">
</picture>

> Rendered from the full dataset with
> `python -m scripts.plot_fracture_stats --stats out/stats_true.csv --both-themes`.

Over the full dataset — 1,096,825 fragments across 1,442 objects, extracted in
about an hour on 4 workers — the fracture surface is a small part of each mesh:

| | of all vertices | of all faces | of all edges |
|---|---|---|---|
| **removed** (original exterior) | **89.4%** | **93.8%** | **92.4%** |
| kept as fracture surface | 10.6% | 6.2% | 7.6% |

Size-weighted totals (`1 − Σkept / Σoriginal`) from the **coincidence** ground
truth: a vertex is fracture surface exactly when another fragment has a vertex
at the same point, which Breaking Bad makes decidable because fragments are
stored in their assembled frame.

The *per-fragment mean* is much lower — 49.9% of vertices — because most
fragments are small and small fragments are mostly fracture surface. Both are
reported because averaging percentages answers "what happens to a typical
fragment", not "how much data survives". The median fragment keeps **125
fracture vertices** out of 296.

> The `dihedral` heuristic, which is what you can compute at inference on a
> fragment in isolation, over-labels by **~3.9×** at its default threshold
> (precision 0.24, recall 0.93 against this ground truth). It also lights up
> handles, rims and feet — sharp because the object was *designed* that way. See
> [`docs/design-notes.md`](docs/design-notes.md) §4 and §9.

## What problem this solves

Given the fragments of a broken object, each in an arbitrary pose, recover the
rigid transform that puts every fragment back where it belongs.

The state of the art, [GARF](https://arxiv.org/abs/2504.05400), reaches 6.1°
rotation RMSE — but takes 4×H100 for 72 hours. **The thesis question is whether
equivariance can substitute for scale**: whether a network that is
SO(3)-equivariant *by construction* needs to see far fewer examples than one
that must learn rotational invariance from data, and can therefore be trained
on a 2×T4 budget.

Two commitments follow from that:

**Equivariance instead of augmentation.** A conventional network sees two
rotated copies of one fragment as unrelated inputs and must learn the same
geometry many times over. An equivariant layer satisfies `L(R·x) = R·L(x)` as an
algebraic property, so the rotation is free.

**Rotation and translation are separate problems.** Orientation needs semantic
understanding of how fragments relate. Translation, once orientations are known,
is a well-posed geometric optimisation over matched interface points — it does
not need to be learned at all.

## Why fracture surfaces matter

A fragment's surface is two different things glued together: the object's
**original exterior** (smooth, and shared with no one) and the **fracture
surface** where it tore away from its neighbours (jagged, and matching exactly
one other fragment).

The fracture surface carries the *exact mating* information — one surface fits
exactly one other. Separating it out is what `reassembly.mesh.fracture` does.

It is not the only useful signal, though: a rim broken across three fragments
still has to close into one circle, and a handle split in two still has to
rejoin. Those constraints live on the *original* surface. So fracture-ness can
either **gate** the cross-fragment graph or ride along as a per-token
**feature** — GARF does the latter, attending over all its sampled points and
using fracture segmentation only as a pretraining objective. Both are
implemented; see [`docs/design-notes.md`](docs/design-notes.md) §4.

Two independent labellings are available:

| method | what it uses | available at inference? |
|---|---|---|
| `dihedral` | sharp dihedral variation within one fragment | **yes** — one fragment in isolation |
| `coincidence` | vertices another fragment also occupies | no — needs the assembled scene |

`coincidence` is ground truth (this is how GARF derives its supervision);
`dihedral` is the estimate a model can compute at test time.
`scripts/tune_sharp_threshold.py` scores one against the other across a sweep,
so `--sharp-threshold` is chosen by measurement rather than by eye. It reports
recall-weighted **F-beta** rather than F1, because a missed fracture face is an
edge the model never sees while a spurious one is only noise.

## Requirements

- Python ≥ 3.10
- `numpy`, `scipy`, `libigl`, `trimesh` — see [`requirements.txt`](requirements.txt)
- `torch` ≥ 2.2 for the network and training (install from the **default** PyPI
  index; `download.pytorch.org` is blocked on some networks and the CUDA wheels
  are on PyPI anyway)
- `pandas` for the summary tables and figures; `matplotlib` for the figures;
  `pillow` for the reassembly GIFs; `pyglet<2` only for an on-screen viewer window
- `h5py` and `fast-simplification` only to convert other datasets
  (`scripts.convert_external`): the first reads Fractura's `.hdf5`, the second
  thins the meshes
- The Breaking Bad dataset (not redistributable — [download it here](https://breaking-bad-dataset.github.io/))

**The test suite does not need `libigl`.** It builds its meshes in
`conftest.py`, so if libigl gives you trouble on your platform the tests still
run with `numpy scipy trimesh torch pytest` alone. Without `torch` the geometry
tests still pass and the network tests skip.

## Install

```bash
git clone <this-repo> && cd <this-repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest                                        # 589 passed
```

Installing is optional — `pytest.ini` sets `pythonpath = src .` and each script
prepends `src` itself, so everything runs from a clone.

### Dataset layout

Point `--root` at the directory *containing* the subset folders:

```
<root>/everyday_compressed/everyday_compressed/<category>/<object>/
<root>/artifact_compressed/artifact_compressed/<object>/
    compressed_mesh.obj                       intact fine mesh
    compressed_data.npz                       sparse cell → fine-vertex matrix
    fractured_<k>/compressed_fracture.npy     cell → piece label
    mode_<k>/compressed_fracture.npy
```

Scene discovery walks until it finds directories holding `compressed_mesh.obj`,
so extra nesting is tolerated. A wrong `--root` gives
`no scene directories found under ...` rather than a wrong answer.

## Usage

### Look at a scene

```bash
python -m scripts.visualize --root /path/to/data
```

A random scene, fracture mode and perturbation each run — and the seed is
printed, so any view can be pinned:

```
scene     everyday_compressed/Bottle/obj_F
mode      fractured_1  (4 available)
seed      599617297   (--seed 599617297 to see this exact scene again)
fragments 2
load      mesh+matrix     15.4 ms   (once per scene, amortised over 4 modes)
          fragments        1.8 ms   (per sample; 0.9 ms/fragment)
          total           17.2 ms
```

| | |
|---|---|
| `--show fracture` | draw only the extracted fracture surfaces |
| `--show both` | fragments and surfaces side by side |
| `--method coincidence` | draw the ground-truth labelling instead of the heuristic |
| `--diffuse` | apply a random SE(3) transform per fragment |
| `--seed N` | pin the scene, mode and perturbation |
| `--scene NAME --mode NAME` | pin them directly |
| `--export out/scene.glb` | write a file instead of opening a window |
| `--no-show` | print the table and timings only |
| `--repeat N` | re-time the load N times, report best and median |

An interactive window needs `pip install "pyglet<2"`; `--export` and
`--no-show` do not.

The load timing is split because the halves behave differently under a batch
loader: `mesh+matrix` is parsed once per scene and reused across its ~100 modes,
while `fragments` is the per-sample cost. Both `igl` and `trimesh` are imported
before the clock starts — measured cold, the first load pays ~500 ms of
`import trimesh` against ~2 ms of actual work.

### Extract fracture surfaces over the whole dataset

```bash
python -m scripts.extract_fracture_surfaces --root /path/to/data --dry-run
python -m scripts.extract_fracture_surfaces --root /path/to/data --workers 4 \
    --min-fracture-faces 1 \
    --masks-dir out/masks --stats-csv out/stats.csv --summary-csv out/summary.csv
```

`--min-fracture-faces 1` guarantees a non-empty labelling. Every fragment of a
broken object tore away from a neighbour, so it has fracture surface by
definition — but the dihedral test is an *absolute* angle threshold while
roughness is relative to triangle size, so a small, gently curved shard can have
no adjacency above the threshold and come out empty. The flag relaxes the
threshold for **those fragments only**, leaving every other fragment
bit-identical. Pick the global threshold with evidence instead of by eye:

```bash
python -m scripts.tune_sharp_threshold --root /path/to/data --limit 200 --workers 4
```

which sweeps thresholds against the coincidence ground truth and reports
precision, recall, F1 and the empty-fragment rate for each.

Deterministic order, resumable (`--resume`), interrupt-safe, and bounded by
`--time-budget` for session-limited machines. `--limit 20` gives a number in a
minute.

Storing every fracture surface as a mesh would be ~10 GB; the default writes
**packed-bit masks** instead — about one bit per face, under a gigabyte for the
whole dataset, from which the surfaces reconstruct exactly:

```python
from scripts.extract_fracture_surfaces import load_masks
masks = load_masks("out/masks/everyday_compressed__cat__obj/fractured_3.npz")
```

### Figures and analysis

```bash
python -m scripts.plot_fracture_stats  --stats out/stats.csv --both-themes
python -m scripts.analyze_graph_cost   --stats out/stats.csv --plot docs/graph_cost.png
```

`analyze_graph_cost` measures how many attention connections the fracture-surface
graph creates per scene, against GARF's cost as a reference. It exists because
cross-fragment attention over fracture vertices is **quadratic in fracture-vertex
count**, while GARF samples a fixed 5000 points per object regardless of mesh
resolution — so the comparison decides whether the design needs sub-sampling.

## Code tree

```
src/reassembly/
├── arrays.py                      int64 key encoding, grouping, index compaction
├── mesh/
│   ├── topology.py                half-edges, adjacency, unique edges, safe normals
│   ├── repair.py                  resolve_duplicated_faces (vectorised)
│   ├── fracture.py            ★   fracture-surface extraction, both methods
│   ├── orientation.py             canonical edge face-normal ordering
│   ├── patches.py                 fracture-surface patches for cross-attention
│   ├── correspondence.py          cross-fragment coincidence matching; contact within a radius
│   ├── clean.py                   other datasets' pieces as one closed surface each
│   ├── decimate.py                thinned to the training density, one budget per object
│   └── shell.py                   ray-cast visibility (unused; kept for figures)
├── data/
│   ├── paths.py                   scene discovery, subsets, official splits
│   ├── catalog.py             ★   one shape is one shape; split modes; balancing
│   ├── sampling.py                weighted + distributed + reproducible sampler
│   ├── scene.py                   SceneReader — caches the intact mesh across modes; write_scene
│   ├── external.py                Fractura (GARF's HDF5) and Fantastic Breaks, read and prepared
│   ├── remesh.py                  each training piece remeshed on its own (collapse or isotropic), its breaks
│   │                              opened, worn, rippled and bent: as scans' are
│   ├── transforms.py              SE(3) perturbation, centring, normalisation
│   └── features.py                meshes → tensors, and the batch collate
├── training.py                 ★  config, dataset, loops, checkpoints, metrics
├── distributed.py                 1, 2 or N GPUs: one all-reduce per optimizer step
├── assembly/
│   ├── translation.py             stage two: match in embedding space, solve for t
│   ├── rotation.py                every rotation: fitted from those matches, chained
│   ├── placement.py               placement from the pair fits the chain agrees with
│   ├── scoring.py                 RMSE(T), Chamfer, part accuracy, in world units
│   └── dump.py                    one scored scene as the viewers' .npz
├── nn/
│   ├── vn.py                  ★   Vector Neuron primitives
│   ├── segment.py                 scatter reductions (no torch_scatter)
│   ├── gat.py                     intra-fragment attention along mesh edges
│   ├── cross.py               ★   cross-fragment attention — read its docstring
│   ├── losses.py                  the contrastive objective, the consistency term; the four scores
│   ├── context.py                 the fracture head and the tokens it picks; each fragment's context
│   ├── schedule.py                the layer kinds a --schedule may name, and their order (no torch)
│   └── model.py                   the backbone and the rotation convention
├── evaluation/
│   ├── metrics.py                 reported-only: tilt/twist, Chamfer, PA
│   └── noise.py                   --jitter/--drop: evaluation without shared break vertices
└── viz/
    ├── scene.py                   scene assembly for rendering
    ├── reassembly.py              poses and frames for animating a prediction
    ├── results.py                 histories and evaluations read back (numpy only)
    └── figures.py                 training curves, error distributions, tables

scripts/
├── train.py                       train, resume, preflight, evaluate
├── convert_external.py            Fractura and Fantastic Breaks in Breaking Bad's layout
├── report_metrics.py              an evaluation's report, again, from its metrics file
├── make_figures.py                figures and tables from histories and evaluations
├── config_flags.py                one flag per Config field, shared by the tools
├── benchmark_data.py              where the data pipeline's time goes
├── check_scene.py                 why a named scene fails (--locate: which module)
├── dump_prediction.py             one prediction + its assembly, to a small .npz
├── visualize_reassembly.py        watch a dump reassemble
├── render_gif.py                  a dump as a GIF or PNG figure
├── scaling_sweep.py               error vs number of objects, confounds controlled
├── check_version.py               is this copy the edited copy?
├── extract_fracture_surfaces.py   exhaustive pass over the dataset
├── plot_fracture_stats.py         the README figure
├── analyze_graph_cost.py          graph size vs GARF
├── tune_sharp_threshold.py        pick --sharp-threshold by F1
└── visualize.py                   render or describe one scene

tests/                             631 tests
```

Only `reassembly` is packaged; `scripts/` and `tests/` are entry points and
checks, run from the repository root.

## Status

**Implemented and tested:** data loading, scene discovery, official splits,
mesh topology, fracture-surface extraction (both methods), cross-fragment
correspondence, SE(3) perturbation, visualisation, the exhaustive extraction
pass — and the network: Vector Neuron primitives, intra-fragment graph
attention, cross-fragment attention, the contrastive loss, feature construction
and the batch collate.

Equivariance is checked numerically in float64, not asserted in prose. Every
primitive satisfies `L(xRᵀ) = L(x)Rᵀ` to ≤1e-15; the whole model's features are
equivariant to a fragment's own pose and *invariant* to every other fragment's,
and the embedding read from them is invariant to every pose — which is what
lets a vertex on one fragment be matched to its partner on another.

**Training** is in `reassembly.training` — one module holding the config, the
dataset, the loops, checkpointing, the schedule and the metrics. Each epoch it
prints the trained term (the contrastive embedding term, with match@1) and,
from validation, the four scores and the error of the rotations fitted from
the matches, with chance in the banner so a number can be read against
something:

```bash
python -m scripts.train --root_dir /path/to/breaking_bad --epochs 40
python -m scripts.train --root_dir /path/to/breaking_bad --evaluate
```

**The flags are Thesis 1's** wherever the two projects share a setting, with
Thesis 1's meaning, so one set of habits drives both:

| flag | meaning |
|---|---|
| `--root_dir`, `--checkpoint_dir` | the dataset; where `last.pt` / `best.pt` go |
| `--resume auto\|none\|PATH` | continue from `--checkpoint_dir` (default); start fresh; or load from elsewhere |
| `--num_gpus` | `-1` every visible GPU (default), `N` the first N, `0` the CPU |
| `--data_subsets`, `--fracture_pattern`, `--split_source` | which subsets; which break patterns (`fractured_`, the default); `official`, `hash` or `auto` |
| `--batch_size` | scenes per optimizer step per GPU |
| `--micro_batch_scenes` | scenes per forward pass (default 1) — the only batch setting peak memory depends on |
| `--steps_per_epoch`, `--val_steps` | optimizer steps per epoch; `val_steps x batch_size` validation scenes (default: all) |
| `--lr`, `--lr_min`, `--lr_schedule`, `--lr_warmup_epochs` | the rate, its floor, `cosine` or `constant`, the warmup in epochs |
| `--hidden_channels`, `--heads`, `--embed_dim` | the width, attention heads, embedding size |
| `--grad_checkpointing True` | recompute every layer in the backward pass (below) |
| `--num_workers`, `--save_every`, `--time_budget_hours` | loader processes per GPU; `last.pt` every N epochs; stop cleanly after this long |
| `--schedule` | the layers in order; default `intra intra cross intra cross intra cross intra`, and `intra intra intra intra intra` is the ablation without a cross layer |
| `--score_train True` | this version's (below): fit and score the rotations on the training batches too (validation always does; off because it costs time) |
| `--placement checked\|global` | this version's (below): with `--evaluate`, place the pieces from the verified pair fits (default) or by v6's single solve |
| `--jitter`, `--drop` | this version's (below): with `--evaluate`, noise on every input vertex and a share of the break vertices left out of the matching, so no two sides of a break coincide (off by default) |
| `--split all`, `--predictions DIR` | this version's (below): with `--evaluate`, every object of the subsets whatever its split; and every scene's prediction, zipped |
| `--contact_radius`, `--remesh`, `--remesh_gap`, `--init_from` | this version's (below): for breaks that share no vertex, the embedding term's positives by distance, each training piece remeshed on its own and its breaks opened, a new run from another run's weights (all off by default) |

Settings only this project has keep their own names in the same style
(`--tokens_per_scene`, `--modes_per_scene`, `--max_objects`, `--schedule`, ...);
`python -m scripts.train --help` lists them. Booleans take a value as in Thesis 1
(`--amp False`). A Thesis 1 flag with no counterpart here (`--num_vn_slots`,
`--num_layers`, `--max_scenes`, `--config`, ...) stops with what to use instead.

It refuses to print a verdict a run did not earn: a result at chance and one
still descending at its cutoff are each flagged for what they are.

### This version (Thesis v7): every rotation from the matches, and placed from the fits

Thesis v7 is Thesis v6 with two changes, both in where a fragment's pose comes
from.

**No rotation head.** The network ends in its per-vertex embedding and is
trained on the contrastive embedding term alone. Every rotation is fitted from
the embedding matches and chained from each scene's largest fragment
([below](#rotations-from-the-matches)). The four geometric terms — rotation,
position, normal, face — are computed from those rotations under `no_grad`, as
scores: every validation epoch, in `--evaluate` and in `probe_val.py` (on the
training batches too with `--score_train True`). Nothing they say reaches a
gradient. `best.pt` is the epoch with the highest validation acc@5 of the
matched rotations (the share of pieces within 5°) — a mean over them mixes
pieces placed to a degree or two with pieces left at chance. Why: on W10 the
head's rotations stayed 102° off (anchor-aligned) on Everyday's validation
scenes while the rotations fitted from its own embedding's matches were 15°
off, and a run trained on the embedding term alone (nrhl) beat W10 on the
same split — 10.2° against 15.2°, acc@5 0.905 against 0.847 — so training the
head bought nothing.
`--w_rot`, `--w_pos`, `--w_normal`, `--w_face` and `--rotation_target` are
refused with that reason. A checkpoint with the head still evaluates and
probes (its head's weights are left behind, said out loud) but does not
resume.

**Placement from the verified pair fits.** On W10's Spoon (50 pieces) and Ring (23) about three pieces in four came
out turned within 5° of the truth, yet part accuracy was 0.04 and 0.00 —
because the translation solver was one least-squares solve over *every*
embedding match, and in a many-piece scene hundreds of those join pieces that
do not touch: the solve pulls them together and the assembly contracts onto
its centre (to 0.10 and 0.21 of its true spread). v7 places each piece from
the matches its rotation was fitted on instead —
[below](#placing-the-turned-pieces---placement) — and `--evaluate --jitter
--drop` measures the result without the shared break vertices it leans on.

Train it with the run's usual command, in a fresh `--checkpoint_dir` (and
without `--w_face`): the default `--schedule` is `intra intra cross intra
cross intra cross intra`, the schedule nrhl was trained with; `--schedule
intra intra intra intra intra` is the ablation without a cross layer.

### Thesis v6: the largest fragment as the anchor

Thesis v6 is My Thesis Work with one change of question. My Thesis Work asks
each fragment for its rotation back into the frame its object is *stored* in.
For a shape the model has never seen, that frame cannot be read off the input
— most Everyday objects are round, so how far the stored object is turned about
its axis is arbitrary — and on the official split validation stayed at chance
on every rotation-dependent term while training fell. The benchmark asks
something else: GARF and PuzzleFusion++ fix each scene's largest fragment at
its true pose and score the others relative to it. This version does the same
(`reassembly/nn/anchor.py`):

* **Metrics, always.** Each scene's rotations are turned so its largest
  fragment is exact; the other fragments are scored. Chance is 126.5°. Stage
  two measures translations from the anchor's too.
* **Loss** (v6 only). v6 trained the rotation head on the anchor-aligned
  rotations (`--rotation_target anchor`). v7 removed the head: the anchor
  protocol now scores the rotations fitted from the matches, and
  `--rotation_target` is refused.

### The benchmark's 2–20 pieces

Breaking Bad's break patterns run from 2 to 100 pieces (median 3, mean 8,
largest 99 in this dataset). GARF trains and reports on those of 2 to 20
(section 4.5: "only been trained on data with 2-20 fragments"; supplementary
C.5 calls it the common setting), so a number is comparable with its tables
only from a run on the same range:

```bash
python -m scripts.train --root_dir data --max_fragments 20
python -m scripts.train --root_dir data --evaluate --checkpoint path/to/best.pt --split val --max_fragments 20
```

* Off by default (`--max_fragments 0`): every pattern, as before.
* The limit filters the catalogue when the run starts, reading each pattern's
  piece count from its `compressed_fracture.npy` — one small file, not a
  decompression (`reassembly/data/catalog.py:limit_fragments`). Objects left
  with no pattern drop out; the banner prints what each split kept.
* After the split, so no pattern moves between train and val; before
  `--max_objects`, which then counts objects that still have one.
* A data setting: resuming onto a different limit is announced and resets the
  best-so-far, because validation is then a different set of scenes — start a
  fresh run instead. With `--evaluate`, an explicit `--max_fragments` wins over
  the checkpoint's value, so any model can be scored on 2–20 without retraining.
* The patterns above the range: `--min_fragments 21 --max_fragments 0`. Both
  ends are counted from the label file, so this run and the 2–20 one score
  every pattern of two pieces or more exactly once — a pattern counted at 21
  that loads fewer pieces (an empty label is dropped) stays in 21+. An explicit
  `--min_fragments` also wins over the checkpoint's. The output files are named
  by split, not by range: give each run its own `--checkpoint_dir`, and its own
  `--predictions` folder.

```bash
python -m scripts.train --root_dir data --evaluate --checkpoint path/to/best.pt --split val --min_fragments 21 --max_fragments 0 --checkpoint_dir eval/21plus
```

### One GPU, two, or more

`--num_gpus` picks them: `-1` (the default) every visible GPU, `1` one, `N` the
first N, `0` the CPU; asking for more than are visible uses what is there, and
says so. More than one runs one process per GPU — from a *file*,
not a notebook cell (`scripts/train.py` explains why) — and each draws its own
share of every epoch.

The GPUs meet only where every one of them is guaranteed to arrive: once per
optimizer step (how many fragments contributed on each, whether any wants to
stop, then one all-reduce of the summed gradient) and once per epoch (the
summaries, so the logged numbers cover every GPU's data). Between those, a GPU
can skip a batch that is too large, drop one whose loss or gradient is not
finite, or retry one that ran out of memory, and no other GPU is waiting on it.
The step is the exact fragment-weighted mean over every fragment that
contributed on any GPU, and every replica applies the identical update.

That replaced a `DistributedDataParallel` path with two faults, both silent. It
rescaled each GPU's gradient by its *own* fragment count after the all-reduce,
so the replicas took different steps and drifted apart for good; and its skips
were decided per GPU while DDP all-reduces inside every syncing backward, so a
GPU that skipped met its peer one time fewer and the last all-reduce of the
epoch waited forever. `tests/test_distributed.py` runs two and three real
processes, checks every step against a one-process reference and the replicas
bit for bit, and fails on a hang instead of stalling. (Mutation-checked: moving
the rescale back to the old place fails it.)

Stopping — the time budget, or SIGTERM — is voted at the step, so all GPUs stop
at the same one and rank 0 checkpoints. Validation runs on every GPU over
disjoint, unpadded shards, so each scene is scored once.

### An epoch is a fixed amount of training

`--steps_per_epoch 800` (the default) makes an epoch 800 optimizer steps per
GPU, whatever the split size, `--modes_per_scene`, balancing or GPU count. At
the default `--batch_size 2` on two T4s that is 3,200 scenes — about one pass
over the Everyday training split; on one GPU it is 1,600 scenes and the same
number of optimizer steps. `--steps_per_epoch 0` goes back to one full pass. The
banner prints what an epoch is in steps, scenes and passes. For a smoke test
with `--limit_train`, use `--steps_per_epoch 0` or a small number — 800 steps
over 40 scenes is forty passes.

### What happens to a batch that fails

| | |
|---|---|
| out of memory | retried once with gradient checkpointing forced on every layer (same gradient, less memory, more time); skipped only if that fails too |
| non-finite loss | dropped before the backward |
| finite loss, non-finite gradient | dropped (fp32; under AMP the GradScaler does this job) |
| more than `--max_vertices_per_batch` | skipped before it is attempted (optional) |

Each is counted, and named by the scenes in it. A tally of failed scenes
survives across epochs and sessions (in the checkpoint and `offenders.json`);
a scene that fails in more than one epoch is printed as a **repeat offender**
— it is effectively excluded from training — with the command that diagnoses
it: `python -m scripts.check_scene --scene <name> --locate`. Degenerate
geometry repaired to zero normals is counted every epoch too, and a scene with
non-finite coordinates is skipped by name.

### Before you spend a session: preflight

```bash
python -m scripts.train --root_dir /kaggle/input/breaking-bad --preflight
```

Runs in a few minutes, trains nothing, and exits non-zero if it is not safe to
proceed. The local test suite proves the maths, but it runs on synthetic meshes
on CPU — none of the failures that actually cost a Kaggle session are visible
from there. Preflight checks the things that are:

| | |
|---|---|
| GPUs, memory, CPU count | `devices=2` on a one-GPU machine, workers oversubscribed |
| `out_dir` writable *now* | Pointing at `/kaggle/input` otherwise fails at the first checkpoint, hours in |
| Objects, samples, split source | **No official split file** means a silent fallback to a hashed one, and numbers that are not comparable to published results |
| Train/val object overlap | Validation measuring memorisation |
| Real scene sizes | Fragments, vertices and tokens per scene — and whether the fracture mask came out empty |
| Forward + backward on the **largest** sampled scene | Peak GPU memory against the card, and OOM caught here rather than mid-epoch |
| Every parameter receives gradient | A layer silently not in the model |
| Loss at initialisation vs chance | A term far from its reference is measuring something other than its name |
| Measured seconds/step | Projects epoch time, total time, **and how many sessions it will take** |

**Memory.** Of the batch settings, only `--micro_batch_scenes` (default 1)
changes the peak: `--batch_size` is how many scenes go into an optimizer step,
and they go through the GPU `--micro_batch_scenes` at a time with their
gradients summed — the same step, to round-off, as one pass per scene (the
embedding term is computed scene by scene: each scene draws its own anchors and
its negatives are its own vertices). Watch the
out-of-memory counts in the first epoch. A batch that runs out of memory is
retried with gradient checkpointing and skipped only if that fails too, and the
epoch summary says how many were rescued and how many skipped; more than a
percent or two skipped is a bias in the result (the largest objects are the
ones dropped), not a performance detail.

**`--grad_checkpointing True`** recomputes every layer in the backward pass, as
in Thesis 1, so each layer keeps only its `(N, C, 3)` input instead of its
edge-sized insides — a mesh has about six directed edges per vertex. Measured on
CPU at `--hidden_channels 128`, one forward and backward, four fragments,
2,048 tokens:

| vertices | per-layer switches of the old version, both on | `--grad_checkpointing True` |
|---|---|---|
| 2,568 | 0.87 GB held after the forward, 1.06 GB peak | 0.22 GB held, 0.55 GB peak |
| 10,248 | 3.3 GB held; the backward exceeded the 6.5 GB free and was killed | 0.43 GB held, 3.7 GB peak |
| 40,968 | — | 1.0 GB held, 4.1 GB peak |

About 20 KB per vertex is held instead of about 250 KB. Most of the ~3 GB peak is
the cross-attention's pair tensors, rebuilt for one layer at a time in the
backward pass; it depends on the tokens (`--tokens_per_scene`) and not on the
vertices. The price is time — about one extra forward pass (+19% on the one size
measured both ways here; Thesis 1 measured ~35%). The cross layers recompute
their pair gathers whatever the setting (1109 bytes per pair stored against 86
recomputed, bitwise identical), so there is nothing to switch there.

If preflight reports that even `--micro_batch_scenes 1` will not fit, turn the
knobs in this order — the first two do not change what the model can represent,
the third does:

```bash
--grad_checkpointing True   # recompute every layer in the backward pass
--hidden_channels 32        # a narrower model
--tokens_per_scene 1024     # fewer cross-fragment tokens; changes the model
```

### Training across Kaggle's 12-hour cap

A full training set takes more than one session, so a run is a *chain* of them.
Session one:

```python
from reassembly.training import Config, train
if __name__ == "__main__":                       # required for devices=2
    train(Config(root="/kaggle/input/breaking-bad",
                 out_dir="/kaggle/working/vgat", devices=2, epochs=40))
```

Save the notebook version so `/kaggle/working` becomes an output, add that
output as an input dataset to the next session, and point at it:

```python
train(Config(root="/kaggle/input/breaking-bad",
             resume_from="/kaggle/input/<previous-output-name>",
             out_dir="/kaggle/working/vgat", devices=2, epochs=40))
```

`out_dir` must stay under `/kaggle/working`; `/kaggle/input` is read-only, and
the run checks that before training rather than at the first checkpoint.

Once `--time_budget_hours` (11 by default) has run out it finishes the epoch in
progress, validates and saves it, and stops — as Thesis 1 does, so leave one
epoch's time below the session limit. It checkpoints every 30 minutes in case
one epoch outlasts a session, catches the SIGTERM Kaggle sends,
restores optimiser moments and RNG state, refuses to resume onto a different
architecture, warns loudly if the *data* settings changed (that one raises
nothing on its own), and tracks cumulative training time so the banner can
project how many more sessions are left:

```
  ~1:04:12/epoch, 31 epoch(s) left = ~33:10:12  (4 more session(s) at 11h)
```

### Mirroring to the Hugging Face Hub (optional)

Give all three and the run's files go to a Hugging Face repository after every
epoch; give none and nothing changes:

```bash
python -m scripts.train ... --checkpoint_dir ./checkpoint \
    --hf_repo_id <user>/<repo> --hf_local_dir ./checkpoint --hf_token <token>
```

* `--hf_local_dir` must be the `--checkpoint_dir`. `last.pt`, `best.pt`,
  `history.json`, `history.csv` and `offenders.json` are pushed in one commit
  per epoch, after they are written. The repository is created private if it
  does not exist.
* With `--resume auto` and no `last.pt` in the folder (a fresh machine), the
  files are pulled from the repository first, so the run continues. A folder
  that has `last.pt` is never overwritten.
* The token is not a `Config` field: it never reaches a checkpoint and is never
  printed. A failed push or pull prints a warning and training continues
  (`reassembly/hub.py`).
* Each epoch's `last.pt` stays in the repository's history, so its storage
  grows by one checkpoint per epoch.

### Stage two and the benchmark numbers

`--evaluate` assembles as well as rotates: stage two
(`reassembly.assembly`) matches fracture vertices across fragments in the
network's invariant embedding, fits each fragment's rotation from those
matches, and places the turned fragments by least squares with a Huber
reweighting. Scores are Breaking Bad's — RMSE(T), Chamfer distance, part
accuracy (per-fragment Chamfer below 0.01) — in world units, per scene then
over scenes, with a per-category table. `--no_assemble` reports rotation only,
and says so. The model and, by default, the data definition come from the
checkpoint itself, with every setting that differs from the flags printed
(`--data_from_flags` keeps the flags' data settings).

```bash
python -m scripts.train --root_dir /path/to/breaking_bad --evaluate --checkpoint best.pt
python -m scripts.dump_prediction --root_dir ... --checkpoint best.pt --scene <object>/<mode> --out pred.npz
python -m scripts.visualize_reassembly --dump pred.npz --mode compare
python -m scripts.render_gif --dump pred.npz --out reassembly.gif
```

A dump is a small `.npz` with plain arrays, so it can be copied off Kaggle and
watched on any machine with a clone and trimesh (no torch).

### Rotations from the matches

The embedding matches determine the rotations. For every pair of fragments
with enough matches, stage two fits the rotation that lines up their matched
points (Kabsch with RANSAC, on the network's *input* coordinates), chains
those fits outward from the scene's largest fragment along the pairs with the
most agreeing matches, and scores and assembles with the result
(`reassembly.assembly.rotation`). It reads nothing the method would not have
at inference: the largest fragment is held at the identity, and the anchor
protocol sets it to its true pose only to score. A fragment the chain cannot
reach keeps the identity too — a rotation unrelated to its true one, so it
scores at chance; the share reached is printed. Since v7 these are the only
rotations (`--rotations matched` is still accepted, so earlier commands run).

```bash
python -m scripts.train --root_dir data --evaluate --checkpoint path/to/best.pt --split val
python -m scripts.dump_prediction --root_dir data --checkpoint path/to/best.pt --scene <object>/<mode> --out pred.npz
```

Why it exists: on W10 (epoch 334, 1,023 validation scenes) the head's relative
rotation between touching fragments was 98.7° off at the median, while the
fitted one was 0.1° off, and the chained rotations took the validation error
from 102.0° to 14.8° (median 0.3°) with no retraining. Read that number with
its caveat: a Breaking Bad object's fragments are cut from one mesh, so the two
sides of a break share the *same* vertices and a correct match lines up
exactly. Pipelines that sample points independently on each fragment (GARF and
most published tables) never see coincident points, so this is not directly
comparable with their numbers without saying so. With noise on every input
vertex (1% of the largest fragment's radius) and half the break vertices left
out, so that no two points coincide, it still gave 8.5° at the median (44.6°
mean, 68% of fragments reached) against the head's 105.4° -- report both.

### Placing the turned pieces (`--placement`)

v7 places the fragments from the pair fits the rotations came from
(`reassembly.assembly.placement`), not from every match:

1. **Verify.** A fitted pair counts when the chain reached both fragments, it
   has at least 6 RANSAC inliers, and its relative rotation is within 5° of the
   chained rotations. The chain's own edges pass by construction; another pair
   that passes closes a loop; a wrong fit, or a pair that does not touch, is
   dropped with all its matches.
2. **Place the reached fragments** by least squares over those pairs' inliers
   alone, the anchor held at its true position (Huber reweighting as before).
3. **Place the rest** — the fragments the chain did not reach, whose rotation
   is unrelated to their true one — from every match that touches them, the
   reached ones held, so a wrong rotation misplaces only its own fragment.

`--placement global` is v6's single solve over every match, kept for the
before/after; on the same rotations it gives v6's numbers to the bit. A
non-default placement adds its name to the output files:

```bash
python -m scripts.train --root_dir data --evaluate --checkpoint path/to/best.pt --split val                      # checked
python -m scripts.train --root_dir data --evaluate --checkpoint path/to/best.pt --split val --placement global   # v6's, to val_metrics_global.json
python -m scripts.dump_prediction --root_dir data --checkpoint path/to/best.pt --scene <object>/<mode> --out pred.npz
```

The report names the placement and, with `checked`, how many matches the
reached pieces were placed by (`verified_matches`; `matches` still counts every
embedding match). Replayed through the scorer on the W10 dumps' meshes and head
rotations, with exact break matches and then about a quarter of them made wrong
(pairs of break points on two random pieces):

| scene | pieces | part accuracy, global → checked | RMSE(T), global → checked | well-turned pieces placed |
|---|---|---|---|---|
| Spoon | 50 | 0.041 → 0.939 | 0.341 → 0.015 | 5% → 100% |
| Ring | 23 | 0.091 → 0.773 | 0.144 → 0.060 | 12% → 100% |
| artifact | 7 | 1.000 → 1.000 | 0.0116 → 0.0013 | 100% → 100% |
| wine bottle | 4 | 0.667 → 1.000 | 0.0371 → 0.0001 | 67% → 100% |
| vase, bowl, plate | 3–5 | 1.000 → 1.000 | 0.002–0.005 → 0.0001–0.0002 | 100% → 100% |

What checked leaves is pieces whose *rotation* is wrong. These are simulated
wrong matches on real geometry; the network's own may cluster differently.

On the network itself (W10 `last.pt`, epoch 350; Everyday val, 2–20 pieces, 728
scenes) with the same matched rotations in both runs — 15.18° mean, 0.31°
median, 89% of pieces reached:

| | global (v6) | checked (v7) |
|---|---|---|
| part accuracy | 0.745 | 0.940 |
| RMSE(T) | 0.0562 | 0.0126 |
| Chamfer, whole / per part | 0.00526 / 0.04097 | 0.00019 / 0.01447 |

Every category rose or held (Spoon 0.27 → 1.00, Ring 0.14 → 0.82, WineGlass
0.27 → 0.98, Statue 0.23 → 0.94, Mirror 0.53 → 0.97, Plate 0.54 → 0.97; Teapot
0.875 in both). Like every number from the matched route, these rest on
Breaking Bad's shared break vertices — the next section takes them away.

### Without shared break vertices (`--jitter`, `--drop`)

`--evaluate --jitter S --drop P` runs the whole evaluation the way
`probe_val.py --jitter/--drop` measured the rotations: Gaussian noise of `S`
largest-fragment radii on every input vertex before the network sees the scene
(each edge's relative position recomputed), and a share `P` of the break
vertices left out of the matching. The two sides of a break then no longer
coincide, as with points sampled independently on each fragment. The network,
the matched rotations, the fits and the placement all read the noisy inputs;
the assembly is scored on the clean fragments, the predicted pose applied to
the true geometry, so the noise is in what the method saw and not in what it is
measured against (`reassembly.evaluation.noise`). The draws are tied to each
scene and `--seed`, so two runs — of the two placements, say — see the same
noise. Both are 0, off, by default, and then nothing changes:

```bash
python -m scripts.train --root_dir data --evaluate --checkpoint path/to/last.pt --split val --jitter 0.01 --drop 0.5
python -m scripts.train --root_dir data --evaluate --checkpoint path/to/last.pt --split val --jitter 0.01 --drop 0.5 --placement global
```

The report names the perturbation, and the files carry it:
`val_metrics_jitter0.01_drop0.5.json`. The loss line is the noisy
inputs' too. This, not the clean run, is the number to put beside tables built
on independently sampled points.

### Other subsets, and every prediction (`--split all`, `--predictions`)

`--evaluate --split all` scores every object of the `--data_subsets` given,
whatever its split — for a checkpoint scored on subsets it was not trained on.
An explicit `--data_subsets` (and `--max_fragments`, `--min_fragments`) wins
over the checkpoint's own; its labels, tokens and normalisation stay the
checkpoint's.
`--modes_per_scene 0` takes every break pattern:

```bash
python -m scripts.train --root_dir data --evaluate --checkpoint path/to/best.pt --data_subsets artifact_compressed --split all --modes_per_scene 0 --max_fragments 20 --checkpoint_dir eval/artifact
```

The report counts the objects that are shapes the checkpoint was trained on:
a `volume_constrained-*` copy holds its base subset's shapes, broken
differently, so those numbers are partly on seen shapes. It writes
`all_metrics.json` and `all_report.txt`.

`--predictions DIR` also writes every scored scene's prediction — the dump
`dump_prediction` writes, the matched rotations and the placement — into one
zip, `DIR/<subsets>-<split>.zip`, laid out as the data is:
`<DIR name>/<subset>/<category>/<object>/fractured_<k>.npz`, with
`<subsets>-<split>.csv` (one row per scene: its file, category, error, share
reached, part accuracy, RMSE(T), Chamfer, matches). The zip is written as it
goes (`.zip.part` until it is complete), and each scene's meshes are rebuilt
to be written, which adds to the evaluation's time.

### Other datasets: Fractura and Fantastic Breaks (`scripts.convert_external`)

The model reads Breaking Bad's layout, so another dataset is converted into it
once and then evaluated, drawn and viewed as Breaking Bad is. A GARF-format
`.hdf5` (Fractura), a Fantastic Breaks folder, or assemblies stored one per
`.npz` (`piece_<i>_vertices`, `piece_<i>_faces`, `piece_<i>_shared_faces`: one
such file or a folder of them) is one source, and each source becomes one subset
named after the file or folder:

```bash
pip install h5py fast-simplification
python -m scripts.convert_external Fractura/bone_real.hdf5 path/to/fantastic_breaks --out external --reference data
python -m scripts.convert_external Fractura/<synthetic>.hdf5 --split val --out external --reference data
python -m scripts.train --root_dir external --evaluate --checkpoint path/to/best.pt --data_subsets bone_real --split all --modes_per_scene 0 --max_fragments 20 --checkpoint_dir eval/bone_real --predictions results/bone_real
```

Every assembly is read in its assembled pose and then (`data/external.py`):

1. **cleaned**, each piece to one closed surface (`mesh/clean.py`). Fractura's
   real bones store a vertex per face corner: one piece reached the model as
   518,631 vertices in 168,427 separate patches, so no mesh edges between its
   faces; merged within 1e-6 of the piece's size it is 90,179 vertices on one
   closed surface. Its synthetic pieces store the walls between cells twice,
   facing opposite ways — the "patterns inside" — and they cancel exactly, by
   the rule the Breaking Bad reader applies. Every real bone piece checked
   also holds a separate 2 × 2 × 2 cube of 12 faces at the origin (Blender's
   default cube), dropped — loose parts are dropped only from pieces that do
   not share their breaks, so simulated pieces keep every part of their own,
   as the Breaking Bad reader keeps them. An object whose pieces are one mesh
   stored twice (`pig_bone_15`) is skipped and named, and a copy of one piece
   stored inside another is removed from it (`vert8`'s second piece is also
   one of its first piece's two parts, which the model would match to each
   other);
2. **scaled** so the object's largest side is 1, as Breaking Bad's objects are
   (`--scale piece`: GARF's loader's convention). Part accuracy's 0.01 is in
   these units; the real bones are in millimetres;
3. **thinned** to Breaking Bad's density (`mesh/decimate.py`): quadric edge
   collapse with one face budget per object, split over its pieces by area,
   so every piece ends at the same density. The density is the median edge
   over the object's largest side; `--reference data` measures it on your
   Breaking Bad scenes, or give `--edge`, `--faces` or `--no_thinning`.
   An object within a factor of 2 (`--tolerance`) is left as it is, and so is
   one whose pieces share their breaks (at least 1% of their vertices
   coincide with another piece's): each piece is thinned on its own, which
   pulls the two sides of a break apart. In 91 of the 93 Fractura synthetic
   scenes checked, 3% to 56% of the vertices coincide with another piece's,
   so those keep their resolution.

The model computes its normals and fracture labels from the vertices and faces,
on every dataset, Breaking Bad's included; the readers pass it nothing else.
Each run writes `<out>/<subset>.csv`, a row per assembly, and prints what
cleaning removed, the density before and after, how many objects have pieces
that share vertices, and the share of faces the dihedral test flags (with
recall and precision where the dataset marks its break faces).

Measured on ten Fractura objects, rebuilt in this format from prediction dumps
of them (the meshes as a run had loaded them), against seven Breaking Bad
scenes:

| | real bones (3) | other real (4) | synthetic (3) | Breaking Bad (7) |
|---|---|---|---|---|
| median edge / largest side, cleaned | 0.0015–0.0038 | 0.0022–0.0052 | 0.0092–0.0118 | 0.0064–0.0230 |
| thinned to (`--edge 0.0145`) | 0.0143–0.0146 | 0.0142–0.0147 | not thinned | — |
| faces the dihedral test flags, cleaned → written | 1–9% → 36–51% | 2–4% → 29–34% | 5–51% | 8–55% |
| objects whose pieces share vertices | 0 | 0 | 3 | 7 |

Thinning moved no kept vertex more than half a target edge from an original
vertex on the seven real objects, and the object's size by at most 0.21%.
Where pieces share no vertex — real scans — there is no embedding loss to
report and every match rests on the embeddings alone, so the Breaking Bad run
to set beside them is `--jitter/--drop`'s, not the clean one. (A checkpoint
trained with `--contact_radius`, below, reports its term there too.)

### Breaks that share no vertex: training for scans (`--contact_radius`, `--remesh`, `--remesh_gap`, `--init_from`)

v7's embedding term (`correspondence_loss`) has one positive per vertex, its
exact twin across the break, and every other break vertex is a negative — the
one an edge away included. Scanned pieces are meshed each on its own and share
no vertex, and a checkpoint trained that way matches them at chance: on
`bone_real`, `fractura_real` and Fantastic Breaks, 0 to 3 of a scene's 221 to
545 matches end in a verified fit; Fractura's synthetic bones with each piece
thinned on its own fell from part accuracy 0.659 to 0.047 (29 scenes); Breaking
Bad's validation scenes under `--jitter 0.01 --drop 0.5` from acc@5 0.740 to
0.164.

Three settings, off by default, train for that:

- `--contact_radius R`: the term's positives are the vertices of *other* pieces
  within `R` in the assembled pose, in world units (an object's largest side is
  1). Out to `--contact_band B` radii (default 2) a vertex that is not a
  positive is neither a positive nor a negative, and only vertices with a
  positive are anchors (`proximity_loss` in `nn/losses.py`, the anchors from
  `contact_vertices` in `mesh/correspondence.py`). 0 is v7's term; 0.015 is
  about one Breaking Bad median edge (0.0162 over 200 scenes).
- `--remesh LOW HIGH`: each piece of every *training* scene is remeshed on its
  own whenever it is loaded — quadric edge collapse keeping a share of its
  faces drawn from `[LOW, HIGH]` (`data/remesh.py`) — and `--remesh_jitter S`
  then moves every break vertex (the vertices another piece shares) by Gaussian
  noise of `S`, so no vertex is left where its twin was; the other vertices
  stay. Before the noise, `--remesh_gap G` opens the breaks, as
  scanned breaks are open: each piece's break vertices move along the break's
  normal by a smooth random amount, inward or outward, around a mean opening
  drawn per scene from `[0, G]`; the vertices beside the break move with it,
  and no face is turned over. The fracture labels are computed before the
  noise, and the term's positives are found where the vertices were before
  the opening, so the two sides of a break stay each other's. Validation is
  never remeshed by it. Needs `fast-simplification`.
- `--init_from CHECKPOINT`: a new run starts from that checkpoint's weights;
  the optimizer, the schedule, the epochs and the history start fresh. The
  architecture flags must be the checkpoint's (a mismatch is refused, naming
  the flags to pass). A run that finds its own `last.pt` resumes from it and
  ignores `--init_from`, so an interrupted run continues where it stopped.

Measured on seven Breaking Bad scenes, three draws each, at `--remesh 0.5 0.9
--remesh_jitter 0.001`: no vertex is left where its twin was (18–46% are,
without the jitter); the median edge grows ×1.18–1.48; a scene takes 22–102 ms;
a vertex of another piece within 0.015 finds 96–100% of each scene's break, and
66–96% of the vertices it finds lie on it. On slabs whose breaks share no
vertex but their corners (`tests/test_contact.py`), a model trained on this
term places 8 of 9 scored pieces within 5°; on v7's term, 2 of 9.

The fracture labels — which place the cross-attention tokens and bound the
matching — come from the pieces before the noise: labelled after it, the
dihedral test flagged 90–99.5% of those scenes' vertices (13–76% as stored).
The first fine-tune with these settings (Oct 17, from `checkpoint-final`) was
trained before that was fixed. It left `fractura_real` at chance (no piece of
67 within 30°) and `bone_synthetic` a little lower (part accuracy 0.821 →
0.804). Where the pieces of `fractura_real` face each other (vertices within
0.05 of another piece's surface), the median gap is 0.011–0.029 a scene
(0.0184 over the 27); Breaking Bad's, remeshed, 0.0015–0.011. On a
`bone_real` object measured at full resolution the gap is the same as after
the conversion's thinning, and a rigid motion of the pieces does not close it:
it is in the scans.

`--remesh_gap 0.03` opens Breaking Bad's breaks that far. Over five draws of
each of those seven scenes, the draws opened by 0.01 or more come to a median
gap of 0.0117–0.0226 on six of them (0.0190 over the draws), with 26–57% of
the contact within 0.005 (the scans, 20–55%); no face is turned over, and the
share of vertices labelled fracture moves by at most 2.2 points. The seventh,
a spoon in 50 pieces too thin for it, opens less (0.0052–0.0075) and its
labels gain 5.6–8.4 points. A scene can come out barely opened, so closed
breaks stay in the training too. The opening adds 13–85 ms to a scene (the
spoon, 140–171). `docs/PROJECT-STATE.md` §21.

```bash
pip install fast-simplification
python -m scripts.train --root_dir data --checkpoint_dir checkpoint-open --init_from checkpoint-final/best.pt --hidden_channels 128 --contact_radius 0.015 --remesh 0.5 0.9 --remesh_jitter 0.001 --remesh_gap 0.03
python -m scripts.train --root_dir data --evaluate --checkpoint checkpoint-open/best.pt --split val --remesh 0.5 0.9 --remesh_jitter 0.001 --remesh_gap 0.03
python -m scripts.train --root_dir external --evaluate --checkpoint checkpoint-open/best.pt --data_subsets bone_real --split all --modes_per_scene 0 --max_fragments 0 --checkpoint_dir eval/open-bone_real
```

The first line takes the run's other usual flags as well. `--evaluate --remesh
LOW HIGH [--remesh_jitter S] [--remesh_gap G]` scores the scenes remeshed that
way — fixed per scene and `--seed`; the assembly scored, and dumped, on the
remeshed pieces — and the files carry it:
`val_metrics_remesh0.5-0.9j0.001g0.03.json`. A checkpoint's own `--remesh`
never applies to an evaluation. Training refuses `--remesh_jitter` or
`--remesh_gap` without `--contact_radius` (no vertex would coincide, and
coincidence is all v7's term reads) and `--remesh` with `--label_method
coincidence`.

### Sim to real: true breaks, isotropic remeshing, the fracture head (`docs/SIM2REAL.md`)

Everything above still reaches chance on scanned pieces. The changes below
attack that. Each is off by default, and with none of them a run is v7's.
`docs/SIM2REAL.md` has the reasons, the measurements and the full run plan;
`docs/V8-RUN.md` has V8's run, command by command: convert Fractura and
Fantastic Breaks, train, test on Breaking Bad's unseen objects, draw the figures
per category, test on the scans.

1. **The oracle (`--label_method marked`).** `convert_external` now writes the
   break each scan marks beside the scene (`fractured_0/break_vertices.npy`).
   With `--evaluate --label_method marked`, the tokens and the vertices stage
   two matches are that true break. It says whether the fracture labels or the
   descriptors fail on scans. **Convert the scans again** to get the file.
2. **Stage two.** `--match_metric cosine` matches embeddings by direction. The
   default stays Euclidean, which measured better on the synthetic slabs.
   Candidates are now spread over the break by farthest-point sampling instead
   of being strided by vertex index.
3. **Scan-like training.** `--remesh_edge LOW HIGH` remeshes each piece
   isotropically to a fixed edge in world units (`convert_external --isotropic`
   does the same to the scans; needs `pymeshlab` and, on Linux, `libopengl0`).
   `--remesh_smooth`, `--remesh_noise` and `--remesh_deform` wear, ripple and
   bend the breaks. `--remesh_probability` and `--augment_probability` decide
   which scenes are remeshed and perturbed and which stay as stored, exactly per
   optimizer step: the sampler deals the shares, so 0.625 and 0.625 is 5
   remeshed and perturbed and 3 as stored in every step of 8.
4. **The fracture head.** `segment` in `--schedule` learns the true break and
   picks the cross-fragment tokens on the GPU from its prediction. Stage two
   matches the vertices it predicts. Each epoch prints its precision and recall
   beside the dihedral labels'. `--segment_head nonlinear` makes the head's 4
   directions with a VN MLP (C→C/2, VN-LeakyReLU, →4) instead of one linear
   map (`linear`, the default). It is part of the architecture, so a checkpoint
   records it and `--evaluate` builds the checkpoint's kind.
5. **`--w_consistency`.** Each remeshed or perturbed scene's embedding is pulled
   toward the same scene's as stored.
6. **`global` in `--schedule`.** Every vertex hears its whole fragment.
7. **`--init_partial`** carries a v7 run's weights into such a schedule.
8. **The embedding term, scene by scene.** Each scene of a forward pass draws
   its own anchors, and its anchors' negatives are its own vertices. Before,
   one draw of 1,024 per pass was shared by its scenes; with four a pass
   (`--micro_batch_scenes 4`) that left a fifth to a seventh of the anchors that
   train, and V8's first two runs stayed at chance.
9. **`--val_remesh`** validates on every validation scene remeshed (the
   training share of them perturbed, or `--val_augment_probability`'s: 1
   perturbs every one), the same draw every epoch, so `best.pt`
   rewards matching by shape. Stored scenes share their break vertices, and a network trained on
   them learns to match the mesh: on the samples, the better it matched the
   stored scenes, the worse it matched the same scenes remeshed.

```bash
pip install fast-simplification pymeshlab h5py && apt-get install -y libopengl0
python -m scripts.convert_external Fractura/bone_real.hdf5 path/to/FB_v1 --out external --reference data
python -m scripts.train --root_dir external --evaluate --checkpoint checkpoint-final/best.pt --data_subsets bone_real --split all --modes_per_scene 0 --max_fragments 0 --label_method marked --checkpoint_dir eval/v7-bone_real-oracle
python -m scripts.train --root_dir data --checkpoint_dir checkpoint-s2r --schedule intra intra intra intra segment global cross intra cross intra cross intra --contact_radius 0.015 --remesh_edge 0.012 0.018 --remesh_gap 0.03 --remesh_smooth 3 --remesh_deform 0.003 --remesh_noise 0.001 --remesh_jitter 0.0005 --augment_probability 0.625 --w_consistency 0.5
```

### Real breaks: fine-tuning on Fantastic Breaks

The fine-tune above (`checkpoint-open`, Oct 18) matches synthetic breaks that
share no vertex -- with Everyday's validation breaks opened, the first
candidate is the partner for 32% of the anchors, and 55% on `bone_synthetic`
-- and is at chance on every scanned set (1.2-1.7% on `fractura_real`,
`bone_real` and Fantastic Breaks; no piece within 30°). So the next run
trains on real breaks: Fantastic Breaks, split by object with a hash (it has
no official lists) into 87 training, 30 validation and 33 test objects.

```bash
python -m scripts.train --root_dir external --data_subsets FB_v1 --split_source hash --val_frac 0.2 --test_frac 0.2 --checkpoint_dir checkpoint-fb --init_from checkpoint-open/best.pt --hidden_channels 128 --contact_radius 0.015 --remesh 0.7 1.0 --remesh_jitter 0.001 --steps_per_epoch 0 --epochs 100 --lr 4e-4 --lr_min 9e-5
# the held-out objects, before (checkpoint-open) and after; then the other scanned sets
python -m scripts.train --root_dir external --evaluate --checkpoint checkpoint-open/best.pt --data_from_flags --data_subsets FB_v1 --split test --split_source hash --val_frac 0.2 --test_frac 0.2 --contact_radius 0.015 --modes_per_scene 0 --max_fragments 0 --checkpoint_dir eval/open-FB_v1-test
python -m scripts.train --root_dir external --evaluate --checkpoint checkpoint-fb/best.pt --data_subsets FB_v1 --split test --split_source hash --modes_per_scene 0 --max_fragments 0 --checkpoint_dir eval/fb-best-FB_v1
python -m scripts.train --root_dir external --evaluate --checkpoint checkpoint-fb/best.pt --data_subsets fractura_real --split all --modes_per_scene 0 --max_fragments 0 --checkpoint_dir eval/fb-best-fractura_real
# what it does to Breaking Bad: the checkpoint's data settings are Fantastic Breaks', so --data_from_flags
python -m scripts.train --root_dir data --evaluate --checkpoint checkpoint-fb/best.pt --data_from_flags --split val --split_source official --contact_radius 0.015 --checkpoint_dir eval/fb-best-bb_val
```

An epoch is one pass (`--steps_per_epoch 0`). `--remesh 0.7 1.0` keeps the
training pieces near the scans' density (median edge over largest side 0.0171,
against `fractura_real`'s 0.0162; 0.0186 at 0.5-0.9); there is nothing to
open, the pieces sharing no vertex. `best.pt` is chosen by validation acc@5 and
stays at the first epoch while that reads 0, so score `last.pt` the same way.
Fantastic Breaks alone for now: Breaking Bad's official split leaves out every
object it does not list, so mixing the two needs code. `docs/PROJECT-STATE.md`
§21.

### Reports and figures from saved results

`--evaluate` writes the report it prints as `<split>_report.txt`
(`--placement global`: `<split>_report_global.txt`) beside its metrics, a few
kilobytes to share: the scores, the error, accuracy and share reached overall
and per category, and the assembly per category. The
report is built from the metrics alone, so it can be printed again from any
metrics file, including ones written before the report was saved:

```bash
python -m scripts.report_metrics eval/W10-artifact eval/W10-artifact-vc
```

`scripts.make_figures` turns histories and evaluations into figures (PNG and
PDF), the CSV tables behind them, an index and a zip:

```bash
python -m scripts.make_figures --out figures/everyday-val \
    --history full=checkpoint/history.json --history no-cross=checkpoint-intra/history.json \
    --eval "Everyday val=eval/everyday-val/val_metrics.json"
```

Per run: the loss (the embedding term); the four geometric scores one panel
each; the embedding term beside match@1; the matched rotations' error against
chance; validation acc@5/10/30 and the share reached (best.pt marked); the
error per category and epoch. With several runs, every run on one set of axes,
for ablations. Per evaluation: the per-fragment error by object type and
dataset as box plots and violins, the share of fragments within each error
threshold, part accuracy by object type, the scores against pieces per scene,
and `tables/by_type.csv`/`.md` — every number per object type and for the
whole subset. One folder per call, zipped beside it: call it once per subset
for one zip each. Only numpy and matplotlib are needed.

### Tools

| | |
|---|---|
| `scripts.benchmark_data` | per-stage data cost, loader throughput, and where to finish a batch — CPU or GPU, measured |
| `scripts.check_scene` | why a named scene fails: the mesh, fp32, AMP, or the gradient; `--locate` names the module |
| `scripts.scaling_sweep` | error against the number of objects, with a fixed budget *per object* and truncated runs excluded |
| `scripts.check_version` | a copy of the project that compiles and carries every fix, checked in a second |

Every tool takes the same `Config` flags as training (`scripts/config_flags.py`).

An earlier VN-GAT implementation fit small subsets (43° train error against a
126.5° chance baseline) but did not generalise — validation stayed near 94–102°
at every dataset size, which is close to the ~90° level expected if a model
recovers a fragment's axis but not its azimuth. That result is what motivated
the current redesign, in which cross-fragment attention runs over
fracture-surface vertices rather than virtual nodes.

That ~90° level is a **landmark, not a floor**, and the earlier design's own
later measurements refute reading it as one: a fragment of a symmetric object
is not itself symmetric, because its fracture boundary is jagged and unique,
and a scaling run on eight Everyday objects reached 30.9°. The tilt/twist split
in `reassembly.evaluation.metrics` distinguishes the two readings directly. It
is read in the object's frame, where the up-axis is defined; histories written
before that fix took it in each fragment's input frame, so their `tilt_deg` and
`twist_deg` columns are uninformative.

Reference values used throughout, worth checking any number against:

| quantity | value |
|---|---|
| chance geodesic error (uniform residual) | 126.48° = π/2 + 2/π |
| chance Euler RMSE, **random** prediction | 83.25° |
| chance Euler RMSE, **identity** prediction | 83.18° |
| "axis correct, azimuth random" geodesic | 90.0° |
| normal and face scores at chance | 1.0, 2.0 |
| position score at chance, on the unit sphere | 4/3 |

All measured by Monte Carlo in `tests/test_losses.py`.

Two things worth knowing about these. Euler RMSE and geodesic error are **not**
the same metric on the same prediction — a 30° single-axis error is 30°
geodesic but ≈17.3° Euler RMSE, and GARF's tables use Euler RMSE, so always say
which. And the comparable GARF row is the **vanilla Everyday supplementary**
table — SE(3)-Equiv 79.30°, GARF-mini 10.41° — not the 6.1° headline.

`euler_rmse` measures the Euler angles of the **residual** rotation
`predictedᵀ · target`, not the componentwise difference of two Euler triples.
The difference is not cosmetic: Euler angles are chart coordinates, so
subtracting two charts is not a metric on SO(3) and it manufactured a 3° gap in
which a model collapsing to the identity scored *better than guessing* while
having learned nothing. Measuring the residual closes that gap to 0.07°, which
is Monte-Carlo noise — the two rows above are the same number, and that is the
correct behaviour.

## Notes on the implementation

- `topology.unique_edges` defines the canonical edge ordering for the package.
  `trimesh.edges_unique` returns the same set in a different order; mixing the
  two silently misaligns every per-edge attribute.
- `resolve_duplicated_faces` returns faces ordered by sorted vertex triple, not
  in input order. Per-face artifacts (the packed masks) index by position, so
  this is part of the contract — do not "tidy" it by sorting.
- `diffuse_fragments` takes an explicit `numpy.random.Generator`. Drawing from
  global `np.random` gives correlated streams across DataLoader workers.
- `Scene.object_key` collapses fracture-mode variants, so `count_objects()`
  reports distinct shapes (746) rather than scene directories (1,442).
  `data.catalog.build_catalog` applies that grouping to the dataset itself,
  merging a shape's break patterns across variant directories. Without it a
  shape is two objects, and one copy can land in train while the other lands in
  val — so the object split is not an object split, and nothing raises.
- Two ways to hold data out, `--split_by object` (the benchmark) and
  `--split_by fracture` (unseen break patterns of known shapes). The second is
  a diagnostic; its numbers are not comparable with published results and the
  config prints that at startup.

## Citation

Built on Breaking Bad (Sellán et al., NeurIPS 2022 Datasets & Benchmarks) and
informed by GARF (Li et al., 2025), Vector Neurons (Deng et al., ICCV 2021), and
Tensor Field Networks (Thomas et al., 2018).
