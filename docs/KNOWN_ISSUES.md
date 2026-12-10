# Known issues in the code

Problems found while writing the paper, to fix in the code later. They are not mentioned in the paper.

## Design rule for every fix: adaptive safeguards, no hard-coded numbers

The safeguards that fix the issues below must adapt to each mesh. They must not rest on constants picked by looking at
the few objects measured here: no fixed angle (such as 90°), no fixed number of retries (such as 8 halvings), no fixed
factor (such as ½ of the wall or ¼ of an edge), and no fixed distance or amplitude in world units. The numbers in this
note describe the problem; they must not become thresholds in the code.

Two kinds of rule are allowed:

1. **Exact geometric tests, which need no tuning.** A face keeps its orientation (the sign of its normal against the
   reference mesh, not an angle). Two faces that share no vertex do not intersect. A closed, manifold surface stays
   closed and manifold.
2. **Bounds measured on the mesh at hand,** per vertex or per face. They come from:
   - its edge lengths;
   - its local feature size: the distance to the nearest part of the surface it does not touch, such as the opposite
     wall or the other side of a narrow strip;
   - its curvature;
   - its distance to the other fragments.

   Where a factor appears, it must follow from the guarantee it gives, not from data. Example: two points that each
   move less than half the distance between them cannot meet.

What follows from this rule:

- **Moves scale with the local geometry,** so a thin wall or a small triangle automatically gets proportionally
  smaller moves.
- **A step is cut back exactly as far as each vertex needs,** not by a fixed number of retries.
- **The remesh edge follows the local feature size,** through a sizing field, instead of one edge for the whole mesh.
- **Resource limits are set at run time.** If something must be capped, such as the vertex count for memory, the cap
  is derived from the memory budget at run time, not written in as a number.

The training settings that decide *how scan-like* the perturbations are (how strong the opening, wear, ripple and
jitter are) are a separate matter. They express a target, and they can stay settings or be drawn from measured scan
statistics. The *safety* of every move, however, must come from each mesh's own geometry.

## 1. The augmentation can leave a fragment's surface invalid

**Status:** open (found 2026-12-10).
**Where:** branch V8, `src/reassembly/data/remesh.py`. The guard `_unturned`, the step functions `open_pieces`,
`smooth_pieces`, `deform_pieces`, `noise_pieces` and `jitter_pieces`, and the remesher's refusal test `try_isotropic`.

### What was seen

A draft panel of Fig. 3 cut across the figurine's break after the full augmentation, with every displacement multiplied
by 10. In that cut, the edges of one fragment crossed each other, so its surface passed through itself. The ×10 was only
for display and is not a training setting, and that panel is not in the paper. But it exposed a real defect, and the
same defect shows up at the released settings.

### Measured at the released settings

Run with `docs/check_augment_validity.py`. Settings: gap 0.003, smooth 1, deform 0.0004, noise 0.0003, jitter 0.0005.
Each object had 21 draws: one with every per-scene amount at its largest value, and 20 random draws. The meshes are the
website's Breaking Bad objects, remeshed by the training remesher at edge 0.015.

| object | fragments, faces | self-crossing pairs, as remeshed | worst new self-crossing pairs | worst faces turned (since remeshing) | draws ending invalid |
|---|---|---|---|---|---|
| bottle | 7, 9,678 | 0 | 0 | 0 | 0 / 21 |
| figurine | 2, 9,360 | 9 | 2 (from the ripple) | 0 | 5 / 21 |
| curved shell | 15, 10,886 | 3 | 8 (ripple 3, then jitter) | 6 (ripple 2, then jitter) | 20 / 21 |
| figurine, every move ×10 (display only) | 2, 9,360 | 9 | about 1,000 | about 440 | – |

On the shell, 36 of the 41 faces that turned over in ten draws are break faces. Their shortest edge, as remeshed, has a
median of 0.0006, against a target edge of 0.015.

The damage grows as walls get thinner than the remesh edge. Thin slabs run through the whole training pipeline end
invalid in 8 of 12 draws at a wall of 0.004, 6 of 12 at 0.006, 1 of 12 at 0.009, and never from 0.012 up (item 2,
`docs/check_thin_walls.py`). On the website's shell (wall about 0.036 at the break), only 0.1–0.3% of the break
vertices are hit per draw, too few on their own to explain poor results on thin objects.

### Measured on the real Breaking Bad data

Run with `docs/measure_breaks_breaking_bad.py` on the full dataset. It took 116 scenes: six objects per category from
the official train (96) and val (20) lists, one fracture pattern of 2–20 pieces each, remeshed at edge 0.015, and two
draws of the five perturbations at the released settings per scene.

- **Half the draws end invalid:** 50% have at least one turned face or new self-crossing pair. Per draw, new
  self-crossing pairs have a median of 0, a 90th percentile of 23 and a maximum of 335. Turned faces have a median of
  0, a 90th percentile of 8 and a maximum of 22. In the worst draw, 4% of a scene's faces are involved.
- **The remesher alone** made self-crossings in 39% of the scenes, before anything moved.
- **Every category but Cookie is affected,** with 25–75% of draws invalid. It is not limited to thin objects: thick
  categories such as PillBottle (75%) and WineBottle (50%) are hit too.

### Causes

1. **`_unturned` sees too little.** It only stops a face's normal from turning by more than 90° within one step,
   measured from the start of that step. It does not see:
   - turns that add up over several steps (the shell: no single step turns a face, yet 2 have turned after the ripple);
   - crossings between triangles that are not neighbours, such as a fold or a break pushed through a thin wall;
   - the bend and the jitter, which are not guarded at all.
2. **The jitter is unguarded and as large as the smallest edges.** On thin walls the remesher cannot reach the target
   edge across the narrow break strip, so it leaves edges of a few ten-thousandths. A jitter of σ = 0.0005 is the same
   size and turns those faces over.
3. **The remesher itself can make self-intersections.** It already made 9 crossing pairs on the figurine's fragment 1
   and 3 on the shell, before anything moved. The remesher runs with feature angle 180° and no check of the distance
   to the input surface. The refusal test checks slivers, the edge ratio and non-manifold edges, but not
   self-intersections.
4. **The opening ignores wall thickness.** It moves break vertices inward by up to a few thousandths, and their
   neighbours within 3|s| follow. Where a wall is thinner than that, the break can cross the opposite surface.

### Fix (proposal, following the design rule above)

- **Validity by exact tests, against the remeshed mesh.** A perturbed fragment is valid when every face keeps its
  orientation relative to the remeshed mesh (the sign of the normal's dot product, no angle threshold), and when no two
  faces that share no vertex intersect. Measuring against the remeshed mesh, not the start of each step, catches turns
  that add up over steps.
- **A safe step computed per vertex, not searched with a fixed count.** For each step, compute for every vertex the
  largest fraction t_v ∈ [0, 1] of its move that keeps the surface valid, then move it by t_v times its step. There are
  two ways to get t_v:
  - exactly, by continuous collision detection: the time of first contact along the straight path between each moving
    vertex or edge and the faces near it, and the time at which an incident face would turn over. Both are roots of
    low-degree polynomials;
  - conservatively, from the vertex's local feature size measured on the mesh: a move shorter than half the distance
    to the nearest face it does not touch cannot cause a contact.

  This needs no angle constant and no limit on halvings: the mesh decides how far each vertex may move. Apply it to all
  five steps (the bend and the jitter included) and to the chain as a whole.
- **Moves scaled by the local geometry.** Express the jitter and the ripple of each vertex as a share of its own local
  size (its edges and its local feature size), not as a fixed σ in world units. Small triangles and thin walls then get
  proportionally small moves by construction. The overall strength stays a training setting, now a share of the local
  size. The opening is limited by the measured wall thickness through the same safe fraction, with no separate factor.
- **A remesher check by exact tests.** Refuse a remesh that adds self-intersections or turned faces. Also refuse one
  that moves the surface further from the input than the input's own local feature size allows, so a thin wall is
  never pushed through itself. The fallback (quadric collapse, then the stored mesh) must pass the same tests.
- **A final check of the whole chain.** As a last resort, return the remeshed fragment unperturbed, and log how often
  that happens.
- **Tests that check the tests, not thresholds.** Over several Breaking Bad objects, thin ones included, at the
  largest draws: assert no turned face and no new self-intersection. Repeat with exaggerated moves (×10): the guard must
  still hold, by construction. Log the share of vertices whose step was cut back, per epoch.
- **Real data too.** The remeshed Fantastic Breaks block on the website already has 9 and 713 self-crossing pairs in
  its two fragments, and degenerate faces. The conversion of scanned data for inference needs the same tests and
  repair.

### Reproduce

```bash
python docs/check_augment_validity.py <site>/data <V8 checkout>/src 20
```

`<site>/data` is a copy of the website's `data/` folder (`<object>/meta.js` and `<object>/e0.015.js`). The script needs
numpy and scipy. It exits with status 1 while the problem exists.

## 2. Thin walls lose their break when remeshed

**Status:** open (found 2026-12-10, from item 1). This is the likely main cause of the poor results on thin objects.
**Where:** branch V8. The edge choice in `isotropic_pieces` and the label transfer in `break_masks` / `carry_masks`
(`src/reassembly/data/remesh.py`). The same applies to the conversion of scanned data (`scripts/convert_external.py
--isotropic`).

### What was measured

Run with `docs/check_thin_walls.py`. A slab 0.3 long with wall thickness t is broken in two along a rough cut. Each of
12 draws runs V8's `remesh_scene` as training does: remesh at an edge from U[0.012, 0.018], carry the labels over,
then apply the five perturbations at the released settings.

| wall t | break vertices per fragment after remeshing | break faces | draws ending invalid (item 1) | worst new self-crossing pairs |
|---|---|---|---|---|
| 0.004 | 0.1 | 0 | 8 / 12 | 22 |
| 0.006 | 0.8 | 0 | 6 / 12 | 9 |
| 0.009 (eggshell) | 3.2 | 0.1 | 1 / 12 | 5 |
| 0.012 | 7.0 | 0.2 | 0 / 12 | 0 |
| 0.018 | 17.1 | 3.3 | 0 / 12 | 0 |
| 0.024 | 28.3 | 15.5 | 0 / 12 | 0 |
| 0.036 | 47.2 | 50.3 | 0 / 12 | 0 |

When the wall is thinner than the edge, the remesher cannot place vertices across the break strip. Each remeshed vertex
takes the label of its nearest stored vertex, and few of them land on the break, so the break nearly disappears: 0.1 to
3 break vertices per fragment for walls of 0.004 to 0.009, against 47 at 0.036. The network then has almost no break to
segment and no break geometry to describe and match. The invalid surfaces of item 1 appear in the same regime and add
to the damage.

### Measured on real objects

Run with `docs/measure_breaks_breaking_bad.py`, on the same 116 real Breaking Bad scenes as item 1. The wall
thickness at the break is measured with rays through the wall. "Break surface kept" is the break's share of the faces
after remeshing at 0.015, divided by its share of the area before; 1 means kept in proportion.

| wall at the break | fragments | break surface kept (median) | fragments with fewer than 3 break faces |
|---|---|---|---|
| below 0.008 | 9 | 0.58 | 22% |
| 0.008–0.012 | 140 | 0.27 | 19% |
| 0.012–0.018 | 48 | 0.48 | 15% |
| 0.018–0.024 | 106 | 0.96 | 4% |
| 0.024–0.050 | 116 | 0.87 | 3% |
| above 0.050 | 314 | 0.95 | 0% |

- **The thin categories have walls of about 0.010 at the break,** below the remesh edge: Mirror, Plate, Vase and
  WineGlass (0.010), Spoon and Teapot (0.012).
- **They keep 0.34–0.65 of their break surface,** except Teapot (0.87). 41% of Spoon's fragments keep fewer than 3
  break faces.
- **Categories with walls of 0.018 or more keep 0.83–1.12.**

Real objects do not lose their break as completely as the flat slab. Labelled break vertices mostly remain: a median
of 28 per fragment for walls of 0.006–0.012. But the break *surface* between them shrinks to a quarter or a half
wherever the wall is thinner than the remesh edge.

Counting labelled vertices alone hides this, because the labels spread to the rim vertices. So the measure here is the
break faces, which need all three corners on the break.

**Fractura's real scans**, measured with `docs/measure_breaks_fractura.py` on all 27 objects (94 fragments), mark no
break at all: neither the ceramics nor the eggshells, and the bones only mark debris. Their breaks therefore had to be
estimated from the assembled pose (V8's `estimated_breaks`), and the estimate comes out patchy. The share of break
surface kept is then not comparable with Breaking Bad's exact breaks: ceramics 0.30, eggshells 0.39, bones 0.75.

The wall thickness, however, is measured directly:

- eggshells: 0.006–0.010 at the break (median 0.0086), below the conversion edge of 0.015;
- ceramics: 0.017–0.066 (median 0.026);
- bones: 0.016–0.33 (median 0.13).

Only the eggshells are thinner than the edge, and they are the set that fails even with the true break.

### Why this fits the results

- Thin Breaking Bad objects (Spoon, Ring, Plate, Mirror, WineGlass) lose the most in the remeshed and perturbed
  validation. Yet they do well as stored, where the simulation's fine mesh keeps the break strip: WineGlass reaches
  part accuracy 0.928 as stored, against acc@5 0.146 when remeshed.
- Measured on the real objects (above), all of them except Ring have walls of about 0.010 at the break, below the
  remesh edge, and keep only part of their break surface. Ring's tube is thick (0.099), so its losses need another
  explanation, for example its symmetry.
- Fractura's real eggshells (walls of 0.006–0.010 at the break, measured above) are converted at an edge of
  0.015–0.0162 and fail even with the true break.
- The dossier already named this as a hypothesis ("thinner than the remesh edge"). The slab test supports it, but it is
  synthetic: a flat slab, not a real thin object.

### What to try (following the design rule above)

- **A sizing field from the geometry, not one fixed edge.** Remesh with a target edge that varies over the surface:
  the training edge where the shape allows it, and less wherever the local feature size is small (thin walls, narrow
  break strips, sharp rims). The local feature size is measured on each mesh. How many samples a feature needs comes
  from a sampling argument, not from data: at least two samples across a feature to resolve it. Adaptive isotropic
  remeshing with a sizing field exists in PyMeshLab and in CGAL. If the vertex count must be capped for memory, derive
  the cap from the memory budget at run time.
- **Labels by geometric membership, not by a distance threshold.** A remeshed vertex is break when the closest point
  to it on the stored surface lies on a stored break face (an exact projection), instead of copying the nearest stored
  vertex's label. No "within half an edge" constant is needed.
- **Real data too.** Apply the same sizing field and label rule to the conversion of real scans.
- **Test on the trained model** (needs the data and a GPU):
  1. Evaluate the released checkpoint on the thin categories in three conditions: as stored, remeshed at a fine edge
     (for example 0.006), and remeshed at 0.015.
  2. Run the same with the perturbations on and off, with and without the guard of item 1.
  3. If accuracy comes back at the fine edge, the edge is the cause. If it comes back only with the guard, the
     augmentation is.
  4. Also count break vertices per fragment after remeshing for each category, and set them against per-category
     accuracy.
