# Known issues in the code

Problems found while writing the paper, to fix in the code later. They are not mentioned in the paper.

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

### Fix (proposal)

- **One guard for every step.** Replace `_unturned` with a guard such as `_valid_step(v, f, step, reference)`. After a
  trial step it finds faces turned more than 90° from the *remeshed* mesh (the reference), not just from the step's
  start. It also finds the faces in self-intersecting pairs, using a candidate search over nearby triangles and a
  triangle–triangle test, or pymeshlab's per-face self-intersection selection. It halves the step of those faces'
  corners and repeats, up to 8 halvings, then sets the step to zero. Apply it to all five steps, the bend and the
  jitter included.
- **A final check** on the result of the whole chain, against the remeshed mesh. As a last resort, return the remeshed
  fragment unperturbed and count how often that happens.
- **Refuse remeshes that self-intersect.** Add a self-intersection count to the refusal test in `try_isotropic`. The
  fallback (quadric collapse, then the stored mesh) must pass the same check.
- **Respect thin walls.** Optionally, cap the opening by the local wall thickness, for example
  s_v ≤ ½ × the distance to the opposite surface along −d_v. Also tie the jitter to the local edge length, for example
  σ_v ≤ ¼ × the shortest edge at v.
- **Tests.** A unit test over several Breaking Bad objects, thin shells included, at the largest draws, asserting no
  turned face and no new self-intersection. Rerun it with the moves ×10 as a stress test of the guard. Log the number
  of repaired faces per epoch as a training statistic.
- **Real data too.** The remeshed Fantastic Breaks block on the website already has 9 and 713 self-crossing pairs in
  its two fragments, and degenerate faces. The conversion of scanned data for inference needs the same check and
  repair.

### Reproduce

```bash
python docs/check_augment_validity.py <site>/data <V8 checkout>/src 20
```

`<site>/data` is a copy of the website's `data/` folder (`<object>/meta.js` and `<object>/e0.015.js`). The script needs
numpy and scipy. It exits with status 1 while the problem exists.
