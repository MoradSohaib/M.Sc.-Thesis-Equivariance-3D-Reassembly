# Can the fracture head be fixed without retraining the network? A probe

**Question.** On Fractura's real scans the fracture head marks much of the intact surface as break (the dossier's
Figure 35; precision 0.14–0.21 on bones). Is the information needed to tell a real break from intact bone already in
the features the head reads, so that retraining the head alone would fix it? Or must the network itself change?

**Answer: the network must change.** A head retrained on frozen features separates *simulated* breaks from real bone
texture almost perfectly. It does not separate *real* bone breaks from intact bone: on the pig bones its AUC stays at
0.72–0.73, whatever head is fitted. Nothing in V8 was changed for this probe.

## What was done

- **Checkpoint:** the released `model_v4` (`best.pt`, epoch 257, Hugging Face `Shmits/test`).
- **Data**, all at an isotropic remesh edge of about 0.015, scenes of 2–20 pieces:
  - Fractura `bone_synthetic`, its validation list (82 scenes);
  - Fractura `bone_real` (18 scenes) and `fractura_real` (27 scenes);
  - Breaking Bad `everyday_compressed`: 80 training and 48 validation scenes, remeshed by V8's own remesher.

  The scans were converted with `scripts/convert_external.py --edge 0.015 --isotropic`.
- **Features:** `head_features.py` records, for 2,000 random vertices per scene:
  - the features the fracture head reads, `(128, 3)` vectors, through a forward hook on `model.fracture_head`;
  - the released head's logit;
  - the true break (the converted marks, estimated from the assembled pose for the real scans);
  - a roughness: 1 minus the mean cosine between a vertex normal and its neighbours'.
- **Probe:** `probe_head.py` fits new heads of V8's own class (`FractureHead`) on those frozen features:
  - the linear head, fine-tuned from the released one on the synthetic bones without the pig bones;
  - the same, on the synthetic bones and Breaking Bad's training scenes together, each source weighted equally;
  - V8's non-linear head, trained afresh on the same two sources.

  The synthetic pig bones are held out because `bone_real` is pig bones too.

## Results

AUC (ranking), AP (average precision), and precision / recall at p > 0.5. `probe_output.txt` has every column,
including the precision at the released head's recall.

| group | break share | released head: AUC / AP / P / R | retrained, synthetic bones | retrained, bones + Breaking Bad | non-linear, bones + Breaking Bad |
|---|---|---|---|---|---|
| Breaking Bad validation | 0.150 | 0.949 / 0.792 / 0.66 / 0.80 | 0.857 / 0.595 | 0.959 / 0.813 | 0.959 / 0.813 |
| synthetic bones, held-out scenes | 0.234 | 0.912 / 0.768 / 0.49 / 0.93 | 0.988 / 0.966 | 0.986 / 0.959 | 0.988 / 0.963 |
| synthetic pig bones (held out) | 0.181 | 0.899 / 0.656 / 0.37 / 0.95 | 0.960 / 0.852 | 0.965 / 0.861 | 0.961 / 0.836 |
| **bone_real (pig bones)** | 0.123 | 0.721 / 0.211 / 0.21 / 0.65 | 0.728 / 0.243 | 0.729 / 0.249 | 0.714 / 0.229 |
| **fractura_real, bones** | 0.084 | 0.725 / 0.174 / 0.14 / 0.77 | 0.810 / 0.257 | 0.779 / 0.231 | 0.778 / 0.219 |
| fractura_real, ceramics | 0.093 | 0.909 / 0.467 / 0.39 / 0.73 | 0.725 / 0.192 | 0.861 / 0.373 | 0.861 / 0.354 |
| fractura_real, eggs | 0.079 | 0.904 / 0.470 / 0.48 / 0.52 | 0.576 / 0.172 | 0.904 / 0.444 | 0.903 / 0.438 |

**Roughness**, and the share of intact vertices the released head marks, by intact-roughness quartile:

| group | intact | break | intact / break | marked, quartiles low to high | marked, all intact |
|---|---|---|---|---|---|
| Breaking Bad validation | 0.0036 | 0.100 | 0.04 | 0.001, 0.006, 0.024, 0.261 | 0.073 |
| synthetic pig bones | 0.0180 | 0.113 | 0.16 | 0.149, 0.326, 0.426, 0.550 | 0.363 |
| bone_real | 0.0291 | 0.110 | 0.26 | 0.163, 0.268, 0.384, 0.536 | 0.338 |
| fractura_real, bones | 0.0225 | 0.069 | 0.33 | 0.381, 0.410, 0.406, 0.554 | 0.438 |
| fractura_real, ceramics | 0.0026 | 0.178 | 0.01 | 0.000, 0.015, 0.060, 0.395 | 0.118 |

## What it means

1. **The head learned "rough means break".** On Breaking Bad a break is about 28 times rougher than the intact surface.
   On real bone it is 3–4 times rougher, and the head marks a third or more of the intact bone, the more the rougher.
2. **The features before the head do not carry the difference for real bones.** Retrained heads fix simulated breaks
   on unseen bone shapes (AUC 0.90 to 0.96–0.97) but not real ones (0.72 to 0.71–0.73 on `bone_real`; 0.73 to 0.78–0.81
   on Fractura's bones). A head-only fix, or a better threshold, cannot reach usable precision.
3. **Fine-tuning on synthetic bones alone costs the other sets** (ceramics 0.91 to 0.73, eggs 0.90 to 0.58, Breaking
   Bad 0.95 to 0.86). Mixing Breaking Bad back in keeps them.
4. **Correcting after the matching does not help either.** The dossier's per-scene campaign was checked on every
   real-bone scene where true breaks succeed and predicted breaks fail (6 in `bone_real`, 12 in `fractura_real`).
   There the assembly with predicted breaks is 85–178 degrees off, so there is no near-right pose to refine from.

## Reproducing

```bash
python -m scripts.convert_external Fractura/bone_synthetic.hdf5 --split val --out diag/converted --edge 0.015 --isotropic
python -m scripts.convert_external Fractura/bone_real.hdf5 Fractura/fractura_real.hdf5 --out diag/converted --edge 0.015 --isotropic
python docs/head_probe/head_features.py . best.pt diag/converted bone_synthetic feat_bone_synthetic.npz 2000 all 0 0
python docs/head_probe/head_features.py . best.pt diag/converted bone_real feat_bone_real.npz 2000 all 0 0
python docs/head_probe/head_features.py . best.pt diag/converted fractura_real feat_fractura_real.npz 2000 all 0 0
python docs/head_probe/head_features.py . best.pt data everyday_compressed feat_bb_train.npz 2000 train 0.015 80
python docs/head_probe/head_features.py . best.pt data everyday_compressed feat_bb_val.npz 2000 val 0.015 48
python docs/head_probe/probe_head.py . best.pt feat_bone_synthetic.npz feat_bb_train.npz feat_bb_val.npz feat_bone_real.npz feat_fractura_real.npz
```

Run from a V8 checkout (`.`), on the CPU: about an hour for the features, a few minutes for the probe.
