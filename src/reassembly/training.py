"""
Training: config, dataset, loops, metrics, checkpoints, schedule.

One module rather than five. The pipeline is already a lot of moving parts, and
splitting an engine across files mostly buys import diagrams.

    from reassembly.training import Config, train
    train(Config(root="/kaggle/input/breaking-bad", epochs=40))

or from the command line::

    python -m scripts.train --root_dir /kaggle/input/breaking-bad --epochs 40

What this module refuses to do quietly
--------------------------------------
A wrong model still runs. Every guard here exists because the corresponding
failure produces finite numbers and a descending curve rather than an error:

* **Chance is printed in the banner**, so an epoch sitting at 126.5 deg is
  recognisable as "learned nothing" rather than "needs more epochs".
* **Loss at initialisation is checked** against its reference values before the
  first step, and the run refuses to start if a term is far off -- that means
  the inputs are not what the loss assumes.
* **Skipped samples are counted and named**, because a sample that fails every
  epoch is silently removed from the dataset.
* **The checkpoint that is always current is separate from the best-so-far.**
  A policy-gated file can freeze while training continues, and a resume then
  discards the gap without saying so.
* **The learning rate is logged every epoch.** A schedule decayed to nothing
  looks exactly like a model that stopped learning.
* **The schedule is a pure function of the step count**, not a
  ``CosineAnnealingLR`` object. That scheduler is periodic -- past ``T_max`` the
  rate climbs back up -- and its ``T_max`` lives in its own state dict, so
  changing an ``--epochs`` flag on resume may not change the schedule at all.

Precision
---------
fp32 by default. AMP is available and off, deliberately: attention scores are
inner products of unnormalised vector features, and in fp16 a product overflows
to ``inf`` once both operands exceed ~256, after which the max-subtracting
softmax computes ``inf - inf = NaN``. The stability trick manufactures the NaN.
This model is also scatter/gather-bound rather than matmul-bound, so tensor
cores have little to offer. Measure before trusting it.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

# ==========================================================================
# Config
# ==========================================================================


# A single-fragment pattern has no relative pose to learn, so the smallest
# scene is two fragments -- with or without `max_fragments`.
MIN_FRAGMENTS = 2


@dataclass
class Config:
    """
    Everything that decides a run. Serialised into every checkpoint, so a
    result can always be traced back to the settings that produced it.
    """

    # -- data -------------------------------------------------------------
    root: str = "data"
    subsets: Optional[Sequence[str]] = None
    official_subset: str = "everyday"
    mode_filter: Optional[str] = "fractured_"
    """
    ``--fracture_pattern``. Keep only fracture-mode directories whose name
    starts with this: ``"fractured_"``, the default as in Thesis 1, keeps the
    standard break patterns and excludes the ``mode_*`` variants, so results
    stay comparable with the benchmark. ``None`` (``--fracture_pattern ""``)
    keeps every mode.
    """
    max_fragments: Optional[int] = None
    """
    Largest break pattern the run uses, in pieces; ``None`` (``0`` on the
    command line) is no limit -- every pattern, up to ~100 pieces. ``20`` is the
    benchmark's setting: GARF trains and reports on patterns of 2 to 20 pieces,
    so a number is comparable with its tables only from a run with 20 here.
    Applied to the catalogue when the run starts, for training, validation and
    ``--evaluate`` alike (:func:`reassembly.data.catalog.limit_fragments`).
    """
    min_fragments: Optional[int] = None
    """
    Smallest break pattern the run uses, in pieces; ``None`` (``0`` on the
    command line) is no lower limit beyond the two every scene needs. Counted
    like ``max_fragments``, from the label file, so ``--max_fragments 20`` and
    ``--min_fragments 21 --max_fragments 0`` split a set in two with every
    pattern in exactly one: the benchmark's 2-20 and everything above it. A
    pattern counted at 21 can load with fewer pieces -- the loader drops the
    labels that come out empty -- and stays in the 21+ part.
    """
    split_by: str = "object"
    """
    What is held out: whole shapes (``"object"``) or break patterns
    (``"fracture"``). See :func:`reassembly.data.catalog.split_catalog`.

    ``"object"`` is the default and the only setting whose numbers are
    comparable with published results. ``"fracture"`` answers a different and
    strictly easier question -- can the model orient a fragment of a shape it
    HAS seen, broken in a way it has not -- and exists so the two can be run
    against each other. A model at chance on ``object`` and well under it on
    ``fracture`` has learned per-shape canonical poses rather than a
    transferable rule; at chance on both, generalisation is not the problem.
    """
    fracture_pool: str = "train"
    """
    Which objects the fracture split draws from: ``"train"`` (the official
    training shapes only, leaving the official val/test shapes untouched for
    the benchmark) or ``"all"``. ``"all"`` is fine for a diagnostic and
    disqualifying for a reported number.
    """
    val_frac: float = 0.1
    test_frac: float = 0.1
    """
    Held-out proportions. Under ``split_by="object"`` they are used only when
    no official list is found; under ``split_by="fracture"`` they are always
    used, as the proportion of each object's modes held out.
    """
    split_seed: int = 0
    split_source: str = "auto"
    """
    Where the object split comes from: ``"official"`` -- Breaking Bad's own
    train/val lists, required for numbers comparable with published results,
    and an error if they are missing; ``"hash"`` -- a deterministic split of
    whatever is on disk, by ``val_frac``/``test_frac``/``split_seed``; ``"auto"``
    -- the official lists when present, the hash otherwise (printed either way).
    """
    balance: str = "none"
    """
    Correct the category imbalance when drawing training samples: ``"none"``,
    ``"category"`` (uniform over categories, then objects, then modes) or
    ``"object"`` (uniform over objects only). Everyday holds 17 distinct
    bottles against 5 cups, so natural sampling shows the model roughly three
    bottles per cup and a shape prior is cheaper to fit than an orientation
    rule.

    Training only. Validation is never reweighted -- a val number that moved
    with the sampler would not be comparable across settings -- so the
    per-category validation breakdown is the honest way to see whether
    balancing helped.
    """
    balance_temperature: float = 1.0
    """
    ``0`` natural, ``1`` full balance, ``0.5`` square-root softening.
    Full balance is not obviously right: it also means each cup is drawn 3.4x
    as often as each bottle, which is a different skew rather than none.
    """
    modes_per_scene: Optional[int] = 8
    """
    Fracture modes sampled per object per epoch. Breaking Bad ships ~80 modes
    for each of 407 training objects; taking all of them is a 32k-sample epoch
    in which the same shape appears 80 times. 8 keeps an epoch to ~3k samples
    and still shows every object under many break patterns over a run.
    """
    label_method: str = "dihedral"
    """
    ``dihedral``, ``coincidence`` or ``marked``. Dihedral over-labels by ~3.9x
    but is what exists at inference, so it keeps train and test consistent.
    Coincidence is exact and training-time only -- use it to *measure* the
    gap, not to report a number as if it were achievable.

    ``marked`` is the true break, wherever it is known: the vertices a
    converted dataset marks (Fractura's ``shared_faces``, Fantastic Breaks'
    ``mask``, written beside each scene by ``scripts/convert_external.py``),
    else the vertices a Breaking Bad piece shares with another -- carried over
    to remeshed pieces, which ``coincidence`` cannot be. It is the ORACLE
    experiment (``--evaluate --label_method marked``): the tokens and the
    vertices stage two matches are the true break, so if the matches recover
    on scans the fracture labels were what failed there; if they stay at
    chance, the embedding is. Nothing at inference provides it.
    """
    sharp_threshold: float = 0.9
    min_fracture_faces: int = 1
    tokens_per_scene: int = 2048
    token_mode: str = "sample"
    token_metric: str = "geodesic"
    normalize_mode: str = "scene"
    symmetry_axis: str = "z"
    """
    The dataset's canonical up-axis, used *only* for the reported tilt/twist
    split. Verify it rather than assume it -- run evaluation with x, y and z
    and see which shows the signature. A wrong choice makes the diagnostic
    meaningless; it cannot make the training wrong, because nothing optimises
    it.
    """
    supervise_embedding: bool = True
    """Compute coincidence clusters for the embedding loss. Costs a KD-tree
    pass per sample; without it there is nothing to train on (training
    refuses to start), though a checkpoint can still be evaluated."""
    contact_radius: float = 0.0
    """
    The embedding term's positives by distance instead of by coincidence: a
    vertex's positives are the vertices of OTHER pieces within this distance
    in the assembled pose, in world units (an object's largest side is 1), and
    only vertices with one are anchors (:func:`reassembly.nn.losses.proximity_loss`).
    0, the default, is the coincidence clusters v7 was trained on: one
    positive per vertex, its exact twin -- which scanned pieces, meshed each on
    its own, never have; Fractura's real bones and Fantastic Breaks reached
    chance that way. 0.015 is about one Breaking Bad median edge (0.0162).
    """
    contact_band: float = 2.0
    """With ``contact_radius``: out to this many radii, a vertex that is not
    a positive -- the other side's just beyond the radius, the anchor's own
    neighbours -- is neither a positive nor a negative."""
    remesh: Optional[Sequence[float]] = None
    """
    ``--remesh LOW HIGH``: each piece of every TRAINING scene remeshed on its
    own whenever it is loaded, keeping a share of its faces drawn uniformly
    from [LOW, HIGH] (:mod:`reassembly.data.remesh`), so the two sides of a
    break are tessellated independently, as two scans are. ``None``, the
    default: the pieces as stored, sharing their break vertices. Validation
    is never remeshed by it, so its numbers stay comparable; ``--evaluate
    --remesh`` scores remeshed scenes. Needs ``fast-simplification``.
    """
    remesh_jitter: float = 0.0
    """With ``remesh``: Gaussian noise of this standard deviation on every
    break vertex after remeshing -- the vertices another piece shares, carried
    over to the remeshed pieces (:func:`reassembly.data.remesh.break_masks`);
    the other vertices stay -- in world units, so no vertex is left exactly
    where its twin was (0.001: none of seven Breaking Bad scenes kept one).
    0: none. The fracture labels are computed before it: on those scenes 0.001
    on every vertex made the dihedral test flag 90% to 99.5% of the vertices."""
    remesh_gap: float = 0.0
    """
    With ``remesh``: open the breaks of every training scene, as scanned
    breaks are open -- each piece's break vertices moved along the break's
    normal by a smooth random amount, inward or outward, with a mean opening
    drawn per scene from [0, ``remesh_gap``] (:func:`reassembly.data.remesh.
    open_pieces`). Measured on Fractura's 27 real scenes, where the pieces
    face each other the median gap is 0.011 to 0.029 (0.0184 over the scenes);
    on six Breaking Bad scenes opened by 0.01 or more at 0.03, 0.0117 to
    0.0226 (0.0190). The positives of the distance-based term are taken where
    the vertices were before the opening and the jitter, so the two sides of a
    break stay each other's positives however far apart they are moved. 0:
    closed, as stored.
    """
    remesh_edge: Optional[Sequence[float]] = None
    """
    ``--remesh_edge LOW HIGH``: each piece of every TRAINING scene remeshed
    ISOTROPICALLY on its own -- triangles close to equilateral, at an edge
    length drawn per piece from [LOW, HIGH] in world units -- in place of
    ``--remesh``'s quadric collapse (:func:`reassembly.data.remesh.
    isotropic_pieces`). An intra layer reaches one ring of the mesh, so what
    the network sees around a vertex is so many EDGES wide; remeshed to one
    edge length, as ``scripts/convert_external.py --isotropic`` converts the
    scans, Breaking Bad and the scans are seen at one scale and in one
    triangulation. ``0.012 0.018`` brackets Breaking Bad's median edge (0.0145
    of an object). The break settings below apply after it as after
    ``--remesh``. Needs pymeshlab (on Linux also libopengl0).
    """
    remesh_smooth: int = 0
    """With ``--remesh`` or ``--remesh_edge``: wear every break by up to this
    many smoothing steps, drawn per piece -- the sharp rim rounded and the
    finest roughness gone, as on scanned breaks
    (:func:`reassembly.data.remesh.smooth_pieces`). 0: none."""
    remesh_noise: float = 0.0
    """With ``--remesh`` or ``--remesh_edge``: a ripple along the normal,
    correlated over about 0.02 -- a scanner's noise, where ``remesh_jitter``
    is independent per vertex -- of a standard deviation drawn per scene from
    [0, this], in world units (:func:`reassembly.data.remesh.noise_pieces`).
    Added after the fracture labels are computed, like the jitter. 0: none."""
    remesh_deform: float = 0.0
    """With ``--remesh`` or ``--remesh_edge``: every piece bent by its own slow
    field (length scale 0.3) of a standard deviation drawn per scene from
    [0, this], in world units, so the two sides of a break fit nowhere exactly
    (:func:`reassembly.data.remesh.deform_pieces`). Keep it well under stage
    two's RANSAC tolerance (0.05 of the largest piece's radius); 0.003 is a
    fifth of it on a piece of radius 0.3. 0: none."""
    remesh_rough: float = 0.0
    """
    V9, texture-blind training. With ``--remesh`` or ``--remesh_edge``: each
    perturbed piece's intact surface roughened toward its own break's
    roughness, by a share of the way drawn per piece from [0, this]
    (:func:`reassembly.data.remesh.roughen_pieces`). Roughness is 1 minus the
    mean cosine between a vertex normal and its neighbours'. Breaking Bad's
    breaks read 28 times rougher than its intact surfaces, real bone's only 3
    to 4 times, and a fracture head trained on the first marks a third or more
    of the intact bone. 1: some pieces' intact surfaces as rough as their
    breaks. The break vertices do not move and the true break, which trains
    the head, is unchanged. Applied last, after the jitter, to what the model
    reads. 0: none, every number drawn as V8 drew it.
    """
    remesh_probability: float = 1.0
    """The share of the training scenes remeshed by ``--remesh`` or
    ``--remesh_edge``; the rest are left as stored. One draw per scene and
    epoch decides this and ``augment_probability`` together."""
    augment_probability: float = 1.0
    """
    The share of the training scenes whose breaks are perturbed -- opened,
    worn, bent, rippled and jittered by the settings above; the others keep
    them as remeshed, or as stored. The same draw as ``remesh_probability``:
    with both at 0.625 a step is on average 37.5% scenes as stored and 62.5%
    remeshed and perturbed (48 of 128); with ``remesh_probability 1`` every
    scene is remeshed and 62.5% of them perturbed -- which keeps the stored
    scenes' shared vertices and mirror-image tessellation, which no scan has,
    out of training. Validation is never augmented, unless ``val_remesh``
    (this share of it, or ``val_augment_probability``).
    """
    val_remesh: bool = False
    """
    Validate on the validation scenes remeshed by the training settings --
    every scene, ``augment_probability`` of them perturbed too (or
    ``val_augment_probability`` of them), one draw per scene, the same every
    epoch -- instead of as stored. With ``--remesh`` or ``--remesh_edge``.

    For a run meant for scans. Stored Breaking Bad scenes share their break
    vertices, and a network can match them by their mesh alone: trained on
    stored scenes only (the samples, V8's schedule), match@1 on them rose
    0.006 -> 0.043 in 150 steps while on the same scenes remeshed the
    embedding term rose above its untrained value (6.14 -> 7.99) and match@1
    went to 0.001. Validated as stored, ``best.pt`` rewards that; validated
    remeshed, it rewards matching by shape, which is what a scan needs. An
    evaluation never takes it from a checkpoint: it is remeshed only when
    asked (``--evaluate --remesh_edge ...``).
    """
    val_augment_probability: Optional[float] = None
    """
    With ``val_remesh``: the share of the validation scenes perturbed, in
    place of the training share -- 1 perturbs every one, while training keeps
    its mix (48 as stored and 80 perturbed of 128, say). Each scene keeps its
    one draw, the same every epoch. ``None``, the default: the training share,
    ``augment_probability``, as before the setting existed. Changing it on a
    resume resets the best-so-far: validation is a different set of scenes.
    """
    # No translation setting, and that is deliberate rather than an omission.
    # `build_scene` applies rotation only, then centres every fragment at its
    # own centroid -- which removes any translation that had been applied. A
    # `translation_std` here would be a knob that changes nothing, and the
    # network predicts neither. Rotation and translation are both solved
    # geometrically in stage two, from the embedding matches and the
    # centroids `Normalized` keeps.

    # -- model ------------------------------------------------------------
    channels: int = 64
    heads: int = 4
    head_dim: int = 8
    embedding_dim: int = 32
    negative_slope: float = 0.2
    grad_checkpointing: bool = False
    """
    Recompute each layer in the backward pass instead of storing its insides,
    as in Thesis 1 (``--grad_checkpointing True``). Roughly one extra forward
    pass of time for a large cut in memory: measured on CPU at 128 channels,
    see ``docs/PROJECT-STATE.md`` §11. Outputs and gradients are identical.
    Off by default; a batch that runs out of memory is retried with it on.

    (The cross layers recompute their pair gathers in the backward pass
    whatever this says -- 1109 -> 86 bytes per pair for nearly no time -- so
    there is nothing to switch there.)
    """
    schedule: Sequence[str] = ("intra", "intra", "cross", "intra",
                               "cross", "intra", "cross", "intra")
    """
    The layers in order: three rounds of "describe the fragment, then let the
    fragments talk", each cross layer followed by an intra layer that carries
    what its tokens heard one hop further along the mesh. The schedule nrhl was
    trained with. ``intra intra intra intra intra`` is the ablation with no
    cross-fragment layer at all.

    ``segment`` adds the fracture head (``nn/context.py``): once, before every
    cross layer. The network then picks its tokens itself from the vertices
    the head predicts, on the device, and stage two matches those vertices --
    the dihedral labels are no longer used. ``global`` hands every vertex a
    summary of its whole fragment. ``intra intra intra intra segment global
    cross intra cross intra cross intra`` gives the head four hops of mesh
    context and the cross layers a fragment-wide view.
    """
    segment_threshold: float = 0.5
    """With a ``segment`` layer: the predicted probability of a break above
    which a vertex is a token candidate and a vertex stage two matches."""
    segment_head: str = "linear"
    """
    With a ``segment`` layer: how the fracture head makes, from the C feature
    vectors, the four directions whose inner products with them it reads
    (:class:`~reassembly.nn.context.FractureHead`). ``linear``, the default and
    every checkpoint before the setting: one ``VNLinear``, C -> 4.
    ``nonlinear``: ``VNLinear`` C -> C/2, a VN-LeakyReLU (``negative_slope``),
    ``VNLinear`` C/2 -> 4 -- 128 -> 64 -> 4 at ``--hidden_channels 128``,
    12,032 more weights. The MLP after the invariants is the same in both.
    Part of the architecture: the checkpoint records it, ``--evaluate`` takes
    it from the checkpoint, a resume onto the other kind is refused, and
    ``--init_from`` with ``--init_partial True`` carries a run of either kind
    into the other, the new directions starting fresh.
    """
    match_metric: str = "euclidean"
    """
    How stage two compares embeddings: ``euclidean`` (the default, v7's) or
    ``cosine`` -- by direction, as the contrastive term trains them
    (:func:`reassembly.assembly.translation.mutual_nearest_neighbours`). An
    inference setting: never taken from a checkpoint, so one checkpoint can be
    scored both ways. On the synthetic slabs of ``tests/test_contact.py``,
    Euclidean was better on one seed in three and equal on two.
    """

    # -- the loss -----------------------------------------------------------
    w_embedding: float = 1.0
    """
    The weight of the contrastive embedding term, the term every run trains.
    The four geometric terms -- rotation, position, normal, face -- score the
    rotations stage two fits from the matches (anchor protocol,
    ``nn/anchor.py``) and are never trained on, so they have no weight:
    ``--w_rot``, ``--w_pos``, ``--w_normal`` and ``--w_face`` are refused, as is
    ``--rotation_target``.
    """
    w_segment: float = 1.0
    """With a ``segment`` layer: the weight of the fracture head's term
    (:func:`reassembly.nn.context.segment_loss`), trained on the true break --
    the vertices a Breaking Bad piece shares with another, carried over to a
    remeshed piece. It reads about 0.17 untrained (``segment_gamma`` 2)."""
    segment_gamma: float = 2.0
    """The focal exponent of the fracture head's term; 0 is class-balanced
    cross-entropy."""
    segment_teacher: float = 0.5
    """With a ``segment`` layer: the share of training batches whose tokens are
    picked from the true break instead of the head's prediction, so the cross
    layers learn on good tokens while the head is still poor and on its own
    picks the rest of the time. Validation and ``--evaluate`` always use the
    prediction (or, with ``--label_method marked``, the true break)."""
    w_consistency: float = 0.0
    """
    The weight of the consistency term (:func:`reassembly.nn.losses.
    consistency_loss`): every training scene that was remeshed or perturbed is
    also run as stored, without a gradient, and each of its vertices'
    embeddings is pulled toward that of the stored vertex it came from -- so
    the embedding learns to ignore the tessellation and the perturbations. 0,
    the default: off. Costs a second forward pass (no backward) and a second
    copy of each scene in the loader. Needs ``--remesh`` or ``--remesh_edge``.
    """
    score_train: bool = False
    """
    Also fit the rotations on every TRAINING batch, so the training line
    reports the four geometric scores and the matched error as well as
    validation does. Off by default because it is not free: it matches every
    scene of every step -- 2,560 scenes an epoch at ``--batch_size 128
    --steps_per_epoch 20`` -- on top of the forward and backward pass.
    Validation, ``--evaluate`` and ``probe_val.py`` always score.
    """

    # -- optimisation -----------------------------------------------------
    epochs: int = 40
    steps_per_epoch: int = 1600
    """
    Forward passes (micro-batches) per GPU per epoch; ``0`` is one full pass
    over the training split. On the command line ``--steps_per_epoch`` counts
    *optimizer* steps, as in Thesis 1, and is multiplied by ``accumulate``
    here: the default 1600 is the command line's 800 steps x 2 scenes.

    An epoch is the unit the validation curve, the checkpoints, the time
    projection and the learning-rate schedule are counted in, so it should be a
    fixed amount of training. A pass is not one: it moves with
    ``modes_per_scene``, the split, ``limit_train``, the number of GPUs and
    balancing. 800 steps x 2 scenes on each of two GPUs is 3,200 scenes, about
    one pass over the Everyday training split. The draws are seeded and every
    GPU gets exactly the same number of them, which it must -- every GPU takes
    part in every step. The startup banner says how many passes an epoch is.
    """
    batch_size: int = 1
    """
    Scenes per forward pass per GPU -- ``--micro_batch_scenes`` on the command
    line, 1 by default as in Thesis 1. Peak memory grows with this and with
    nothing else in the batch settings. A scene is a whole graph, not an image.
    """
    lr: float = 1e-3
    min_lr_fraction: float = 0.02
    """``--lr_min`` on the command line, as an absolute rate."""
    warmup_fraction: float = 0.03
    """``--lr_warmup_epochs`` on the command line, in epochs."""
    lr_schedule: str = "cosine"
    """
    ``"cosine"``: after the warmup, decay once to the floor and stay there.
    ``"constant"``: stay at ``lr`` after the warmup. (Thesis 1's ``"plateau"``
    is not implemented here.)
    """
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    max_vertices_per_batch: int = 0
    """
    Skip any batch with more vertices than this, before attempting it. 0 is off.

    Optional. A batch that runs out of memory is retried once with gradient
    checkpointing and skipped only if that fails too, on one GPU or several:
    each GPU's batches are its own business until the optimizer step, so a GPU
    that skips cannot leave another waiting. (This setting used to be sold as
    the one safe way to skip under DDP, "identical on every rank". It was not
    identical -- each rank holds different scenes -- and the skip it made was
    one of the ways the ranks fell out of step.) The limit only saves the two
    doomed attempts on a batch known not to fit.

    Preflight reports the value to use: it is the largest batch it could
    actually fit, with a margin. Batches skipped this way are counted and named
    exactly like an out-of-memory skip, because they are the same event.
    """
    accumulate: int = 2
    """
    Forward passes per optimizer step. The command line does not ask for it:
    it is ``--batch_size`` (scenes per step per GPU, as in Thesis 1) divided by
    ``--micro_batch_scenes``. The gradients of the passes in a step are summed,
    each weighted by its scored fragments, and divided by their total. The
    trained term is computed scene by scene, each scene drawing its own anchors
    and taking its negatives from itself, weighted by its scored fragments
    (:func:`scene_weights`), so a step over 8 passes of 1 scene is the step one
    pass over all 8 takes, to round-off and the anchors' draw. Until V8's first
    runs it was not: one draw of 1024 anchors per pass, shared by its scenes,
    left four scenes a fifth to a seventh of the anchors that train.
    """
    amp: bool = False
    perturb_on_device: bool = True
    """
    Ship only the assembled copy of each scene through the data loader and
    derive the perturbed copy on the GPU, by rotation (see
    :func:`reassembly.data.features.perturb_on_device`). The result is the same
    tensors to float32 round-off; what changes is where the work happens.

    Measured, per batch of two scenes, CPU side: 3% less loader time and 4%
    fewer bytes on a median 10k-vertex scene, 23% and 18% on an 82k-vertex one.
    Modest, because the perturbed copy was already made by rotating rather than
    recomputing. The same measurement showed where the loader's time actually
    went -- the cross-fragment pair lists, 89% of a batch's bytes -- and on a
    GPU those are now built on the device too (``_collate_samples``); with
    both, the loader does 18-40% of the work it did and ships 6-27% of the
    bytes. The GPU's side of the trade (three batched matmuls and one index
    build per step) could not be timed without a GPU. ``docs/PROJECT-STATE.md``
    has the table.
    """

    # -- runtime ----------------------------------------------------------
    out_dir: str = "runs/vgat"
    workers: int = 2
    seed: int = 0
    devices: int = -1
    """
    GPUs to use: ``-1`` every visible GPU (2 on Kaggle), ``1`` one, ``N`` the
    first N, ``0`` the CPU. More than one runs one process per GPU; each draws
    its own share of every epoch, and the gradients are averaged over all of
    them once per optimizer step (:mod:`reassembly.distributed`). With no GPU
    at all, ``devices >= 2`` still runs that many processes on the CPU over
    gloo -- slow, and meant for testing the multi-process path.
    """
    max_hours: float = 11.0
    """
    ``--time_budget_hours``. Read between epochs, as in Thesis 1: once it has
    run out, the epoch in progress is finished, validated and saved, and the
    run stops. So leave one epoch's time below any hard session limit
    (Kaggle's is 12 h; the log prints the time per epoch). A kill signal still
    stops at once, with a checkpoint, and the 30-minute mid-epoch checkpoints
    cover a session that is cut off without one.
    """
    resume: bool = True
    init_partial: bool = False
    """With ``init_from``: take only the weights whose names and shapes this
    network shares with the checkpoint, and start the rest fresh -- to carry
    a v7 run's weights into a schedule with ``segment`` or ``global`` layers.
    Intra and cross layers are matched by their order among their own kind,
    and every weight left fresh is named."""
    init_from: Optional[str] = None
    """
    A checkpoint whose weights a NEW run starts from -- fine-tuning. Only the
    weights are taken: the optimizer, the schedule, the epoch count and the
    history start fresh, and the data and loss settings are this run's. The
    architecture must be the checkpoint's (checked, with the flags to pass
    named). Ignored when the run resumes from a checkpoint of its own, so an
    interrupted fine-tuning run continues where it stopped.
    """
    resume_from: Optional[str] = None
    """
    Where to *load* a checkpoint from, when that differs from where this run
    *saves*. This is the normal case on Kaggle: a session writes to
    ``/kaggle/working``, and the next session mounts that output read-only under
    ``/kaggle/input/<name>``. Point ``resume_from`` at the input copy and
    ``out_dir`` at working, and the chain continues across sessions.
    """
    save_every: int = 1
    """
    Write ``last.pt`` every this many epochs, and always on the last one and on
    a stop. ``best.pt`` is written whenever validation improves, regardless.
    """
    checkpoint_every_minutes: float = 30.0
    """
    Mid-epoch checkpoint interval. An epoch over 746 objects can outlast a whole
    session, and a checkpoint written only at epoch boundaries would then never
    be written at all -- twelve hours of compute for nothing. A mid-epoch save
    records the epoch as *incomplete*, so resuming restarts it rather than
    skipping the part that never ran.
    """
    strict_resume: bool = True
    """Refuse to resume onto a config whose architecture differs. Off, a shape
    mismatch surfaces as a cryptic ``load_state_dict`` error, and a *data*
    change surfaces as nothing at all."""
    check_init: bool = True
    limit_train: Optional[int] = None
    limit_val: Optional[int] = None
    """
    Use only this many samples per split -- for smoke tests and small-scale
    experiments. Selected by striding across the sorted item list, not by taking
    the first N: scenes are sorted by path, so a prefix would be the first few
    objects of one category and neither a useful smoke test nor a representative
    subset.
    """
    max_objects: Optional[int] = None
    """
    Train on only this many distinct OBJECTS (every break pattern of each),
    evenly strided across the sorted training catalogue so every category can
    appear. For the object-count scaling experiment
    (``python -m scripts.scaling_sweep``), whose question is how error moves
    with the number of *shapes* -- which ``limit_train`` cannot ask, since it
    thins (object, pattern) pairs and so keeps nearly every shape. Validation
    is unaffected.
    """

    def __post_init__(self) -> None:
        if self.channels % self.heads:
            raise ValueError(
                f"channels={self.channels} must be divisible by heads={self.heads}"
            )
        if self.label_method not in ("dihedral", "coincidence", "marked"):
            raise ValueError("label_method must be dihedral, coincidence or marked")
        from .nn.schedule import check_schedule

        check_schedule(self.schedule)
        if self.match_metric not in ("euclidean", "cosine"):
            raise ValueError(f"match_metric must be euclidean or cosine, got "
                             f"{self.match_metric!r}")
        if not 0.0 < self.segment_threshold < 1.0:
            raise ValueError("segment_threshold is a probability: in (0, 1)")
        from .nn.schedule import SEGMENT_HEADS

        if self.segment_head not in SEGMENT_HEADS:
            raise ValueError(f"segment_head must be {' or '.join(SEGMENT_HEADS)}, got "
                             f"{self.segment_head!r}")
        if self.segment_head != "linear" and "segment" not in tuple(self.schedule):
            raise ValueError(f"segment_head {self.segment_head} shapes the fracture head: give "
                             f"a segment layer in --schedule")
        if not 0.0 <= self.segment_teacher <= 1.0:
            raise ValueError("segment_teacher is a share of the batches: in [0, 1]")
        if self.w_segment < 0 or self.w_consistency < 0 or self.segment_gamma < 0:
            raise ValueError("w_segment, w_consistency and segment_gamma must be >= 0")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be >= 1")
        if self.steps_per_epoch < 0:
            raise ValueError("steps_per_epoch must be >= 0 (0 = one full pass)")
        if self.max_objects is not None and self.max_objects < 1:
            raise ValueError("max_objects must be >= 1, or None for every object")
        if self.max_fragments is not None and self.max_fragments < MIN_FRAGMENTS:
            raise ValueError(f"max_fragments must be >= {MIN_FRAGMENTS}, or None (0 on "
                             f"the command line) for no limit")
        if self.min_fragments is not None and self.min_fragments < MIN_FRAGMENTS:
            raise ValueError(f"min_fragments must be >= {MIN_FRAGMENTS}, or None (0 on "
                             f"the command line) for no lower limit")
        if (self.min_fragments is not None and self.max_fragments is not None
                and self.min_fragments > self.max_fragments):
            raise ValueError(f"min_fragments {self.min_fragments} is above max_fragments "
                             f"{self.max_fragments}, which leaves no break pattern "
                             f"(--max_fragments 0 is no upper limit)")
        if self.accumulate < 1:
            raise ValueError("accumulate must be >= 1")
        if self.split_source not in ("auto", "official", "hash"):
            raise ValueError(f"split_source must be 'auto', 'official' or 'hash', "
                             f"got {self.split_source!r}")
        if self.lr_schedule not in ("cosine", "constant"):
            raise ValueError(f"lr_schedule must be 'cosine' or 'constant', got "
                             f"{self.lr_schedule!r}" + (" -- Thesis 1's 'plateau' is not "
                             "implemented here" if self.lr_schedule == "plateau" else ""))
        if self.save_every < 1:
            raise ValueError("save_every must be >= 1")
        if self.contact_radius < 0:
            raise ValueError("contact_radius must be >= 0 (0 = the coincidence clusters)")
        if self.contact_band < 1:
            raise ValueError("contact_band must be >= 1: it is counted in radii")
        from .data.remesh import check_augment, check_remesh

        if self.remesh is not None and self.remesh_edge is not None:
            raise ValueError("--remesh collapses each piece and --remesh_edge remeshes it "
                             "isotropically: give one of them")
        if self.remesh_edge is not None:
            self.remesh_edge = tuple(float(value) for value in self.remesh_edge)
        check_augment(self.remesh_edge, self.remesh_smooth, self.remesh_noise,
                      self.remesh_deform, self.remesh_probability, self.augment_probability,
                      rough=self.remesh_rough)
        if self.remesh is not None:
            if len(self.remesh) != 2:
                raise ValueError(f"remesh is two numbers, LOW HIGH, got {self.remesh!r}")
            self.remesh = tuple(float(value) for value in self.remesh)
            check_remesh(*self.remesh, self.remesh_jitter, self.remesh_gap)
        elif self.remesh_edge is not None:
            check_remesh(1.0, 1.0, self.remesh_jitter, self.remesh_gap)
        elif (self.remesh_jitter or self.remesh_gap or self.remesh_smooth or self.remesh_noise
              or self.remesh_deform or self.remesh_rough):
            raise ValueError("remesh_jitter, remesh_gap, remesh_smooth, remesh_noise, "
                             "remesh_deform and remesh_rough apply to remeshed pieces: give "
                             "--remesh LOW HIGH or --remesh_edge LOW HIGH (--remesh 1 1 keeps "
                             "every face)")
        if self.val_remesh and self.remesh is None and self.remesh_edge is None:
            raise ValueError("val_remesh validates on scenes remeshed by the training "
                             "settings: give --remesh_edge LOW HIGH (or --remesh LOW HIGH)")
        if self.val_augment_probability is not None:
            if not self.val_remesh:
                raise ValueError("val_augment_probability is the share of the validation "
                                 "scenes perturbed when they are remeshed: give --val_remesh True")
            self.val_augment_probability = float(self.val_augment_probability)
            if not 0.0 <= self.val_augment_probability <= 1.0:
                raise ValueError(f"val_augment_probability is a share of the scenes: in "
                                 f"[0, 1], got {self.val_augment_probability:g}")
        if self.w_consistency and self.remesh is None and self.remesh_edge is None:
            raise ValueError("w_consistency compares each scene with itself as stored, so it "
                             "needs scenes that are not: give --remesh or --remesh_edge")
        from .data.catalog import BALANCE_SCHEMES, SPLIT_MODES

        if self.split_by not in SPLIT_MODES:
            raise ValueError(
                f"split_by must be one of {SPLIT_MODES}, got {self.split_by!r}")
        if self.fracture_pool not in ("train", "all"):
            raise ValueError(
                f"fracture_pool must be 'train' or 'all', got {self.fracture_pool!r}")
        if self.balance not in BALANCE_SCHEMES:
            raise ValueError(
                f"balance must be one of {BALANCE_SCHEMES}, got {self.balance!r}")
        if not 0.0 <= self.balance_temperature <= 1.0:
            raise ValueError("balance_temperature must be in [0, 1]")
        if not 0.0 <= self.val_frac < 1.0 or not 0.0 <= self.test_frac < 1.0:
            raise ValueError("val_frac and test_frac must be in [0, 1)")
        if self.val_frac + self.test_frac >= 1.0:
            raise ValueError("val_frac + test_frac must leave something for training")
        if self.split_by == "fracture":
            # Not an error, and it is the point of the mode -- but a result
            # from it is not a result on the benchmark, and that has to be said
            # once where it cannot be missed rather than inferred from a config
            # key three months later.
            print("[config] split_by=fracture: train and val share every SHAPE "
                  "and differ only in break pattern. This measures "
                  "generalisation to unseen fractures of known objects, which "
                  "is a strictly easier question than the benchmark's. Do not "
                  "report a number from it as an object-split result.")


# The command-line name of each Config field that Thesis 1 also has, under
# Thesis 1's name, so the two projects are driven by the same flags. Every
# other field's flag is its own name. `scripts/config_flags.py` builds the
# parser from this; the messages here use it to name the flag the user types.
# (`--batch_size`, `--steps_per_epoch`, `--lr_min`, `--lr_warmup_epochs`,
# `--val_steps` and `--resume` carry Thesis 1's *meaning* too and are converted
# there.)
THESIS1_NAMES = {
    "root": "root_dir",
    "out_dir": "checkpoint_dir",
    "subsets": "data_subsets",
    "mode_filter": "fracture_pattern",
    "channels": "hidden_channels",
    "embedding_dim": "embed_dim",
    "workers": "num_workers",
    "devices": "num_gpus",
    "max_hours": "time_budget_hours",
    "batch_size": "micro_batch_scenes",
}


def flag(field: str) -> str:
    """The command-line flag that sets a Config field."""
    return "--" + THESIS1_NAMES.get(field, field)


# Reference values every metric is read against. Measured by Monte Carlo in
# tests/test_losses.py, not asserted from memory.
#
# `euler_identity_deg` used to sit 3 deg BELOW `euler_rmse_deg`, and that gap
# was treated here, in the banner and in the design document as a property of
# the metric worth warning about. It was a property of our own convention:
# subtracting two Euler charts componentwise. `euler_rmse` now reports the
# angles of the residual rotation, and the gap closes to Monte-Carlo noise --
# so collapsing to the identity buys nothing and there is no trap left to warn
# about. Both numbers are kept because a reference table with one row reads as
# though the other were never checked.
CHANCE = {
    "geodesic_deg": 126.48,      # pi/2 + 2/pi
    "euler_rmse_deg": 83.25,     # random prediction, residual convention
    "euler_identity_deg": 83.18,  # always-identity: the same, within noise
    "axis_only_deg": 90.0,       # axis recovered, rotation about it uniform
    "normal": 1.0,
    "face": 2.0,
}

# `axis_only_deg` is a LANDMARK, not a floor. A model parked at ~90 deg has
# found the object's symmetry axis and not the rotation about it -- which the
# tilt/twist split in `reassembly.evaluation.metrics` distinguishes directly
# (tilt ~ 0 with twist ~ 90). It was previously described as a floor that a
# per-fragment canonicaliser could not beat on surfaces of revolution. That is
# false, and measurably so: a fragment of a symmetric object is not itself
# symmetric, because its fracture boundary is jagged and unique. The earlier
# VN-GAT design reached 30.9 deg training error on eight Everyday objects --
# bottles, bowls and mugs -- which is well under it.

BEST_METRIC = "acc@5deg"
"""What ``best.pt`` is chosen by: the validation share of scored fragments
whose matched rotation is within 5 deg of the truth, higher is better. Stored
in every checkpoint beside ``best`` (``best_metric``), so a run resumed after
it changes recomputes its best-so-far; checkpoints written before it was
stored chose by ``acc@10deg``."""
_BEST_NAME = "acc@5"

# The parameters of the rotation head v7 removed (`nn/model.py`). A checkpoint
# trained before that carries them; it can still be evaluated -- they are
# dropped -- but not resumed.
_HEAD_PREFIXES = ("pool_proj.", "head.")


def _head_keys(state_dict) -> List[str]:
    """The keys of ``state_dict`` that belong to the removed rotation head."""
    return [key for key in state_dict if key.startswith(_HEAD_PREFIXES)]


# ==========================================================================
# Dataset
# ==========================================================================


def _official_lists(config: Config) -> Dict[str, set]:
    """
    Breaking Bad's shipped split lists for ``config.official_subset``, keyed by
    split; ``{}`` under ``--split_source hash`` or when none are found.
    """
    from .data.paths import load_official_split

    if config.split_source == "hash":
        return {}
    lists = {name: load_official_split(config.root, name, config.official_subset)
             for name in ("train", "val", "test")}
    return {name: keys for name, keys in lists.items() if keys}


class BreakingBadScenes:
    """
    One item is one (object, fracture mode) pair.

    ``split`` is ``"train"``, ``"val"`` or ``"test"``, or ``"all"`` for every
    object of ``config.subsets`` whatever its split -- evaluation only, on
    subsets the model was not trained on.

    Returns the ``SceneSample`` that :func:`~reassembly.data.features.collate`
    consumes, so all the geometry runs in ``DataLoader`` workers and the main
    process only concatenates.

    ``SceneReader`` caching is the single largest saving on a pass: an object
    has one mesh and ~80 modes, and parsing the ``.obj`` plus the sparse cell
    matrix once instead of once per mode removes most of the I/O. A small
    per-worker cache keeps that benefit even under a shuffled sampler.
    """

    def __init__(self, config: Config, split: str, epoch_seed: int = 0,
                 cache_size: int = 4, remesh=None):
        from .data.catalog import Catalog, build_catalog, limit_fragments, split_catalog
        from .data.paths import find_scenes
        from .data.remesh import Remesh

        self.config = config
        self.split = split
        self.epoch_seed = epoch_seed
        self.cache_size = cache_size
        # Each piece remeshed on its own (`data/remesh.py`): the training
        # split's augmentation, or what an evaluation asks for (`remesh`, a
        # `Remesh`). Validation is remeshed by the training settings only with
        # `val_remesh`.
        validating = split == "val" and config.val_remesh
        if remesh is None and (split == "train" or validating) and (
                config.remesh is not None or config.remesh_edge is not None):
            low, high = config.remesh if config.remesh is not None else (1.0, 1.0)
            # Validation (`val_remesh`): every scene remeshed, the training share
            # of them perturbed (or `val_augment_probability`'s), each by its own
            # stream at epoch 0, so every epoch sees the same scenes.
            remesh = Remesh(low, high, config.remesh_jitter, config.remesh_gap,
                            edge=config.remesh_edge, smooth=config.remesh_smooth,
                            noise=config.remesh_noise, deform=config.remesh_deform,
                            remesh_probability=1.0 if validating
                            else config.remesh_probability,
                            augment_probability=validation_perturbed(config) if validating
                            else config.augment_probability,
                            rough=config.remesh_rough)
        if remesh is not None and config.label_method == "coincidence":
            raise ValueError("--label_method coincidence finds a break by its coincident "
                             "vertices, which remeshing removes: use dihedral (or marked) "
                             "with --remesh")
        self.remesh = remesh
        # A network with a fracture head picks its own tokens, on the device,
        # and is trained on the true break; the oracle and the consistency
        # term read the true break too.
        self.segmenting = "segment" in tuple(config.schedule)
        self.wants_truth = (self.segmenting or config.label_method == "marked"
                            or config.w_consistency > 0)
        self._last_mode = None

        scenes = find_scenes(config.root, config.subsets)
        if not scenes:
            raise FileNotFoundError(
                f"no Breaking Bad scenes under {config.root!r}. Expected "
                "directories holding compressed_mesh.obj and compressed_data.npz."
            )
        # Group first, filter second. Doing it the other way round counts a
        # shape once per variant directory, which is how the object count came
        # out at twice the official one -- and, worse, lets the SAME shape land
        # in train under `everyday_compressed` and in val under
        # `volume_constrained-everyday_compressed`, so an object split is not
        # one. Grouping keeps every break pattern and counts every shape once.
        full = build_catalog(scenes, mode_filter=config.mode_filter)
        official = _official_lists(config)
        if config.split_source == "official" and not official:
            raise FileNotFoundError(
                f"--split_source official, but no official split lists for "
                f"{config.official_subset!r} were found under {config.root!r}. "
                f"Use --split_source hash (or auto) to split what is on disk.")
        self.official = bool(official)

        if split == "all":
            # Every object of the chosen subsets, whatever split it is in: for
            # scoring a checkpoint on subsets it was not trained on. `evaluate`
            # says how many of them it was trained on (`_trained_shapes`).
            self.catalog: Catalog = full
        else:
            self.catalog = split_catalog(
                full, split,
                split_by=config.split_by,
                official=official or None,
                val_frac=config.val_frac, test_frac=config.test_frac,
                seed=config.split_seed, fracture_pool=config.fracture_pool,
            )
        if config.split_by == "object" and split in ("train", "val") and official:
            _assert_splits_disjoint(full, config, official)
        # The fragment limit comes after the split, so it only ever removes
        # break patterns -- none moves between train and val because of it --
        # and before `max_objects`, which then strides over objects that still
        # have a pattern to draw.
        self.fragment_limit = None
        if config.min_fragments is not None or config.max_fragments is not None:
            self.catalog, self.fragment_limit = limit_fragments(
                self.catalog, config.min_fragments or MIN_FRAGMENTS, config.max_fragments)
            if not self.catalog.objects:
                raise FileNotFoundError(
                    f"no break pattern of {_piece_range(config)} pieces in split "
                    f"{split!r}. Widen --min_fragments / --max_fragments, or pass 0 "
                    f"for no limit.")
        if split == "train" and config.max_objects:
            objects = list(self.catalog.objects)
            if config.max_objects < len(objects):
                keep = np.linspace(0, len(objects) - 1, config.max_objects).round().astype(int)
                self.catalog = dataclasses.replace(
                    self.catalog, objects=tuple(objects[i] for i in dict.fromkeys(keep.tolist())))
        if not self.catalog.objects:
            raise FileNotFoundError(
                f"no objects left in split {split!r} "
                f"(split_by={config.split_by!r}, {len(full)} objects on disk). "
                + ("Breaking Bad ships train and val lists only, so there is no "
                   "official test split -- use split_by='fracture' or the hash "
                   "fallback if you need a third partition."
                   if split == "test" and official else
                   "Check --root_dir and --official_subset.")
            )

        # (object index, mode name) pairs, deterministic in order. A mode's
        # directory is carried alongside rather than derived from the object,
        # because after grouping one shape's patterns can span more than one
        # directory.
        self.scenes = list(self.catalog.objects)
        self._directories: Dict[Tuple[int, str], Path] = {}
        self.items: List[Tuple[int, str]] = []
        for index, entry in enumerate(self.catalog.objects):
            modes = list(entry.modes)
            if config.modes_per_scene is not None and len(modes) > config.modes_per_scene:
                # Deterministic per (object, epoch): every epoch shows a
                # different slice of an object's break patterns, but two runs
                # with the same seed see the same ones.
                picker = random.Random(f"{entry.key}/{epoch_seed}")
                modes = sorted(picker.sample(modes, config.modes_per_scene))
            self.items.extend((index, mode) for _directory, mode in modes)
            self._directories.update(
                {(index, mode): directory for directory, mode in modes})

        limit = config.limit_train if split == "train" else config.limit_val
        if limit is not None and limit < len(self.items):
            # Evenly spaced, not the first `limit`. Scenes are sorted by path,
            # so a prefix would be the first few objects of the first category
            # alphabetically -- 40 items at 8 modes each is five Bottles. That
            # is a poor smoke test (it exercises one kind of geometry) and a
            # worse small-scale experiment (the subset is not representative,
            # and nothing says so). Striding keeps it deterministic while
            # spanning the whole split.
            keep = np.linspace(0, len(self.items) - 1, limit).astype(int)
            self.items = [self.items[i] for i in dict.fromkeys(keep.tolist())]

        # Keyed by DIRECTORY, not by object: a reader parses one
        # compressed_mesh.obj plus its cell matrix, and a grouped object may own
        # several. Keying by object index would hand a reader built from one
        # directory a mode name that only exists in another.
        self._readers: Dict[Path, object] = {}
        self._order: List[Path] = []
        self.failures: Dict[str, str] = {}

    def __len__(self) -> int:
        return len(self.items)

    def categories(self) -> List[str]:
        """Category per item, for the per-category metric breakdown."""
        return [self.catalog.objects[index].category or "(uncategorised)"
                for index, _mode in self.items]

    def sampling_weights(self) -> Optional[List[float]]:
        """
        Per-item weights for the balanced sampler, aligned with ``self.items``.

        Computed from the item list rather than from the catalogue, because
        ``modes_per_scene`` and ``limit_*`` both trim it -- and a weight vector
        that is merely the right *length* while being misaligned would reweight
        the wrong samples and look like it worked.
        """
        from .data.catalog import item_weights

        object_ids = [index for index, _mode in self.items]
        categories = [self.catalog.objects[index].category for index in object_ids]
        return item_weights(categories, object_ids, self.config.balance,
                            self.config.balance_temperature)

    def _reader(self, directory: Path):
        from .data.scene import SceneReader

        if directory not in self._readers:
            if len(self._order) >= self.cache_size:
                self._readers.pop(self._order.pop(0), None)
            self._readers[directory] = SceneReader(directory)
            self._order.append(directory)
        return self._readers[directory]

    def key(self, i: int) -> str:
        """``<object key>/<mode>`` -- the name every log, tally and script uses."""
        scene_index, mode = self.items[i]
        return f"{self.catalog.objects[scene_index].key}/{mode}"

    def index_of(self, key: str) -> Optional[int]:
        """The item whose :meth:`key` is ``key``, or ``None``."""
        for i in range(len(self.items)):
            if self.key(i) == key:
                return i
        return None

    def location(self, i: int) -> str:
        """
        Where item ``i`` sits in the data directory, as the Visualizer's
        predictions folder mirrors it: ``<subset>/<category>/<object>/<mode>``
        -- ``everyday_compressed/Bottle/<id>/fractured_3``,
        ``artifact_compressed/<id>/fractured_3`` -- without the archive's
        doubled subset folder or, in a volume-constrained copy, the base subset
        nested inside it (``volume_constrained-everyday_compressed/Bowl/...``).
        """
        scene_index, mode = self.items[i]
        entry = self.catalog.objects[scene_index]
        directory = Path(self._directories[(scene_index, mode)])
        try:
            top = directory.resolve().relative_to(Path(self.config.root).resolve()).parts[0]
        except (ValueError, IndexError):
            top = entry.subset
        category = [part for part in (entry.category or "").replace("\\", "/").split("/")
                    if part and not part.endswith("_compressed")]
        return "/".join([top, *category, entry.name, mode])

    def _mode(self, i: int):
        """Item ``i``'s fracture mode as loaded, the last one kept -- the
        fragments and the true break are read from the same load."""
        if self._last_mode is not None and self._last_mode[0] == i:
            return self._last_mode[1]
        scene_index, mode = self.items[i]
        result = self._reader(self._directories[(scene_index, mode)]).load_mode(mode)
        self._last_mode = (i, result)
        return result

    def meshes(self, i: int) -> list:
        """Item ``i``'s fragments as loaded, in the ASSEMBLED frame (trimesh)."""
        return self._mode(i).fragments

    def breaks(self, i: int, meshes) -> list:
        """
        Per fragment of item ``i`` as loaded (``meshes``), its true break: the
        vertices the converted dataset marks (:data:`reassembly.data.scene.
        BREAK_FILE`), else -- Breaking Bad -- those it shares with another
        fragment (:func:`~reassembly.mesh.fracture.fracture_vertex_masks`).
        """
        from .mesh.fracture import fracture_vertex_masks

        scene_index, mode = self.items[i]
        marked = self._reader(self._directories[(scene_index, mode)]).break_masks(self._mode(i))
        return marked if marked is not None else fracture_vertex_masks(meshes)

    def labels(self, meshes, truth=None) -> list:
        """
        Per-fragment boolean fracture masks, by ``config.label_method``;
        ``marked`` returns ``truth``, the true break of these pieces
        (:meth:`breaks`, carried over to them when remeshed), which it needs.
        """
        from .mesh.fracture import fracture_face_mask, fracture_vertex_masks

        config = self.config
        if config.label_method == "coincidence":
            return fracture_vertex_masks(meshes)
        if config.label_method == "marked":
            if truth is None:
                raise ValueError("label_method marked labels a scene by its true break: "
                                 "pass it (BreakingBadScenes.breaks)")
            return [np.asarray(mask, dtype=bool) for mask in truth]
        masks = []
        for mesh in meshes:
            v, f = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces)
            labelled = fracture_face_mask(
                v, f, sharp_threshold=config.sharp_threshold,
                min_faces=config.min_fracture_faces,
            ).face_mask
            mask = np.zeros(len(v), bool)
            if labelled.any():
                mask[np.unique(f[labelled])] = True
            masks.append(mask)
        return masks

    def clusters(self, meshes) -> Optional[np.ndarray]:
        """Coincidence clusters for the embedding loss, or ``None`` when off."""
        from .mesh.correspondence import compute_scene_correspondence

        if not self.config.supervise_embedding:
            return None
        # Coincidence clusters are defined in the ASSEMBLED frame. Computed
        # here, before any perturbation -- afterwards nothing coincides and the
        # labels come back empty while looking like a result.
        per_fragment, _ = compute_scene_correspondence(meshes)
        return np.concatenate(per_fragment) if per_fragment else None

    def contact(self, meshes) -> Optional[np.ndarray]:
        """
        Per vertex, whether a vertex of another piece lies within
        ``contact_radius`` -- the anchors of the distance-based embedding term
        -- in the ASSEMBLED frame, like the clusters; ``None`` unless that term
        is on. For a remeshed scene, ``meshes`` are the pieces before the
        opening and the jitter (:meth:`_remeshed`).
        """
        from .mesh.correspondence import contact_vertices

        config = self.config
        if not (config.supervise_embedding and config.contact_radius > 0):
            return None
        masks = contact_vertices([np.asarray(m.vertices, dtype=np.float64) for m in meshes],
                                 config.contact_radius)
        return np.concatenate(masks) if masks else None

    def build(self, i: int, *, rotations=None, seed=None, perturb=None, share=None):
        """
        Item ``i`` as the loop sees it, with the perturbation overridable:
        ``rotations`` (per fragment) or ``seed`` replace the item's own stable
        draw, ``perturb`` overrides ``config.perturb_on_device``. The scripts
        use this to rebuild exactly what training saw, or a chosen variant.
        ``share`` is the one the training sampler dealt this item
        (:meth:`_decisions`); without it the scene draws its own.
        """
        from .data.features import build_scene

        config = self.config
        scene_index, _mode = self.items[i]
        key = self.key(i)
        meshes = self.meshes(i)
        if len(meshes) < MIN_FRAGMENTS:
            # A single-fragment mode has no cross-fragment structure and no
            # relative pose to learn from. Returned as a named Skipped rather
            # than None, so the loop can tally which items keep failing.
            return Skipped(key, f"{len(meshes)} fragment(s)")
        if config.max_fragments is not None and len(meshes) > config.max_fragments:
            # The catalogue has already dropped these by their label count,
            # which the loaded count can only be below -- so this holds for a
            # pattern whose label file could not be read there. --min_fragments
            # has no such check: a pattern counted in range can load fewer
            # pieces (the empty labels are dropped), and skipping it here would
            # leave it out of both 2-20 and 21+.
            return Skipped(key, f"{len(meshes)} fragments, above --max_fragments "
                                f"{config.max_fragments}")

        vertices = [np.asarray(m.vertices, dtype=np.float64) for m in meshes]
        faces = [np.asarray(m.faces) for m in meshes]
        if not all(np.isfinite(v).all() for v in vertices):
            # A non-finite coordinate cannot be repaired the way a degenerate
            # normal can -- there is no right value to put there -- and it would
            # reach every feature through the centroid and the scale. Named, so
            # a scene that does this every epoch shows up as the same name.
            return Skipped(key, "non-finite vertex coordinates")

        draw = stable_seed(key, self.epoch_seed, config.seed) if seed is None else seed
        stored, stored_vertices, stored_faces = meshes, vertices, faces
        closed = surface = meshes
        points = None
        changed = False
        # The true break of the pieces as stored, where something reads it.
        truth = stored_truth = self.breaks(i, meshes) if self.wants_truth else None
        if self.remesh is not None:
            # Labelled before the jitter: the dihedral test reads the noise as
            # fracture (data/remesh.py). The positives are where the vertices
            # were before the opening and the jitter, so the two sides of an
            # opened break stay each other's. The model reads the moved pieces.
            changed = any(self._decisions(key, share))
            closed, surface, meshes = self._remeshed(key, vertices, faces, share)
            vertices = [m.vertices for m in meshes]
            faces = [m.faces for m in meshes]
            if config.supervise_embedding and config.contact_radius > 0:
                points = np.concatenate([m.vertices for m in closed])
            if truth is not None and changed:
                from .data.remesh import carry_masks

                truth = carry_masks(stored_vertices, truth, [m.vertices for m in closed])
        if rotations is None:
            # Drawn here rather than inside build_scene -- the same numbers, as
            # the draw is the generator's first -- so the stored view below
            # can be tumbled exactly as the scene is.
            from .data.transforms import random_rotations

            rotations = random_rotations(len(vertices), np.random.default_rng(draw))
        category = self.catalog.objects[scene_index].category or "(uncategorised)"
        perturb = (not config.perturb_on_device) if perturb is None else perturb
        sample = build_scene(
            vertices, faces, self.labels(surface, truth),
            category=category,
            rotations=rotations,
            rng=np.random.default_rng(draw),
            normalize_mode=config.normalize_mode,
            token_mode=config.token_mode,
            token_metric=config.token_metric,
            tokens_per_scene=config.tokens_per_scene,
            max_tokens_per_fragment=None,
            cluster=self.clusters(meshes),
            key=key,
            perturb=perturb,
            contact=self.contact(closed),
            contact_points=points,
            breaks=None if truth is None else np.concatenate(truth),
            # A network with a fracture head picks its own tokens.
            select_tokens=not self.segmenting,
        )
        if changed and config.w_consistency > 0 and self.split == "train":
            sample = sample._replace(**self._stored_view(
                stored, stored_vertices, stored_faces, closed, rotations, draw, key,
                category, perturb, truth=stored_truth))
        return sample

    def _stored_view(self, stored, vertices, faces, closed, rotations, draw, key, category,
                     perturb, truth) -> dict:
        """
        The consistency term's view (:class:`~reassembly.data.features.SceneSample`
        ``view`` and ``view_index``): the scene as stored, tumbled as the scene
        is, and per vertex of the scene the stored vertex it came from -- the
        nearest, to where it was before anything moved it (``closed``).
        """
        from scipy.spatial import cKDTree

        from .data.features import build_scene

        config = self.config
        view = build_scene(
            vertices, faces, self.labels(stored, truth), category=category,
            rotations=rotations, rng=np.random.default_rng(draw),
            normalize_mode=config.normalize_mode, token_mode=config.token_mode,
            token_metric=config.token_metric, tokens_per_scene=config.tokens_per_scene,
            max_tokens_per_fragment=None, key=key, perturb=perturb,
            select_tokens=not self.segmenting)
        offsets = np.cumsum([0] + [len(v) for v in vertices])
        index = [cKDTree(np.asarray(v, dtype=np.float64)).query(
                     np.asarray(m.vertices, dtype=np.float64))[1] + offset
                 if len(v) else np.full(len(m.vertices), -1, np.int64)
                 for v, m, offset in zip(vertices, closed, offsets[:-1])]
        return dict(view=view, view_index=np.concatenate(index).astype(np.int64))

    def _decisions(self, key: str, share: Optional[float] = None) -> Tuple[bool, bool]:
        """
        Whether this epoch remeshes the scene ``key`` and whether it perturbs its
        breaks: one number in [0, 1) against ``remesh_probability`` and
        ``augment_probability``. In training it is the ``share`` the sampler
        dealt the scene (:class:`~reassembly.data.sampling.DealtShares`), so
        that every optimizer step holds an exact number of each -- with both
        at 0.625, 80 of 128 remeshed and perturbed and 48 as stored. Without
        one, one draw per scene and epoch from its own stream, so the
        remeshing draws what it always has. Both, whenever the shares are 1.
        """
        spec = self.remesh
        if spec.remesh_probability >= 1.0 and spec.augment_probability >= 1.0:
            return True, True
        u = share
        if u is None:
            u = np.random.default_rng(stable_seed(key, self.epoch_seed, self.config.seed,
                                                  "augment")).uniform()
        return bool(u < spec.remesh_probability), bool(u < spec.augment_probability)

    @property
    def deals_shares(self) -> bool:
        """Whether the training sampler should deal each scene its share
        (:meth:`_decisions`): only when some scenes are left as stored or
        unperturbed."""
        return (self.split == "train" and self.remesh is not None
                and min(self.remesh.remesh_probability, self.remesh.augment_probability) < 1.0)

    def __getitem__(self, i):
        if isinstance(i, tuple):           # (index, share), from DealtShares
            i, share = i
            return self.build(int(i), share=float(share))
        return self.build(i)

    def _remeshed(self, key: str, vertices, faces, share: Optional[float] = None) -> tuple:
        """
        The pieces remeshed by ``self.remesh``, from their own stream -- so
        the perturbation and the tokens draw what they would have -- and per
        epoch like them: every epoch remeshes a training scene afresh, and
        one epoch the same way every time it is asked. ``(closed, surface,
        moved)``, all with the same faces: the remeshed pieces, where the
        positives are found; after the opening, wear and bend, which the
        fracture labels are computed on; and after the ripple and the jitter,
        what the model reads (:func:`reassembly.data.remesh.remesh_scene`). A
        scene this epoch leaves alone (:meth:`_decisions`) comes back as
        stored, three times.
        """
        from .data.remesh import remesh_scene

        rng = np.random.default_rng(stable_seed(key, self.epoch_seed, self.config.seed,
                                                "remesh"))
        remesh, perturb = self._decisions(key, share)
        closed, surface, moved, faces = remesh_scene(vertices, faces, rng, self.remesh,
                                                     remesh=remesh, perturb=perturb)
        return tuple([_Mesh(v, f) for v, f in zip(stage, faces)]
                     for stage in (closed, surface, moved))

    def pieces(self, i: int) -> list:
        """
        Item ``i``'s fragments as :meth:`build` gives them to the model, in
        the ASSEMBLED frame: remeshed when this dataset remeshes, else
        :meth:`meshes`. What a dump of the scene has to hold.
        """
        meshes = self.meshes(i)
        if self.remesh is None or len(meshes) < MIN_FRAGMENTS:
            return meshes
        vertices = [np.asarray(m.vertices, dtype=np.float64) for m in meshes]
        if not all(np.isfinite(v).all() for v in vertices):
            return meshes
        return self._remeshed(self.key(i), vertices, [np.asarray(m.faces) for m in meshes])[2]


def stable_seed(*parts) -> int:
    """
    A seed that is the same in every process, every session and every Python.

    The scene seed used to be ``hash((key, epoch))``. Python salts ``str``
    hashes per *interpreter* (``PYTHONHASHSEED``), so the same scene drew a
    different perturbation and different tokens in every session and in every
    spawned GPU process -- including the validation set, whose rotations are
    meant to stay fixed so that the numbers before and after a resume measure
    the same thing. Within one session it looked stable, which is why it went
    unnoticed. A cryptographic digest has no salt.
    """
    import hashlib

    text = "\x1f".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "little")


class Skipped(NamedTuple):
    """A sample the dataset could not build, carrying why."""
    key: str
    reason: str


class _Mesh(NamedTuple):
    """A remeshed piece, as the labelling reads a loaded one."""
    vertices: np.ndarray
    faces: np.ndarray


def _assert_splits_disjoint(catalog, config: Config, official: Dict) -> None:
    """
    Refuse to build a dataset whose train and val splits share a shape.

    An object in both makes validation partly a memorisation test, and the
    resulting number is *better* than the honest one -- so it never looks like
    an error, it looks like success. Checked here rather than only in preflight
    because a preflight is easy to skip and this must not be skippable.

    Applies to ``split_by="object"`` only. Under ``split_by="fracture"`` the
    splits share every shape *by construction*, and that is the question being
    asked -- so the equivalent guarantee there is that no break PATTERN is
    shared, which :func:`~reassembly.data.catalog.partition_modes` gives by
    partitioning a shuffled list rather than by hashing each mode.
    """
    from .data.catalog import split_catalog

    keys = {
        name: {entry.key for entry in split_catalog(
            catalog, name, split_by="object", official=official,
            val_frac=config.val_frac, test_frac=config.test_frac,
            seed=config.split_seed).objects}
        for name in ("train", "val", "test")
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = keys[a] & keys[b]
        if shared:
            listed = ", ".join(sorted(shared)[:5])
            raise ValueError(
                f"{len(shared)} object(s) appear in both the {a} and {b} splits "
                f"-- validation would be measuring memorisation. First few: "
                f"{listed}. This usually means the split files list "
                f"<category>/<object> while matching used the object name "
                f"alone; check reassembly.data.paths.split_key."
            )


def _collate_samples(samples, pairs: bool = False):
    """
    Separate the unusable samples from the real ones, and pass the *names* of
    what was dropped through to the loop.

    Dropping a bad sample is not neutral. If the same items fail every epoch
    they are effectively removed from the dataset, and a per-batch counter
    hides that entirely: a batch of four where one item is unusable still
    collates fine and reports nothing. So the reasons travel with the batch and
    the loop tallies them by name.
    """
    from .data.features import collate

    kept = [s for s in samples if not isinstance(s, Skipped)]
    dropped = [s for s in samples if isinstance(s, Skipped)]
    # No pair lists by default: they are ~90% of a batch's bytes and are built
    # on the device in `_forward` instead (`data.features.complete_batch`).
    # `pairs=True` builds them here -- right when training on the CPU, where
    # the loader's worker processes are the parallel part.
    return (collate(kept, pairs=pairs) if kept else None), dropped


# ==========================================================================
# Schedule
# ==========================================================================


def learning_rate(step: int, total: int, config: Config) -> float:
    """
    Linear warmup, then cosine decay to the floor (``lr_schedule="cosine"``) or
    a constant rate (``"constant"``) -- a pure function of the step.

    Deliberately not ``CosineAnnealingLR``. That object is *periodic*: past
    ``T_max`` the rate climbs back toward its base, which turns a mis-set epoch
    count into a silent late-training rate increase. Its ``T_max`` also lives
    inside its own state dict, so changing ``--epochs`` on resume may not change
    the schedule. A function of ``(step, total)`` has neither problem, and
    resuming is exact because the step count is what is checkpointed.
    """
    total = max(int(total), 1)
    warmup = max(int(total * config.warmup_fraction), 1)
    floor = config.lr * config.min_lr_fraction
    if step < warmup:
        return config.lr * (step + 1) / warmup
    if config.lr_schedule == "constant":
        return config.lr
    progress = min((step - warmup) / max(total - warmup, 1), 1.0)
    return floor + 0.5 * (config.lr - floor) * (1.0 + math.cos(math.pi * progress))


# ==========================================================================
# Progress bar
# ==========================================================================


class Progress:
    """
    A dependency-free progress bar that behaves in a notebook.

    ``tqdm`` is not assumed: Kaggle has it, a bare container may not, and a
    training run should not fail on a cosmetic import. When stdout is not a
    terminal -- which is the case for a captured notebook cell -- carriage
    returns produce one enormous line, so it prints a fresh line periodically
    instead.
    """

    def __init__(self, total: int, prefix: str = "", width: int = 28,
                 enabled: bool = True):
        self.total = max(int(total), 1)
        self.prefix = prefix
        self.width = width
        self.enabled = enabled
        self.tty = sys.stdout.isatty()
        self.start = time.time()
        self.n = 0
        self._last = 0.0

    def update(self, n: int = 1, suffix: str = "") -> None:
        self.n += n
        if not self.enabled:
            return
        now = time.time()
        done = self.n >= self.total
        if not done and now - self._last < 0.25:
            return
        self._last = now
        frac = min(self.n / self.total, 1.0)
        filled = int(self.width * frac)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = now - self.start
        rate = self.n / elapsed if elapsed > 0 else 0.0
        eta = (self.total - self.n) / rate if rate > 0 else 0.0
        line = (f"{self.prefix} [{bar}] {self.n}/{self.total} "
                f"{100 * frac:5.1f}%  {rate:5.2f} it/s  eta {_hms(eta)}  {suffix}")
        if self.tty:
            sys.stdout.write("\r" + line[:200].ljust(120))
        else:
            # One line every 5% in a notebook, so the cell stays readable.
            if done or int(frac * 20) > int((self.n - n) / self.total * 20):
                sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def close(self) -> None:
        if self.enabled and self.tty:
            sys.stdout.write("\n")
            sys.stdout.flush()


def _hms(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


# ==========================================================================
# One pass
# ==========================================================================


def _to_device(batch, device):
    import torch

    moved = {}
    for name, value in batch._asdict().items():
        if torch.is_tensor(value):
            moved[name] = value.to(device, non_blocking=True)
        elif isinstance(value, type(batch)):
            moved[name] = _to_device(value, device)      # the stored view
        else:
            moved[name] = value
    return type(batch)(**moved)


def run_model(model, batch, config: Config, token_mask=None):
    """
    The network on a completed batch (:func:`reassembly.data.features.
    complete_batch`), exactly as :func:`_forward` runs it -- one place, so
    ``probe_val.py`` cannot drift from training. ``token_mask``: with a
    fracture head, the vertices to pick the tokens among instead of the
    predicted break (the true break: teacher forcing, or the oracle).
    """
    return model(
        batch.node_features, batch.edge_index, batch.edge_attr,
        batch.vertex_fragment, batch.num_fragments,
        log_scale=batch.log_scale, token_index=batch.token_index,
        token_query=batch.token_query, token_key=batch.token_key,
        fragment_scene=batch.fragment_scene, num_scenes=batch.num_scenes,
        token_mask=token_mask, tokens_per_scene=config.tokens_per_scene,
        threshold=config.segment_threshold,
    )


def segments(model) -> bool:
    """Whether ``model`` has a fracture head (a ``segment`` layer)."""
    return bool(getattr(model, "segments", False))


def predicted_batch(batch, prediction, config: Config):
    """
    ``batch`` as stage two should read it, given the network's ``prediction``:
    with a fracture head, the vertices it predicts on a break replace the
    labels as the fracture mask -- the vertices the matching may use -- and its
    tokens replace the batch's; under ``--label_method marked`` (the oracle)
    the mask stays the true break. Without a head, ``batch`` itself.
    """
    import torch

    if prediction.fracture_logit is None:
        return batch
    changes = dict(token_index=prediction.token_index, token_query=None, token_key=None)
    if config.label_method != "marked":
        changes["fracture"] = (torch.sigmoid(prediction.fracture_logit.detach())
                               > config.segment_threshold)
    from .data.features import pair_on_device

    return pair_on_device(batch._replace(**changes))


def _forward(model, batch, criterion, config, keep=None, score=None, drop=0.0):
    """
    One forward pass, the training loss, and -- when ``score`` -- the four
    geometric scores of the rotations stage two fits from it.

    Returns ``(loss, report, R)``. ``loss`` is the one trained term, the
    contrastive embedding term (``nn/losses.py``); with no coincidence cluster
    in the batch -- with ``contact_radius``, no vertex in contact -- it is a
    constant 0 with no gradient. ``R`` is the
    ``(F, 3, 3)`` rotations fitted from the embedding matches
    (:func:`reassembly.assembly.rotation.match_batch`) -- each scene's root at
    the identity, as the method has them, before the anchor protocol aligns
    them -- or ``None`` without ``score``.

    ``score`` is ``None`` by default: on in eval mode, and in training mode
    only with ``config.score_train`` -- matching every training scene is not
    free. The scores are computed under ``no_grad`` from rotations that carry
    no gradient, so nothing they say reaches the weights: they are the four
    terms the head was once trained on, now measuring stage two. Under the
    anchor protocol (``nn/anchor.py``) each scene's largest fragment is set to
    its true pose and left out of them, as it is out of every metric.

    ``keep``, a dict, receives the completed batch, the prediction, the
    matched rotations (``"matched"``, a
    :class:`~reassembly.assembly.rotation.MatchedRotations`) and each score
    per fragment (``"fragments"``) -- for evaluation, which assembles from
    them and breaks them down by category. ``drop`` leaves that share of the
    break vertices out of the matching (``--evaluate --drop``).

    With a fracture head (a ``segment`` layer) the network picks its own
    tokens: among the true break in ``segment_teacher`` of the training
    batches and under ``--label_method marked`` (the oracle), among its own
    prediction otherwise; and stage two matches the vertices it predicts
    (:func:`predicted_batch`), which is the batch ``keep`` receives. The head's
    term and the consistency term are added to the loss (:func:`_extra_terms`).
    """
    import torch

    from .assembly.rotation import match_batch
    from .data.features import clustered_vertices, complete_batch
    from .nn.anchor import anchor_alignment, scored_count
    from .nn.model import apply_rotation

    batch = complete_batch(batch)
    token_mask = None
    if segments(model):
        if config.label_method == "marked" and batch.fracture is not None:
            token_mask = batch.fracture              # the oracle: the true break
        elif (model.training and batch.breaks is not None and config.segment_teacher > 0
              and random.random() < config.segment_teacher):
            token_mask = batch.breaks                # teacher forcing
    prediction = run_model(model, batch, config, token_mask=token_mask)
    # What the network was trained to predict, before the batch takes its picks.
    truth = batch.breaks
    known = (None if batch.breaks_known is None
             else batch.breaks_known[batch.fragment_scene[batch.vertex_fragment]])
    labels = batch.fracture
    batch = predicted_batch(batch, prediction, config)
    if keep is not None:
        keep["batch"], keep["prediction"] = batch, prediction
    if score is None:
        score = (not model.training) or config.score_train

    embeddings = cluster = None
    clusters = 0
    near = {}
    if config.contact_radius > 0:
        # Positives by distance (`proximity_loss`): the anchors are the
        # vertices with another piece's vertex within the radius, compared in
        # the assembled pose, in world units.
        if batch.contact is not None and bool(batch.contact.any()):
            chosen = batch.contact
            fragment = batch.vertex_fragment[chosen]
            embeddings = prediction.vertex_embedding[chosen]
            # Where they were before a remeshed scene's opening and jitter
            # (`contact_points`), else where the model's vertices are.
            where = (batch.contact_points[chosen] if batch.contact_points is not None
                     else batch.target_vertices[chosen] * batch.unit[fragment, None]
                     + batch.centroid[fragment])
            near = dict(positions=where, groups=fragment, scenes=batch.fragment_scene[fragment])
    elif batch.num_clusters:
        chosen, renumbered, clusters = clustered_vertices(batch.cluster)
        if clusters:
            embeddings, cluster = prediction.vertex_embedding[chosen], renumbered
            near = dict(scenes=batch.fragment_scene[batch.vertex_fragment[chosen]])
    if embeddings is not None:
        # The term is computed scene by scene (`nn/losses.py`), each scene's
        # mean weighted by its scored fragments -- the weight a pass of that
        # scene alone gets in the step -- so `--micro_batch_scenes` changes the
        # memory a step takes, not what it trains.
        near["scene_weights"] = scene_weights(batch)

    R = compared = scored = None
    scored_inputs = {}
    if score:
        with torch.no_grad():
            matched = match_batch(batch, prediction.vertex_embedding.detach(),
                                  seed=config.seed, drop=drop,
                                  cosine=config.match_metric == "cosine")
            R = matched.rotation
            if keep is not None:
                keep["matched"] = matched
            fragment = batch.vertex_fragment
            edge_fragment = fragment[batch.edge_index[0]]
            compared, scored = anchor_alignment(batch, R)
            scored_inputs = dict(
                vertices=apply_rotation(batch.node_features[:, 0, :], compared, fragment),
                target_vertices=batch.target_vertices, vertex_batch=fragment,
                normals=apply_rotation(batch.node_features[:, 1, :], compared, fragment),
                target_normals=batch.target_normals,
                # (E, C, 3) rotated per edge; the loss slices out the two normals.
                face_normals=torch.einsum("eij,ekj->eki", compared[edge_fragment],
                                          batch.edge_attr),
                target_face_normals=batch.target_edge_normals, edge_batch=edge_fragment)

    total, report, fragments = criterion(
        compared, batch.target_rotation if score else None,
        **scored_inputs,
        embeddings=embeddings, cluster=cluster, num_clusters=clusters, **near,
        keep=scored, return_fragments=True,
    )
    total = _extra_terms(model, batch, prediction, config, total, report, truth, known,
                         labels, token_mask, weight=max(scored_count(batch), 1))
    if keep is not None:
        keep["fragments"] = fragments
    if score:
        # Diagnostics ride along in `report`, which the epoch loop averages
        # weighted by the fragments the scores count, and writes into the
        # history. Over the same fragments, in the same frame, as the rotation
        # score; validation replaces them with the anchor protocol's own
        # (`_summarise_tally`).
        with torch.no_grad():
            from .evaluation.metrics import swing_twist_error

            tilt, twist = swing_twist_error(compared, batch.target_rotation,
                                            axis=config.symmetry_axis)
            tilt, twist = tilt[scored], twist[scored]
            report["tilt_deg"] = float(tilt.mean()) if tilt.numel() else 0.0
            report["twist_deg"] = float(twist.mean()) if twist.numel() else 0.0
    return total, report, R


def _extra_terms(model, batch, prediction, config, total, report, truth, known, labels,
                 token_mask, weight):
    """
    The fracture head's term and the consistency term, added to ``total`` and
    entered in ``report``; returns the new total.

    The head is also scored against the true break wherever a scene knows it
    -- and so are the labels it replaces, for comparison: ``seg_hit``,
    ``seg_chosen``, ``seg_marked`` (and ``dihedral_hit``, ``dihedral_chosen``)
    are counts divided by the batch's ``weight``, which the epoch sums back
    into counts, so precision and recall come out exact over the epoch
    (:func:`_summarise_tally`).
    """
    import torch

    from .nn.context import segment_loss

    if prediction.fracture_logit is not None and truth is not None and known is not None \
            and bool(known.any()):
        term = segment_loss(prediction.fracture_logit, truth, batch.vertex_fragment,
                            batch.num_fragments, gamma=config.segment_gamma, keep=known)
        total = total + config.w_segment * term
        report["segment"] = float(term.detach())
        with torch.no_grad():
            predicted = torch.sigmoid(prediction.fracture_logit) > config.segment_threshold
            target = truth.bool() & known
            report["seg_hit"] = float((predicted & target).sum()) / weight
            report["seg_chosen"] = float((predicted & known).sum()) / weight
            report["seg_marked"] = float(target.sum()) / weight
            if labels is not None and config.label_method == "dihedral":
                report["dihedral_hit"] = float((labels & target).sum()) / weight
                report["dihedral_chosen"] = float((labels & known).sum()) / weight
    if (model.training and config.w_consistency > 0 and batch.view is not None
            and batch.view_index is not None):
        from .nn.losses import consistency_loss

        with torch.no_grad():
            # The stored scene picks its own tokens, from its own prediction.
            seen = run_model(model, batch.view, config)
        index = batch.view_index
        if truth is not None:
            # On the break, where the matches are made.
            index = torch.where(truth.bool(), index, torch.full_like(index, -1))
        term = consistency_loss(prediction.vertex_embedding, seen.vertex_embedding, index)
        total = total + config.w_consistency * term
        report["consistency"] = float(term.detach())
    report["total"] = float(total.detach())
    return total


def scene_weights(batch):
    """
    ``(S,)`` each scene's scored fragments -- its fragments less its anchor,
    :func:`reassembly.nn.anchor.scored_count` scene by scene: the weight a
    pass of that scene alone carries in the step.
    """
    import torch

    counts = torch.bincount(batch.fragment_scene, minlength=int(batch.num_scenes))
    return (counts - 1).clamp(min=0).to(torch.float32)


def _loss_fragments(batch, config) -> int:
    """
    One batch's weight in the step and in the epoch's averages: its fragments
    less one per scene, the anchor, which the scores leave out. The step
    divides the summed gradient by the total of these -- the weighting nrhl and
    W10 were trained with.
    """
    from .nn.anchor import scored_count

    return scored_count(batch)


def _metrics(predicted, target,
             categories: Optional[Sequence[str]] = None,
             axis: Optional[str] = None,
             extra: Optional[Dict] = None) -> Dict[str, float]:
    """
    Geodesic (primary) and Euler RMSE (GARF comparability), plus accuracy --
    and with ``axis``, the tilt/twist split about it.

    ``categories`` adds a per-category breakdown under the ``by_category`` key:
    per category the fragments, the mean and median geodesic, acc@5/10/30, the
    Euler RMSE, and the mean of each ``extra`` -- ``(F,)`` values aligned with
    ``predicted`` (the share the matching reached, the position, normal and
    face scores). It is the honest counterpart to the balanced sampler:
    balancing changes what the model is *shown*, and this shows what it then
    *does*, on a validation set that is never reweighted. Without it,
    "validation improved" cannot be told apart from "validation is now
    dominated by different categories", and the second is what a sampler
    change produces for free.
    """
    import torch

    from .nn.losses import euler_rmse, geodesic_angle

    angle = torch.rad2deg(geodesic_angle(predicted, target))
    out = {
        "geodesic_deg": float(angle.mean()),
        "geodesic_median_deg": float(angle.median()),
        "euler_rmse_deg": float(euler_rmse(predicted, target)),
    }
    for threshold in (5.0, 10.0, 30.0):
        out[f"acc@{threshold:g}deg"] = float((angle < threshold).float().mean())
    if axis is not None:
        from .evaluation.metrics import swing_twist_error

        tilt, twist = swing_twist_error(predicted, target, axis=axis)
        out["tilt_deg"], out["twist_deg"] = float(tilt.mean()), float(twist.mean())

    extra = {name: values for name, values in (extra or {}).items()
             if values is not None and values.numel() == angle.numel()}
    if categories and len(categories) == angle.numel():
        labels = np.asarray(list(categories), dtype=object)
        rows = {}
        for name in dict.fromkeys(categories):
            mask = torch.as_tensor(labels == name, device=angle.device)
            values = angle[mask]
            row = {"geodesic_deg": float(values.mean()),
                   "geodesic_median_deg": float(values.median()),
                   "fragments": int(mask.sum())}
            for threshold in (5.0, 10.0, 30.0):
                row[f"acc@{threshold:g}deg"] = float((values < threshold).float().mean())
            row["euler_rmse_deg"] = float(euler_rmse(predicted[mask], target[mask]))
            for key, column in extra.items():
                row[key] = float(column[mask.to(column.device)].double().mean())
            rows[name] = row
        # Worst first, as every table of them is read.
        out["by_category"] = dict(sorted(rows.items(), key=lambda kv: -kv[1]["geodesic_deg"]))
    elif categories:
        # Length mismatch means the labels and the angles came from different
        # things, and a breakdown built on that is worse than none: it looks
        # right and attributes every number to the wrong category.
        out["by_category"] = {}
    return out


def run_epoch(model, loader, criterion, config, *, optimizer=None, scaler=None,
              device="cpu", step=0, total_steps=1, label="train",
              show_progress=True, deadline=None, stop_signal=None,
              on_checkpoint=None, distributed=False, on_prediction=None, inputs=None,
              drop=0.0):
    """
    One pass over ``loader``. Training when ``optimizer`` is given, else eval.

    Returns ``(summary, step, stopped)``. ``summary`` carries every loss term
    separately as well as the total, because the terms have very different
    natural scales and the only way to learn the balance is to watch them move.

    How a step is built -- the same on one GPU or several
    ------------------------------------------------------
    Every batch is one *micro-batch*. Its gradient is computed on its own, with
    the gradient accumulated so far set aside (:func:`_train_micro_batch`), and
    merged in only if it came out usable. So anything can happen to one batch
    -- too many vertices, a non-finite loss or gradient, an out-of-memory error
    even after a retry with gradient checkpointing -- and it is simply absent
    from the step, while every other batch's contribution stands.

    Every ``accumulate`` batches, by *position* rather than by success, the step
    is finished (:func:`_finish_step`): the fragments that contributed are
    counted across every GPU, the summed gradient is all-reduced, divided by
    that count, clipped and applied. Because the step boundary depends only on
    the batch position, every GPU reaches every boundary -- whatever each one
    skipped -- and that is the only place the GPUs wait for each other. A
    trailing group cut short by the end of the loader is stepped rather than
    carried into the next epoch.

    Stopping (the time budget, or a SIGTERM) is voted at the same boundaries,
    so the GPUs stop together at one step instead of one leaving the others
    blocked in a collective.

    ``distributed=True`` requires a running process group; the summary is then
    gathered from every GPU, so it describes the whole epoch rather than one
    GPU's share of it.

    In eval mode every batch is scored: its rotations are fitted from the
    embedding matches (:func:`_forward`), and the metrics -- geodesic error,
    accuracy, the share the matching reached, all broken down by category --
    are computed from them. ``on_prediction(batch, prediction, shown=None,
    matched=None)`` is called for every batch that was scored, with the
    matched rotations -- :func:`evaluate` uses it to assemble.

    ``inputs(batch) -> batch``, eval mode only, is what the model is shown in
    place of the batch -- :func:`evaluate`'s ``jitter``. The loss and metrics
    are then the shown batch's, and ``on_prediction`` receives the batch as
    loaded (completed), the prediction, and the batch shown. ``drop`` (eval
    mode) leaves that share of the break vertices out of the matching.
    """
    import torch

    from . import distributed as dist

    training = optimizer is not None
    model.train(training)
    parameters = [p for p in model.parameters() if p.requires_grad]
    world_rank = dist.rank() if distributed else 0
    prefix = f"[gpu{world_rank}] " if distributed else ""

    tally = _new_tally()
    # Fragments this GPU has contributed since the last optimizer step, and
    # how many batch positions that group has used.
    pending = 0.0
    in_group = 0
    bar = Progress(len(loader), prefix=f"  {label:5s}", enabled=show_progress)
    stopped = False

    interval = max(config.checkpoint_every_minutes, 0.0) * 60.0
    next_save = time.time() + interval if (training and on_checkpoint and interval) else None

    def want_stop() -> bool:
        if stop_signal is not None and stop_signal.triggered:
            return True
        return deadline is not None and time.time() > deadline

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for index, (batch, unusable) in enumerate(loader):
            tally["attempted"] += 1
            for item in unusable:
                tally["dropped"][item.key] = item.reason
                _note_failure(tally, item.key, item.reason)

            if training:
                # Position-based, like everything that decides a step: the
                # rate must be the same on every GPU, whatever each skipped.
                rate = learning_rate(step, total_steps, config)
                for group in optimizer.param_groups:
                    group["lr"] = rate

            report = None
            if batch is None or batch.num_fragments == 0:
                tally["skipped"] += 1
            else:
                _note_repairs(tally, batch)
                batch = _to_device(batch, device)
                vertices = int(batch.vertex_fragment.numel())
                names = _batch_name(batch, index)
                if config.max_vertices_per_batch and vertices > config.max_vertices_per_batch:
                    # Decided before the forward. It no longer has to be decided
                    # identically on every GPU -- nothing here waits on another
                    # GPU -- but attempting a batch known not to fit costs a
                    # forward and an allocator flush for nothing.
                    reason = (f"{vertices:,} vertices over the "
                              f"{config.max_vertices_per_batch:,} limit, "
                              f"{batch.num_fragments} fragments")
                    tally["oom"] += 1
                    tally["skipped"] += 1
                    tally["dropped"][f"toobig:{names}"] = reason
                    _note_batch_failure(tally, batch, "too many vertices")
                elif training:
                    contributed, report, outcome, detail = _train_micro_batch(
                        model, batch, criterion, config, scaler=scaler,
                        parameters=parameters, device=device)
                    pending += contributed
                    _count_outcome(tally, outcome, batch, names, vertices, detail,
                                   prefix, label, index)
                else:
                    holder = {}
                    shown = batch
                    if inputs is not None:
                        from .data.features import complete_batch

                        batch = complete_batch(batch)
                        shown = inputs(batch)
                    report, R, outcome, detail = _eval_batch(
                        model, shown, criterion, config, device=device, keep=holder,
                        drop=drop)
                    _count_outcome(tally, outcome, batch, names, vertices, detail,
                                   prefix, label, index)
                    if R is not None and on_prediction is not None:
                        if inputs is None:
                            on_prediction(holder["batch"], holder["prediction"],
                                          matched=holder["matched"])
                        else:
                            on_prediction(batch, holder["prediction"], holder["batch"],
                                          matched=holder["matched"])
                    if R is not None:
                        # The anchor protocol: the matched rotations with each
                        # scene's largest fragment set to its true pose, scored
                        # on the other fragments (`nn/anchor.py`).
                        from .nn.anchor import anchor_alignment

                        target = batch.target_rotation.detach()
                        aligned, scored = anchor_alignment(batch, R.detach())
                        tally["predictions"].append(aligned[scored].float().cpu())
                        tally["targets"].append(target[scored].float().cpu())
                        tally["reached"].append(holder["matched"].reached[scored].cpu())
                        for name in ("position", "normal", "face"):
                            values = holder["fragments"].get(name)
                            if values is not None:
                                tally[f"scored_{name}"].append(values[scored].float().cpu())
                        # One category label per scored FRAGMENT, not per scene,
                        # so it lines up with the per-fragment angles `_metrics`
                        # produces. Taken from the batch rather than from the
                        # loader's position, because samples get dropped and
                        # position stops indexing the item list from the first
                        # drop onward.
                        if batch.categories:
                            scene_of = batch.fragment_scene[scored].detach().cpu().tolist()
                            tally["categories"].extend(batch.categories[s] for s in scene_of)

            if report is not None:
                weight = _loss_fragments(batch, config)
                for name, value in report.items():
                    tally["sums"][name] = tally["sums"].get(name, 0.0) + value * weight
                tally["weight"] += weight
                tally["fragments"] += int(batch.num_fragments)
                tally["batches"] += 1

            if training:
                step += 1
                in_group += 1
                if in_group == config.accumulate:
                    stop_vote = _finish_step(
                        optimizer, scaler, config, parameters, pending, tally,
                        distributed=distributed, device=device, want_stop=want_stop())
                    pending, in_group = 0.0, 0
                    now = time.time()
                    if next_save is not None and now > next_save and not stop_vote:
                        # Mid-epoch insurance, right after a step so no half
                        # accumulated gradient is in flight. Only rank 0
                        # writes; the callback knows which rank it is on.
                        on_checkpoint(step, completed=False)
                        next_save = now + interval
                    if stop_vote:
                        stopped = True
                        if show_progress:
                            reason = ("signal" if stop_signal is not None and
                                      stop_signal.triggered else "time budget")
                            print(f"\n  [stop] {reason} -- every GPU stops at this "
                                  f"step (batch {index + 1} of {len(loader)})")
                        bar.update(1)
                        break
            elif want_stop():
                # Validation holds no collective inside the loop, so a GPU may
                # stop early on its own; the results are gathered afterwards.
                stopped = True
                if show_progress:
                    reason = ("signal" if stop_signal is not None and
                              stop_signal.triggered else "time budget")
                    print(f"\n  [stop] {reason} during {label}; stopping cleanly")
                bar.update(1)
                break
            bar.update(1, f"loss {report['total']:.4f}" if report else "")

        if training and in_group:
            # Every GPU has the same number of batches, so every GPU is here
            # with the same partial group. Stepping it is what keeps its
            # gradient out of the next epoch's first step.
            _finish_step(optimizer, scaler, config, parameters, pending, tally,
                         distributed=distributed, device=device, want_stop=False)
    bar.close()

    if distributed:
        tally = _merge_tallies(dist.gather(tally))
    return _summarise_tally(tally, axis=config.symmetry_axis), step, stopped


# --------------------------------------------------------------------------
# One micro-batch, one step
# --------------------------------------------------------------------------

def _is_oom(error: BaseException) -> bool:
    """A CUDA out-of-memory error, including the plain-RuntimeError forms
    cuBLAS and cuDNN raise when their workspace allocation fails."""
    import torch

    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _release_cache(device) -> None:
    import torch

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


class _checkpointing:
    """
    Switch whole-layer gradient checkpointing on, for one retry.

    Outputs and gradients are identical -- only the peak memory and the time
    change -- so a scene that fits this way contributes exactly what it would
    have if it had fitted the first time.
    """

    def __init__(self, model, forced: bool):
        self.model, self.forced, self.saved = model, forced, None

    def __enter__(self):
        if self.forced:
            self.saved = self.model.grad_checkpointing
            self.model.grad_checkpointing = True
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            self.model.grad_checkpointing = self.saved
        self.saved = None
        return False


def _take_gradients(parameters) -> list:
    """Set the accumulated gradient aside, leaving ``.grad`` empty."""
    taken = [p.grad for p in parameters]
    for p in parameters:
        p.grad = None
    return taken


def _clear_gradients(parameters) -> None:
    for p in parameters:
        p.grad = None


def _restore_gradients(parameters, stash) -> None:
    for p, g in zip(parameters, stash):
        p.grad = g


def _merge_gradients(parameters, stash) -> None:
    """``.grad`` (this micro-batch) plus the stash (everything before it)."""
    for p, g in zip(parameters, stash):
        if g is None:
            continue
        if p.grad is None:
            p.grad = g
        else:
            p.grad.add_(g)


def _gradients_finite(parameters) -> bool:
    import torch

    flags = [torch.isfinite(p.grad).all() for p in parameters if p.grad is not None]
    return bool(torch.stack(flags).all()) if flags else True


def _attempt(model, batch, criterion, config, scaler, weight, forced):
    """One forward + backward. Raises on out-of-memory; returns its outcome."""
    import torch

    with _checkpointing(model, forced):
        with torch.autocast(device_type=batch.vertex_fragment.device.type,
                            enabled=bool(scaler)):
            loss, report, _R = _forward(model, batch, criterion, config)
        value = float(loss.detach())
        # BEFORE the backward, not after it. A NaN that reaches `backward`
        # writes NaN into every gradient, and once Adam's moments hold NaN they
        # never recover: the run continues for hours producing nothing.
        if not math.isfinite(value):
            return "nonfinite-loss", report, value
        if not loss.requires_grad:
            # No coincidence cluster anywhere in the batch, so the one trained
            # term is absent: there is nothing to step on.
            return "no-objective", report, value
        # Weighted by the micro-batch's fragment count, not divided by
        # `accumulate`; the step divides the sum by the fragments that
        # actually contributed, on every GPU. "Fragments" are the ones the
        # scores count (`_loss_fragments`): every one but each scene's anchor.
        # It is the weighting nrhl and W10 were trained with: a scene weighs
        # in by its fragments, not one vote per scene as `loss / accumulate`
        # would give it, and a scene holds 2 to 35 fragments. With the
        # contrastive term computed scene by scene and weighted the same way
        # (`scene_weights`), 2 passes of 1 scene are one pass of 2 --
        # `test_one_pass_of_two_scenes_steps_as_two_passes_of_one`.
        scaled = loss * weight
        (scaler.scale(scaled) if scaler else scaled).backward()
    return "ok", report, value


def _train_micro_batch(model, batch, criterion, config, *, scaler, parameters,
                       device):
    """
    Add one micro-batch's gradient to the step, or nothing at all.

    Returns ``(fragments contributed, report, outcome, detail)``. The gradient
    accumulated so far is taken out of ``.grad`` first and merged back at the
    end, so a failure part-way through a backward -- which leaves a partial
    gradient behind -- is discarded without touching what earlier micro-batches
    contributed.

    An out-of-memory error is retried once with gradient checkpointing forced
    on every layer, which trades time for memory and changes nothing else.
    Only if that also fails is the batch dropped -- and named, because the
    batches that run out of memory are the largest scenes, and dropping them
    silently biases training toward small objects.

    The retry is outside the ``except`` block on purpose: the exception's
    traceback pins every activation of the failed attempt, and retrying while
    it is alive would measure the retry against a card that is still full.
    """
    weight = float(_loss_fragments(batch, config))
    stash = _take_gradients(parameters)
    outcome, report, value = "oom", None, float("nan")
    for attempt in (0, 1):
        if attempt:
            _release_cache(device)
        try:
            outcome, report, value = _attempt(model, batch, criterion, config,
                                              scaler, weight, forced=attempt > 0)
        except Exception as error:                       # noqa: BLE001
            if not _is_oom(error):
                _restore_gradients(parameters, stash)
                raise
            outcome, report = "oom", None
            _clear_gradients(parameters)
            continue
        if attempt and outcome == "ok":
            outcome = "recovered"
        break

    if outcome in ("ok", "recovered") and scaler is None and not _gradients_finite(parameters):
        # A finite loss can still produce a non-finite gradient -- a norm of a
        # zero vector, say. Under AMP this is
        # the GradScaler's job (it skips the step and lowers the scale), so the
        # check is fp32 only.
        outcome = "nonfinite-grad"
        _clear_gradients(parameters)
    if outcome in ("ok", "recovered"):
        _merge_gradients(parameters, stash)
        return weight, report, outcome, value
    _restore_gradients(parameters, stash)
    # No report either: the epoch's loss average describes what was trained
    # on, and a dropped micro-batch was not.
    return 0.0, None, outcome, value


def _eval_batch(model, batch, criterion, config, *, device, keep=None, drop=0.0):
    """
    One validation forward, scored. An out-of-memory error skips the batch:
    under ``no_grad`` checkpointing saves nothing, so there is nothing to retry
    with.
    """
    try:
        loss, report, R = _forward(model, batch, criterion, config, keep=keep, drop=drop)
    except Exception as error:                           # noqa: BLE001
        if not _is_oom(error):
            raise
        outcome = "oom"
    else:
        value = float(loss.detach())
        if math.isfinite(value):
            return report, R, "ok", value
        return None, None, "nonfinite-loss", value
    _release_cache(device)
    return None, None, outcome, float("nan")


def _finish_step(optimizer, scaler, config, parameters, pending, tally, *,
                 distributed, device, want_stop):
    """
    Close one optimizer step on every GPU. Returns whether any GPU asked to stop.

    1. One all-reduce of two numbers: the fragments contributed on each GPU,
       and each GPU's stop vote.
    2. If anything contributed anywhere, one all-reduce of the summed gradient,
       then a division by the total fragment count -- so the step is the exact
       mean over every fragment that contributed on any GPU, and a GPU that
       dropped a batch shrinks the denominator rather than the step. The
       division happens after the reduction, on identical numbers, so every
       replica applies the identical update and they never drift apart.
    3. Clip, then step -- unless the reduced gradient is non-finite, which
       every GPU sees identically and so skips identically.

    A step with nothing in it anywhere does not call the optimizer: AdamW would
    still move the weights, on momentum and weight decay alone.
    """
    import torch

    from . import distributed as dist

    total, votes = (dist.sum_scalars([pending, 1.0 if want_stop else 0.0], device)
                    if distributed else (pending, 1.0 if want_stop else 0.0))
    if total > 0:
        if distributed:
            dist.sum_gradients(parameters)
        inverse = 1.0 / total
        for p in parameters:
            if p.grad is not None:
                p.grad.mul_(inverse)
        if scaler:
            scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip)
        norm = float(norm)
        if scaler:
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < before:
                tally["nonfinite_steps"] += 1      # the scaler skipped it
            else:
                tally["steps"] += 1
                tally["grad_norm"] += norm
        elif math.isfinite(norm):
            optimizer.step()
            tally["steps"] += 1
            tally["grad_norm"] += norm
        else:
            tally["nonfinite_steps"] += 1
    else:
        tally["empty_steps"] += 1
    optimizer.zero_grad(set_to_none=True)
    return votes > 0


# --------------------------------------------------------------------------
# What one pass measured, in a form that adds across GPUs
# --------------------------------------------------------------------------

def _new_tally() -> Dict:
    # `weight` is what the loss sums are divided by -- the fragments the loss
    # scores; `fragments` counts every fragment seen. They differ by one per
    # scene under the anchor target.
    return {
        "sums": {}, "weight": 0, "fragments": 0, "batches": 0, "attempted": 0,
        "skipped": 0, "oom": 0, "oom_recovered": 0, "nonfinite": 0,
        "steps": 0, "empty_steps": 0, "nonfinite_steps": 0, "grad_norm": 0.0,
        "repaired_faces": 0, "zero_normals": 0, "repaired": {},
        "dropped": {}, "failures": {},
        "predictions": [], "targets": [], "categories": [], "reached": [],
        "scored_position": [], "scored_normal": [], "scored_face": [],
    }


# Counted once per optimizer step on EVERY GPU -- the steps are shared events,
# so summing them across GPUs would count each one `world` times.
_PER_STEP = ("steps", "empty_steps", "nonfinite_steps", "grad_norm")


def _merge_tallies(tallies: Sequence[Dict]) -> Dict:
    merged = _new_tally()
    for key in _PER_STEP:
        merged[key] = tallies[0][key] if tallies else merged[key]
    for tally in tallies:
        for key, value in tally.items():
            if key in _PER_STEP:
                continue
            if key == "sums":
                for name, total in value.items():
                    merged["sums"][name] = merged["sums"].get(name, 0.0) + total
            elif key in ("dropped", "repaired"):
                merged[key].update(value)
            elif key == "failures":
                for name, (count, reason) in value.items():
                    previous = merged["failures"].get(name, (0, reason))
                    merged["failures"][name] = (previous[0] + count, reason)
            elif isinstance(value, list):
                merged[key].extend(value)
            else:
                merged[key] += value
    return merged


def _summarise_tally(tally: Dict, axis: Optional[str] = None) -> Dict:
    import torch

    fragments = tally["fragments"]
    weight = tally["weight"]
    summary = {name: value / max(weight, 1) for name, value in tally["sums"].items()}
    # The fracture head against the true break, from the epoch's counts
    # (`_extra_terms`): the weights cancel in each ratio.
    for name in ("seg", "dihedral"):
        chosen, hit = summary.get(f"{name}_chosen"), summary.get(f"{name}_hit")
        if hit is None:
            continue
        marked = summary.get("seg_marked")
        summary[f"{name}_precision"] = hit / chosen if chosen else 0.0
        if marked:
            summary[f"{name}_recall"] = hit / marked
    summary["batches"] = tally["batches"]
    summary["attempted"] = tally["attempted"]
    summary["fragments"] = fragments
    summary["loss_fragments"] = weight
    summary["skipped"] = tally["skipped"]
    summary["dropped"] = len(tally["dropped"])
    summary["oom"] = tally["oom"]
    summary["oom_recovered"] = tally["oom_recovered"]
    summary["nonfinite"] = tally["nonfinite"]
    summary["repaired_faces"] = tally["repaired_faces"]
    summary["zero_normals"] = tally["zero_normals"]
    if tally["steps"] or tally["empty_steps"] or tally["nonfinite_steps"]:
        summary["steps"] = tally["steps"]
        summary["empty_steps"] = tally["empty_steps"]
        summary["nonfinite_steps"] = tally["nonfinite_steps"]
        if tally["steps"]:
            summary["grad_norm"] = tally["grad_norm"] / tally["steps"]
    summary["dropped_names"] = sorted(tally["dropped"])[:20]
    summary["dropped_reasons"] = dict(sorted(tally["dropped"].items())[:50])
    summary["most_repaired"] = sorted(tally["repaired"].items(),
                                      key=lambda kv: (-kv[1], kv[0]))[:3]
    summary["failures"] = dict(tally["failures"])
    if tally["predictions"]:
        # The anchor protocol: the anchor-aligned matched rotation on every
        # fragment that is not an anchor. Replaces the loss-side tilt/twist.
        predicted = torch.cat(tally["predictions"])
        extra = {"reached": (torch.cat(tally["reached"]).double()
                             if tally["reached"] else None)}
        for name in ("position", "normal", "face"):
            column = tally[f"scored_{name}"]
            extra[name] = torch.cat(column) if column else None
        if len(predicted):
            summary.update(_metrics(predicted, torch.cat(tally["targets"]),
                                    categories=tally["categories"], axis=axis,
                                    extra=extra))
            if extra["reached"] is not None and len(extra["reached"]) == len(predicted):
                summary["reached"] = float(extra["reached"].mean())
        summary["geodesic_fragments"] = len(predicted)
    return summary


def _batch_name(batch, index: int) -> str:
    keys = [k for k in (batch.scene_keys or ()) if k]
    return "+".join(keys) if keys else f"batch{index}"


def _note_failure(tally: Dict, key: str, reason: str) -> None:
    count, _ = tally["failures"].get(key, (0, reason))
    tally["failures"][key] = (count + 1, reason)


def _note_batch_failure(tally: Dict, batch, reason: str) -> None:
    """
    Charge a failed batch to every scene in it.

    A batch of two that fails cannot say which scene did it -- but the culprit
    is in every batch it lands in, while its partners change from epoch to
    epoch, so across epochs the counts single it out.
    """
    for key in batch.scene_keys or ():
        if key:
            _note_failure(tally, key, reason)


def _note_repairs(tally: Dict, batch) -> None:
    for key, repairs in zip(batch.scene_keys or (), batch.repairs or ()):
        faces, normals = int(repairs[0]), int(repairs[1])
        tally["repaired_faces"] += faces
        tally["zero_normals"] += normals
        if faces or normals:
            tally["repaired"][key or "?"] = faces + normals


def _count_outcome(tally, outcome, batch, names, vertices, detail, prefix,
                   label, index) -> None:
    if outcome == "recovered":
        tally["oom_recovered"] += 1
        print(f"\n  {prefix}[oom] {label} batch {index} ({vertices:,} vertices) did "
              f"not fit; retried with gradient checkpointing and it did")
    elif outcome == "oom":
        tally["oom"] += 1
        tally["skipped"] += 1
        tally["dropped"][f"OOM:{names}"] = (
            f"{vertices:,} vertices, {batch.num_fragments} fragments")
        _note_batch_failure(tally, batch, "out of memory")
        print(f"\n  {prefix}[oom] {label} batch {index} ({vertices:,} vertices) did "
              f"not fit even with gradient checkpointing; skipped. "
              f"--max_vertices_per_batch {int(vertices * 0.9)} skips these up front.")
    elif outcome == "no-objective":
        tally["skipped"] += 1
        tally["dropped"][f"noclusters:{names}"] = (
            f"{vertices:,} vertices, {batch.num_fragments} fragments, no coincident "
            f"vertices to train on")
        _note_batch_failure(tally, batch, "no coincident vertices")
        print(f"\n  {prefix}[warn] {label} batch {index} ({names}) has no coincident "
              f"vertices, so no embedding term to train on; left out of the step")
    elif outcome in ("nonfinite-loss", "nonfinite-grad"):
        what = "loss" if outcome == "nonfinite-loss" else "gradient"
        tally["nonfinite"] += 1
        tally["skipped"] += 1
        tally["dropped"][f"nonfinite:{names}"] = (
            f"{vertices:,} vertices, {batch.num_fragments} fragments, "
            + (f"loss={detail:.4g}" if what == "loss" else "non-finite gradient"))
        _note_batch_failure(tally, batch, f"non-finite {what}")
        print(f"\n  {prefix}[warn] non-finite {what} at {label} batch {index} "
              f"({names}); dropped from the step")


# ==========================================================================
# Reporting
# ==========================================================================

_TERMS = ("rotation", "position", "normal", "face", "embedding")
_SCORES = ("rotation", "position", "normal", "face")


def format_losses(summary: Dict[str, float]) -> str:
    """
    The four geometric scores, when the batches were scored, then the trained
    loss -- one line. The scores measure the matched rotations and are never
    trained on; ``TOTAL`` is the loss the step descends, the embedding term
    times its weight.
    """
    parts = []
    scores = [f"{name}={summary[name]:.4f}" for name in _SCORES if name in summary]
    if scores:
        parts.append("scores: " + "  ".join(scores))
    loss = [f"embedding={summary['embedding']:.4f}"] if "embedding" in summary else []
    for name in ("segment", "consistency"):
        if name in summary:
            loss.append(f"{name}={summary[name]:.4f}")
    loss.append(f"TOTAL={summary.get('total', float('nan')):.4f}")
    parts.append("loss: " + "  ".join(loss))
    return "   ".join(parts)


def format_metrics(summary: Dict[str, float]) -> str:
    """
    The rotation metrics of the matched rotations, under the anchor protocol:
    each scene's largest fragment set to its true pose, the others scored
    (``nn/anchor.py``). Chance is 126.5 deg: a fragment the matching does not
    reach is left at a rotation unrelated to its true one.
    """
    if "geodesic_deg" not in summary:
        return ""
    line = (f"geo {summary['geodesic_deg']:6.2f}deg "
            f"(median {summary['geodesic_median_deg']:6.2f}, chance "
            f"{CHANCE['geodesic_deg']:.1f}, anchor = largest fragment)"
            f"  euler {summary['euler_rmse_deg']:6.2f}deg"
            f"  acc@5 {summary['acc@5deg']:.3f}  acc@10 {summary['acc@10deg']:.3f}")
    if "match@1" in summary:
        # The embedding's own retrieval: its loss needs a per-batch reference
        # to interpret, and this does not -- from ~0 at chance to 1.0.
        line += f"  match@1 {summary['match@1']:.3f}"
    if "reached" in summary:
        line += f"  reached {100 * summary['reached']:.0f}%"
    if "tilt_deg" in summary:
        # The split that makes ~90 deg readable: the axis found and the turn
        # about it not, against neither.
        line += (f"\n        tilt {summary['tilt_deg']:6.2f}  "
                 f"twist {summary['twist_deg']:6.2f}")
    fracture = format_fracture(summary)
    if fracture:
        line += "\n        " + fracture
    return line


def format_fracture(summary: Dict[str, float]) -> str:
    """The fracture head against the true break -- and the dihedral labels it
    replaces, on the same vertices -- when the batches were scored on it."""
    if "seg_precision" not in summary:
        return ""
    line = (f"fracture head: precision {summary['seg_precision']:.3f}"
            + (f" recall {summary['seg_recall']:.3f}" if "seg_recall" in summary else ""))
    if "dihedral_precision" in summary:
        line += (f"   (dihedral labels: precision {summary['dihedral_precision']:.3f}"
                 + (f" recall {summary['dihedral_recall']:.3f}"
                    if "dihedral_recall" in summary else "") + ")")
    return line


def check_initial_losses(summary: Dict[str, float]) -> List[str]:
    """
    Compare an untrained epoch against the values each term must read at
    chance. A term far from its reference is measuring something other than
    what its name says, and that is worth stopping for -- it will not show up
    later as anything but slow convergence.
    """
    complaints = []
    rotation_deg = summary.get("rotation_degrees")
    # The band is wide on purpose. An untrained embedding matches next to
    # nothing, so almost every scored fragment keeps a rotation unrelated to
    # its true one -- a draw from chance, 126.5 deg on average -- but a scene
    # holds a handful of fragments, and the odd spurious fit lands anywhere.
    # (The band was set for the removed rotation head, whose untrained frames
    # measured 92-154 deg over seeds and schedules.)
    #
    # What this catches is gross breakage -- a pipeline that starts near 0 or
    # near 180 cannot be measuring the angle it claims to: a near-0 start
    # before any training means the truth is reaching the rotations.
    if rotation_deg is not None and not 85.0 < rotation_deg < 170.0:
        complaints.append(
            f"rotation starts at {rotation_deg:.1f} deg, which is too far from "
            f"~{CHANCE['geodesic_deg']:.0f} for rotations from an untrained embedding"
        )
    if "normal" in summary and not 0.75 < summary["normal"] < 1.3:
        complaints.append(f"normal starts at {summary['normal']:.3f}, expected ~1.0")
    if "face" in summary and not 1.5 < summary["face"] < 2.6:
        complaints.append(f"face starts at {summary['face']:.3f}, expected ~2.0")
    return complaints


# ==========================================================================
# Checkpoints and history
# ==========================================================================


def save_checkpoint(path: Path, model, optimizer, config: Config, epoch: int,
                    step: int, history: List[dict], best: float, scaler=None,
                    completed: bool = True, elapsed: float = 0.0,
                    epoch_step: Optional[int] = None,
                    offenders: Optional[Dict] = None) -> None:
    """
    Everything needed to continue, not just weights.

    Written to a temporary file and moved into place, so a session killed
    mid-write leaves the previous checkpoint intact rather than a truncated one
    -- which matters more than usual here, because Kaggle kills the process.

    ``completed`` says whether ``epoch`` finished. A mid-epoch save records
    ``False`` and resume restarts that epoch instead of skipping to the next;
    skipping would silently drop the part of the epoch that never ran.
    ``elapsed`` is cumulative training seconds across *all* sessions, so a run
    spanning four Kaggle sessions still knows how long it has actually trained.

    ``epoch_step`` is the step count when ``epoch`` began. A restarted epoch
    goes back to it, so the learning-rate schedule of an interrupted run is the
    schedule of an uninterrupted one instead of running ahead by the part of the
    epoch that is about to be repeated. ``offenders`` is the run-long tally of
    scenes that failed, so a scene that fails in every session is still named
    as a repeat offender after a resume.
    """
    import torch

    core = model.module if hasattr(model, "module") else model
    payload = {
        "model": core.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scaler": scaler.state_dict() if scaler else None,
        "config": asdict(config),
        "epoch": epoch,
        "completed": completed,
        "step": step,
        "history": history,
        "best": best,
        # Which metric `best` is a value of, so a resume can tell (BEST_METRIC).
        "best_metric": BEST_METRIC,
        "elapsed": elapsed,
        "epoch_step": step if epoch_step is None else epoch_step,
        "offenders": offenders or {},
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "format": 2,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_history(out_dir: Path, history: List[dict]) -> None:
    """
    The full history, rewritten every epoch.

    Every epoch, not at the end: a 12-hour session cap that fires during epoch
    30 must not cost the first 29 epochs of curve.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    if not history:
        return
    columns: List[str] = []
    for row in history:
        for key in row:
            if key not in columns:
                columns.append(key)
    lines = [",".join(columns)]
    for row in history:
        lines.append(",".join("" if row.get(c) is None else str(row.get(c))
                              for c in columns))
    (out_dir / "history.csv").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# Resuming across sessions
# --------------------------------------------------------------------------

# Architecture fields: a mismatch makes `load_state_dict` fail, but with a shape
# error that names a tensor rather than the setting that caused it.
_ARCHITECTURE = ("channels", "heads", "head_dim", "embedding_dim", "schedule",
                 "segment_head")
# Architecture fields added after checkpoints were first written, read as what
# those runs built: every fracture head before `segment_head` was linear.
_ARCHITECTURE_BEFORE_IT_EXISTED = {"segment_head": "linear"}
# Data fields: a mismatch produces no error at all. The run simply continues on
# a different problem than the weights were trained for, and the loss curve has
# a step in it that looks like noise.
_DATA = ("label_method", "sharp_threshold", "tokens_per_scene", "token_mode",
         "token_metric", "normalize_mode", "supervise_embedding", "subsets",
         # The split definition belongs here for the same reason and more
         # sharply: changing `split_by` mid-run swaps the validation set for a
         # different question, and changing `val_frac`, `split_seed` or
         # `mode_filter` reshuffles it. Nothing raises, the curve just steps,
         # and every number after the resume is about a set the earlier epochs
         # were partly trained on. `balance` is here too -- it changes what the
         # model is shown, which is a change of problem even though the data on
         # disk is identical.
         "split_by", "fracture_pool", "val_frac", "test_frac", "split_seed",
         "mode_filter", "official_subset", "balance", "balance_temperature",
         "max_objects",
         # A different limit is a different set of training AND validation
         # scenes. A resume onto one also resets the best-so-far (`train`).
         "max_fragments", "min_fragments",
         # What the embedding term is and what the training scenes look like.
         "contact_radius", "contact_band", "remesh", "remesh_jitter", "remesh_gap",
         "remesh_edge", "remesh_smooth", "remesh_noise", "remesh_deform",
         "remesh_probability", "augment_probability", "val_remesh",
         "val_augment_probability", "remesh_rough")
# Data fields added after checkpoints were first written, read as what those
# runs did: a checkpoint without `max_fragments` or `min_fragments` used every
# break pattern, and one without the rest trained on coincidence clusters,
# with the pieces as stored -- and, without `val_augment_probability`,
# validated on the training share perturbed.
_DATA_BEFORE_IT_EXISTED = {"max_fragments": None, "min_fragments": None,
                           "contact_radius": 0.0, "contact_band": 2.0,
                           "remesh": None, "remesh_jitter": 0.0, "remesh_gap": 0.0,
                           "remesh_edge": None, "remesh_smooth": 0, "remesh_noise": 0.0,
                           "remesh_deform": 0.0, "remesh_probability": 1.0,
                           "augment_probability": 1.0, "val_remesh": False,
                           "val_augment_probability": None, "remesh_rough": 0.0}
# Data fields that shape the TRAINING scenes only: a resume onto a change is
# announced like any other, but an evaluation does not take them from the
# checkpoint -- it is remeshed only when it is asked to be (`evaluate`).
_TRAINING_ONLY = ("remesh", "remesh_jitter", "remesh_gap", "remesh_edge", "remesh_smooth",
                  "remesh_noise", "remesh_deform", "remesh_probability", "augment_probability",
                  "val_remesh", "val_augment_probability", "remesh_rough")


def _stored_architecture(stored: Dict) -> Dict:
    """A checkpoint's saved config with the architecture fields it predates
    filled in as what it built; an empty one (no config saved) stays empty."""
    return {**_ARCHITECTURE_BEFORE_IT_EXISTED, **stored} if stored else stored


def _resume_path(config: Config, default: Path) -> Optional[Path]:
    """
    Where to load from: ``resume_from`` if given, else this run's own ``last.pt``.

    ``resume_from`` may be a directory or a file, because on Kaggle the previous
    session's output is mounted as ``/kaggle/input/<name>/`` and it is easy to
    point at either.
    """
    if config.resume_from:
        candidate = Path(config.resume_from)
        if candidate.is_dir():
            for name in ("last.pt", "best.pt"):
                if (candidate / name).exists():
                    return candidate / name
            return None
        return candidate if candidate.exists() else None
    return default if default.exists() else None


def _check_resume_compatible(config: Config, saved: Dict, announce: bool) -> None:
    """
    Refuse an architecture change, warn loudly about a data change.

    The two fail differently and both fail badly. A different ``channels`` makes
    `load_state_dict` raise a shape error naming a tensor, which takes a while to
    trace back to the flag that caused it. A different ``label_method`` or
    ``tokens_per_scene`` raises *nothing*: training continues on a different
    problem than the weights were trained for.
    """
    if not saved:
        return
    current = asdict(config)
    saved = _stored_architecture(saved)
    architecture = [(k, saved.get(k), current.get(k)) for k in _ARCHITECTURE
                    if k in saved and _differs(saved[k], current[k])]
    if architecture:
        detail = "; ".join(f"{k}: checkpoint {a!r} vs config {b!r}"
                           for k, a, b in architecture)
        if config.strict_resume:
            raise ValueError(
                f"cannot resume: the checkpoint was trained with a different "
                f"architecture ({detail}). Either match the config, point "
                f"--checkpoint_dir somewhere fresh, or pass --strict_resume False to "
                f"attempt it anyway."
            )
        if announce:
            print(f"[resume] architecture differs ({detail}) -- load will "
                  f"probably fail with a shape error")

    saved = {**_DATA_BEFORE_IT_EXISTED, **saved}
    changed = [(k, saved.get(k), current.get(k)) for k in _DATA
               if k in saved and _differs(saved[k], current[k])]
    if changed and announce:
        print("[resume] the DATA settings changed since this checkpoint. "
              "Training will continue on a different problem than the weights "
              "were trained for, and nothing else will warn you:")
        for name, was, now in changed:
            print(f"           {name}: {was!r} -> {now!r}")

    if saved.get("epochs") not in (None, config.epochs) and announce:
        # The schedule is a function of (step, total_steps), and total_steps
        # depends on `epochs`. Changing it mid-run rescales the whole curve.
        print(f"[resume] epochs changed {saved['epochs']} -> {config.epochs}: "
              f"the learning-rate curve is recomputed, so the rate will jump "
              f"at this step rather than continuing smoothly.")


def validation_perturbed(settings) -> Optional[float]:
    """
    The share of the validation scenes perturbed: ``val_augment_probability``,
    else the training share, ``augment_probability``. ``None`` without
    ``val_remesh``, when validation is as stored. ``settings`` is a Config or
    a saved one's dict, with the fields it lacks filled in.
    """
    get = settings.get if isinstance(settings, dict) else (lambda name: getattr(settings, name))
    if not get("val_remesh"):
        return None
    share = get("val_augment_probability")
    return get("augment_probability") if share is None else share


def _fragment_limit_changed(saved: Dict, config: Config) -> bool:
    """
    Whether validation is a different set of scenes from the one the
    checkpoint's best was measured on, because ``max_fragments`` or
    ``min_fragments`` differs, or ``val_remesh`` (the same scenes, remeshed or
    not), or the share of them perturbed (:func:`validation_perturbed`: the
    same share spelled out by ``val_augment_probability`` is no change). A
    checkpoint from before the settings existed used every break pattern, as
    stored.
    """
    saved = {**_DATA_BEFORE_IT_EXISTED, **saved}
    return (any(saved.get(name) != getattr(config, name)
                for name in ("max_fragments", "min_fragments", "val_remesh"))
            or validation_perturbed(saved) != validation_perturbed(config))


def _differs(a, b) -> bool:
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return tuple(a or ()) != tuple(b or ())
    return a != b


def _restore_rng(state: Dict, rank: int) -> None:
    """
    Put the generators back where they were.

    Saved but never restored is the same as not saved: a resumed run draws a
    different perturbation stream from the one it would have had, so "resume"
    and "run straight through" diverge and neither is reproducible. Per-rank
    offsetting is preserved so two ranks do not draw the same stream.
    """
    import torch

    try:
        if state.get("torch_rng") is not None and rank == 0:
            torch.set_rng_state(state["torch_rng"].cpu().to(torch.uint8))
        if state.get("numpy_rng") is not None and rank == 0:
            np.random.set_state(state["numpy_rng"])
        if state.get("python_rng") is not None and rank == 0:
            random.setstate(state["python_rng"])
    except Exception as error:                                # noqa: BLE001
        # Deliberately broad. A checkpoint written by another torch or numpy
        # build can fail here in several unrelated ways -- wrong dtype, wrong
        # length, a type that has no `.cpu()` -- and none of them is worth
        # losing a resume over: the weights and the optimiser are what matter,
        # and the run is still valid with a fresh RNG. It is reported rather
        # than swallowed, because the sample stream then genuinely differs.
        print(f"[resume] could not restore RNG state ({type(error).__name__}: "
              f"{error}); the sample stream will differ from an uninterrupted run")


class StopSignal:
    """
    Catches the signal Kaggle sends when it reclaims the session.

    A SIGTERM arriving mid-epoch otherwise kills the process where it stands and
    the epoch's work is gone. The handler only sets a flag -- saving from inside
    a signal handler risks a half-written file, and with several GPUs it would
    desync them -- and the loop checks it at the next optimizer step, where the
    GPUs vote, so they all stop at the same step.
    """

    def __init__(self) -> None:
        self.triggered = False
        self.name = ""
        self._previous: Dict = {}

    def install(self) -> "StopSignal":
        import signal

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self._previous[sig] = signal.signal(sig, self._handle)
            except (ValueError, OSError):
                pass          # not the main thread, or unsupported platform
        return self

    def _handle(self, signum, frame) -> None:
        import signal

        self.triggered = True
        self.name = signal.Signals(signum).name
        print(f"\n[signal] {self.name} received -- finishing this batch, then "
              f"checkpointing and stopping cleanly")

    def restore(self) -> None:
        import signal

        for sig, handler in self._previous.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def _time_report(history: List[dict], config: Config, elapsed: float,
                 start_epoch: int, steps_per_epoch: int = 1) -> str:
    """
    How much longer, and how many more sessions.

    The number that actually decides whether a plan is workable, and it cannot
    be guessed before the first epoch is timed.
    """
    # Seconds *per step*, not per epoch. An epoch's duration is only comparable
    # to another epoch of the same size, and they are not always the same size:
    # a `--limit_train` calibration run resumed at the full dataset leaves three
    # 236-second epochs sitting in the history in front of three 3,555-second
    # ones. Averaging those gave "~22:09/epoch" for an epoch that took 59
    # minutes -- a 2.7x under-estimate, in the one number the session plan is
    # built on. Per-step is invariant to that, and to `--limit_train` changing
    # again on the next resume.
    rates = [h["seconds"] / h["steps"] for h in history
             if h.get("seconds") and h.get("steps")]
    if rates:
        recent = rates[-3:]
        per_epoch = (sum(recent) / len(recent)) * max(steps_per_epoch, 1)
    else:
        # A checkpoint written before `steps` was recorded. Fall back to the
        # most recent epoch alone rather than an average: one epoch of the
        # right size beats three of unknown sizes, which is the whole point.
        times = [h["seconds"] for h in history if h.get("seconds")]
        if not times:
            return ""
        per_epoch = times[-1]
    remaining = max(config.epochs - (history[-1]["epoch"] + 1), 0)
    left = per_epoch * remaining
    sessions = math.ceil(left / (config.max_hours * 3600)) if left > 0 else 0
    return (f"  ~{_hms(per_epoch)}/epoch, {remaining} epoch(s) left "
            f"= ~{_hms(left)}  ({sessions} more session(s) at "
            f"{config.max_hours:g}h)   total trained so far {_hms(elapsed)}")


# ==========================================================================
# Entry point
# ==========================================================================


def build_model(config: Config):
    from .nn.model import ReassemblyNet

    return ReassemblyNet(
        channels=config.channels, heads=config.heads, head_dim=config.head_dim,
        embedding_dim=config.embedding_dim, schedule=tuple(config.schedule),
        negative_slope=config.negative_slope,
        grad_checkpointing=config.grad_checkpointing,
        segment_head=config.segment_head,
    )


def build_criterion(config: Config):
    from .nn.losses import ReassemblyLoss

    return ReassemblyLoss(embedding=config.w_embedding, contact_radius=config.contact_radius,
                          contact_band=config.contact_band)


def _start_from(model, config: Config, device, announce: bool) -> None:
    """
    ``config.init_from``'s weights in a NEW run's model -- the weights alone:
    the optimizer, the schedule and the history are the new run's. The
    architecture must be the checkpoint's, and a mismatch is refused naming the
    flags that match it; a checkpoint from before v7 removed the rotation head
    gives its backbone and embedding, the head left behind as evaluation
    leaves it. A directory means its ``best.pt`` (else ``last.pt``).
    """
    import torch

    path = Path(config.init_from)
    if path.is_dir():
        path = next((path / name for name in ("best.pt", "last.pt") if (path / name).exists()),
                    path / "best.pt")
    if not path.exists():
        raise FileNotFoundError(f"--init_from {config.init_from}: no checkpoint there")
    state = torch.load(path, map_location=device, weights_only=False)
    stored, current = _stored_architecture(state.get("config") or {}), asdict(config)
    # --init_partial carries weights across a change of layers or of head kind;
    # the weights that do not fit start fresh, and are named.
    different = [(key, stored[key], current[key]) for key in _ARCHITECTURE
                 if key in stored and _differs(stored[key], current[key])
                 and not (config.init_partial and key in ("schedule", "segment_head"))]
    if different:
        def spelled(value):
            return " ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)

        raise ValueError(
            f"--init_from {path}: its architecture differs from the flags ("
            + "; ".join(f"{flag(k)} {spelled(a)} in the checkpoint, {spelled(b)} in the flags"
                        for k, a, b in different)
            + "). Pass " + " ".join(f"{flag(k)} {spelled(a)}" for k, a, _ in different) + ".")
    weights = state["model"]
    head = _head_keys(weights)
    if head:
        weights = {key: value for key, value in weights.items() if key not in head}
    fresh: List[str] = []
    if config.init_partial:
        own = model.state_dict()
        taken = {key: value for key, value in weights.items()
                 if key in own and tuple(own[key].shape) == tuple(value.shape)}
        fresh = sorted(key for key in own if key not in taken)
        model.load_state_dict(taken, strict=False)
    else:
        model.load_state_dict(weights)
    if announce:
        print(f"started from the weights of {path} (epoch {int(state.get('epoch', -1)) + 1})"
              + (f", leaving the rotation head it carries ({len(head)} tensors)" if head else "")
              + "; the optimizer, the schedule and the history start fresh")
        if config.init_partial:
            modules = sorted({".".join(key.split(".")[:2]) for key in fresh})
            print(f"  --init_partial: {len(fresh)} tensor(s) start fresh"
                  + (f" -- {', '.join(modules)}" if modules else ""))


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _steps_per_epoch(config: Config, items: int, world: int) -> int:
    """Batches per GPU per epoch: the fixed count, or one full pass."""
    if config.steps_per_epoch > 0:
        return int(config.steps_per_epoch)
    return max(math.ceil(items / (config.batch_size * max(world, 1))), 1)


def _loader(dataset, config: Config, shuffle: bool, rank: int, world: int,
            epoch: int, pairs_in_worker: bool = False):
    """
    Training (``shuffle=True``) or validation loader for one GPU.

    Training draws ``steps_per_epoch * batch_size`` scenes per GPU, or one full
    pass when it is 0; either way every GPU gets the same number, because every
    GPU must reach every optimizer step. Validation gives each GPU a disjoint,
    unpadded shard, so every scene is scored exactly once.

    ``pairs_in_worker`` builds the cross-fragment pair lists in the loader's
    worker processes instead of on the device -- the right call on a CPU run,
    the wrong one on a GPU (see ``_collate_samples``).
    """
    import functools

    import torch
    from torch.utils.data import DataLoader, DistributedSampler

    from .data.sampling import DealtShares, EpochSampler, ShardSampler, WeightedDistributedSampler

    world = max(int(world), 1)
    rank = rank if world > 1 else 0
    sampler = None
    if shuffle:
        # Balancing applies to TRAINING only. A reweighted validation set would
        # move with the sampler setting, so two runs could not be compared on
        # it, and the quantity reported would no longer be "error on the val
        # split" but "error on the val split as this run happened to weight it".
        weights = dataset.sampling_weights()
        if config.steps_per_epoch > 0:
            sampler = EpochSampler(
                len(dataset), config.steps_per_epoch * config.batch_size,
                num_replicas=world, rank=rank, seed=config.seed, weights=weights,
            )
        elif weights is not None:
            sampler = WeightedDistributedSampler(
                weights, num_replicas=world, rank=rank, seed=config.seed)
        elif world > 1:
            sampler = DistributedSampler(dataset, num_replicas=world, rank=rank,
                                         shuffle=True, drop_last=False,
                                         seed=config.seed)
        if sampler is not None:
            sampler.set_epoch(epoch)
        if getattr(dataset, "deals_shares", False):
            # One optimizer step on one GPU is batch_size * accumulate scenes,
            # consecutive in the sampler's order: dealt so each step holds its
            # exact share of remeshed and perturbed scenes (data/sampling.py).
            from torch.utils.data import RandomSampler

            base = sampler if sampler is not None else RandomSampler(dataset)
            sampler = DealtShares(base, config.batch_size * config.accumulate,
                                  seed=config.seed, rank=rank)
            sampler.set_epoch(epoch)
    elif world > 1:
        sampler = ShardSampler(len(dataset), num_replicas=world, rank=rank)
    return DataLoader(
        dataset, batch_size=config.batch_size,
        shuffle=(shuffle and sampler is None), sampler=sampler,
        num_workers=config.workers,
        collate_fn=functools.partial(_collate_samples, pairs=pairs_in_worker),
        pin_memory=torch.cuda.is_available(), drop_last=False,
        persistent_workers=config.workers > 0,
    )


def _launch_size(config: Config) -> int:
    """How many processes ``train`` starts: 0 = CPU inline, 1 = one GPU inline."""
    import torch

    visible = torch.cuda.device_count()
    if config.devices == 0:
        return 0
    if visible == 0:
        # Explicitly asked for several devices on a machine with none. Honoured
        # over gloo rather than silently downgraded -- a run that quietly used
        # one device when told to use two is a benchmark nobody can interpret.
        return config.devices if config.devices > 1 else 0
    return visible if config.devices < 0 else min(config.devices, visible)


def train(config: Config, hub=None) -> List[dict]:
    """
    Run training: inline on one GPU (or the CPU), one process per GPU on more.

    Returns the history -- read back from ``out_dir`` when several processes
    ran, since only rank 0 records it.

    ``hub`` is an optional :class:`reassembly.hub.HubSync`: when its settings
    are usable, the run's files are pulled before a resume into an empty
    folder and pushed after every epoch.
    """
    requested = _launch_size(config)
    if hub is not None:
        # Once, here, before any GPU process looks for last.pt.
        hub.start(config.out_dir, resume=bool(config.resume and not config.resume_from))
    if 0 < requested < config.devices:
        # Said out loud: a run told to use two GPUs that quietly used one would
        # read as a two-GPU result.
        print(f"[setup] --num_gpus {config.devices} requested but only {requested} "
              f"GPU(s) visible -- using {requested}.")
    if requested > 1:
        import __main__
        import torch.multiprocessing as mp

        from .distributed import free_port

        if not hasattr(__main__, "__file__"):
            # `mp.spawn` re-imports __main__ in each child, and a notebook cell
            # or a stdin heredoc has no file to import -- the child dies with a
            # FileNotFoundError on `<stdin>` that says nothing about the cause.
            # Caught here so the message is actionable instead of cryptic.
            raise RuntimeError(
                "multi-GPU training cannot be launched from a notebook cell or "
                "stdin: torch's process spawner re-imports __main__, which does "
                "not exist there.\n"
                "  Write a small file and run it instead:\n"
                "      %%writefile train_run.py\n"
                "      from reassembly.training import Config, train\n"
                "      if __name__ == '__main__':\n"
                "          train(Config(root=..., devices=2))\n"
                "      # then, in the next cell:  !python train_run.py\n"
                "  Or set devices=1 to train on one GPU from the notebook."
            )
        # A fresh port per launch unless one is pinned, so two runs on one
        # machine -- or a run and the test suite -- cannot collide on it.
        os.environ.setdefault("MASTER_PORT", str(free_port()))
        context = mp.spawn(_worker, args=(requested, config, hub), nprocs=requested,
                           join=False)
        with _ForwardTerminate(context.processes):
            while not context.join():
                pass
        path = Path(config.out_dir) / "history.json"
        return json.loads(path.read_text()) if path.exists() else []
    return _worker(0, requested, config, hub)


class _ForwardTerminate:
    """
    Pass a SIGTERM sent to the launching process on to every GPU process.

    Under ``mp.spawn`` the launcher only waits; the GPU processes are its
    children. A SIGTERM aimed at the launcher -- which is what ``kill`` and most
    schedulers send -- would otherwise never reach them, and the launcher would
    die leaving them training into the void. Each GPU process catches it
    (:class:`StopSignal`), they vote to stop at the next step, rank 0
    checkpoints, and all of them exit. SIGINT is not forwarded: a terminal
    delivers Ctrl+C to the whole process group already.
    """

    def __init__(self, processes):
        self.processes = processes
        self.previous = None

    def __enter__(self):
        import signal

        try:
            self.previous = signal.signal(signal.SIGTERM, self._forward)
        except (ValueError, OSError):
            self.previous = None       # not the main thread: nothing to forward
        return self

    def _forward(self, signum, frame) -> None:
        for process in self.processes:
            if process.is_alive() and process.pid:
                try:
                    os.kill(process.pid, signum)
                except OSError:
                    pass

    def __exit__(self, *exc):
        import signal

        if self.previous is not None:
            signal.signal(signal.SIGTERM, self.previous)
        return False


def _worker(rank: int, world: int, config: Config, hub=None) -> List[dict]:
    """
    One GPU's whole run. ``world`` processes run this at once; ``world <= 1``
    means this is the only one (``0``: on the CPU).

    Every rank does everything except the printing and the writing: it trains
    on its share of each epoch, validates its shard, and takes part in the
    per-step and per-epoch reductions, so every rank ends each epoch holding
    the same weights and the same summary.
    """
    import torch

    from . import distributed as dist

    cuda = torch.cuda.is_available()
    distributed = world > 1
    if distributed:
        device = dist.setup(rank, world, cuda)
    elif world >= 1 and cuda:
        device = "cuda:0"
    else:
        device = "cpu"

    main = rank == 0
    if not config.supervise_embedding:
        raise ValueError("supervise_embedding=False leaves nothing to train: the embedding "
                         "term is the only one, and it needs the coincidence clusters")
    if (config.remesh_jitter or config.remesh_gap or config.remesh_smooth
            or config.remesh_noise or config.remesh_deform) and not config.contact_radius:
        # Measured: jitter 0.001 left no coincident vertex in seven Breaking Bad
        # scenes, and the opening moves every break vertex -- as do the wear,
        # the ripple and the bend; coincidence is all the term reads without
        # --contact_radius.
        raise ValueError("--remesh_jitter, --remesh_gap, --remesh_smooth, --remesh_noise and "
                         "--remesh_deform leave no vertex where its twin was, and the "
                         "coincidence term (--contact_radius 0) has nothing else to train on: "
                         "give --contact_radius")
    _seed_everything(config.seed + rank)
    out_dir = Path(config.out_dir)
    if main:
        _check_writable(out_dir)

    model = build_model(config).to(device)
    criterion = build_criterion(config)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler(device.split(":")[0]) if config.amp else None

    history: List[dict] = []
    # best.pt holds the epoch with the highest validation acc@5 of the
    # matched rotations (BEST_METRIC); -inf until one is measured.
    start_epoch, step, best, elapsed = 0, 0, float("-inf"), 0.0
    offenders: Dict[str, Dict] = {}
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    load_path = _resume_path(config, last_path)
    warm = False                         # started from --init_from's weights

    if config.resume and load_path is not None:
        state = torch.load(load_path, map_location=device, weights_only=False)
        if _head_keys(state["model"]):
            raise ValueError(
                f"cannot resume from {load_path}: it was trained with the rotation head, "
                f"which this version no longer has. Train from scratch in a fresh "
                f"--checkpoint_dir (or --resume none); --evaluate and probe_val.py still "
                f"read it, ignoring the head.")
        _check_resume_compatible(config, state.get("config", {}), main)
        model.load_state_dict(state["model"])
        if state.get("optimizer"):
            optimizer.load_state_dict(state["optimizer"])
        if scaler and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        completed = state.get("completed", True)
        # An incomplete epoch is restarted, not skipped past -- and from the
        # step it began at, so the schedule does not run ahead by the part of
        # it that is about to be repeated.
        start_epoch = state["epoch"] + (1 if completed else 0)
        step = state["step"] if completed else state.get("epoch_step", state["step"])
        history = state.get("history", [])
        best = state.get("best", float("-inf"))
        chosen_by = state.get("best_metric", "acc@10deg")
        if chosen_by != BEST_METRIC:
            # `best` is a value of the metric best.pt was chosen by. Compared
            # with another one it would keep or replace best.pt for no reason,
            # so it is recomputed from the epochs logged so far.
            key = f"val_{BEST_METRIC}"
            measured = [row[key] for row in history
                        if row.get(key) is not None and not row.get("partial")]
            best = max(measured) if measured else float("-inf")
        elapsed = float(state.get("elapsed", 0.0))
        offenders = dict(state.get("offenders") or {})
        _restore_rng(state, rank)
        if main:
            partial = "" if completed else " (epoch was partial, restarting it)"
            print(f"resumed from {load_path}")
            print(f"  epoch {start_epoch}, step {step}, "
                  f"{_hms(elapsed)} trained so far{partial}")
            if config.init_from:
                print(f"  (--init_from {config.init_from} applies to a fresh start only)")
            if chosen_by != BEST_METRIC:
                print(f"  [resume] best.pt was chosen by val {chosen_by.replace('deg', '')}; "
                      f"it is now chosen by val {_BEST_NAME}, so the best-so-far is the "
                      f"highest logged so far ({best:.4f}). best.pt keeps its earlier "
                      f"pick until an epoch beats that.")
            elif history:
                print(f"  best val {_BEST_NAME} so far: {best:.4f}")
        if _fragment_limit_changed(state.get("config") or {}, config):
            # A different limit is a different validation set: the best-so-far
            # was measured on other scenes, so comparing against it would keep
            # or discard best.pt for no reason.
            best = float("-inf")
            if main:
                print("[resume] --max_fragments, --min_fragments, --val_remesh or the share of "
                      "the validation scenes perturbed changed: validation is a different set "
                      "of scenes, so the best-so-far is reset")
        if main and load_path.resolve() != last_path.resolve():
            # Copy the resume point into *this* run's out_dir straight away.
            # Two failures otherwise break the chain: a session killed during
            # its first epoch leaves out_dir empty, and a session that finds
            # nothing left to do writes nothing at all -- so the next session,
            # resuming from this one's output, starts from scratch and silently
            # discards every hour spent so far. Rank 0 only: every rank used to
            # write the same file at once.
            save_checkpoint(last_path, model, optimizer, config,
                            state["epoch"], state["step"], history, best, scaler,
                            completed=completed, elapsed=elapsed,
                            epoch_step=state.get("epoch_step"),
                            offenders=offenders)
            print(f"  carried the resume point into {last_path}")
    else:
        looked = load_path or config.resume_from or last_path
        if config.init_from:
            if main and config.resume:
                print(f"no checkpoint at {looked} -- starting from --init_from's weights")
            _start_from(model, config, device, announce=main)
            warm = True
        elif main and config.resume:
            # Announced, because "starting from scratch" is one line in a long
            # log and costs a whole session when missed.
            print(f"no checkpoint at {looked} -- starting from scratch")

    # Each rank initialised from its own seed. From here on the replicas stay
    # identical by construction; this is where they become identical.
    dist.broadcast_parameters(model)

    train_set = BreakingBadScenes(config, "train", epoch_seed=0)
    val_set = BreakingBadScenes(config, "val", epoch_seed=0)
    per_epoch = _steps_per_epoch(config, len(train_set), world)
    total_steps = per_epoch * config.epochs

    if main:
        print(_banner(config, train_set, val_set, parameters, device, world,
                      per_epoch))

    deadline = time.time() + config.max_hours * 3600
    stopped = val_stopped = out_of_time = False
    # On EVERY rank. A signal that reaches one GPU process and not another
    # used to kill the one without a handler, leaving its peer blocked in the
    # next all-reduce; now each rank only sets a flag and they vote.
    signal_watch = StopSignal().install()
    session_started = time.time()
    epoch_step = step

    def checkpoint(current_step: int, epoch_index: int, completed: bool) -> None:
        """Only rank 0 writes; every rank holds the same weights."""
        if not main:
            return
        save_checkpoint(last_path, model, optimizer, config, epoch_index,
                        current_step, history, best, scaler, completed=completed,
                        elapsed=elapsed + (time.time() - session_started),
                        epoch_step=epoch_step, offenders=offenders)

    for epoch in range(start_epoch, config.epochs):
        if stopped:
            break
        epoch_step = step
        train_set = BreakingBadScenes(config, "train", epoch_seed=epoch)
        on_cpu = not str(device).startswith("cuda")
        train_loader = _loader(train_set, config, True, rank, world, epoch,
                               pairs_in_worker=on_cpu)
        val_loader = _loader(val_set, config, False, rank, world, epoch,
                             pairs_in_worker=on_cpu)

        if main:
            print(f"\nepoch {epoch + 1}/{config.epochs}"
                  f"   lr {learning_rate(step, total_steps, config):.2e}")

        began = time.time()
        # No deadline inside an epoch: the time budget is read between epochs
        # (below), so an epoch that has started is trained to its last step and
        # validated in full. Only a signal -- the session being killed -- stops
        # one part-way, and then with a checkpoint.
        train_summary, step, stopped = run_epoch(
            model, train_loader, criterion, config, optimizer=optimizer,
            scaler=scaler, device=device, step=step, total_steps=total_steps,
            label="train", show_progress=main, stop_signal=signal_watch,
            on_checkpoint=lambda s_, completed: checkpoint(s_, epoch, completed),
            distributed=distributed,
        )
        val_summary, _, val_stopped = run_epoch(
            model, val_loader, criterion, config, device=device,
            label="val", show_progress=main,
            stop_signal=signal_watch,
            distributed=distributed,
        )
        # The budget, as Thesis 1 reads it: once it has run out, the epoch just
        # finished is the last of this session. Voted with any signal that cut
        # validation short, so every GPU leaves the loop at the same epoch.
        votes = dist.sum_scalars([float(val_stopped), float(time.time() >= deadline)],
                                 device)
        val_stopped, out_of_time = votes[0] > 0, votes[1] > 0
        new_failures = _record_offenders(offenders, epoch, train_summary, val_summary)
        repaired = {"train": train_summary.pop("most_repaired", []),
                    "val": val_summary.pop("most_repaired", [])}

        # Not after --init_from: trained weights are not at chance, which is
        # what the check reads them against.
        if epoch == start_epoch and main and config.check_init and not history and not warm:
            for complaint in check_initial_losses(train_summary):
                print(f"  [check] {complaint}")

        if not main:
            if stopped or val_stopped or out_of_time:
                break
            continue

        print(f"  train  {format_losses(train_summary)}")
        print(f"  val    {format_losses(val_summary)}")
        print(f"  val    {format_metrics(val_summary)}")
        _report_category_gap(val_summary, config)
        _report_dropped(train_summary, val_summary, repaired)
        _report_offenders(offenders, new_failures)

        for summary in (train_summary, val_summary):
            summary.pop("dropped_names", None)
            summary.pop("dropped_reasons", None)
        row = {"epoch": epoch, "step": step,
               # An epoch cut short by a signal is recorded, because its
               # metrics are real measurements -- but flagged: in training the
               # next session re-runs that epoch and the same number appears
               # twice, in validation the numbers cover part of the split.
               # Plot `partial == 0` for a clean curve.
               "partial": int(stopped or val_stopped),
               "lr": learning_rate(step, total_steps, config),
               # Recorded so the time projection can work in seconds *per step*
               # and stay right when --limit_train changes between sessions.
               "steps": max(step - epoch_step, 1),
               "gpus": max(world, 1),
               "seconds": round(time.time() - began, 1)}
        row.update({f"train_{k}": v for k, v in train_summary.items()})
        row.update({f"val_{k}": v for k, v in val_summary.items()})
        history.append(row)
        write_history(out_dir, history)
        _write_offenders(out_dir, offenders)

        # The always-current checkpoint is written unconditionally and the
        # best-so-far separately. A policy-gated file alone can freeze while
        # training continues, and a resume then silently discards the gap.
        #
        # `best` is updated BEFORE last.pt is written. It used to be updated
        # after, so last.pt carried the previous best; a run resumed from it
        # then took the next epoch as a "new best" even when it was worse, and
        # overwrote best.pt with it.
        #
        # The share of validation fragments the matched rotations put within
        # 5 deg, higher is better: the method's own success rate, which a
        # few unreachable fragments at ~126 deg cannot swing the way they
        # swing a mean.
        score = val_summary.get(BEST_METRIC, float("-inf"))
        # A validation cut short scored part of the split: not a best.
        improved = score > best and not val_stopped
        if improved:
            best = score
        if (stopped or val_stopped or out_of_time or (epoch + 1) % config.save_every == 0
                or epoch + 1 == config.epochs):
            checkpoint(step, epoch, completed=not stopped)
        if improved:
            save_checkpoint(best_path, model, optimizer, config, epoch, step,
                            history, best, scaler, completed=not stopped,
                            elapsed=elapsed + (time.time() - session_started),
                            epoch_step=epoch_step, offenders=offenders)
            print(f"  new best: val {_BEST_NAME} {best:.4f} -> {best_path.name}")
        report = _time_report(history, config, elapsed + (time.time() - session_started),
                              start_epoch, steps_per_epoch=per_epoch)
        if report:
            print(report)
        if hub is not None and hub.enabled:
            # After this epoch's files are written, before the stop decision,
            # so the last epoch of a session is mirrored too.
            hub.push(f"epoch {epoch + 1}: val {_BEST_NAME} {score:.4f}")
        if stopped or val_stopped or out_of_time:
            break

    signal_watch.restore()
    if main:
        finished = bool(history) and history[-1]["epoch"] + 1 >= config.epochs
        if signal_watch.triggered:
            print(f"\n[signal] stopped on {signal_watch.name}. Progress is in "
                  f"{last_path}.")
            print(_resume_recipe(config, out_dir))
        elif out_of_time and not finished:
            print(f"\n[time] the {config.max_hours:g} h budget ran out during epoch "
                  f"{history[-1]['epoch'] + 1}, which was finished, validated and "
                  f"saved. Progress is in {last_path}.")
            print(_resume_recipe(config, out_dir))
    if main and history:
        _final_report(history)
    dist.teardown()
    return history


def _record_offenders(offenders: Dict[str, Dict], epoch: int, *summaries) -> int:
    """
    Fold this epoch's failed scenes into the run-long tally; return how many
    scenes failed this epoch.

    One failure is noise -- a batch that happened to be too large together.
    The same scene failing in epoch after epoch is a scene that has been removed
    from training without anyone deciding to, and only a tally that outlives
    the epoch, and the session, can see that.
    """
    failed = 0
    for summary in summaries:
        for key, (count, reason) in (summary.pop("failures", None) or {}).items():
            entry = offenders.setdefault(key, {"count": 0, "epochs": [], "reason": reason})
            entry["count"] += int(count)
            entry["reason"] = reason
            if epoch not in entry["epochs"]:
                entry["epochs"].append(epoch)
            failed += 1
    return failed


def _repeat_offenders(offenders: Dict[str, Dict]) -> List[Tuple[str, Dict]]:
    """Scenes that failed in more than one epoch, worst first."""
    repeat = [(key, entry) for key, entry in offenders.items()
              if len(entry.get("epochs", ())) > 1]
    return sorted(repeat, key=lambda kv: (-len(kv[1]["epochs"]), -kv[1]["count"], kv[0]))


def _report_offenders(offenders: Dict[str, Dict], new_failures: int) -> None:
    if not new_failures:
        return
    repeat = _repeat_offenders(offenders)
    if not repeat:
        return
    print(f"  [offenders] {len(repeat)} scene(s) have failed in more than one "
          f"epoch -- each is effectively excluded from training:")
    for key, entry in repeat[:5]:
        print(f"     {len(entry['epochs'])} epochs, {entry['count']}x  {key}  "
              f"({entry['reason']})")
    if len(repeat) > 5:
        print(f"     (+{len(repeat) - 5} more in offenders.json)")
    print("     diagnose one with: python -m scripts.check_scene --scene <key> --locate")


def _write_offenders(out_dir: Path, offenders: Dict[str, Dict]) -> None:
    if not offenders:
        return
    ordered = dict(sorted(offenders.items(),
                          key=lambda kv: (-len(kv[1]["epochs"]), -kv[1]["count"], kv[0])))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "offenders.json").write_text(json.dumps(ordered, indent=2))


def _split_banner(config, train_set, val_set) -> List[str]:
    """
    What is actually held out, in words, at the top of every run.

    "held out: whole shapes" and "held out: break patterns" are two different
    experiments producing two numbers with the same name, and a config key
    three scrolls up is not enough to tell them apart six weeks later when the
    log is all that survives.
    """
    train_objects = {entry.key for entry in train_set.scenes}
    val_objects = {entry.key for entry in val_set.scenes}
    if config.split_by == "object":
        return [f"  held out      whole SHAPES -- {len(val_objects)} val objects "
                f"never seen in training"]
    shared = len(train_objects & val_objects)
    return [
        f"  held out      BREAK PATTERNS -- {shared}/{len(val_objects)} val objects "
        f"are also in train",
        f"                measures unseen fractures of KNOWN shapes; easier than "
        f"the benchmark,",
        f"                so do not report it as an object-split result",
    ]


def _balance_banner(config, train_set) -> List[str]:
    """
    The projected sampling shares, and what balancing costs in variance.

    A balancing setting that is silently a no-op -- or that over-corrects --
    would otherwise be invisible for a whole run, and the only symptom would be
    a validation number that moved for a reason nobody recorded.
    """
    from .data.catalog import effective_sample_size
    from .evaluation.metrics import group_means

    if config.balance == "none":
        return []
    weights = train_set.sampling_weights()
    if weights is None:
        return ["  balance       requested but inactive (temperature 0)"]

    categories = train_set.categories()
    total = sum(weights)
    shares = group_means([w / total for w in weights], categories)
    summed = {name: value * count for name, (value, count) in shares.items()}
    ordered = sorted(summed.items(), key=lambda kv: -kv[1])
    head = "  ".join(f"{name}:{100 * value:.1f}%" for name, value in ordered[:5])
    more = f"  (+{len(ordered) - 5} more)" if len(ordered) > 5 else ""
    ess = effective_sample_size(weights)
    return [
        f"  balance       {config.balance} @ T={config.balance_temperature:g}"
        f"   ({len(ordered)} categories)",
        f"                {head}{more}",
        f"                spread {ordered[0][1] / max(ordered[-1][1], 1e-12):.1f}x"
        f"   effective samples {ess:,.0f} of {len(weights):,}"
        f"  ({100 * ess / max(len(weights), 1):.0f}%)",
        f"                training only -- validation is never reweighted",
    ]


def _epoch_lines(config, items: int, world: int, per_epoch: int) -> List[str]:
    """What one epoch is: optimizer steps, scenes, and passes over the split."""
    gpus = max(world, 1)
    scenes = per_epoch * config.batch_size * gpus
    passes = scenes / max(items, 1)
    steps = math.ceil(per_epoch / max(config.accumulate, 1))
    kind = "fixed length" if config.steps_per_epoch > 0 else "one full pass"
    lines = [f"  epoch         {steps} steps/GPU x batch "
             f"{config.batch_size * config.accumulate} x {gpus} GPU(s) = {scenes:,} "
             f"scenes = {passes:.2f} passes ({kind})",
             f"                {config.batch_size} scene(s) per forward pass "
             f"(--micro_batch_scenes), gradient checkpointing "
             f"{'on' if config.grad_checkpointing else 'off'}"]
    if config.steps_per_epoch > 0 and passes > 4:
        lines.append(f"                every scene is drawn ~{passes:.0f}x per epoch -- "
                     f"for a smoke test use --steps_per_epoch 0 (one pass)")
    return lines


def _piece_range(config: Config) -> str:
    """The pieces per scene a run uses, as printed: ``2-20``, or ``21+``."""
    low = config.min_fragments or MIN_FRAGMENTS
    return f"{low}+" if config.max_fragments is None else f"{low}-{config.max_fragments}"


def _fragment_banner(config: Config, train_set, val_set) -> List[str]:
    """The pieces-per-scene range, and what the limit removed from each split."""
    if config.min_fragments is None and config.max_fragments is None:
        return [f"  fragments     {MIN_FRAGMENTS}+ per scene, no upper limit "
                f"(--max_fragments 20 is the benchmark's 2-20)"]
    train, val = train_set.fragment_limit, val_set.fragment_limit
    return [
        f"  fragments     {_piece_range(config)} per scene "
        f"(counted in {train.seconds + val.seconds:.1f} s)",
        f"                train keeps {train.describe()}",
        f"                val   keeps {val.describe()}",
    ]


def _banner(config, train_set, val_set, parameters, device, world, per_epoch) -> str:
    lines = [
        "=" * 74,
        "V-GAT reassembly training",
        "=" * 74,
        f"  device        {device}" + (f"  x{world} (one process per GPU)" if world > 1 else ""),
        f"  parameters    {parameters:,}",
        f"  channels      {config.channels}  heads {config.heads}  "
        f"schedule {'+'.join(config.schedule)}"
        + (f"  ({config.segment_head} fracture head)"
           if "segment" in tuple(config.schedule) else ""),
        f"  objects       {len(train_set.scenes)} train / {len(val_set.scenes)} val"
        + ("  (official split)" if train_set.official else "  (hashed split)"),
        f"  samples       {len(train_set)} train / {len(val_set)} val",
        *_fragment_banner(config, train_set, val_set),
        *_epoch_lines(config, len(train_set), world, per_epoch),
        *_split_banner(config, train_set, val_set),
        *_balance_banner(config, train_set),
        *_label_banner(config),
        f"  precision     {'AMP' if config.amp else 'fp32'}",
        *_contact_banner(config),
        "  loss          " + _loss_line(config) + "; the rotations come from the",
        "                embedding's matches (stage two), scored with "
        "rotation/position/normal/face on "
        + ("every batch" if config.score_train else
           "validation\n                (--score_train True adds the training batches)"),
        f"  best.pt       the epoch with the highest val {_BEST_NAME}",
        (f"  lr            {config.lr:.2e} -> {config.lr * config.min_lr_fraction:.2e}"
         if config.lr_schedule == "cosine" else f"  lr            {config.lr:.2e}")
        + f"  ({config.lr_schedule}, warmup {config.warmup_fraction * config.epochs:g}"
          f" epoch(s))",
        "-" * 74,
        "  read every number against chance, not against zero:",
        f"    geodesic      {CHANCE['geodesic_deg']:.2f} deg   <- a model here has learned nothing",
        f"    euler RMSE    {CHANCE['euler_rmse_deg']:.2f} deg   <- residual convention; "
        f"collapsing to identity scores the same",
        f"    axis only     {CHANCE['axis_only_deg']:.1f} deg   <- axis right, rotation about it not"
        f"  (tilt/twist tells them apart)",
        f"    normal/face   {CHANCE['normal']:.1f} / {CHANCE['face']:.1f} for a random rotation",
        "=" * 74,
    ]
    return "\n".join(lines)


def _label_banner(config: Config) -> List[str]:
    """Where the fracture labels and the tokens come from."""
    segmenting = "segment" in tuple(config.schedule)
    if segmenting and config.label_method != "marked":
        return [f"  labels        the fracture head's prediction (p > {config.segment_threshold:g}),"
                f" trained on the true break",
                f"  tokens        {config.tokens_per_scene}/scene, picked on the device from it"
                f" ({config.segment_teacher:.0%} of training batches from the true break)"]
    lines = [f"  labels        {config.label_method}"
             + (f" @ {config.sharp_threshold}" if config.label_method == "dihedral" else "")
             + (" -- the TRUE break (the oracle)" if config.label_method == "marked" else "")]
    lines.append(f"  tokens        {config.tokens_per_scene}/scene, "
                 + ("picked on the device from them" if segmenting else
                    f"{config.token_mode} by {config.token_metric} distance"))
    return lines


def _loss_line(config: Config) -> str:
    """The trained terms, by name and weight."""
    terms = [f"embedding x{config.w_embedding:g}"]
    if "segment" in tuple(config.schedule):
        terms.append(f"fracture head x{config.w_segment:g} (focal gamma {config.segment_gamma:g})")
    if config.w_consistency:
        terms.append(f"consistency x{config.w_consistency:g}")
    return " + ".join(terms)


def _contact_banner(config: Config) -> List[str]:
    """What the embedding term's positives are, and what the training scenes look like."""
    if config.contact_radius > 0:
        lines = [f"  positives     another piece's vertices within {config.contact_radius:g} "
                 f"(world units); out to {config.contact_band:g} radii neither"]
    else:
        lines = ["  positives     the coincident vertices across each break (exact twins)"]
    if config.remesh is not None or config.remesh_edge is not None:
        if config.remesh_edge is not None:
            low, high = config.remesh_edge
            how = f"isotropically to an edge of {low:g}-{high:g}"
        else:
            low, high = config.remesh
            how = f"{low:.0%}-{high:.0%} of its faces kept"
        moves = "".join(text for value, text in (
            (config.remesh_gap, f", breaks opened up to {config.remesh_gap:g}"),
            (config.remesh_smooth, f", worn by up to {config.remesh_smooth} smoothing steps"),
            (config.remesh_deform, f", bent by up to {config.remesh_deform:g}"),
            (config.remesh_noise, f", rippled by up to {config.remesh_noise:g}"),
            (config.remesh_jitter, f", jitter {config.remesh_jitter:g}"),
            (config.remesh_rough, f", intact surfaces roughened up to "
                                  f"{config.remesh_rough:.0%} of the way to the break's "
                                  f"roughness")) if value)
        lines.append(f"  remeshed      each training piece on its own: {how}{moves}"
                     + (f"; validation remeshed too, every scene, "
                        f"{validation_perturbed(config):.1%} of them perturbed, the same "
                        f"draw every epoch (--val_remesh"
                        + (", --val_augment_probability"
                           if config.val_augment_probability is not None else "") + ")"
                        if config.val_remesh else "; validation as stored"))
        if config.remesh_probability < 1 or config.augment_probability < 1:
            step = config.batch_size * config.accumulate

            def count(share: float) -> str:
                scenes = step * share
                return f"{scenes:.0f}" if scenes == round(scenes) else f"~{scenes:.1f}"

            # One number decides both (`_decisions`), so the smaller share's
            # scenes are among the larger's.
            remeshed, perturbed = config.remesh_probability, config.augment_probability
            left = 1.0 - max(remeshed, perturbed)
            stored = "none as stored" if left <= 0 else f"{count(left)} as stored"
            if remeshed == perturbed:
                split = f"{count(remeshed)} remeshed and perturbed, {stored}"
            elif perturbed < remeshed:
                split = (f"{count(remeshed)} remeshed, {count(perturbed)} of them perturbed, "
                         f"{stored}")
            else:
                split = (f"{count(perturbed)} perturbed, {count(remeshed)} of them remeshed, "
                         f"{stored}")
            lines.append(f"                of each optimizer step's {step} scenes per GPU, "
                         f"{split} (dealt by the sampler)")
    if config.init_from:
        lines.append(f"  init from     {config.init_from} (weights only"
                     + (", where they fit" if config.init_partial else "") + ")")
    return lines


def _final_report(history: List[dict]) -> None:
    """
    Refuse to imply a conclusion the run did not earn.

    Two preconditions are checked because both invalidate a result while
    leaving it looking perfectly reportable: a run still improving at its
    cutoff gives a lower bound on progress rather than a ceiling, and a
    validation error at chance is not a small number that needs more epochs.
    """
    last = history[-1]
    key = f"val_{BEST_METRIC}"
    scored = [h for h in history if h.get(key) is not None]
    print("\n" + "=" * 74)
    if scored:
        top = max(scored, key=lambda h: h[key])
        print(f"finished {len(history)} epoch(s).  best val {_BEST_NAME} {top[key]:.4f} at "
              f"epoch {top['epoch'] + 1} (geodesic {top.get('val_geodesic_deg', float('nan')):.2f}"
              f" deg; chance {CHANCE['geodesic_deg']:.1f}; largest fragment as anchor)")
        if top.get("val_geodesic_deg", 0.0) > CHANCE["geodesic_deg"] - 5:
            print("  [verdict] at chance -- the matching has not found the rotations. Do")
            print("            not report this as a small error; check match@1 and the")
            print("            share reached before tuning anything.")
    else:
        print(f"finished {len(history)} epoch(s); validation measured no rotation")
    tail = [h.get("val_geodesic_deg") for h in history[-max(len(history) // 4, 2):]]
    tail = [t for t in tail if t is not None]
    if len(tail) >= 2 and tail[0] - tail[-1] > 0.5:
        print("  [verdict] still descending at the last epoch -- this is a lower")
        print("            bound on progress, not a converged result.")
    print(f"  last epoch: {last.get('seconds', 0):.0f}s"
          f"   lr {last.get('lr', 0):.2e}")
    print("=" * 74)


EVALUATION_SPLITS = ("train", "val", "test", "all")
"""What ``--evaluate --split`` takes: one of the three splits, or ``all`` --
every object of the chosen subsets whatever its split, for subsets the
checkpoint was not trained on."""


def evaluate(config: Config, checkpoint: str = "best.pt",
             split: str = "test", assemble: bool = True,
             collision: bool = False,
             data_from_checkpoint: bool = True,
             override: Sequence[str] = (),
             placement: Optional[str] = None,
             jitter: float = 0.0, drop: float = 0.0,
             predictions: Optional[str] = None,
             remesh: Optional[Sequence[float]] = None,
             remesh_jitter: float = 0.0, remesh_gap: float = 0.0,
             remesh_edge: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """
    Score a saved checkpoint on a held-out split: the rotations stage two fits
    from its embedding matches, their four geometric scores, and -- with
    ``assemble`` -- the full assembly the benchmark scores.

    ``split`` is ``"train"``, ``"val"``, ``"test"``, or ``"all"``: every
    object of the chosen subsets whatever its split, for scoring a checkpoint
    on subsets it was not trained on. The report says how many of the objects
    scored are shapes the checkpoint was trained on: a volume-constrained copy
    holds the same shapes as its base subset, broken differently.

    The rotations are fitted from the embedding matches and chained from each
    scene's largest fragment (:func:`reassembly.assembly.rotation.match_batch`),
    which the anchor protocol sets to its true pose (``nn/anchor.py``); the
    report gives their error, accuracy, the share the chain reached and the
    four scores -- rotation, position, normal, face -- overall and by category.
    ``assemble`` places the turned fragments and reports translation RMSE,
    Chamfer distance and part accuracy in world units, averaged per scene then
    over scenes as the benchmark does. Without it, only the rotations are
    reported -- and said to be, rather than the other numbers being silently
    absent. Breaking Bad's fragments share their break vertices, so correct
    matches line up exactly: not comparable with tables built on independently
    sampled points without saying so (``jitter`` and ``drop`` take that away).

    ``placement`` picks how the fragments are placed once turned:
    ``"checked"`` (the default), from the pair fits the chain agrees with, the
    anchor held (:mod:`reassembly.assembly.placement`), or ``"global"``, one
    least-squares solve over every embedding match (v6's placement).

    ``jitter`` and ``drop`` take Breaking Bad's shared break vertices away
    (:mod:`reassembly.evaluation.noise`): Gaussian noise of ``jitter``
    largest-fragment radii on every input vertex before the network sees it,
    and ``drop`` of the break vertices left out of the matching. Both 0 (off)
    by default. The loss line and the rotation metrics are then the noisy
    inputs'; the assembly scores apply the predicted poses to the clean
    fragments. The draws are tied to each scene and ``config.seed``.

    ``remesh`` (``LOW, HIGH``) scores every scene with each piece remeshed on
    its own, as training does with ``--remesh`` (:mod:`reassembly.data.remesh`),
    and ``remesh_jitter`` adds its noise and ``remesh_gap`` opens the breaks:
    breaks whose sides no longer share their vertices, on the geometry the
    scenes have. The draws are fixed per
    scene and ``config.seed``; the assembly is scored on the remeshed pieces.
    A checkpoint's own ``--remesh``, the training augmentation, never applies
    here. ``remesh_edge`` (``LOW, HIGH``) remeshes isotropically instead, as
    ``--remesh_edge`` does in training.

    ``config.label_method == "marked"`` -- with ``"label_method"`` in
    ``override`` -- is the oracle: the tokens and the vertices stage two
    matches are the true break the scenes store (``scripts/convert_external.py``
    writes it), not what the checkpoint's labels or fracture head find.

    ``predictions``, a folder: every scored scene's prediction is written too,
    in ``scripts/dump_prediction.py``'s format, into one zip there --
    ``<folder>/<subsets>-<split>.zip`` holding
    ``<folder name>/<subset>/<category>/<object>/<mode>.npz``, the data
    directory's own layout as the Visualizer's predictions folder has it, and
    ``<folder name>/<subsets>-<split>.csv``, one row per scene. Each scene's
    meshes are rebuilt to be written, which adds to the evaluation's time.
    Needs ``assemble``.

    The model, and by default the DATA definition, come from the checkpoint's
    own config: a model is scored on the split, labels, tokens and
    normalisation it was trained with, whatever the flags say, and every
    setting that differed is printed. ``data_from_checkpoint=False`` keeps the
    flags' data settings (to score on another subset, say); the architecture
    is always the checkpoint's. ``override`` names data settings whose flag
    value wins even so -- ``("max_fragments",)`` scores any checkpoint on the
    benchmark's 2-20 pieces.

    Single-device on purpose: an evaluation that shards across GPUs has to
    gather predictions to be correct, and getting that subtly wrong produces a
    plausible number.

    Writes two files to ``config.out_dir``: ``<split>_metrics.json`` -- the
    summary, and with ``assemble`` one record per scene holding the
    per-fragment numbers figures need (``scripts/make_figures.py``) -- and the
    printed report as ``<split>_report.txt``. ``placement="global"`` adds
    ``_global`` to both names, and noise its settings:
    ``<split>_metrics_jitter0.01_drop0.5.json``; remeshing adds
    ``_remesh0.5-0.9`` (and ``j0.001`` for its jitter).
    """
    import torch

    from .assembly import check_placement, mean_over_scenes, score_batch
    from .data.remesh import Remesh, check_remesh
    from .evaluation.noise import check_noise, jitter_inputs, noise_suffix

    if split not in EVALUATION_SPLITS:
        raise ValueError(f"split must be one of {EVALUATION_SPLITS}, got {split!r}")
    placement = check_placement(placement)
    check_noise(jitter, drop)
    spec = None
    if remesh is not None and remesh_edge is not None:
        raise ValueError("remesh and remesh_edge are two ways to remesh: give one of them")
    if remesh is not None:
        if len(remesh) != 2:
            raise ValueError(f"remesh is two numbers, LOW HIGH, got {remesh!r}")
        check_remesh(float(remesh[0]), float(remesh[1]), remesh_jitter, remesh_gap)
        spec = Remesh(float(remesh[0]), float(remesh[1]), float(remesh_jitter),
                      float(remesh_gap))
    elif remesh_edge is not None:
        from .data.remesh import check_augment

        edge = tuple(float(value) for value in remesh_edge)
        check_augment(edge)
        check_remesh(1.0, 1.0, remesh_jitter, remesh_gap)
        spec = Remesh(1.0, 1.0, float(remesh_jitter), float(remesh_gap), edge=edge)
    elif remesh_jitter or remesh_gap:
        raise ValueError("remesh_jitter and remesh_gap apply to remeshed pieces: give remesh "
                         "LOW HIGH (or remesh_edge LOW HIGH)")
    if predictions and not assemble:
        raise ValueError("predictions are placed scenes: they need the assembly, so not "
                         "with --no_assemble")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model, config, state, path = load_checkpoint(
        checkpoint, config, device, data_from_checkpoint=data_from_checkpoint,
        override=override)

    dataset = BreakingBadScenes(config, split, epoch_seed=0, remesh=spec)
    if spec is None:
        dataset.remesh = None            # a --split train evaluation: as stored
    loader = _loader(dataset, config, False, 0, 1, 0,
                     pairs_in_worker=not device.startswith("cuda"))
    scenes: List[Dict] = []
    suffix = (("" if placement == "checked" else f"_{placement}") + noise_suffix(jitter, drop)
              + _remesh_suffix(spec))
    writer = None
    if predictions:
        subsets = "+".join(config.subsets) if config.subsets else "all-subsets"
        writer = _PredictionWriter(Path(predictions), f"{subsets}-{split}{suffix}", dataset,
                                   axis=config.symmetry_axis, checkpoint=path.name,
                                   epoch=int(state.get("epoch", -1)), placement=placement)

    def collect(batch, prediction, shown=None, matched=None) -> None:
        scores = score_batch(batch, prediction, collision=collision, seed=config.seed,
                             placement=placement, observed=shown, drop=drop, matched=matched,
                             cosine=config.match_metric == "cosine")
        if writer is not None:
            writer.add(batch, scores)
        for key, category, score in zip(batch.scene_keys, batch.categories, scores):
            score["_scene"], score["_category"] = key, category
            scenes.append(score)

    # With --jitter the model is shown a noisy copy; the scorer gets both.
    noisy = (lambda batch: jitter_inputs(batch, jitter, config.seed)) if jitter else None
    try:
        summary, _, _ = run_epoch(model, loader, build_criterion(config), config,
                                  device=device, label=split,
                                  on_prediction=collect if assemble else None,
                                  inputs=noisy, drop=drop)
    except BaseException:
        if writer is not None:
            writer.abandon()
        raise

    summary.pop("failures", None)
    summary.pop("most_repaired", None)
    summary["max_fragments"] = config.max_fragments
    summary["min_fragments"] = config.min_fragments
    # Read back by viz/results.py: every rotation here was fitted from the
    # matches, and there is no head to compare with.
    summary["rotations"] = "matched"
    summary["rotation_head"] = False
    summary["placement"] = placement
    if jitter or drop:
        summary["noise"] = {"jitter": jitter, "drop": drop}
    if spec is not None:
        summary["remesh"] = {"low": spec.low, "high": spec.high, "jitter": spec.jitter,
                             "gap": spec.gap}
        if spec.edge is not None:
            summary["remesh"]["edge"] = list(spec.edge)
    # What was scored, and with what: the report's header, kept in the file so
    # a report rebuilt from it (scripts/report_metrics.py) reads the same.
    summary["evaluation"] = {
        "split": split, "samples": len(dataset), "checkpoint": path.name,
        "epoch": state["epoch"] + 1,
        "subsets": list(config.subsets) if config.subsets else None,
        "fragment_line": _fragment_line(config, dataset),
        "objects": len(dataset.catalog.objects),
        "trained_shapes": _trained_shapes(dataset, state.get("config") or {}, config),
        "labels": config.label_method,
        "fracture_head": segments(model),
        "segment_head": config.segment_head if segments(model) else None,
    }
    if writer is not None:
        summary["evaluation"]["predictions"] = writer.close()
    if assemble:
        public = [{k: v for k, v in scene.items() if not k.startswith("_")}
                  for scene in scenes]
        assembly = mean_over_scenes(public)
        by_category: Dict[str, Dict[str, float]] = {}
        for category in sorted({scene["_category"] for scene in scenes}):
            rows = [p for p, scene in zip(public, scenes) if scene["_category"] == category]
            by_category[category] = dict(mean_over_scenes(rows), scenes=len(rows))
        summary["assembly"] = assembly
        summary["assembly_by_category"] = by_category
        summary["assembly_scenes"] = [dict(scene) for scene in scenes]

    # The metrics, and the report exactly as printed -- a few kilobytes to
    # share, where the metrics of a full split run to tens of megabytes. The
    # metrics first: they are what the evaluation cost.
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{split}_metrics{suffix}.json").write_text(dump_metrics(summary),
                                                          encoding="utf-8")
    report = format_evaluation(summary)
    print("\n" + report)
    (out_dir / f"{split}_report{suffix}.txt").write_text(report + "\n", encoding="utf-8")
    return summary


class _PredictionWriter:
    """
    Every scored scene of one evaluation as a dump (``assembly/dump.py``),
    written straight into one zip -- ``evaluate``'s ``predictions``.

    Straight into the zip, stored rather than compressed again (each ``.npz``
    is compressed already), so the predictions never take their room twice:
    a whole volume-constrained subset is gigabytes. It is written as
    ``<name>.zip.part`` and renamed when complete, so a zip under its own name
    is never a partial one.
    """

    def __init__(self, folder: Path, name: str, dataset, *, axis: str, checkpoint: str,
                 epoch: int, placement: str):
        import zipfile

        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.path = self.folder / f"{name}.zip"
        self.partial = self.folder / f"{name}.zip.part"
        self.root = self.folder.name or "predictions"
        self.dataset = dataset
        self.index = {dataset.key(i): i for i in range(len(dataset))}
        self.axis, self.checkpoint, self.epoch, self.placement = axis, checkpoint, epoch, placement
        self.rows: List[Dict] = []
        self.skipped: List[str] = []
        self.archive = zipfile.ZipFile(self.partial, "w", compression=zipfile.ZIP_STORED,
                                       allowZip64=True)

    def add(self, batch, scores) -> None:
        from .assembly.dump import dump_arrays, dump_bytes

        fragment_ptr = batch.fragment_ptr.tolist()
        for scene, (key, score) in enumerate(zip(batch.scene_keys, scores)):
            index = self.index.get(key)
            meshes = self.dataset.pieces(index) if index is not None else []
            f0, f1 = fragment_ptr[scene], fragment_ptr[scene + 1]
            if len(meshes) != f1 - f0:
                self.skipped.append(key)
                continue
            arrays = dump_arrays(meshes, score, batch.target_rotation[f0:f1], axis=self.axis,
                                 key=key, checkpoint=self.checkpoint, epoch=self.epoch,
                                 seed=-1, placement=self.placement)
            location = f"{self.dataset.location(index)}.npz"
            self.archive.writestr(f"{self.root}/{location}", dump_bytes(arrays))
            angles = score.get("_scored_geodesic_deg") or []
            self.rows.append({
                "file": location, "scene": key,
                "category": self.dataset.catalog.objects[self.dataset.items[index][0]].category
                or "(uncategorised)",
                "fragments": int(score["fragments"]),
                "reached": score.get("matched_share"),
                "geodesic_deg": score.get("geodesic_deg"),
                "geodesic_median_deg": float(np.median(angles)) if angles else float("nan"),
                "part_accuracy": score.get("part_accuracy"),
                "rmse_t": score.get("rmse_t"), "chamfer": score.get("chamfer"),
                "matches": score.get("matches"),
            })

    def close(self) -> Dict:
        """Finish the zip with its index; what was written, for the summary."""
        import csv
        import io

        text = io.StringIO()
        columns = ["file", "scene", "category", "fragments", "reached", "geodesic_deg",
                   "geodesic_median_deg", "part_accuracy", "rmse_t", "chamfer", "matches"]
        writer = csv.DictWriter(text, fieldnames=columns)
        writer.writeheader()
        for row in self.rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                             for k, v in row.items()})
        self.archive.writestr(f"{self.root}/{self.name}.csv", text.getvalue())
        self.archive.close()
        self.partial.replace(self.path)
        if self.skipped:
            print(f"[predictions] {len(self.skipped)} scene(s) not written -- their meshes "
                  f"did not rebuild as scored: {', '.join(self.skipped[:3])}")
        print(f"[predictions] {len(self.rows)} scene(s) in {self.path} "
              f"({self.path.stat().st_size / 1e9:.2f} GB)")
        return {"zip": str(self.path), "scenes": len(self.rows), "skipped": self.skipped}

    def abandon(self) -> None:
        """Close a zip that will not be finished; the ``.part`` file stays."""
        try:
            self.archive.close()
        except Exception:                                  # noqa: BLE001
            pass


def format_evaluation(summary: Dict) -> str:
    """
    The report ``--evaluate`` prints, built from its summary alone.

    So the ``<split>_metrics*.json`` an evaluation writes reproduces its report
    (``scripts/report_metrics.py``), and the text written beside it as
    ``<split>_report*.txt`` is the text that was printed. A file written before
    v7 removed the rotation head (no ``rotation_head`` key) still reads: its
    four terms are then the head's losses, which the first line says.
    """
    info = summary.get("evaluation") or {}
    detail = []
    if "samples" in info:
        detail.append(f"{info['samples']} samples")
    elif summary.get("assembly_scenes"):
        detail.append(f"{len(summary['assembly_scenes'])} scenes")
    if "checkpoint" in info:
        detail.append(f"checkpoint {info['checkpoint']} from epoch {info.get('epoch', '?')}")
    lines = [info.get("split", "evaluation") + (f" ({', '.join(detail)})" if detail else "")]
    if info.get("subsets"):
        lines.append(f"  subsets: {', '.join(info['subsets'])}")
    if info.get("fragment_line"):
        lines.append(info["fragment_line"])
    if "objects" in info:
        trained = info.get("trained_shapes")
        line = f"  objects: {info['objects']}"
        if trained:
            line += (f", {trained} of them shapes the checkpoint was trained on (seen in "
                     f"other break patterns)")
        elif trained is not None:
            line += ", none of them a shape the checkpoint was trained on"
        lines.append(line)
    if summary.get("dropped"):
        reasons = summary.get("dropped_reasons") or {}
        shown = "; ".join(f"{key} ({why})" for key, why in list(reasons.items())[:4])
        more = summary["dropped"] - min(len(reasons), 4)
        lines.append(f"  not scored: {summary['dropped']} scene(s) or batch(es)"
                     + (f" -- {shown}" if shown else "") + (f"; +{more} more" if more > 0 else ""))
    if summary.get("noise"):
        lines.append(_noise_line(summary["noise"]))
    if summary.get("remesh"):
        lines.append(_remesh_line(summary["remesh"]))
    if info.get("labels") == "marked":
        lines.append("  labels: the TRUE break the scenes store (--label_method marked), as the "
                     "tokens and\n  the vertices matched -- the oracle: nothing at inference "
                     "provides it")
    elif info.get("fracture_head"):
        kind = info.get("segment_head")
        lines.append(f"  labels: the {kind + ' ' if kind else ''}fracture head's prediction, "
                     f"as the tokens and the vertices matched")
    if summary.get("rotation_head", True):
        lines.append("  (written before v7 removed the rotation head: the four terms below "
                     "were its losses)")
    else:
        lines.append("  rotations: fitted from the embedding matches and chained from each "
                     "scene's largest fragment,\n  which is set to its true pose "
                     "(assembly/rotation.py, nn/anchor.py); the four scores measure them and\n"
                     "  are never trained on")
    lines.append(f"  {format_losses(summary)}")
    lines.append(f"  {format_metrics(summary)}")
    breakdown = summary.get("by_category")
    if breakdown:
        lines += _category_lines(breakdown, summary)
    lines.append(f"  geodesic is the primary number; Euler RMSE (residual convention, "
                 f"chance {CHANCE['euler_rmse_deg']:.1f} deg)\n  is for comparability "
                 f"with GARF's tables. Compare against the VANILLA Everyday "
                 f"supplementary\n  table -- SE(3)-Equiv 79.30 deg, GARF-mini 10.41 deg "
                 f"-- not the headline row.")
    if not summary.get("rotation_head", True):
        if (summary.get("noise") or {}).get("jitter"):
            lines.append("  The inputs were jittered, so the two sides of a break no longer "
                         "share their vertices.")
        else:
            lines.append("  Breaking Bad's fragments share their break vertices, so correct "
                         "matches line up exactly:\n  not comparable with tables built on "
                         "independently sampled points without saying so.")
    if "assembly" in summary:
        lines += _assembly_lines(summary["assembly"], summary.get("assembly_by_category") or {},
                                 len(summary.get("assembly_scenes") or []),
                                 placement=summary.get("placement"))
    else:
        lines.append("  (rotation only: --no_assemble skipped the translation solver, so "
                     "there is no RMSE(T), Chamfer or part accuracy)")
    predictions = info.get("predictions")
    if predictions:
        lines.append(f"\n  predictions: {predictions['scenes']} scene(s) in {predictions['zip']}")
    return "\n".join(lines)


_CATEGORY_COLUMNS = (
    ("fragments", "frags", "{:>7d}", 7),
    ("geodesic_deg", "mean", "{:>8.2f}", 8),
    ("geodesic_median_deg", "median", "{:>8.2f}", 8),
    ("acc@5deg", "acc@5", "{:>7.3f}", 7),
    ("acc@10deg", "acc@10", "{:>7.3f}", 7),
    ("acc@30deg", "acc@30", "{:>7.3f}", 7),
    ("reached", "reached", "{:>8.0%}", 8),
    ("position", "position", "{:>9.4f}", 9),
    ("normal", "normal", "{:>8.4f}", 8),
    ("face", "face", "{:>7.4f}", 7),
)


def _category_lines(breakdown: Dict[str, Dict], summary: Dict) -> List[str]:
    """
    The rotations by category, worst mean first, and every scored fragment as
    the last row: error in degrees, accuracy, the share the chain reached and
    the three scores beside the rotation's (the per-fragment means). A file
    from before these columns existed has the mean and count only.
    """
    columns = [c for c in _CATEGORY_COLUMNS
               if any(c[0] in row for row in breakdown.values())]
    width = max([len("category")] + [len(name) for name in breakdown] + [len("all")])
    head = "".join(f"{label:>{size}}" for _, label, _, size in columns)
    lines = ["  by category (scored fragments; degrees, and the scores' per-fragment means):",
             f"    {'category':<{width}}{head}"]
    total = dict(summary, fragments=summary.get("geodesic_fragments"))
    for name, row in list(sorted(breakdown.items(),
                                 key=lambda kv: -kv[1].get("geodesic_deg", 0.0))) + [("all", total)]:
        cells = []
        for key, _, fmt, size in columns:
            value = row.get(key)
            if value is None or (isinstance(value, float) and value != value):
                cells.append(f"{'-':>{size}}")
            else:
                cells.append(fmt.format(int(value) if key == "fragments" else value))
        lines.append(f"    {name:<{width}}" + "".join(cells))
    if len(breakdown) > 1:
        lines.append("  A large spread means the headline mean is partly a statement about "
                     "which categories are numerous.")
    return lines


def dump_metrics(summary: Dict) -> str:
    """
    ``summary`` as JSON: indented, except the per-scene records
    (``assembly_scenes``), one line each.

    Indenting those put every per-fragment number on a line of its own -- a
    full split came to about 1.4 million lines and 32 MB. One line per scene
    keeps the file readable and a fraction of the size, and ``json.load``
    reads it exactly as before.
    """
    scenes = summary.get("assembly_scenes")
    if not scenes:
        return json.dumps(summary, indent=2, default=str)
    head = {k: v for k, v in summary.items() if k != "assembly_scenes"}
    rows = ",\n".join("    " + json.dumps(scene, default=str, separators=(",", ":"))
                      for scene in scenes)
    body = '  "assembly_scenes": [\n' + rows + "\n  ]"
    if not head:
        return "{\n" + body + "\n}"
    # json.dumps(indent=2) of a non-empty dict ends in "\n}": reopen it.
    return json.dumps(head, indent=2, default=str)[:-2] + ",\n" + body + "\n}"


def load_checkpoint(checkpoint, config: Optional[Config] = None, device="cpu",
                    data_from_checkpoint: bool = True, override: Sequence[str] = ()):
    """
    ``(model, config, state, path)`` for a saved checkpoint, the model in eval
    mode on ``device``.

    ``checkpoint`` is a path, or a file name inside ``config.out_dir``. The
    architecture is always the checkpoint's; the data definition too unless
    ``data_from_checkpoint=False``, or for the data settings named in
    ``override``. Every setting that differs from ``config`` is printed,
    because a model scored or inspected on data it was not trained for gives a
    number that looks fine and means something else.
    """
    import torch

    config = config if config is not None else Config()
    path = Path(checkpoint)
    if not path.exists():
        path = Path(config.out_dir) / checkpoint
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {checkpoint} or {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    config = _adopt_checkpoint_settings(config, state.get("config") or {},
                                        data=data_from_checkpoint, override=override)
    model = build_model(config).to(device)
    weights = state["model"]
    head = _head_keys(weights)
    if head:
        # A checkpoint from before v7 removed the head: the backbone and the
        # embedding are all this version uses, so the head is left behind.
        print(f"[checkpoint] {path.name} carries the rotation head this version removed "
              f"({len(head)} tensors); it is not loaded -- the rotations come from the "
              f"embedding matches")
        weights = {key: value for key, value in weights.items() if key not in head}
    model.load_state_dict(weights)
    model.eval()
    return model, config, state, path


def find_scene(config: Config, key: str, splits=("train", "val", "test")):
    """
    ``(dataset, index, split)`` for the scene named ``key`` --
    ``<object key>/<mode>``, as training logs, ``offenders.json`` and
    ``dump_prediction --list`` print it. Every break pattern is searched, not
    only the ones an epoch samples. Raises ``KeyError`` with the nearest names
    when there is no such scene.
    """
    searched = dataclasses.replace(config, modes_per_scene=None, limit_train=None,
                                   limit_val=None, max_objects=None, max_fragments=None,
                                   min_fragments=None)
    names: List[str] = []
    for split in splits:
        try:
            dataset = BreakingBadScenes(searched, split, epoch_seed=0)
        except FileNotFoundError:
            continue
        index = dataset.index_of(key)
        if index is not None:
            return dataset, index, split
        names += [dataset.key(i) for i in range(len(dataset))]
    import difflib

    close = difflib.get_close_matches(key, names, n=3, cutoff=0.3)
    raise KeyError(f"no scene {key!r} under {config.root}"
                   + (f"; closest: {', '.join(close)}" if close else ""))


def _adopt_checkpoint_settings(config: Config, stored: Dict, data: bool,
                               override: Sequence[str] = (), quiet: bool = False) -> Config:
    """
    The checkpoint's architecture (always) and data definition (by default,
    except the data settings named in ``override``), with every change
    announced -- unless ``quiet``, for reading the settings back without using
    them.
    """
    import dataclasses

    names = {field.name for field in dataclasses.fields(Config)}
    stored = _stored_architecture(stored)
    keys = _ARCHITECTURE + (tuple(k for k in _DATA if k not in override
                                  and k not in _TRAINING_ONLY) if data else ())
    changes = {key: stored[key] for key in keys
               if key in stored and key in names and _differs(stored[key], getattr(config, key))}
    for key, value in changes.items():
        if not quiet:
            print(f"[checkpoint] using the checkpoint's {flag(key)} {value!r} "
                  f"(the flags said {getattr(config, key)!r})")
    if "schedule" in changes:
        changes["schedule"] = tuple(changes["schedule"])
    return dataclasses.replace(config, **changes) if changes else config


def _trained_shapes(dataset, stored: Dict, config: Config) -> Optional[int]:
    """
    How many of ``dataset``'s objects are shapes the checkpoint was trained on:
    of a subset it trained on -- a ``volume_constrained-*`` copy holds the same
    shapes as its base subset -- and in its training split under its own split
    settings (``max_objects`` aside). Matched the way the splits themselves
    match objects: by split-list key, or, under the hash fallback, by the
    shape's key in its base subset. ``None`` for a checkpoint that stores no
    config.
    """
    import dataclasses

    from .data.catalog import Catalog, split_catalog
    from .data.paths import assign_split, base_subset

    if not stored:
        return None
    trained = _adopt_checkpoint_settings(config, stored, data=True, quiet=True)
    if stored.get("split_source") in ("auto", "official", "hash"):
        trained = dataclasses.replace(trained, split_source=stored["split_source"])
    bases = {base_subset(s) for s in trained.subsets} if trained.subsets else None
    shapes = tuple(entry for entry in dataset.catalog.objects
                   if bases is None or entry.subset in bases)
    official = _official_lists(trained)
    if trained.split_by == "fracture" and (trained.fracture_pool == "all" or not official):
        return len(shapes)            # every shape, with other break patterns
    if official:
        return len(split_catalog(Catalog(shapes), "train", split_by="object",
                                 official=official).objects)
    return sum(assign_split("/".join((entry.subset, *entry.split_key)),
                            trained.val_frac, trained.test_frac, trained.split_seed) == "train"
               for entry in shapes)


def _fragment_line(config: Config, dataset) -> str:
    """The range an evaluation scored, and what the limit kept of the split."""
    if config.min_fragments is None and config.max_fragments is None:
        return (f"  fragments: {MIN_FRAGMENTS}+ per scene, no upper limit "
                f"(--max_fragments 20 for the benchmark's 2-20)")
    return (f"  fragments: {_piece_range(config)} per scene, keeping "
            f"{dataset.fragment_limit.describe()}")


def _noise_line(noise: Dict[str, float]) -> str:
    """The report's lines for an evaluation run on perturbed inputs."""
    indent = "\n" + " " * 20
    parts = []
    if noise.get("jitter"):
        parts.append(f"--jitter {noise['jitter']:g}: Gaussian noise on every input vertex, "
                     f"in largest-fragment radii")
    if noise.get("drop"):
        parts.append(f"--drop {noise['drop']:g}: that share of the break vertices left out "
                     f"of the matching")
    parts.append("the assembly is scored on the clean fragments")
    return "  perturbed inputs  " + indent.join(parts)


def _remesh_suffix(spec) -> str:
    """``_remesh0.5-0.9`` (``j0.001`` for a jitter, ``g0.03`` for an opening;
    ``_iso0.012-0.018`` remeshed isotropically) for output file names; empty
    without."""
    if spec is None:
        return ""
    head = (f"_iso{spec.edge[0]:g}-{spec.edge[1]:g}" if getattr(spec, "edge", None) is not None
            else f"_remesh{spec.low:g}-{spec.high:g}")
    return (head + (f"j{spec.jitter:g}" if spec.jitter else "")
            + (f"g{spec.gap:g}" if spec.gap else ""))


def _remesh_line(remesh: Dict[str, float]) -> str:
    """The report's line for an evaluation on remeshed scenes."""
    how = (f"isotropically to an edge of {remesh['edge'][0]:g}-{remesh['edge'][1]:g}"
           if remesh.get("edge") else
           f"{remesh['low']:.0%}-{remesh['high']:.0%} of its faces kept")
    return (f"  remeshed          each piece on its own, {how}"
            + (f", breaks opened up to {remesh['gap']:g}" if remesh.get("gap") else "")
            + (f", jitter {remesh['jitter']:g}" if remesh.get("jitter") else "")
            + "\n                    (data/remesh.py): the breaks no longer share their "
              "vertices; scored on the remeshed pieces")


_PLACEMENT_LINES = {
    "global": "global: one least-squares solve over every embedding match",
    "checked": "checked: from the pair fits the chain agrees with, the anchor held\n"
               "                   (assembly/placement.py)",
}


def _assembly_lines(assembly: Dict[str, float], by_category: Dict[str, Dict],
                    scenes: int, placement: Optional[str] = None) -> List[str]:
    """The assembly block of the report: the benchmark's scores, per scene."""
    if not assembly:
        return ["  assembly: no scene could be scored"]
    # A file from before v7 names no placement: the global solve was the only one.
    placement = placement or "global"
    matches = f"    matches/scene  {assembly.get('matches', float('nan')):.0f}"
    if "verified_matches" in assembly:
        matches += f"   ({assembly['verified_matches']:.0f} in the verified pair fits)"
    lines = ["", f"  assembly ({scenes} scenes, world units, per-scene means; largest "
                 f"fragment set to its\n  true pose, the other fragments scored):",
             f"    placement      {_PLACEMENT_LINES.get(placement, placement)}",
             f"    RMSE(T)        {assembly.get('rmse_t', float('nan')):.4f}",
             f"    Chamfer (CD)   {assembly.get('chamfer', float('nan')):.5f}   "
             f"(whole shape; per part {assembly.get('part_chamfer', float('nan')):.5f})",
             f"    part accuracy  {assembly.get('part_accuracy', float('nan')):.3f}   "
             f"(Chamfer < 0.01 per fragment)",
             f"    geodesic       {assembly.get('geodesic_deg', float('nan')):.2f} deg   "
             f"Euler RMSE {assembly.get('euler_rmse_deg', float('nan')):.2f} deg   "
             f"(per scene, as the benchmark averages)",
             matches]
    if "matched_share" in assembly:
        lines.append(f"    reached        {assembly['matched_share']:.3f}   (per scene: the "
                     f"share of its scored fragments the chain placed)")
    if len(by_category) > 1:
        width = max([len("category")] + [len(name) for name in by_category])
        verified = any("verified_matches" in row for row in by_category.values())
        lines.append(f"    {'category':<{width}}{'scenes':>7}{'PA':>8}{'RMSE(T)':>10}{'CD':>10}"
                     f"{'part CD':>10}{'geo':>8}{'matches':>9}"
                     + (f"{'verified':>9}" if verified else ""))
        for name, row in sorted(by_category.items(),
                                key=lambda kv: -kv[1].get("part_accuracy", 0.0)):
            lines.append(f"    {name:<{width}}{row['scenes']:>7}"
                         f"{row.get('part_accuracy', float('nan')):>8.3f}"
                         f"{row.get('rmse_t', float('nan')):>10.4f}"
                         f"{row.get('chamfer', float('nan')):>10.5f}"
                         f"{row.get('part_chamfer', float('nan')):>10.5f}"
                         f"{row.get('geodesic_deg', float('nan')):>8.2f}"
                         f"{row.get('matches', float('nan')):>9.0f}"
                         + (f"{row.get('verified_matches', float('nan')):>9.0f}"
                            if verified else ""))
    return lines


def _report_category_gap(summary: Dict, config: Config, spread: float = 15.0) -> None:
    """
    One line, only when the categories actually disagree.

    A full table every epoch is noise; silence when the spread is real is
    worse. The threshold is on the gap between the worst and best category, in
    degrees, because that is the quantity that decides whether the mean is
    telling the truth about the model or about the category mix. When
    balancing is off and the gap is large, the mean is partly a statement
    about which categories happen to be numerous.
    """
    breakdown = summary.get("by_category")
    if not breakdown or len(breakdown) < 2:
        return
    ordered = sorted(breakdown.items(), key=lambda kv: -kv[1]["geodesic_deg"])
    worst_name, worst = ordered[0]
    best_name, best = ordered[-1]
    gap = worst["geodesic_deg"] - best["geodesic_deg"]
    if gap < spread:
        return
    print(f"  val    by category: worst {worst_name} {worst['geodesic_deg']:.1f}deg "
          f"(n={worst['fragments']}), best {best_name} {best['geodesic_deg']:.1f}deg "
          f"(n={best['fragments']}), spread {gap:.1f}deg")
    if config.balance == "none":
        print(f"         balance=none, so the mean above is weighted by how many "
              f"shapes each category happens to have.")


def _report_dropped(train_summary: Dict, val_summary: Dict,
                    repaired: Optional[Dict[str, list]] = None) -> None:
    """
    Name what was dropped, not just how much.

    A sample that fails every epoch has been removed from the dataset. Counting
    batches hides it -- a batch of four with one unusable item still collates
    and reports nothing -- and even a count hides *which* items, which is what
    turns "3 dropped" into a diagnosable fact.
    """
    repaired = repaired or {}
    for label, summary in (("train", train_summary), ("val", val_summary)):
        names = summary.get("dropped_names") or []
        if summary.get("dropped"):
            shown = ", ".join(names[:3])
            more = f" (+{summary['dropped'] - len(names[:3])} more)" if summary["dropped"] > 3 else ""
            print(f"  {label}: {summary['dropped']} sample(s)/batch(es) unusable: {shown}{more}")
        if summary.get("skipped"):
            print(f"  {label}: {summary['skipped']} of {summary.get('attempted', '?')} "
                  f"batch(es) contributed nothing")
        if summary.get("oom_recovered"):
            print(f"  {label}: {summary['oom_recovered']} batch(es) ran out of memory "
                  f"and fitted on the retry with gradient checkpointing -- kept, "
                  f"at the cost of a second forward.")
        if summary.get("oom"):
            print(f"  {label}: {summary['oom']} batch(es) did not fit even with "
                  f"gradient checkpointing and were skipped. A handful is "
                  f"survivable; more than that means the largest objects are being "
                  f"dropped from training: lower --micro_batch_scenes (1 is the "
                  f"floor), or --hidden_channels.")
        if summary.get("nonfinite"):
            print(f"  {label}: {summary['nonfinite']} batch(es) produced a "
                  f"non-finite loss or gradient and were dropped from the step. "
                  f"This is a defect, not a capacity limit -- run "
                  f"`python -m scripts.check_scene --scene <name> --locate` on "
                  f"the named samples. Repeat offenders are effectively excluded "
                  f"from training.")
        if summary.get("nonfinite_steps"):
            print(f"  {label}: {summary['nonfinite_steps']} optimizer step(s) had a "
                  f"non-finite gradient after averaging and were not applied.")
        if summary.get("repaired_faces") or summary.get("zero_normals"):
            worst = ", ".join(f"{key} ({count})" for key, count in repaired.get(label, [])[:3])
            print(f"  {label}: repaired {summary.get('repaired_faces', 0):,} zero-area "
                  f"face(s) and {summary.get('zero_normals', 0):,} zero-length vertex "
                  f"normal(s) -- set to 0, not NaN" + (f"; most in {worst}" if worst else ""))


def _resume_recipe(config: Config, out_dir: Path) -> str:
    """
    The exact next step, printed at the moment it becomes relevant.

    On Kaggle the checkpoint does not stay where it was written: the session's
    ``/kaggle/working`` becomes a *dataset*, mounted read-only under
    ``/kaggle/input`` in the next session. So "just rerun it" is wrong advice
    there, and getting it wrong costs a whole session to discover.
    """
    kaggle = str(out_dir).startswith("/kaggle")
    if not kaggle:
        return (f"  To continue: rerun the same command with --resume auto (the "
                f"default) -- not --resume none, which starts over. It loads "
                f"{out_dir / 'last.pt'} and picks up where it stopped.")
    return (
        "  To continue in the next Kaggle session:\n"
        "    1. Save this notebook's version so /kaggle/working becomes an output.\n"
        "    2. In the new session, add that output as an input dataset.\n"
        "    3. Rerun the same command, pointed at it:\n"
        "         --resume /kaggle/input/<the-output-name> "
        "--checkpoint_dir /kaggle/working/vgat\n"
        "  --checkpoint_dir must stay under /kaggle/working -- /kaggle/input is\n"
        "  read-only, and a run that cannot write its checkpoint discovers that\n"
        "  hours in."
    )


def _check_writable(out_dir: Path) -> None:
    """
    Prove the checkpoint directory is writable *now*, not after eleven hours.

    On Kaggle the obvious mistake is pointing ``out_dir`` at ``/kaggle/input``,
    which is mounted read-only. Nothing complains until the first checkpoint.

    The probe writes a real file rather than checking permission bits, because
    Kaggle notebooks run as root and root ignores the bits -- what actually
    stops the write there is the read-only *mount*, which returns EROFS to
    everyone.
    """
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        probe = out_dir / ".write_probe"
        probe.write_text("ok")
        probe.unlink()
    except OSError as error:
        raise RuntimeError(
            f"cannot write checkpoints to {out_dir} ({error}). On Kaggle, "
            f"out_dir must be under /kaggle/working -- /kaggle/input is "
            f"read-only. Use resume_from to *load* from an input dataset."
        ) from error


# ==========================================================================
# Preflight
# ==========================================================================


def preflight(config: Config, samples: int = 12, timed_batches: int = 6) -> bool:
    """
    Everything that can go wrong on a new machine, checked in a few minutes.

    Run this before committing a session. The local test suite proves the maths
    and the plumbing, but it runs on synthetic meshes on CPU, and none of the
    failures that actually cost a Kaggle session are visible from there: a
    dataset path that finds nothing, an official split file that is absent so
    the run silently uses a hashed one, a 83,039-vertex fragment that fits in
    the tests' imagination but not in 16 GB, an epoch that turns out to take
    four hours.

    Returns True if it is safe to train. Prints what is wrong and returns False
    if not -- and prints the *measured* epoch time and session count either way,
    because that is the number that decides whether the plan is workable and it
    cannot be guessed in advance.
    """
    import torch

    print("=" * 74)
    print("PREFLIGHT")
    print("=" * 74)
    problems: List[str] = []
    warnings: List[str] = []

    # -- 1. environment ----------------------------------------------------
    print("\n[1/7] environment")
    print(f"  torch {torch.__version__}   cuda available: {torch.cuda.is_available()}")
    devices = torch.cuda.device_count()
    for i in range(devices):
        properties = torch.cuda.get_device_properties(i)
        print(f"  gpu {i}: {properties.name}  "
              f"{properties.total_memory / 1e9:.1f} GB")
    if devices == 0:
        warnings.append("no GPU visible -- training will run on CPU and be "
                        "far too slow for a real dataset")
    requested = devices if config.devices < 0 else config.devices
    if requested > devices:
        problems.append(f"devices={config.devices} but only {devices} GPU(s) visible")
    # With several GPUs the worker count is per *process*, so the machine runs
    # `workers * devices` of them plus one main process each. Comparing the
    # per-rank number to the CPU count understates it by the world size, which
    # on a 2-GPU 4-CPU Kaggle box is the difference between "fine" and
    # oversubscribed -- and this pipeline builds scenes in the workers, so
    # contention there shows up directly as epoch time.
    world = max(requested, 1)
    cpus = os.cpu_count() or 2
    total_workers = config.workers * world
    print(f"  cpus: {cpus}   dataloader workers: {config.workers}"
          + (f" x {world} ranks = {total_workers}" if world > 1 else ""))
    if total_workers + world > cpus:
        warnings.append(
            f"{total_workers} dataloader workers plus {world} training "
            f"process(es) on {cpus} cpus is oversubscribed. Scene building is "
            f"CPU-bound here, so this comes straight off epoch time; try "
            f"--num_workers {max((cpus - world) // world, 1)}."
        )

    # -- 2. output location ------------------------------------------------
    print("\n[2/7] checkpoint directory")
    try:
        _check_writable(Path(config.out_dir))
        print(f"  {config.out_dir}  writable")
    except RuntimeError as error:
        problems.append(str(error))
        print(f"  {config.out_dir}  NOT WRITABLE")
    resume = _resume_path(config, Path(config.out_dir) / "last.pt")
    print(f"  resume source: {resume if resume else 'none -- this starts from scratch'}")

    # -- 3. dataset --------------------------------------------------------
    print("\n[3/7] dataset")
    try:
        train_set = BreakingBadScenes(config, "train", epoch_seed=0)
        val_set = BreakingBadScenes(config, "val", epoch_seed=0)
    except FileNotFoundError as error:
        print(f"  FAILED: {error}")
        # Two different failures reach here and they need opposite advice. If no
        # scenes were found at all, --root is wrong. If scenes were found but a
        # split came out empty, --root is right and the split is the problem --
        # telling someone to fix a correct path sends them the wrong way.
        if "no scenes left in split" in str(error):
            print("\n  The dataset was found, so --root_dir is right. Either the")
            print("  official split lists no object present here, or there are")
            print("  too few objects for the hashed fallback to fill every split.")
        else:
            print("\n  --root_dir must point at the directory *containing* the subset")
            print("  folders, e.g. /kaggle/input/breaking-bad, not at one object.")
        return False
    print(f"  objects: {len(train_set.scenes)} train / {len(val_set.scenes)} val")
    print(f"  samples: {len(train_set)} train / {len(val_set)} val "
          f"({config.modes_per_scene} modes per object)")
    print("\n".join(_fragment_banner(config, train_set, val_set)))
    if train_set.official:
        print("  split:   official Breaking Bad lists")
    else:
        warnings.append("no official split file found -- falling back to a "
                        "hashed split. Results will not be comparable to "
                        "published numbers. Check that data_split/ is present.")
        print("  split:   HASHED (no official list found)")

    train_objects = {entry.key for entry in train_set.scenes}
    val_objects = {entry.key for entry in val_set.scenes}
    overlap = train_objects & val_objects
    if config.split_by == "object":
        print(f"  held out: whole SHAPES ({len(val_objects)} val objects unseen "
              f"in training)")
        if overlap:
            problems.append(f"{len(overlap)} object(s) appear in BOTH train and "
                            f"val -- validation would be measuring memorisation")
    else:
        # Here the overlap is the design, so the thing to verify is the other
        # half: that no BREAK PATTERN is shared. Objects in val but not in
        # train would mean the pool was built wrong.
        shared_modes = set(train_set.items) & set(val_set.items)
        print(f"  held out: BREAK PATTERNS ({len(overlap)} of {len(val_objects)} "
              f"val objects also in train, by design)")
        print(f"            this measures unseen fractures of KNOWN shapes -- "
              f"an easier question\n            than the benchmark's; do not "
              f"report it as an object-split result.")
        if shared_modes:
            problems.append(
                f"{len(shared_modes)} (object, mode) pair(s) appear in both "
                f"train and val -- the fracture split is not disjoint")
        if val_objects - train_objects:
            warnings.append(
                f"{len(val_objects - train_objects)} val object(s) are absent "
                f"from train, so part of this validation set is still an "
                f"unseen-shape test and the two effects are mixed")

    # -- 4. build real samples --------------------------------------------
    print(f"\n[4/7] building {samples} real scenes")
    built, unusable, sizes = [], [], []
    began = time.time()
    for index in np.linspace(0, max(len(train_set) - 1, 0), samples).astype(int):
        item = train_set[int(index)]
        if isinstance(item, Skipped):
            unusable.append(item)
            continue
        built.append(item)
        vertices = sum(len(f.target_vertices) for f in item.fragments)
        if train_set.segmenting:
            # Picked on the device from the head's prediction; the true break
            # it is trained toward bounds them.
            tokens = min(int(item.breaks.sum()) if item.breaks is not None else 0,
                         config.tokens_per_scene)
        else:
            tokens = sum(len(f.token_vertices) for f in item.fragments)
        sizes.append((vertices, tokens, len(item.fragments)))
    build_time = (time.time() - began) / max(samples, 1)
    if not built:
        print("  FAILED: not one sample could be built")
        return False
    vertices = np.array([s[0] for s in sizes])
    tokens = np.array([s[1] for s in sizes])
    fragments = np.array([s[2] for s in sizes])
    print(f"  built {len(built)}/{samples} in {build_time * 1000:.0f} ms each")
    print(f"  fragments/scene  min {fragments.min()}  median "
          f"{int(np.median(fragments))}  max {fragments.max()}")
    print(f"  vertices/scene   min {vertices.min():,}  median "
          f"{int(np.median(vertices)):,}  max {vertices.max():,}")
    print(f"  tokens/scene     min {tokens.min()}  median "
          f"{int(np.median(tokens))}  max {tokens.max()}  "
          f"(budget {config.tokens_per_scene})"
          + ("\n                   (the fracture head picks them on the device; counted "
             "here: the true break it learns, capped at the budget)"
             if train_set.segmenting else ""))

    # How far cross-fragment information can travel by the last layer.
    #
    # A cross layer writes only to token vertices -- sampled from the fracture
    # surface, where the matching works -- and each intra layer *after* the
    # last cross layer carries what they heard one hop further along the mesh,
    # to the break vertices that were not sampled. This measures the reach on
    # the real meshes rather than assuming it, because the answer depends on
    # how the fracture surface is shaped and cannot be guessed.
    trailing = 0
    for kind in reversed(list(config.schedule)):
        if kind != "intra":
            break
        trailing += 1
    reached = _token_reach(
        [_true_tokens(item) for item in built] if train_set.segmenting else built,
        max(trailing, 1) + 1)
    token_share = 100 * tokens.sum() / max(vertices.sum(), 1)
    spread = "  ".join(f"+{h}: {100 * r:.0f}%" for h, r in enumerate(reached, start=1))
    print(f"  cross-fragment reach   tokens alone: {token_share:.0f}%   {spread}")
    has_cross = "cross" in config.schedule
    if not has_cross:
        print("    no cross layer: every fragment is described on its own (the ablation)")
    elif trailing:
        print(f"    {trailing} intra layer(s) follow the last cross layer, so "
              f"{100 * reached[trailing - 1]:.0f}% of vertices end the network "
              f"having heard from another fragment")
    else:
        print("    no intra layer follows the last cross layer")
    if has_cross and trailing == 0:
        warnings.append(
            f"no intra layer follows the last cross layer, so only the "
            f"{100 * tokens.sum() / vertices.sum():.0f}% of vertices that are "
            f"tokens carry the last round of cross-fragment information into "
            f"the embedding. Append 'intra' to --schedule to propagate it."
        )
    if unusable:
        print(f"  {len(unusable)} unusable: "
              f"{', '.join(u.key for u in unusable[:3])}")
    if tokens.max() == 0:
        problems.append("every scene produced ZERO cross-fragment tokens -- the "
                        "fracture mask is empty, so the cross layers do nothing. "
                        + ("The true break the fracture head learns is empty: check the "
                           "data." if train_set.segmenting else
                           "Check --label_method and --sharp_threshold."))
    elif np.median(tokens) < 16:
        warnings.append(f"median {int(np.median(tokens))} tokens/scene is very "
                        f"low; the cross-fragment layers have little to attend over")

    # -- 5. forward and backward on the biggest ---------------------------
    print("\n[5/7] forward + backward on the largest sampled scene")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = build_model(config).to(device)
    criterion = build_criterion(config)
    biggest = built[int(np.argmax(vertices))]
    total_memory = (torch.cuda.get_device_properties(0).total_memory / 1e9
                    if device.startswith("cuda") else 0.0)

    # Try the configured batch size, then halve until something fits. Reporting
    # "out of memory" alone leaves the useful question unanswered; the number
    # that is actually wanted is the largest batch this card can take, and it
    # costs seconds to measure rather than a session to discover.
    fitted, peak, report = 0, 0.0, {}
    batch = loss = None
    for candidate in _halvings(config.batch_size):
        batch, _ = _collate_samples([biggest] * candidate)
        batch = _to_device(batch, device)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            loss, report, _ = _forward(model, batch, criterion, config)
            if loss.requires_grad:          # no cluster at all: nothing to train on
                loss.backward()
        except torch.cuda.OutOfMemoryError:
            # `loss` must go too, not just `batch`. If the OOM landed in
            # `backward` rather than the forward, `loss` is bound and holds the
            # entire autograd graph of the candidate that just failed -- which
            # would then still be resident while the *next*, smaller candidate
            # is measured, inflating its peak and possibly failing it too.
            model.zero_grad(set_to_none=True)
            batch = loss = report = None
            torch.cuda.empty_cache()
            print(f"  micro_batch_scenes={candidate}: out of memory")
            continue
        peak = (torch.cuda.max_memory_allocated() / 1e9
                if device.startswith("cuda") else 0.0)
        fitted = candidate
        print(f"  micro_batch_scenes={candidate}: fits"
              + (f", peak {peak:.2f} GB of {total_memory:.1f} GB "
                 f"({100 * peak / total_memory:.0f}%)" if peak else ""))
        break

    if fitted == 0:
        problems.append(
            f"out of memory even at micro_batch_scenes=1 on a "
            f"{total_memory:.0f} GB card. Try, in this order: "
            + ("" if config.grad_checkpointing else
               "--grad_checkpointing True (recomputes every layer in the backward "
               "pass, the largest saving), then ")
            + f"a smaller --hidden_channels (every edge activation scales with "
            f"it), then --tokens_per_scene 1024 (the cross-attention cost is "
            f"quadratic in this)."
        )
        _summarise(problems, warnings)
        return False
    if fitted < config.batch_size:
        problems.append(
            f"micro_batch_scenes={config.batch_size} does not fit; {fitted} does. "
            f"Use --micro_batch_scenes {fitted}: --batch_size stays the scenes per "
            f"optimizer step, and the step is identical on all four geometric "
            f"terms -- passes are weighted by fragment count -- at a little "
            f"speed. The contrastive term differs by construction: its negatives "
            f"come from the pass, so smaller passes give it within-scene "
            f"negatives only, which is the confusion set matching actually faces."
        )
    if peak and peak > 0.65 * total_memory:
        # Only the pass size is suggested: --batch_size, the scenes per
        # optimizer step, stays, so the suggestion changes the memory and not
        # the optimisation.
        safer = max(fitted // 2, 1)
        warnings.append(
            f"peak memory is {100 * peak / total_memory:.0f}% of the card on the "
            f"largest of {samples} sampled scenes -- and the dataset's largest "
            f"single fragment is 83,039 vertices, several times anything sampled "
            f"here. Training catches an OOM and skips the batch and reports the "
            f"count; if that count is more than a percent or so of an epoch, the "
            f"largest objects are being dropped from training, which biases the "
            f"result. Then use "
            + (f"--micro_batch_scenes {safer}" if safer < fitted else "")
            + (" or " if safer < fitted and not config.grad_checkpointing else "")
            + ("--grad_checkpointing True" if not config.grad_checkpointing else "")
            + (f"; the optimizer step keeps its "
               f"{config.batch_size * config.accumulate} scenes per GPU."
               if safer < fitted else ".")
        )

    parameters = sum(p.numel() for p in model.parameters())
    print(f"  parameters {parameters:,}   worst case tested: "
          f"{fitted} x the largest sampled scene")
    # The vertex count that was *proved* to fit, which is the number the
    # training loop needs to skip the batches that will not. Reported rather
    # than inferred, because the alternative is discovering it as an
    # out-of-memory error hours into a session -- which is how this got here.
    fitted_vertices = int(vertices.max()) * fitted
    suggested = int(fitted_vertices * 0.95)
    print(f"  largest batch proved to fit: {fitted_vertices:,} vertices"
          + (f"   -- pass --max_vertices_per_batch {suggested}"
             if not config.max_vertices_per_batch else ""))
    if not config.max_vertices_per_batch:
        # A note, no longer a warning. A batch that does not fit is retried
        # with gradient checkpointing and skipped only if that fails too, on
        # one GPU or several -- the run survives it either way. The limit just
        # saves the two doomed attempts.
        print(f"  (a larger batch that runs out of memory is retried with "
              f"gradient checkpointing, then skipped; --max_vertices_per_batch "
              f"{suggested} skips such batches before attempting them)")
    dead = [n for n, p in model.named_parameters()
            if p.grad is None or p.grad.abs().sum() == 0]
    # Release step 5's batch and autograd graph before step 6 allocates its own.
    # Without this the checks compete for the card and step 6 dies on an OOM
    # that says nothing about the model -- a preflight that fails for its own
    # reasons is worse than no preflight.
    del batch, loss
    model.zero_grad(set_to_none=True)
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    if dead:
        warnings.append(f"{len(dead)} parameter(s) got no gradient: "
                        f"{', '.join(dead[:4])}")
        print(f"  {len(dead)} parameter(s) without gradient")
    else:
        print("  every parameter received gradient")

    # -- 6. loss at initialisation ----------------------------------------
    print("\n[6/7] loss at initialisation, against chance")
    # Never larger than what step 5 proved fits. An earlier version used
    # `fitted * 2`, reasoning that `no_grad` stores no autograd graph and so
    # costs a fraction -- true, but a guess, and preflight is the one place that
    # must not guess about memory. It duly died on a card where `fitted` was 2.
    #
    # The `try` is the belt to that brace: this step measures the loss, not the
    # memory, so if it runs out anyway it must shrink and carry on rather than
    # take the whole report down with it.
    # Averaged over *every* scene built in step 4, not just one batch.
    #
    # This is what makes the check worth having. The rotation angle of a random
    # rotation has a standard deviation of 37 deg, so the mean over one batch of
    # two scenes -- about a dozen fragments -- carries a standard error of
    # 10.7 deg. A check with that much noise cannot tell chance from 20 deg off
    # chance, which is most of what it is for. Over twelve scenes the standard
    # error is ~4.4 deg, and the scenes are already built and paid for.
    report, fragments = {}, 0
    chunk = max(fitted, 1)
    for start in range(0, len(built), chunk):
        plain = None
        try:
            plain, _ = _collate_samples(built[start:start + chunk])
            with torch.no_grad():
                _, piece, _ = _forward(model, _to_device(plain, device),
                                       criterion, config, score=True)
            # Fragment-weighted, the same way `run_epoch` aggregates, so the
            # average does not over-count scenes that happen to be small.
            weight = _loss_fragments(plain, config)
            for name, value in piece.items():
                report[name] = report.get(name, 0.0) + value * weight
            fragments += weight
        except torch.cuda.OutOfMemoryError:
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        finally:
            plain = None
    if fragments:
        report = {name: total / fragments for name, total in report.items()}
        print(f"  averaged over {len(built)} scenes / {fragments} fragments "
              f"(+-{37.0 / math.sqrt(fragments):.1f} deg noise on rotation)")
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    if not report:
        problems.append("could not evaluate the loss at initialisation even on "
                        "a single scene -- something is wrong beyond batch size.")
        _summarise(problems, warnings)
        return False
    print(f"  {format_losses(report)}")
    print(f"  rotation {report.get('rotation_degrees', float('nan')):.1f} deg "
          f"(chance {CHANCE['geodesic_deg']:.1f})   "
          f"normal {report.get('normal', float('nan')):.3f} (1.0)   "
          f"face {report.get('face', float('nan')):.3f} (2.0)")
    # An untrained embedding matches next to nothing, so almost every fragment
    # keeps a rotation unrelated to its true one and these read near chance.
    print("  (the rotations fitted from an untrained embedding's matches: near chance)")
    for complaint in check_initial_losses(report):
        problems.append(f"loss at init: {complaint}")
    if "embedding" not in report:
        problems.append("no embedding term -- these scenes produced no "
                        + ("vertex within --contact_radius of another piece's"
                           if config.contact_radius > 0 else "coincidence clusters")
                        + ", so there is nothing to train on "
                        "and stage two has nothing to match on")

    # -- 7. speed ----------------------------------------------------------
    # Time at the size step 5 *proved* fits, never at the configured one. Timing
    # at a size already shown to OOM makes this step die for preflight's own
    # reasons and throws away the whole report -- which is exactly the failure
    # step 6 had, in a second place.
    timing_batch = max(min(config.batch_size, fitted), 1)
    print(f"\n[7/7] timing {timed_batches} training steps at "
          f"micro_batch_scenes={timing_batch}"
          + (f" (not {config.batch_size} -- that did not fit)"
             if timing_batch != config.batch_size else ""))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=timing_batch, shuffle=True,
        collate_fn=_collate_samples, num_workers=config.workers,
    )
    model.train()
    began, done, skipped = time.time(), 0, 0
    for index, (batch, _) in enumerate(loader):
        if batch is None:
            continue
        try:
            batch = _to_device(batch, device)
            loss, _, _ = _forward(model, batch, criterion, config)
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
        except torch.cuda.OutOfMemoryError:
            # Step 5 measured the largest *sampled* scene; the loader draws from
            # the whole set, where the largest single fragment is 83k vertices.
            # Training skips such a batch rather than dying, so preflight must
            # too -- otherwise it reports a failure the real run would survive.
            skipped += 1
            batch = loss = None
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        finally:
            batch = loss = None
        optimizer.zero_grad(set_to_none=True)
        done += 1
        if done >= timed_batches:
            break
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    if done == 0:
        problems.append(
            f"every one of the first {skipped} batches ran out of memory at "
            f"micro_batch_scenes={timing_batch}, even though {fitted} copies of "
            f"the largest sampled scene fit. Real scenes are bigger than the "
            f"sample; lower --micro_batch_scenes or --tokens_per_scene, or turn "
            f"on --grad_checkpointing True."
        )
        _summarise(problems, warnings)
        return False
    if skipped:
        warnings.append(
            f"{skipped} of the first {done + skipped} batches ran out of memory "
            f"and were skipped. Training survives this by design, but that rate "
            f"means the largest objects are being dropped from training -- lower "
            f"--micro_batch_scenes (the step keeps its --batch_size scenes) or "
            f"turn on --grad_checkpointing True."
        )
    per_step = (time.time() - began) / max(done, 1)

    # An epoch is train *and* validation, and leaving the second one out was a
    # 15% under-estimate on the real run -- 362 val batches at 0.71 it/s is
    # 8.5 minutes on top of every epoch. Measured rather than assumed, because
    # validation runs under `no_grad` and is not simply "the same but cheaper".
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=timing_batch, shuffle=False,
        collate_fn=_collate_samples, num_workers=config.workers,
    )
    model.eval()
    val_began, val_done = time.time(), 0
    with torch.no_grad():
        for batch, _ in val_loader:
            if batch is None:
                continue
            _forward(model, _to_device(batch, device), criterion, config)
            val_done += 1
            if val_done >= max(timed_batches // 2, 2):
                break
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    val_per_step = (time.time() - val_began) / max(val_done, 1)

    world = max(requested, 1)
    steps = (config.steps_per_epoch if config.steps_per_epoch > 0
             else math.ceil(len(train_set) / (timing_batch * world)))
    val_steps = math.ceil(len(val_set) / (timing_batch * world))
    epoch_seconds = per_step * steps + val_per_step * val_steps
    total_seconds = epoch_seconds * config.epochs
    sessions = math.ceil(total_seconds / (config.max_hours * 3600))
    print(f"  {per_step:.2f} s/step train, {val_per_step:.2f} s/step val")
    print(f"  {steps} train + {val_steps} val steps/epoch per GPU at "
          f"micro_batch_scenes={timing_batch} on {world} device(s) "
          f"-> ~{_hms(epoch_seconds)}/epoch"
          + ("  (--steps_per_epoch)" if config.steps_per_epoch > 0 else "  (one pass)"))
    if timing_batch != config.batch_size:
        print(f"  (--batch_size does not change this: it sets how often the "
              f"optimizer steps, not how many forward/backward passes run)")
    print(f"  {config.epochs} epochs -> ~{_hms(total_seconds)} "
          f"= {sessions} session(s) at {config.max_hours:g}h")
    if world > 1:
        # Measured in one process on one GPU. With several, every optimizer
        # step also all-reduces the gradient (a few milliseconds at this model
        # size) and the processes contend for the same CPUs to build scenes.
        # On the earlier two-GPU run the total gap was about 45%.
        print(f"  measured on 1 GPU -- with {world} processes expect roughly "
              f"{_hms(epoch_seconds * 1.45)}/epoch "
              f"({_hms(total_seconds * 1.45)} total)")
    if epoch_seconds > config.max_hours * 3600:
        warnings.append(
            f"one epoch (~{_hms(epoch_seconds)}) is longer than a session. That "
            f"works -- mid-epoch checkpoints every "
            f"{config.checkpoint_every_minutes:g} min cover it -- but no epoch "
            f"will ever complete, so val metrics never update. Consider fewer "
            f"--modes_per_scene."
        )

    return _summarise(problems, warnings)


def _halvings(start: int) -> List[int]:
    """``4 -> [4, 2, 1]``: the batch sizes to try, largest first."""
    sizes, value = [], max(int(start), 1)
    while value >= 1:
        sizes.append(value)
        if value == 1:
            break
        value //= 2
    return sizes


def _summarise(problems: List[str], warnings: List[str]) -> bool:
    print("\n" + "=" * 74)
    for warning in warnings:
        print(f"  [warn]  {warning}")
    for problem in problems:
        print(f"  [STOP]  {problem}")
    if problems:
        print("\n  NOT ready to train -- fix the [STOP] items above.")
        print("=" * 74)
        return False
    print("\n  ready to train." + ("  Read the warnings first." if warnings else ""))
    print("=" * 74)
    return True


def _true_tokens(sample):
    """``sample`` with its true break as its tokens -- for preflight's reach,
    when the network picks its own (a fracture head) from what it predicts."""
    if sample.breaks is None:
        return sample
    offsets = np.cumsum([0] + [len(f.target_vertices) for f in sample.fragments])
    fragments = [f._replace(token_vertices=np.flatnonzero(sample.breaks[a:b]))
                 for f, a, b in zip(sample.fragments, offsets[:-1], offsets[1:])]
    return sample._replace(fragments=fragments)


def _token_reach(samples, hops: int) -> List[float]:
    """
    Fraction of vertices within 1..`hops` mesh edges of a cross-fragment token.

    The number that says how far the schedule's trailing intra layers carry
    the last cross layer's information: a cross layer writes only to tokens,
    and each intra layer after it spreads that one hop further along the mesh.

    Averaged over the sampled scenes, weighted by size, so one large scene does
    not get the same say as one small one.
    """
    import torch

    totals = [0] * max(hops, 1)
    vertices = 0
    for sample in samples:
        batch, _ = _collate_samples([sample])
        n = int(batch.vertex_fragment.numel())
        if n == 0 or batch.token_index is None:
            continue
        src, dst = batch.edge_index[0], batch.edge_index[1]
        reach = torch.zeros(n, dtype=torch.bool)
        reach[batch.token_index] = True
        for hop in range(max(hops, 1)):
            # One round of messages along real mesh edges, matching what an
            # intra layer moves.
            reach = reach | torch.zeros(n, dtype=torch.bool).index_put_(
                (dst[reach[src]],), torch.ones(1, dtype=torch.bool), accumulate=False)
            totals[hop] += int(reach.sum())
        vertices += n
    if not vertices:
        return [0.0] * max(hops, 1)
    return [t / vertices for t in totals]
