"""
V9's texture-blind training (``--remesh_rough``,
:func:`reassembly.data.remesh.roughen_pieces`): each perturbed piece's intact
surface roughened toward its own break's roughness, the break left where it
is, no face turned over, and every number V8 drew still drawn when it is off.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from reassembly.data.remesh import (Remesh, break_masks, check_augment,  # noqa: E402
                                    remesh_scene, roughen_pieces, roughness)
from reassembly.mesh.topology import vertex_normals  # noqa: E402
from reassembly.training import BreakingBadScenes  # noqa: E402

from test_sim2real import _pieces, _turned  # noqa: E402
from test_training_recovery import _config, _dataset  # noqa: E402


def _medians(vertices, faces, breaks):
    out = []
    for v, f, mask in zip(vertices, faces, breaks):
        rough = roughness(v, f)
        out.append((float(np.median(rough[~mask])), float(np.median(rough[mask]))))
    return out


def _sheet(n=16, fold=0.0):
    """An n x n grid on the unit square, folded along x = 0.5 by ``fold`` radians."""
    x, y = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n), indexing="ij")
    z = np.where(x > 0.5, (x - 0.5) * np.tan(fold), 0.0)
    v = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    index = np.arange(n * n).reshape(n, n)
    a, b = index[:-1, :-1].ravel(), index[1:, :-1].ravel()
    c, d = index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    return v, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.int64)


def test_roughness_is_the_probes_measure():
    v, f = _sheet(fold=0.6)
    rough = roughness(v, f)
    # The probe's own computation: 1 - mean cosine to the neighbours, with V8's normals.
    normals = vertex_normals(v, f)
    from reassembly.mesh.topology import unique_edges

    edges = unique_edges(f, len(v))
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    cosine = (normals[src] * normals[dst]).sum(-1)
    probe = 1.0 - np.bincount(src, cosine, len(v)) / np.bincount(src, minlength=len(v))
    assert np.allclose(rough, probe, atol=1e-12)
    # A plane reads 0; the fold, where the normals turn, does not.
    flat = np.abs(v[:, 0] - 0.5) > 0.15
    assert np.allclose(rough[flat], 0.0, atol=1e-12) and rough[~flat].max() > 0.02
    assert np.allclose(roughness(*_sheet(fold=0.0)), 0.0, atol=1e-12)


def test_the_intact_surface_reaches_the_drawn_share_of_the_breaks_roughness(fractured_solid):
    vertices, faces = _pieces(fractured_solid)
    breaks = break_masks(vertices, vertices)
    before = _medians(vertices, faces, breaks)
    assert all(intact < broken for intact, broken in before)
    rng = np.random.default_rng(0)
    shares = np.random.default_rng(0).uniform(0.0, 1.0, size=len(vertices))
    rough = roughen_pieces(vertices, faces, breaks, rng, 1.0)
    after = _medians(rough, faces, breaks)
    for v0, v1, f, mask, (start, broken), (reached, _), share in zip(
            vertices, rough, faces, breaks, before, after, shares):
        # The break does not move, the intact surface does, and no face turns over.
        assert np.array_equal(v0[mask], v1[mask])
        assert np.abs(v1[~mask] - v0[~mask]).max() > 0
        assert _turned(v0, v1, f) == 0
        target = start + share * (broken - start)
        assert abs(reached - target) <= 0.06 * (target - start) + 1e-9
    # The same generator draws the same pieces.
    again = roughen_pieces(vertices, faces, breaks, np.random.default_rng(0), 1.0)
    assert all(np.array_equal(a, b) for a, b in zip(again, rough))


def test_off_it_moves_nothing_and_draws_nothing(fractured_solid):
    vertices, faces = _pieces(fractured_solid)
    breaks = break_masks(vertices, vertices)
    rng = np.random.default_rng(3)
    same = roughen_pieces(vertices, faces, breaks, rng, 0.0)
    assert all(np.array_equal(a, b) for a, b in zip(same, vertices))
    assert rng.uniform() == np.random.default_rng(3).uniform()
    # In a scene: rough 0 is V8's scene, number for number.
    spec = Remesh(1.0, 1.0, jitter=1e-3, gap=0.2, smooth=3, noise=0.01, deform=0.01)
    v8 = remesh_scene(vertices, faces, np.random.default_rng(0), spec)
    v9 = remesh_scene(vertices, faces, np.random.default_rng(0), spec._replace(rough=0.0))
    assert all(np.array_equal(a, b) for stage in range(4) for a, b in zip(v8[stage], v9[stage]))


def test_in_a_scene_it_comes_last_and_leaves_the_labels_and_positives_alone(fractured_solid):
    vertices, faces = _pieces(fractured_solid)
    spec = Remesh(1.0, 1.0, jitter=1e-3, gap=0.2, smooth=3, noise=0.01, deform=0.01)
    plain = remesh_scene(vertices, faces, np.random.default_rng(0), spec)
    rough = remesh_scene(vertices, faces, np.random.default_rng(0), spec._replace(rough=1.0))
    breaks = break_masks(vertices, plain[0])
    # Closed (the positives) and the surface (the labels) are V8's; only what the
    # model reads changes, and on it only the intact surface.
    for stage in (0, 1):
        assert all(np.array_equal(a, b) for a, b in zip(plain[stage], rough[stage]))
    for a, b, mask in zip(plain[2], rough[2], breaks):
        assert np.array_equal(a[mask], b[mask]) and np.abs(a[~mask] - b[~mask]).max() > 0
    # Without a perturbation, nothing at all.
    stored = remesh_scene(vertices, faces, np.random.default_rng(0), spec._replace(rough=1.0),
                          remesh=False, perturb=False)
    assert all(np.array_equal(a, b) for stage in stored[:3] for a, b in zip(stage, vertices))


def test_a_piece_with_no_break_or_a_smooth_break_is_left_alone(fractured_solid):
    vertices, faces = _pieces(fractured_solid)
    none = [np.zeros(len(v), bool) for v in vertices]
    out = roughen_pieces(vertices, faces, none, np.random.default_rng(0), 1.0)
    assert all(np.array_equal(a, b) for a, b in zip(out, vertices))
    every = [np.ones(len(v), bool) for v in vertices]
    out = roughen_pieces(vertices, faces, every, np.random.default_rng(0), 1.0)
    assert all(np.array_equal(a, b) for a, b in zip(out, vertices))
    # Marking the flat far face as the "break": it is smoother than the rest.
    flat = [np.isclose(np.abs(v[:, 2]), 1.5) for v in vertices]
    out = roughen_pieces(vertices, faces, flat, np.random.default_rng(0), 1.0)
    assert all(np.array_equal(a, b) for a, b in zip(out, vertices))


def test_settings_that_cannot_work_are_refused(tmp_path):
    with pytest.raises(ValueError, match="remesh_rough"):
        check_augment(rough=1.5)
    with pytest.raises(ValueError, match="remesh_rough"):
        check_augment(rough=-0.1)
    root = _dataset(tmp_path / "data")
    with pytest.raises(ValueError, match="give --remesh"):
        _config(root, remesh_rough=0.5)
    _config(root, remesh=(1.0, 1.0), remesh_rough=1.0)


def test_the_training_scenes_get_it_and_validation_only_with_val_remesh(tmp_path):
    root = _dataset(tmp_path / "data")
    config = _config(root, remesh=(1.0, 1.0), remesh_rough=1.0, remesh_jitter=1e-3,
                     contact_radius=0.35)
    train = BreakingBadScenes(config, "train")
    assert train.remesh.rough == 1.0
    assert BreakingBadScenes(config, "val").remesh is None
    validated = BreakingBadScenes(dataclasses.replace(config, val_remesh=True), "val")
    assert validated.remesh.rough == 1.0


def test_a_run_with_it_trains_resumes_and_evaluates(tmp_path, capsys):
    from reassembly import training

    root = _dataset(tmp_path / "data")
    config = _config(root, out_dir=str(tmp_path / "run"),
                     schedule=("intra", "intra", "segment", "global", "cross", "intra"),
                     remesh=(0.5, 0.9), remesh_gap=0.3, remesh_smooth=2, remesh_noise=0.01,
                     remesh_deform=0.01, remesh_jitter=1e-3, remesh_rough=1.0,
                     augment_probability=0.6, contact_radius=0.35, w_consistency=0.5)
    history = training.train(config)
    out = capsys.readouterr().out
    assert len(history) == 1 and (tmp_path / "run" / "best.pt").exists()
    assert "roughened up to 100% of the way to the break's roughness" in out
    # An evaluation does not take the roughening from the checkpoint.
    summary = training.evaluate(config, checkpoint="last.pt", split="val")
    assert "seg_precision" in summary
    # A V8 checkpoint (no remesh_rough saved) is read as rough 0: fine-tuning
    # from it with --init_from starts a new run with this run's data settings.
    tuned = dataclasses.replace(config, out_dir=str(tmp_path / "tuned"), epochs=1,
                                init_from=str(tmp_path / "run" / "best.pt"))
    assert len(training.train(tuned)) == 1
