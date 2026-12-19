"""Inside-the-network analyses of the 400-epoch checkpoint, after the dossier's analysis report (its Section 15),
on V8's own data path and model (V8 is imported, never changed).

usage: python3 analysis400.py V8 CKPT GROUP OUT.json [--limit N] [--parts layers,head,texture]

GROUP is one of the names in GROUPS below. Per scene it runs the network twice (tokens from the head, and the oracle:
tokens on the true break), replaying ReassemblyNet.forward step by step to keep every layer's output and the cross
layers' attention weights, and measures:
  layers   hit rate after every step: for every true-break vertex with a partner (a vertex of another piece within
           RHO in the assembled pose), whether its most similar feature (cosine) among the candidates of the other
           pieces lies within RHO; chance is the share of candidates within RHO. Features: the 128 channel lengths of
           a VN layer, the 32-d descriptor at the end. Candidates: the head's break (p > 0.5), or the true break.
           Attention: the share of a cross-layer token's attention on keys within 0.03 of it in the assembled pose,
           against the share those keys would get uniformly.
  head     the fracture head at 0.5 against the true break (pooled over vertices): recall, false-positive rate,
           precision, AUC; the same after smoothing the probability over mesh neighbours, dropping small islands,
           and other cut-offs; the false positives by distance from the true break.
  texture  the head's false-positive rate and recall when only the intact surface is changed: Laplacian smoothing
           (5 and 20 rounds) or V8's ripple field (data/remesh.py noise_pieces' field) at a fixed amplitude.
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("v8"), p.add_argument("ckpt"), p.add_argument("group"), p.add_argument("out")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--parts", default="layers,head,texture")
args = p.parse_args()
sys.path[:0] = [os.path.join(args.v8, "src"), args.v8]

import torch                                                                     # noqa: E402
from scipy.spatial import cKDTree                                                 # noqa: E402

from reassembly import training                                                   # noqa: E402
from reassembly.data.features import collate, complete_batch                     # noqa: E402
from reassembly.nn.context import select_tokens                                   # noqa: E402
from reassembly.nn.cross import _pair_logits, cross_fragment_index                # noqa: E402
from reassembly.nn.segment import segment_softmax                                 # noqa: E402
from reassembly.mesh.topology import unique_edges, vertex_normals                 # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
RHO, ATT = 0.015, 0.03
W = os.environ["WORK"]          # the campaign work folder (campaign/converted inside)
CONV = f"{W}/campaign/converted"
BB = os.environ["BB"]            # a Breaking Bad root with everyday_compressed
# name: (root, subset, split, official, remesh edge or None, category filter, default count)
GROUPS = {
    "Breaking Bad": (BB, "everyday_compressed", "val", "everyday", 0.015, None, 20),
    "synthetic bones": (f"{CONV}/fractura_iso0.015", "bone_synthetic", "all", "everyday", None, None, 50),
    "Fantastic Breaks": (f"{CONV}/fb_iso0.015", "fantastic_breaks", "all", "everyday", None, None, 30),
    "ceramics (Fractura)": (f"{CONV}/fractura_iso0.015", "fractura_real", "all", "everyday", None, "ceramic", 0),
    "bones (Fractura)": (f"{CONV}/fractura_iso0.015", "fractura_real", "all", "everyday", None, "bone", 0),
    "eggs (Fractura)": (f"{CONV}/fractura_iso0.015", "fractura_real", "all", "everyday", None, "egg", 0),
    "bone_real": (f"{CONV}/fractura_iso0.015", "bone_real", "all", "everyday", None, None, 0),
}
LAYERS = ["input", "intra 3", "intra 6", "global", "cross 1", "intra 7", "cross 2", "intra 8", "cross 3", "intra 9",
          "embedding"]


def make(root, subset, split, official, remesh, label_method="dihedral", max_fragments=20):
    config = dataclasses.replace(training.Config(), root=root, subsets=[subset],
                                 max_fragments=max_fragments, official_subset=official)
    model, config, state, _ = training.load_checkpoint(
        args.ckpt, config, "cpu", override=("subsets", "max_fragments", "official_subset"))
    model.eval()
    config = dataclasses.replace(config, modes_per_scene=None, label_method=label_method)
    return model, config


def dataset_of(config, split, remesh):
    """V8's dataset; with remesh, every piece remeshed isotropically to that edge (as --evaluate --remesh_edge)."""
    from reassembly.data.remesh import Remesh
    spec = Remesh(1.0, 1.0, 0.0, 0.0, edge=(remesh, remesh)) if remesh else None
    return training.BreakingBadScenes(config, split, epoch_seed=0, remesh=spec)


def traced(model, batch, config, token_mask=None):
    """ReassemblyNet.forward, step by step, keeping each step's output and the cross layers' attention."""
    nf = batch.node_features
    x = model.embed(nf)
    if batch.log_scale is not None:
        x = model.scale_gate(x, batch.log_scale[batch.vertex_fragment])
    feats = {"input": invariant(x)}
    intra, cross = iter(model.intra), iter(model.cross)
    context = iter(model.context) if "global" in model.schedule else iter(())
    ni = nc = 0
    attention, logit = {}, None
    token_index, tq, tk = batch.token_index, batch.token_query, batch.token_key
    for kind in model.schedule:
        if kind == "intra":
            x = next(intra)(x, batch.edge_index, batch.edge_attr)
            ni += 1
            feats[f"intra {ni}"] = invariant(x)
        elif kind == "global":
            x = next(context)(x, batch.vertex_fragment, batch.num_fragments)
            feats["global"] = invariant(x)
        elif kind == "segment":
            logit = model.fracture_head(x)
            if token_mask is not None:
                eligible, score = token_mask.bool(), None
            else:
                eligible, score = torch.sigmoid(logit) > config.segment_threshold, logit
            token_index = select_tokens(eligible, nf[:, 0, :], batch.vertex_fragment, batch.fragment_scene,
                                        batch.num_fragments, int(batch.num_scenes), int(config.tokens_per_scene),
                                        score=score)
            tf = batch.vertex_fragment[token_index]
            tq, tk = cross_fragment_index(tf, batch.fragment_scene[tf], int(batch.num_scenes))
        else:
            layer = next(cross)
            nc += 1
            if token_index is None or token_index.numel() == 0:
                feats[f"cross {nc}"] = invariant(x)
                continue
            xt = x[token_index]
            if tq.numel():
                s = layer.invariant(xt)
                logits = _pair_logits(layer.query(s), layer.key(s), tq, tk, layer.heads, layer.head_dim, layer.scale)
                attention[f"cross {nc}"] = segment_softmax(logits, tq, xt.shape[0]).mean(1)
            out = layer(xt, tq, tk)
            x = x.index_add(0, token_index, out - x[token_index])
            feats[f"cross {nc}"] = invariant(x)
    emb = model.embedding(model.readout(x))
    feats["embedding"] = emb
    return feats, logit, token_index, tq, tk, attention


def invariant(f):
    f = f.detach()
    return f.norm(dim=-1) if f.dim() == 3 else f


def hit_rates(feats, positions, piece, queries, candidates):
    """Per layer: hits among the query vertices, and the chance level."""
    out = {}
    tree = cKDTree(positions[candidates])
    cand_idx = np.flatnonzero(candidates)
    near = tree.query_ball_point(positions[queries], RHO)
    qidx = np.flatnonzero(queries)
    chance_num = chance_den = 0
    valid = []
    for k, (q, nb) in enumerate(zip(qidx, near)):
        others = cand_idx[piece[cand_idx] != piece[q]]
        if len(others) == 0:
            continue
        nb = [cand_idx[j] for j in nb if piece[cand_idx[j]] != piece[q]]
        chance_num += len(nb) / len(others)
        chance_den += 1
        valid.append(q)
    valid = np.array(valid, dtype=np.int64)
    if not len(valid):
        return {}, 0.0, 0
    for name in LAYERS:
        f = invariant(feats[name]).float()
        f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
        hits = 0
        for start in range(0, len(valid), 2048):
            qs = valid[start:start + 2048]
            sim = f[qs] @ f[cand_idx].T                                   # (q, candidates)
            same = torch.from_numpy(piece[qs][:, None] == piece[cand_idx][None, :])
            sim[same] = -2.0
            best = cand_idx[sim.argmax(1).numpy()]
            hits += int((np.linalg.norm(positions[best] - positions[qs], axis=1) < RHO).sum())
        out[name] = hits
    return out, chance_num, len(valid)


def attention_ratio(attention, token_index, tq, tk, positions, truth):
    """Per cross layer: (attention share on keys within ATT of the query, uniform share), summed over the tokens on
    the true break that have such keys; and the share of tokens on the true break."""
    res = {}
    if token_index is None or token_index.numel() == 0:
        return res, 0.0, 0
    tok = token_index.numpy()
    q, k = tq.numpy(), tk.numpy()
    d = np.linalg.norm(positions[tok[q]] - positions[tok[k]], axis=1)
    near = d < ATT
    counts = np.bincount(q, minlength=len(tok))
    near_counts = np.bincount(q, weights=near, minlength=len(tok))
    on = truth[tok] & (near_counts > 0)
    for name, alpha in attention.items():
        a = alpha.detach().numpy()
        share = np.bincount(q, weights=a * near, minlength=len(tok))
        res[name] = (float(share[on].sum()), float((near_counts[on] / np.maximum(counts[on], 1)).sum()), int(on.sum()))
    return res, float(truth[tok].sum()), len(tok)


def auc(score, label):
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.sum()
    neg = len(label) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def neighbours(faces, n):
    e = unique_edges(faces, n)
    a = np.concatenate([e[:, 0], e[:, 1]])
    b = np.concatenate([e[:, 1], e[:, 0]])
    return a, b


def smooth(prob, a, b, n, rounds):
    for _ in range(rounds):
        total = prob.copy()
        np.add.at(total, a, prob[b])
        count = np.ones(n)
        np.add.at(count, a, 1)
        prob = total / count
    return prob


def islands(marked, a, b, n, minimum):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    keep = marked[a] & marked[b]
    g = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab[marked], minlength=lab.max() + 1)
    return marked & (sizes[lab] >= minimum)


def ripple(v, f, amplitude, seed, mask):
    """V8's ripple field (data/remesh.py noise_pieces), at a fixed amplitude, on the masked vertices only."""
    from reassembly.data import remesh as rm
    rng = np.random.default_rng(seed)
    omega = rng.normal(0.0, 1.0 / rm.NOISE_LENGTH, (rm.NOISE_TERMS, 3))
    phase = rng.uniform(0.0, 2.0 * np.pi, rm.NOISE_TERMS)
    field = np.sqrt(2.0 / rm.NOISE_TERMS) * np.cos(v @ omega.T + phase).sum(axis=1)
    step = amplitude * field[:, None] * vertex_normals(v, f) * mask[:, None]
    return v + rm._unturned(v, f, step)


def laplace(v, f, rounds, mask):
    from reassembly.data import remesh as rm
    start = v.copy()
    for _ in range(rounds):
        v = v + 0.5 * mask[:, None] * (rm._neighbour_mean(v, f) - v)
    return start + rm._unturned(start, f, v - start)


def scene_inputs(dataset, i, meshes=None, truth=None):
    """The batch of scene i in the assembled pose (identity rotations), its vertices and the true break."""
    if meshes is None:
        meshes = dataset.pieces(i)
    sample = dataset.build(i, rotations=np.repeat(np.eye(3)[None], len(meshes), 0))
    if isinstance(sample, training.Skipped):
        return None
    batch = complete_batch(training._to_device(collate([sample]), "cpu"))
    positions = np.concatenate([np.asarray(m.vertices, float) for m in meshes])
    piece = np.concatenate([np.full(len(m.vertices), k) for k, m in enumerate(meshes)])
    faces, off = [], 0
    for m in meshes:
        faces.append(np.asarray(m.faces) + off)
        off += len(m.vertices)
    t = batch.breaks.bool().numpy() if truth is None else truth
    assert len(t) == len(positions) == batch.node_features.shape[0], (len(t), len(positions))
    return batch, positions, piece, np.concatenate(faces), t


class Replaced(training.BreakingBadScenes):
    """V8's dataset with chosen meshes and true breaks for some items (the texture experiment)."""
    swap = {}

    def meshes(self, i):
        return self.swap[i][0] if i in self.swap else super().meshes(i)

    def breaks(self, i, meshes):
        return self.swap[i][1] if i in self.swap else super().breaks(i, meshes)


def main():
    root, subset, split, official, remesh, category, count = GROUPS[args.group]
    count = args.limit or count
    parts = set(args.parts.split(","))
    model, config = make(root, subset, split, official, remesh)
    dataset = dataset_of(config, split, remesh)
    oracle_config = dataclasses.replace(config, label_method="marked")
    oracle_set = dataset_of(oracle_config, split, remesh)
    items = [i for i in range(len(dataset)) if category is None or f"/{category}" in dataset.key(i).lower()]
    if count and len(items) > count:
        items = [items[k] for k in np.linspace(0, len(items) - 1, count).round().astype(int)]
    print(args.group, len(items), "scenes", flush=True)
    acc = {"hits": {"normal": dict.fromkeys(LAYERS, 0), "oracle": dict.fromkeys(LAYERS, 0)},
           "queries": {"normal": 0, "oracle": 0}, "chance": {"normal": 0.0, "oracle": 0.0},
           "attention": {"normal": {}, "oracle": {}}, "tokens_on_break": {"normal": [0, 0], "oracle": [0, 0]}}
    head_prob, head_truth, head_dist, head_scene = [], [], [], []
    swapped = Replaced(config, split, epoch_seed=0) if "texture" in parts else None
    sweep_rows = {}
    texture = {}
    scenes = []
    started = time.time()
    for n_done, i in enumerate(items):
        key = dataset.key(i)
        made = scene_inputs(dataset, i)
        if made is None:
            continue
        batch, positions, piece, faces, truth = made
        if truth.sum() == 0:
            continue
        with torch.no_grad():
            feats, logit, ti, tq, tk, att = traced(model, batch, config)
            ref = training.run_model(model, batch, config)
        diff = float((ref.vertex_embedding - feats["embedding"]).abs().max())
        prob = torch.sigmoid(logit).numpy()
        tree = cKDTree(positions)
        partner = np.zeros(len(positions), bool)
        for v, nb in enumerate(tree.query_ball_point(positions, RHO)):
            partner[v] = any(piece[u] != piece[v] for u in nb)
        row = {"scene": key, "vertices": int(len(positions)), "break": float(truth.mean()),
               "replay_max_diff": diff}
        if "layers" in parts:
            queries = truth & partner
            hits, chance, nq = hit_rates(feats, positions, piece, queries, prob > config.segment_threshold)
            for name, h in hits.items():
                acc["hits"]["normal"][name] += h
            acc["queries"]["normal"] += nq
            acc["chance"]["normal"] += chance
            ratio, on, total = attention_ratio(att, ti, tq, tk, positions, truth)
            for name, (s, u, c) in ratio.items():
                a = acc["attention"]["normal"].setdefault(name, [0.0, 0.0, 0])
                a[0] += s; a[1] += u; a[2] += c
            acc["tokens_on_break"]["normal"][0] += on
            acc["tokens_on_break"]["normal"][1] += total
            # the oracle: tokens and candidates on the true break
            ob = oracle_set.build(i, rotations=np.repeat(np.eye(3)[None], piece.max() + 1, 0))
            obatch = complete_batch(training._to_device(collate([ob]), "cpu"))
            with torch.no_grad():
                ofeats, _, oti, otq, otk, oatt = traced(model, obatch, oracle_config, token_mask=obatch.fracture)
            hits, chance, nq = hit_rates(ofeats, positions, piece, queries, truth)
            for name, h in hits.items():
                acc["hits"]["oracle"][name] += h
            acc["queries"]["oracle"] += nq
            acc["chance"]["oracle"] += chance
            ratio, on, total = attention_ratio(oatt, oti, otq, otk, positions, truth)
            for name, (s, u, c) in ratio.items():
                a = acc["attention"]["oracle"].setdefault(name, [0.0, 0.0, 0])
                a[0] += s; a[1] += u; a[2] += c
            acc["tokens_on_break"]["oracle"][0] += on
            acc["tokens_on_break"]["oracle"][1] += total
            row["hit_embedding"] = hits.get("embedding", 0) / max(nq, 1)
        if "head" in parts:
            dist = np.full(len(positions), np.inf)
            if truth.any():
                dist = cKDTree(positions[truth]).query(positions)[0]
            head_prob.append(prob); head_truth.append(truth); head_dist.append(dist)
            head_scene.append(np.full(len(prob), len(scenes)))
            a, b = neighbours(faces, len(positions))
            variants = {"raw": prob > 0.5}
            for t in (0.3, 0.4, 0.6, 0.7, 0.8, 0.9):
                variants[f"cut-off {t}"] = prob > t
            for r in (1, 2, 3, 5, 8, 12):
                variants[f"smooth {r}"] = smooth(prob, a, b, len(prob), r) > 0.5
            for m in (5, 10, 20, 40, 80, 160):
                variants[f"islands {m}"] = islands(prob > 0.5, a, b, len(prob), m)
            for r, m in ((2, 20), (3, 40), (5, 40), (5, 80), (8, 80)):
                variants[f"smooth {r} + islands {m}"] = islands(smooth(prob, a, b, len(prob), r) > 0.5, a, b,
                                                                  len(prob), m)
            for name, marked in variants.items():
                s = sweep_rows.setdefault(name, [0, 0, 0, 0])
                s[0] += int((marked & truth).sum()); s[1] += int((marked & ~truth).sum())
                s[2] += int((~marked & truth).sum()); s[3] += int((~marked & ~truth).sum())
            row.update(precision=float((prob > 0.5)[truth].sum() / max((prob > 0.5).sum(), 1)),
                       recall=float((prob > 0.5)[truth].mean()))
        if "texture" in parts:
            meshes = dataset.pieces(i)
            masks = [truth[piece == k] for k in range(len(meshes))]
            import trimesh
            for name, fn in (("smoothed x20", lambda v, f, m, s: laplace(v, f, 20, ~m)),
                             ("smoothed x5", lambda v, f, m, s: laplace(v, f, 5, ~m)),
                             ("as is", None),
                             ("ripple 0.001", lambda v, f, m, s: ripple(v, f, 0.001, s, ~m)),
                             ("ripple 0.002", lambda v, f, m, s: ripple(v, f, 0.002, s, ~m)),
                             ("ripple 0.004", lambda v, f, m, s: ripple(v, f, 0.004, s, ~m))):
                if fn is None:
                    p2 = prob
                else:
                    changed = [trimesh.Trimesh(fn(np.asarray(m.vertices, float), np.asarray(m.faces), mk, 7 + k),
                                               np.asarray(m.faces), process=False)
                               for k, (m, mk) in enumerate(zip(meshes, masks))]
                    plain = config
                    ds = swapped
                    ds.swap = {i: (changed, masks)}
                    made2 = scene_inputs(ds, i, meshes=changed, truth=truth)
                    with torch.no_grad():
                        p2 = torch.sigmoid(training.run_model(model, made2[0], plain).fracture_logit).numpy()
                t = texture.setdefault(name, [0, 0, 0, 0])
                mk = p2 > 0.5
                t[0] += int((mk & truth).sum()); t[1] += int((mk & ~truth).sum())
                t[2] += int((~mk & truth).sum()); t[3] += int((~mk & ~truth).sum())
        scenes.append(row)
        del feats, ref
        if "layers" in parts:
            del ofeats, obatch
        import gc
        gc.collect()
        print(f"{n_done + 1}/{len(items)} {key} {len(positions)} v, replay diff {diff:.1e}, "
              f"{time.time() - started:.0f} s", flush=True)

    out = {"group": args.group, "scenes": len(scenes), "rho": RHO, "per_scene": scenes}
    if "layers" in parts:
        out["hit_rate"] = {m: {name: acc["hits"][m][name] / max(acc["queries"][m], 1) for name in LAYERS}
                           for m in ("normal", "oracle")}
        out["chance"] = {m: acc["chance"][m] / max(acc["queries"][m], 1) for m in ("normal", "oracle")}
        out["queries"] = acc["queries"]
        out["attention_vs_uniform"] = {m: {name: (s / u if u else float("nan")) for name, (s, u, c)
                                           in acc["attention"][m].items()} for m in ("normal", "oracle")}
        out["tokens_on_break"] = {m: acc["tokens_on_break"][m][0] / max(acc["tokens_on_break"][m][1], 1)
                                  for m in ("normal", "oracle")}
    if "head" in parts and head_prob:
        prob, truth, dist = np.concatenate(head_prob), np.concatenate(head_truth), np.concatenate(head_dist)
        out["head"] = {name: {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                              "fpr": fp / max(fp + tn, 1), "marked": (tp + fp) / max(tp + fp + fn + tn, 1)}
                       for name, (tp, fp, fn, tn) in sweep_rows.items()}
        out["head"]["raw"]["auc"] = auc(prob, truth)
        out["break_share"] = float(truth.mean())
        bins = [(0, RHO), (RHO, 0.03), (0.03, 0.06), (0.06, 0.12), (0.12, np.inf)]
        fp = (prob > 0.5) & ~truth
        out["false_positives_by_distance"] = [
            {"from": lo, "to": hi, "marked": float((prob > 0.5)[~truth & (dist >= lo) & (dist < hi)].mean())
             if (~truth & (dist >= lo) & (dist < hi)).any() else None,
             "share_of_fp": float((fp & (dist >= lo) & (dist < hi)).sum() / max(fp.sum(), 1))} for lo, hi in bins]
    if "texture" in parts:
        out["texture"] = {name: {"fpr": fp / max(fp + tn, 1), "recall": tp / max(tp + fn, 1)}
                          for name, (tp, fp, fn, tn) in texture.items()}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("written", args.out, flush=True)


if __name__ == "__main__":
    main()
