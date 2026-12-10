"""Diagnostic (no V8 code changed): can the fracture head alone be fixed? Retrain ONLY the head on frozen backbone
features and score it on real breaks, beside the released head.
usage: probe_head.py REPO CHECKPOINT SYNTH.npz BB_TRAIN.npz BB_VAL.npz [REAL.npz ...]
Heads: released; retrained on synthetic bones (bone_synthetic, pig bones held out); retrained on synthetic bones and
Breaking Bad's training scenes together (each source weighted equally)."""
import sys

import numpy as np

repo, checkpoint, synth_path, bb_train_path, bb_val_path, *real_paths = sys.argv[1:]
sys.path[:0] = [repo, repo + "/src"]

import torch  # noqa: E402

from reassembly.nn.context import FractureHead  # noqa: E402
from reassembly.training import load_checkpoint  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(3)


def load(path):
    data = np.load(path)
    return {k: data[k] for k in data.files}


def auc(score, truth):
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos, neg = truth.sum(), len(truth) - truth.sum()
    return (ranks[truth].sum() - pos * (pos + 1) / 2) / max(pos * neg, 1)


def average_precision(score, truth):
    order = np.argsort(-score)
    hits = np.cumsum(truth[order])
    return float((hits / np.arange(1, len(score) + 1) * truth[order]).sum() / max(truth.sum(), 1))


def at(score, truth, threshold=0.0):
    marked = score > threshold
    hit = (marked & truth).sum()
    return hit / max(marked.sum(), 1), hit / max(truth.sum(), 1)


def precision_at_recall(score, truth, recall):
    order = np.argsort(-score)
    hits = np.cumsum(truth[order])
    k = min(int(np.searchsorted(hits, recall * truth.sum())), len(hits) - 1)
    return hits[k] / (k + 1)


model, _config, _state, _path = load_checkpoint(checkpoint, None, "cpu")
released = model.fracture_head.eval()
synth, bb_train, bb_val = load(synth_path), load(bb_train_path), load(bb_val_path)
pig = np.char.find(synth["category"].astype(str), "pig") >= 0
scenes = np.unique(synth["scene"][~pig])
held = set(np.random.default_rng(0).choice(scenes, max(1, len(scenes) // 5), replace=False))
is_held = np.isin(synth["scene"], list(held))
fit = ~pig & ~is_held


def weights(y):
    p = y.mean()
    return np.where(y, 0.5 / max(p, 1e-6), 0.5 / max(1 - p, 1e-6)) / len(y)


def fit_head(sources, epochs=12, lr=1e-3, kind="linear"):
    """Fine-tune a copy of the released head (or train a non-linear one afresh); each source weighted equally,
    classes balanced within it."""
    x = np.concatenate([s[0] for s in sources]).astype(np.float32)
    y = np.concatenate([s[1] for s in sources]).astype(bool)
    w = np.concatenate([weights(s[1].astype(bool)) for s in sources])
    w = w / w.mean()
    head = FractureHead(x.shape[1], kind=kind)
    if kind == "linear":
        head.load_state_dict(released.state_dict())
    head.train()
    X, Y, W = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(w.astype(np.float32))
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    for _epoch in range(epochs):
        order = torch.randperm(len(X))
        for start in range(0, len(X), 4096):
            i = order[start:start + 4096]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(X[i]), Y[i], weight=W[i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


def scores(head, x):
    with torch.no_grad():
        return np.concatenate([head(torch.from_numpy(x[i:i + 8192].astype(np.float32))).numpy()
                               for i in range(0, len(x), 8192)])


bones_only = fit_head([(synth["x"][fit], synth["truth"][fit])])
joint = fit_head([(synth["x"][fit], synth["truth"][fit]), (bb_train["x"], bb_train["truth"])])
nonlinear = fit_head([(synth["x"][fit], synth["truth"][fit]), (bb_train["x"], bb_train["truth"])], epochs=25,
                     kind="nonlinear")
print(f"fitted on {fit.sum():,} synthetic-bone vertices ({len(scenes) - len(held)} scenes, no pig bones) and "
      f"{len(bb_train['truth']):,} Breaking Bad training vertices")

groups = [("Breaking Bad validation (remeshed)", bb_val, np.ones(len(bb_val["truth"]), bool)),
          ("bone_synthetic, held-out scenes", synth, ~pig & is_held),
          ("bone_synthetic, pig bones (held out)", synth, pig)]
for path in real_paths:
    real = load(path)
    name = path.rsplit("/", 1)[-1].replace("feat_", "").replace(".npz", "")
    for category in np.unique(real["category"]):
        groups.append((f"{name}, {category}", real, real["category"] == category))

heads = [("released head", None), ("retrained: synthetic bones", bones_only), ("retrained: bones + BB", joint),
         ("non-linear head: bones + BB", nonlinear)]
print(f"\n{'group':40s} {'vertices':>9s} {'break':>6s} | " + " | ".join(f"{h:^30s}" for h, _ in heads))
print(f"{'':40s} {'':>9s} {'share':>6s} | " + " | ".join(["  AUC    AP   P@.5  R@.5  P@R0"] * len(heads)))
for label, data, mask in groups:
    x, y = data["x"][mask], data["truth"][mask].astype(bool)
    if y.sum() == 0 or y.all():
        continue
    base = data["logit"][mask]
    recall0 = at(base, y)[1]
    cells = []
    for _name, head in heads:
        s = base if head is None else scores(head, x)
        p, r = at(s, y)
        cells.append(f"{auc(s, y):5.3f} {average_precision(s, y):5.3f} {p:5.3f} {r:5.3f} "
                     f"{precision_at_recall(s, y, recall0):5.3f}")
    print(f"{label:40s} {len(y):9,d} {y.mean():6.3f} | " + " | ".join(cells))
print("\nAUC: ranking alone; AP: average precision; P@.5 and R@.5: precision and recall at p > 0.5; "
      "P@R0: precision at the released head's recall on the same group.")

print("\nRoughness (1 - mean cosine between a vertex normal and its neighbours', all at a remesh edge of about 0.015)")
print(f"{'group':40s} {'intact':>8s} {'break':>8s} {'ratio':>6s} | released head's share of intact vertices marked, "
      f"by intact-roughness quartile")
for label, data, mask in groups:
    y, r = data["truth"][mask].astype(bool), data["rough"][mask]
    if y.sum() == 0 or y.all():
        continue
    marked = data["logit"][mask] > 0
    edges = np.quantile(r[~y], [0.25, 0.5, 0.75])
    quartile = np.digitize(r[~y], edges)
    rates = "  ".join(f"{marked[~y][quartile == q].mean():.3f}" for q in range(4))
    print(f"{label:40s} {np.median(r[~y]):8.4f} {np.median(r[y]):8.4f} {np.median(r[~y]) / max(np.median(r[y]), 1e-9):6.2f}"
          f" | {rates}   (all intact: {marked[~y].mean():.3f})")
