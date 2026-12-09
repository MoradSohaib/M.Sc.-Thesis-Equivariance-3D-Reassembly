"""Prepare the data of the overview figure (Fig. 2) from one scene dump of the released model.

Input: a scene dump of the thesis dossier (scripts/predict_scenes.py), here
fractura_real/ceramics/narrow_bottle4, a scanned ceramic bottle in four pieces. It holds the meshes in the
assembled pose, the random input rotations, the predicted rotations and placement, and per vertex the break
head's probability, the true break, the tokens and the 32-d descriptor of the released checkpoint.

Output: a small overview_data.npz with, per piece, a simplified mesh for the wireframe look; per face of it the
break probability and a descriptor colour; the tokens; the descriptor matches with their RANSAC inliers; the
pairwise inlier counts with the spanning tree; and the predicted poses. The matching follows the geometric
stage of the V8 code: candidates p_v > 0.5, mutual nearest neighbours of the raw descriptors between different
fragments, RANSAC with 256 triples and Kabsch, inlier distance 0.05 in units of the largest fragment radius.

usage: python prepare_overview_data.py <dossier>/data/renders/cer_bottle4.npz overview_data.npz
needs: numpy, fast_simplification
"""
import sys

import fast_simplification
import numpy as np

FACES_TOTAL = 1900        # faces of all simplified pieces together
FACES_MIN, FACES_MAX = 260, 900
NEAREST = 4               # original vertices averaged per simplified face
MIN_MATCHES = 6
INLIER_DISTANCE = 0.05
RANSAC_ITERATIONS = 256
RHO = 0.015               # radius of the true matching pairs (training positives)


def nearest(queries, points, k):
    """Indices of the k nearest points for every query (brute force, chunked)."""
    out = np.empty((len(queries), k), int)
    for a in range(0, len(queries), 256):
        d = ((queries[a:a + 256, None, :] - points[None]) ** 2).sum(-1)
        out[a:a + 256] = np.argsort(d, axis=1)[:, :k]
    return out


def area(v, f):
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()


def kabsch(p, q):
    """(R, t) minimising sum ||R p + t - q||^2, always a proper rotation."""
    cp, cq = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p - cp).T @ (q - cq))
    s = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    r = vt.T @ np.diag([1.0, 1.0, s]) @ u.T
    return r, cq - r @ cp


def ransac(p, q, rng):
    best, best_count = None, -1
    for _ in range(RANSAC_ITERATIONS):
        pick = rng.choice(len(p), 3, replace=False)
        r, t = kabsch(p[pick], q[pick])
        count = int((np.linalg.norm(p @ r.T + t - q, axis=1) < INLIER_DISTANCE).sum())
        if count > best_count:
            best, best_count = (r, t), count
    r, t = best
    inlier = np.linalg.norm(p @ r.T + t - q, axis=1) < INLIER_DISTANCE
    for _ in range(2):                                  # refit on the inliers twice
        if inlier.sum() < 3:
            break
        r, t = kabsch(p[inlier], q[inlier])
        inlier = np.linalg.norm(p @ r.T + t - q, axis=1) < INLIER_DISTANCE
    return r, t, inlier


def main(source, target):
    d = np.load(source)
    vo, fo = d["vertex_offsets"], d["face_offsets"]
    count = len(vo) - 1
    verts = [d["vertices"][vo[k]:vo[k + 1]].astype(np.float64) for k in range(count)]
    faces = [d["faces"][fo[k]:fo[k + 1]].astype(np.int64) for k in range(count)]
    prob, truth, token, z = d["prob"], d["truth"].astype(bool), d["token"].astype(bool), d["z"].astype(np.float64)
    piece = np.repeat(np.arange(count), np.diff(vo))

    # Descriptor colours: three principal components of z over the candidates, as RGB.
    cand = prob > 0.5
    mean = z[cand].mean(0)
    _, _, vt = np.linalg.svd(z[cand] - mean, full_matrices=False)
    proj = (z - mean) @ vt[:3].T
    lo, hi = np.percentile(proj[cand], 3, axis=0), np.percentile(proj[cand], 97, axis=0)
    pc = np.clip(2 * (proj - lo) / (hi - lo) - 1, -1, 1)          # components scaled to [-1, 1]
    rgb = 0.12 + 0.82 * (pc + 1) / 2

    out = {"pieces": np.array(count), "vertex_counts": np.diff(vo).astype(np.int64),
           "candidate_counts": np.array([int(((prob > 0.5) & (piece == k)).sum()) for k in range(count)])}
    areas = np.array([area(v, f) for v, f in zip(verts, faces)])
    for k in range(count):
        target_faces = int(np.clip(FACES_TOTAL * areas[k] / areas.sum(), FACES_MIN, FACES_MAX))
        vs, fs = fast_simplification.simplify(verts[k].astype(np.float32), faces[k].astype(np.int32),
                                              target_count=target_faces)
        vs = vs.astype(np.float64)
        near = nearest(vs[fs].mean(1), verts[k], NEAREST) + vo[k]
        out[f"v{k}"] = vs.astype(np.float32)
        out[f"f{k}"] = fs.astype(np.int32)
        out[f"face_prob{k}"] = prob[near].mean(1).astype(np.float32)
        out[f"face_truth{k}"] = truth[near].mean(1).astype(np.float32)
        out[f"face_rgb{k}"] = rgb[near].mean(1).astype(np.float32)
        out[f"face_pc{k}"] = pc[near].mean(1).astype(np.float32)
        print(f"piece {k}: {len(verts[k])} vertices -> {len(fs)} faces")

    # Tokens of the released model (as selected at inference).
    idx = np.flatnonzero(token)
    out.update(token_xyz=d["vertices"][idx].astype(np.float32), token_piece=piece[idx].astype(np.int32),
               token_prob=prob[idx].astype(np.float32),
               token_rgb=rgb[idx].astype(np.float32), token_pc=pc[idx].astype(np.float32),
               token_z=z[idx].astype(np.float16))

    # Matches: mutual nearest neighbours of z among the candidates of different fragments.
    radii = np.array([np.linalg.norm(v - v.mean(0), axis=1).max() for v in verts])
    scale = radii.max()
    centroid = d["centroids"].astype(np.float64)
    rot_in = d["A"].astype(np.float64)
    c_idx = np.flatnonzero(cand)
    zc, pcand = z[c_idx], piece[c_idx]
    best = np.empty(len(c_idx), int)
    for a in range(0, len(c_idx), 512):
        dist = ((zc[a:a + 512, None, :] - zc[None]) ** 2).sum(-1)
        dist[pcand[a:a + 512, None] == pcand[None, :]] = np.inf
        best[a:a + 512] = dist.argmin(1)
    mutual = best[best] == np.arange(len(c_idx))
    src = np.flatnonzero(mutual & (np.arange(len(c_idx)) < best))
    m_a, m_b = c_idx[src], c_idx[best[src]]
    swap = piece[m_a] > piece[m_b]
    m_a, m_b = np.where(swap, m_b, m_a), np.where(swap, m_a, m_b)
    # The network's input coordinates, centred and divided by the largest radius.
    x_in = np.empty_like(d["vertices"], dtype=np.float64)
    for k in range(count):
        x_in[vo[k]:vo[k + 1]] = (verts[k] - centroid[k]) @ rot_in[k].T / scale
    rng = np.random.default_rng(0)
    inlier = np.zeros(len(m_a), bool)
    pairs = []
    for i in range(count):
        for j in range(i + 1, count):
            sel = np.flatnonzero((piece[m_a] == i) & (piece[m_b] == j))
            if len(sel) < MIN_MATCHES:
                if len(sel):
                    pairs.append((i, j, len(sel), 0))
                continue
            _, _, ok = ransac(x_in[m_a[sel]], x_in[m_b[sel]], rng)
            inlier[sel[ok]] = True
            pairs.append((i, j, len(sel), int(ok.sum())))
            print(f"pair {i}-{j}: {len(sel)} matches, {int(ok.sum())} inliers")
    # Maximum spanning tree from the largest fragment (Prim), over pairs with enough inliers.
    root = int(np.argmax(radii))
    placed, tree = {root}, []
    edges = [p for p in pairs if p[3] >= MIN_MATCHES]
    while True:
        cross = [p for p in edges if (p[0] in placed) != (p[1] in placed)]
        if not cross:
            break
        p = max(cross, key=lambda e: e[3])
        tree.append((p[0], p[1]))
        placed |= {p[0], p[1]}
    print("root", root, "tree", tree)
    out.update(match_a=d["vertices"][m_a].astype(np.float32), match_b=d["vertices"][m_b].astype(np.float32),
               match_piece_a=piece[m_a].astype(np.int32), match_piece_b=piece[m_b].astype(np.int32),
               match_pc_a=pc[m_a].astype(np.float32), match_pc_b=pc[m_b].astype(np.float32),
               match_inlier=inlier, pairs=np.array(pairs, np.int32), tree=np.array(tree, np.int32),
               root=np.array(root), radii=radii.astype(np.float32))

    # True matching pairs P, the positives of the matching loss: vertices of different fragments within RHO of
    # each other in the assembled pose (units in which the object's largest side is 1, as in the dump).
    ta, tb = [], []
    for i in range(count):
        for j in range(i + 1, count):
            near_j = nearest(verts[i], verts[j], 1)[:, 0]
            close = np.linalg.norm(verts[i] - verts[j][near_j], axis=1) <= RHO
            ta += [vo[i] + np.flatnonzero(close)]
            tb += [vo[j] + near_j[close]]
    ta, tb = np.concatenate(ta), np.concatenate(tb)
    print(f"true pairs within rho: {len(ta)}")
    out.update(true_a=d["vertices"][ta].astype(np.float32), true_b=d["vertices"][tb].astype(np.float32),
               true_piece_a=piece[ta].astype(np.int32), true_piece_b=piece[tb].astype(np.int32))

    # Predicted poses: predicted = R_pred A (v - c) + placement = M v + o, per piece.
    m = np.einsum("kij,kjl->kil", d["R_pred"].astype(np.float64), rot_in)
    o = d["placement"].astype(np.float64) - np.einsum("kij,kj->ki", m, centroid)
    out.update(pose_m=m.astype(np.float32), pose_o=o.astype(np.float32),
               geodesic_deg=d["geodesic_deg"], part_accuracy=d["part_accuracy"], scene=d["scene"])
    np.savez_compressed(target, **out)
    print("wrote", target)


if __name__ == "__main__":
    main(*sys.argv[1:3])
