"""
SC^2-PCR (CVPR 2022, https://arxiv.org/abs/2203.14453) — training-free robust estimator over
putative correspondences. Implemented from the paper's description (see RESEARCH_NOTES.md for
the formulas) to be a drop-in replacement for the Open3D
`registration_ransac_based_on_feature_matching` call in `get_rsc_align`
(run_pinder_docking_bench_save.py), consuming the same inputs: patch vertex positions plus the
precomputed emb/inv_emb descriptors.

Why this and not another soft matcher: RANSAC reaches 1.46A median on this data using the same
descriptors, because it does hard minimal-subset selection + ~9e5 hypotheses + inlier-count
verification. SC^2-PCR keeps the two things that matter (multiple hypotheses + verification)
but constructs each candidate subset from second-order spatial compatibility instead of drawing
it at random, so it needs tens of hypotheses rather than hundreds of thousands.

Conventions here match point_cloud.Kabsch: row-vector, i.e. aligned = X @ R + t.
"""
import numpy as np
from scipy.spatial import cKDTree


def _pairwise_dist(P):
    diff = P[:, None, :] - P[None, :, :]
    return np.sqrt((diff ** 2).sum(-1) + 1e-12)


def _power_iteration(M, n_iter=20):
    """Leading eigenvector of a symmetric non-negative matrix (spectral matching confidence)."""
    n = M.shape[0]
    v = np.ones(n) / np.sqrt(n)
    for _ in range(n_iter):
        v_new = M @ v
        norm = np.linalg.norm(v_new)
        if norm < 1e-12:
            return np.ones(n) / np.sqrt(n)
        v = v_new / norm
    return np.abs(v)


def _weighted_kabsch(X, Y, w):
    """Align X onto Y (X @ R + t ~= Y) with per-correspondence weights."""
    w = np.asarray(w, dtype=np.float64)
    if w.sum() <= 1e-12:
        w = np.ones(len(X))
    w = w / w.sum()
    mu_x = (w[:, None] * X).sum(0, keepdims=True)
    mu_y = (w[:, None] * Y).sum(0, keepdims=True)
    Xc, Yc = X - mu_x, Y - mu_y
    H = (Xc * w[:, None]).T @ Yc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    t = mu_y - mu_x @ R
    return R, t.reshape(3)


def build_putative_correspondences(featA, featB, topk=1):
    """Putative correspondences from feature space (A queried with inv_emb, B keyed with emb --
    the same convention get_rsc_align uses).

    topk=1 is the paper's construction (one B partner per A point). Measured on this data,
    top-1 recovers a TRUE partner for only ~3.8% of the A points that have one, while top-10
    reaches ~22%; so allowing several partners per A point raises the absolute inlier count
    several-fold, at the cost of diluting the inlier *ratio* (k times more correspondences).
    Which effect wins is an empirical question -- SC^2's clique-finding cares about the inlier
    subgraph being dense, not only about the ratio."""
    fa = featA / (np.linalg.norm(featA, axis=1, keepdims=True) + 1e-8)
    fb = featB / (np.linalg.norm(featB, axis=1, keepdims=True) + 1e-8)
    sim = fa @ fb.T
    k = min(topk, sim.shape[1])
    dst = np.argsort(-sim, axis=1)[:, :k]                       # (nA, k)
    src = np.repeat(np.arange(len(featA)), k)
    dst = dst.reshape(-1)
    return src, dst, sim[src, dst]


def count_inliers(X, Y, R, t, tau):
    """Verification criterion #1: how many PUTATIVE CORRESPONDENCES this transform explains
    (SC^2-PCR's own model-selection score). Measured here to be a weak signal for protein
    patches, because the putative set is ~96% wrong at the observed ~4% inlier ratio."""
    resid = np.linalg.norm(X @ R + t - Y, axis=1)
    n = int((resid < tau).sum())
    mean_in = float(resid[resid < tau].mean()) if n > 0 else np.inf
    return n, mean_in


def geom_fitness(posA, tree_B, R, t, tau):
    """Verification criterion #2: geometric fitness over the whole patch -- fraction of
    transformed A points having ANY B point within tau, plus their mean distance. This is what
    Open3D's RANSAC/ICP `fitness` measures, and unlike count_inliers it does not care whether
    the feature-matched partner was the right one."""
    moved = posA @ R + t
    dist, _ = tree_B.query(moved, k=1)
    hit = dist < tau
    n = int(hit.sum())
    mean_in = float(dist[hit].mean()) if n > 0 else np.inf
    return n, mean_in


def sc2_pcr(posA, posB, featA=None, featB=None, d_thr=2.0, tau=2.0,
            seed_ratio=0.2, min_seeds=4, K1=30, K2=20, score='corr',
            topk=1, normalsA=None, normalsB=None, normal_thr=None, nms_radius=0.0,
            corr=None):
    """
    posA/posB: (nA,3)/(nB,3) candidate patch coordinates. posA may be in ANY pose -- the
               compatibility measures only use intra-cloud distances, which are pose-invariant.
    featA/featB: (nA,D)/(nB,D) descriptors, used to build putative correspondences by feature
               nearest-neighbour (the paper's construction).
    corr:      optional (src, dst) or (src, dst, sim) index arrays to use INSTEAD of feature
               matching. Needed to feed correspondences from the model's pair head, which is a
               far stronger source here than descriptor cosine similarity (feature top-1 recovers
               a true partner for only ~3.8% of A vertices; see RESEARCH_NOTES.md).
    Returns (R, t, info) with aligned = posA @ R + t, or (None, None, info) if it bails out.
    """
    if corr is not None:
        if len(corr) == 3:
            src, dst, sim = corr
        else:
            src, dst = corr
            sim = np.zeros(len(src))
        src = np.asarray(src, dtype=int)
        dst = np.asarray(dst, dtype=int)
    else:
        src, dst, sim = build_putative_correspondences(featA, featB, topk=topk)
    X = posA[src]           # moving points
    Y = posB[dst]           # putative targets
    N = len(src)
    info = {'n_corr': N, 'src': src, 'dst': dst}
    if N < 3:
        return None, None, info

    # ---- first-order spatial compatibility (pose-invariant: intra-cloud distances only)
    dX = _pairwise_dist(X)
    dY = _pairwise_dist(Y)
    diff = np.abs(dX - dY)
    C = (diff <= d_thr).astype(np.float64)

    # ---- optional normal consistency (MAC's filter; also what RANSAC's
    #      CorrespondenceCheckerBasedOnNormal contributes here). Angles between normals are
    #      likewise pose-invariant when measured within each protein separately.
    if normal_thr is not None and normalsA is not None and normalsB is not None:
        nA = normalsA[src]
        nA = nA / (np.linalg.norm(nA, axis=1, keepdims=True) + 1e-8)
        nB = normalsB[dst]
        nB = nB / (np.linalg.norm(nB, axis=1, keepdims=True) + 1e-8)
        cos_a = np.clip(nA @ nA.T, -1.0, 1.0)
        cos_b = np.clip(nB @ nB.T, -1.0, 1.0)
        sin_a = np.sqrt(np.maximum(0.0, 1.0 - cos_a ** 2))
        sin_b = np.sqrt(np.maximum(0.0, 1.0 - cos_b ** 2))
        C *= (np.abs(sin_a - sin_b) < normal_thr)

    # a correspondence sharing an endpoint with another cannot corroborate it (matters once
    # topk > 1, where several correspondences share the same A point)
    same_src = src[:, None] == src[None, :]
    same_dst = dst[:, None] == dst[None, :]
    C[same_src | same_dst] = 0.0
    np.fill_diagonal(C, 0.0)

    # ---- second-order: SC2_ij = C_ij * sum_k C_ik C_kj  (count of COMMON compatible corrs)
    SC2 = C * (C @ C)

    # ---- per-correspondence confidence = leading eigenvector of SC2 (spectral matching)
    conf = _power_iteration(SC2)

    # ---- seeds: highest-confidence correspondences, optionally spatially non-max-suppressed
    #      so hypotheses are not all drawn from one spot.
    #      NOTE: an earlier version filtered to strict local maxima over a 10-NN neighbourhood.
    #      That capped the seed count at a median of 9 regardless of seed_ratio, so the
    #      "number of hypotheses" lever silently never engaged. Now n_seeds is always reached
    #      when enough correspondences exist.
    n_seeds = min(N, max(min_seeds, int(round(seed_ratio * N))))
    order = np.argsort(-conf)
    if nms_radius > 0:
        chosen, chosen_pts = [], []
        for i in order:
            if chosen_pts and np.min(np.linalg.norm(np.asarray(chosen_pts) - X[i], axis=1)) < nms_radius:
                continue
            chosen.append(i)
            chosen_pts.append(X[i])
            if len(chosen) >= n_seeds:
                break
        if len(chosen) < n_seeds:                       # top up if NMS was too aggressive
            rest = [i for i in order if i not in set(chosen)]
            chosen.extend(rest[:n_seeds - len(chosen)])
        seed_idx = np.asarray(chosen, dtype=int)
    else:
        seed_idx = order[:n_seeds]
    info['n_seeds'] = len(seed_idx)

    # soft compatibility used for the weighted-SVD weights (spectral matching style)
    soft_C = np.clip(1.0 - (diff ** 2) / (d_thr ** 2), 0.0, None)
    np.fill_diagonal(soft_C, 0.0)

    tree_B = cKDTree(posB) if score == 'geom' else None
    best = None
    all_cands = []
    for s in seed_idx:
        # ---- stage 1: top-K1 neighbours of the seed in SC2 space
        k1 = min(K1, N)
        cand1 = np.argsort(-SC2[s])[:k1]
        if s not in cand1:
            cand1 = np.concatenate([[s], cand1[:-1]])
        if len(cand1) < 3:
            continue

        # ---- stage 2: rebuild SC2 restricted to that set (higher inlier ratio -> stricter),
        #      keep top-K2
        sub = np.ix_(cand1, cand1)
        C_sub = C[sub]
        SC2_sub = C_sub * (C_sub @ C_sub)
        score_sub = SC2_sub.sum(axis=1)
        k2 = min(K2, len(cand1))
        keep = np.argsort(-score_sub)[:k2]
        cons = cand1[keep]
        if len(cons) < 3:
            continue

        # ---- weighted SVD over the consensus set; weights from the soft-compatibility
        #      leading eigenvector
        sub2 = np.ix_(cons, cons)
        w = _power_iteration(soft_C[sub2])
        R, t = _weighted_kabsch(X[cons], Y[cons], w)

        # ---- verification (no ground truth involved -- usable at inference time)
        if score == 'geom':
            n_inlier, mean_in = geom_fitness(posA, tree_B, R, t, tau)
        else:
            n_inlier, mean_in = count_inliers(X, Y, R, t, tau)
        key = (n_inlier, -mean_in)
        # also record quantities that are NOT the one being maximized, so downstream ranking has
        # access to signals whose variance has not been compressed by this selection (geometric
        # fitness saturates: a patch sliding along the partner surface keeps fitness ~1)
        n_corr_inl, corr_mean = count_inliers(X, Y, R, t, tau)
        cand = {'key': key, 'R': R, 't': t, 'n_inlier': n_inlier, 'inlier_mean_resid': mean_in,
                'corr_inlier': n_corr_inl, 'corr_mean_resid': corr_mean,
                'consensus_size': int(len(cons))}
        all_cands.append(cand)
        if best is None or key > best[0]:
            best = (key, R, t, n_inlier, mean_in, cons)

    if best is None:
        return None, None, info
    _, R, t, n_inlier, mean_in, cons = best
    info.update({'n_inlier': n_inlier, 'inlier_mean_resid': mean_in,
                 'consensus_size': int(len(cons)),
                 'all_cands': all_cands, 'posA': posA})
    return R, t, info


def select_topm(info, m, dedup_tol=1.0):
    """Pick the m best-scoring hypotheses from one sc2_pcr() call, skipping ones that place the
    patch essentially where an already-kept hypothesis does.

    Rationale: returning only the argmax means every candidate in the downstream pool is a
    per-patch MAXIMUM of ~N hypotheses, which compresses the score's variance and makes it a poor
    ranker (measured: Spearman rho 0.278 on the SC^2 pool vs 0.368 on the RANSAC pool for the same
    kind of score). Keeping several distinct hypotheses restores intra-patch spread.

    Deduplication is by the patch RMSD the two transforms induce, not by matrix distance, because
    very different (R,t) pairs can move a compact patch almost identically.
    """
    cands = info.get('all_cands') or []
    posA = info.get('posA')
    if not cands or posA is None:
        return []
    order = sorted(range(len(cands)), key=lambda i: cands[i]['key'], reverse=True)
    kept, kept_poses = [], []
    for i in order:
        c = cands[i]
        moved = posA @ c['R'] + c['t']
        if any(np.sqrt(np.mean(np.sum((moved - p) ** 2, axis=1))) < dedup_tol for p in kept_poses):
            continue
        kept.append(c)
        kept_poses.append(moved)
        if len(kept) >= m:
            break
    return kept
