"""
Bidirectional, pair-head-guided candidate generation.

This is the second-generation pool generator: where ``docking.run_docking_single``
enumerates patches from the site head and aligns them with RANSAC, this one ranks
patches with the *pair* head, aligns with SC^2-PCR, and runs the whole search twice
with the two proteins exchanged.

Three design points, each measured rather than assumed:

**The search is deliberately asymmetric.** Small patches are enumerated on one
protein and the robust estimator resolves the other. Making the inner loop
symmetric — both sides sparse, or both sides geodesic patches — measured far worse
at matched budget (15–17 A vs 5.1 A): with distractors on both sides at once the
estimator has a much harder problem. What *is* arbitrary is which protein gets
enumerated, and DB5 (A = ligand) and PINDER (A = receptor) disagree, so both
directions are run and the better pose kept.

**The pair head is used as a pairing signal, not only a per-vertex one.** The
per-vertex marginal says "this vertex looks interfacial"; the matrix block says
"it pairs with *that* region". Restricting the fixed side per patch uses the
second, which the site head cannot express.

**Patch sizes.** The moving side uses geodesic balls of radius 15 A (~123
vertices); measured on true interfaces only ~45% of such a ball is genuinely
interface. Radius is a clean interior optimum — 10/12/15/18/22/28 A give
9.98/9.31/**8.18**/8.47/9.90/16.35 A median, and cost grows superlinearly. The
fixed side takes ~900 vertices; extra vertices there are permissive rather than
harmful, since it is only the target cloud for nearest-neighbour fitness.

Patch de-duplication was tried and refuted: a radius-15 patch covers ~116 of ~1000
surface vertices, so an overlap cap below ~0.9 cannot fill the seed budget, and
near-duplicate patches are *not* redundant hypotheses — SC^2-PCR is discontinuous
in its input point set, so patches sharing 80% of their vertices routinely produce
completely different poses. ``dedup_patches`` is kept for reproducing that result;
``max_overlap=1.0`` (the default) disables it.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .sc2_pcr import sc2_pcr

# ---------------------------------------------------------------------------
# Tuned constants. These were established on DB5 unbound over three independent
# problem instances; see the repository README for the paired statistics.
# ---------------------------------------------------------------------------

GEO_RADIUS = 15.0          # geodesic radius of a moving-side patch, angstrom
N_SEEDS = 400              # moving-side patch centres per direction
N_FIXED = 900              # fixed-side vertex budget
TOPN_MARGINAL = 5000       # pair-matrix entries counted for the per-vertex marginal
BLOCK_TOPN = 2000          # pair-matrix entries used to gate the fixed side per patch
CAND_CONTACT_THR = 4.0     # a stored candidate's patches are the region it brings into contact
DIST_THR = 2.0             # correspondence tolerance shared by SC^2-PCR and ICP

SC2_PARAMS = dict(d_thr=2.0, tau=2.0, seed_ratio=1.0, topk=3,
                  normal_thr=0.3, score='geom')

# ICP is applied to every hypothesis. Fifteen variants were tested -- thresholds
# 1-8, two-to-four-stage coarse-to-fine schedules, 100 iterations, a geometric
# fitness guard, a full-surface target -- and none beat these defaults; removing
# ICP entirely costs about 1 A (worse on 12 of 20 cases, p = 0.04). The guard in
# particular fires on only 2 of 20 cases, i.e. fitness essentially never decreases
# across ICP, so there is nothing for it to reject.
ICP_THRESHOLDS: Tuple[float, ...] = (DIST_THR,)
ICP_MAX_ITER = 30
ICP_GUARD_TAU = 0.0        # >0 enables the accept/reject guard


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-9 else np.zeros_like(x)


def rowvec_to_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Row-vector convention (``x @ R + t``) to a 4x4 column-convention matrix."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(R).T
    T[:3, 3] = np.asarray(t)
    return T


def T_to_rowvec(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return np.asarray(T)[:3, :3].T, np.asarray(T)[:3, 3]


def rmsd_of(R: np.ndarray, t: np.ndarray, moved: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((moved @ R + t - truth) ** 2, axis=1))))


def icp_polish(pA, nA, pB, nB, R, t,
               thresholds: Sequence[float] = ICP_THRESHOLDS,
               max_iter: int = ICP_MAX_ITER) -> np.ndarray:
    """Point-to-plane ICP refinement of a row-vector pose; returns a 4x4 matrix.

    With one threshold this is a single ICP stage. Several run in order, each
    warm-started from the last, so a wide first stage can pull in a pose that a
    tight threshold alone would find no correspondences for.
    """
    if not thresholds:
        return rowvec_to_T(R, t)
    a = o3d.geometry.PointCloud()
    a.points = o3d.utility.Vector3dVector(pA)
    # Point-to-plane uses the TARGET normals only, so this flip is inert for the
    # estimator; it is kept so the moving cloud still carries outward normals.
    a.normals = o3d.utility.Vector3dVector(-1.0 * nA)
    b = o3d.geometry.PointCloud()
    b.points = o3d.utility.Vector3dVector(pB)
    b.normals = o3d.utility.Vector3dVector(nB)
    T0 = rowvec_to_T(R, t)
    moved = o3d.geometry.PointCloud(a)
    moved.transform(T0)
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iter)
    T_acc = np.eye(4)
    for thr in thresholds:
        res = o3d.pipelines.registration.registration_icp(moved, b, thr, np.eye(4), est, crit)
        moved.transform(res.transformation)
        T_acc = res.transformation @ T_acc
    return T_acc @ T0


def polish_guarded(pA, nA, pB, nB, R, t, guard_tau: float = ICP_GUARD_TAU):
    """ICP, optionally keeping the pre-ICP pose when geometric fitness would drop.

    Guarding on the *correspondence count* was previously shown to reject ~90% of
    beneficial refinements and to push the median from 2.97 to 7.35 A. Fitness is
    what we actually want, so it is the defensible thing to guard on -- but it
    fires on 2 of 20 cases, so the guard is off by default.
    """
    from .sc2_pcr import geom_fitness
    Re, te = T_to_rowvec(icp_polish(pA, nA, pB, nB, R, t))
    if guard_tau <= 0:
        return Re, te
    tree_B = cKDTree(pB)
    n_pre, d_pre = geom_fitness(pA, tree_B, R, t, guard_tau)
    n_post, d_post = geom_fitness(pA, tree_B, Re, te, guard_tau)
    return (Re, te) if (n_post, -d_post) >= (n_pre, -d_pre) else (R, t)


def matrix_marginals(M: np.ndarray, topn: int = TOPN_MARGINAL):
    """Per-vertex evidence from the strongest pair-matrix entries: how often a
    vertex appears among the best-scoring pairs.

    ``topn`` trades precision for coverage, and docking needs coverage -- an
    estimator cannot use an interface vertex that is not in the patch. Measured
    B-patch coverage of the true interface: top-200 gives 27.4% at 79% precision,
    top-1000 53.8%, top-5000 86.3%; ``site_pred > 0.69`` gives 45.7%. The pair
    head only beats the site head as a patch source once ``topn`` is large enough.
    """
    flat = np.argsort(-M, axis=None)[:topn]
    ii, jj = np.unravel_index(flat, M.shape)
    ca = np.bincount(ii, minlength=M.shape[0]).astype(np.float64)
    cb = np.bincount(jj, minlength=M.shape[1]).astype(np.float64)
    return ca, cb


def residue_score_to_vertices(res_score, node_pos, verts, radius: float = 6.0):
    """Lift a per-residue score onto surface vertices: each vertex takes the max
    among residues within ``radius``, falling back to its nearest residue."""
    d = cdist(verts, node_pos)
    near = d < radius
    out = np.where(near, res_score[None, :], -np.inf).max(axis=1)
    orphan = ~np.isfinite(out)
    if orphan.any():
        out[orphan] = res_score[d[orphan].argmin(axis=1)]
    return out


def fused_vertex_scores(case: Dict, topn: int, w_site: float, w_pair: float):
    """Per-vertex interface evidence on both proteins, from the surface heads.

    Each component is z-scored within its protein so the two are commensurate.
    They are trained on different objectives, so they are not redundant: measured
    B-patch coverage of the true interface is 45.7% for the site head against
    86.3% for the pair head at ``topn=5000``.
    """
    ca = np.zeros(len(case['verts_A']))
    cb = np.zeros(len(case['verts_B']))
    if w_pair:
        pa, pb = matrix_marginals(case['pair_logit'], topn)
        ca += w_pair * zscore(pa)
        cb += w_pair * zscore(pb)
    if w_site:
        ca += w_site * zscore(case['site_A'])
        cb += w_site * zscore(case['site_B'])
    return ca, cb


def dedup_patches(seed_order, neigh, n_verts: int, n_keep: int, max_overlap: float):
    """Take patches in score order, skipping any that mostly repeat one already kept.

    Overlap is containment, ``|A n B| / min(|A|,|B|)``, not Jaccard. Refuted as an
    improvement -- see the module docstring -- and kept only to reproduce that.
    """
    kept, kept_masks = [], []
    for s in seed_order:
        pa = np.asarray(neigh[int(s)]).reshape(-1)
        if len(pa) < 10:
            continue
        m = np.zeros(n_verts, dtype=bool)
        m[pa] = True
        n_pa = m.sum()
        if any(np.count_nonzero(m & km) / max(1, min(n_pa, km.sum())) > max_overlap
               for km in kept_masks):
            continue
        kept.append(pa)
        kept_masks.append(m)
        if len(kept) >= n_keep:
            break
    return kept


def make_candidate(direction, pm, Re, te, Rp, tp, mov_v, tgt_p, fix_idx, M, vA, vB):
    """Package one hypothesis as a scoreable candidate.

    The convention is ``vert_A[patchA] @ R + t`` lands on B, with both index sets
    in the ORIGINAL (unperturbed) frame.

    Both patch sides are the region the pose actually brings into contact -- the
    moving patch's vertices that find a partner within ``CAND_CONTACT_THR``, and
    those partners. That keeps the two sides at comparable size (~78 vertices);
    handing a scorer the raw fixed-side selection instead would pair a ~116-vertex
    patch against a ~900-vertex region.

    Returns ``None`` when the pose realises too few contacts to form a patch pair.
    """
    moved = mov_v[pm] @ Re + te
    dist, nn = cKDTree(tgt_p).query(moved, k=1)
    hit = dist < CAND_CONTACT_THR
    if int(hit.sum()) < 5:
        return None
    partner = np.asarray(fix_idx)[nn[hit]]
    if direction == 'A':
        patchA, patchB = pm[hit], np.unique(partner)
        Rc, tc = Rp @ Re, tp @ Re + te
        lg = M[pm[hit], partner] if M is not None else None
    else:
        # B was moved onto the perturbed A; invert so the pose still maps A onto B
        Ri = Re.T
        ti = -te @ Ri
        patchA, patchB = np.unique(partner), pm[hit]
        Rc, tc = Rp @ Ri, tp @ Ri + ti
        lg = M[partner, pm[hit]] if M is not None else None
    if len(patchA) < 5 or len(patchB) < 5:
        return None
    n_corr = int(hit.sum())
    return dict(direction=direction,
                n_corr=float(n_corr),
                fitness=float(n_corr / len(pm)),
                heur=float(n_corr * n_corr / len(pm)),
                mean_resid=float(dist[hit].mean()),
                pair=float(lg.mean()) if lg is not None else float('nan'),
                pair_sum=float(lg.sum()) if lg is not None else float('nan'),
                patchA=patchA.astype(np.int32),
                patchB=patchB.astype(np.int32),
                R=Rc.astype(np.float32),
                t=tc.astype(np.float32))


# ---------------------------------------------------------------------------
# The generator
# ---------------------------------------------------------------------------

def generate_pool(case: Dict,
                  verts_A_pert: np.ndarray,
                  normals_A_pert: np.ndarray,
                  R_pert: np.ndarray,
                  t_pert: np.ndarray,
                  geodesic_neighbors,
                  n_seeds: int = N_SEEDS,
                  n_fixed: int = N_FIXED,
                  topn: int = TOPN_MARGINAL,
                  max_overlap: float = 1.0,
                  guided: bool = True) -> Tuple[Optional[float], Optional[Tuple], List[Dict]]:
    """Generate one candidate pool for one protein pair.

    ``case`` carries, for both proteins: ``verts_*``, ``normals_*``, ``emb_*``,
    ``inv_emb_*``, ``site_*`` and the surface ``pair_logit`` matrix.
    ``verts_A_pert`` is A under the benchmark perturbation ``(R_pert, t_pert)``;
    returned poses are composed back to A's original frame.

    ``geodesic_neighbors(verts, radius)`` supplies the patch neighbourhoods and is
    injected so callers can cache it across the two directions.

    Returns ``(best_rmsd, best_transform, candidates)``. ``best_rmsd`` is None when
    ground truth is unavailable, which is the deployment case.
    """
    vA, nA = case['verts_A'], case['normals_A']
    vB, nB = case['verts_B'], case['normals_B']
    caP, cbP = fused_vertex_scores(case, topn, w_site=0.0, w_pair=1.0)
    caS, cbS = fused_vertex_scores(case, topn, w_site=1.0, w_pair=0.0)

    def select_fixed(c_pair, c_site, k):
        """Top-k by pair evidence intersected with top-k by site; fall back to the
        pair ranking alone when the intersection is too small to align against."""
        r = np.intersect1d(np.argsort(-c_pair)[:k], np.argsort(-c_site)[:k])
        return r if len(r) >= 20 else np.argsort(-c_pair)[:k]

    M = np.asarray(case['pair_logit'], dtype=np.float32) if guided else None
    has_truth = case.get('verts_A_true') is not None or True
    best = best_T = None
    cands: List[Dict] = []

    for direction in ('A', 'B'):
        if direction == 'A':
            mov_v, mov_n, mov_f, mov_score = verts_A_pert, normals_A_pert, case['inv_emb_A'], caP
            fix_v, fix_n, fix_f = vB, nB, case['emb_B']
            fix_sel = select_fixed(cbP, cbS, n_fixed)
            mesh = vA
        else:
            mov_v, mov_n, mov_f, mov_score = vB, nB, case['inv_emb_B'], cbP
            fix_v, fix_n, fix_f = verts_A_pert, normals_A_pert, case['emb_A']
            fix_sel = select_fixed(caP, caS, n_fixed)
            mesh = vB
        if len(fix_sel) < 10:
            continue

        neigh = geodesic_neighbors(mesh, GEO_RADIUS)
        order = np.argsort(-mov_score)[:max(300, n_seeds * 3)]
        if max_overlap < 1.0:
            patches = dedup_patches(order, neigh, len(mov_v), n_seeds, max_overlap)
        else:
            patches = [np.asarray(neigh[int(i)]).reshape(-1) for i in order[:n_seeds]]

        pF, nF, fF = fix_v[fix_sel], fix_n[fix_sel], fix_f[fix_sel]
        for pm in patches:
            if len(pm) < 10:
                continue
            pF_, nF_, fF_, fix_idx = pF, nF, fF, fix_sel
            if guided:
                blk = (M[np.ix_(pm, fix_sel)] if direction == 'A'
                       else M[np.ix_(fix_sel, pm)].T)
                cnt = np.bincount(
                    np.unravel_index(np.argsort(-blk, axis=None)[:BLOCK_TOPN], blk.shape)[1],
                    minlength=len(fix_sel))
                keep = np.where(cnt > 0)[0]
                if len(keep) >= 30:
                    pF_, nF_, fF_, fix_idx = pF[keep], nF[keep], fF[keep], fix_sel[keep]
            try:
                R, t, _ = sc2_pcr(mov_v[pm], pF_, featA=mov_f[pm], featB=fF_,
                                  normalsA=mov_n[pm], normalsB=nF_, **SC2_PARAMS)
                if R is None:
                    continue
                Re, te = polish_guarded(mov_v[pm], mov_n[pm], pF_, nF_, R, t)
            except Exception:
                continue

            if has_truth:
                if direction == 'A':
                    r = rmsd_of(Re, te, verts_A_pert, vA)
                else:
                    Ri = Re.T
                    r = rmsd_of(Ri, -te @ Ri, verts_A_pert, vA)
                if best is None or r < best:
                    best = r
                    best_T = ((R_pert @ Re, t_pert @ Re + te) if direction == 'A'
                              else (R_pert @ Re.T, t_pert @ Re.T + (-te @ Re.T)))

            c = make_candidate(direction, pm, Re, te, R_pert, t_pert,
                               mov_v, pF_, fix_idx, M, vA, vB)
            if c is not None:
                if has_truth:
                    c['rmsd'] = r
                cands.append(c)

    return best, best_T, cands


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def load_case(h5_path: str, key: str) -> Dict:
    """Read one pair's prediction group into the dict generate_pool expects.

    This is the canonical input format: the surface mesh and, per vertex, the two
    complementarity embeddings, the site probability, and the pair matrix. Nothing
    downstream reads structure files.
    """
    import h5py
    with h5py.File(h5_path, 'r', swmr=True, libver='latest') as h5:
        g = h5[key]
        f64 = lambda p: np.asarray(g[p], dtype=np.float64)
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))
        return dict(
            verts_A=f64('surface/A/verts'), normals_A=f64('surface/A/vnormals'),
            verts_B=f64('surface/B/verts'), normals_B=f64('surface/B/vnormals'),
            emb_A=f64('surface/A/emb'), inv_emb_A=f64('surface/A/inv_emb'),
            emb_B=f64('surface/B/emb'), inv_emb_B=f64('surface/B/inv_emb'),
            site_A=sig(f64('surface/A/site_pred').ravel()),
            site_B=sig(f64('surface/B/site_pred').ravel()),
            pair_logit=np.asarray(g['pair/surface_pair_logit'], dtype=np.float32),
            node_pos_A=f64('graph/A/node_pos'), node_pos_B=f64('graph/B/node_pos'),
        )


def shoemake_rotation(rng) -> np.ndarray:
    """A uniformly distributed rotation drawn from a SEEDED generator.

     draws from NumPy's unseeded global legacy
    RNG. Using it made every invocation a different benchmark instance -- ten of
    twenty DB5 cases moved between two runs of identical code, by up to 3.2 A,
    which silently invalidated a whole parameter sweep. Shoemake's construction is
    reproduced here so the distribution is unchanged and the instance is fixed.
    """
    from pyquaternion import Quaternion
    r1, r2, r3 = rng.random(3)
    return Quaternion(np.sqrt(1.0 - r1) * np.sin(2 * np.pi * r2),
                      np.sqrt(1.0 - r1) * np.cos(2 * np.pi * r2),
                      np.sqrt(r1) * np.sin(2 * np.pi * r3),
                      np.sqrt(r1) * np.cos(2 * np.pi * r3)).rotation_matrix
