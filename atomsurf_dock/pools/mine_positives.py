"""Mine extra positive candidates by seeding patches near the true interface.

Why this is needed: 47% of pools contain no acceptable pose at all. `bidirg_pool` enumerates 400
seed patches per side ranked by the pair head, and in half the cases none of the 800 resulting
alignments lands close enough. Those pools contribute only noise to a listwise ranking loss --
the loss still pushes some candidate to the top, and that candidate is wrong.

The mined poses are real SC^2-PCR outputs from real geodesic patches; the only thing that used
the ground truth is *where the seed was placed*. Seed location does not appear anywhere in the
model's input (patches are contact-derived from the realised pose), so unlike the injected
ground-truth pose -- which has RMSD exactly 0 and a perfect contact patch, and is therefore
potentially identifiable as "too clean" -- these should be indistinguishable from a naturally
found positive. That claim is checked, not assumed: see `compare_distributions`.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ..core import bidirg as RD
from ..core import apo_align as AA

IFACE_THR = 4.0          # a vertex this close to the partner is interface
SEED_RADIUS = 6.0        # seeds are drawn within this distance of an interface vertex
KEEP_RMSD = 10.0         # user's criterion: keep the pose if it recovers A to within this


def mine(D, vA, nA, vB, nB, vA_pert, nA_pert, Rp, tp, n_seeds=12, rng=None,
         n_bpatch=900, topn=5000):
    """Extra candidates seeded near the true interface, in the same format as bidirg_pool's.

    Returns a list of candidate dicts tagged `source='mined'`, each with its true RMSD.
    """
    rng = rng or np.random.default_rng(0)
    d = cdist(vA, vB)
    ifaceA = np.where((d < IFACE_THR).any(axis=1))[0]
    ifaceB = np.where((d < IFACE_THR).any(axis=0))[0]
    if len(ifaceA) < 5 or len(ifaceB) < 5:
        return []

    caP, cbP = RD.fused_vertex_scores(D, topn, 0, 1, 0, 0)
    caS, cbS = RD.fused_vertex_scores(D, topn, 1, 0, 0, 0)

    def sel_inter(cP, cS, K):
        r = np.intersect1d(np.argsort(-cP)[:K], np.argsort(-cS)[:K])
        return r if len(r) >= 20 else np.argsort(-cP)[:K]

    M = np.asarray(D['M'], np.float32)
    out = []
    for direction in ('A', 'B'):
        if direction == 'A':
            mov_v, mov_n, mov_f = vA_pert, nA_pert, D['invA']
            fix_v, fix_n, fix_f = vB, nB, D['embB']
            fix_sel = sel_inter(cbP, cbS, n_bpatch)
            mesh, iface = vA, ifaceA
        else:
            mov_v, mov_n, mov_f = vB, nB, D['invB']
            fix_v, fix_n, fix_f = vA_pert, nA_pert, D['embA']
            fix_sel = sel_inter(caP, caS, n_bpatch)
            mesh, iface = vB, ifaceB
        if len(fix_sel) < 10:
            continue
        # seeds: interface vertices plus their spatial neighbourhood, so the patches are
        # centred *near* the interface rather than exactly on the same few vertices
        # seed pool = the interface vertices and everything within SEED_RADIUS of them
        balls = cKDTree(mesh).query_ball_point(mesh[iface], SEED_RADIUS)
        near = np.unique(np.concatenate([np.asarray(b, int) for b in balls if len(b)]))
        if len(near) == 0:
            continue
        seeds = rng.choice(near, size=min(n_seeds, len(near)), replace=False)
        neigh = RD.obtain_geodesic_neighbors(mesh, RD.GEO_RADIUS)
        pF, nF, fF = fix_v[fix_sel], fix_n[fix_sel], fix_f[fix_sel]
        for s in seeds:
            pm = np.asarray(neigh[int(s)]).reshape(-1)
            if len(pm) < 10:
                continue
            blk = M[np.ix_(pm, fix_sel)] if direction == 'A' else M[np.ix_(fix_sel, pm)].T
            cnt = np.bincount(np.unravel_index(np.argsort(-blk, axis=None)[:2000], blk.shape)[1],
                              minlength=len(fix_sel))
            keep = np.where(cnt > 0)[0]
            pF_, nF_, fF_, fix_idx_ = ((pF[keep], nF[keep], fF[keep], fix_sel[keep])
                                       if len(keep) >= 30 else (pF, nF, fF, fix_sel))
            try:
                R, t, _ = RD.sc2_pcr(mov_v[pm], pF_, featA=mov_f[pm], featB=fF_,
                                     normalsA=mov_n[pm], normalsB=nF_, **RD.SC2_PARAMS)
                if R is None:
                    continue
                Re, te = RD.polish_guarded(mov_v[pm], mov_n[pm], pF_, nF_, R, t)
            except Exception:
                continue
            if direction == 'A':
                r = RD.rmsd_of(Re, te, vA_pert, vA)
            else:
                Ri = Re.T
                ti = -te @ Ri
                r = RD.rmsd_of(Ri, ti, vA_pert, vA)
            if r > KEEP_RMSD:
                continue
            c = RD._make_cand(direction, pm, Re, te, Rp, tp, mov_v, pF_, fix_idx_, M, vA, vB)
            if c is None:
                continue
            c['rmsd'] = r
            c['source'] = 'mined'
            out.append(c)
    return out


# ---------------------------------------------------------------------------------------------
# Ground-truth-anchored generation.
#
# Seeding patches on the true interface and running SC^2-PCR rescues none of the empty pools:
# 691 mined poses over 30 such pairs, best 17.5 A, none under 10. A four-way diagnostic located
# the failure precisely -- Kabsch on the true vertex correspondences reaches 0.9 A median and ICP
# started from the ground truth holds at 2.0 A (both 100% under 10 A), while SC^2-PCR restricted
# to exactly those interface vertices still lands at 45.9 A median and the original RANSAC fails
# outright. The pose is reachable and the basin exists; what fails is finding correspondences
# from `emb`/`inv_emb`, and it fails for both matchers because they share the descriptors.
#
# So positives for these pairs have to be anchored on the answer rather than searched for. Two
# generators, deliberately different in character:
#   perturb-and-refine : displace the true pose by a few angstrom and let ICP pull it back. The
#                        result is a real ICP output sitting at a realistic "close but not exact"
#                        distance -- the regime the ranking has to be sharp in.
#   corresp-Kabsch     : Kabsch on a random subset of the true correspondences. Cleaner, and a
#                        useful contrast: if the model can separate these from perturb-and-refine
#                        poses it is reading provenance rather than quality.
# Neither is available at inference. The model's input carries no trace of how a pose was
# produced -- patches are derived from the realised contact -- but that is a claim to check
# against the naturally-found positives, not to assume.
# ---------------------------------------------------------------------------------------------

def _rand_rot(rng, max_deg):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax) + 1e-12
    th = np.deg2rad(rng.uniform(0, max_deg))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def generate_positives(D, vA, nA, vB, nB, vA_pert, nA_pert, Rp, tp, rng,
                       n_seeds=6, n_perturb=2, n_kabsch=1, max_shift=8.0, max_deg=12.0,
                       keep_rmsd=10.0, n_bpatch=900, topn=5000):
    """Positives anchored on the ground truth, built through the SAME path as natural candidates.

    Both directions are generated and every pose starts from a geodesic patch, not from the whole
    interface. A first attempt skipped both and the result was trivially separable from natural
    positives -- patch size 2x too large (Cohen d 1.37), `n_corr` 1.19, and the direction flag
    constant. A model given those would learn provenance instead of pose quality, which is worse
    than having no extra positives at all.
    """
    d = cdist(vA, vB)
    pairs = np.argwhere(d < IFACE_THR)
    if len(pairs) < 10:
        return []
    ia_all, ib_all = pairs[:, 0], pairs[:, 1]

    caP, cbP = RD.fused_vertex_scores(D, topn, 0, 1, 0, 0)
    caS, cbS = RD.fused_vertex_scores(D, topn, 1, 0, 0, 0)

    def sel_inter(cP, cS, K):
        r = np.intersect1d(np.argsort(-cP)[:K], np.argsort(-cS)[:K])
        return r if len(r) >= 20 else np.argsort(-cP)[:K]

    M = np.asarray(D['M'], np.float32)
    out = []
    for direction in ('A', 'B'):
        if direction == 'A':
            mov_v, mov_n = vA_pert, nA_pert
            fix_v, fix_n = vB, nB
            fix_sel = sel_inter(cbP, cbS, n_bpatch)
            mesh = vA
            iface = np.unique(ia_all)
            # the pose that undoes the perturbation: vA_pert @ Rg + tg == vA
            Rg, tg = Rp.T, -tp @ Rp.T
            corr_mov, corr_fix = ia_all, ib_all
        else:
            mov_v, mov_n = vB, nB
            fix_v, fix_n = vA_pert, nA_pert
            fix_sel = sel_inter(caP, caS, n_bpatch)
            mesh = vB
            iface = np.unique(ib_all)
            # B must move by the same perturbation to sit correctly against A_pert
            Rg, tg = Rp, tp
            corr_mov, corr_fix = ib_all, ia_all
        if len(fix_sel) < 10 or len(iface) < 5:
            continue
        balls = cKDTree(mesh).query_ball_point(mesh[iface], SEED_RADIUS)
        near = np.unique(np.concatenate([np.asarray(b, int) for b in balls if len(b)]))
        if len(near) == 0:
            continue
        neigh = RD.obtain_geodesic_neighbors(mesh, RD.GEO_RADIUS)
        pF, nF = fix_v[fix_sel], fix_n[fix_sel]
        fix_pos = {int(v): k for k, v in enumerate(fix_sel)}
        for s_ in rng.choice(near, size=min(n_seeds, len(near)), replace=False):
            pm = np.asarray(neigh[int(s_)]).reshape(-1)
            if len(pm) < 10:
                continue
            cands = []
            for _ in range(n_perturb):
                Rj = _rand_rot(rng, max_deg)
                tj = rng.normal(size=3)
                tj *= rng.uniform(0, max_shift) / (np.linalg.norm(tj) + 1e-12)
                T = RD.icp_polish(mov_v[pm], mov_n[pm], pF, nF, Rg @ Rj, tg @ Rj + tj)
                cands.append((RD.T_to_rowvec(T), 'gtperturb'))
            # Kabsch on the true correspondences that fall inside this patch and this fixed set
            inpm = np.isin(corr_mov, pm) & np.isin(corr_fix, fix_sel)
            if inpm.sum() >= 10:
                for _ in range(n_kabsch):
                    k = max(10, int(inpm.sum() * rng.uniform(0.4, 0.9)))
                    pick = rng.choice(np.where(inpm)[0], size=min(k, int(inpm.sum())),
                                      replace=False)
                    cands.append((AA.kabsch(mov_v[corr_mov[pick]], fix_v[corr_fix[pick]]),
                                  'gtkabsch'))
            for (Re, te), src in cands:
                if direction == 'A':
                    r = RD.rmsd_of(Re, te, vA_pert, vA)
                else:
                    Ri = Re.T
                    r = RD.rmsd_of(Ri, -te @ Ri, vA_pert, vA)
                if not np.isfinite(r) or r > keep_rmsd:
                    continue
                c = RD._make_cand(direction, pm, Re, te, Rp, tp, mov_v, pF, fix_sel, M, vA, vB)
                if c is None:
                    continue
                c['rmsd'] = r
                c['source'] = src
                out.append(c)
    return out
