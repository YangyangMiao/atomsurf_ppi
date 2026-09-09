"""Turn stored candidates into the graph tensors PoseSelector consumes.

One protein pair's arrays are loaded once and reused for all its candidates -- the candidates of a
case differ only in which vertices they select and how A is posed, so re-reading the h5 per
candidate would dominate the cost.

All edge features are SE(3)-invariant (distance, normal agreement, feature cosine). Raw
displacement vectors are deliberately excluded: with them, a pose and its globally rotated copy
would encode differently even though they are the same answer.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree

EDGE_DIM = 6
SCALAR_KEYS = ('n_corr', 'fitness', 'mean_resid', 'pair', 'pair_sum')
SCALAR_DIM = 14
CLASH_THR = 1.0          # closer than this counts as interpenetration, not contact
COMP_THR = -0.5          # normals this anti-parallel count as properly complementary
CONTACT_THR = 4.0
DIST_SCALE = 10.0        # edge distances are divided by this before entering the network


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class CaseArrays:
    """Everything about one pair that is shared across its candidates."""

    __slots__ = ('vA', 'nA', 'fA', 'faA', 'vB', 'nB', 'fB', 'faB',
                 'siteA', 'siteB', 'margA', 'margB', 'mapA', 'mapB',
                 'posA_g', 'posB_g', 'Mg', 'treeA_g', 'treeB_g')

    def __init__(self, g, topn=5000):
        self.vA = np.asarray(g['surface/A/verts'], np.float64)
        self.nA = np.asarray(g['surface/A/vnormals'], np.float32)
        self.fA = np.asarray(g['surface/A/emb'], np.float32)        # A uses emb ...
        self.faA = np.asarray(g['surface/A/faces'], np.int64)
        self.vB = np.asarray(g['surface/B/verts'], np.float64)
        self.nB = np.asarray(g['surface/B/vnormals'], np.float32)
        self.fB = np.asarray(g['surface/B/inv_emb'], np.float32)    # ... and B inv_emb
        self.faB = np.asarray(g['surface/B/faces'], np.int64)
        self.siteA = sigmoid(np.asarray(g['surface/A/site_pred'], np.float32).ravel())
        self.siteB = sigmoid(np.asarray(g['surface/B/site_pred'], np.float32).ravel())
        M = np.asarray(g['pair/surface_pair_logit'], np.float32)
        flat = np.argsort(-M, axis=None)[:topn]
        ii, jj = np.unravel_index(flat, M.shape)
        ca = np.bincount(ii, minlength=M.shape[0]).astype(np.float32)
        cb = np.bincount(jj, minlength=M.shape[1]).astype(np.float32)
        self.margA = ca / max(1.0, ca.max())
        self.margB = cb / max(1.0, cb.max())
        # residue-resolution pair head: a different resolution from the surface one, so it can
        # disagree usefully. It is the one prior that is not simply "is this vertex interfacial".
        self.posA_g = np.asarray(g['graph/A/node_pos'], np.float64)
        self.posB_g = np.asarray(g['graph/B/node_pos'], np.float64)
        self.Mg = np.asarray(g['pair/graph_pair_logit'], np.float32)
        self.treeA_g = cKDTree(self.posA_g)
        self.treeB_g = cKDTree(self.posB_g)
        # scratch buffers for global->local index mapping, reused across candidates
        self.mapA = np.full(len(self.vA), -1, np.int64)
        self.mapB = np.full(len(self.vB), -1, np.int64)


def _mesh_edges(faces, idx, buf):
    """Undirected mesh edges among `idx`, in local numbering.

    Uses a scratch lookup array rather than np.isin: this runs ~1600 times per case and the
    lookup is O(faces) instead of O(faces log |idx|).
    """
    buf[idx] = np.arange(len(idx))
    loc = buf[faces]
    keep = (loc >= 0).all(axis=1)
    tri = loc[keep]
    buf[idx] = -1
    if len(tri) == 0:
        return np.zeros((2, 0), np.int64)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=0)
    e = np.concatenate([e, e[:, ::-1]], axis=0)
    return np.unique(e, axis=0).T


def build_candidate(case, cand, k_cross=5):
    """Graph tensors for one candidate. Returns numpy arrays; batching happens in the collate."""
    ia = np.asarray(cand['patchA'], np.int64)
    ib = np.asarray(cand['bset'], np.int64)
    R = np.asarray(cand['R'], np.float64)
    t = np.asarray(cand['t'], np.float64)
    pa = case.vA[ia] @ R + t                       # A posed onto B
    na = (case.nA[ia].astype(np.float64) @ R).astype(np.float32)
    pb, nb = case.vB[ib], case.nB[ib]
    n_a, n_b = len(ia), len(ib)

    ea = _mesh_edges(case.faA, ia, case.mapA)
    eb = _mesh_edges(case.faB, ib, case.mapB)
    eb = eb + n_a

    # cross edges, both directions: nearest B for each A and nearest A for each B, so neither
    # side is a pure source. The old model wired A->B only and left A never updated.
    ka = min(k_cross, n_b)
    kb = min(k_cross, n_a)
    _, nnb = cKDTree(pb).query(pa, k=ka)
    _, nna = cKDTree(pa).query(pb, k=kb)
    nnb = nnb.reshape(n_a, ka)
    nna = nna.reshape(n_b, kb)
    src = np.concatenate([np.repeat(np.arange(n_a), ka), np.repeat(np.arange(n_b), kb) + n_a])
    dst = np.concatenate([nnb.ravel() + n_a, nna.ravel()])
    cross = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])

    # per-node/per-pose contact geometry, needed by both the node extras and the scalars
    d_ab, _ = cKDTree(pb).query(pa, k=1)
    d_ba, _ = cKDTree(pa).query(pb, k=1)

    pos = np.vstack([pa, pb]).astype(np.float32)
    nrm = np.vstack([na, nb]).astype(np.float32)
    feat = np.vstack([case.fA[ia], case.fB[ib]]).astype(np.float32)
    feat_n = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)

    ei = np.concatenate([ea, eb, cross], axis=1) if ea.size or eb.size else cross
    kind = np.concatenate([np.zeros(ea.shape[1], np.int8),
                           np.ones(eb.shape[1], np.int8),
                           np.full(cross.shape[1], 2, np.int8)])
    s, d = ei
    vec = pos[d] - pos[s]
    dist = np.linalg.norm(vec, axis=1)
    edge_attr = np.zeros((ei.shape[1], EDGE_DIM), np.float32)
    edge_attr[:, 0] = dist / DIST_SCALE
    edge_attr[:, 1] = (nrm[s] * nrm[d]).sum(1)
    edge_attr[:, 2] = (feat_n[s] * feat_n[d]).sum(1)
    edge_attr[np.arange(len(kind)), 3 + kind] = 1.0

    contact = np.concatenate([d_ab, d_ba]) < CONTACT_THR
    extra = np.stack([
        np.concatenate([case.siteA[ia], case.siteB[ib]]),
        np.concatenate([case.margA[ia], case.margB[ib]]),
        contact.astype(np.float32)], axis=1).astype(np.float32)
    ntype = np.concatenate([np.zeros(n_a, np.float32), np.ones(n_b, np.float32)])[:, None]
    x = np.concatenate([feat, extra, ntype], axis=1)

    # --- pose-quality scalars -------------------------------------------------------------
    # These describe how well the two surfaces FIT, independently of where the interface is.
    # The distinction matters: a better interface localiser turns easy negatives (wrong region)
    # into hard ones (right region, wrong rigid pose) -- measured, pair-top-10 hard negatives
    # 21.2% -> 29.6% between the two checkpoints -- and every interface-identity signal is blind
    # to those by construction, because they all sit on the correct patch.
    hit = d_ab < CONTACT_THR
    n_hit = int(hit.sum())
    if n_hit:
        part = nnb[:, 0] if nnb.ndim > 1 else nnb
        comp = (na[hit] * nb[part[hit]]).sum(1)      # -1 = perfectly complementary normals
        gap = d_ab[hit]
        frac_comp = float((comp < COMP_THR).mean())
        mean_comp = float(comp.mean())
        gap_mean, gap_std = float(gap.mean()), float(gap.std())
    else:
        frac_comp = mean_comp = 0.0
        gap_mean = gap_std = float(CONTACT_THR)
    clash = float((d_ab < CLASH_THR).sum() + (d_ba < CLASH_THR).sum())
    buried = n_hit / max(1, n_a)

    # Residue-level pair logit over the residue pairs this pose brings into contact. Measured
    # Cohen's d against the hard negatives is only -0.21, i.e. it does not discriminate -- kept
    # because it is nearly free via the cached KD-trees, but it earns no weight. (Computing it
    # with an explicit distance matrix cost 1.8 ms/candidate, 56% of the whole graph build, for
    # that -0.21.)
    if n_hit:
        ra = case.treeA_g.query(pa[hit], k=1)[1]
        rb = case.treeB_g.query(pb[part[hit]], k=1)[1]
        gpair = float(case.Mg[ra, rb].mean())
    else:
        gpair = 0.0

    sc = np.array([cand['n_corr'] / 100.0,
                   cand['fitness'],
                   cand['mean_resid'],
                   cand['pair'],
                   cand['pair_sum'] / 100.0,
                   # `direction` -- which side the pool generator enumerated -- is deliberately
                   # NOT a feature. It describes how a candidate was produced, not whether the
                   # pose is right, and feeding it in rewards exactly the bookkeeping sensitivity
                   # that already breaks A/B symmetry (swapping the roles moves a score as much as
                   # the whole within-case spread). It also measured d=-0.54 against the hard
                   # negatives, i.e. the model could read the generator's own asymmetry.
                   n_a / 100.0,
                   n_b / 100.0,
                   frac_comp,
                   mean_comp,
                   gap_mean,
                   gap_std,
                   clash / 100.0,
                   buried,
                   gpair], dtype=np.float32)
    sc = np.nan_to_num(sc, nan=0.0, posinf=0.0, neginf=0.0)
    return x, ei.astype(np.int64), edge_attr, sc


def collate(items, device):
    """Concatenate per-candidate graphs into one disjoint batch."""
    xs, eis, eas, scs, batch = [], [], [], [], []
    off = 0
    for i, (x, ei, ea, sc) in enumerate(items):
        xs.append(x); eas.append(ea); scs.append(sc)
        eis.append(ei + off)
        batch.append(np.full(len(x), i, np.int64))
        off += len(x)
    T = lambda a, dt: torch.as_tensor(np.concatenate(a), dtype=dt, device=device)
    return {'x': T(xs, torch.float32),
            'edge_index': T([e.T for e in eis], torch.long).T.contiguous(),
            'edge_attr': T(eas, torch.float32),
            'batch': T(batch, torch.long),
            'scalars': torch.as_tensor(np.stack(scs), dtype=torch.float32, device=device)}


class SwappedCase:
    """A CaseArrays with the two proteins exchanged.

    Which protein the pipeline calls A is bookkeeping -- `bidirg` enumerates from both sides, so
    half the pool arrives in each convention. Measured on the v3 scorer, swapping the convention
    moves a candidate's score by as much as the whole within-case spread (median 0.463 against a
    spread of 0.577) and replaces 85% of the top 5, i.e. the two halves of every pool were being
    judged by different standards. Used to symmetrise the score and to augment training.
    """

    __slots__ = CaseArrays.__slots__

    def __init__(self, c):
        for a, b in (('vA', 'vB'), ('nA', 'nB'), ('fA', 'fB'), ('faA', 'faB'),
                     ('siteA', 'siteB'), ('margA', 'margB'), ('mapA', 'mapB'),
                     ('posA_g', 'posB_g'), ('treeA_g', 'treeB_g')):
            setattr(self, a, getattr(c, b))
            setattr(self, b, getattr(c, a))
        self.Mg = c.Mg.T


def swap_candidate(c):
    """The same physical pose expressed with the roles exchanged: A's patch becomes B's, and the
    transform is inverted so `vert_A'[patchA'] @ R' + t'` still lands on B'."""
    R = np.asarray(c['R'], np.float64)
    t = np.asarray(c['t'], np.float64)
    Ri = R.T
    d = dict(c)
    d['patchA'], d['bset'] = np.asarray(c['bset']), np.asarray(c['patchA'])
    d['R'], d['t'] = Ri.astype(np.float32), (-t @ Ri).astype(np.float32)
    d['direction'] = 'B' if c.get('direction', 'A') == 'A' else 'A'
    return d
