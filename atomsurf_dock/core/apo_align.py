"""Per-pair ground-truth superposition for apo-holo pairs.

`pinderdata/apo_process/apo_aligned/` cannot be used: `align_apo2holo.py` names its output by the
apo PDB alone, while 3,461 of 7,176 apo files serve more than one holo pair (one serves 479), so
each alignment overwrites the last. Verified: the stored coordinates put some apo structures on
their partner's position and one pair 455 A apart. The apo rgraph node positions are byte-identical
to those files (per-atom RMSD 0.000), so they inherit the same ambiguity.

The fix is to treat the apo coordinates as being in an arbitrary frame and recompute the transform
that carries the apo onto its own holo counterpart, per pair, at pool-generation time. Residue
graphs carry no residue numbering -- only positions and `amino_types` -- so the correspondence has
to come from sequence alignment.

Outlier rejection matters here: apo and holo differ most in loops, and a plain Kabsch over every
aligned residue lets those dominate. Iterated trimming keeps the superposition on the rigid core,
which is what "the same protein, differently posed" means.
"""
import os
import sys
import numpy as np
import torch

from ..paths import ATOMSURF_SRC, APO_RGRAPH as _APO, HOLO_RGRAPH as _HOLO
sys.path.insert(0, ATOMSURF_SRC)

RES_TYPES = ['ALA', 'GLY', 'SER', 'THR', 'LEU', 'ILE', 'VAL', 'ASN', 'GLN', 'ARG', 'HIS',
             'TRP', 'PHE', 'TYR', 'GLU', 'ASP', 'LYS', 'PRO', 'CYS', 'MET', 'UNK']
THREE_TO_ONE = {'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F', 'GLY': 'G',
                'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N',
                'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S', 'THR': 'T', 'VAL': 'V',
                'TRP': 'W', 'TYR': 'Y', 'UNK': 'X'}

APO_RGRAPH = _APO
HOLO_RGRAPH = _HOLO


def load_residues(path):
    """(CA positions, one-letter sequence) from a residue graph."""
    g = torch.load(path, weights_only=False, map_location='cpu')
    aa = g.features.named_one_hot_features['amino_types'].numpy()
    seq = ''.join(THREE_TO_ONE[RES_TYPES[int(x)]] for x in aa)
    return np.asarray(g.node_pos, dtype=np.float64), seq


def _aligner():
    from Bio import Align
    a = Align.PairwiseAligner()
    a.mode = 'global'
    a.open_gap_score = -11
    a.extend_gap_score = -1
    from Bio.Align import substitution_matrices
    a.substitution_matrix = substitution_matrices.load('BLOSUM62')
    return a


def matched_indices(seq_a, seq_b, aligner=None):
    """Index pairs of residues aligned to each other, gaps dropped."""
    aln = (aligner or _aligner()).align(seq_a, seq_b)[0]
    ia, ib = [], []
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        ia.extend(range(a0, a1))
        ib.extend(range(b0, b1))
    return np.asarray(ia, int), np.asarray(ib, int)


def kabsch(P, Q, w=None):
    """Rotation+translation carrying P onto Q, row-vector convention: P @ R + t ~= Q."""
    if w is None:
        w = np.ones(len(P))
    w = w / w.sum()
    mp = (w[:, None] * P).sum(0)
    mq = (w[:, None] * Q).sum(0)
    H = ((P - mp) * w[:, None]).T @ (Q - mq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    R = R.T                      # row-vector convention
    return R, mq - mp @ R


def superpose_core(P, Q, n_iter=5, cutoff=3.0, min_frac=0.5, min_pts=12):
    """Kabsch with iterative outlier rejection by DISTANCE, not by a fixed fraction.

    Loops and termini move between apo and holo, and including them biases the superposition away
    from the rigid part. But trimming a fixed fraction each round compounds: keeping 70% over five
    rounds leaves 17% of the residues, which fits almost perfectly and represents nothing. Reject
    residues beyond `cutoff` instead, with a floor so a genuinely flexible protein cannot be
    whittled down to a sliver.

    Returns (R, t, rmsd over the retained core, n_used).
    """
    R, t = kabsch(P, Q)
    idx = np.arange(len(P))
    floor = max(min_pts, int(min_frac * len(P)))
    for _ in range(n_iter):
        d = np.linalg.norm(P @ R + t - Q, axis=1)
        keep = np.where(d < cutoff)[0]
        if len(keep) < floor:
            keep = np.argsort(d)[:floor]
        if len(keep) == len(idx) and np.array_equal(keep, idx):
            break
        idx = keep
        R, t = kabsch(P[idx], Q[idx])
    d = np.linalg.norm(P[idx] @ R + t - Q[idx], axis=1)
    return R, t, float(np.sqrt((d ** 2).mean())), len(idx)


def apo_to_holo(apo_id, holo_id, aligner=None, min_matched=20):
    """Transform carrying the apo structure into the frame of its holo counterpart.

    Returns dict with R, t, core RMSD, counts -- or None with a reason when it cannot be built.
    """
    ap = os.path.join(APO_RGRAPH, apo_id + '.pt')
    hp = os.path.join(HOLO_RGRAPH, holo_id + '.pt')
    if not (os.path.exists(ap) and os.path.exists(hp)):
        return None, 'missing_rgraph'
    Pa, sa = load_residues(ap)
    Ph, sh = load_residues(hp)
    # A few preprocessed structures carry non-finite coordinates; Kabsch's SVD then fails to
    # converge and takes the whole job down. Name the failure instead of crashing on it.
    if not (np.isfinite(Pa).all() and np.isfinite(Ph).all()):
        return None, 'non_finite_coords'
    ia, ib = matched_indices(sa, sh, aligner)
    if len(ia) < min_matched:
        return None, f'too_few_matched({len(ia)})'
    R, t, rmsd, n = superpose_core(Pa[ia], Ph[ib])
    if not (np.isfinite(R).all() and np.isfinite(t).all()):
        return None, 'superposition_failed'
    return dict(R=R, t=t, core_rmsd=rmsd, n_core=n, n_matched=len(ia),
                n_apo=len(Pa), n_holo=len(Ph)), None
