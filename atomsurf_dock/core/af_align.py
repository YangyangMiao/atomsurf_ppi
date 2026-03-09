"""
Superimpose an AlphaFold (or any mobile) PDB structure onto a reference
(holo) PDB structure using iterative CA-atom superimposition.
"""

from typing import Tuple
import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdb as pdb_io
import biotite.sequence as seq
import biotite.sequence.align as align_mod


_THREE_TO_ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
}


def _load_ca(pdb_path: str) -> Tuple[np.ndarray, seq.ProteinSequence]:
    """Load CA coordinates and sequence from a PDB file."""
    pdb = pdb_io.PDBFile.read(pdb_path)
    structure = pdb_io.get_structure(pdb, model=1)
    structure = structure[struc.filter_amino_acids(structure)]
    ca_idx = np.where(structure.atom_name == 'CA')[0]
    sequence = seq.ProteinSequence(
        ''.join(_THREE_TO_ONE.get(r, 'X') for r in structure[ca_idx].res_name)
    )
    return structure.coord[ca_idx], sequence


def superimpose_pdb(
    mobile_path: str,
    fixed_path: str,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """
    Superimpose a mobile structure onto a fixed reference using CA atoms.

    The alignment proceeds in two stages:
    1. BLOSUM62-guided sequence alignment to identify matched CA pairs.
    2. Iterative Kabsch superimposition with IQR-based outlier removal.

    Transformation convention::

        aligned_coords = mobile_coords @ R.T + t

    Args:
        mobile_path: Path to the mobile PDB file (e.g. AlphaFold model).
        fixed_path:  Path to the fixed reference PDB file (e.g. holo).

    Returns:
        R:        (3, 3) rotation matrix.
        t:        (3,)  translation vector.
        rmsd:     CA RMSD of the final alignment (Angstroms).
        n_anchors: Number of CA atoms used in the final Kabsch step.

    Raises:
        ValueError: If fewer than 3 anchor CA atoms could be identified.
    """
    mobile_ca, mobile_seq = _load_ca(mobile_path)
    fixed_ca,  fixed_seq  = _load_ca(fixed_path)

    matrix = align_mod.SubstitutionMatrix(
        seq.ProteinSequence.alphabet, seq.ProteinSequence.alphabet, 'BLOSUM62'
    )
    alignment = align_mod.align_optimal(
        fixed_seq, mobile_seq, matrix, (-10, -1),
        terminal_penalty=False, max_number=1,
    )[0]

    score_mat = matrix.score_matrix()
    codes = align_mod.get_codes(alignment)
    anchor_mask = (
        (score_mat[codes[0], codes[1]] > 0) &
        (codes[0] != -1) & (codes[1] != -1)
    )
    anchors = alignment.trace[anchor_mask]

    if len(anchors) < 3:
        raise ValueError(
            f"Too few alignment anchors ({len(anchors)}) between "
            f"{mobile_path} and {fixed_path}"
        )

    fix_ca = fixed_ca[anchors[:, 0]]
    mob_ca = mobile_ca[anchors[:, 1]]

    # Iterative outlier removal (IQR-based, up to 10 rounds)
    for _ in range(10):
        fix_c = fix_ca.mean(0)
        mob_c = mob_ca.mean(0)
        H = (mob_ca - mob_c).T @ (fix_ca - fix_c)
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        t = fix_c - R @ mob_c

        sq_dist = np.sum((fix_ca - (mob_ca @ R.T + t)) ** 2, axis=1)
        q1, q3  = np.quantile(sq_dist, [0.25, 0.75])
        keep    = sq_dist <= q3 + 1.5 * (q3 - q1)
        if np.all(keep) or keep.sum() < 3:
            break
        fix_ca, mob_ca = fix_ca[keep], mob_ca[keep]

    # Final Kabsch superimposition
    fix_c = fix_ca.mean(0)
    mob_c = mob_ca.mean(0)
    H = (mob_ca - mob_c).T @ (fix_ca - fix_c)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = fix_c - R @ mob_c

    aligned = mob_ca @ R.T + t
    rmsd = float(np.sqrt(np.mean(np.sum((fix_ca - aligned) ** 2, axis=1))))
    return R, t, rmsd, len(fix_ca)
