"""
Reading CA coordinates out of PDB files, for the CA-level metrics.

Kept byte-for-byte equivalent to the loader used to produce the reported tables so
the numbers stay comparable; see `core.capri` for the metrics themselves.
"""

import numpy as np
from biotite.structure.io import pdb
import biotite.structure as struc


def load_structure(pdb_path):
    return pdb.PDBFile.read(pdb_path).get_structure(model=1)


def ca_coords_by_resid(atoms):
    """res_id -> CA coordinate.

    Keying on res_id alone collapses residues that share a number across chains.
    That is intentional here: the benchmark's receptor and ligand files are read
    separately and each is renumbered contiguously, so within one file the ids are
    unique. Do not reuse this on a multi-chain complex file.
    """
    ca = atoms[struc.filter_amino_acids(atoms) & (atoms.atom_name == 'CA')]
    return {at.res_id: at.coord for at in ca}


def load_holo_coords(holo_A_path, holo_B_path):
    """CA coordinates of the two partners, each ordered by residue number."""
    out = []
    for path in (holo_A_path, holo_B_path):
        d = ca_coords_by_resid(load_structure(path))
        c = np.array([d[r] for r in sorted(d)])
        if len(c) < 3:
            raise ValueError(f'too few CA atoms in {path}: {len(c)}')
        out.append(c)
    return out[0], out[1]
