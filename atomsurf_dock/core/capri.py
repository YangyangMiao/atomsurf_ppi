"""
CAPRI / DockQ pose quality, loaded from the reference implementation rather than
reimplemented here.

``compute_RMSD``, ``compute_CRMSD``, ``compute_IRMSD``, ``compute_Fnat`` and
``compute_DockQ`` live in ``point_cloud.py``, which is
Copyright (2023) Bytedance Ltd. and licensed CC BY-NC 4.0. That license does not
allow redistributing the code inside this repository, so the file is not
vendored: point ``ATOMSURF_POINTCLOUD`` at your own copy instead.

    export ATOMSURF_POINTCLOUD=/path/to/dir/containing/point_cloud.py

Reimplementing them is deliberately avoided: every number in the reports came out
of these functions, and a subtly different interface cutoff or CA-selection rule
would silently make new results incomparable with the old ones.

Convention, matching the rest of the pipeline: ``coords @ R + t``, no transpose.
A is the moved partner, B stays fixed.
"""

import os
import sys

import numpy as np

_PC_DIR = os.environ.get('ATOMSURF_POINTCLOUD',
                         '/work/lpdi/users/ymiao/code/sbatch/pinderlog')

if _PC_DIR not in sys.path:
    sys.path.insert(0, _PC_DIR)

try:
    from point_cloud import (compute_CRMSD, compute_DockQ, compute_Fnat,
                             compute_IRMSD, compute_RMSD)
except ImportError as e:  # a clear instruction beats a bare ModuleNotFoundError
    raise ImportError(
        f'could not import point_cloud from {_PC_DIR!r}: {e}\n'
        'CAPRI/DockQ metrics come from the CC BY-NC point_cloud.py, which is not '
        'shipped with this repository. Set ATOMSURF_POINTCLOUD to the directory '
        'holding your copy.') from None

IFACE_CUTOFF = 8.0   # the cutoff behind every number reported for this project


def classify_capri(fnat, lrms, irms):
    """The standard CAPRI bands. NaN inputs are Incorrect rather than an error: a
    pose whose metrics could not be computed is not a successful prediction."""
    if np.isnan(fnat) or np.isnan(lrms) or np.isnan(irms):
        return 'Incorrect'
    if fnat >= 0.5 and (lrms <= 1.0 or irms <= 1.0):
        return 'High'
    if fnat >= 0.3 and (lrms <= 5.0 or irms <= 2.0):
        return 'Medium'
    if fnat >= 0.1 and (lrms <= 10.0 or irms <= 4.0):
        return 'Acceptable'
    return 'Incorrect'


def evaluate_metrics(coords_A, coords_B, R, t):
    """CA-level quality of the pose that maps A onto B.

    ``coords_A`` / ``coords_B`` are CA coordinates in the bound complex frame, so
    the ground truth is the identity transform and the whole error lives in
    ``(R, t)``.

    Returns complex / ligand / interface RMSD, Fnat, DockQ and the CAPRI class.
    Ligand RMSD here is over CA atoms, a different and much gentler quantity than
    the surface-vertex RMSD the pool generator reports -- see README_sc2.md.
    """
    pred_A = coords_A @ R + t
    lrmsd = compute_RMSD(pred_A, coords_A)
    crmsd = compute_CRMSD(np.vstack([pred_A, coords_B]),
                          np.vstack([coords_A, coords_B]))
    irmsd = compute_IRMSD(pred_A, coords_B, coords_A, coords_B,
                          iface_cutoff=IFACE_CUTOFF)
    fnat = compute_Fnat(pred_A, coords_B, coords_A, coords_B,
                        iface_cutoff=IFACE_CUTOFF)
    dockq = compute_DockQ(fnat, irmsd, lrmsd)
    return {'complex_rmsd': crmsd, 'ligand_rmsd': lrmsd, 'interface_rmsd': irmsd,
            'fnat': fnat, 'dockq': dockq,
            'capri': classify_capri(fnat, lrmsd, irmsd)}
