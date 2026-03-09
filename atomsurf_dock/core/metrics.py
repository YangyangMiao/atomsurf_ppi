"""
Docking result statistics and JSON serialization helpers.
"""

from typing import List, Optional
import numpy as np


def compute_statistics(rmsd_list: List[float], name: str = "") -> Optional[dict]:
    """
    Compute summary statistics for a list of docking RMSD values.

    Args:
        rmsd_list: List of best-RMSD values, one per docking case.
        name:      Optional label for this result set.

    Returns:
        Dict with keys: name, count, mean, median, std, min, max,
        n_lt_5, n_lt_10, pct_lt_5, pct_lt_10.
        Returns None if rmsd_list is empty.
    """
    if not rmsd_list:
        return None
    arr = np.asarray(rmsd_list, dtype=float)
    return {
        'name':      name,
        'count':     int(len(arr)),
        'mean':      float(np.mean(arr)),
        'median':    float(np.median(arr)),
        'std':       float(np.std(arr)),
        'min':       float(np.min(arr)),
        'max':       float(np.max(arr)),
        'n_lt_5':    int(np.sum(arr < 5)),
        'n_lt_10':   int(np.sum(arr < 10)),
        'pct_lt_5':  float(np.mean(arr < 5) * 100),
        'pct_lt_10': float(np.mean(arr < 10) * 100),
    }


def json_serialize(obj):
    """
    JSON default serializer for numpy scalar and array types.

    Pass this as the ``default`` argument to ``json.dump``.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return str(obj)
