"""
Patch selection strategies for surface docking.

Two strategies are provided:

1. surface_patches  — selects patches from surface-level site predictions
                      (stored in the HDF5 surface embedding).  Used for
                      holo, apo, and DB5 benchmarks.

2. residue_graph_patches — selects patches from residue-graph-level site
                           predictions (stored in the HDF5 graph embedding).
                           Used for AlphaFold benchmarks.
"""

from typing import List, Tuple
import numpy as np
import torch
from scipy.spatial.distance import cdist


def surface_patches(
    site_pred_raw: np.ndarray,
    neighbors: list,
    n_patches: int = 100,
    min_patch_size: int = 10,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Select geodesic patches from surface-level site predictions.

    Takes the top-K vertices by sigmoid(site_pred) score as patch centres
    and returns the geodesic neighbourhood of each centre.

    Args:
        site_pred_raw:  (N,) raw (pre-sigmoid) site prediction scores.
        neighbors:      Precomputed geodesic neighbor lists from
                        ``geometry.geodesic_neighbors``.
        n_patches:      Maximum number of patches to return.
        min_patch_size: Minimum number of vertices a patch must contain
                        to be included.

    Returns:
        patches:        List of 1-D index arrays, one per selected patch.
        center_indices: List of vertex indices used as patch centres.
    """
    scores = torch.sigmoid(torch.from_numpy(np.asarray(site_pred_raw).flatten())).numpy()
    # Top-K centres by score
    top_k = min(n_patches, len(scores))
    centers = np.argsort(scores)[::-1][:top_k]

    patches, center_indices = [], []
    for c in centers:
        patch = neighbors[int(c)]
        if len(patch) >= min_patch_size:
            patches.append(patch)
            center_indices.append(int(c))

    return patches, center_indices


def residue_graph_patches(
    verts: np.ndarray,
    hdf5_file,
    h5_key: str,
    neighbors: list,
    n_patches: int = 20,
    threshold: float = 0.5,
    min_distance: float = 5.0,
    min_patch_size: int = 10,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Select surface patches using residue-graph-level site predictions.

    Reads residue-level ``site_pred`` logits and ``node_pos`` coordinates
    from ``hdf5_file['embedding']['graph'][h5_key]``.  Each predicted
    interface residue is mapped to its nearest surface vertex; patches are
    then created around those vertices, with a minimum-distance constraint
    to avoid redundant centres.

    Args:
        verts:         (N, 3) surface vertices in the same coordinate frame
                       as ``node_pos`` stored in the HDF5 file.
        hdf5_file:     Open HDF5 file handle.
        h5_key:        Key for this protein under
                       ``hdf5_file['embedding']['graph']``.
        neighbors:     Precomputed geodesic neighbor lists.
        n_patches:     Maximum number of patches to return.
        threshold:     Sigmoid threshold for selecting interface residues.
        min_distance:  Minimum Euclidean distance (Angstroms) between patch
                       centres; prevents overlapping patches.
        min_patch_size: Minimum vertices per patch.

    Returns:
        patches:        List of 1-D index arrays, one per selected patch.
        center_indices: List of vertex indices used as patch centres.
    """
    site_pred_raw = np.array(hdf5_file['embedding']['graph'][h5_key]['site_pred'])
    node_pos      = np.array(hdf5_file['embedding']['graph'][h5_key]['node_pos'])

    scores   = torch.sigmoid(torch.from_numpy(site_pred_raw)).numpy().flatten()
    selected = np.where(scores > threshold)[0]
    if len(selected) == 0:
        return [], []

    # Sort residues by score (highest first)
    selected = selected[np.argsort(scores[selected])[::-1]]

    # Map each residue to its nearest surface vertex
    dists        = cdist(node_pos[selected], verts)   # (M, N)
    closest_vert = np.argmin(dists, axis=1)            # (M,)

    patches, center_indices = [], []
    used = set()
    for vert_idx in closest_vert:
        if len(patches) >= n_patches:
            break
        if vert_idx in used:
            continue
        if min_distance > 0 and len(center_indices) > 0:
            existing_coords = verts[center_indices]
            if np.any(np.linalg.norm(existing_coords - verts[vert_idx], axis=1) < min_distance):
                continue
        patch = neighbors[vert_idx]
        if len(patch) >= min_patch_size:
            patches.append(patch)
            center_indices.append(int(vert_idx))
            used.add(vert_idx)

    return patches, center_indices
