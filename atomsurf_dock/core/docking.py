"""
Core docking loops.

Two modes are provided:

``run_docking_single``
    Single loop over ligand (A) patches; receptor (B) is a fixed region
    (typically the ground-truth interface vertices).  Used for holo, apo,
    and DB5 benchmarks.

``run_docking_double``
    Double loop over ligand × receptor patches; both sides are predicted.
    Used for the AlphaFold benchmark.

In both cases the evaluation protocol is:
    1. Apply a random rigid perturbation to the ligand surface.
    2. Use RANSAC + ICP to recover the original docking pose.
    3. Measure RMSD between the recovered position and the true position.
"""

from typing import List, Tuple
import numpy as np
import open3d as o3d
from pyquaternion import Quaternion

from .ransac import ransac_icp


def _apply_transform(T: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """Apply a (4, 4) homogeneous transform to (N, 3) points."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(verts)
    pcd.transform(T)
    return np.asarray(pcd.points)


def _surface_rmsd(verts_orig: np.ndarray, verts_perturbed: np.ndarray,
                  T: np.ndarray) -> float:
    """
    RMSD between original ligand vertices and RANSAC-recovered vertices.

    A value near 0 means the docking perfectly recovered the original pose.
    """
    recovered = _apply_transform(T, verts_perturbed)
    return float(np.sqrt(np.mean(np.sum((verts_orig - recovered) ** 2, axis=1))))


def run_docking_single(
    key_A: str,
    key_B: str,
    feat_A: np.ndarray,
    feat_B: np.ndarray,
    verts_A: np.ndarray,
    normals_A: np.ndarray,
    verts_B: np.ndarray,
    normals_B: np.ndarray,
    patches_A: List[np.ndarray],
    idx_B: np.ndarray,
    n_iterations: int = 1,
    distance_threshold: float = 2.0,
    ransac_n: int = 4,
    ransac_iterations: int = 900_000,
    early_stop_rmsd: float = 3.0,
) -> Tuple[List[float], List[dict]]:
    """
    Single-loop docking: iterate over ligand patches against a fixed receptor region.

    For each random perturbation of the ligand surface, each ligand patch is
    tested against the fixed receptor region (``idx_B``) via RANSAC + ICP.
    Iteration stops early if a pose with RMSD < ``early_stop_rmsd`` is found.

    Args:
        key_A:              HDF5 key for the ligand (used for labelling results).
        key_B:              HDF5 key for the receptor.
        feat_A:             (N_A, D) ligand surface features (``inv_emb``).
        feat_B:             (N_B, D) receptor surface features (``emb``).
        verts_A:            (N_A, 3) ligand surface vertices.
        normals_A:          (N_A, 3) ligand surface normals.
        verts_B:            (N_B, 3) receptor surface vertices.
        normals_B:          (N_B, 3) receptor surface normals.
        patches_A:          Ligand patches — list of 1-D vertex index arrays.
        idx_B:              1-D array of receptor vertex indices to match against
                            (e.g. ground-truth interface vertices from cdist < 2).
        n_iterations:       Number of random rigid perturbations to attempt.
        distance_threshold: RANSAC/ICP correspondence distance (Angstroms).
        ransac_n:           RANSAC minimal set size.
        ransac_iterations:  RANSAC max iterations.
        early_stop_rmsd:    Stop searching once RMSD drops below this value.

    Returns:
        rmsd_list: All RMSD values from successful alignments.
        results:   List of dicts with per-alignment details
                   (keys: key_A, key_B, rmsd, fitness, inlier_rmse,
                   rotation, translation, patch_A_idx, iteration).
    """
    rotations    = [Quaternion.random().rotation_matrix for _ in range(n_iterations)]
    translations = [np.random.uniform(-20, 20, 3)       for _ in range(n_iterations)]

    pts_B  = verts_B[idx_B]
    nrm_B  = normals_B[idx_B]
    fea_B  = feat_B[idx_B]

    rmsd_list, results = [], []

    for i, (R_rand, t_rand) in enumerate(zip(rotations, translations)):
        verts_A_p   = verts_A   @ R_rand + t_rand
        normals_A_p = normals_A @ R_rand

        best_rmsd = float('inf')

        for ai, patch_A in enumerate(patches_A):
            if len(patch_A) < 10 or len(idx_B) < 10:
                continue
            try:
                T, fitness, inlier_rmse = ransac_icp(
                    verts_A_p[patch_A],   normals_A_p[patch_A],  feat_A[patch_A],
                    pts_B,                nrm_B,                  fea_B,
                    distance_threshold=distance_threshold,
                    ransac_n=ransac_n,
                    max_iterations=ransac_iterations,
                )
                if T is None:
                    continue

                rmsd = _surface_rmsd(verts_A, verts_A_p, T)
                rmsd_list.append(rmsd)

                R_T = T[:3, :3]
                t_T = T[:3, 3]
                results.append({
                    'key_A':        key_A,
                    'key_B':        key_B,
                    'rmsd':         rmsd,
                    'fitness':      fitness,
                    'inlier_rmse':  inlier_rmse,
                    'rotation':     R_rand @ R_T.T,
                    'translation':  t_rand @ R_T.T + t_T,
                    'patch_A_idx':  ai,
                    'iteration':    i,
                })
                if rmsd < best_rmsd:
                    best_rmsd = rmsd
                if best_rmsd < early_stop_rmsd:
                    break
            except Exception:
                continue

        if best_rmsd < early_stop_rmsd:
            break

    return rmsd_list, results


def run_docking_double(
    key_A: str,
    key_B: str,
    feat_A: np.ndarray,
    feat_B: np.ndarray,
    verts_A: np.ndarray,
    normals_A: np.ndarray,
    verts_B: np.ndarray,
    normals_B: np.ndarray,
    patches_A: List[np.ndarray],
    patches_B: List[np.ndarray],
    n_iterations: int = 1,
    distance_threshold: float = 2.0,
    ransac_n: int = 4,
    ransac_iterations: int = 900_000,
    early_stop_rmsd: float = 3.0,
) -> Tuple[List[float], List[dict]]:
    """
    Double-loop docking: iterate over ligand patches × receptor patches.

    Both patch lists are predicted (e.g. from residue-graph site predictions).
    Used for the AlphaFold benchmark where no ground-truth interface is assumed.

    Args:
        key_A, key_B:       HDF5 keys for labelling.
        feat_A:             (N_A, D) ligand surface features (``inv_emb``).
        feat_B:             (N_B, D) receptor surface features (``emb``).
        verts_A / normals_A: (N_A, 3) ligand geometry.
        verts_B / normals_B: (N_B, 3) receptor geometry.
        patches_A:          List of 1-D ligand patch index arrays.
        patches_B:          List of 1-D receptor patch index arrays.
        n_iterations:       Random perturbations to attempt.
        distance_threshold: RANSAC/ICP distance (Angstroms).
        ransac_n:           RANSAC minimal set size.
        ransac_iterations:  RANSAC max iterations.
        early_stop_rmsd:    Stop once a pose with RMSD < this is found.

    Returns:
        rmsd_list: All RMSD values from successful alignments.
        results:   List of dicts with per-alignment details
                   (keys: key_A, key_B, rmsd, fitness, inlier_rmse,
                   rotation, translation, patch_A_idx, patch_B_idx, iteration).
    """
    rotations    = [Quaternion.random().rotation_matrix for _ in range(n_iterations)]
    translations = [np.random.uniform(-20, 20, 3)       for _ in range(n_iterations)]

    rmsd_list, results = [], []

    for i, (R_rand, t_rand) in enumerate(zip(rotations, translations)):
        verts_A_p   = verts_A   @ R_rand + t_rand
        normals_A_p = normals_A @ R_rand

        best_rmsd = float('inf')

        for ai, patch_A in enumerate(patches_A):
            if len(patch_A) < 10:
                continue
            for bi, patch_B in enumerate(patches_B):
                if len(patch_B) < 10:
                    continue
                try:
                    T, fitness, inlier_rmse = ransac_icp(
                        verts_A_p[patch_A],   normals_A_p[patch_A],  feat_A[patch_A],
                        verts_B[patch_B],     normals_B[patch_B],    feat_B[patch_B],
                        distance_threshold=distance_threshold,
                        ransac_n=ransac_n,
                        max_iterations=ransac_iterations,
                    )
                    if T is None:
                        continue

                    rmsd = _surface_rmsd(verts_A, verts_A_p, T)
                    rmsd_list.append(rmsd)

                    R_T = T[:3, :3]
                    t_T = T[:3, 3]
                    results.append({
                        'key_A':        key_A,
                        'key_B':        key_B,
                        'rmsd':         rmsd,
                        'fitness':      fitness,
                        'inlier_rmse':  inlier_rmse,
                        'rotation':     R_rand @ R_T.T,
                        'translation':  t_rand @ R_T.T + t_T,
                        'patch_A_idx':  ai,
                        'patch_B_idx':  bi,
                        'iteration':    i,
                    })
                    if rmsd < best_rmsd:
                        best_rmsd = rmsd
                    if best_rmsd < early_stop_rmsd:
                        break
                except Exception:
                    continue

            if best_rmsd < early_stop_rmsd:
                break

        if best_rmsd < early_stop_rmsd:
            break

    return rmsd_list, results
