"""
RANSAC feature-matching + ICP refinement for surface patch alignment.
"""

from typing import Optional, Tuple
import numpy as np
import open3d as o3d


def ransac_icp(
    pts_A: np.ndarray,
    nrm_A: np.ndarray,
    feat_A: np.ndarray,
    pts_B: np.ndarray,
    nrm_B: np.ndarray,
    feat_B: np.ndarray,
    distance_threshold: float = 2.0,
    ransac_n: int = 4,
    max_iterations: int = 900_000,
) -> Tuple[Optional[np.ndarray], Optional[float], Optional[float]]:
    """
    Align surface patch A onto surface patch B via RANSAC + ICP.

    Surface features (feat_A / feat_B) are L2-normalised before matching.
    Normals of A are flipped because the ligand surface faces inward toward
    the receptor.

    Args:
        pts_A:  (M, 3) vertices of patch A (ligand).
        nrm_A:  (M, 3) normals of patch A (will be negated internally).
        feat_A: (M, D) surface embedding for patch A (inv_emb).
        pts_B:  (K, 3) vertices of patch B (receptor).
        nrm_B:  (K, 3) normals of patch B.
        feat_B: (K, D) surface embedding for patch B (emb).
        distance_threshold: Max point distance for RANSAC correspondences and
                            ICP (Angstroms).
        ransac_n:       Minimal correspondence set size for RANSAC.
        max_iterations: RANSAC convergence criterion (max iterations).

    Returns:
        T:           (4, 4) transformation matrix that maps A -> B frame,
                     or None if alignment failed.
        fitness:     ICP fitness score (fraction of inlier correspondences),
                     or None if failed.
        inlier_rmse: ICP inlier RMSE (Angstroms), or None if failed.
    """
    def _normalise(f: np.ndarray) -> np.ndarray:
        return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)

    def _attempt(n_pts: int, n_iter: int) -> Optional[Tuple]:
        pcd_A = o3d.geometry.PointCloud()
        pcd_A.points = o3d.utility.Vector3dVector(pts_A)
        pcd_A.normals = o3d.utility.Vector3dVector(-nrm_A)  # flip ligand normals

        pcd_B = o3d.geometry.PointCloud()
        pcd_B.points = o3d.utility.Vector3dVector(pts_B)
        pcd_B.normals = o3d.utility.Vector3dVector(nrm_B)

        fpfh_A = o3d.pipelines.registration.Feature()
        fpfh_A.data = _normalise(feat_A).T
        fpfh_B = o3d.pipelines.registration.Feature()
        fpfh_B.data = _normalise(feat_B).T

        result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            pcd_A, pcd_B, fpfh_A, fpfh_B, False,
            distance_threshold,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            n_pts,
            [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnNormal(np.pi / 2),
            ],
            o3d.pipelines.registration.RANSACConvergenceCriteria(n_iter, confidence=0.999),
        )
        if len(result_ransac.correspondence_set) == 0:
            return None

        # Refine with Point-to-Plane ICP
        pcd_A_init = o3d.geometry.PointCloud(pcd_A)
        pcd_A_init.transform(result_ransac.transformation)
        icp = o3d.pipelines.registration.registration_icp(
            pcd_A_init, pcd_B, distance_threshold, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        )
        T = icp.transformation @ result_ransac.transformation
        return T, icp.fitness, icp.inlier_rmse

    # Try with requested ransac_n, fall back to smaller sets if needed
    result = _attempt(ransac_n, max_iterations)
    if result is None and ransac_n > 3:
        result = _attempt(3, max_iterations // 3)
    if result is None:
        result = _attempt(2, max_iterations // 9)

    if result is None:
        return None, None, None
    return result
