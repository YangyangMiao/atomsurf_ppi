"""
Geodesic neighbor computation on surface meshes.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


def geodesic_neighbors(points: np.ndarray, radius: float = 15.0, k: int = 20) -> list:
    """
    Compute geodesic neighbors for each surface vertex within a given radius.

    Builds a k-nearest-neighbor graph on the surface points, then uses
    all-pairs shortest paths to approximate geodesic distances.

    Args:
        points: (N, 3) array of surface vertex coordinates (in Angstroms).
        radius: Geodesic distance cutoff in Angstroms.
        k:      Number of nearest neighbors for graph construction.

    Returns:
        List of N arrays, where entry i contains the indices of all vertices
        within geodesic distance `radius` of vertex i (including i itself).
    """
    n = len(points)
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(points)
    distances, indices = nbrs.kneighbors(points)

    rows = np.repeat(np.arange(n), k)
    cols = indices.flatten()
    weights = distances.flatten()
    adj = csr_matrix((weights, (rows, cols)), shape=(n, n))

    geo_dists = shortest_path(csgraph=adj, directed=False)
    return [np.where(geo_dists[i] <= radius)[0] for i in range(n)]
