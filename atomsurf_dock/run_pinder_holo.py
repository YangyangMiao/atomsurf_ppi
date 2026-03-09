#!/usr/bin/env python3
"""
Pinder holo docking benchmark.

Docks holo (bound) structures from the Pinder test set.  The ligand (chain L)
is randomly perturbed and recovered using surface feature matching.  The
receptor (chain R) ground-truth interface vertices are used as the target
region (single-loop mode).

HDF5 layout expected:
    embedding/surface/{key}/verts       (N, 3)
    embedding/surface/{key}/faces       (F, 3)
    embedding/surface/{key}/vnormals    (N, 3)
    embedding/surface/{key}/inv_emb     (N, D)   ligand features
    embedding/surface/{key}/emb         (N, D)   receptor features
    embedding/surface/{key}/site_pred   (N,)     raw site predictions

Usage:
    python run_pinder_holo.py --hdf5 <path> --index <parquet> --output <dir>
"""

import os
import sys
import time
import json
import pickle
import argparse
import numpy as np
import pandas as pd
import h5py
from datetime import datetime
from multiprocessing import Pool
from scipy.spatial.distance import cdist

# Allow imports from the core package when running from this directory
sys.path.insert(0, os.path.dirname(__file__))
from core.geometry       import geodesic_neighbors
from core.patch_selection import surface_patches
from core.docking        import run_docking_single
from core.metrics        import compute_statistics, json_serialize

os.environ['OMP_NUM_THREADS']      = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS']      = '1'


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _process_pair(args):
    """Process one ligand-receptor pair (runs in a worker process)."""
    key_L, key_R, hdf5_path, cfg = args
    pair_id = f"{key_L}--{key_R}"
    t0 = time.time()

    try:
        h5 = h5py.File(hdf5_path, 'r', swmr=True, libver='latest')
        surf = h5['embedding']['surface']

        if key_L not in surf or key_R not in surf:
            h5.close()
            return {'pair_id': pair_id, 'status': 'missing_key',
                    'error': f'Key not found: {key_L} or {key_R}',
                    'time': time.time() - t0}

        # Load ligand (A) surface
        verts_A   = np.array(surf[key_L]['verts'])
        normals_A = np.array(surf[key_L]['vnormals'])
        feat_A    = np.array(surf[key_L]['inv_emb'])
        site_A    = np.array(surf[key_L]['site_pred'])

        # Load receptor (B) surface
        verts_B   = np.array(surf[key_R]['verts'])
        normals_B = np.array(surf[key_R]['vnormals'])
        feat_B    = np.array(surf[key_R]['emb'])

        h5.close()

        # Ground-truth receptor interface vertices (cdist < 2 Å)
        dist_mat = cdist(verts_A, verts_B)
        _, idx_B = np.where(dist_mat < 2.0)
        idx_B = np.unique(idx_B)

        if len(idx_B) == 0:
            return {'pair_id': pair_id, 'status': 'no_interface',
                    'time': time.time() - t0}

        # Geodesic neighbors and patch selection for ligand
        neighbors_A = geodesic_neighbors(verts_A, radius=cfg['geo_radius'])
        patches_A, _ = surface_patches(site_A, neighbors_A,
                                        n_patches=cfg['n_patches'])

        if not patches_A:
            return {'pair_id': pair_id, 'status': 'no_patches',
                    'time': time.time() - t0}

        rmsd_list, detail = run_docking_single(
            key_L, key_R, feat_A, feat_B,
            verts_A, normals_A, verts_B, normals_B,
            patches_A, idx_B,
            n_iterations=cfg['n_iterations'],
            ransac_iterations=cfg['ransac_iterations'],
        )

        return {
            'pair_id':    pair_id,
            'key_L':      key_L,
            'key_R':      key_R,
            'status':     'success',
            'best_rmsd':  float(min(rmsd_list)) if rmsd_list else None,
            'all_rmsds':  rmsd_list,
            'n_attempts': len(rmsd_list),
            'detail':     detail,
            'time':       time.time() - t0,
        }

    except Exception as e:
        import traceback
        return {'pair_id': pair_id, 'status': 'error',
                'error': f'{e}\n{traceback.format_exc()}',
                'time': time.time() - t0}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Pinder holo docking benchmark')
    parser.add_argument('--hdf5',     required=True, help='Path to HDF5 embedding file')
    parser.add_argument('--index',    required=True, help='Path to Pinder index parquet')
    parser.add_argument('--output',   required=True, help='Output directory')
    parser.add_argument('--n_cores',  type=int, default=40)
    parser.add_argument('--n_iter',   type=int, default=1,
                        help='Random perturbations per pair')
    parser.add_argument('--n_patches',type=int, default=100,
                        help='Max ligand patches to try')
    parser.add_argument('--ransac_iter', type=int, default=900_000)
    parser.add_argument('--max_cases',   type=int, default=0,
                        help='Limit number of cases (0 = all)')
    args = parser.parse_args()

    cfg = {
        'n_iterations':      args.n_iter,
        'n_patches':         args.n_patches,
        'ransac_iterations': args.ransac_iter,
        'geo_radius':        15.0,
    }

    os.makedirs(args.output, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    print('=' * 65)
    print('PINDER HOLO DOCKING BENCHMARK')
    print('=' * 65)
    print(f'HDF5:    {args.hdf5}')
    print(f'Index:   {args.index}')
    print(f'Output:  {args.output}')
    print(f'Cores:   {args.n_cores}  |  Iterations: {args.n_iter}  |  Patches: {args.n_patches}')

    # Load Pinder test pairs
    index = pd.read_parquet(args.index)
    test  = index[index['split'] == 'test']

    # Check which keys exist in the HDF5
    h5 = h5py.File(args.hdf5, 'r', swmr=True, libver='latest')
    available = set(h5['embedding']['surface'].keys())
    h5.close()

    pairs = []
    for _, row in test.iterrows():
        key_L, key_R = row['id'].split('--')
        if key_L in available and key_R in available:
            pairs.append((key_L, key_R))

    print(f'Valid pairs: {len(pairs)} / {len(test)}')

    if args.max_cases > 0:
        pairs = pairs[:args.max_cases]
        print(f'Limited to {args.max_cases} cases')

    mp_args = [(kL, kR, args.hdf5, cfg) for kL, kR in pairs]

    t_start = time.time()
    successful, failed = [], []

    with Pool(processes=args.n_cores) as pool:
        for i, result in enumerate(pool.imap(lambda a: _process_pair(a), mp_args), 1):
            if result['status'] == 'success':
                successful.append(result)
                pkl = os.path.join(args.output, f"{result['pair_id']}.pkl")
                with open(pkl, 'wb') as f:
                    pickle.dump(result, f)
            else:
                failed.append(result)

            if i % 20 == 0 or i == len(mp_args):
                rmsds = [r['best_rmsd'] for r in successful if r['best_rmsd'] is not None]
                print(f'  [{i}/{len(mp_args)}] success={len(successful)} '
                      f'failed={len(failed)} '
                      f'mean_rmsd={np.mean(rmsds):.2f}' if rmsds else
                      f'  [{i}/{len(mp_args)}] success={len(successful)} failed={len(failed)}')

    t_total = time.time() - t_start

    best_rmsds = [r['best_rmsd'] for r in successful if r['best_rmsd'] is not None]
    stats = compute_statistics(best_rmsds, 'pinder_holo')

    # Save summary
    summary = {
        'config': cfg | {'n_cores': args.n_cores},
        'counts': {'total': len(pairs), 'success': len(successful), 'failed': len(failed)},
        'stats':  stats,
        'timing': {'total_s': t_total, 'mean_per_case_s':
                   float(np.mean([r['time'] for r in successful])) if successful else None},
        'failed_pairs': [r['pair_id'] for r in failed],
        'timestamp': timestamp,
    }
    with open(os.path.join(args.output, f'summary_{timestamp}.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=json_serialize)

    if best_rmsds:
        np.save(os.path.join(args.output, f'best_rmsd_{timestamp}.npy'),
                np.array(best_rmsds))

        # Per-case CSV
        rows = [{'pair_id': r['pair_id'], 'best_rmsd': r['best_rmsd'],
                 'n_attempts': r['n_attempts'], 'time_s': r['time']}
                for r in successful]
        pd.DataFrame(rows).to_csv(
            os.path.join(args.output, f'results_{timestamp}.csv'), index=False)

        # Plot
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(best_rmsds, bins=50, range=(0, 50), color='steelblue', edgecolor='k')
            ax.axvline(5,  color='r',      linestyle='--', label='5 Å')
            ax.axvline(10, color='orange', linestyle='--', label='10 Å')
            ax.set_xlabel('Best RMSD (Å)')
            ax.set_ylabel('Count')
            ax.set_title(f'Pinder Holo  n={stats["count"]}  '
                         f'mean={stats["mean"]:.2f}  median={stats["median"]:.2f}')
            ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(args.output, f'rmsd_{timestamp}.png'), dpi=200)
            plt.close()
        except Exception as e:
            print(f'Plot failed: {e}')

    # Print summary
    print('\n' + '=' * 65)
    print('RESULTS')
    print('=' * 65)
    print(f'Success: {len(successful)}  Failed: {len(failed)}  '
          f'Wall time: {t_total:.1f}s')
    if stats:
        print(f'Mean RMSD: {stats["mean"]:.2f}  Median: {stats["median"]:.2f}')
        print(f'RMSD < 5 Å:  {stats["n_lt_5"]} ({stats["pct_lt_5"]:.1f}%)')
        print(f'RMSD < 10 Å: {stats["n_lt_10"]} ({stats["pct_lt_10"]:.1f}%)')
    print(f'Output: {args.output}')
    print('=' * 65)


if __name__ == '__main__':
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    main()
