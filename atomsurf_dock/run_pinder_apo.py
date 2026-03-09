#!/usr/bin/env python3
"""
Pinder apo docking benchmark.

Docks apo (unbound, pre-superimposed) structures from the Pinder dataset.
Pairs are loaded from a CSV produced by a superimposition pipeline.

The CSV must have columns:
    pdb_id, new_id, output_R, output_L, rmsd_R, rmsd_L, success_R, success_L

``output_R`` and ``output_L`` are used directly as HDF5 surface keys
(filenames without .pdb extension).

Only pairs where both success_R and success_L are True are processed.
Statistics are also reported for the high-quality subset (rmsd_R < 5 AND
rmsd_L < 5 Å) to match the apo superimposition quality.

Usage:
    python run_pinder_apo.py --hdf5 <path> --csv <path> --output <dir>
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

sys.path.insert(0, os.path.dirname(__file__))
from core.geometry        import geodesic_neighbors
from core.patch_selection import surface_patches
from core.docking         import run_docking_single
from core.metrics         import compute_statistics, json_serialize

os.environ['OMP_NUM_THREADS']      = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS']      = '1'


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _process_pair(args):
    row, hdf5_path, cfg = args
    pdb_id  = row['pdb_id']
    key_R   = row['output_R']   # first arg = "A" (uses inv_emb)
    key_L   = row['output_L']   # second arg = "B" (uses emb)
    t0 = time.time()

    try:
        h5   = h5py.File(hdf5_path, 'r', swmr=True, libver='latest')
        surf = h5['embedding']['surface']

        if key_R not in surf or key_L not in surf:
            h5.close()
            return {'pdb_id': pdb_id, 'status': 'missing_key',
                    'error': f'Key not found: {key_R} or {key_L}',
                    'time': time.time() - t0}

        verts_A   = np.array(surf[key_R]['verts'])
        normals_A = np.array(surf[key_R]['vnormals'])
        feat_A    = np.array(surf[key_R]['inv_emb'])
        site_A    = np.array(surf[key_R]['site_pred'])

        verts_B   = np.array(surf[key_L]['verts'])
        normals_B = np.array(surf[key_L]['vnormals'])
        feat_B    = np.array(surf[key_L]['emb'])

        h5.close()

        # Ground-truth interface on B side
        dist_mat = cdist(verts_A, verts_B)
        _, idx_B = np.where(dist_mat < 2.0)
        idx_B = np.unique(idx_B)

        if len(idx_B) == 0:
            return {'pdb_id': pdb_id, 'status': 'no_interface',
                    'time': time.time() - t0}

        neighbors_A = geodesic_neighbors(verts_A, radius=cfg['geo_radius'])
        patches_A, _ = surface_patches(site_A, neighbors_A,
                                        n_patches=cfg['n_patches'])

        if not patches_A:
            return {'pdb_id': pdb_id, 'status': 'no_patches',
                    'time': time.time() - t0}

        rmsd_list, detail = run_docking_single(
            key_R, key_L, feat_A, feat_B,
            verts_A, normals_A, verts_B, normals_B,
            patches_A, idx_B,
            n_iterations=cfg['n_iterations'],
            ransac_iterations=cfg['ransac_iterations'],
        )

        return {
            'pdb_id':    pdb_id,
            'new_id':    row.get('new_id'),
            'key_R':     key_R,
            'key_L':     key_L,
            'rmsd_R':    row['rmsd_R'],
            'rmsd_L':    row['rmsd_L'],
            'status':    'success',
            'best_rmsd': float(min(rmsd_list)) if rmsd_list else None,
            'all_rmsds': rmsd_list,
            'n_attempts':len(rmsd_list),
            'detail':    detail,
            'time':      time.time() - t0,
        }

    except Exception as e:
        import traceback
        return {'pdb_id': pdb_id, 'status': 'error',
                'error': f'{e}\n{traceback.format_exc()}',
                'time': time.time() - t0}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Pinder apo docking benchmark')
    parser.add_argument('--hdf5',     required=True, help='HDF5 embedding file')
    parser.add_argument('--csv',      required=True, help='Superimposition results CSV')
    parser.add_argument('--output',   required=True, help='Output directory')
    parser.add_argument('--n_cores',  type=int, default=40)
    parser.add_argument('--n_iter',   type=int, default=1)
    parser.add_argument('--n_patches',type=int, default=100)
    parser.add_argument('--ransac_iter', type=int, default=900_000)
    parser.add_argument('--max_cases',   type=int, default=0)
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
    print('PINDER APO DOCKING BENCHMARK')
    print('=' * 65)
    print(f'HDF5:  {args.hdf5}')
    print(f'CSV:   {args.csv}')
    print(f'Output:{args.output}')

    df = pd.read_csv(args.csv)
    df_valid = df[(df['success_R'] == True) & (df['success_L'] == True)].copy()
    df_hq    = df_valid[(df_valid['rmsd_R'] < 5) & (df_valid['rmsd_L'] < 5)].copy()

    print(f'CSV entries: {len(df)}  Valid: {len(df_valid)}  '
          f'High-quality (RMSD<5): {len(df_hq)}')

    rows = list(df_valid.itertuples(index=False, name=None))
    # Convert to list of dicts
    cols = list(df_valid.columns)
    rows = [dict(zip(cols, r)) for r in df_valid.itertuples(index=False, name=None)]

    if args.max_cases > 0:
        rows = rows[:args.max_cases]

    mp_args = [(row, args.hdf5, cfg) for row in rows]

    t_start = time.time()
    successful, failed = [], []

    with Pool(processes=args.n_cores) as pool:
        for i, result in enumerate(pool.imap(lambda a: _process_pair(a), mp_args), 1):
            if result['status'] == 'success':
                successful.append(result)
                pkl = os.path.join(args.output, f"{result['pdb_id']}.pkl")
                with open(pkl, 'wb') as f:
                    pickle.dump(result, f)
            else:
                failed.append(result)

            if i % 20 == 0 or i == len(mp_args):
                rmsds = [r['best_rmsd'] for r in successful if r['best_rmsd'] is not None]
                mean_r = f'{np.mean(rmsds):.2f}' if rmsds else 'N/A'
                print(f'  [{i}/{len(mp_args)}] success={len(successful)} '
                      f'failed={len(failed)} mean_rmsd={mean_r}')

    t_total = time.time() - t_start

    best_rmsds = [r['best_rmsd'] for r in successful if r['best_rmsd'] is not None]
    hq_ids     = set(df_hq['pdb_id'].tolist())
    hq_rmsds   = [r['best_rmsd'] for r in successful
                  if r['pdb_id'] in hq_ids and r['best_rmsd'] is not None]

    stats_all = compute_statistics(best_rmsds, 'all')
    stats_hq  = compute_statistics(hq_rmsds,   'high_quality_rmsd_lt_5')

    summary = {
        'config': cfg | {'n_cores': args.n_cores},
        'counts': {'total': len(rows), 'valid': len(df_valid), 'hq': len(df_hq),
                   'success': len(successful), 'failed': len(failed)},
        'stats_all': stats_all,
        'stats_hq':  stats_hq,
        'timing':    {'total_s': t_total},
        'timestamp': timestamp,
    }
    with open(os.path.join(args.output, f'summary_{timestamp}.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=json_serialize)

    if best_rmsds:
        np.save(os.path.join(args.output, f'best_rmsd_all_{timestamp}.npy'),
                np.array(best_rmsds))
    if hq_rmsds:
        np.save(os.path.join(args.output, f'best_rmsd_hq_{timestamp}.npy'),
                np.array(hq_rmsds))

        pd.DataFrame([
            {'pdb_id': r['pdb_id'], 'best_rmsd': r['best_rmsd'],
             'rmsd_R': r['rmsd_R'], 'rmsd_L': r['rmsd_L'],
             'n_attempts': r['n_attempts'], 'time_s': r['time']}
            for r in successful
        ]).to_csv(os.path.join(args.output, f'results_{timestamp}.csv'), index=False)

    # Plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, rmsds, lbl in zip(axes,
                                   [best_rmsds, hq_rmsds],
                                   ['All valid', 'High-quality (RMSD<5)']):
            if not rmsds:
                continue
            ax.hist(rmsds, bins=50, range=(0, 50), edgecolor='k')
            ax.axvline(5,  color='r',      linestyle='--', label='5 Å')
            ax.axvline(10, color='orange', linestyle='--', label='10 Å')
            s = compute_statistics(rmsds)
            ax.set_title(f'{lbl}  n={s["count"]}  mean={s["mean"]:.2f}')
            ax.set_xlabel('Best RMSD (Å)')
            ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.output, f'rmsd_{timestamp}.png'), dpi=200)
        plt.close()
    except Exception as e:
        print(f'Plot failed: {e}')

    print('\n' + '=' * 65)
    print('RESULTS')
    print('=' * 65)
    print(f'Success: {len(successful)}  Failed: {len(failed)}  Wall: {t_total:.1f}s')
    for s, label in [(stats_all, 'All'), (stats_hq, 'High-quality')]:
        if s:
            print(f'\n--- {label} (n={s["count"]}) ---')
            print(f'Mean: {s["mean"]:.2f}  Median: {s["median"]:.2f}')
            print(f'< 5 Å: {s["n_lt_5"]} ({s["pct_lt_5"]:.1f}%)  '
                  f'< 10 Å: {s["n_lt_10"]} ({s["pct_lt_10"]:.1f}%)')
    print(f'\nOutput: {args.output}')
    print('=' * 65)


if __name__ == '__main__':
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    main()
