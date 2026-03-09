#!/usr/bin/env python3
"""
DB5 docking benchmark (bound and unbound).

Expects HDF5 keys in the format:
    {pdb_id}_l_b  —  ligand,   bound
    {pdb_id}_r_b  —  receptor, bound
    {pdb_id}_l_u  —  ligand,   unbound
    {pdb_id}_r_u  —  receptor, unbound

PDB IDs are inferred as the first 4 characters of each key.  Only PDB IDs
with all four keys present are processed.

Both bound (_b) and unbound (_u) structures are evaluated in a single pass.

Usage:
    python run_db5.py --hdf5 <path> --output <dir>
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

def _dock_one(key_l, key_r, h5_surf, cfg):
    """Run docking for one (ligand, receptor) surface pair from an open HDF5."""
    verts_A   = np.array(h5_surf[key_l]['verts'])
    normals_A = np.array(h5_surf[key_l]['vnormals'])
    feat_A    = np.array(h5_surf[key_l]['inv_emb'])
    site_A    = np.array(h5_surf[key_l]['site_pred'])

    verts_B   = np.array(h5_surf[key_r]['verts'])
    normals_B = np.array(h5_surf[key_r]['vnormals'])
    feat_B    = np.array(h5_surf[key_r]['emb'])

    dist_mat = cdist(verts_A, verts_B)
    _, idx_B = np.where(dist_mat < 2.0)
    idx_B = np.unique(idx_B)

    if len(idx_B) == 0:
        return None, None, 'no_interface'

    neighbors_A  = geodesic_neighbors(verts_A, radius=cfg['geo_radius'])
    patches_A, _ = surface_patches(site_A, neighbors_A, n_patches=cfg['n_patches'])

    if not patches_A:
        return None, None, 'no_patches'

    rmsd_list, detail = run_docking_single(
        key_l, key_r, feat_A, feat_B,
        verts_A, normals_A, verts_B, normals_B,
        patches_A, idx_B,
        n_iterations=cfg['n_iterations'],
        ransac_iterations=cfg['ransac_iterations'],
    )
    return rmsd_list, detail, 'ok'


def _process_pdb(args):
    pdb_id, hdf5_path, cfg = args
    t0 = time.time()

    try:
        h5   = h5py.File(hdf5_path, 'r', swmr=True, libver='latest')
        surf = h5['embedding']['surface']

        key_lb = f'{pdb_id}_l_b'
        key_rb = f'{pdb_id}_r_b'
        key_lu = f'{pdb_id}_l_u'
        key_ru = f'{pdb_id}_r_u'

        # Bound
        rmsd_b, detail_b, msg_b = _dock_one(key_lb, key_rb, surf, cfg)
        # Unbound
        rmsd_u, detail_u, msg_u = _dock_one(key_lu, key_ru, surf, cfg)

        h5.close()

        return {
            'pdb_id':       pdb_id,
            'status':       'success',
            'bound': {
                'best_rmsd':  float(min(rmsd_b)) if rmsd_b else None,
                'all_rmsds':  rmsd_b or [],
                'n_attempts': len(rmsd_b) if rmsd_b else 0,
                'detail':     detail_b,
                'msg':        msg_b,
            },
            'unbound': {
                'best_rmsd':  float(min(rmsd_u)) if rmsd_u else None,
                'all_rmsds':  rmsd_u or [],
                'n_attempts': len(rmsd_u) if rmsd_u else 0,
                'detail':     detail_u,
                'msg':        msg_u,
            },
            'time': time.time() - t0,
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
    parser = argparse.ArgumentParser(description='DB5 docking benchmark')
    parser.add_argument('--hdf5',     required=True, help='HDF5 embedding file')
    parser.add_argument('--output',   required=True, help='Output directory')
    parser.add_argument('--n_cores',  type=int, default=40)
    parser.add_argument('--n_iter',   type=int, default=10)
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
    print('DB5 DOCKING BENCHMARK (BOUND + UNBOUND)')
    print('=' * 65)
    print(f'HDF5:   {args.hdf5}')
    print(f'Output: {args.output}')
    print(f'Cores:  {args.n_cores}  Iterations: {args.n_iter}')

    # Discover PDB IDs: require all 4 keys (_l_b, _r_b, _l_u, _r_u)
    h5    = h5py.File(args.hdf5, 'r', swmr=True, libver='latest')
    keys  = list(h5['embedding']['surface'].keys())
    h5.close()

    from collections import defaultdict
    by_pdb = defaultdict(set)
    for k in keys:
        by_pdb[k[:4]].add(k)

    pdb_ids = sorted(
        pid for pid, kset in by_pdb.items()
        if all(f'{pid}_{s}' in kset for s in ['l_b', 'r_b', 'l_u', 'r_u'])
    )
    print(f'PDB IDs with all 4 keys: {len(pdb_ids)}')

    if args.max_cases > 0:
        pdb_ids = pdb_ids[:args.max_cases]

    mp_args = [(pid, args.hdf5, cfg) for pid in pdb_ids]

    t_start = time.time()
    successful, failed = [], []

    with Pool(processes=args.n_cores) as pool:
        for i, result in enumerate(pool.imap(lambda a: _process_pdb(a), mp_args), 1):
            if result['status'] == 'success':
                successful.append(result)
                pkl = os.path.join(args.output, f"{result['pdb_id']}.pkl")
                with open(pkl, 'wb') as f:
                    pickle.dump(result, f)
            else:
                failed.append(result)

            if i % 10 == 0 or i == len(mp_args):
                rb = [r['bound']['best_rmsd']   for r in successful if r['bound']['best_rmsd'] is not None]
                ru = [r['unbound']['best_rmsd']  for r in successful if r['unbound']['best_rmsd'] is not None]
                print(f'  [{i}/{len(mp_args)}] success={len(successful)} failed={len(failed)} '
                      f'bound={np.mean(rb):.2f} unbound={np.mean(ru):.2f}'
                      if rb and ru else
                      f'  [{i}/{len(mp_args)}] success={len(successful)} failed={len(failed)}')

    t_total = time.time() - t_start

    best_b = [r['bound']['best_rmsd']   for r in successful if r['bound']['best_rmsd'] is not None]
    best_u = [r['unbound']['best_rmsd']  for r in successful if r['unbound']['best_rmsd'] is not None]
    stats_b = compute_statistics(best_b, 'bound')
    stats_u = compute_statistics(best_u, 'unbound')

    summary = {
        'config': cfg | {'n_cores': args.n_cores},
        'counts': {'total': len(pdb_ids), 'success': len(successful), 'failed': len(failed)},
        'bound':   stats_b,
        'unbound': stats_u,
        'timing':  {'total_s': t_total},
        'timestamp': timestamp,
    }
    with open(os.path.join(args.output, f'summary_{timestamp}.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=json_serialize)

    for rmsds, tag in [(best_b, 'bound'), (best_u, 'unbound')]:
        if rmsds:
            np.save(os.path.join(args.output, f'best_rmsd_{tag}_{timestamp}.npy'),
                    np.array(rmsds))

    pd.DataFrame([
        {'pdb_id':       r['pdb_id'],
         'best_rmsd_b':  r['bound']['best_rmsd'],
         'best_rmsd_u':  r['unbound']['best_rmsd'],
         'n_attempts_b': r['bound']['n_attempts'],
         'n_attempts_u': r['unbound']['n_attempts'],
         'time_s':       r['time']}
        for r in successful
    ]).to_csv(os.path.join(args.output, f'results_{timestamp}.csv'), index=False)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, rmsds, lbl in zip(axes, [best_b, best_u], ['Bound', 'Unbound']):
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
    for s, lbl in [(stats_b, 'Bound'), (stats_u, 'Unbound')]:
        if s:
            print(f'\n--- {lbl} (n={s["count"]}) ---')
            print(f'Mean: {s["mean"]:.2f}  Median: {s["median"]:.2f}')
            print(f'< 5 Å: {s["n_lt_5"]} ({s["pct_lt_5"]:.1f}%)')
            print(f'< 10 Å: {s["n_lt_10"]} ({s["pct_lt_10"]:.1f}%)')
    print(f'\nOutput: {args.output}')
    print('=' * 65)


if __name__ == '__main__':
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    main()
