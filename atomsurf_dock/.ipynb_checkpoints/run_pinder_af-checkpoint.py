#!/usr/bin/env python3
"""
Pinder AlphaFold docking benchmark.

Docks AlphaFold-predicted structures from the Pinder test set.

Pipeline per pair:
    1. Superimpose the AF receptor PDB onto the holo receptor PDB (Kabsch).
    2. Superimpose the AF ligand PDB onto the holo ligand PDB.
    3. Transform the AF surface embeddings (vertices, normals) into the holo
       coordinate frame using those superimpositions.
    4. Select patches for both ligand and receptor from residue-graph site
       predictions (double-loop mode — no ground-truth interface assumed).
    5. Run RANSAC + ICP docking and report RMSD in the holo frame.

HDF5 layout expected:
    embedding/surface/{key}/verts, vnormals, inv_emb, emb, site_pred
    embedding/graph/{key}/site_pred, node_pos

Usage:
    python run_pinder_af.py --hdf5 <path> --index <parquet> \\
        --holo_pdbs <dir> --af_pdbs <dir> --output <dir>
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

sys.path.insert(0, os.path.dirname(__file__))
from core.geometry        import geodesic_neighbors
from core.patch_selection import residue_graph_patches
from core.docking         import run_docking_double
from core.af_align        import superimpose_pdb
from core.metrics         import compute_statistics, json_serialize

os.environ['OMP_NUM_THREADS']      = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS']      = '1'


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _process_pair(args):
    row, hdf5_path, cfg = args
    case_id = row['id']
    pdb_id  = row['pdb_id']
    t0 = time.time()

    # HDF5 keys
    key_L = row['predicted_L_pdb'].replace('.pdb', '') + '-L'   # ligand
    key_R = row['predicted_R_pdb'].replace('.pdb', '') + '-R'   # receptor

    # PDB file paths
    holo_L = os.path.join(cfg['holo_pdbs_dir'], row['holo_L_pdb'])
    holo_R = os.path.join(cfg['holo_pdbs_dir'], row['holo_R_pdb'])
    af_L   = os.path.join(cfg['af_pdbs_dir'],   row['predicted_L_pdb'].replace('.pdb', '') + '-L.pdb')
    af_R   = os.path.join(cfg['af_pdbs_dir'],   row['predicted_R_pdb'].replace('.pdb', '') + '-R.pdb')

    for p in [holo_L, holo_R, af_L, af_R]:
        if not os.path.exists(p):
            return {'case_id': case_id, 'pdb_id': pdb_id, 'status': 'missing_pdb',
                    'error': f'File not found: {p}', 'time': time.time() - t0}

    try:
        # Step 1: superimpose AF onto holo for both chains
        R_L, t_L, rmsd_L, n_L = superimpose_pdb(af_L, holo_L)
        R_R, t_R, rmsd_R, n_R = superimpose_pdb(af_R, holo_R)
        t_align = time.time() - t0

        # Step 2: load surface embeddings
        h5   = h5py.File(hdf5_path, 'r', swmr=True, libver='latest')
        surf = h5['embedding']['surface']
        grph = h5['embedding']['graph']

        for key in [key_L, key_R]:
            if key not in surf:
                h5.close()
                return {'case_id': case_id, 'pdb_id': pdb_id, 'status': 'missing_surface_key',
                        'error': f'Surface key not found: {key}', 'time': time.time() - t0}
            if key not in grph:
                h5.close()
                return {'case_id': case_id, 'pdb_id': pdb_id, 'status': 'missing_graph_key',
                        'error': f'Graph key not found: {key}', 'time': time.time() - t0}

        # Ligand (L) surface — transform to holo frame
        verts_L_raw   = np.array(surf[key_L]['verts'])
        normals_L_raw = np.array(surf[key_L]['vnormals'])
        feat_L        = np.array(surf[key_L]['inv_emb'])
        verts_L   = verts_L_raw   @ R_L.T + t_L
        normals_L = normals_L_raw @ R_L.T

        # Receptor (R) surface — transform to holo frame
        verts_R_raw   = np.array(surf[key_R]['verts'])
        normals_R_raw = np.array(surf[key_R]['vnormals'])
        feat_R        = np.array(surf[key_R]['emb'])
        verts_R   = verts_R_raw   @ R_R.T + t_R
        normals_R = normals_R_raw @ R_R.T

        # Step 3: geodesic neighbors (computed in AF frame for patch selection,
        #          since node_pos in graph embedding is in AF frame)
        neighbors_L_raw = geodesic_neighbors(verts_L_raw, radius=cfg['geo_radius'])
        neighbors_R_raw = geodesic_neighbors(verts_R_raw, radius=cfg['geo_radius'])

        patches_L, _ = residue_graph_patches(
            verts_L_raw, h5, key_L, neighbors_L_raw,
            n_patches=cfg['n_patches'],
            threshold=cfg['site_threshold'],
            min_distance=cfg['min_patch_distance'],
        )
        patches_R, _ = residue_graph_patches(
            verts_R_raw, h5, key_R, neighbors_R_raw,
            n_patches=cfg['n_patches'],
            threshold=cfg['site_threshold'],
            min_distance=cfg['min_patch_distance'],
        )
        h5.close()

        if not patches_L or not patches_R:
            return {'case_id': case_id, 'pdb_id': pdb_id, 'status': 'no_patches',
                    'time': time.time() - t0}

        # Step 4: double-loop docking in holo frame
        # (patches contain raw-frame indices, but we pass holo-frame verts/normals)
        t_dock = time.time()
        rmsd_list, detail = run_docking_double(
            key_L, key_R, feat_L, feat_R,
            verts_L, normals_L, verts_R, normals_R,
            patches_L, patches_R,
            n_iterations=cfg['n_iterations'],
            ransac_iterations=cfg['ransac_iterations'],
        )
        t_dock = time.time() - t_dock

        return {
            'case_id':     case_id,
            'pdb_id':      pdb_id,
            'key_L':       key_L,
            'key_R':       key_R,
            'align_rmsd_L': rmsd_L,
            'align_rmsd_R': rmsd_R,
            'align_n_L':    n_L,
            'align_n_R':    n_R,
            'status':      'success',
            'best_rmsd':   float(min(rmsd_list)) if rmsd_list else None,
            'all_rmsds':   rmsd_list,
            'n_attempts':  len(rmsd_list),
            'detail':      detail,
            'time_align':  t_align,
            'time_dock':   t_dock,
            'time':        time.time() - t0,
        }

    except Exception as e:
        import traceback
        return {'case_id': case_id, 'pdb_id': pdb_id, 'status': 'error',
                'error': f'{e}\n{traceback.format_exc()}',
                'time': time.time() - t0}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Pinder AF docking benchmark')
    parser.add_argument('--hdf5',      required=True, help='HDF5 embedding file')
    parser.add_argument('--index',     required=True, help='Pinder index parquet')
    parser.add_argument('--holo_pdbs', required=True, help='Directory of holo PDB files')
    parser.add_argument('--af_pdbs',   required=True, help='Directory of AF PDB files')
    parser.add_argument('--output',    required=True, help='Output directory')
    parser.add_argument('--n_cores',   type=int,   default=20)
    parser.add_argument('--n_iter',    type=int,   default=1)
    parser.add_argument('--n_patches', type=int,   default=20,
                        help='Max patches per chain')
    parser.add_argument('--site_threshold', type=float, default=0.5,
                        help='Sigmoid threshold for residue graph site_pred')
    parser.add_argument('--min_patch_dist', type=float, default=5.0,
                        help='Min distance (A) between patch centres')
    parser.add_argument('--ransac_iter',    type=int,   default=900_000)
    parser.add_argument('--max_cases',      type=int,   default=0)
    args = parser.parse_args()

    cfg = {
        'n_iterations':       args.n_iter,
        'n_patches':          args.n_patches,
        'site_threshold':     args.site_threshold,
        'min_patch_distance': args.min_patch_dist,
        'ransac_iterations':  args.ransac_iter,
        'geo_radius':         15.0,
        'holo_pdbs_dir':      args.holo_pdbs,
        'af_pdbs_dir':        args.af_pdbs,
    }

    os.makedirs(args.output, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    print('=' * 65)
    print('PINDER ALPHAFOLD DOCKING BENCHMARK')
    print('=' * 65)
    print(f'HDF5:      {args.hdf5}')
    print(f'Index:     {args.index}')
    print(f'Holo PDBs: {args.holo_pdbs}')
    print(f'AF PDBs:   {args.af_pdbs}')
    print(f'Output:    {args.output}')
    print(f'Threshold: {args.site_threshold}  Patches: {args.n_patches}  '
          f'Min dist: {args.min_patch_dist}')

    # Load index — AF test = predicted_R and predicted_L both available
    index  = pd.read_parquet(args.index)
    af_test = index[
        (index['split'] == 'test') &
        (index['predicted_R'] == True) &
        (index['predicted_L'] == True)
    ].copy()
    print(f'AF test cases: {len(af_test)}')

    # Validate HDF5 and PDB files
    h5 = h5py.File(args.hdf5, 'r', swmr=True, libver='latest')
    surf_keys = set(h5['embedding']['surface'].keys())
    grph_keys = set(h5['embedding']['graph'].keys())
    h5.close()

    valid_rows = []
    for _, row in af_test.iterrows():
        key_L = row['predicted_L_pdb'].replace('.pdb', '') + '-L'
        key_R = row['predicted_R_pdb'].replace('.pdb', '') + '-R'
        af_L  = os.path.join(args.af_pdbs, row['predicted_L_pdb'].replace('.pdb', '') + '-L.pdb')
        af_R  = os.path.join(args.af_pdbs, row['predicted_R_pdb'].replace('.pdb', '') + '-R.pdb')
        hl_L  = os.path.join(args.holo_pdbs, row['holo_L_pdb'])
        hl_R  = os.path.join(args.holo_pdbs, row['holo_R_pdb'])
        if (key_L in surf_keys and key_R in surf_keys and
                key_L in grph_keys and key_R in grph_keys and
                all(os.path.exists(p) for p in [af_L, af_R, hl_L, hl_R])):
            valid_rows.append(row.to_dict())

    print(f'Valid cases (H5 + PDB files found): {len(valid_rows)}')

    if args.max_cases > 0:
        valid_rows = valid_rows[:args.max_cases]

    mp_args = [(row, args.hdf5, cfg) for row in valid_rows]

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

            if i % 10 == 0 or i == len(mp_args):
                rmsds = [r['best_rmsd'] for r in successful if r['best_rmsd'] is not None]
                mean_r = f'{np.mean(rmsds):.2f}' if rmsds else 'N/A'
                print(f'  [{i}/{len(mp_args)}] success={len(successful)} '
                      f'failed={len(failed)} mean_rmsd={mean_r}')

    t_total = time.time() - t_start
    best_rmsds   = [r['best_rmsd'] for r in successful if r['best_rmsd'] is not None]
    align_rmsd_L = [r['align_rmsd_L'] for r in successful]
    align_rmsd_R = [r['align_rmsd_R'] for r in successful]
    stats = compute_statistics(best_rmsds, 'pinder_af')

    summary = {
        'config': cfg | {'n_cores': args.n_cores},
        'counts': {'total': len(valid_rows), 'success': len(successful), 'failed': len(failed)},
        'stats':  stats,
        'af_to_holo_alignment': {
            'mean_rmsd_L': float(np.mean(align_rmsd_L)) if align_rmsd_L else None,
            'mean_rmsd_R': float(np.mean(align_rmsd_R)) if align_rmsd_R else None,
        },
        'timing':    {'total_s': t_total},
        'timestamp': timestamp,
        'failed': [{'case_id': r.get('case_id'), 'error': r.get('error', '')}
                   for r in failed],
    }
    with open(os.path.join(args.output, f'summary_{timestamp}.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=json_serialize)

    if best_rmsds:
        np.save(os.path.join(args.output, f'best_rmsd_{timestamp}.npy'),
                np.array(best_rmsds))
        pd.DataFrame([
            {'case_id': r['case_id'], 'pdb_id': r['pdb_id'],
             'best_rmsd': r['best_rmsd'], 'align_rmsd_L': r['align_rmsd_L'],
             'align_rmsd_R': r['align_rmsd_R'], 'n_attempts': r['n_attempts'],
             'time_s': r['time']}
            for r in successful
        ]).to_csv(os.path.join(args.output, f'results_{timestamp}.csv'), index=False)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        if best_rmsds:
            axes[0].hist(best_rmsds, bins=50, range=(0, 50), edgecolor='k')
            axes[0].axvline(5,  color='r',      linestyle='--', label='5 Å')
            axes[0].axvline(10, color='orange', linestyle='--', label='10 Å')
            s = stats
            axes[0].set_title(f'Docking RMSD  n={s["count"]}  mean={s["mean"]:.2f}')
            axes[0].set_xlabel('Best RMSD (Å)')
            axes[0].legend()
        if align_rmsd_L and align_rmsd_R:
            axes[1].hist(align_rmsd_L, bins=30, edgecolor='k', label='L')
            axes[1].hist(align_rmsd_R, bins=30, edgecolor='k', alpha=0.7, label='R')
            axes[1].set_xlabel('AF→Holo RMSD (Å)')
            axes[1].set_title('Superimposition quality')
            axes[1].legend()
            axes[2].scatter(align_rmsd_R, align_rmsd_L, alpha=0.3, s=10)
            axes[2].set_xlabel('R chain')
            axes[2].set_ylabel('L chain')
            axes[2].set_title('AF→Holo RMSD scatter')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output, f'rmsd_{timestamp}.png'), dpi=200)
        plt.close()
    except Exception as e:
        print(f'Plot failed: {e}')

    print('\n' + '=' * 65)
    print('RESULTS')
    print('=' * 65)
    print(f'Success: {len(successful)}  Failed: {len(failed)}  Wall: {t_total:.1f}s')
    if stats:
        print(f'Mean RMSD: {stats["mean"]:.2f}  Median: {stats["median"]:.2f}')
        print(f'< 5 Å: {stats["n_lt_5"]} ({stats["pct_lt_5"]:.1f}%)')
        print(f'< 10 Å: {stats["n_lt_10"]} ({stats["pct_lt_10"]:.1f}%)')
    if align_rmsd_L:
        print(f'AF→Holo RMSD  L: mean={np.mean(align_rmsd_L):.2f}  '
              f'R: mean={np.mean(align_rmsd_R):.2f}')
    print(f'Output: {args.output}')
    print('=' * 65)


if __name__ == '__main__':
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    main()
