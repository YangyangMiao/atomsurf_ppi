#!/usr/bin/env python3
"""
DB5 docking benchmark with the SC^2-PCR pipeline.

This is the second-generation counterpart to ``run_db5.py``: pair-head-guided
bidirectional patch selection (``core.bidirg``) and SC^2-PCR alignment
(``core.sc2_pcr``) in place of site-head patches and RANSAC.

Evaluation protocol, unchanged from ``run_db5.py``:
    1. apply a random rigid perturbation to protein A,
    2. recover the pose from the surfaces alone,
    3. measure the deviation from where A actually sits.

Ground truth is the identity: DB5 l/r files are stored in the complex frame.
Nothing in the pipeline reads it -- it is used only to score the result.

The perturbation ROTATION must come from the seeded generator. `Quaternion.random()`
draws from NumPy's unseeded global legacy RNG, which silently made every invocation
a different benchmark instance; ten of twenty cases moved between two runs of
identical code, by up to 3.2 A. Shoemake's construction is reproduced here from the
per-case seed so the distribution is unchanged and the instance is fixed.

Usage:
    python run_db5_sc2.py --pair-h5 <predictions.h5> --out <pool.pkl> [--suffix _u]
"""

import argparse
import multiprocessing as mp
import os
import pickle
import time
import zlib

import h5py
import numpy as np
from pyquaternion import Quaternion

from core.bidirg import N_FIXED, N_SEEDS, generate_pool
from core.geometry import geodesic_neighbors


def shoemake_rotation(rng):
    """Uniformly distributed rotation, drawn from a seeded generator."""
    r1, r2, r3 = rng.random(3)
    return Quaternion(np.sqrt(1.0 - r1) * np.sin(2 * np.pi * r2),
                      np.sqrt(1.0 - r1) * np.cos(2 * np.pi * r2),
                      np.sqrt(r1) * np.sin(2 * np.pi * r3),
                      np.sqrt(r1) * np.cos(2 * np.pi * r3)).rotation_matrix


def load_case(h5_path, key):
    with h5py.File(h5_path, 'r', swmr=True, libver='latest') as h5:
        g = h5[key]
        f64 = lambda p: np.asarray(g[p], dtype=np.float64)
        return dict(
            verts_A=f64('surface/A/verts'), normals_A=f64('surface/A/vnormals'),
            verts_B=f64('surface/B/verts'), normals_B=f64('surface/B/vnormals'),
            emb_A=f64('surface/A/emb'), inv_emb_A=f64('surface/A/inv_emb'),
            emb_B=f64('surface/B/emb'), inv_emb_B=f64('surface/B/inv_emb'),
            site_A=1 / (1 + np.exp(-f64('surface/A/site_pred').ravel())),
            site_B=1 / (1 + np.exp(-f64('surface/B/site_pred').ravel())),
            pair_logit=np.asarray(g['pair/surface_pair_logit'], dtype=np.float32),
        )


def run_one(task):
    key, h5_path, cfg = task
    t0 = time.perf_counter()
    try:
        case = load_case(h5_path, key)
        vA, nA = case['verts_A'], case['normals_A']
        if len(vA) < 30 or len(case['verts_B']) < 30:
            return key, None, 'too_small', 0.0
        rng = np.random.default_rng((zlib.crc32(key.encode()) + cfg['pert_seed']) % (2 ** 31))
        Rp = shoemake_rotation(rng)
        tp = rng.uniform(-20, 20, 3)
        best, best_T, cands = generate_pool(
            case, vA @ Rp + tp, nA @ Rp, Rp, tp, geodesic_neighbors,
            n_seeds=cfg['n_seeds'], n_fixed=cfg['n_fixed'])
        if not cands:
            return key, None, 'no_candidates', time.perf_counter() - t0
        return key, dict(best_rmsd=best, best_T=best_T,
                         cands=cands if cfg['save_cands'] else None,
                         n_cands=len(cands)), 'ok', time.perf_counter() - t0
    except Exception as e:
        return key, None, f'{type(e).__name__}: {e}', time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair-h5', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--suffix', default='_u', choices=['_b', '_u'],
                    help='_u for unbound, _b for bound')
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--n-seeds', type=int, default=N_SEEDS)
    ap.add_argument('--n-fixed', type=int, default=N_FIXED)
    ap.add_argument('--pert-seed', type=int, default=0,
                    help='offset on the per-case perturbation seed. One draw is not a reliable '
                         'score -- repeat over a few offsets before believing a ~1 A difference.')
    ap.add_argument('--save-cands', action='store_true',
                    help='keep every hypothesis, not just the best (needed to train a selector)')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    with h5py.File(args.pair_h5, 'r') as h5:
        keys = sorted(k for k in h5.keys() if k.split('--')[0].endswith(args.suffix))
    if args.limit:
        keys = keys[:args.limit]
    print(f'{len(keys)} DB5 {args.suffix} complexes | seeds={args.n_seeds} fixed={args.n_fixed}',
          flush=True)

    cfg = dict(n_seeds=args.n_seeds, n_fixed=args.n_fixed,
               pert_seed=args.pert_seed, save_cands=args.save_cands)
    t0 = time.perf_counter()
    with mp.Pool(args.workers) as pool:
        res = pool.map(run_one, [(k, args.pair_h5, cfg) for k in keys])

    ok = {k: r for k, r, s, _ in res if r is not None}
    fails = [(k, s) for k, r, s, _ in res if r is None]
    rmsd = np.array([r['best_rmsd'] for r in ok.values() if r['best_rmsd'] is not None])
    wall = time.perf_counter() - t0
    print(f'ok={len(ok)} fail={len(fails)} | oracle patch RMSD median={np.median(rmsd):.2f} '
          f'mean={rmsd.mean():.2f} <5A={np.mean(rmsd < 5):.1%} '
          f'| wall={wall:.0f}s @ {args.workers} workers', flush=True)
    if fails:
        from collections import Counter
        print('  failures:', dict(Counter(s for _, s in fails)))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(ok, f)
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
