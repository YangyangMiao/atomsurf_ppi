#!/usr/bin/env python3
"""
Generate candidate pools for scorer training, from PINDER holo or apo-holo pairs.

Holo and apo differ in exactly one step, so they share this script rather than two
near-identical copies: for a holo pair both surfaces already sit in the bound
complex frame and the ground-truth pose is the identity, whereas an apo structure
is in an arbitrary frame and has to be superposed onto its own holo counterpart
first (``core.apo_align``).

Why that superposition is recomputed here instead of read from disk:
``pinderdata/apo_process/apo_aligned/`` is keyed by the apo PDB name alone while
``align_apo2holo.py`` iterates ``index.parquet`` -- 2.3M rows, 15,651 apo files, of
which only 29% appear once and one appears 24,444 times -- so every later
alignment overwrites the earlier one and the stored coordinates are correct for at
most one pair. Measured on multiply-referenced pairs, recomputing per pair forms
the correct interface in 96.1% of cases against 41.1% for the stored version,
whose median interface size there is zero.

Each pool also gets the ground-truth pose injected as a candidate tagged
``source='gt'``. Without it a listwise ranking loss has no positive to point at in
the ~47% of pools where SC^2-PCR finds nothing acceptable. It must be excluded
from every reported number.

Usage:
    python -m atomsurf_dock.pools.generate --kind holo --split train --chunk 0
    python -m atomsurf_dock.pools.generate --kind apo  --split val   --chunk 0
"""

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import json
import multiprocessing as mp
import pickle
import time
import zlib
from collections import Counter

import numpy as np
from scipy.spatial.distance import cdist

from ..core import apo_align as AA
from ..core.bidirg import (CAND_CONTACT_THR, N_FIXED, N_SEEDS, generate_pool,
                           load_case, make_candidate, rmsd_of, shoemake_rotation)
from ..core.geometry import geodesic_neighbors
from ..core.metrics_ca import evaluate_metrics
from ..paths import PAIR_H5, POOL_DIR

CONTACT_THR = 2.0        # what counts as a true interface vertex for the injected pose


def ground_truth_candidate(case, R_pert, t_pert, vA_pert):
    """The true pose, built through the same ``make_candidate`` path as every other
    candidate so its patch definition is identical rather than special-cased."""
    vA, vB = case['verts_A'], case['verts_B']
    iface = np.where((cdist(vA, vB) < CONTACT_THR).any(axis=1))[0]
    if len(iface) < 10:
        return None
    # the transform that undoes the perturbation; make_candidate then composes
    # R = Rp @ Re = I and t = 0
    Re = R_pert.T
    te = -t_pert @ Re
    c = make_candidate('A', iface, Re, te, R_pert, t_pert, vA_pert, vB,
                       np.arange(len(vB)), case['pair_logit'], vA, vB)
    if c is None:
        return None
    c['rmsd'] = rmsd_of(Re, te, vA_pert, vA)
    c['source'] = 'gt'
    return c


def run_one(task):
    key, kind, counterpart, cfg = task
    t0 = time.perf_counter()
    try:
        case = load_case(cfg['pair_h5'], key)
        if len(case['verts_A']) < 30 or len(case['verts_B']) < 30:
            return key, None, 'too_small', 0.0

        align = None
        if kind == 'apo':
            apo_id, holo_id = counterpart
            align, err = AA.apo_to_holo(apo_id, holo_id)
            if align is None:
                return key, None, f'align_{err}', time.perf_counter() - t0
            # move A into the holo complex frame, so the ground truth is the
            # identity here exactly as it is for a holo pair
            case['verts_A'] = case['verts_A'] @ align['R'] + align['t']
            case['normals_A'] = case['normals_A'] @ align['R']
            case['node_pos_A'] = case['node_pos_A'] @ align['R'] + align['t']

        vA, nA = case['verts_A'], case['normals_A']
        rng = np.random.default_rng(
            (zlib.crc32(key.encode()) + cfg['pert_seed']) % (2 ** 31))
        Rp = shoemake_rotation(rng)
        tp = rng.uniform(-20, 20, 3)

        best, _, cands = generate_pool(case, vA @ Rp + tp, nA @ Rp, Rp, tp,
                                       geodesic_neighbors,
                                       n_seeds=cfg['n_seeds'], n_fixed=cfg['n_fixed'])
        for c in cands:
            c['source'] = 'sc2'
        gt = ground_truth_candidate(case, Rp, tp, vA @ Rp + tp)
        if gt is not None:
            cands.append(gt)
        if not cands:
            return key, None, 'no_candidates', time.perf_counter() - t0

        # CA-level labels, computed once here so nothing downstream re-derives them
        caA, caB = case['node_pos_A'], case['node_pos_B']
        for c in cands:
            m = evaluate_metrics(caA, caB, c['R'].astype(np.float64), c['t'].astype(np.float64))
            c['complex_rmsd'] = np.float32(m['complex_rmsd'])
            c['interface_rmsd'] = np.float32(m['interface_rmsd'])
            c['fnat'] = np.float32(m['fnat'])
            c['dockq'] = np.float32(m['dockq'])
            c['capri'] = m['capri']

        rec = dict(key=key, best_rmsd=best, n_cands=len(cands), cands=cands,
                   pert_seed=cfg['pert_seed'])
        if align is not None:
            rec['align_core_rmsd'] = align['core_rmsd']
            rec['align_n_core'] = align['n_core']
        return key, rec, 'ok', time.perf_counter() - t0
    except Exception as e:
        return key, None, f'{type(e).__name__}: {e}', time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=['holo', 'apo'])
    ap.add_argument('--split', required=True, choices=['train', 'val', 'test'])
    ap.add_argument('--chunk', type=int, required=True)
    ap.add_argument('--chunk-size', type=int, default=200)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--n-seeds', type=int, default=N_SEEDS)
    ap.add_argument('--n-fixed', type=int, default=N_FIXED)
    ap.add_argument('--pert-seed', type=int, default=0)
    ap.add_argument('--pair-h5', default=None)
    ap.add_argument('--splits-json', default=None,
                    help='key -> split; written beside the merged prediction file')
    ap.add_argument('--counterparts-json', default=None,
                    help='apo only: key -> [(apo id, holo counterpart), ...]')
    ap.add_argument('--outdir', default=None)
    args = ap.parse_args()

    pair_h5 = args.pair_h5 or PAIR_H5[args.kind]
    splits = json.load(open(args.splits_json
                            or os.path.join(os.path.dirname(pair_h5), 'all_splits.json')))
    # 'holo' pools live under pools/pinder/ -- the directory name the compacted
    # data and every recorded manifest already use
    subdir = {'holo': 'pinder', 'apo': 'apo'}[args.kind]
    outdir = args.outdir or os.path.join(POOL_DIR, subdir, args.split)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f'chunk_{args.chunk:05d}.pkl')
    if os.path.exists(out):
        print(f'already done: {out}')
        return

    if args.kind == 'apo':
        # one apo can stand in for several equivalent chains of a homo-oligomer, so
        # one prediction serves several genuinely different ground-truth poses
        cps = json.load(open(args.counterparts_json))
        items = [(k, i) for k in sorted(splits) if splits[k] == args.split
                 for i in range(len(cps.get(k, [])))]
    else:
        items = [(k, 0) for k in sorted(splits) if splits[k] == args.split]

    lo = args.chunk * args.chunk_size
    items = items[lo:lo + args.chunk_size]
    if not items:
        print('empty chunk')
        return

    cfg = dict(pair_h5=pair_h5, n_seeds=args.n_seeds, n_fixed=args.n_fixed,
               pert_seed=args.pert_seed)
    tasks = [(k, args.kind, (cps[k][i] if args.kind == 'apo' else None),
              dict(cfg, pert_seed=cfg['pert_seed'] + 7919 * i)) for k, i in items]
    print(f'{args.kind} {args.split} chunk {args.chunk}: {len(tasks)} pools, '
          f'{args.workers} workers', flush=True)

    t0 = time.perf_counter()
    with mp.Pool(args.workers) as pool:
        res = pool.map(run_one, tasks)

    recs, fails = {}, []
    for (k, i), (_, r, s, _) in zip(items, res):
        if r is None:
            fails.append((k, s))
        else:
            # naming matches the pools already on disk: a key with a single
            # counterpart stays bare, a multi-counterpart key is suffixed
            n_cp = len(cps[k]) if args.kind == 'apo' else 1
            recs[k if n_cp == 1 else f'{k}#{i}'] = r
    n_c = sum(len(r['cands']) for r in recs.values())
    good = [any(str(c['capri']).lower() != 'incorrect'
                for c in r['cands'] if c.get('source') != 'gt') for r in recs.values()]
    with open(out, 'wb') as f:
        pickle.dump({'records': recs, 'failures': fails, 'cfg': vars(args)}, f)
    el = time.perf_counter() - t0
    print(f'ok={len(recs)} fail={len(fails)} candidates={n_c} '
          f'pools_with_a_good_pose={np.mean(good):.1%} '
          f'{el:.0f}s ({el / max(1, len(tasks)):.1f}s/pool) -> {out}', flush=True)
    if fails:
        print('  failures:', dict(Counter(s for _, s in fails).most_common(6)))


if __name__ == '__main__':
    main()
