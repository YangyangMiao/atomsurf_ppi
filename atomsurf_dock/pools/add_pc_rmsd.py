"""Add the point-cloud (surface-vertex ligand) RMSD to the already-compacted pools.

`pools/compact.py` stored complex/interface RMSD, DockQ and the CAPRI flag but not the
point-cloud RMSD the generator computes. Rather than redo the whole compaction, walk the pickles
again in the same order and append one array; the index is unchanged, so the new file lines up
with everything else by construction. That ordering assumption is checked, not assumed.
"""
import os
import glob
import json
import pickle
import argparse
import numpy as np


def add(split, pool_dir, out_dir):
    d = os.path.join(out_dir, split)
    idx = json.load(open(os.path.join(d, 'index.json')))
    n_total = max(v[1] for v in idx.values())
    pc = np.full(n_total, np.nan, np.float32)
    seen = 0
    for f in sorted(glob.glob(os.path.join(pool_dir, split, 'chunk_*.pkl'))):
        for key, rec in pickle.load(open(f, 'rb'))['records'].items():
            s, e = idx[key]
            if e - s != len(rec['cands']):
                raise RuntimeError(f'{key}: index says {e-s} candidates, pickle has {len(rec["cands"])}')
            pc[s:e] = [c['rmsd'] for c in rec['cands']]
            seen += 1
    if seen != len(idx):
        raise RuntimeError(f'{split}: filled {seen} cases but the index has {len(idx)}')
    if not np.isfinite(pc).all():
        raise RuntimeError(f'{split}: {int((~np.isfinite(pc)).sum())} slots never filled')
    # consistency check against a field written by the original compaction
    crm = np.load(os.path.join(d, 'crmsd.npy'))
    gt = np.load(os.path.join(d, 'is_gt.npy'))
    if not np.allclose(pc[gt], 0, atol=1e-3):
        raise RuntimeError(f'{split}: injected ground truth should have point-cloud RMSD 0, '
                           f'max is {pc[gt].max():.4f} -- ordering is wrong')
    np.save(os.path.join(d, 'pc_rmsd.npy'), pc)
    print(f'{split}: {n_total:,} candidates  median {np.median(pc):.1f}  '
          f'(gt rows all 0, aligned with crmsd of length {len(crm):,})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--splits', nargs='+', default=['val', 'test', 'train'])
    args = ap.parse_args()
    for s in args.splits:
        add(s, args.pool_dir, args.out_dir)


if __name__ == '__main__':
    main()
