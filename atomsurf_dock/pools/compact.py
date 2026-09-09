"""Flatten the pool pickles into memory-mappable arrays.

The pickles hold ~16.3M candidate dicts. Loading them all costs ~8 GB in pure Python object
overhead before any data, and -- worse -- CPython's refcounting writes to those objects, so the
copy-on-write sharing that makes DataLoader workers cheap collapses and every worker pays for its
own copy. Fourteen workers would OOM a 94 GB node.

Stored instead in CSR form: variable-length patch index lists concatenated into one flat array
with offsets, everything else as fixed-shape arrays. Python object count drops from 16.3M to a few
dozen, and workers memory-map the files so they share the page cache with no copy at all.
"""
import os
import glob
import json
import pickle
import argparse
import numpy as np

from ..paths import POOL_DIR, COMPACT_DIR

FIELDS_F32 = ('n_corr', 'fitness', 'mean_resid', 'pair', 'pair_sum')


def compact(split, pool_dir, out_dir):
    files = sorted(glob.glob(os.path.join(pool_dir, split, 'chunk_*.pkl')))
    if not files:
        raise SystemExit(f'no chunks for {split}')
    os.makedirs(os.path.join(out_dir, split), exist_ok=True)

    flatA, flatB = [], []
    offA, offB = [0], [0]
    R, t, sc, crm, irm, dq, acc, isgt, dirA = [], [], [], [], [], [], [], [], []
    index = {}
    n = 0
    for f in files:
        recs = pickle.load(open(f, 'rb'))['records']
        for key, rec in recs.items():
            start = n
            for c in rec['cands']:
                pa = np.asarray(c['patchA'], np.int32)
                pb = np.asarray(c['bset'], np.int32)
                flatA.append(pa); offA.append(offA[-1] + len(pa))
                flatB.append(pb); offB.append(offB[-1] + len(pb))
                R.append(np.asarray(c['R'], np.float32))
                t.append(np.asarray(c['t'], np.float32))
                sc.append([float(c[k]) for k in FIELDS_F32])
                crm.append(float(c['complex_rmsd']))
                irm.append(float(c['interface_rmsd']))
                dq.append(float(c['dockq']))
                acc.append(str(c['capri']).lower() != 'incorrect')
                isgt.append(c.get('source') == 'gt')
                dirA.append(c.get('direction', 'A') == 'A')
                n += 1
            index[key] = [start, n]
        print(f'  {os.path.basename(f)}: {n} candidates so far', flush=True)

    d = os.path.join(out_dir, split)
    save = lambda name, arr: np.save(os.path.join(d, name + '.npy'), arr)
    save('flatA', np.concatenate(flatA)); save('offA', np.asarray(offA, np.int64))
    save('flatB', np.concatenate(flatB)); save('offB', np.asarray(offB, np.int64))
    save('R', np.stack(R)); save('t', np.stack(t))
    save('scalars', np.asarray(sc, np.float32))
    save('crmsd', np.asarray(crm, np.float32))
    save('irmsd', np.asarray(irm, np.float32))
    save('dockq', np.asarray(dq, np.float32))
    save('acc', np.asarray(acc, bool))
    save('is_gt', np.asarray(isgt, bool))
    save('dir_a', np.asarray(dirA, bool))
    with open(os.path.join(d, 'index.json'), 'w') as fh:
        json.dump(index, fh)
    total = sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d))
    print(f'{split}: {len(index)} cases, {n} candidates, {total/1e9:.1f} GB -> {d}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-dir', default=os.path.join(POOL_DIR, 'pinder'))
    ap.add_argument('--out-dir', default=COMPACT_DIR)
    ap.add_argument('--splits', nargs='+', default=['val', 'test', 'train'])
    args = ap.parse_args()
    for s in args.splits:
        compact(s, args.pool_dir, args.out_dir)


if __name__ == '__main__':
    main()
