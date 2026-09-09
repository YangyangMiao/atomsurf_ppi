"""Present the chunked pair predictions as ONE h5 (PINDER holo or apo-holo).

The array job writes 67 chunk files. Downstream code (the pool generator, any diagnostic) should
not have to know about chunking, but copying 243 GB to concatenate them is pure waste -- HDF5
external links give a single file that resolves to the chunks on open, at ~zero cost.

The split each pair belongs to is recorded alongside, since the chunk filename is the only place
that information lived.
"""
import os
import glob
import json
import argparse
from collections import Counter

import h5py

from ..paths import PAIRPRED_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(PAIRPRED_DIR, 'pinder'),
                    help='directory of per-chunk prediction h5 files')
    ap.add_argument('--out', default=None,
                    help='default: all.h5 inside --src')
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(args.src, 'all.h5')

    chunks = sorted(f for f in glob.glob(os.path.join(args.src, '*.h5'))
                    if os.path.basename(f) != os.path.basename(args.out))
    split_of, n, dup = {}, 0, 0
    if os.path.exists(args.out):
        os.remove(args.out)
    with h5py.File(args.out, 'w') as dst:
        for f in chunks:
            split = os.path.basename(f).split('_')[0]
            with h5py.File(f, 'r') as src:
                keys = list(src.keys())
            for k in keys:
                if k in dst:
                    # Benign for the apo set: a homo-oligomer lets one apo substitute for several
                    # equivalent chains, so the same (apo, partner) prediction is requested more
                    # than once. The prediction is identical; only the ground-truth counterpart
                    # differs, and that is resolved per pool, not per prediction. Still counted so
                    # a genuinely unexpected collision cannot pass unnoticed.
                    dup += 1
                    continue
                dst[k] = h5py.ExternalLink(os.path.abspath(f), k)
                split_of[k] = split
                n += 1
    with open(os.path.splitext(args.out)[0] + '_splits.json', 'w') as f:
        json.dump(split_of, f)
    print(f'{n} pairs linked from {len(chunks)} chunks -> {args.out}'
          + (f'  ({dup} duplicate keys skipped)' if dup else ''))
    print(' ', dict(Counter(split_of.values())))


if __name__ == '__main__':
    main()
