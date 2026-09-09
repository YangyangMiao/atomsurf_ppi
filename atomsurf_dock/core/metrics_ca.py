"""
Re-score DB5 docking poses with the CA-level metrics the literature reports.

Everything measured so far in this directory used **ligand RMSD over protein A's surface mesh
vertices** -- the metric `run_db5_docking_bench.py` uses. That is far harsher than Complex RMSD:
for one and the same wrong pose (25 deg rotation + 5 A shift on 1A2K) it reads

    ligand RMSD 26.3 A      complex RMSD 5.8 A      interface RMSD 8.7 A

because Complex RMSD optimally superposes the whole predicted complex onto the truth first, so a
rigid-body error is absorbed and what remains is spread across both partners. Comparing our
numbers against published Complex/Interface RMSD without converting is meaningless.

Metric code is imported from atomsurf_ppi_figure/stage2/rerank_feat_cos_sim.py (itself taken
unmodified from analyze_docking_metrics_pinder.py), so this matches the convention already used
for the PINDER tables: `coords_moved = coords @ rotation + translation`, no transpose.
"""
import os
import sys
import pickle
import argparse
import numpy as np

from ..paths import DB5_STRUCTURES as _DB5
from rerank_feat_cos_sim import load_holo_coords, evaluate_metrics

PDB_DIR = _DB5


def key_to_pdbs(key):
    """'1A2K_l_u--1A2K_r_u' -> the ligand and receptor PDB paths (A = ligand = the moved one)."""
    a, b = key.split('--')
    return os.path.join(PDB_DIR, f'{a}.pdb'), os.path.join(PDB_DIR, f'{b}.pdb')


def extract_transform(o):
    """Pull the (R, t) pose out of a result tuple.

    Positional indexing is not safe here: modes return different-length tuples and `bidirg`
    grew a trailing candidate pool, so the pose is no longer the last element. Scan instead for
    a 2-tuple shaped like (3x3, 3).
    """
    for x in reversed(o):
        if isinstance(x, tuple) and len(x) == 2:
            R, t = np.asarray(x[0], float), np.asarray(x[1], float)
            if R.shape == (3, 3) and t.shape == (3,):
                return R, t
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl', nargs='+', required=True, help='result pkl(s) from run_db5_docking_pair')
    ap.add_argument('--mode', default=None, help='mode key inside the pkl (default: the only one)')
    args = ap.parse_args()

    for path in args.pkl:
        with open(path, 'rb') as f:
            d = pickle.load(f)
        mode = args.mode or list(d.keys())[0]
        rows = d[mode]
        out = []
        n_no_T = 0
        for o in rows:
            key, best = o[0], o[2]
            T = extract_transform(o)
            if best is None or T is None:
                n_no_T += 1
                continue
            R, t = T
            try:
                cA, cB = load_holo_coords(*key_to_pdbs(key))
            except Exception:
                continue
            m = evaluate_metrics(cA, cB, R, t)
            m['surface_lrmsd'] = best
            m['key'] = key
            out.append(m)
        if not out:
            print(f'{os.path.basename(path)} [{mode}]: no poses with a stored transform '
                  f'({n_no_T} missing) -- re-run after the transform-recording change')
            continue

        def col(k):
            v = np.array([r[k] for r in out], float)
            return v[np.isfinite(v)]
        cr, ir, lr, sl = col('complex_rmsd'), col('interface_rmsd'), col('ligand_rmsd'), col('surface_lrmsd')
        dq = col('dockq')
        capri = [r['capri'] for r in out]
        n = len(out)
        cum = lambda *ts: sum(c in ts for c in capri) / n * 100
        print(f'\n=== {os.path.basename(path)} [{mode}]  n={n} ===')
        print(f'{"metric":22s}{"mean":>8s}{"med":>8s}{"std":>8s}')
        for nm, v in (('Complex RMSD', cr), ('Interface RMSD', ir),
                      ('Ligand RMSD (CA)', lr), ('ligand RMSD (surface)', sl)):
            print(f'{nm:22s}{v.mean():8.2f}{np.median(v):8.2f}{v.std():8.2f}')
        print(f'{"DockQ":22s}{dq.mean():8.3f}{np.median(dq):8.3f}')
        print(f'CAPRI  >=Acceptable {cum("High","Medium","Acceptable"):5.1f}%   '
              f'>=Medium {cum("High","Medium"):5.1f}%   High {cum("High"):5.1f}%')


if __name__ == '__main__':
    main()
