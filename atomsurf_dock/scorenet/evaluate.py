"""Score the DB5 unbound pool with the trained PoseSelector and report CA-level selection quality.

The held-out test: the network was trained only on PINDER, DB5 is a different benchmark, different
structures, and unbound. Numbers are directly comparable with the table in
DB5_PAIRHEAD_FINDINGS.md, which is why the same metrics and the same Top-K convention are used --
Top-K is the best candidate, by the metric in question, among the K highest-scoring.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import sys
import pickle
import argparse
import numpy as np
import h5py
import torch
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from ..paths import DB5_PAIR_H5, CHECKPOINT_DIR, POOL_DIR
from . import features as PD
from ..core import bidirg as RD
from .model import PoseSelector
from rerank_feat_cos_sim import load_holo_coords, evaluate_metrics
from eval_db5_ca_metrics import key_to_pdbs

METRICS = ('complex_rmsd', 'interface_rmsd', 'dockq')
ORD = {'incorrect': 0, 'acceptable': 1, 'medium': 2, 'high': 3}
MAX_REFINE_SHIFT = 5.0   # a polish that moves the patch centroid further has diverged


def refine(case, cand, thresholds, max_iter):
    """Re-polish one candidate with a WIDER ICP than pool generation used, and return the new pose.

    Pool generation runs ICP at threshold 2.0, which is the measured optimum *over the whole pool*
    -- a wide ICP there collapses many candidates onto the same local minimum and destroys the
    diversity the pool depends on. At selection time diversity no longer matters: only the handful
    of candidates being considered need to be accurate, so the optimum moves wider. Measured on the
    pair-top-20: acceptable share 7.8% -> 9.0%, and no candidate ever got worse.

    The patch index sets are deliberately left alone. Recomputing the contact region under the
    refined pose would change two things at once, and the refinement is a local polish.
    """
    ia = np.asarray(cand['patchA'], int)
    ib = np.asarray(cand['bset'], int)
    R = np.asarray(cand['R'], np.float64)
    t = np.asarray(cand['t'], np.float64)
    pa = case.vA[ia] @ R + t
    na = case.nA[ia].astype(np.float64) @ R
    for thr in thresholds:
        T = RD.icp_polish(pa, na, case.vB[ib], case.nB[ib].astype(np.float64),
                          np.eye(3), np.zeros(3), thresholds=thr, max_iter=max_iter)
        Re, te = RD.T_to_rowvec(T)
        moved = pa @ Re + te
        # A wide ICP on a small patch can walk away entirely: without this guard one case came
        # back several hundred angstrom off and dragged the mean Complex RMSD to 884.
        if np.linalg.norm(moved.mean(0) - pa.mean(0)) > MAX_REFINE_SHIFT:
            continue
        out = dict(cand)
        out['R'] = (R @ Re).astype(np.float32)
        out['t'] = (t @ Re + te).astype(np.float32)
        yield out


def ca_for_case(a):
    key, poses = a
    try:
        cA, cB = load_holo_coords(*key_to_pdbs(key))
    except Exception:
        return None
    out = []
    for R, t in poses:
        try:
            out.append(evaluate_metrics(cA, cB, R, t))
        except Exception:
            out.append(None)
    return key, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cands', default=os.path.join(POOL_DIR, 'db5', 'db5_unbound_t5_cands.pkl'))
    ap.add_argument('--pair-h5', default=DB5_PAIR_H5)
    ap.add_argument('--ckpt', default=os.path.join(CHECKPOINT_DIR, 'best_model.pth'))
    ap.add_argument('--mode', default='bidirg_sc2')
    ap.add_argument('--enc-chunk', type=int, default=128)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--topk', type=int, nargs='+', default=[1, 5, 10])
    ap.add_argument('--refine', type=int, default=0,
                    help='re-polish this many top-scoring candidates with a wider ICP and rescore '
                         'them; 0 disables the stage')
    ap.add_argument('--refine-iter', type=int, default=60)
    ap.add_argument('--out', default='db5_scorenet_eval.pkl')
    args = ap.parse_args()

    rows = [o for o in pickle.load(open(args.cands, 'rb'))[args.mode] if len(o) > 8 and o[8]]
    print(f'{len(rows)} cases, {sum(len(o[8]) for o in rows)} candidates', flush=True)

    ck = torch.load(args.ckpt, map_location='cpu')
    a = ck.get('args', {})
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PoseSelector(scalar_dim=PD.SCALAR_DIM, hidden=a.get('hidden', 192), enc_layers=a.get('enc_layers', 4),
                         set_layers=a.get('set_layers', 2)).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    print(f"loaded epoch {ck.get('epoch')} (val top1 {ck.get('metrics', {}).get('top1', float('nan')):.1%})",
          flush=True)

    REFINE_SCHEDULES = ([8.0, 4.0, 2.0], [5.0, 2.5, 1.2])

    def score_all(model, case, cands, device, chunk):
        hs = []
        for s in range(0, len(cands), chunk):
            part = cands[s:s + chunk]
            g = PD.collate([PD.build_candidate(case, c) for c in part], device)
            hs.append(model.encode(g, len(part)))
        h = torch.cat(hs).unsqueeze(0)
        pad = torch.zeros(1, h.shape[1], dtype=torch.bool, device=device)
        rank, _, _ = model.forward_sets(h, pad)
        return rank[0].cpu().numpy()

    scores, n_added = {}, 0
    with h5py.File(args.pair_h5, 'r', swmr=True, libver='latest') as h5, torch.no_grad():
        for i, o in enumerate(rows):
            key, cands = o[0], o[8]
            case = PD.CaseArrays(h5[key])
            sc = score_all(model, case, cands, device, args.enc_chunk)
            if args.refine:
                # Replace each refined candidate in place with whichever of {original, refined}
                # the model scores highest, instead of appending. Appending dilutes Top-K: adding
                # 40 candidates pushes good originals out of the top 5 whenever a worse refinement
                # outscores them -- measured, Top-5 fell 23.2% -> 18.2%.
                top = np.argsort(-np.where(np.isfinite(sc), sc, -np.inf))[:args.refine]
                variants, owner = [], []
                for j in top:
                    for v in refine(case, cands[int(j)], REFINE_SCHEDULES, args.refine_iter):
                        variants.append(v); owner.append(int(j))
                if variants:
                    probe = list(cands) + variants
                    ps = score_all(model, case, probe, device, args.enc_chunk)
                    for vi, j in enumerate(owner):
                        k = len(cands) + vi
                        if ps[k] > ps[j]:
                            cands[j] = probe[k]
                            ps[j] = ps[k]
                            n_added += 1
                    sc = ps[:len(cands)]
            scores[key] = sc
            if (i + 1) % 40 == 0:
                print(f'  scored {i+1}/{len(rows)}', flush=True)
    if args.refine:
        print(f"refinement replaced {n_added} candidates "
              f"({n_added/max(1,len(rows)):.1f} per case)", flush=True)

    tasks = [(o[0], [(c['R'].astype(np.float64), c['t'].astype(np.float64)) for c in o[8]])
             for o in rows]
    print('computing CA metrics ...', flush=True)
    with mp.Pool(args.workers) as pool:
        ca = dict(x for x in pool.map(ca_for_case, tasks) if x)
    print(f'  available for {len(ca)}/{len(rows)} cases', flush=True)

    sel = {}
    for o in rows:
        key, cands = o[0], o[8]
        if key not in ca:
            continue
        mets = ca[key]
        ok = np.array([m is not None for m in mets])
        if ok.sum() < 10:
            continue
        nn = scores[key]
        pair = np.array([c['pair'] for c in cands])
        heur = np.array([c['heur'] for c in cands])
        order_nn = np.argsort(-np.where(ok & np.isfinite(nn), nn, -np.inf))
        casc = np.concatenate([order_nn[:10][np.argsort(-pair[order_nn[:10]])], order_nn[10:]])
        sel[key] = {'nn': order_nn, 'pair': np.argsort(-np.where(ok, pair, -np.inf)),
                    'heur': np.argsort(-np.where(ok, heur, -np.inf)), 'casc': casc,
                    'mets': mets, 'ok': ok}

    print(f"\n{'selector':12s} {'CRMSD mean/med':>16s} {'IRMSD mean/med':>16s} "
          f"{'DockQ':>7s} {'>=Acc':>7s} {'>=Med':>7s} {'High':>6s}")
    for name in ('heur', 'pair', 'nn', 'casc'):
        for K in args.topk:
            cr, ir, dq, cp = [], [], [], []
            for v in sel.values():
                idx = [i for i in v[name][:K] if v['mets'][i] is not None]
                if not idx:
                    continue
                ms = [v['mets'][i] for i in idx]
                cr.append(min(m['complex_rmsd'] for m in ms))
                f = [m['interface_rmsd'] for m in ms if np.isfinite(m['interface_rmsd'])]
                ir.append(min(f) if f else np.nan)
                dq.append(max(m['dockq'] for m in ms))
                cp.append(max(ORD.get(str(m['capri']).lower(), 0) for m in ms))
            _row(f'{name}@{K}', cr, ir, dq, cp)
    cr, ir, dq, cp = [], [], [], []
    for v in sel.values():
        ms = [m for m in v['mets'] if m is not None]
        cr.append(min(m['complex_rmsd'] for m in ms))
        f = [m['interface_rmsd'] for m in ms if np.isfinite(m['interface_rmsd'])]
        ir.append(min(f) if f else np.nan)
        dq.append(max(m['dockq'] for m in ms))
        cp.append(max(ORD.get(str(m['capri']).lower(), 0) for m in ms))
    _row('ORACLE', cr, ir, dq, cp)

    # the diagnostic that made the picture legible: where does the selector put the best good pose
    ranks, hit1, poss = [], [], []
    for v in sel.values():
        good = np.array([v['mets'][i] is not None and
                         ORD.get(str(v['mets'][i]['capri']).lower(), 0) >= 1
                         for i in range(len(v['mets']))])
        poss.append(bool(good.any()))
        if not good.any():
            continue
        o = v['nn']
        ranks.append(int(np.where(good[o])[0][0]) + 1)
        hit1.append(bool(good[o[0]]))
    print(f'\ncases with any acceptable pose: {np.mean(poss):.1%}')
    print(f'among those -- top1 hit {np.mean(hit1):.1%}, median rank of the best good pose '
          f'{np.median(ranks):.0f}, in top10 {np.mean(np.array(ranks)<=10):.1%}, '
          f'top50 {np.mean(np.array(ranks)<=50):.1%}')
    with open(args.out, 'wb') as f:
        pickle.dump({'scores': scores, 'sel_keys': list(sel)}, f)
    print(f'\nwrote {args.out}')


def _row(name, cr, ir, dq, cp):
    cr, ir, dq, cp = map(np.asarray, (cr, ir, dq, cp))
    print(f'{name:12s} {cr.mean():7.2f}/{np.median(cr):7.2f} '
          f'{np.nanmean(ir):7.2f}/{np.nanmedian(ir):7.2f} {np.nanmean(dq):7.3f} '
          f'{100*np.mean(cp>=1):6.1f}% {100*np.mean(cp>=2):6.1f}% {100*np.mean(cp>=3):5.1f}%')


if __name__ == '__main__':
    main()
