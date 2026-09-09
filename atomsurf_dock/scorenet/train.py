"""Train PoseSelector as a within-case re-ranker.

Model selection is the part that has failed before: every earlier fine-tune drove training loss
down monotonically while Top-1 got worse. So the checkpoint is chosen on the **end-to-end metric**
-- CAPRI >=Acceptable of the argmax candidate on held-out cases -- never on validation loss, and
never on global rank correlation (the pair head beats the old network on Spearman rho and loses at
every K; global rho is dominated by the ordering of the ~98% of candidates that are all hopeless).

Ground-truth poses are injected into the pools as a fallback positive. They are used in training
only for pools that contain no acceptable SC^2-PCR candidate -- their stated purpose -- and are
excluded from every evaluation number, since a pool whose only good pose is the injected one
proves nothing about the selector.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import sys
import glob
import json
import time
import pickle
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import h5py
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from . import features as PD
from .model import PoseSelector

from ..paths import PAIR_H5 as PAIR_H5S, COMPACT_DIR, COMPACT_APO_DIR, CHECKPOINT_DIR, POOL_DIR



SCALAR_FIELDS = ('n_corr', 'fitness', 'mean_resid', 'pair', 'pair_sum')

# Sigmoid placed where the classes actually separate on THIS quantity, measured on 472k
# candidates: acceptable poses have point-cloud RMSD median 7.5 A (p90 15.9), unacceptable ones
# p10 27.7; a 10 A cut is 99.4% precise at 67% recall and 12 A is 91.6%/77.9%. Reusing the 5 A
# midpoint that was tuned for complex RMSD would push ~98% of candidates to 0 and reintroduce the
# saturation that made the previous scorer's output useless.
RMSD_MIDPOINT = 11.0
RMSD_STEEPNESS = 0.35


def rmsd_score(r):
    """Smooth pose quality in (0, 1) from the point-cloud RMSD; 7.5 A -> 0.77, 16 A -> 0.15."""
    return 1.0 / (1.0 + np.exp(RMSD_STEEPNESS * (np.asarray(r, np.float64) - RMSD_MIDPOINT)))


class CompactPool:
    """Memory-mapped view of one split's candidate pool (see compact_pools.py).

    Everything is mmapped rather than loaded: the pickles hold ~16.3M candidate dicts, whose pure
    Python object overhead alone is several GB, and CPython refcounting writes to them, so the
    copy-on-write sharing that makes DataLoader workers cheap collapses. Workers share the page
    cache here instead.
    """

    def __init__(self, split, root=COMPACT_DIR, limit_cases=0):
        d = os.path.join(root, split)
        m = lambda n: np.load(os.path.join(d, n + '.npy'), mmap_mode='r')
        self.flatA, self.offA = m('flatA'), np.load(os.path.join(d, 'offA.npy'))
        self.flatB, self.offB = m('flatB'), np.load(os.path.join(d, 'offB.npy'))
        self.R, self.t, self.scalars = m('R'), m('t'), m('scalars')
        self.crmsd = np.load(os.path.join(d, 'crmsd.npy'))
        # Point-cloud (surface-vertex ligand) RMSD -- the quantity the quality head regresses.
        # Correlated with complex RMSD (Spearman +0.77) but on a ~2.2x larger scale, so its
        # sigmoid needs its own midpoint; see RMSD_MIDPOINT.
        self.pc_rmsd = np.load(os.path.join(d, 'pc_rmsd.npy'))
        self.acc = np.load(os.path.join(d, 'acc.npy'))
        self.is_gt = np.load(os.path.join(d, 'is_gt.npy'))
        self.dir_a = np.load(os.path.join(d, 'dir_a.npy'))
        with open(os.path.join(d, 'index.json')) as fh:
            self.index = json.load(fh)
        self.keys = sorted(self.index)
        if limit_cases:
            self.keys = self.keys[:limit_cases]

    def cand(self, k):
        """One candidate as the dict pool_data.build_candidate expects."""
        c = {'patchA': np.asarray(self.flatA[self.offA[k]:self.offA[k + 1]]),
             'bset': np.asarray(self.flatB[self.offB[k]:self.offB[k + 1]]),
             'R': np.asarray(self.R[k]), 't': np.asarray(self.t[k]),
             'direction': 'A' if self.dir_a[k] else 'B'}
        c.update(zip(SCALAR_FIELDS, self.scalars[k].tolist()))
        return c

    def span(self, key):
        return self.index[key]


class MultiPool:
    """Several CompactPools presented as one, so holo and apo training data can be mixed.

    Keys are prefixed by source, because an apo pool and a holo pool can in principle carry the
    same pair id and silently shadow each other otherwise.
    """

    def __init__(self, pools):
        self.pools = pools                      # {tag: CompactPool}
        self.keys = [f'{tag}|{k}' for tag, p in pools.items() for k in p.keys]
        self.origin = {f'{tag}|{k}': tag for tag, p in pools.items() for k in p.keys}

    def _split(self, key):
        tag, k = key.split('|', 1)
        return self.pools[tag], k

    def span(self, key):
        p, k = self._split(key)
        return p.span(k)

    def cand(self, key_or_index, k=None):
        raise RuntimeError('MultiPool.cand needs the owning pool; use pool_for()')

    def pool_for(self, key):
        return self._split(key)[0]

    def counts(self):
        return {t: len(p.keys) for t, p in self.pools.items()}


class ListDataset(Dataset):
    """One item = one case = one candidate list.

    Sampling trades two things off. Uniform sampling matches the inference distribution, but most
    lists then contain no positive at all (median 0.13% of candidates are acceptable), leaving the
    listwise loss nothing to point at. Always including the best candidates inflates the positive
    rate far above inference. The compromise: keep the top `n_pos` acceptable candidates when they
    exist, fill the rest uniformly, and leave `p_uniform` of the lists purely uniform so the model
    still sees realistic, mostly-hopeless pools. This is the least-validated choice in the design.
    """

    def __init__(self, pool, keys, list_size=32, n_pos=2, p_uniform=0.25, seed=0, train=True,
                 n_hard=8, p_swap=0.5):
        self.pool, self.keys = pool, keys
        self.list_size, self.n_pos, self.p_uniform = list_size, n_pos, p_uniform
        self.n_hard = n_hard
        self.p_swap = p_swap
        self.train, self.seed, self.epoch = train, seed, 0
        self._h5 = None
        self._cache_key, self._cache = None, None

    def __len__(self):
        return len(self.keys)

    def _case(self, key):
        if self._h5 is None:
            self._h5 = {t: h5py.File(p, 'r', swmr=True, libver='latest')
                        for t, p in PAIR_H5S.items()}
        if self._cache_key != key:
            for h in self._h5.values():
                if key in h:
                    self._cache = PD.CaseArrays(h[key])
                    break
            else:
                raise KeyError(f'{key} not in any pair-prediction file')
            self._cache_key = key
        return self._cache

    def __getitem__(self, i):
        key = self.keys[i]
        p = self.pool.pool_for(key) if hasattr(self.pool, 'pool_for') else self.pool
        lookup = key.split('|', 1)[1] if hasattr(self.pool, 'pool_for') else key
        s, e = p.span(lookup)
        ks = np.arange(s, e)
        gt_mask = p.is_gt[s:e]
        sc2 = ks[~gt_mask]
        has_good = bool(p.acc[s:e][~gt_mask].any())
        # the injected ground truth is a fallback, not a default: it enters only when SC^2-PCR
        # produced nothing acceptable, which is its whole reason for existing
        cand_ks = sc2 if has_good else ks
        if len(cand_ks) < 4:
            cand_ks = ks
        rng = np.random.default_rng((self.seed * 1000003 + self.epoch * 7919 + i) % (2 ** 31))

        n = min(self.list_size, len(cand_ks))
        if self.train and rng.random() > self.p_uniform and self.n_pos > 0:
            order = np.argsort(p.crmsd[cand_ks])
            best = [j for j in order[:self.n_pos] if p.acc[cand_ks[j]]]
            # HARD NEGATIVES. Uniform sampling draws mostly wrong-region candidates, which any
            # interface score rejects trivially, so the model is never asked to make the
            # discrimination that actually decides Top-1. Measured on the pair-top-10: 29.6% of
            # them are right-region-wrong-pose. Approximate that set cheaply by taking candidates
            # the `pair` signal likes but that are not acceptable.
            taken = set(best)
            hard = []
            if self.n_hard > 0:
                pair = p.scalars[cand_ks, 3]
                for j in np.argsort(-pair):
                    if len(hard) >= self.n_hard:
                        break
                    if j not in taken and not p.acc[cand_ks[j]]:
                        hard.append(int(j)); taken.add(int(j))
            rest = rng.permutation([j for j in range(len(cand_ks)) if j not in taken])
            k = max(0, n - len(best) - len(hard))
            sel = np.array(list(best) + hard + list(rest[:k]), dtype=int)
            n_best, n_hard_used = len(best), len(hard)
        else:
            sel = rng.permutation(len(cand_ks))[:n]
            n_best = n_hard_used = 0
        chosen = cand_ks[sel]

        case = self._case(lookup.split('#')[0])
        # Present a fraction of the lists with the two proteins exchanged. Which one is called A
        # is bookkeeping -- bidirg enumerates from both sides -- but the v3 scorer moved a
        # candidate's score by as much as the whole within-case spread under that swap, and
        # replaced 85% of its top 5. Averaging the two views at inference recovers ~2 pp Top-1;
        # showing both during training is the cheaper half of the same fix.
        if self.train and self.p_swap > 0 and rng.random() < self.p_swap:
            case = PD.SwappedCase(case)
            items = [PD.build_candidate(case, PD.swap_candidate(p.cand(int(k)))) for k in chosen]
        else:
            items = [PD.build_candidate(case, p.cand(int(k))) for k in chosen]
        return dict(key=key, items=items,
                    crmsd=np.nan_to_num(p.crmsd[chosen].astype(np.float32), nan=999.0),
                    pc=np.nan_to_num(p.pc_rmsd[chosen].astype(np.float32), nan=999.0),
                    acc=p.acc[chosen].astype(np.float32),
                    is_gt=p.is_gt[chosen].astype(np.float32),
                    has_good=float(has_good),
                    # positions of the top positives and of the deliberately mined hard
                    # negatives, so the loss can put a margin on exactly that contrast
                    n_best=n_best, n_hard=n_hard_used)


def collate_lists(batch):
    return batch          # variable-size lists; the training step handles them one at a time


def listwise_loss(scores, crmsd, temp=2.0):
    """Softmax cross-entropy against a target distribution concentrated on the best poses.

    softmax(-rmsd/T) is top-weighted by construction: at T=2 A a 3 A pose carries ~e^1.5 times the
    mass of a 6 A one, so the gradient goes where the ranking actually has to be right, instead of
    being spread evenly over a list that is ~98% hopeless.
    """
    target = torch.softmax(-crmsd / temp, dim=0)
    return -(target * torch.log_softmax(scores, dim=0)).sum()


def run_epoch(model, ds, opt, device, args, train=True):
    model.train(train)
    dl = DataLoader(ds, batch_size=args.cases_per_step, shuffle=train, num_workers=args.workers,
                    collate_fn=collate_lists, persistent_workers=args.workers > 0,
                    prefetch_factor=2 if args.workers > 0 else None)
    tot, n = 0.0, 0
    for group in dl:
        losses = []
        for b in group:
            if len(b['items']) < 4:
                continue
            g = PD.collate(b['items'], device)
            h = model.encode(g, len(b['items'])).unsqueeze(0)
            pad = torch.zeros(1, h.shape[1], dtype=torch.bool, device=device)
            rank, qual, abst = model.forward_sets(h, pad)
            crm = torch.as_tensor(b['crmsd'], device=device)
            l_rank = listwise_loss(rank[0], crm, args.temp)
            # Continuous pose quality from the point-cloud RMSD instead of the binary
            # CAPRI>=Acceptable flag. The binary version merged a 0.09-198 A span into one class
            # (46% of its positives were worse than 5 A complex RMSD) and disagreed with the
            # ranking target on 317k candidates, since CAPRI judges the interface while the rank
            # target judges the global superposition. One quantity for both heads now.
            tgt = torch.as_tensor(rmsd_score(b['pc']), dtype=torch.float32, device=device)
            l_qual = F.binary_cross_entropy_with_logits(qual[0], tgt)
            l_abst = F.binary_cross_entropy_with_logits(
                abst[0], torch.as_tensor(b['has_good'], device=device))
            loss_i = l_rank + args.w_qual * l_qual + args.w_abstain * l_abst
            # Margin on the contrast that actually decides Top-1: the mined hard negatives are
            # right-region-wrong-pose candidates, 29.6% of the pair-top-10 on unbound. The
            # listwise term spreads its gradient over the whole list, most of which is trivially
            # rejectable, so this contrast otherwise gets almost no weight.
            nb, nh = int(b['n_best']), int(b['n_hard'])
            if args.w_margin > 0 and nb > 0 and nh > 0:
                pos = rank[0][:nb].unsqueeze(1)
                neg = rank[0][nb:nb + nh].unsqueeze(0)
                loss_i = loss_i + args.w_margin * F.softplus(args.margin - (pos - neg)).mean()
            losses.append(loss_i)
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        tot += float(loss) * len(losses); n += len(losses)
    return tot / max(1, n)


@torch.no_grad()
def evaluate(model, pool, keys, device, args):
    """End-to-end selection quality: score the WHOLE pool, report what the argmax gets.

    This is the number the checkpoint is chosen on. Injected ground-truth candidates are removed
    first -- scoring them would flatter every selector.
    """
    model.eval()
    h5s = {t: h5py.File(p, 'r', swmr=True, libver='latest') for t, p in PAIR_H5S.items()}
    multi = hasattr(pool, 'pool_for')
    hits, top5, oracle, ranks, origin = [], [], [], [], []
    for key in keys:
        p_ = pool.pool_for(key) if multi else pool
        lookup = key.split('|', 1)[1] if multi else key
        s, e = p_.span(lookup)
        ks = np.arange(s, e)[~p_.is_gt[s:e]]
        if len(ks) < 10:
            continue
        if args.eval_cap and len(ks) > args.eval_cap:
            ks = ks[np.random.default_rng(0).permutation(len(ks))[:args.eval_cap]]
        gkey = lookup.split('#')[0]
        case = None
        for h in h5s.values():
            if gkey in h:
                case = PD.CaseArrays(h[gkey]); break
        if case is None:
            continue
        origin.append(pool.origin[key] if multi else 'holo')
        hs = []
        for c0 in range(0, len(ks), args.enc_chunk):
            chunk = ks[c0:c0 + args.enc_chunk]
            g = PD.collate([PD.build_candidate(case, p_.cand(int(k))) for k in chunk], device)
            hs.append(model.encode(g, len(chunk)))
        h = torch.cat(hs).unsqueeze(0)
        pad = torch.zeros(1, h.shape[1], dtype=torch.bool, device=device)
        rank, _, _ = model.forward_sets(h, pad)
        sc = rank[0].cpu().numpy()
        acc = p_.acc[ks]
        order = np.argsort(-sc)
        hits.append(bool(acc[order[0]]))
        top5.append(bool(acc[order[:5]].any()))
        oracle.append(bool(acc.any()))
        if acc.any():
            ranks.append(int(np.where(acc[order])[0][0]) + 1)
    for h in h5s.values():
        h.close()
    out = dict(top1=float(np.mean(hits)), top5=float(np.mean(top5)),
               oracle=float(np.mean(oracle)), n=len(hits),
               med_rank=float(np.median(ranks)) if ranks else float('nan'),
               top1_given_possible=float(np.mean([h for h, o in zip(hits, oracle) if o]))
               if any(oracle) else float('nan'))
    # Reported per source because that is the whole point of adding apo: selecting the
    # checkpoint on a bound-only validation set would again reward bound-only skill.
    org = np.asarray(origin)
    for tag in set(org.tolist()):
        m = org == tag
        out[f'top1_{tag}'] = float(np.mean(np.asarray(hits)[m]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-2)
    ap.add_argument('--list-size', type=int, default=32)
    ap.add_argument('--cases-per-step', type=int, default=4)
    ap.add_argument('--n-pos', type=int, default=2)
    ap.add_argument('--n-hard', type=int, default=8,
                    help='hard negatives per list: high `pair` score but not acceptable, i.e. the '
                         'right-region-wrong-pose candidates that decide Top-1')
    ap.add_argument('--p-uniform', type=float, default=0.25)
    ap.add_argument('--temp', type=float, default=2.0)
    ap.add_argument('--w-qual', type=float, default=0.3)
    ap.add_argument('--w-abstain', type=float, default=0.1)
    ap.add_argument('--w-margin', type=float, default=0.5,
                    help='weight on the positive-vs-hard-negative margin term; 0 disables it')
    ap.add_argument('--margin', type=float, default=1.0)
    ap.add_argument('--p-swap', type=float, default=0.5,
                    help='fraction of training lists shown with A and B exchanged')
    ap.add_argument('--hidden', type=int, default=192)
    ap.add_argument('--enc-layers', type=int, default=4)
    ap.add_argument('--set-layers', type=int, default=2)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--eval-cases', type=int, default=150)
    ap.add_argument('--eval-cap', type=int, default=400)
    ap.add_argument('--enc-chunk', type=int, default=128)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--limit-train', type=int, default=0)
    ap.add_argument('--sources', nargs='+', default=['holo'], choices=['holo', 'apo'],
                    help='which pool families to train and validate on; apo carries the '
                         'conformational change that bound-only training never shows the model')
    ap.add_argument('--out', default=CHECKPOINT_DIR)
    ap.add_argument('--smoke-test', action='store_true')
    args = ap.parse_args()

    if args.smoke_test:
        args.epochs, args.limit_train, args.eval_cases, args.eval_cap = 2, 24, 8, 120
        args.workers = 2

    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device={device}', flush=True)

    t0 = time.perf_counter()
    ROOTS = {'holo': COMPACT_DIR, 'apo': COMPACT_APO_DIR}
    tr = MultiPool({t: CompactPool('train', ROOTS[t], limit_cases=args.limit_train)
                    for t in args.sources})
    va = MultiPool({t: CompactPool('val', ROOTS[t]) for t in args.sources})
    print(f'loaded train={tr.counts()} val={va.counts()} in '
          f'{time.perf_counter()-t0:.0f}s', flush=True)
    # interleave the sources so a capped validation set is not all one family
    vk = {t: [k for k in va.keys if va.origin[k] == t] for t in args.sources}
    va_keys = [k for grp in zip(*[vk[t] + [None] * len(va.keys) for t in args.sources])
               for k in grp if k is not None][:args.eval_cases]

    ds = ListDataset(tr, tr.keys, args.list_size, args.n_pos, args.p_uniform,
                     n_hard=args.n_hard, p_swap=args.p_swap)
    model = PoseSelector(scalar_dim=PD.SCALAR_DIM, hidden=args.hidden, enc_layers=args.enc_layers,
                         set_layers=args.set_layers).to(device)
    print(f'params {sum(p.numel() for p in model.parameters())/1e6:.2f}M', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best, bad, hist = -1.0, 0, []
    for ep in range(args.epochs):
        ds.epoch = ep
        te = time.perf_counter()
        loss = run_epoch(model, ds, opt, device, args, train=True)
        m = evaluate(model, va, va_keys, device, args)
        sched.step()
        hist.append(dict(epoch=ep, loss=loss, **m))
        per_src = ' '.join(f'{k[5:]} {v:.1%}' for k, v in sorted(m.items())
                           if k.startswith('top1_') and k != 'top1_given_possible')
        print(f'ep {ep:3d} loss {loss:8.4f} | val top1 {m["top1"]:.1%} [{per_src}] '
              f'top5 {m["top5"]:.1%} '
              f'oracle {m["oracle"]:.1%} top1|possible {m["top1_given_possible"]:.1%} '
              f'medrank {m["med_rank"]:.0f} (n={m["n"]}) | {time.perf_counter()-te:.0f}s', flush=True)
        # selection on the end-to-end metric, NOT on loss
        if m['top1'] > best:
            best, bad = m['top1'], 0
            torch.save({'model': model.state_dict(), 'args': vars(args), 'metrics': m,
                        'epoch': ep}, os.path.join(args.out, 'best_model.pth'))
            print(f'         saved (best val top1 {best:.1%})', flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print(f'early stop at epoch {ep} (patience {args.patience})', flush=True)
                break
    with open(os.path.join(args.out, 'history.json'), 'w') as f:
        json.dump(hist, f, indent=1)
    print(f'best val top1 {best:.1%}')


if __name__ == '__main__':
    main()
