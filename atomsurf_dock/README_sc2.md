# SC²-PCR docking pipeline

Second-generation surface-patch docking: the pair head ranks candidate patches,
SC²-PCR aligns them, and a learned selector ranks the resulting poses. It sits
alongside the original RANSAC pipeline (`run_db5.py`, `core/ransac.py`,
`core/docking.py`) rather than replacing it — both read the same HDF5 predictions.

## Layout

```
core/sc2_pcr.py           second-order spatial-compatibility registration
core/bidirg.py            bidirectional, pair-head-guided pool generation
core/apo_align.py         per-pair apo → holo superposition
core/capri.py             CAPRI / DockQ, wrapping the reference implementation
core/structures.py        CA coordinates out of PDB files
core/metrics_ca.py        CA-level report over a saved result pickle
scorenet/model.py         PoseSelector — candidate encoder + candidate-set Transformer
scorenet/features.py      candidate → graph tensors
scorenet/train.py         listwise training, model selection on end-to-end Top-1
scorenet/evaluate.py      DB5 evaluation
pools/merge_predictions.py  chunked prediction h5 files → one linked h5
pools/generate.py         PINDER holo / apo-holo candidate pools
pools/add_pc_rmsd.py      adds point-cloud RMSD labels to existing pools
pools/compact.py          pickled pools → memory-mapped arrays
pools/mine_positives.py   ground-truth-anchored positives for pools that have none
run_db5_sc2.py            the DB5 driver
paths.py                  every filesystem location, overridable by environment variable
```

---

# Running it

## 0. Environment

```bash
module load gcc
source /home/ymiao/mambaforge/bin/activate /work/lpdi/users/ymiao/atomsurf_dmasif/

export ATOMSURF_DATA_ROOT=/scratch/ymiao/scorenet_t5   # predictions, pools, weights
export PINDER_ROOT=/work/lpdi/users/ymiao/code/pinderdata
export DB5_STRUCTURES=/work/lpdi/users/ymiao/code/DB5data/benchmark5.5/structures
export ATOMSURF_SRC=/work/lpdi/users/ymiao/code/newcode_0923/atomsurf
export ATOMSURF_POINTCLOUD=/work/lpdi/users/ymiao/code/sbatch/pinderlog
```

Those five are the only machine-specific facts in the package; the defaults in
`paths.py` reproduce the layout above, so on this cluster nothing needs exporting.

`ATOMSURF_POINTCLOUD` is separate because the CAPRI/DockQ primitives live in
`point_cloud.py`, which is CC BY-NC 4.0 and therefore **not redistributed here**.
Point it at your own copy or `core.capri` raises with that instruction.

In SLURM scripts use `set -eo pipefail`, **not** `set -u` — the conda `activate.d`
hooks reference unbound variables and abort the job in two seconds.

Run everything as a module from the directory *above* `atomsurf_dock/`:

```bash
cd /path/to/atomsurf_ppi
python -m atomsurf_dock.pools.generate --help
```

`run_db5_sc2.py` is the exception — it inserts its own directory on `sys.path` and
is run as a script from inside `atomsurf_dock/`.

## 1. Pair-head prediction

Everything downstream reads one HDF5 group per protein pair: both surface meshes,
128-d `emb` / `inv_emb` per vertex, `site_pred`, residue-graph node positions, and
the N_A × N_B surface pair matrix. That comes from `predict_pair.py` in the
external atomsurf checkout, not from this package.

```bash
CK=$ATOMSURF_SRC/../../lightning_logs/version_next_ppi_prot_t5_scratch_bce_freeze/checkpoints/best_het-ep38-het0.9256.ckpt
cd $ATOMSURF_SRC/atomsurf/tasks/pip_site

python predict_pair.py --ckpt $CK \
  --pairs  /path/to/db5_all.pairs \
  --surface-dir /work/lpdi/users/ymiao/code/DB5data/db5/ \
  --graph-dir   /work/lpdi/users/ymiao/code/DB5data/db5/ \
  --prot-t5-dir /work/lpdi/users/ymiao/code/DB5data/db5/protT5 \
  --out $ATOMSURF_DATA_ROOT/pairpred/db5/db5_pair_pred_t5.h5
```

`--pairs` is a two-column whitespace-separated file, one pair per line
(`1A2K_l_u 1A2K_r_u`). DB5 is 434 pairs, ~2.8 GB, ~20 min on one GPU.

**`--prot-t5-dir` is mandatory** for a ProtT5 checkpoint. Without it the directory
is taken from the checkpoint's own config — the PINDER path — and every DB5 graph
fails to load while the script reports only `ok=0 fail=1`.

For PINDER, run the same command per chunk of ~400 pairs as a SLURM array
(`--surface-dir`/`--graph-dir` `$PINDER_ROOT/`, `--prot-t5-dir $PINDER_ROOT/protT5`),
then link the chunks into one file:

```bash
python -m atomsurf_dock.pools.merge_predictions --src $ATOMSURF_DATA_ROOT/pairpred/pinder
```

That writes `all.h5` (external links, no copying) plus `all_splits.json`, the
key → split map the pool generator reads. The chunk filename is the only place the
split was recorded, so this step is not optional.

## 2. Dock a DB5 benchmark

```bash
cd atomsurf_dock
python run_db5_sc2.py \
  --pair-h5 $ATOMSURF_DATA_ROOT/pairpred/db5/db5_pair_pred_t5.h5 \
  --out     $ATOMSURF_DATA_ROOT/pools/db5/db5_unbound_t5_cands.pkl \
  --suffix _u --save-cands --workers 14
```

`--suffix _u` selects the 220 unbound complexes, `_b` the bound ones. Defaults are
the tuned configuration: `--n-seeds 400 --n-fixed 900`, geodesic radius 15 Å.
`--save-cands` keeps every candidate in the pickle, which is what the scorer needs;
without it only the oracle pose per case is stored.

It prints the pool's oracle patch RMSD, and takes ~25 min for 220 complexes on 14
workers (~90 s per pair, CPU-bound).

`--pert-seed` fixes the benchmark instance. Keep it at 0 to compare against every
number in this file.

## 3. Score and rank the poses

```bash
python -m atomsurf_dock.scorenet.evaluate \
  --cands   $ATOMSURF_DATA_ROOT/pools/db5/db5_unbound_t5_cands.pkl \
  --pair-h5 $ATOMSURF_DATA_ROOT/pairpred/db5/db5_pair_pred_t5.h5 \
  --ckpt    $ATOMSURF_DATA_ROOT/scorenet_v4/best_model.pth \
  --topk 1 5 10 --out db5_v4_eval.pkl
```

This is the end of the docking path: it rebuilds each candidate's graph, scores the
case's candidates jointly, and reports Top-K / oracle with Complex RMSD, Interface
RMSD, DockQ and CAPRI class against the DB5 structures in `$DB5_STRUCTURES`.

**Use the A/B symmetrised score.** Averaging a candidate's score with that of its
role-swapped copy is worth +2.3 pp Top-1 for free, and `evaluate.py` reports both.

`core/metrics_ca.py` gives the same CA-level table for a plain `run_db5_sc2.py`
pickle, without a scorer:

```bash
python -m atomsurf_dock.core.metrics_ca --pkl db5_result.pkl
```

---

# Retraining the selector

Only needed to change the scorer; the docking path above runs off an existing
checkpoint.

## 4. Generate training pools

One generator serves both sources — they differ only in that an apo structure is
superposed onto its holo counterpart first, so the ground truth is the identity in
both cases.

```bash
# holo: PINDER bound-bound pairs -> pools/pinder/<split>/
python -m atomsurf_dock.pools.generate --kind holo --split train --chunk 0 \
    --chunk-size 200 --workers 16

# apo-holo: needs the apo -> holo counterpart map
python -m atomsurf_dock.pools.generate --kind apo --split train --chunk 0 \
    --chunk-size 200 --workers 16 \
    --counterparts-json $ATOMSURF_DATA_ROOT/apo/counterparts.json
```

One array task per chunk; a completed chunk is skipped on resubmission, so a
partially failed array can just be resubmitted whole. CPU-bound — a MIG slice is
enough. Roughly 5 s per pool at 400 seeds per direction; PINDER train is ~16.3M
candidates.

Each pool also gets the ground-truth pose injected as a candidate tagged
`source='gt'`. Without it a listwise loss has no positive to point at in the ~47%
of pools where SC²-PCR finds nothing acceptable. **It must be excluded from every
reported number** — `train.py` and `evaluate.py` both do.

The apo superposition is recomputed per pair rather than read from
`apo_process/apo_aligned/`, which is keyed by apo PDB name alone while the pairs
that reference it are not: 71% of apo files are referenced more than once (one of
them 24,444 times), so each later alignment overwrote the earlier one. Measured on
multiply-referenced pairs, recomputing forms the correct interface in 96.1% of
cases against 41.1% for the stored coordinates.

## 5. Compact

23M candidates cannot be held as Python objects — DataLoader workers collapse
under copy-on-write. Convert to CSR flat arrays plus memmaps:

```bash
python -m atomsurf_dock.pools.compact --pool-dir $ATOMSURF_DATA_ROOT/pools/pinder \
    --out-dir $ATOMSURF_DATA_ROOT/pools/compact      --splits train val test
python -m atomsurf_dock.pools.compact --pool-dir $ATOMSURF_DATA_ROOT/pools/apo \
    --out-dir $ATOMSURF_DATA_ROOT/pools/compact_apo  --splits train val test
```

## 6. Train

```bash
python -m atomsurf_dock.scorenet.train --workers 14 \
    --sources holo --out $ATOMSURF_DATA_ROOT/scorenet_v5
```

**Always pass a per-run `--out`.** v2's weights were destroyed by a later run that
reused the default; its numbers survive in the tables below but the model cannot be
re-evaluated.

Sources are `holo`, `apo`, or both. `--sources holo` is the recommendation:
adding apo measured worse on both benchmarks (see *Ruled out*).

Smoke-test any change first — `--smoke-test --epochs 2` catches wiring bugs in
seconds. Model selection is on **end-to-end Top-1**, not validation loss, because
the two disagree.

Then go back to step 3 with the new checkpoint.

---

## Pipeline, in one page

**Input** — one HDF5 group per pair from `predict_pair.py`. `emb`/`inv_emb` are a
complementarity pair: a vertex on A is matched against the *inverse* embedding on
B, so the descriptor encodes what would fit rather than what is there.

**Patch selection** (`core/bidirg.py`) — per-vertex evidence fuses the pair
matrix's top-5000 marginals with the site head's log-odds. The fixed side takes
~900 vertices (pair ∩ site); the moving side takes 400 seeds, each grown to a
geodesic ball of radius 15 Å. Per patch, the pair matrix is used again as a
*pairing* signal: the top-2000 entries of its block nominate the fixed-side
vertices this patch is predicted to contact. Both directions are run, because which
protein is called A is bookkeeping.

**Alignment** (`core/sc2_pcr.py`) — putative correspondences from descriptor cosine
(`topk=3`), normal-consistency pruning, second-order compatibility with spectral
seeding, two-stage consensus, weighted Kabsch, then point-to-plane ICP at 2 Å.
Verification is by **geometric fitness, not correspondence count**: the putative set
here is ~98% wrong, which makes the paper's counting score nearly uninformative —
switching moved the median from 2.97 Å to 2.20 Å, the single largest improvement in
the method.

Against the RANSAC it replaces, on PINDER test (n = 1710, identical patches):
median patch RMSD **1.26 Å vs 1.46 Å**, sub-2 Å 66.8% vs 60.9%, **11.2 s vs
107.5 s** per pair. Its mean is worse (5.27 vs 4.83) — better typical case, heavier
tail.

**Selection** (`scorenet/`) — each candidate becomes a two-patch graph (mesh edges
plus bidirectional cross edges, SE(3)-invariant edge features), and the candidates
of one case are refined against each other by a set Transformer before being
scored. Heads: within-case ranking, absolute quality, and abstain.

## Results — DB5 unbound, 220 complexes

CA-level metrics, mean / median. Top-K is the best candidate, by the metric named,
among the K highest-scoring.

| selector | Top-1 ≥Acc | Top-5 | Top-10 | Top-1 Complex | Top-10 Complex |
|---|---|---|---|---|---|
| geometric heuristic | 1.4% | 5.0% | 7.3% | 18.42 / 17.44 | 12.16 / 12.28 |
| pair head only | 6.8% | 18.2% | 24.5% | 14.06 / 13.55 | 9.96 / 8.74 |
| scorenet v2 | 9.5% | 23.2% | 29.5% | 13.82 / 13.89 | 9.87 / 9.13 |
| scorenet v3 (+apo) | 8.6% | 20.5% | 28.2% | 14.05 / 14.01 | 8.98 / 7.78 |
| scorenet v4 | 8.2% | 23.2% | 30.0% | 13.72 / 13.84 | 9.21 / 8.10 |
| **v4 + symmetrised** | **10.5%** | 21.8% | 29.5% | 13.69 / 13.59 | 9.07 / 8.09 |
| **oracle over the pool** | **61.8%** | | | **4.73 / 4.04** | |

DB5 bound, same generator and checkpoint: oracle 68.7%, v2 27.6% Top-1 — roughly
2.5× the unbound numbers, and that gap is *not* explained by conformational change.

The honest summary: the selector recovers about a sixth of what its own pool
contains, and four training iterations moved that by ~1 pp. The one change that
clearly helped — inference-time symmetrisation — needs no training at all.

## Ruled out

Each of these was measured and did not work. They are recorded so they are not
retried.

- **More seeds.** 400 → 1600 lifts the oracle 61.8% → 68.2% (69 complexes better,
  none worse, p < 1e-4) and moves end-to-end by nothing — 6.8% Top-1 at every
  budget, verified with the network and with a hand-made cascade. Extra seeds add
  good candidates and hard negatives in the same proportion.
- **apo (unbound) training data.** Worse on both benchmarks. The premise was wrong:
  DB5 unbound deforms *less* than the apo training data (CA core RMSD median 0.77
  vs 1.08 Å) and deformation magnitude predicts nothing on DB5 (Top-1 r = −0.08,
  p = 0.25). CA RMSD measures the backbone; the pipeline runs on surfaces, which
  side chains dominate.
- **Shape complementarity as a global ranker or filter.** Strong conditionally
  (Cohen's d 1.90 against hard negatives once the region is fixed) and useless
  marginally — any two surfaces mate locally. It only helps re-ranking a shortlist
  of 10–20.
- **A relative-pose attention bias.** Top-10 candidates are 26.6 Å apart in median
  pairwise pose RMSD and only 4.2% are near-duplicates — nothing to resolve.
- **Patch de-duplication, pool-level ICP retuning, checkpoint mixing, the
  residue-level pair head as a feature** (`gpair`, d = −0.21), **`buried`**
  (identically 1.0).

## Caveats

`bidirg.generate_pool` returns a `best_rmsd` computed against ground truth. That is
scoring, not guidance — nothing upstream of it reads the answer. The oracle figures
above mean the best candidate present in the pool, which is never available at
inference.

Surface-vertex ("point-cloud") RMSD, which the pool generator reports, is 2–4×
harsher than Complex RMSD and is not comparable with published numbers. Use
`core/capri.py` for anything that leaves this directory.

For apo pools the ground truth is the *superposed apo* placement, not the holo
structure: a rigid pipeline can never reproduce more than that, so scoring against
the holo coordinates would charge the model for conformational change it cannot fix.
