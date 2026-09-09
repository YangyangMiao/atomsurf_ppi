# SC²-PCR docking pipeline

Second-generation surface-patch docking: the pair head ranks candidate patches,
SC²-PCR aligns them, and a learned selector ranks the resulting poses. It sits
alongside the original RANSAC pipeline (`run_db5.py`, `core/ransac.py`,
`core/docking.py`) rather than replacing it — both read the same HDF5 predictions.

## Layout

```
core/sc2_pcr.py      second-order spatial-compatibility registration
core/bidirg.py       bidirectional, pair-head-guided pool generation
core/apo_align.py    per-pair apo → holo superposition
core/metrics_ca.py   CA-level Complex / Interface RMSD, DockQ, CAPRI
scorenet/model.py    PoseSelector — candidate encoder + candidate-set Transformer
scorenet/features.py candidate → graph tensors
scorenet/train.py    listwise training, model selection on end-to-end Top-1
scorenet/evaluate.py DB5 evaluation
pools/compact.py     pickled pools → memory-mapped arrays
pools/mine_positives.py  ground-truth-anchored positives for pools that have none
run_db5_sc2.py       the DB5 driver
paths.py             every filesystem location, overridable by environment variable
```

Set three environment variables and the code runs off this machine:

```bash
export ATOMSURF_DATA_ROOT=/your/scratch/run     # predictions, pools, weights
export PINDER_ROOT=/your/pinderdata             # surfaces_0.1, rgraph, protT5
export DB5_STRUCTURES=/your/benchmark5.5/structures
```

## Pipeline

**Input** — one HDF5 group per protein pair from `predict_pair.py`: surface mesh,
128-d `emb` and `inv_emb` per vertex, `site_pred`, and the N_A × N_B pair-head
matrix. `emb`/`inv_emb` are a complementarity pair — a vertex on A is matched
against the *inverse* embedding on B, so the descriptor encodes what would fit
rather than what is there.

**Patch selection** (`core/bidirg.py`) — per-vertex evidence fuses the pair
matrix's top-5000 marginals with the site head's log-odds. The fixed side takes
~900 vertices (pair ∩ site); the moving side takes 400 seeds, each grown to a
geodesic ball of radius 15 Å. Per patch, the pair matrix is used again as a
*pairing* signal: the top-2000 entries of its block nominate the fixed-side
vertices this patch is predicted to contact. Both directions are run, because
which protein is called A is bookkeeping.

**Alignment** (`core/sc2_pcr.py`) — putative correspondences from descriptor
cosine (`topk=3`), normal-consistency pruning, second-order compatibility with
spectral seeding, two-stage consensus, weighted Kabsch, then point-to-plane ICP
at 2 Å. Verification is by **geometric fitness, not correspondence count**: the
putative set here is ~98% wrong, which makes the paper's counting score nearly
uninformative — switching moved the median from 2.97 Å to 2.20 Å, the single
largest improvement in the method.

Against the RANSAC it replaces, on PINDER test (n = 1710, identical patches):
median patch RMSD **1.26 Å vs 1.46 Å**, sub-2 Å 66.8% vs 60.9%, **11.2 s vs
107.5 s** per pair. Its mean is worse (5.27 vs 4.83) — better typical case,
heavier tail.

**Selection** (`scorenet/`) — each candidate becomes a two-patch graph (mesh
edges plus bidirectional cross edges, SE(3)-invariant edge features), and the
candidates of one case are refined against each other by a set Transformer before
being scored. Heads: within-case ranking, absolute quality, and abstain.

## Results — DB5 unbound, 220 complexes

CA-level metrics. Top-K is the best candidate, by the metric named, among the K
highest-scoring.

| selector | Top-1 ≥Acc | Top-5 | Top-10 | Top-1 Complex | Top-10 Complex |
|---|---|---|---|---|---|
| geometric heuristic | 1.4% | 5.0% | 7.3% | 18.42 / 17.44 | 12.16 / 12.28 |
| pair head only | 6.8% | 18.2% | 24.5% | 14.06 / 13.55 | 9.96 / 8.74 |
| scorenet v2 | 9.5% | 23.2% | 29.5% | 13.82 / 13.89 | 9.87 / 9.13 |
| scorenet v4 | 8.2% | 23.2% | 30.0% | 13.72 / 13.84 | 9.21 / 8.10 |
| **v4 + symmetrised** | **10.5%** | 21.8% | 29.5% | 13.69 / 13.59 | 9.07 / 8.09 |
| **oracle over the pool** | **61.8%** | | | **4.73 / 4.04** | |

DB5 bound, same generator and checkpoint: oracle 68.7%, scorenet v2 27.6% Top-1.

Cost: ~90 s per pair for 400 seeds; 220 complexes in 25 min on 14 workers.

## What has been ruled out

Each of these was measured and did not work. They are recorded so they are not
retried.

- **More seeds.** 400 → 1600 lifts the oracle 61.8% → 68.2% (69 complexes better,
  none worse, p < 1e-4) and moves end-to-end by nothing — 6.8% Top-1 at every
  budget. Extra seeds add good candidates and hard negatives in the same
  proportion.
- **apo (unbound) training data.** Worse on both benchmarks. The premise was
  wrong: DB5 unbound deforms *less* than the apo training data (CA core RMSD
  median 0.77 vs 1.08 Å) and deformation magnitude predicts nothing on DB5
  (Top-1 r = −0.08, p = 0.25). CA RMSD measures the backbone; the pipeline runs
  on surfaces, which side chains dominate.
- **Shape complementarity as a global ranker or filter.** Strong conditionally
  (Cohen's d 1.90 against hard negatives once the region is fixed) and useless
  marginally — any two surfaces mate locally. It only helps re-ranking a
  shortlist of 10–20.
- **Patch de-duplication, pool-level ICP retuning, a relative-pose attention
  bias, the residue-level pair head as a feature.**

## Caveats

`bidirg.generate_pool` returns a `best_rmsd` computed against ground truth. That
is scoring, not guidance — nothing upstream of it reads the answer. The oracle
figures above mean the best candidate present in the pool, which is never
available at inference.

The A/B symmetrisation in the results table is applied at inference only: a
candidate's score is averaged with that of its role-swapped copy. Without it the
scorer disagrees with itself by as much as the whole within-case score spread.
