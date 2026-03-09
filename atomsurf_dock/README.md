# atomsurf_dock

Surface-based protein-protein docking benchmark using learned surface embeddings.

## Overview

Given two protein surface embeddings (stored in HDF5), the docking pipeline:

1. Randomly perturbs the ligand surface (rigid rotation + translation)
2. Selects candidate interface patches on the ligand surface using site predictions
3. Aligns each candidate patch onto the receptor surface using RANSAC feature matching + ICP refinement
4. Measures RMSD between the recovered pose and the true pose

A low RMSD means the surface features successfully recovered the original docking geometry.

## Directory structure

```
atomsurf_dock/
├── core/
│   ├── geometry.py         # Geodesic neighbor computation
│   ├── ransac.py           # RANSAC + ICP surface alignment
│   ├── patch_selection.py  # Patch selection (surface or residue-graph)
│   ├── docking.py          # Single-loop and double-loop docking
│   ├── af_align.py         # AlphaFold → holo PDB superimposition
│   └── metrics.py          # RMSD statistics and JSON helpers
├── run_pinder_holo.py      # Pinder holo (bound) benchmark
├── run_pinder_apo.py       # Pinder apo (unbound, superimposed) benchmark
├── run_pinder_af.py        # Pinder AlphaFold benchmark
└── run_db5.py              # DB5 bound + unbound benchmark
```

## HDF5 format

All benchmarks expect embeddings stored as:

```
embedding/
  surface/
    {key}/
      verts      (N, 3)   surface vertex coordinates
      faces      (F, 3)   triangle faces
      vnormals   (N, 3)   vertex normals
      inv_emb    (N, D)   ligand-side surface features
      emb        (N, D)   receptor-side surface features
      site_pred  (N,)     raw site prediction logits (pre-sigmoid)
  graph/                  [only needed for AF benchmark]
    {key}/
      site_pred  (R,)     residue-level site prediction logits
      node_pos   (R, 3)   residue CA coordinates
```

## Benchmark modes

| Script | Structures | Patch selection | Loop mode |
|--------|-----------|----------------|-----------|
| `run_pinder_holo.py` | Pinder holo (bound) | Surface `site_pred` top-K | Single (GT receptor interface) |
| `run_pinder_apo.py` | Pinder apo (superimposed) | Surface `site_pred` top-K | Single (GT receptor interface) |
| `run_pinder_af.py` | AlphaFold predicted | Residue-graph `site_pred` | Double (predicted both sides) |
| `run_db5.py` | DB5 bound + unbound | Surface `site_pred` top-K | Single (GT receptor interface) |

## Usage

Run from the `atomsurf_dock/` directory.

### Pinder holo

```bash
python run_pinder_holo.py \
    --hdf5    /path/to/embeddings.h5 \
    --index   /path/to/pinder_index.parquet \
    --output  ./results/pinder_holo \
    --n_cores 40 \
    --n_iter  1 \
    --n_patches 100
```

### Pinder apo

```bash
python run_pinder_apo.py \
    --hdf5   /path/to/embeddings.h5 \
    --csv    /path/to/superimposition_results.csv \
    --output ./results/pinder_apo \
    --n_cores 40
```

The CSV must have columns: `pdb_id, new_id, output_R, output_L, rmsd_R, rmsd_L, success_R, success_L`.

### Pinder AlphaFold

```bash
python run_pinder_af.py \
    --hdf5      /path/to/embeddings.h5 \
    --index     /path/to/pinder_index.parquet \
    --holo_pdbs /path/to/holo_pdbs/ \
    --af_pdbs   /path/to/af_pdbs/ \
    --output    ./results/pinder_af \
    --n_cores   20 \
    --n_patches 20 \
    --site_threshold 0.5
```

### DB5

```bash
python run_db5.py \
    --hdf5   /path/to/db5_embeddings.h5 \
    --output ./results/db5 \
    --n_cores 40 \
    --n_iter  10
```

## Output

Each benchmark writes to `--output`:

| File | Contents |
|------|----------|
| `{pair_id}.pkl` | Full result dict per case (RMSD list, detail data, timing) |
| `results_{timestamp}.csv` | Per-case summary table |
| `best_rmsd_{timestamp}.npy` | Array of best RMSDs (one per case) |
| `summary_{timestamp}.json` | Aggregate statistics and config |
| `rmsd_{timestamp}.png` | RMSD histogram plot |

## Dependencies

- numpy, scipy, pandas
- torch, torch-geometric
- open3d
- pyquaternion
- scikit-learn
- h5py
- biotite (AlphaFold benchmark only)
- matplotlib
