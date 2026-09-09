"""Every filesystem location the SC^2-PCR pipeline needs, in one place.

Each is read from an environment variable with the author's cluster layout as the
fallback, so the code runs elsewhere by exporting a handful of variables rather
than by editing sources. Nothing here is imported at module scope by the core
algorithms -- only by the runners and the data tooling -- so `core/` stays
path-free and unit-testable.

    export ATOMSURF_DATA_ROOT=/your/scratch/run      # pools, predictions, weights
    export PINDER_ROOT=/your/pinderdata              # surfaces_0.1, rgraph, protT5
    export DB5_STRUCTURES=/your/benchmark5.5/structures
"""

import os

# --- run artefacts: predictions, candidate pools, model weights -------------
DATA_ROOT = os.environ.get('ATOMSURF_DATA_ROOT', '/scratch/ymiao/scorenet_t5')

PAIRPRED_DIR = os.path.join(DATA_ROOT, 'pairpred')
POOL_DIR = os.path.join(DATA_ROOT, 'pools')
COMPACT_DIR = os.path.join(POOL_DIR, 'compact')          # holo, memory-mapped
COMPACT_APO_DIR = os.path.join(POOL_DIR, 'compact_apo')  # apo-holo, memory-mapped
CHECKPOINT_DIR = os.path.join(DATA_ROOT, 'scorenet')

PAIR_H5 = {
    'holo': os.path.join(PAIRPRED_DIR, 'pinder', 'all.h5'),
    'apo': os.path.join(PAIRPRED_DIR, 'apo', 'all.h5'),
}
DB5_PAIR_H5 = os.path.join(PAIRPRED_DIR, 'db5', 'db5_pair_pred_t5.h5')

# --- preprocessed structural data (checkpoint-independent) ------------------
PINDER_ROOT = os.environ.get('PINDER_ROOT', '/work/lpdi/users/ymiao/code/pinderdata')
HOLO_RGRAPH = os.path.join(PINDER_ROOT, 'rgraph')
APO_RGRAPH = os.path.join(PINDER_ROOT, 'apo_process', 'rgraph')

# --- DB5 reference structures, for the CA-level metrics ---------------------
DB5_STRUCTURES = os.environ.get(
    'DB5_STRUCTURES', '/work/lpdi/users/ymiao/code/DB5data/benchmark5.5/structures')

# --- the external atomsurf checkout, needed only to unpickle ResidueGraph ---
ATOMSURF_SRC = os.environ.get(
    'ATOMSURF_SRC', '/work/lpdi/users/ymiao/code/newcode_0923/atomsurf')
