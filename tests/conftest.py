"""
Test setup for the package of this checkout in a serial test process.
"""

import os
import sys
from pathlib import Path

# Import the package from src of this checkout
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Plots without a display and no __pycache__ in the tree
os.environ.setdefault("MPLBACKEND", "Agg")
sys.dont_write_bytecode = True

# Hide mpi4py unless pytest runs under an MPI launcher
_LAUNCHER_VARIABLES = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK", "MV2_COMM_WORLD_SIZE")
if not any(name in os.environ for name in _LAUNCHER_VARIABLES):
    sys.modules.setdefault("mpi4py", None)
    import helpers

    # Scheduler task variables would ask for MPI in the test process
    for name in ("SLURM_PROCID", "SLURM_NTASKS"):
        if name in os.environ:
            helpers.SCHEDULER_ENVIRONMENT[name] = os.environ.pop(name)
