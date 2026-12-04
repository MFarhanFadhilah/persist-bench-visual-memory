"""Locations for this experiment's scripts: the shared experiments/vmem_paths.py (see there for the variables)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # experiments/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))  # helpers used by several folders
from vmem_paths import ANALYSIS, FIGURES, MASKS, MEDIA, OUT, REPO, RESULTS, SITE  # noqa: E402, F401
