"""Where the analysis scripts under experiments/ find things. Every location comes from the environment, so the
scripts run on any machine (AGENTS.md rule 7), and nothing they read or write lives in git (rule 8).

    E3M_RESULTS      the results folder: outputs/ (the clips, as copied from the bucket), analysis/, figures/,
                     output_masks/, site/. Default: ./e3m_results
    E3M_MEDIA        prepared case media, <subset>/<uid>/{source.mp4, ...} (vmem.data.prepare). Default: $E3M_RESULTS/media
    SAM2_CHECKPOINT  the SAM2.1 checkpoint, for the tracking scripts

Importing this module also puts the repository on sys.path, so the scripts can import vmem. Each experiment's
scripts/ folder carries a one-line `_paths.py` shim that re-exports these names.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RESULTS = Path(os.environ.get("E3M_RESULTS", "e3m_results")).expanduser()
MEDIA = Path(os.environ.get("E3M_MEDIA", str(RESULTS / "media"))).expanduser()
OUT = RESULTS / "outputs" / "E3M" / "baseline"
ANALYSIS = RESULTS / "analysis"
FIGURES = RESULTS / "figures"
MASKS = RESULTS / "output_masks"
SITE = RESULTS / "site"
