"""Metrics file schema (playbook §8): Guangzhao's per-case CSV columns plus
experiment, condition and scorer tier, so our rows join directly to his.

Tier A (local SAM2 + DINOv2 + small VLM) is not implemented yet; this module
only fixes the row format so every scorer writes the same thing. One JSON
file per scored clip: /workspace/outputs/<exp>/<cond>/<uid>_s<seed>/metrics_<tier>.json
"""
from __future__ import annotations

# Exact header of Guangzhao's per-case CSV (24,000 rows = 12 models x 2,000 cases;
# judge Qwen/Qwen3.8-27B). Checked 16 Oct. Rows are keyed by (subset, uid):
# 5 uids appear in both subsets.
GUANGZHAO_COLUMNS: list[str] = [
    "subset", "method", "model", "uid", "judge",
    "object_permanence_visible", "object_permanence_invisible",
    "motion_continuity_visible", "motion_continuity_invisible",
    "appearance_preservation_visible", "appearance_preservation_invisible",
]

OUR_COLUMNS = ["run_id", "experiment", "condition", "seed", "scorer_tier", "scorer_version"]

TIERS = ("A", "B", "sam2_only")


def metric_row(run_id: str, experiment: str, condition: str, seed: int, tier: str,
               scorer_version: str, values: dict) -> dict:
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    unknown = set(values) - set(GUANGZHAO_COLUMNS) if GUANGZHAO_COLUMNS else set()
    if unknown:
        raise ValueError(f"columns not in Guangzhao's schema: {sorted(unknown)}")
    return {"run_id": run_id, "experiment": experiment, "condition": condition, "seed": seed,
            "scorer_tier": tier, "scorer_version": scorer_version, **values}
