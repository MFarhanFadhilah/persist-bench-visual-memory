"""Metrics file schema (playbook §8): Guangzhao's per-case CSV columns plus
experiment, condition and scorer tier, so our rows join directly to his.

Tier A (local SAM2 + DINOv2 + small VLM) is not implemented yet; this module
only fixes the row format so every scorer writes the same thing. One JSON
file per scored clip: /workspace/outputs/<exp>/<cond>/<uid>_s<seed>/metrics_<tier>.json
"""
from __future__ import annotations

# TODO: copy the exact header of Guangzhao's CSV here (24,000-row file).
GUANGZHAO_COLUMNS: list[str] = []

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
