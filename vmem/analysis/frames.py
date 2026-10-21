"""Per-frame PSNR and SSIM between two videos of the same shape.

Whole-frame proxies, not object-centric memory metrics: they say how far one run's output moved
from another's, which is Stable Flow's criterion for a vital layer (``docs/ablation_plan.md``
section 5.2). The memory question needs PersistBench's metrics (:mod:`vmem.metrics`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def frame_scores(generated: np.ndarray, reference: np.ndarray) -> pd.DataFrame:
    """One row per frame with ``psnr`` and ``ssim``. Both arrays are uint8 RGB [T, H, W, 3]."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    if generated.shape != reference.shape:
        raise ValueError(f"shape mismatch: generated {generated.shape} vs reference {reference.shape}")
    rows = []
    for index, (a, b) in enumerate(zip(generated, reference, strict=True)):
        rows.append({
            "frame": index,
            "psnr": float(peak_signal_noise_ratio(b, a, data_range=255)),
            "ssim": float(structural_similarity(b, a, channel_axis=-1, data_range=255)),
        })
    return pd.DataFrame(rows, columns=["frame", "psnr", "ssim"])
