"""Visibility, matching variables and difficulty-matched E3 pairs (playbook §5 E3, §10).

Frame units: everything here is on ReCamMaster's 81 frames ("model frames"). Each case
(60-151 frames) is resampled with rounded linspace indices, which is what PersistBench
does for fixed-length models (paper Sec. F), so our frame numbers line up with the
scorer's. `model_indices` is the one place that mapping is defined.

Per case:
  hidden_frames        the memory window PersistBench scores: model frames after the last frame
                       whose official view_0_visibility is >= 0.3 (vmem.data.visibility).
                       Falls back to out_of_view_frames only if no official labels are given
                       (visibility_source says which).
  out_of_view_frames   frames after the last frame with any object pixels in the input mask:
                       when the model can no longer see the object. Starts 0-38 frames
                       earlier than hidden_frames across the 34 Dev and Test cases (median 8),
                       because the official labels call the end of the camera's turn
                       "transition" even after the object has left the frame.
  visibility_runs      per model frame, from the masks: "V" visible (input mask at >= 50% of its peak area),
                       "I" hidden (input mask empty), "A" in between (object leaving the view).
                       PersistBench scores visible (>0.7) and invisible (<0.3) frames and skips
                       the transition, so A frames belong to neither.
  frames_after_exit    length of hidden_frames (model frames); the E3 matching variable
  turn_away_max_deg    max angle between the input and reference camera axes inside the
                       window. The reference camera keeps the object in view, so this is how
                       far the input camera has turned away from the object.
  reenters             True if any object pixels come back after the object was first fully
                       hidden. On the 34 Dev/Test cases (17 Oct) this is a brief partial
                       flicker at the frame edge in 3 cases; out_of_view_frames starts after it,
                       and the official labels count those frames as transition.
  visible_in_crop_frac fraction of the visible frames where the object is still inside the
                       480x832 centre crop ReCamMaster actually sees (informational; the
                       benchmark's visibility uses the full 1024x768 frame).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

MODEL_FRAMES = 81
VISIBLE_FRACTION = 0.5


def model_indices(n_frames: int, n_model: int = MODEL_FRAMES) -> np.ndarray:
    return np.round(np.linspace(0, n_frames - 1, n_model)).astype(int)


def visibility(input_masks: np.ndarray) -> np.ndarray:
    """Per-frame "V" / "A" / "I" from (T, H, W) bool input masks."""
    area = input_masks.reshape(len(input_masks), -1).sum(1)
    peak = area.max() if area.size else 0
    out = np.full(len(area), "A", dtype="<U1")
    out[area == 0] = "I"
    if peak > 0:
        out[area >= VISIBLE_FRACTION * peak] = "V"
    return out


def runs(states: np.ndarray) -> str:
    """Compact run-length text, e.g. "V 0-41, A 42-45, I 46-80"."""
    parts, start = [], 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[start]:
            parts.append(f"{states[start]} {start}-{i - 1}")
            start = i
    return ", ".join(parts)


def axis_angles_deg(c2w_a: np.ndarray, c2w_b: np.ndarray) -> np.ndarray:
    a, b = c2w_a[:, :3, 2], c2w_b[:, :3, 2]
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1.0, 1.0)))


def case_features(input_masks: np.ndarray, input_poses: np.ndarray, ref_poses: np.ndarray,
                  official: np.ndarray | None = None, crop: tuple[int, int] = (480, 832)) -> dict:
    """All inputs on the case's own frames; returns features on model frames.

    official: the case's view_0_visibility (vmem.data.visibility). When given, the memory
    window (hidden_frames, frames_after_exit, turn_away_max_deg) follows it, because that
    is where PersistBench scores invisible permanence. The mask-based window is always
    reported as out_of_view_frames.
    """
    from vmem.data.tokens import crop_resize_mask

    n = len(input_masks)
    if len(input_poses) != n or len(ref_poses) != n:
        raise ValueError(f"frame counts differ: masks {n}, poses {len(input_poses)}/{len(ref_poses)}")
    idx = model_indices(n)
    vis = visibility(input_masks)[idx]
    nonempty = input_masks[idx].reshape(len(idx), -1).any(1)
    # Out of view: every frame after the LAST frame with any object pixels, so the object
    # is fully out of the input view and stays out.
    out_of_view = np.zeros(len(idx), bool)
    if nonempty.any():
        out_of_view[np.flatnonzero(nonempty)[-1] + 1:] = True
    # Re-entry: some object pixels again after the object was first fully hidden.
    hidden = np.flatnonzero(~nonempty)
    reenters = bool(len(hidden) and nonempty[hidden[0]:].any())
    if official is not None:
        from vmem.data.visibility import INVISIBLE, VISIBLE
        off = np.asarray(official, dtype=float)
        if len(off) != n:
            raise ValueError(f"official visibility has {len(off)} frames, masks {n}")
        off = off[idx]
        # Scored memory window: after the last frame that is not "invisible" (< 0.3).
        window = np.zeros(len(idx), bool)
        not_hidden = np.flatnonzero(off >= INVISIBLE)
        window[(not_hidden[-1] + 1) if len(not_hidden) else 0:] = True
        official_runs = runs(np.where(off > VISIBLE, "V", np.where(off < INVISIBLE, "I", "A")))
        source = "official"
    else:
        window, official_runs, source = out_of_view, "", "masks"
    angles = axis_angles_deg(input_poses[idx], ref_poses[idx])
    in_crop = crop_resize_mask(input_masks[idx[vis == "V"]], *crop).reshape(int((vis == "V").sum()), -1).any(1)
    w, o = np.flatnonzero(window), np.flatnonzero(out_of_view)
    return {
        "n_frames": n,
        "visibility_source": source,
        "official_runs": official_runs,
        "visibility_runs": runs(vis),
        "hidden_frames": f"{w[0]}-{w[-1]}" if len(w) else "",
        "frames_after_exit": int(len(w)),
        "frames_hidden_total": int((vis == "I").sum()),
        "out_of_view_frames": f"{o[0]}-{o[-1]}" if len(o) else "",
        "frames_out_of_view": int(len(o)),
        "turn_away_max_deg": round(float(angles[window].max()), 2) if len(w) else np.nan,
        "turn_away_max_all_deg": round(float(angles.max()), 2),
        "reenters": reenters,
        "visible_in_crop_frac": round(float(in_crop.mean()), 3) if len(in_crop) else np.nan,
    }


def match_pairs(feat: pd.DataFrame, positives: list[str], fixed_neg: list[str],
                reserve_neg: list[str], per_subset: int = 3) -> pd.DataFrame:
    """Pick E3 negatives and pair them with positives, within each subset.

    Distance = |d frames_after_exit| / sd + |d turn_away_max_deg| / sd (sds over all rows of
    `feat`). The E0 negatives (`fixed_neg`) are always used; the remaining slots per subset are
    filled from `reserve_neg`; the assignment with the smallest total distance is found by
    brute force (at most C(6,3) x 3! options). Returns one row per pair with the residual
    differences the report must state.
    """
    f = feat.set_index("uid")
    sd_f = f["frames_after_exit"].std() or 1.0
    sd_a = f["turn_away_max_deg"].std() or 1.0

    def dist(p, n):
        return (abs(f.at[p, "frames_after_exit"] - f.at[n, "frames_after_exit"]) / sd_f
                + abs(f.at[p, "turn_away_max_deg"] - f.at[n, "turn_away_max_deg"]) / sd_a)

    out = []
    for sub in ("static", "dynamic"):
        pos = [u for u in positives if f.at[u, "subset"] == sub]
        fix = [u for u in fixed_neg if f.at[u, "subset"] == sub]
        res = sorted(u for u in reserve_neg if f.at[u, "subset"] == sub)
        if len(pos) != per_subset or len(fix) > per_subset:
            raise ValueError(f"{sub}: {len(pos)} positives, {len(fix)} fixed negatives")
        best = None
        for extra in itertools.combinations(res, per_subset - len(fix)):
            for perm in itertools.permutations(fix + list(extra)):
                cost = sum(dist(p, n) for p, n in zip(pos, perm))
                if best is None or cost < best[0] - 1e-12:
                    best = (cost, perm)
        for p, n in zip(pos, best[1]):
            out.append({
                "subset": sub, "positive": p, "negative": n,
                "negative_source": "E0" if n in fix else "reserve",
                "d_frames_after_exit": int(f.at[p, "frames_after_exit"] - f.at[n, "frames_after_exit"]),
                "d_turn_away_max_deg": round(float(f.at[p, "turn_away_max_deg"] - f.at[n, "turn_away_max_deg"]), 2),
                "distance": round(dist(p, n), 3),
            })
    return pd.DataFrame(out)
