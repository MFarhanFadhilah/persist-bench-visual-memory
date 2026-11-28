"""E2-G2 (PREREG.md), step 2: Phase 4's camera measures and buckets per item -> g2_features.csv. No score is read.

No labeller sees this table (it lives next to the key, under $E3M_RESULTS/hans_e2/g2/).

Per item, from Phase 4's code and tables (hans_e1, loaded read-only through e1.py):
  - archive uid in hans_e1/p4/analysis/distance_limit_cases.csv: Phase 4's own values (source "phase4"), and
    depth0 / reliable from hans_e1/p4/analysis/object_depth.csv;
  - otherwise: case_geometry.geometry on the case folder's cameras and reference masks, on 81 model frames, with
    Phase 4's trailing hidden window (frames after the last label >= 0.3; vmem.data.matching.case_features) for
    M(15) (source "computed"); no depth0 (Phase 4's triangulation needs its full reliability run).
Columns: path, net_forward, dir_primary, max_target_turn_deg, offcentre0_deg, M_15_deg, depth0, depth0_reliable,
has_long_displacement (path > 10), has_drastic_rotation (max_target_turn_deg > 30), abs_log_depth_minus_log15.

Optional, descriptive (E2-G2 amendment of 28 Nov 2026, third): the OUTPUT object's centre. With --track-checkpoint,
SAM2 (hans_e1 tower.track, unchanged) tracks the object through the GENERATED clip, prompted on its frame 0 with the
INPUT frame-0 mask (cover-resized and centre-cropped to the clip, as ReCamMaster crops its input; the generated
frame 0 copies the input). Per frame: the off-centre angle of the tracked mask's centroid ray from the optical axis
(K = tower.generated_intrinsic). Columns: out_offcentre0_deg, out_offcentre_hidden_deg (mean over PersistBench's
hidden frames with a track), out_present_hidden (share of hidden frames with a track of >= 200 px at 832x480,
scaled by frame area). Analysis only:
nothing here feeds generation.

    python notebooks/hans_e2/scripts/g2_features.py          # reads $E3M_RESULTS/hans_e2/g2/g2_manifest.csv
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import g2_common as g2  # noqa: E402
from e1 import HANS_E1, load  # noqa: E402

P4 = HANS_E1 / "p4" / "analysis"
LONG_PATH = 10.0                                    # has_long_displacement: path > 10 (Phase 4, registered)
DRASTIC_TURN = 30.0                                 # has_drastic_rotation: max_target_turn_deg > 30
D_ASSUMED = 15.0
GEOM_COLS = ["path", "net_forward", "dir_primary", "max_target_turn_deg", "offcentre0_deg", "M_15_deg"]


def phase4_tables(p4: Path = P4) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = pd.read_csv(p4 / "distance_limit_cases.csv", usecols=["subset", "uid", "hidden_frames", *GEOM_COLS])
    d = pd.read_csv(p4 / "object_depth.csv", usecols=["subset", "uid", "depth0", "reliable"])
    return g, d


def computed(item_files: dict, vis: np.ndarray) -> dict:
    """Phase 4's geometry from a case folder (cameras, reference masks), Phase 4's trailing hidden window."""
    cg = load("p4/scripts/case_geometry.py")
    from vmem.data.matching import case_features
    cin, K_in = g2.load_poses(item_files["input_camera"])
    cref, K_ref = g2.load_poses(item_files["target_camera"])
    K = K_ref if K_ref is not None else K_in
    if "reference_masks" not in item_files or K is None:
        raise ValueError("reference masks and intrinsics are needed for offcentre0 and M(15)")
    m_ref = g2.load_masks(item_files["reference_masks"])
    m_in = g2.load_masks(item_files["input_masks"]) if "input_masks" in item_files else m_ref
    feats = case_features(m_in, cin, cref, official=vis)
    a, b = (int(x) for x in feats["hidden_frames"].split("-")) if feats["hidden_frames"] else (0, -1)
    idx = g2.model_indices(len(cin))
    geo = cg.geometry(cin[idx], cref[idx], m_ref[idx], K, np.arange(a, b + 1))
    return {**{c: geo[c] for c in GEOM_COLS}, "hidden_frames_phase4": feats["hidden_frames"]}


def output_centre(item_files: dict, vis: np.ndarray, tracker) -> dict:
    """The generated object's off-centre angle per frame from a SAM2 track (tracker(frames, prompt) -> masks)."""
    tower = load("tower.py")
    from vmem.data.tokens import crop_resize_mask
    frames = g2.read_video(item_files["generated_video"])[0]
    if len(frames) != g2.N_MODEL:
        frames = frames[g2.model_indices(len(frames))]
    h, w = frames.shape[1:3]
    m_in = g2.load_masks(item_files["input_masks"])
    prompt = crop_resize_mask(m_in[:1], h, w)[0]
    _, K_in = g2.load_poses(item_files["input_camera"])
    _, K_ref = g2.load_poses(item_files["target_camera"])
    K = K_in if K_in is not None else K_ref
    if K is None:
        raise ValueError("no intrinsics in the case's camera files")
    src_wh = (m_in.shape[2], m_in.shape[1])
    k_gen = tower.generated_intrinsic(K, src_wh, (w, h))
    kinv = np.linalg.inv(k_gen)
    masks = tracker(list(frames), prompt)
    min_px = tower.MIN_PIXELS * (h * w) / (tower.GEN_H * tower.GEN_W)   # tower's 200 px at 832x480, by area
    ang = np.full(len(masks), np.nan)
    for k, m in enumerate(masks):
        if m.sum() >= min_px:
            v, u = np.nonzero(m)
            r = kinv @ np.array([u.mean(), v.mean(), 1.0])
            ang[k] = float(np.degrees(np.arccos(r[2] / np.linalg.norm(r))))
    hid = g2.hidden_model_frames(vis)
    hid = hid[hid < len(ang)]
    return {"out_offcentre0_deg": ang[0],
            "out_offcentre_hidden_deg": float(np.nanmean(ang[hid])) if np.isfinite(ang[hid]).any() else np.nan,
            "out_present_hidden": float(np.isfinite(ang[hid]).mean()) if len(hid) else np.nan}


def sam2_tracker(checkpoint: Path, device: str):
    tower = load("tower.py")
    return lambda frames, prompt: tower.track(frames, prompt, str(checkpoint), device)


def buckets(row: dict) -> dict:
    path, turn, z = row.get("path"), row.get("max_target_turn_deg"), row.get("depth0")
    ok_z = z is not None and np.isfinite(z) and z > 0 and bool(row.get("depth0_reliable"))
    return {"has_long_displacement": bool(path > LONG_PATH) if path is not None and np.isfinite(path) else None,
            "has_drastic_rotation": bool(turn > DRASTIC_TURN) if turn is not None and np.isfinite(turn) else None,
            "abs_log_depth_minus_log15": abs(math.log(z) - math.log(D_ASSUMED)) if ok_z else np.nan}


def features(manifest: pd.DataFrame, vis_root: Path | None, p4: Path = P4, tracker=None) -> pd.DataFrame:
    g, d = phase4_tables(p4)
    g = g.set_index("uid")
    d = d.set_index("uid")
    rows = []
    for _, m in manifest[manifest.ok.astype(str).str.lower() == "true"].iterrows():
        row = {"item_id": m.item_id, "uid": m.uid, "subset": m.subset}
        try:
            if m.uid and m.uid in g.index:
                row.update({c: g.loc[m.uid, c] for c in GEOM_COLS}, source="phase4",
                           hidden_frames_phase4=g.loc[m.uid, "hidden_frames"])
                if m.uid in d.index:
                    row["depth0"] = float(d.loc[m.uid, "depth0"])
                    row["depth0_reliable"] = bool(d.loc[m.uid, "reliable"])
            else:
                items, _ = g2.items_in(Path(m.case_dir))
                it = next(i for i in items if i.item_id == m.item_id)
                vis, _ = g2.visibility_for(it, vis_root)
                row.update(computed(it.files, vis), source="computed")
            row.setdefault("depth0", np.nan)
            row.setdefault("depth0_reliable", False)
            row.update(buckets(row))
            row["error"] = ""
            if tracker is not None:
                items, _ = g2.items_in(Path(m.case_dir))
                it = next(i for i in items if i.item_id == m.item_id)
                vis, _ = g2.visibility_for(it, vis_root)
                try:
                    row.update(output_centre(it.files, vis, tracker))
                except Exception as e:               # the camera features stay; the track is reported missing
                    row["track_error"] = f"{type(e).__name__}: {e}"
        except Exception as e:                       # report and carry on
            row["error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=None, help="default: $E3M_RESULTS/hans_e2/g2/g2_manifest.csv")
    ap.add_argument("--visibility", type=Path, default=g2.default_vis_root())
    ap.add_argument("--out", type=Path, default=None, help="default: next to the manifest, g2_features.csv")
    ap.add_argument("--track-checkpoint", type=Path, default=None,
                    help="SAM2.1 hiera-small checkpoint: also track the output object's centre (descriptive)")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    man_path = a.manifest or g2.work_dir() / "g2_manifest.csv"
    tracker = sam2_tracker(a.track_checkpoint, a.device) if a.track_checkpoint else None
    t = features(pd.read_csv(man_path, keep_default_na=False), a.visibility, tracker=tracker)
    out = a.out or man_path.with_name("g2_features.csv")
    t.to_csv(out, index=False)
    print(f"{len(t)} items: {int((t.error == '').sum())} with features "
          f"({int((t.get('source') == 'phase4').sum())} from Phase 4's tables), {int((t.error != '').sum())} errors")
    for _, r in t[t.error != ""].iterrows():
        print(f"  ERROR {r.item_id}: {r.error}")
    print(f"wrote {out} (not for labellers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
