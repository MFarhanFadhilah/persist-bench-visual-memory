"""E2-G2 (PREREG.md), step 1: validate Guangzhao's case folders and write g2_manifest.csv. No score is read.

For every case folder under --root (a folder holding an input video), one row per generated clip: uid, subset,
model, every file found (by g2_common.ROLE_PATTERNS), frame counts, resolution and fps of the three videos, camera
lengths, masks, the visibility file, the number of hidden model frames (PersistBench: label < 0.3), and the problems
found. `ok` is True when nothing required is missing and the frames can be aligned to 81 model frames:
  - generated clip: 81 frames, or as many as the input video;
  - input and reference videos: the same count, equal to both camera lengths (sampled to 81 by PersistBench's rule);
  - a visibility file (case folder, or $E3M_RESULTS/p4/visibility/<subset>/<uid>/) with that many frames.
Videos are read in full (frame count from the decoded frames, not the header).

    python notebooks/hans_e2/scripts/g2_ingest.py --root <Guangzhao's folder>     # -> $E3M_RESULTS/hans_e2/g2/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g2_common as g2  # noqa: E402

VIDEOS = ("input_video", "reference_video", "generated_video")


def video_info(path: Path) -> dict:
    frames, fps = g2.read_video(path)
    return {"frames": int(len(frames)), "h": int(frames.shape[1]), "w": int(frames.shape[2]), "fps": round(fps, 3)}


def check_item(item: g2.Item, case_problems: list[str], vis_root: Path | None) -> dict:
    row = {"item_id": item.item_id, "case_dir": str(item.case_dir), "uid": item.uid, "subset": item.subset,
           "model": item.model}
    problems = list(case_problems)
    for role in g2.ROLE_PATTERNS:
        row[f"file_{role}"] = str(item.files[role].relative_to(item.case_dir)) if role in item.files else ""
    info = {}
    for role in VIDEOS:
        if role not in item.files:
            continue
        try:
            info[role] = video_info(item.files[role])
            for k, v in info[role].items():
                row[f"{role.removesuffix('_video')}_{k}"] = v
        except Exception as e:                       # unreadable video: report, keep going
            problems.append(f"{role} unreadable: {type(e).__name__}: {e}")
    n_cam = {}
    for role in ("input_camera", "target_camera"):
        if role in item.files:
            try:
                poses, K = g2.load_poses(item.files[role])
                n_cam[role] = len(poses)
                row[f"{role}_frames"] = len(poses)
                row[f"{role}_has_K"] = K is not None
            except Exception as e:
                problems.append(f"{role} unreadable: {type(e).__name__}: {e}")
    for role in ("input_masks", "reference_masks"):
        if role in item.files:
            try:
                row[f"{role}_frames"] = int(len(g2.load_masks(item.files[role])))
            except Exception as e:
                problems.append(f"{role} unreadable: {type(e).__name__}: {e}")
    vis, vis_src = g2.visibility_for(item, vis_root)
    row["visibility_source"] = vis_src
    n_in = info.get("input_video", {}).get("frames")
    n_ref = info.get("reference_video", {}).get("frames")
    n_gen = info.get("generated_video", {}).get("frames")
    if n_in is not None and n_ref is not None and n_in != n_ref:
        problems.append(f"input {n_in} vs reference {n_ref} frames")
    for role, n in n_cam.items():
        if n_in is not None and n != n_in:
            problems.append(f"{role} has {n} poses, input video {n_in} frames")
    if n_gen is not None and n_gen not in (g2.N_MODEL, n_in):
        problems.append(f"generated clip has {n_gen} frames (needs {g2.N_MODEL} or the input's {n_in})")
    if vis is None:
        problems.append("no visibility file (needed for the hidden frames)")
    else:
        row["visibility_frames"] = int(len(vis))
        if n_in is not None and len(vis) != n_in:
            problems.append(f"visibility has {len(vis)} frames, input video {n_in}")
        else:
            row["n_hidden_model_frames"] = int(len(g2.hidden_model_frames(vis)))
            if row["n_hidden_model_frames"] == 0:
                problems.append("no hidden frame (no model frame with label < 0.3)")
    for role in ("input_masks", "reference_masks"):
        if row.get(f"{role}_frames") not in (None, n_in):
            problems.append(f"{role} has {row[f'{role}_frames']} frames, input video {n_in}")
    if not item.uid:
        problems.append("no case uid (case.json 'uid' or the folder name): Phase 4 features unavailable")
    row["problems"] = "; ".join(problems)
    hard = [p for p in problems if not p.startswith("no case uid")]
    row["ok"] = not hard
    return row


def ingest(root: Path, vis_root: Path | None) -> pd.DataFrame:
    rows = []
    for d in g2.case_dirs(root):
        items, problems = g2.items_in(d)
        if not items:                                 # no generated clip: one row that says so
            rows.append({"item_id": f"{d.name}::", "case_dir": str(d), "uid": "", "ok": False,
                         "problems": "; ".join(problems)})
            continue
        rows += [check_item(it, problems, vis_root) for it in items]
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="Guangzhao's folder of cases")
    ap.add_argument("--visibility", type=Path, default=g2.default_vis_root(),
                    help="official visibility root (<subset>/<uid>/visibility_dict.npy)")
    ap.add_argument("--out", type=Path, default=None, help="default: $E3M_RESULTS/hans_e2/g2/g2_manifest.csv")
    a = ap.parse_args(argv)
    out = a.out or g2.work_dir() / "g2_manifest.csv"
    t = ingest(a.root, a.visibility)
    if t.empty:
        print(f"no case folder under {a.root} (a folder holding one of: {g2.ROLE_PATTERNS['input_video']})")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    print(f"{len(t)} items in {t.case_dir.nunique()} case folders: {int(t.ok.sum())} ok, {int((~t.ok).sum())} not ok")
    for _, r in t[t.problems.fillna("") != ""].iterrows():
        print(f"  {'OK ' if r.ok else 'BAD'} {r.item_id}: {r.problems}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
