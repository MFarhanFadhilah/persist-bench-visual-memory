"""Turn archive cases into the inputs vmem/data/inputs.py reads, and fill the case tables.
CPU only; run on a laptop, then copy the output folder to the RunPod volume. Owner: Hans.

    python -m vmem.data.prepare --archive ~/pb_archive/motion_persistence_v7_sampled_2k \\
        --visibility ~/pb_visibility --out ~/pb_prepared     # writes media + updates data/cases/*

    # a few cases from the second archive (PersistBench's own layout, which holds its own labels):
    python -m vmem.data.prepare --layout dataset --archive ~/pb_archive_v2/persistbench_data \\
        --visibility ~/pb_archive_v2/persistbench_data --out ~/pb_prepared --uids <uid> ...

Why a conversion is needed: inputs.py reads frames 0..80 of one mp4 and refuses shorter
videos, but archive cases have 60-151 frames. Each case is resampled to 81 frames with
PersistBench's rounded-linspace indices (vmem.data.matching.model_indices); the same
indices are applied to masks and cameras, so frame k means the same moment everywhere.
Short cases repeat a few frames (75 -> 81 repeats 6); long ones skip frames.

Per case, under <out>/<subset>/<uid>/ (all media stay on the volume, never in git):
    source.mp4           input view, 81 frames, 30 fps, H.264 CRF 0 (no extra quality loss)
    reference.mp4        reference view, same frames (for viewing and human labelling)
    target_c2w.npy       reference camera poses, (81, 4, 4), OpenCV camera-to-world
    input_c2w.npy        input camera poses, (81, 4, 4): the case table's camera_reference
    source_mask.npz      input-view object masks, (81, 768, 1024) bool, key "masks"
    reference_mask.npz   reference-view object masks, same shape
    visibility_dict.npy  the official labels, copied as is (source-frame numbering; for scoring)
    case.json            source frame indices, frame counts, visibility runs, intrinsics

Then, in data/cases/:
    dev.csv, test_candidates.csv   media columns filled (paths relative to paths.data_root),
                                   including camera_reference = input_c2w.npy
    matching_variables.csv         one row per prepared case (vmem.data.matching.case_features);
                                   hidden_frames follows the official labels, out_of_view_frames the masks
    e3_pairs.csv                   6 matched pairs with residual differences
    experiment_uids.yaml           gains `e3` (6 positives + 6 matched negatives)
`prompt` comes from the reviewed captions in data/cases/captions.csv (vmem.data.captions); it stays
blank for a case whose caption is not reviewed yet.

Camera note for whoever runs the model: target_c2w.npy is the raw reference trajectory.
inputs.load_camera treats an (81,4,4) array as already in ReCamMaster's convention and
makes it relative to the first *target* pose. Axes: OpenCV and ReCamMaster's converted
convention agree (x right, y down, z forward). Scale: translations are ~1e-4, so the
motion is effectively rotation only and the scale question barely matters.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from vmem.data import captions as caps
from vmem.data import visibility as official_vis
from vmem.data.archive import ArchiveCase, DatasetCase, missing_dataset_files, missing_files
from vmem.data.matching import case_features, match_pairs, model_indices

CASES = Path("data/cases")
TABLES = ("dev.csv", "test_candidates.csv")
MEDIA = {"source_video": "source.mp4", "camera": "target_c2w.npy",
         "source_mask": "source_mask.npz", "reference_mask": "reference_mask.npz",
         # target poses relative to the input camera's first pose (training convention, H1;
         # vmem/data/cameras.py). Blank this column to use the target's own first pose instead.
         "camera_reference": "input_c2w.npy"}


def write_video(path: Path, frames: np.ndarray, fps: float) -> None:
    import imageio.v2 as imageio

    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=None, macro_block_size=16,
                           pixelformat="yuv420p", ffmpeg_params=["-crf", "0", "-preset", "medium"])
    try:
        for f in frames:
            w.append_data(f)
    finally:
        w.close()


def official_for(vis_root: Path | None, subset: str, uid: str):
    """(view_0_visibility, path) from <vis_root>/<subset>/<uid>/visibility_dict.npy, or (None, None)."""
    if vis_root is None:
        return None, None
    p = Path(vis_root) / subset / uid / "visibility_dict.npy"
    if not p.is_file():
        raise FileNotFoundError(f"no official visibility for {subset}/{uid}: {p}")
    return official_vis.view0(p), p


def prepare_case(case: ArchiveCase, out: Path, overwrite: bool = False, vis_root: Path | None = None,
                 caption: dict | None = None) -> dict:
    """Write one case's model inputs (videos skipped if present) and case.json; returns its features."""
    d = out / case.subset / case.uid
    m_in, m_ref = case.masks("input"), case.masks("reference")
    c_in, c_ref = case.camera("input"), case.camera("reference")
    n = len(m_in)
    if not (len(m_ref) == len(c_in["cam_poses"]) == len(c_ref["cam_poses"]) == n):
        raise ValueError(f"{case.subset}/{case.uid}: frame counts differ between masks and cameras")
    off, off_path = official_for(vis_root, case.subset, case.uid)
    feats = case_features(m_in, c_in["cam_poses"], c_ref["cam_poses"], official=off)
    idx = model_indices(n)
    d.mkdir(parents=True, exist_ok=True)
    if overwrite or not (d / "source.mp4").exists():
        for view, name in (("input", "source.mp4"), ("reference", "reference.mp4")):
            frames, fps = case.video(view)
            if len(frames) != n:
                raise ValueError(f"{case.subset}/{case.uid}: {view} video has {len(frames)} frames, masks {n}")
            write_video(d / name, frames[idx], fps)
        np.save(d / "target_c2w.npy", c_ref["cam_poses"][idx])
        np.save(d / "input_c2w.npy", c_in["cam_poses"][idx])
        np.savez_compressed(d / "source_mask.npz", masks=m_in[idx])
        np.savez_compressed(d / "reference_mask.npz", masks=m_ref[idx])
    if off_path is not None:  # the scorer reads it next to the case (source-frame numbering)
        shutil.copyfile(off_path, d / "visibility_dict.npy")
    # case.json is cheap and always rewritten, so a change to the features never leaves it stale
    info = {"subset": case.subset, "uid": case.uid, "source_frames": n,
            "model_frame_indices": idx.tolist(), "intrinsic": c_ref["cam_intrinsic"].tolist(), **feats,
            "caption": caption}  # vmem.data.captions; None until the case's caption is reviewed
    (d / "case.json").write_text(json.dumps(info, indent=1, default=float))
    return feats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="local media folder; copy to paths.data_root")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--visibility", type=Path, help="folder of <subset>/<uid>/visibility_dict.npy "
                    "(official labels; scripts/rebuild_visibility.py writes one)")
    ap.add_argument("--mask-visibility", action="store_true",
                    help="no official labels: use the mask-based window for hidden_frames "
                         "(not what PersistBench scores)")
    ap.add_argument("--check", action="store_true", help="only report coverage and features")
    ap.add_argument("--layout", choices=("archive", "dataset"), default="archive",
                    help="archive: the first archive (input/reference, mp4 + packed masks); dataset: "
                         "PersistBench's own layout (view_0/center PNGs), e.g. the second archive")
    ap.add_argument("--uids", nargs="+", help="only these cases: write their media and check their hidden "
                    "frames against the case tables, which are left unchanged")
    a = ap.parse_args(argv)
    if a.visibility is None and not a.mask_visibility:
        raise SystemExit("pass --visibility <folder> (official labels) or, knowingly, --mask-visibility")
    open_case, missing = ((ArchiveCase.open, missing_files) if a.layout == "archive"
                          else (DatasetCase.open, missing_dataset_files))

    tables = {name: pd.read_csv(CASES / name, dtype=str, keep_default_na=False) for name in TABLES}
    wanted = pd.concat(tables.values())[["subset", "uid"]].drop_duplicates()
    if a.uids:
        unknown = sorted(set(a.uids) - set(wanted.uid))
        if unknown:
            raise SystemExit(f"not in {', '.join(TABLES)}: {unknown}")
        wanted = wanted[wanted.uid.isin(a.uids)]
    gaps = {(s, u): missing(a.archive, s, u) for s, u in zip(wanted.subset, wanted.uid)}
    gaps = {k: v for k, v in gaps.items() if v}
    print(f"{len(wanted)} cases in {', '.join(TABLES)}; {len(gaps)} incomplete in the archive")
    if gaps:
        for (s, u), files in gaps.items():
            print(f"  missing {s}/{u}: {files}")
        raise SystemExit("fix coverage first (redraw the missing cases with vmem.data.splits)")

    captions = caps.read_captions(CASES / "captions.csv")
    rows = []
    for i, (s, u) in enumerate(zip(wanted.subset, wanted.uid), 1):
        case = open_case(a.archive, s, u)
        feats = (case_features(case.masks("input"), case.camera("input")["cam_poses"],
                               case.camera("reference")["cam_poses"],
                               official=official_for(a.visibility, s, u)[0]) if a.check
                 else prepare_case(case, a.out, a.overwrite, a.visibility, caps.caption_record(captions, s, u)))
        rows.append({"subset": s, "uid": u, **feats})
        print(f"[{i}/{len(wanted)}] {s}/{u}: hidden {feats['hidden_frames']} ({feats['visibility_source']}), "
              f"out of view {feats['out_of_view_frames']}, turn {feats['turn_away_max_deg']} deg")
    feat = pd.DataFrame(rows)
    flick = feat[feat.reenters]
    for r in flick.itertuples():
        print(f"  partial re-entry: {r.subset}/{r.uid}: {r.visibility_runs} -> out of view {r.out_of_view_frames}, "
              f"hidden {r.hidden_frames}")
    lag = (feat.frames_out_of_view - feat.frames_after_exit)
    print(f"out-of-view starts before the scored window by {lag.min()}-{lag.max()} frames (median {lag.median():.0f})")
    print(f"reenters: {int(feat.reenters.sum())} of {len(feat)}; "
          f"frames_after_exit {feat.frames_after_exit.min()}-{feat.frames_after_exit.max()}")
    if a.check:
        return 0
    if a.uids:
        table = pd.concat(tables.values()).drop_duplicates(["subset", "uid"]).set_index(["subset", "uid"])
        registered = table.hidden_frames
        differ = [f"  {r.subset}/{r.uid}: hidden {r.hidden_frames}, the table says {registered[(r.subset, r.uid)]}"
                  for r in feat.itertuples() if registered[(r.subset, r.uid)] != r.hidden_frames]
        if differ:
            print("\n".join(differ))
            raise SystemExit("hidden frames differ from the case tables (left unchanged)")
        print(f"media for {len(feat)} case(s) in {a.out}; hidden frames match the case tables, left unchanged")
        return 0

    feat.to_csv(CASES / "matching_variables.csv", index=False)
    lists = yaml.safe_load((CASES / "experiment_uids.yaml").read_text())
    pairs = match_pairs(feat, lists["e3_pos"], lists["e3_neg_fixed"], lists["e3_neg_pending_match"])
    pairs.to_csv(CASES / "e3_pairs.csv", index=False)
    print(pairs.to_string(index=False))
    lists["e3"] = lists["e3_pos"] + pairs.negative.tolist()
    (CASES / "experiment_uids.yaml").write_text(yaml.safe_dump(lists, sort_keys=False))

    hidden = feat.set_index(["subset", "uid"])["hidden_frames"]
    for name, t in tables.items():
        for col, fname in MEDIA.items():
            t[col] = [f"{s}/{u}/{fname}" for s, u in zip(t.subset, t.uid)]
        t["hidden_frames"] = [hidden[(s, u)] for s, u in zip(t.subset, t.uid)]
        # prompt = the reviewed caption (data/cases/captions.csv); blank until reviewed, and
        # vmem.experiments.run refuses a case with a blank prompt
        t["prompt"] = [(caps.caption_record(captions, s, u) or {}).get("final", "") for s, u in zip(t.subset, t.uid)]
        t.to_csv(CASES / name, index=False)
    n_prompt = sum(int((t.prompt != "").sum()) for t in tables.values())
    print(f"prompts filled for {n_prompt} of {sum(len(t) for t in tables.values())} cases (data/cases/captions.csv)")
    print(f"media in {a.out}; copy it to paths.data_root (/workspace/data/persistbench) on the volume")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
