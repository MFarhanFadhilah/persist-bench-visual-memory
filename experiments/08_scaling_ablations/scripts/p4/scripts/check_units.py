"""Phase 4, step 1: check the camera units against the "translations ~1e-4" notes.

For each case, from $ARCHIVE (vmem.data.archive.ArchiveCase), on the 81 model frames (matching.model_indices):
  path_ref_latent  path of the requested (reference) camera over the 21 latent poses, relative to input frame 0
                   (cameras.relative_poses + path_length on [::LATENT_STRIDE])
  max_in_ref_pos   max |input position - reference position| over all video frames (raw camera-to-world)
  path_csv         the `path` column of archive_camera_paths.csv for the same (subset, uid)
Extra context:
  path_in_latent   the input camera's own path over the same 21 latent poses
  max_abs_t        largest |translation component| of any raw pose (input or reference)

Reads only subset, uid and path from the camera table (no outcome columns). No GPU, writes nothing.

    ARCHIVE=~/pb_archive/motion_persistence_v7_sampled_2k python experiments/08_scaling_ablations/scripts/p4/scripts/check_units.py
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.data.archive import ArchiveCase
from vmem.data.cameras import LATENT_STRIDE, path_length, relative_poses
from vmem.data.matching import model_indices

HERE = Path(__file__).resolve().parents[2]          # experiments/08_scaling_ablations/scripts
FIXED = ["Film_Animation_vwTFMeeFads_0000017_obj_0003", "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000"]
SEED, N_RANDOM = 5787, 4


def default_uids(paths: pd.DataFrame, seed: int = SEED, n: int = N_RANDOM) -> list[str]:
    pool = paths[(paths.subset == "static") & ~paths.uid.isin(FIXED)].uid.sort_values()
    return FIXED + pool.sample(n, random_state=seed).tolist()


def case_row(archive: str | Path, subset: str, uid: str) -> dict:
    c = ArchiveCase.open(archive, subset, uid)
    cin, cref = c.camera("input")["cam_poses"], c.camera("reference")["cam_poses"]
    idx = model_indices(len(cin))
    rel_ref = relative_poses(cref[idx], cin[idx])     # requested camera, relative to input frame 0
    rel_in = relative_poses(cin[idx])
    return {"uid": uid, "n_frames": len(cin),
            "path_ref_latent": path_length(rel_ref[::LATENT_STRIDE]),
            "max_in_ref_pos": float(np.abs(cin[:, :3, 3] - cref[:, :3, 3]).max()),
            "path_in_latent": path_length(rel_in[::LATENT_STRIDE]),
            "max_abs_t": float(max(np.abs(cin[:, :3, 3]).max(), np.abs(cref[:, :3, 3]).max()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=os.environ.get("ARCHIVE"))
    ap.add_argument("--paths", type=Path, default=HERE.parents[1] / "06_path_length_archive" / "scripts" / "archive_camera_paths.csv")
    ap.add_argument("--uids", nargs="*")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    if not a.archive:
        raise SystemExit("set ARCHIVE or pass --archive")
    paths = pd.read_csv(a.paths, usecols=["subset", "uid", "path"])
    uids = a.uids or default_uids(paths, a.seed)
    st = paths[paths.subset == "static"].set_index("uid")["path"]
    rows = [case_row(a.archive, "static", u) | {"path_csv": st.get(u, np.nan)} for u in uids]
    t = pd.DataFrame(rows)[["uid", "n_frames", "path_ref_latent", "path_csv", "max_in_ref_pos",
                            "path_in_latent", "max_abs_t"]]
    t["ref_minus_csv"] = t.path_ref_latent - t.path_csv
    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
