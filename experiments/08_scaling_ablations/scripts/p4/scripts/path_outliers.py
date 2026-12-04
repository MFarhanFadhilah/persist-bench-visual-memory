"""Phase 4: look at the camera paths above a threshold (default 100 pose units), for an eye check of
"pose failure" vs "real motion". Cameras and input frames only; no score is read.

Per case: the per-step translation norms of the requested camera over the 21 latent poses (relative to input frame
0), max step / median step, net displacement; and a contact sheet of 6 input frames (evenly spaced over the video,
labelled with video frame and latent step) written to <out>/<uid>.png.

    ARCHIVE=... E3M_RESULTS=... python experiments/08_scaling_ablations/scripts/p4/scripts/path_outliers.py
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.data.archive import ArchiveCase
from vmem.data.cameras import LATENT_STRIDE, relative_poses
from vmem.data.matching import model_indices

HERE = Path(__file__).resolve().parents[1]           # experiments/08_scaling_ablations/scripts/p4
N_SHEET = 6


def steps(input_c2w: np.ndarray, ref_c2w: np.ndarray) -> np.ndarray:
    """Translation norm of each of the 20 steps between the 21 latent requested poses."""
    idx = model_indices(len(input_c2w))
    rel = relative_poses(ref_c2w[idx], input_c2w[idx])[::LATENT_STRIDE]
    return np.linalg.norm(np.diff(rel[:, :3, 3], axis=0), axis=1)


def sheet(frames: np.ndarray, picks: np.ndarray, labels: list[str], path: Path, scale: int = 4) -> None:
    from PIL import Image, ImageDraw

    tiles = [Image.fromarray(np.ascontiguousarray(frames[i][::scale, ::scale])) for i in picks]
    w, h = tiles[0].size
    out = Image.new("RGB", (w * 3, h * 2))
    for j, (tile, lab) in enumerate(zip(tiles, labels)):
        ImageDraw.Draw(tile).text((6, 6), lab, fill=(255, 255, 0))
        out.paste(tile, ((j % 3) * w, (j // 3) * h))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=os.environ.get("ARCHIVE"))
    ap.add_argument("--cases", type=Path, default=HERE / "analysis" / "distance_limit_cases.csv")
    ap.add_argument("--min-path", type=float, default=100.0)
    ap.add_argument("--uid", nargs="*", help="these uids instead of the path threshold")
    ap.add_argument("--out", type=Path, default=(Path(os.environ["E3M_RESULTS"]) / "p4" / "path_outliers")
                    if os.environ.get("E3M_RESULTS") else None)
    a = ap.parse_args()
    if not a.archive or not a.out:
        raise SystemExit("set ARCHIVE and E3M_RESULTS (or pass --archive / --out)")
    t = pd.read_csv(a.cases, usecols=["subset", "uid", "path", "net_disp"])
    t = (t[t.uid.isin(a.uid)] if a.uid else t[t.path > a.min_path]).sort_values("path", ascending=False)
    rows = []
    for r in t.itertuples():
        c = ArchiveCase.open(a.archive, r.subset, r.uid)
        cin, cref = c.camera("input")["cam_poses"], c.camera("reference")["cam_poses"]
        s = steps(cin, cref)
        frames, _ = c.video("input")
        picks = np.round(np.linspace(0, len(frames) - 1, N_SHEET)).astype(int)
        idx = model_indices(len(frames))
        latent = [int(np.argmin(np.abs(idx[::LATENT_STRIDE] - p))) for p in picks]
        sheet(frames, picks, [f"frame {p} (latent {lt})" for p, lt in zip(picks, latent)], a.out / f"{r.uid}.png")
        big = int(np.argmax(s))
        rows.append({"uid": r.uid, "path": r.path, "net_disp": r.net_disp, "max_step": s.max(),
                     "median_step": float(np.median(s)), "max/median": s.max() / np.median(s),
                     "max_step_at": f"{big}->{big + 1}", "share_of_path_in_max_step": s.max() / s.sum(),
                     "steps": " ".join(f"{x:.3g}" for x in s)})
    out = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_colwidth", 200, "display.float_format", "{:.4g}".format):
        print(out.drop(columns="steps").to_string(index=False))
        print()
        for r in out.itertuples():
            print(f"{r.uid}: {r.steps}")
    print(f"\ncontact sheets: {a.out}")


if __name__ == "__main__":
    main()
