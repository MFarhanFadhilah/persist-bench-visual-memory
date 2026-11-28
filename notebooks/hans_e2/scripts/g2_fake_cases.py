"""E2-G2 dry run: write N fake case folders (tiny synthetic videos, cameras, masks, visibility) in the archive layout,
so the whole kit can be run end to end before Guangzhao's clips arrive. Nothing real is read or written.

    python notebooks/hans_e2/scripts/g2_fake_cases.py --out /tmp/g2_fake --n 2
    then: g2_ingest.py --root /tmp/g2_fake --visibility /tmp/g2_fake --out <work>/g2_manifest.csv, g2_features.py,
    g2_sheets.py, fill the templates, g2_read.py stage1 --out <scratch>/g2_stage1.md   (see README.md)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

H, W, N = 48, 64, 40
K = np.array([[50.0, 0, W / 2], [0, 50.0, H / 2], [0, 0, 1]])
FAKE_UIDS = ["Travel_Events_aBcDeFgHiJk_0000001_obj_0001", "People_Blogs_zYxWvUtSrQp_0000002_obj_0003",
             "Comedy_q1w2e3r4t5y_0000003_obj_0000"]


def video(path: Path, n: int, shade: int) -> None:
    import imageio.v2 as imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=10, macro_block_size=16) as w:
        for k in range(n):
            f = np.full((H, W, 3), shade, np.uint8)
            f[10:20, (k % 40):(k % 40) + 8] = 250
            w.append_data(f)


def case(root: Path, uid: str, forward: float, models: tuple[str, ...] = ("",)) -> Path:
    """One case folder: input/ and reference/ (video, camera_params.npy, masks.npz), visibility_dict.npy, and the
    generated clip (generated.mp4, or generated/<model>.mp4 for several models)."""
    d = root / uid
    poses_in = np.tile(np.eye(4), (N, 1, 1))
    poses_ref = poses_in.copy()
    poses_ref[:, 2, 3] = np.linspace(0, forward, N)
    poses_ref[:, 0, 3] = np.linspace(0, 1.0, N)
    for view, poses in (("input", poses_in), ("reference", poses_ref)):
        video(d / view / "video.mp4", N, 60 if view == "input" else 90)
        np.save(d / view / "camera_params.npy", {"cam_poses": poses, "cam_intrinsic": K}, allow_pickle=True)
        m = np.zeros((N, H, W), bool)
        m[:, 18:28, 26:36] = True
        np.savez(d / view / "masks.npz", m=m)
    vis = np.ones(N, np.float32)
    vis[25:] = 0.0
    np.save(d / "visibility_dict.npy", {"view_0_visibility": vis}, allow_pickle=True)
    if models == ("",):
        video(d / "generated.mp4", 81, 120)
    else:
        for name in models:
            video(d / "generated" / f"{name}.mp4", 81, 120)
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2, choices=range(1, len(FAKE_UIDS) + 1))
    a = ap.parse_args(argv)
    for uid, fwd in list(zip(FAKE_UIDS, (14.0, 3.0, 6.0)))[: a.n]:
        print("wrote", case(a.out, uid, fwd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
