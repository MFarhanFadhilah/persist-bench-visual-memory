"""Read one case from Guangzhao's PersistBench archive (motion_persistence_v7_sampled_2k).

Layout (archive README):
    <archive>/{static,dynamic}/<uid>/{input,reference}/{video.mp4, camera_params.npy, masks.npz}

* input      = what ReCamMaster sees; the object leaves this view and does not come back.
* reference  = a camera that keeps the object in view the whole time (the answer key).
* masks.npz  = np.packbits(mask > 0) + shape [T, H, W] + names; restored by `load_masks`.
* camera_params.npy = dict(cam_poses [T,4,4] OpenCV camera-to-world, cam_intrinsic [3,3]).

Checked on the real archive, 17 Oct (73 of our 74 cases present):
* every video 1024x768 @ 30 fps; input and reference have the same frame count (60-151, median 75)
* masks (T, 768, 1024) bool, one per video frame
* camera translations ~1e-4: the motion is essentially rotation only

The archive has no visibility_dict.npy. Visibility is derived from the input mask:
PersistBench's generator steers the input camera so that the object is fully out of
view in its "invisible" frames, so an empty input mask = hidden (see `visibility`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

VIEWS = ("input", "reference")
FILES = ("video.mp4", "camera_params.npy", "masks.npz")


def case_dir(archive: str | Path, subset: str, uid: str) -> Path:
    return Path(archive) / subset / uid


def missing_files(archive: str | Path, subset: str, uid: str) -> list[str]:
    d = case_dir(archive, subset, uid)
    return [f"{v}/{f}" for v in VIEWS for f in FILES if not (d / v / f).is_file()]


def load_masks(path: str | Path) -> np.ndarray:
    """(T, H, W) bool, exactly as the archive README restores them."""
    with np.load(path) as z:
        shape = tuple(int(s) for s in z["shape"])
        return np.unpackbits(z["packed"])[: int(np.prod(shape))].reshape(shape).astype(bool)


def load_camera(path: str | Path) -> dict:
    d = np.load(path, allow_pickle=True)
    d = d.item() if d.dtype == object else d
    return {"cam_poses": np.asarray(d["cam_poses"], dtype=np.float64),
            "cam_intrinsic": np.asarray(d["cam_intrinsic"], dtype=np.float64)}


def read_video(path: str | Path) -> tuple[np.ndarray, float]:
    """All frames as (T, H, W, 3) uint8, plus fps."""
    import imageio.v2 as imageio

    reader = imageio.get_reader(str(path))
    try:
        fps = float(reader.get_meta_data().get("fps", 30.0))
        frames = np.stack([np.asarray(f) for f in reader])
    finally:
        reader.close()
    return frames, fps


@dataclass
class ArchiveCase:
    subset: str
    uid: str
    root: Path

    @classmethod
    def open(cls, archive: str | Path, subset: str, uid: str) -> "ArchiveCase":
        missing = missing_files(archive, subset, uid)
        if missing:
            raise FileNotFoundError(f"{subset}/{uid}: missing {missing}")
        return cls(subset, uid, case_dir(archive, subset, uid))

    def masks(self, view: str) -> np.ndarray:
        return load_masks(self.root / view / "masks.npz")

    def camera(self, view: str) -> dict:
        return load_camera(self.root / view / "camera_params.npy")

    def video(self, view: str) -> tuple[np.ndarray, float]:
        return read_video(self.root / view / "video.mp4")
