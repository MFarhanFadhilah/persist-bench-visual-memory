"""Load a case's model inputs exactly the way inference_recammaster.py does.

Mirrors ``TextVideoCameraDataset`` at ReCamMaster commit fcf98bc:
* frames 0..80 (its random start index is always 0 for an 81-frame read);
* resize to cover 480x832, CenterCrop, normalise to [-1, 1];
* target camera = 21 relative 3x4 poses (every 4th frame), flattened to 12.

Custom trajectories (PersistBench): ``load_camera`` accepts a trajectory file. Which pose the
target poses are relative to is set per case by ``camera_reference`` (vmem/data/cameras.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from vmem.data.cameras import relative_poses
from vmem.data.tokens import TokenGrid, crop_resize_mask


# ---------------------------------------------------------------- video
def load_source_video(path: str, grid: TokenGrid) -> torch.Tensor:
    """Returns (C, T, H, W) float tensor in [-1, 1]."""
    import imageio
    import torchvision
    from PIL import Image
    from torchvision.transforms import v2

    process = v2.Compose([
        v2.CenterCrop(size=(grid.height, grid.width)),
        v2.Resize(size=(grid.height, grid.width), antialias=True),
        v2.ToTensor(),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    reader = imageio.get_reader(path)
    try:
        n = reader.count_frames()
        if n < grid.num_video_frames:
            raise ValueError(f"{path}: {n} frames < {grid.num_video_frames}")
        frames = []
        for t in range(grid.num_video_frames):
            img = Image.fromarray(reader.get_data(t))
            w, h = img.size
            scale = max(grid.width / w, grid.height / h)
            img = torchvision.transforms.functional.resize(
                img, (round(h * scale), round(w * scale)),
                interpolation=torchvision.transforms.InterpolationMode.BILINEAR)
            frames.append(process(img))
    finally:
        reader.close()
    return torch.stack(frames, dim=0).permute(1, 0, 2, 3).contiguous()  # T C H W -> C T H W


# ---------------------------------------------------------------- masks
def load_mask(path: str | None, grid: TokenGrid) -> np.ndarray | None:
    """(T, H0, W0) bool from .npy / .npz (first array) / folder of PNGs,
    cropped and resized to model resolution. Format to confirm with Guangzhao."""
    if path is None:
        return None
    p = Path(path)
    if p.is_dir():
        import imageio
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg"))
        arr = np.stack([np.asarray(imageio.imread(f)) for f in files])
        if arr.ndim == 4:
            arr = arr[..., 0]
    elif p.suffix == ".npz":
        with np.load(p) as z:
            arr = z[z.files[0]]
    else:
        arr = np.load(p)
    return crop_resize_mask(arr > 0, grid.height, grid.width)


# ---------------------------------------------------------------- camera
def _parse_matrix(s: str) -> np.ndarray:
    rows = s.strip().split("] [")
    return np.array([list(map(float, r.replace("[", "").replace("]", "").split())) for r in rows])


def _relative_embedding(c2ws: list[np.ndarray], reference: np.ndarray | None = None,
                        translation_scale: float = 1.0, offset: dict | None = None,
                        rotation_only: bool = False) -> torch.Tensor:
    """c2w list (one per latent frame) -> (21, 12), as get_relative_pose does.

    The script takes element [1] of get_relative_pose([cam0, cam_i]), i.e. inv(cam0) @ c2w_i.
    cam0 is the first target pose by default (inference script; frame 0 is then ~I), or the first
    pose of ``reference`` (training convention: the input camera; see vmem/data/cameras.py).
    """
    rel = relative_poses(np.stack(c2ws), reference, translation_scale, offset, rotation_only)
    emb = torch.as_tensor(rel[:, :3, :].astype(np.float32))
    return emb.reshape(len(rel), 12)


def preset_camera(cam_type: int, recammaster_repo: str, grid: TokenGrid) -> torch.Tensor:
    path = os.path.join(recammaster_repo, "example_test_data", "cameras", "camera_extrinsics.json")
    with open(path) as f:
        cam_data = json.load(f)
    idx = list(range(grid.num_video_frames))[:: grid.temporal_stride]
    traj = np.stack([_parse_matrix(cam_data[f"frame{i}"][f"cam{int(cam_type):02d}"]) for i in idx]).transpose(0, 2, 1)
    c2ws = []
    for c2w in traj:
        c2w = c2w[:, [1, 2, 0, 3]]
        c2w[:3, 1] *= -1.0
        c2w[:3, 3] /= 100
        c2ws.append(c2w)
    return _relative_embedding(c2ws)


def _poses(path: str, grid: TokenGrid) -> np.ndarray:
    arr = np.load(path)
    if not (arr.ndim == 3 and arr.shape[1:] == (4, 4)):
        raise ValueError(f"{path}: expected (N, 4, 4) camera-to-world poses, got {arr.shape}")
    if arr.shape[0] == grid.num_video_frames:
        arr = arr[:: grid.temporal_stride]
    if arr.shape[0] != grid.f:
        raise ValueError(f"{path}: expected {grid.f} or {grid.num_video_frames} poses, got {arr.shape[0]}")
    return arr.astype(np.float64)


def load_camera(spec: str, recammaster_repo: str, grid: TokenGrid, reference: str | None = None,
                translation_scale: float = 1.0, offset: dict | None = None,
                rotation_only: bool = False) -> torch.Tensor:
    """Returns (21, 12) float32.

    * ``preset:<n>``: ReCamMaster preset n (1-10), identical to --cam_type n.
    * ``*.npy`` of shape (21, 12): an already-relative embedding, used as is.
    * ``*.npy`` of shape (81 or 21, 4, 4): c2w matrices, ASSUMED to be in
      ReCamMaster's convention already (no axis swap, metres/100 already
      applied). Confirm with Guangzhao before relying on it.

    ``reference`` (the case table's ``camera_reference``, an (N, 4, 4) c2w file, normally the
    input trajectory): poses become relative to its first pose instead of the target's own first
    pose. Only valid with a c2w ``spec``.

    ``translation_scale`` (``sampling.camera_translation_scale``) multiplies the relative
    translations of a c2w ``spec``; rotations are unchanged. Presets are already in metres and an
    embedding is already final, so a factor other than 1 is refused for them.

    ``offset`` (``sampling.camera_offset``, see ``vmem.data.cameras.check_offset``) shifts the relative
    translations of a c2w ``spec`` in the origin pose's camera axes, ramped in over the first latent poses; refused
    for presets and embeddings, like ``translation_scale``.
    """
    if spec.startswith("preset:") or np.load(spec).shape == (grid.f, 12):
        if reference:
            raise ValueError(f"{spec}: camera_reference needs a c2w trajectory, not a preset or embedding")
        if translation_scale != 1.0:
            raise ValueError(f"{spec}: camera_translation_scale applies to c2w trajectories only")
        if offset:
            raise ValueError(f"{spec}: camera_offset applies to c2w trajectories only")
        if rotation_only:
            raise ValueError(f"{spec}: camera_rotation_only applies to c2w trajectories only")
        if spec.startswith("preset:"):
            return preset_camera(int(spec.split(":")[1]), recammaster_repo, grid)
        return torch.as_tensor(np.load(spec).astype(np.float32))
    ref = _poses(reference, grid) if reference else None
    return _relative_embedding(list(_poses(spec, grid)), ref, translation_scale, offset, rotation_only)
