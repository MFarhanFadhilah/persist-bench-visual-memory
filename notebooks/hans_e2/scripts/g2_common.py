"""E2-G2 (PREREG.md): shared pieces of the labelling kit. How a case folder is read, the label scheme, the paths.

A case folder holds one case: input video, input and target cameras, reference view, generated video(s). Guangzhao's
format is not known yet, so every file is found through ROLE_PATTERNS (first match wins). If his folders differ, add
patterns here (the adapter): that changes how files are found, never which cases are used.

Archive-style folders (`input/{video.mp4,camera_params.npy,masks.npz}`, `reference/...`, as
`$ARCHIVE/<subset>/<uid>/`) work as they are; a generated clip is then `generated.mp4` or `generated/<model>.mp4`.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]           # notebooks/hans_e2
N_MODEL = 81                                         # PersistBench / ReCamMaster model frames
SEED = 5787                                          # item order and double-label draw (registered)
DOUBLE_SHARE = 0.20
LABELLERS = ("hans", "shifeng", "jiwon")
CATEGORIES = ("camera_failure", "disappeared", "misplaced", "correct")     # in the order they are checked
TEAM = {"camera_failure": "camera_failure", "disappeared": "object_lost", "misplaced": "object_kept",
        "correct": "object_kept"}
IN_PLACE = {"camera_failure": np.nan, "disappeared": 0, "misplaced": 0, "correct": 1}
INVISIBLE_BELOW = 0.3                                # PersistBench engine.py: invisible = label < 0.3
UID_RE = re.compile(r"(?:[A-Z][a-z]+_){1,2}[A-Za-z0-9_-]{11}_\d{7}_obj_\d{4}")

ROLE_PATTERNS: dict[str, list[str]] = {              # relative to the case folder; globs allowed
    "input_video": ["input/video.mp4", "input.mp4", "input_video.mp4", "source.mp4", "source_video.mp4"],
    "reference_video": ["reference/video.mp4", "reference.mp4", "reference_360.mp4", "reference_video.mp4",
                        "ground_truth.mp4", "gt.mp4"],
    "generated_video": ["generated/*.mp4", "generated.mp4", "generated_video.mp4", "pred.mp4", "output.mp4"],
    "input_camera": ["input/camera_params.npy", "input_c2w.npy", "cameras/input_c2w.npy", "input_camera.npy"],
    "target_camera": ["reference/camera_params.npy", "target_c2w.npy", "cameras/target_c2w.npy",
                      "camera_trajectory.npy", "target_camera.npy"],
    "input_masks": ["input/masks.npz", "source_mask.npz", "input_masks.npz"],             # optional
    "reference_masks": ["reference/masks.npz", "reference_mask.npz", "reference_masks.npz"],  # optional
    "visibility": ["visibility_dict.npy", "visibility/visibility_dict.npy"],             # optional
    "meta": ["case.json", "meta.json"],                                                 # optional
}
REQUIRED = ("input_video", "reference_video", "generated_video", "input_camera", "target_camera")


def work_dir() -> Path:
    """Where G2's heavy and blind-sensitive files go (never committed): $E3M_RESULTS/hans_e2/g2."""
    return Path(os.environ.get("E3M_RESULTS", Path.home() / "e3m_results")) / "hans_e2" / "g2"


def find(case_dir: Path, role: str) -> list[Path]:
    """Files for a role, first pattern that matches (a glob may give several, e.g. one clip per model)."""
    for pat in ROLE_PATTERNS[role]:
        hits = sorted(p for p in case_dir.glob(pat) if p.is_file())
        if hits:
            return hits
    return []


@dataclass
class Item:
    """One labelled item: one generated clip of one case."""
    case_dir: Path
    generated: Path
    files: dict[str, Path] = field(default_factory=dict)
    uid: str = ""
    subset: str = ""
    model: str = ""

    @property
    def item_id(self) -> str:
        return f"{self.case_dir.name}::{self.model or self.generated.stem}"


def read_meta(case_dir: Path) -> dict:
    hits = find(case_dir, "meta")
    return json.loads(hits[0].read_text()) if hits else {}


def items_in(case_dir: Path) -> tuple[list[Item], list[str]]:
    """Items of one case folder and the problems found (missing required files)."""
    files = {r: find(case_dir, r) for r in ROLE_PATTERNS}
    problems = [f"missing {r} (looked for {', '.join(ROLE_PATTERNS[r])})" for r in REQUIRED if not files[r]]
    meta = read_meta(case_dir)
    m = UID_RE.search(str(meta.get("uid", ""))) or UID_RE.search(case_dir.name)
    uid = m.group(0) if m else ""
    subset = str(meta.get("subset", ""))
    one = {r: v[0] for r, v in files.items() if v and r != "generated_video"}
    out = []
    for g in files["generated_video"]:
        model = str(meta.get("model", "")) if len(files["generated_video"]) == 1 else g.stem
        out.append(Item(case_dir=case_dir, generated=g, files={**one, "generated_video": g}, uid=uid,
                        subset=subset, model=model))
    return out, problems


def case_dirs(root: Path) -> list[Path]:
    """Case folders: every directory under root that holds an input video (directly or in input/)."""
    out = []
    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        if d.name in ("input", "reference", "generated", "cameras", "visibility"):
            continue
        if find(d, "input_video"):
            out.append(d)
    return out


# ------------------------------------------------------------------ readers
def read_video(path: Path) -> tuple[np.ndarray, float]:
    from vmem.data.archive import read_video as rv
    return rv(path)


def load_poses(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """(N, 4, 4) c2w and the intrinsics if the file has them (archive dict or a plain array)."""
    d = np.load(path, allow_pickle=True)
    if d.dtype == object:
        d = d.item()
        return np.asarray(d["cam_poses"], dtype=np.float64), (np.asarray(d["cam_intrinsic"], dtype=np.float64)
                                                             if "cam_intrinsic" in d else None)
    a = np.asarray(d, dtype=np.float64)
    if a.ndim == 3 and a.shape[1:] == (3, 4):
        a = np.concatenate([a, np.tile([[[0, 0, 0, 1.0]]], (len(a), 1, 1))], axis=1)
    if a.ndim != 3 or a.shape[1:] != (4, 4):
        raise ValueError(f"{path.name}: expected (N, 4, 4) or (N, 3, 4) c2w, got {a.shape}")
    return a, None


def load_masks(path: Path) -> np.ndarray:
    """(T, H, W) bool: archive packed npz, or any npz/npy whose first array is the masks."""
    with np.load(path, allow_pickle=False) as z:
        if "packed" in z.files and "shape" in z.files:
            from vmem.data.archive import load_masks as lm
            return lm(path)
        return np.asarray(z[z.files[0]]) > 0


def visibility_for(item: Item, vis_root: Path | None) -> tuple[np.ndarray | None, str]:
    """view_0_visibility on the case's own frames, and where it came from."""
    from vmem.data.visibility import view0
    if "visibility" in item.files:
        return view0(item.files["visibility"]), "case folder"
    if vis_root and item.uid:
        for sub in ([item.subset] if item.subset else ["static", "dynamic"]):
            p = Path(vis_root) / sub / item.uid / "visibility_dict.npy"
            if p.is_file():
                return view0(p), f"{vis_root.name}/{sub}"
    return None, ""


def model_indices(n: int) -> np.ndarray:
    from vmem.data.matching import model_indices as mi
    return mi(n, N_MODEL)


def hidden_model_frames(vis: np.ndarray) -> np.ndarray:
    """PersistBench's invisible frames on the 81 model frames: label < 0.3 (engine.py, uniform sampling)."""
    return np.flatnonzero(np.asarray(vis, dtype=float)[model_indices(len(vis))] < INVISIBLE_BELOW)


def default_vis_root() -> Path | None:
    p = Path(os.environ.get("E3M_RESULTS", Path.home() / "e3m_results")) / "p4" / "visibility"
    return p if p.is_dir() else None
