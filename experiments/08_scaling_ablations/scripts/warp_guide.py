"""hans_e1 Time-to-Move guide: the input video re-projected into the requested cameras (training-free, input only).

Time-to-Move (Singer et al., arXiv 2511.08633) steers early denoising toward a rough video of the wanted result.
For ReCamMaster that rough video is the INPUT seen from the REQUESTED cameras: per-frame depth lifts the input frames
into one point cloud, which is drawn at each requested camera. Because the cases are static scenes, all frames are
fused, so an object the input saw early is drawn where the requested camera should see it later, even in the frames
where the input itself no longer sees it (the memory problem, P6). Uses only the input video, its masks and cameras,
an estimated depth, and the requested camera (AGENTS.md rule 12); the reference view is read only by ``check``.

  scale  Depth and camera translation must share units. ``fit_depth_scale`` finds the factor s that makes depth
         consistent with the input cameras: frame 0 lifted with s * depth and moved by the input poses should land
         on the same colours in later input frames. s near 1 = depth and poses are both metric.
  build  fit s, fuse every 4th input frame into a point cloud (colour + input-object label), draw it at all 81
         requested cameras with a z-buffer -> warp.mp4 (holes filled by nearest pixel, as Time-to-Move does),
         warp_mask.npz (True where a point landed), warp_object.npz (where input-object points landed), warp.json.
  check  evaluation only: overlap of warp_object with the requested view's object mask at frame 0, while visible
         and in the hidden frames, plus coverage. A high hidden-frame overlap = the guide carries the memory.

    python experiments/08_scaling_ablations/scripts/warp_guide.py build --case-dir <data>/static/<uid> --out <data>/ttm/<uid> \
        --checkpoint depth_pro.pt
    python experiments/08_scaling_ablations/scripts/warp_guide.py check --case-dir <data>/static/<uid> --warp <data>/ttm/<uid>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FUSE_EVERY = 4                       # input frames used for the cloud: 0, 4, ..., 80 (the 21 camera instants)
POINT_STRIDE = 2                     # one point per 2x2 pixels of each fused frame
SCALES = np.geomspace(0.05, 20.0, 61)
CHECK_FRAMES = (8, 16, 24)           # input frames that frame 0 is compared against when fitting the scale
MIN_DEPTH = 0.05


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"hans_e1_{name}", next(p for p in (HERE / f"{name}.py", HERE.resolve().parents[1] / "_shared" / f"{name}.py") if p.exists()))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ geometry
def lift(depth: np.ndarray, k: np.ndarray, c2w: np.ndarray, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """World points of every ``stride``-th pixel (OpenCV camera: x right, y down, z forward) and their (row, col)."""
    h, w = depth.shape
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[ys, xs].ravel()
    pix = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(d.size)])
    cam = (np.linalg.inv(k) @ pix) * d
    world = (c2w[:3, :3] @ cam).T + c2w[:3, 3]
    return world, np.stack([ys.ravel(), xs.ravel()], 1)


def project(points: np.ndarray, k: np.ndarray, c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (x, y) and camera depth z of world points seen by camera ``c2w``."""
    w2c = np.linalg.inv(c2w)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (cam @ k.T)[:, :2] / z[:, None]
    return uv, z


def render(points: np.ndarray, colours: np.ndarray, labels: np.ndarray, k: np.ndarray, c2w: np.ndarray,
           h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest point per pixel (z-buffer). Returns colour (h, w, 3) uint8, covered (h, w) bool, label (h, w) bool."""
    uv, z = project(points, k, c2w)
    col, row = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
    ok = (z > MIN_DEPTH) & (col >= 0) & (col < w) & (row >= 0) & (row < h) & np.isfinite(z)
    idx, z, sel = row[ok] * w + col[ok], z[ok], np.nonzero(ok)[0]
    order = np.lexsort((z, idx))                       # by pixel, nearest first
    idx, sel = idx[order], sel[order]
    first = np.ones(idx.size, bool)
    first[1:] = idx[1:] != idx[:-1]
    idx, sel = idx[first], sel[first]
    image = np.zeros((h * w, 3), np.uint8)
    covered = np.zeros(h * w, bool)
    label = np.zeros(h * w, bool)
    image[idx], covered[idx], label[idx] = colours[sel], True, labels[sel]
    return image.reshape(h, w, 3), covered.reshape(h, w), label.reshape(h, w)


def fill_holes(image: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Every uncovered pixel takes the colour of its nearest covered pixel (Time-to-Move's camera GUI does this)."""
    from scipy.ndimage import distance_transform_edt

    if covered.all() or not covered.any():
        return image
    _, (ri, ci) = distance_transform_edt(~covered, return_indices=True)
    return image[ri, ci]


def close_small_holes(covered: np.ndarray, radius: int = 1) -> np.ndarray:
    """Pin-holes between neighbouring points count as covered; real disocclusions stay uncovered."""
    from scipy.ndimage import binary_closing

    return binary_closing(covered, structure=np.ones((2 * radius + 1, 2 * radius + 1), bool)) | covered


# ------------------------------------------------------------------ scale
def fit_depth_scale(frames: np.ndarray, depth0: np.ndarray, k: np.ndarray, c2ws: np.ndarray,
                    check: tuple[int, ...] = CHECK_FRAMES, scales: np.ndarray = SCALES,
                    stride: int = 4) -> tuple[float, dict]:
    """The depth scale that best explains the input's own motion: lift frame 0 with s * depth0, move it to each
    check frame with the input poses, and compare grey levels. Returns (best s, details incl. the error curve and
    how sharply the curve picks it: flat curves mean the camera barely moved and s is not identifiable)."""
    grey = frames.astype(np.float32).mean(-1)
    h, w = depth0.shape
    base, rc = lift(depth0, k, c2ws[0], stride)
    ref = grey[0][rc[:, 0], rc[:, 1]]
    centre = c2ws[0][:3, 3]
    errors = []
    for s in scales:
        pts = centre + (base - centre) * s              # scaling depth = scaling points about the camera centre
        per = []
        for f in check:
            if f >= len(frames):
                continue
            uv, z = project(pts, k, c2ws[f])
            col, row = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
            ok = (z > MIN_DEPTH) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
            if ok.sum() < 0.05 * len(ok):
                per.append(np.inf)
                continue
            per.append(float(np.abs(grey[f][row[ok], col[ok]] - ref[ok]).mean()))
        errors.append(float(np.mean(per)) if per else np.inf)
    errors = np.asarray(errors)
    best = int(np.argmin(errors))
    finite = errors[np.isfinite(errors)]
    sharp = float(np.median(finite) / errors[best]) if len(finite) and errors[best] > 0 else float("nan")
    return float(scales[best]), {"scales": [float(s) for s in scales], "errors": errors.tolist(),
                                 "sharpness": sharp, "at_edge": best in (0, len(scales) - 1)}


# ------------------------------------------------------------------ build and check
def _read_video(path: Path) -> tuple[np.ndarray, float]:
    import imageio.v2 as imageio

    r = imageio.get_reader(str(path))
    fps = float(r.get_meta_data().get("fps", 16))
    frames = np.stack([np.asarray(f)[..., :3] for f in r])
    r.close()
    return frames, fps


def _masks(path: Path) -> np.ndarray:
    with np.load(path) as z:
        return z[z.files[0]].astype(bool)


def build(case_dir: Path, out: Path, depth_fn, num_frames: int = 81) -> dict:
    """``depth_fn(frame uint8 HxWx3, fx) -> depth HxW`` in the units of fx's camera (depth_check.load_depth_pro,
    rescaled to the case's focal length). Writes warp.mp4, warp_mask.npz, warp_object.npz, warp.json to ``out``."""
    from vmem.data.prepare import write_video

    case_dir, out = Path(case_dir), Path(out)
    info = json.loads((case_dir / "case.json").read_text())
    k = np.asarray(info["intrinsic"], dtype=np.float64)
    frames, fps = _read_video(case_dir / "source.mp4")
    frames = frames[:num_frames]
    obj = _masks(case_dir / "source_mask.npz")[:num_frames]
    inp, tgt = np.load(case_dir / "input_c2w.npy"), np.load(case_dir / "target_c2w.npy")
    h, w = frames.shape[1:3]
    if not (0.4 * w < k[0, 2] < 0.6 * w and 0.4 * h < k[1, 2] < 0.6 * h):
        raise ValueError(f"{case_dir.name}: principal point {k[:2, 2]} does not fit a {w}x{h} video")
    used = list(range(0, len(frames), FUSE_EVERY))
    depths = {f: np.asarray(depth_fn(frames[f], float(k[0, 0])), dtype=np.float64) for f in used}
    scale, fit = fit_depth_scale(frames, depths[0], k, inp)
    pts, cols, labs = [], [], []
    for f in used:
        p, rc = lift(depths[f] * scale, k, inp[f], POINT_STRIDE)
        pts.append(p)
        cols.append(frames[f][rc[:, 0], rc[:, 1]])
        labs.append(obj[f][rc[:, 0], rc[:, 1]])
    pts, cols, labs = np.concatenate(pts), np.concatenate(cols), np.concatenate(labs)
    hh, hw = h // 2, w // 2                             # drawn at half size (dense for stride-2 points), then doubled
    kh = k.copy()
    kh[:2] /= 2.0
    video, cover, label = [], [], []
    for t in range(len(frames)):
        img, cov, lab = render(pts, cols, labs, kh, tgt[t], hh, hw)
        cov = close_small_holes(cov)
        img = fill_holes(img, cov)
        video.append(np.repeat(np.repeat(img, 2, 0), 2, 1))
        cover.append(np.repeat(np.repeat(cov, 2, 0), 2, 1))
        label.append(np.repeat(np.repeat(lab, 2, 0), 2, 1))
    pad = lambda a: np.pad(a, [(0, 0), (0, h - a.shape[1]), (0, w - a.shape[2])] + [(0, 0)] * (a.ndim - 3),  # noqa: E731
                           mode="edge")
    video, cover, label = pad(np.stack(video)), pad(np.stack(cover)), pad(np.stack(label))
    out.mkdir(parents=True, exist_ok=True)
    write_video(out / "warp.mp4", video, fps)
    np.savez_compressed(out / "warp_mask.npz", masks=cover)
    np.savez_compressed(out / "warp_object.npz", masks=label)
    record = {"case": case_dir.name, "depth_scale": scale, "scale_sharpness": fit["sharpness"],
              "scale_at_edge": fit["at_edge"], "points": int(len(pts)), "frames_fused": used,
              "coverage_mean": float(cover.mean()), "coverage_first": float(cover[0].mean()),
              "coverage_last": float(cover[-1].mean()), "scale_fit": fit}
    (out / "warp.json").write_text(json.dumps(record, indent=1))
    return record


def check(case_dir: Path, warp_dir: Path, height: int = 480, width: int = 832) -> dict:
    """Evaluation only (reads the requested view's mask): how well the guide's object lands where it should,
    inside the 832x480 crop ReCamMaster sees."""
    from vmem.data.tokens import crop_resize_mask, parse_frame_ranges

    case_dir, warp_dir = Path(case_dir), Path(warp_dir)
    info = json.loads((case_dir / "case.json").read_text())
    ref = crop_resize_mask(_masks(case_dir / "reference_mask.npz"), height, width)
    obj = crop_resize_mask(_masks(warp_dir / "warp_object.npz"), height, width)
    cov = crop_resize_mask(_masks(warp_dir / "warp_mask.npz"), height, width)
    n = min(len(ref), len(obj))
    hidden = set(parse_frame_ranges(info.get("hidden_frames", ""))) & set(range(n))
    visible = [t for t in range(n) if t not in hidden]

    def iou(ts):
        vals = [(ref[t] & obj[t]).sum() / max((ref[t] | obj[t]).sum(), 1) for t in ts if ref[t].any()]
        return float(np.mean(vals)) if vals else float("nan")

    present = [obj[t].sum() >= 0.25 * ref[t].sum() for t in sorted(hidden) if ref[t].any()]
    return {"case": case_dir.name, "iou_frame0": iou([0]), "iou_visible": iou(visible),
            "iou_hidden": iou(sorted(hidden)),
            "present_hidden": float(np.mean(present)) if present else float("nan"),
            "coverage_crop": float(cov[:n].mean()), "hidden_frames": info.get("hidden_frames", "")}


def sheet(case_dir: Path, warp_dir: Path, out: Path, height: int = 480, width: int = 832, scale: float = 0.4) -> Path:
    """A picture to look at (evaluation only): the guide (top, its object in red) against the requested view
    (bottom, its object in green) at frame 0, mid-visible and mid-hidden, in ReCamMaster's crop."""
    from PIL import Image

    from vmem.data.tokens import crop_resize_mask, parse_frame_ranges

    sbs = _load("side_by_side")
    case_dir, warp_dir = Path(case_dir), Path(warp_dir)
    info = json.loads((case_dir / "case.json").read_text())
    warp = sbs.cover_crop(_read_video(warp_dir / "warp.mp4")[0], height, width)
    ref = sbs.cover_crop(_read_video(case_dir / "reference.mp4")[0], height, width)
    wobj = crop_resize_mask(_masks(warp_dir / "warp_object.npz"), height, width)
    robj = crop_resize_mask(_masks(case_dir / "reference_mask.npz"), height, width)
    hidden = sorted(set(parse_frame_ranges(info.get("hidden_frames", ""))) & set(range(len(warp))))
    visible = [t for t in range(len(warp)) if t not in hidden]
    picks = [0, visible[len(visible) // 2] if visible else 0, hidden[len(hidden) // 2] if hidden else len(warp) - 1]

    def tint(img, m, rgb):
        img = img.astype(float).copy()
        img[m] = 0.55 * img[m] + 0.45 * np.asarray(rgb, float)
        return img.astype(np.uint8)

    rows = [[sbs.label(tint(warp[t], wobj[t], (255, 0, 0)), f"guide f{t}", t in hidden) for t in picks],
            [sbs.label(tint(ref[t], robj[t], (0, 230, 0)), f"requested f{t}", t in hidden) for t in picks]]
    gap = 4
    canvas = np.full((2 * height + gap, 3 * width + 2 * gap, 3), 255, np.uint8)
    for r, frames in enumerate(rows):
        for c, f in enumerate(frames):
            canvas[r * (height + gap): r * (height + gap) + height, c * (width + gap): c * (width + gap) + width] = f
    img = Image.fromarray(canvas)
    img = img.resize((round(img.width * scale), round(img.height * scale)))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--case-dir", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--checkpoint", default=None, help="Depth Pro checkpoint (depth_pro.pt)")
    c = sub.add_parser("check")
    c.add_argument("--case-dir", type=Path, required=True)
    c.add_argument("--warp", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        from PIL import Image

        model = _load("depth_check").load_depth_pro(a.checkpoint)

        def depth_fn(frame, fx):
            depth, f_est = model(Image.fromarray(frame))
            return depth * (fx / f_est)                 # Depth Pro's metric depth is proportional to the focal used

        rec = build(a.case_dir, a.out, depth_fn)
        print(json.dumps({k: v for k, v in rec.items() if k != "scale_fit"}, indent=1))
    else:
        print(json.dumps(check(a.case_dir, a.warp), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
